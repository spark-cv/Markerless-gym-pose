"""
NVIDIA TAO BodyPose3DNet ONNX 추론 래퍼.

전처리 규약 (deepstream 레퍼런스 + 실측 검증 결과):
  - 입력 이미지: BGR, 사람 박스를 3:4(192:256) 비율로 확장 후 크롭, /255 정규화
    (스트레치 리사이즈는 conf 0.59, 비율 유지는 0.76 — 비율 유지가 정답)
  - t_form_inv: 단위행렬
  - k_inv: 크롭 좌표계 기준 K 역행렬의 **전치** (모델이 행벡터 곱 컨벤션,
    deepstream_reference_apps의 K.inverse().transpose()와 동일.
    전치 없이 넣으면 pose3d x,y가 ~0으로 붕괴함)
  - limb length 상수: nvdsinitinputlayers_BodyPose3DNet.cpp의 값

출력:
  - pose2d: 크롭(192x256) 좌표계 2D + conf
  - pose25d: 2D + 상대깊이 + conf
  - pose3d: 카메라 좌표계 3D (mm)
"""

import os

import cv2
import numpy as np
import onnxruntime as ort

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "checkpoints", "bodypose3d",
                          "bodypose3dnet_performance.onnx")

NET_W, NET_H = 192, 256

# 34 키포인트 이름 (NGC 모델 카드 순서)
KP34_NAMES = [
    "pelvis", "left_hip", "right_hip", "torso", "left_knee", "right_knee",
    "neck", "left_ankle", "right_ankle", "left_big_toe", "right_big_toe",
    "left_small_toe", "right_small_toe", "left_heel", "right_heel",
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky_knuckle", "right_pinky_knuckle",
    "left_middle_tip", "right_middle_tip", "left_index_knuckle",
    "right_index_knuckle", "left_thumb_tip", "right_thumb_tip",
]

# deepstream_tao_apps/.../nvdsinitinputlayers_BodyPose3DNet.cpp
SCALE_NORM_MEAN_LIMB = np.array([
    0.5000, 0.5000, 1.0000, 0.8175, 0.9889, 0.2610, 0.7942, 0.5724, 0.5078,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.3433, 0.8171,
    0.9912, 0.2610, 0.8259, 0.5724, 0.5078, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.3422, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
], dtype=np.float32)

MEAN_LIMB = np.array([
    246.3427, 246.3427, 492.6854, 402.4380, 487.0321, 128.6856, 391.6295,
    281.9928, 249.9478, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 169.1832, 402.2611, 488.1824, 128.6848, 407.5836,
    281.9897, 249.9489, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 168.6137, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
], dtype=np.float32)


class BodyPose3D:
    def __init__(self, model_path=MODEL_PATH):
        self.sess = ort.InferenceSession(
            model_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

    def infer(self, img_bgr, bbox, K, margin=0.0):
        """
        Args:
            img_bgr: 원본 프레임 (H,W,3) BGR
            bbox: (x1,y1,x2,y2) 사람 박스 (원본 픽셀)
            K: (3,3) 원본 이미지 intrinsics
            margin: 박스 확장 비율 (0.0 = 그대로)
        Returns:
            dict(pose2d_full, pose25d, pose3d_mm, conf, crop_box)
        """
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        if margin > 0:
            mx, my = (x2 - x1) * margin, (y2 - y1) * margin
            x1, y1 = x1 - mx, y1 - my
            x2, y2 = x2 + mx, y2 + my

        # 박스를 3:4(192:256) 비율로 확장 (비율 유지 크롭)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = x2 - x1, y2 - y1
        target = NET_W / NET_H
        if bw / bh < target:
            bw = bh * target
        else:
            bh = bw / target
        x1i = max(0, int(round(cx - bw / 2)))
        y1i = max(0, int(round(cy - bh / 2)))
        x2i = min(w, int(round(cx + bw / 2)))
        y2i = min(h, int(round(cy + bh / 2)))
        bw, bh = x2i - x1i, y2i - y1i

        crop = img_bgr[y1i:y2i, x1i:x2i]
        crop = cv2.resize(crop, (NET_W, NET_H), interpolation=cv2.INTER_LINEAR)
        input0 = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]  # BGR 유지

        # 크롭 좌표계 K: 크롭 원점 이동 + 리사이즈 반영
        sx, sy = NET_W / bw, NET_H / bh
        K_crop = np.array([
            [K[0, 0] * sx, 0.0, (K[0, 2] - x1i) * sx],
            [0.0, K[1, 1] * sy, (K[1, 2] - y1i) * sy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        # 모델은 행벡터 곱 컨벤션 -> 역행렬의 전치를 전달 (필수!)
        k_inv = np.linalg.inv(K_crop).T[None].astype(np.float32)
        t_form_inv = np.eye(3, dtype=np.float32)[None]

        outs = self.sess.run(
            ["pose2d", "pose2d_org_img", "pose25d", "pose3d"],
            {
                "input0": input0,
                "k_inv": k_inv,
                "t_form_inv": t_form_inv,
                "scale_normalized_mean_limb_lengths": SCALE_NORM_MEAN_LIMB[None],
                "mean_limb_lengths": MEAN_LIMB[None],
            })
        pose2d, pose2d_org, pose25d, pose3d = [o[0] for o in outs]

        # 크롭 좌표 2D -> 원본 이미지 좌표
        pose2d_full = pose2d.copy()
        pose2d_full[:, 0] = pose2d[:, 0] / sx + x1i
        pose2d_full[:, 1] = pose2d[:, 1] / sy + y1i

        return {
            "pose2d_full": pose2d_full,          # (34,3) 원본 픽셀 + conf
            "pose2d_org_img": pose2d_org,        # (34,3) 모델이 계산한 원본 좌표(t_form 기준)
            "pose25d": pose25d,                  # (34,4)
            "pose3d_mm": pose3d,                 # (34,3) 카메라 좌표계 mm
            "conf": pose2d[:, 2],
            "crop_box": [x1i, y1i, x2i, y2i],
        }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    bp = BodyPose3D()
    print("모델 로드 OK:", MODEL_PATH)
    print("providers:", bp.sess.get_providers())
