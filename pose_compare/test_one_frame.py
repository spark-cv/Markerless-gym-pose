"""
BodyPose3DNet 단일 프레임 검증:
  1) 3캠에서 YOLO 박스 -> BodyPose3D 추론
  2) 2D를 이미지에 그려 전처리 정합 확인 (pose_compare/out/)
  3) pose3d를 세계좌표 변환 -> 3캠 일치도 (SAM body 기준선: ~450mm @00251)

Usage: python test_one_frame.py
frame 번호는 1~1184 범위에서 입력, 기본값은 251 (SAM이 IK 포함에서 가장 잘 나온 프레임)
"""

import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, ROOT)

import cv2
import numpy as np
from ultralytics import YOLO

from bodypose3d_infer import BodyPose3D, KP34_NAMES
from cam_intrinsics import INTRINSICS

CAMS = ["cam104", "cam105", "cam106"]
FRAMES_DIR_TPL = os.path.expanduser("~/frames_undistorted_{cam}")

# 34kp 스켈레톤 연결 (검증 그리기용)
BP34_CONNECTIONS = [
    (0, 1), (0, 2), (1, 4), (2, 5), (4, 7), (5, 8),     # 골반-다리
    (7, 13), (8, 14), (7, 9), (8, 10),                   # 발
    (0, 3), (3, 6),                                      # 척추
    (6, 20), (6, 21), (20, 22), (21, 23), (22, 24), (23, 25),  # 팔
    (6, 15), (15, 16), (15, 17), (16, 18), (17, 19),     # 머리
]

frame_num_input = input("프레임 번호 입력 (기본 251): ") or "251"

def main(frame_num=frame_num_input):
    frame = f"{frame_num:05d}"
    out_dir = os.path.join(THIS_DIR, "out")
    os.makedirs(out_dir, exist_ok=True)

    yolo = YOLO(os.path.join(ROOT, "checkpoints/yolo/yolo11m-pose.pt"))
    bp = BodyPose3D()
    print("providers:", bp.sess.get_providers())

    ext = np.load(os.path.join(ROOT, "extrinsics_4_set_secnario.npz"), allow_pickle=True)

    world = {}
    panels = []
    for cam in CAMS:
        img_path = os.path.join(FRAMES_DIR_TPL.format(cam=cam), f"{frame}.jpg")
        img = cv2.imread(img_path)
        K = INTRINSICS[cam]["camera_matrix"]

        det = yolo(img, classes=[0], verbose=False)[0]
        if len(det.boxes) == 0:
            print(f"[{cam}] 사람 미검출")
            continue
        boxes = det.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        bbox = boxes[int(areas.argmax())]

        res = bp.infer(img, bbox, K)
        kp2d = res["pose2d_full"]
        p3d = res["pose3d_mm"]

        print(f"[{cam}] conf mean {res['conf'].mean():.2f} | "
              f"pose3d z range [{p3d[:,2].min():.0f}, {p3d[:,2].max():.0f}] mm | "
              f"pelvis cam좌표 {p3d[0].round(0)}")
        

        # 2D 그리기
        vis = img.copy()
        for i, j in BP34_CONNECTIONS:
            cv2.line(vis, tuple(kp2d[i, :2].astype(int)), tuple(kp2d[j, :2].astype(int)),
                     (0, 255, 0), 3)
        for i in range(26):  # 손가락 제외 26개만
            cv2.circle(vis, tuple(kp2d[i, :2].astype(int)), 5, (0, 0, 255), -1)
        x1, y1, x2, y2 = [int(v) for v in res["crop_box"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 160, 0), 2)
        crop = vis[max(0, y1 - 80):y2 + 80, max(0, x1 - 120):x2 + 120]
        crop = cv2.resize(crop, (int(crop.shape[1] * 800 / crop.shape[0]), 800))
        cv2.putText(crop, cam, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
        panels.append(crop)

        # 세계좌표 변환 (pose3d는 카메라 좌표계 mm)
        R, t = ext[f"{cam}_R"], ext[f"{cam}_t"]
        world[cam] = (R @ p3d.T).T + t

    cv2.imwrite(os.path.join(out_dir, f"bp3d_2d_{frame}.jpg"), np.concatenate(panels, axis=1))
    print(f"2D 검증 이미지: {out_dir}/bp3d_2d_{frame}.jpg")

    if len(world) >= 2:
        print(f"\n3캠 세계좌표 스켈레톤 거리 (SAM body 기준선 @00251: 평균 ~450mm):")
        cams = list(world)
        total, n = 0, 0
        for i in range(len(cams)):
            for k in range(i + 1, len(cams)):
                a, b = cams[i], cams[k]
                dist = np.linalg.norm(world[a] - world[b], axis=1).mean()
                total += dist
                n += 1
                print(f"  {a} vs {b}: {dist:.0f} mm")
        print(f"  평균: {total/n:.0f} mm")
        for cam in cams:
            print(f"  [{cam}] world centroid {world[cam].mean(axis=0).round(0)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 251)
