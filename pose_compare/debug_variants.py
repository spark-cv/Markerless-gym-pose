"""전처리 가설 비교: 출력 좌표 범위 / BGR vs RGB / 스트레치 vs 비율유지 패딩"""
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, ROOT)

import cv2
import numpy as np
from ultralytics import YOLO

from bodypose3d_infer import (MEAN_LIMB, MODEL_PATH, NET_H, NET_W,
                              SCALE_NORM_MEAN_LIMB)
import onnxruntime as ort
from cam_intrinsics import INTRINSICS

sess = ort.InferenceSession(MODEL_PATH, providers=["CUDAExecutionProvider"])

cam = "cam105"
img = cv2.imread(os.path.expanduser(f"~/frames_undistorted_{cam}/00251.jpg"))
K = INTRINSICS[cam]["camera_matrix"]

yolo = YOLO(os.path.join(ROOT, "checkpoints/yolo/yolo11m-pose.pt"))
det = yolo(img, classes=[0], verbose=False)[0]
boxes = det.boxes.xyxy.cpu().numpy()
areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
x1, y1, x2, y2 = boxes[int(areas.argmax())]
print(f"bbox: {[round(v) for v in (x1,y1,x2,y2)]}  (w={x2-x1:.0f}, h={y2-y1:.0f})")


def run(crop_img, K_crop, label):
    input0 = (crop_img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    outs = sess.run(
        ["pose2d", "pose2d_org_img", "pose25d", "pose3d"],
        {"input0": input0,
         "k_inv": np.linalg.inv(K_crop)[None].astype(np.float32),
         "t_form_inv": np.eye(3, dtype=np.float32)[None],
         "scale_normalized_mean_limb_lengths": SCALE_NORM_MEAN_LIMB[None],
         "mean_limb_lengths": MEAN_LIMB[None]})
    p2d, p2d_org, p25d, p3d = [o[0] for o in outs]
    print(f"\n[{label}]")
    print(f"  conf mean {p2d[:,2].mean():.3f}")
    print(f"  pose2d      x[{p2d[:,0].min():7.1f},{p2d[:,0].max():7.1f}] y[{p2d[:,1].min():7.1f},{p2d[:,1].max():7.1f}]")
    print(f"  pose2d_org  x[{p2d_org[:,0].min():7.1f},{p2d_org[:,0].max():7.1f}] y[{p2d_org[:,1].min():7.1f},{p2d_org[:,1].max():7.1f}]")
    print(f"  pose25d     x[{p25d[:,0].min():7.1f},{p25d[:,0].max():7.1f}] y[{p25d[:,1].min():7.1f},{p25d[:,1].max():7.1f}] z[{p25d[:,2].min():7.1f},{p25d[:,2].max():7.1f}]")
    print(f"  pose3d      x[{p3d[:,0].min():7.1f},{p3d[:,0].max():7.1f}] y[{p3d[:,1].min():7.1f},{p3d[:,1].max():7.1f}] z[{p3d[:,2].min():7.1f},{p3d[:,2].max():7.1f}]")


# 변형 1: 스트레치 (현재 방식) BGR
x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
bw, bh = x2i - x1i, y2i - y1i
crop = cv2.resize(img[y1i:y2i, x1i:x2i], (NET_W, NET_H))
sx, sy = NET_W / bw, NET_H / bh
Kc = np.array([[K[0,0]*sx, 0, (K[0,2]-x1i)*sx],
               [0, K[1,1]*sy, (K[1,2]-y1i)*sy],
               [0, 0, 1]])
run(crop, Kc, "stretch + BGR")
run(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), Kc, "stretch + RGB")

# 변형 2: 비율 유지 — 박스를 192:256(3:4) 비율로 확장 후 크롭
cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
target = NET_W / NET_H  # 0.75
if bw / bh < target:
    bw2, bh2 = bh * target, bh
else:
    bw2, bh2 = bw, bw / target
x1i = int(round(cx - bw2 / 2)); y1i = int(round(cy - bh2 / 2))
x2i = int(round(cx + bw2 / 2)); y2i = int(round(cy + bh2 / 2))
h, w = img.shape[:2]
x1i, y1i = max(0, x1i), max(0, y1i)
x2i, y2i = min(w, x2i), min(h, y2i)
bw, bh = x2i - x1i, y2i - y1i
crop = cv2.resize(img[y1i:y2i, x1i:x2i], (NET_W, NET_H))
sx, sy = NET_W / bw, NET_H / bh
Kc = np.array([[K[0,0]*sx, 0, (K[0,2]-x1i)*sx],
               [0, K[1,1]*sy, (K[1,2]-y1i)*sy],
               [0, 0, 1]])
run(crop, Kc, "aspect-keep(3:4 확장) + BGR")
run(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), Kc, "aspect-keep(3:4 확장) + RGB")


# 변형 3: k_inv 전치 (deepstream_reference_apps의 K.inverse().transpose() 방식)
def run_T(crop_img, K_crop, label):
    input0 = (crop_img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    outs = sess.run(
        ["pose2d", "pose25d", "pose3d"],
        {"input0": input0,
         "k_inv": np.linalg.inv(K_crop).T[None].astype(np.float32),
         "t_form_inv": np.eye(3, dtype=np.float32)[None],
         "scale_normalized_mean_limb_lengths": SCALE_NORM_MEAN_LIMB[None],
         "mean_limb_lengths": MEAN_LIMB[None]})
    p2d, p25d, p3d = [o[0] for o in outs]
    print(f"\n[{label}]")
    print(f"  conf mean {p2d[:,2].mean():.3f}")
    print(f"  pose3d x[{p3d[:,0].min():7.1f},{p3d[:,0].max():7.1f}] y[{p3d[:,1].min():7.1f},{p3d[:,1].max():7.1f}] z[{p3d[:,2].min():7.1f},{p3d[:,2].max():7.1f}]")
    print(f"  pelvis(0) {p3d[0].round(0)}, l_ankle(7) {p3d[7].round(0)}, neck(6) {p3d[6].round(0)}")
    # 뼈 길이 sanity: 허벅지 (hip1->knee4)
    print(f"  thigh L {np.linalg.norm(p3d[1]-p3d[4]):.0f}mm, shin L {np.linalg.norm(p3d[4]-p3d[7]):.0f}mm")

run_T(crop, Kc, "aspect-keep + BGR + k_inv 전치")
