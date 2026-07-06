"""한 프레임에서 BodyPose3D 2D 스켈레톤: 원본 입력(위) vs 배경제거 입력(아래)."""
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, ROOT)

import cv2
import numpy as np
from ultralytics import YOLO

from bodypose3d_infer import BodyPose3D
from cam_intrinsics import INTRINSICS

CAMS = ["cam104", "cam105", "cam106"]
FRAME = sys.argv[1] if len(sys.argv) > 1 else "00251"
BP34_CONN = [(0, 1), (0, 2), (1, 4), (2, 5), (4, 7), (5, 8), (7, 13), (8, 14),
             (7, 9), (8, 10), (0, 3), (3, 6), (6, 20), (6, 21), (20, 22),
             (21, 23), (22, 24), (23, 25), (6, 15), (15, 16), (15, 17),
             (16, 18), (17, 19)]

pose_yolo = YOLO(os.path.join(ROOT, "checkpoints/yolo/yolo11m-pose.pt"))
seg_yolo = YOLO(os.path.join(ROOT, "checkpoints/yolo/yolo11m-seg.pt"))
bp = BodyPose3D()


def draw(img, kp2d, conf):
    for i, j in BP34_CONN:
        cv2.line(img, tuple(kp2d[i].astype(int)), tuple(kp2d[j].astype(int)), (0, 255, 0), 3)
    for i in range(26):
        c = (0, 0, 255) if conf[i] >= 0.4 else (128, 128, 128)
        cv2.circle(img, tuple(kp2d[i].astype(int)), 5, c, -1)
    return img


rows = {"orig": [], "cut": []}
for cam in CAMS:
    img = cv2.imread(os.path.expanduser(f"~/frames_undistorted_{cam}/{FRAME}.jpg"))
    h, w = img.shape[:2]
    K = INTRINSICS[cam]["camera_matrix"]

    det = pose_yolo(img, classes=[0], verbose=False)[0]
    b = det.boxes.xyxy.cpu().numpy()
    bbox = b[int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())]

    r = seg_yolo(img, classes=[0], imgsz=1280, retina_masks=True, verbose=False)[0]
    m = r.masks.data[0].cpu().numpy()
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h))
    cutout = img * (m > 0.5).astype(np.uint8)[:, :, None]

    for key, inp in [("orig", img), ("cut", cutout)]:
        res = bp.infer(inp, bbox, K)
        vis = draw(inp.copy(), res["pose2d_full"][:, :2], res["conf"])
        x1, y1, x2, y2 = [int(v) for v in bbox]
        crop = vis[max(0, y1 - 80):y2 + 80, max(0, x1 - 120):x2 + 120]
        crop = cv2.resize(crop, (int(crop.shape[1] * 700 / crop.shape[0]), 700))
        label = f"{cam}  {'ORIGINAL' if key == 'orig' else 'BG-REMOVED'}  conf={res['conf'].mean():.2f}"
        cv2.putText(crop, label, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows[key].append(crop)

grid = np.concatenate([np.concatenate(rows["orig"], axis=1),
                       np.concatenate(rows["cut"], axis=1)], axis=0)
out = os.path.join(THIS_DIR, "out", f"cutout_compare_{FRAME}.jpg")
cv2.imwrite(out, grid)
print("저장:", out)
