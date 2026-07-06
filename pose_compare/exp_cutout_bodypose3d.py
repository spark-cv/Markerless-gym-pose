"""
실험: 배경 제거가 BodyPose3DNet 정확도를 올리는가?

변수 통제: bodypose3d_v1과 동일한 박스/K를 그대로 사용, 배경만 제거(검은 배경).
  -> 유일한 차이가 '배경 유무'가 되도록.

비교: 3캠 일치도 + pseudo-GT(RTMPose 삼각측량) 대비 MPJPE
"""

import glob
import json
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
FRAMES_DIR_TPL = os.path.expanduser("~/frames_undistorted_{cam}")
ext = np.load(os.path.join(ROOT, "extrinsics_4_set_secnario.npz"), allow_pickle=True)
EXT = {c: (ext[f"{c}_R"], ext[f"{c}_t"]) for c in CAMS}

BP34 = [15, 20, 21, 22, 23, 24, 25, 1, 2, 4, 5, 7, 8]  # -> 공통 13관절
COCO = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
LHIP, RHIP = 7, 8


def to_world(kp_cam_mm, cam):
    R, t = EXT[cam]
    return (R @ kp_cam_mm.T).T + t


def gen_cutouts_and_infer():
    seg = YOLO(os.path.join(ROOT, "checkpoints/yolo/yolo11m-seg.pt"))
    bp = BodyPose3D()
    out_base = os.path.join(ROOT, "output", "bodypose3d_cutout")
    for cam in CAMS:
        os.makedirs(os.path.join(out_base, cam), exist_ok=True)

    src = os.path.join(ROOT, "output", "bodypose3d_v1")
    n = 0
    for cam in CAMS:
        for p in sorted(glob.glob(os.path.join(src, cam, "*_keypoints3d_000.json"))):
            frame = os.path.basename(p).split("_")[0]
            bbox = np.array(json.load(open(p))["bbox"])  # v1과 동일 박스
            img = cv2.imread(os.path.join(FRAMES_DIR_TPL.format(cam=cam), f"{frame}.jpg"))
            h, w = img.shape[:2]

            r = seg(img, classes=[0], imgsz=1280, retina_masks=True, verbose=False)[0]
            if r.masks is None or len(r.masks) == 0:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            m = r.masks.data[int(areas.argmax())].cpu().numpy()
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h))
            cutout = img * (m > 0.5).astype(np.uint8)[:, :, None]

            res = bp.infer(cutout, bbox, INTRINSICS[cam]["camera_matrix"])
            with open(os.path.join(out_base, cam, f"{frame}_keypoints3d_000.json"), "w") as f:
                json.dump({"pose3d_mm": res["pose3d_mm"].tolist(),
                           "conf": res["conf"].tolist(),
                           "bbox": bbox.tolist()}, f)
            n += 1
    print(f"배경제거 추론 완료: {n}장")


def load_world(run, frame, cam):
    p = os.path.join(ROOT, "output", run, cam, f"{frame}_keypoints3d_000.json")
    if not os.path.exists(p):
        return None
    return to_world(np.array(json.load(open(p))["pose3d_mm"])[BP34], cam)


def consistency(run):
    frames = sorted({os.path.basename(p).split("_")[0]
                     for cam in CAMS
                     for p in glob.glob(os.path.join(ROOT, "output", run, cam, "*.json"))})
    dists = []
    for frame in frames:
        w = {c: load_world(run, frame, c) for c in CAMS}
        w = {c: v for c, v in w.items() if v is not None}
        if len(w) < 3:
            continue
        cams = list(w)
        d = [np.linalg.norm(w[a] - w[b], axis=1).mean()
             for i, a in enumerate(cams) for b in cams[i + 1:]]
        dists.append(np.mean(d))
    return np.array(dists)


def vs_gt(run):
    gt = np.load(os.path.join(ROOT, "output/rtmpose_v2/skeleton_series_tri.npz"))
    gtf, gtk = list(gt["frames"]), gt["keypoints"]
    abs_e, rel_e = [], []
    for i, frame in enumerate(gtf):
        g = gtk[i][COCO]
        for cam in CAMS:
            pred = load_world(run, frame, cam)
            if pred is None:
                continue
            valid = ~np.isnan(g).any(axis=1)
            if valid.sum() < 4:
                continue
            abs_e.append(np.linalg.norm(pred[valid] - g[valid], axis=1).mean())
            if valid[LHIP] and valid[RHIP]:
                pr = pred - (pred[LHIP] + pred[RHIP]) / 2
                gr = g - (g[LHIP] + g[RHIP]) / 2
                rel_e.append(np.linalg.norm(pr[valid] - gr[valid], axis=1).mean())
    return np.mean(abs_e), np.mean(rel_e)


if __name__ == "__main__":
    if "--skip-infer" not in sys.argv:
        gen_cutouts_and_infer()

    print("\n" + "=" * 60)
    print("BodyPose3DNet: 원본 입력 vs 배경제거 입력 (동일 박스/K)")
    print("=" * 60)
    for run, label in [("bodypose3d_v1", "원본 배경"), ("bodypose3d_cutout", "배경 제거")]:
        c = consistency(run)
        a, r = vs_gt(run)
        print(f"\n[{label}]")
        print(f"  3캠 일치도   : mean {c.mean():6.0f}  median {np.median(c):6.0f} mm")
        print(f"  GT Abs MPJPE : {a:6.0f} mm")
        print(f"  GT Root-rel  : {r:6.0f} mm")
