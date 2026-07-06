"""
BodyPose3DNet 3캠 배치 추론 + 속도 측정.

출력 JSON (output/bodypose3d_v1/cam10x/{frame}_keypoints3d_000.json):
  pose3d_mm: (34,3) 카메라 좌표계 mm
  pred_keypoints_2d: (34,2) 원본 이미지 픽셀
  conf: (34,) confidence
  bbox, unit="mm"

Usage:
  python run_bodypose3d_batch.py --start 1 --end 1184 --step 10
"""

import argparse
import json
import os
import sys
import time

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


def main(args):
    out_base = os.path.join(ROOT, "output", args.out_name)
    for cam in CAMS:
        os.makedirs(os.path.join(out_base, cam), exist_ok=True)

    yolo = YOLO(os.path.join(ROOT, "checkpoints/yolo/yolo11m-pose.engine"))
    bp = BodyPose3D()
    print("providers:", bp.sess.get_providers())

    frames = list(range(args.start, args.end + 1, args.step))
    t_load, t_det, t_bp = [], [], []
    n_done, n_skip = 0, 0
    t_series = time.time()

    for fi, fnum in enumerate(frames):
        frame = f"{fnum:05d}"
        for cam in CAMS:
            img_path = os.path.join(FRAMES_DIR_TPL.format(cam=cam), f"{frame}.jpg")
            if not os.path.exists(img_path):
                n_skip += 1
                continue

            t0 = time.perf_counter()
            img = cv2.imread(img_path)
            t1 = time.perf_counter()
            det = yolo(img, classes=[0], verbose=False)[0]
            t2 = time.perf_counter()
            if len(det.boxes) == 0:
                n_skip += 1
                continue
            boxes = det.boxes.xyxy.cpu().numpy()
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            bbox = boxes[int(areas.argmax())]

            res = bp.infer(img, bbox, INTRINSICS[cam]["camera_matrix"])
            t3 = time.perf_counter()

            t_load.append(t1 - t0)
            t_det.append(t2 - t1)
            t_bp.append(t3 - t2)

            out_json = os.path.join(out_base, cam, f"{frame}_keypoints3d_000.json")
            with open(out_json, "w") as f:
                json.dump({
                    "pose3d_mm": res["pose3d_mm"].tolist(),
                    "pred_keypoints_2d": res["pose2d_full"][:, :2].tolist(),
                    "conf": res["conf"].tolist(),
                    "bbox": [float(v) for v in bbox],
                    "unit": "mm",
                    "model": "bodypose3dnet_performance",
                }, f)
            n_done += 1

        if (fi + 1) % 20 == 0:
            print(f"  {fi + 1}/{len(frames)}")

    total = time.time() - t_series
    print(f"\n완료: {n_done} 추론, {n_skip} 스킵, 총 {total:.1f}s")
    print(f"output: {out_base}")

    # 속도 통계 (워밍업 5장 제외)
    w = 5
    load = np.array(t_load[w:]) * 1000
    det = np.array(t_det[w:]) * 1000
    bp_t = np.array(t_bp[w:]) * 1000
    print("\n" + "=" * 56)
    print(f"이미지 1장당 처리 시간 (워밍업 {w}장 제외, n={len(bp_t)})")
    print("=" * 56)
    print(f"  이미지 로드(4K JPEG): {load.mean():6.1f} ± {load.std():5.1f} ms")
    print(f"  YOLO 검출 (TRT)    : {det.mean():6.1f} ± {det.std():5.1f} ms")
    print(f"  BodyPose3D 추론    : {bp_t.mean():6.1f} ± {bp_t.std():5.1f} ms")
    per_img = load.mean() + det.mean() + bp_t.mean()
    print(f"  합계               : {per_img:6.1f} ms → 이미지 기준 {1000/per_img:.1f} FPS")
    print(f"  프레임(3캠) 기준   : {per_img*3:6.1f} ms → {1000/(per_img*3):.1f} FPS")
    no_io = det.mean() + bp_t.mean()
    print(f"  (I/O 제외 순수 추론: 이미지당 {no_io:.1f} ms, 3캠 {1000/(no_io*3):.1f} FPS)")
    print("=" * 56)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=1184)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--out_name", type=str, default="bodypose3d_v1")
    main(parser.parse_args())
