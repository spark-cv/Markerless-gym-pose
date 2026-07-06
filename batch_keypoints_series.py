"""
3캠(cam104/105/106) 프레임 시리즈 배치 추론.
모델을 한 번만 로드하고 프레임 구간을 순회하며 keypoints3d JSON만 저장한다.

Usage:
  python batch_keypoints_series.py --start 100 --end 200 --step 1 --output_dir ./output/series_test
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

parent_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, parent_dir)

import torch
from cam_intrinsics import get_cam_int_tensor
from notebook.utils import setup_sam_3d_body

CAMS = ["cam104", "cam105", "cam106"]
FRAMES_DIR_TPL = os.path.expanduser("~/frames_undistorted_{cam}")


def main(args):
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(parent_dir, "output", f"series_{datetime.now():%Y%m%d_%H%M%S}")

    print(f"output_dir: {output_dir}")
    print(f"frames: {args.start}..{args.end} step {args.step}")

    print("모델 로드 중...")
    t0 = time.time()
    estimator = setup_sam_3d_body(
        hf_repo_id="facebook/sam-3d-body-dinov3",
        detector_name="yolo_pose",
        detector_model=os.path.join(parent_dir, "checkpoints/yolo/yolo11m-pose.pt"),
        local_checkpoint_path=os.path.join(parent_dir, "checkpoints/sam-3d-body-dinov3"),
    )
    print(f"모델 로드 완료: {time.time() - t0:.1f}s")

    cam_int = {cam: get_cam_int_tensor(cam) for cam in CAMS}
    for cam in CAMS:
        os.makedirs(os.path.join(output_dir, cam), exist_ok=True)

    frames = list(range(args.start, args.end + 1, args.step))
    n_done, n_skip = 0, 0
    t_series = time.time()

    for fi, fnum in enumerate(frames):
        frame = f"{fnum:05d}"
        t_frame = time.time()
        for cam in CAMS:
            img_path = os.path.join(FRAMES_DIR_TPL.format(cam=cam), f"{frame}.jpg")
            if not os.path.exists(img_path):
                print(f"[{frame}][{cam}] 이미지 없음 → 스킵")
                n_skip += 1
                continue

            out_json = os.path.join(output_dir, cam, f"{frame}_keypoints3d_000.json")
            if os.path.exists(out_json) and not args.overwrite:
                continue

            outputs = estimator.process_one_image(
                img_path,
                hand_box_source="yolo_pose",
                inference_type=args.inference_type,
                cam_int=cam_int[cam],
            )
            if not outputs:
                print(f"[{frame}][{cam}] 사람 미검출 → 스킵")
                n_skip += 1
                continue

            out = outputs[0]  # person 0만 사용
            kp3d = out["pred_keypoints_3d"]
            if hasattr(kp3d, "cpu"):
                kp3d = kp3d.cpu().numpy()
            save_data = {
                "pred_keypoints_3d": kp3d.tolist(),
                "pred_cam_t": [float(x) for x in out["pred_cam_t"]],
                "focal_length": float(out["focal_length"]),
                "bbox": [float(x) for x in out["bbox"]],
            }
            # 삼각측량(triangulate_skeleton.py)용 2D 키포인트도 저장
            if "pred_keypoints_2d" in out:
                kp2d = out["pred_keypoints_2d"]
                if hasattr(kp2d, "cpu"):
                    kp2d = kp2d.cpu().numpy()
                save_data["pred_keypoints_2d"] = kp2d.tolist()
            with open(out_json, "w") as f:
                json.dump(save_data, f)
            n_done += 1

        elapsed = time.time() - t_series
        eta = elapsed / (fi + 1) * (len(frames) - fi - 1)
        print(f"[{frame}] {time.time() - t_frame:.2f}s  ({fi + 1}/{len(frames)}, ETA {eta / 60:.1f}min)")

    print(f"\n완료: {n_done} 추론, {n_skip} 스킵, 총 {(time.time() - t_series) / 60:.1f}min")
    print(f"output_dir: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--end", type=int, default=200)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    # "body": IK/손융합 후처리 생략. full 경로는 손 디코더 scale이 몸체를 덮어써
    # cam_t와 어긋나는 버그가 있어 body가 투영 정합·멀티뷰 일치도 모두 우수.
    parser.add_argument("--inference_type", choices=["body", "full"], default="body")
    main(parser.parse_args())
