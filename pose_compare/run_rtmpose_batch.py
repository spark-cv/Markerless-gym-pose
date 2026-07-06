"""
RTMPose 3캠 배치 추론 + 속도 측정 (v2)

개선:
  - 검출 유효성 게이트: 확신(score>=0.4) 관절이 min_joints 미만이면 "미검출"로
    처리하고 JSON을 저장하지 않음 (튀는 값이 시리얼/영상에 들어가지 않음)
  - 박스 재사용: 검출기(YOLOX)는 det_freq 프레임마다만 실행, 그 사이에는
    직전 유효 키포인트 범위(+여유)를 박스로 사용. 미검출 시 즉시 재검출.

출력 JSON: pred_keypoints_2d (17,2) COCO, conf (17,), bbox, model
Usage:
  python run_rtmpose_batch.py --start 1 --end 1184 --step 10 --mode balanced --det_freq 5
"""

import argparse
import json
import os
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, ROOT)

import torch  # noqa: F401  (onnxruntime CUDA용 cuDNN 프리로드)
import cv2
import numpy as np
from rtmlib import Body

CAMS = ["cam104", "cam105", "cam106"]
FRAMES_DIR_TPL = os.path.expanduser("~/frames_undistorted_{cam}")


def select_largest(keypoints, scores):
    areas = [(k[:, 0].max() - k[:, 0].min()) * (k[:, 1].max() - k[:, 1].min())
             for k in keypoints]
    i = int(np.argmax(areas))
    return keypoints[i], scores[i]


def main(args):
    out_base = os.path.join(ROOT, "output", args.out_name)
    for cam in CAMS:
        os.makedirs(os.path.join(out_base, cam), exist_ok=True)

    body = Body(mode=args.mode, backend="onnxruntime", device="cuda")
    frames = list(range(args.start, args.end + 1, args.step))

    t_load, t_det, t_pose = [], [], []
    n_done, n_nodetect, n_det_calls = 0, 0, 0
    t_series = time.time()

    for cam in CAMS:  # 카메라별 순회 (박스 추적 상태 유지)
        last_bbox = None
        since_det = 10 ** 9  # 첫 프레임은 무조건 검출

        for fnum in frames:
            frame = f"{fnum:05d}"
            img_path = os.path.join(FRAMES_DIR_TPL.format(cam=cam), f"{frame}.jpg")
            if not os.path.exists(img_path):
                continue

            t0 = time.perf_counter()
            img = cv2.imread(img_path)
            t1 = time.perf_counter()

            # 검출: det_freq마다 / 박스 없음 / 직전 미검출 시
            need_det = last_bbox is None or since_det >= args.det_freq
            if need_det:
                bboxes = body.det_model(img)
                n_det_calls += 1
                since_det = 0
            else:
                bboxes = [last_bbox]
            t2 = time.perf_counter()

            valid = False
            if len(bboxes) > 0:
                keypoints, scores = body.pose_model(img, bboxes=bboxes)
                kp, sc = select_largest(keypoints, scores)
                # 유효성 게이트
                n_conf = int((sc >= 0.4).sum())
                valid = n_conf >= args.min_joints
            t3 = time.perf_counter()

            t_load.append(t1 - t0)
            if need_det:
                t_det.append(t2 - t1)
            t_pose.append(t3 - t2)
            since_det += 1

            if not valid:
                n_nodetect += 1
                last_bbox = None  # 다음 프레임 강제 재검출
                continue

            # 다음 프레임용 박스: 키포인트 범위 + 25% 여유
            x1, y1 = kp[:, 0].min(), kp[:, 1].min()
            x2, y2 = kp[:, 0].max(), kp[:, 1].max()
            mx, my = (x2 - x1) * 0.25, (y2 - y1) * 0.25
            h, w = img.shape[:2]
            last_bbox = [max(0, x1 - mx), max(0, y1 - my),
                         min(w, x2 + mx), min(h, y2 + my)]

            with open(os.path.join(out_base, cam, f"{frame}_keypoints3d_000.json"), "w") as f:
                json.dump({
                    "pred_keypoints_2d": kp.tolist(),
                    "conf": sc.tolist(),
                    "bbox": [float(v) for v in [x1, y1, x2, y2]],
                    "model": f"rtmpose_{args.mode}_detfreq{args.det_freq}",
                    "format": "coco17",
                }, f)
            n_done += 1
        print(f"[{cam}] 완료")

    total = time.time() - t_series
    n_imgs = len(t_pose)
    print(f"\n완료: 유효 {n_done} / 미검출 {n_nodetect} / 총 {n_imgs}장, {total:.1f}s")
    print(f"검출기 호출: {n_det_calls}/{n_imgs} ({n_det_calls/max(1,n_imgs)*100:.0f}%)")
    print(f"output: {out_base}")

    w = 5
    load = np.array(t_load[w:]) * 1000
    det = np.array(t_det) * 1000
    pose = np.array(t_pose[w:]) * 1000
    # 평균 검출 비용을 이미지당으로 환산
    det_amort = det.sum() / max(1, n_imgs - w)
    per_img = pose.mean() + det_amort
    print("\n" + "=" * 58)
    print(f"이미지 1장당 처리 시간 (워밍업 {w}장 제외)")
    print("=" * 58)
    print(f"  이미지 로드(4K JPEG)     : {load.mean():6.1f} ms")
    print(f"  검출 (호출 시 {det.mean():.1f}ms, 이미지당 환산): {det_amort:6.1f} ms")
    print(f"  포즈 추론                : {pose.mean():6.1f} ± {pose.std():4.1f} ms")
    print(f"  추론 합계 (I/O 제외)     : {per_img:6.1f} ms → 이미지 {1000/per_img:.1f} FPS")
    print(f"  프레임(3캠, I/O 제외)    : {per_img*3:6.1f} ms → {1000/(per_img*3):.1f} FPS")
    print(f"  프레임(3캠, I/O 포함)    : {(per_img+load.mean())*3:6.1f} ms → {1000/((per_img+load.mean())*3):.1f} FPS")
    print("=" * 58)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=1184)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--mode", type=str, default="balanced",
                        choices=["performance", "balanced", "lightweight"])
    parser.add_argument("--det_freq", type=int, default=5,
                        help="검출기 실행 주기 (프레임)")
    parser.add_argument("--min_joints", type=int, default=8,
                        help="유효 판정에 필요한 확신(>=0.4) 관절 수")
    parser.add_argument("--out_name", type=str, default="rtmpose_v2")
    main(parser.parse_args())
