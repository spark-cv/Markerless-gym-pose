"""
스켈레톤 파이프라인 프레임당 처리 시간 벤치마크.

한 프레임 = 3캠 추론(검출+SAM 3D Body) + 세계좌표 변환 + mean/median 병합 + 골반 삼각측량.
파일 저장/시각화는 제외하고 순수 스켈레톤 작업 시간만 잰다.

Usage:
  python benchmark_skeleton_timing.py --start 100 --num 20 --warmup 3
"""

import argparse
import os
import sys
import time

parent_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, parent_dir)

import numpy as np
import torch
from cam_intrinsics import get_cam_int_tensor
from notebook.utils import setup_sam_3d_body

CAMS = ["cam104", "cam105", "cam106"]
FRAMES_DIR_TPL = os.path.expanduser("~/frames_undistorted_{cam}")
EXTRINSICS_PATH = os.path.join(parent_dir, "extrinsics_4_set_secnario.npz")
L_HIP, R_HIP = 9, 10  # MHR70

INTRINSICS = {
    "cam104": np.array([[2318.0774188916334, 0., 1915.9505726899624],
                        [0., 2314.6583843298572, 1077.0475131019089],
                        [0., 0., 1.]]),
    "cam105": np.array([[2296.4102884352205, 0., 1893.3880340028275],
                        [0., 2293.6954479313008, 1082.1122261559974],
                        [0., 0., 1.]]),
    "cam106": np.array([[2383.7186103533672, 0., 1986.8073110615101],
                        [0., 2382.6515950201829, 1093.5062758772856],
                        [0., 0., 1.]]),
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_extrinsics():
    d = np.load(EXTRINSICS_PATH, allow_pickle=True)
    ext, proj = {}, {}
    for cam in CAMS:
        R, t = d[f"{cam}_R"], d[f"{cam}_t"]
        ext[cam] = (R, t)
        R_cw, t_cw = R.T, -R.T @ t
        proj[cam] = INTRINSICS[cam] @ np.hstack([R_cw, t_cw.reshape(3, 1)])
    return ext, proj


def triangulate_point(Ps, pts2d):
    A = []
    for P, (x, y) in zip(Ps, pts2d):
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    return X[:3] / X[3]


def merge_one_frame(cam_outputs, ext, proj):
    """카메라별 추론 결과 -> 세계좌표 병합 스켈레톤 (mean, median)"""
    shapes, cam_roots, tri_Ps, tri_hips = [], [], [], []
    for cam, out in cam_outputs.items():
        kp3d = out["kp3d"]
        cam_t = out["cam_t"]
        kp_cam = (kp3d + cam_t) * 1000.0
        R, t = ext[cam]
        kp_world = (R @ kp_cam.T).T + t
        pelvis = (kp_world[L_HIP] + kp_world[R_HIP]) / 2
        shapes.append(kp_world - pelvis)
        cam_roots.append(pelvis)
        if out["kp2d"] is not None:
            tri_Ps.append(proj[cam])
            tri_hips.append((out["kp2d"][L_HIP] + out["kp2d"][R_HIP]) / 2)

    shapes = np.stack(shapes)
    if len(tri_Ps) >= 2:
        root = triangulate_point(tri_Ps, tri_hips)
    else:
        root = np.median(np.stack(cam_roots), axis=0)
    return np.mean(shapes, 0) + root, np.median(shapes, 0) + root


def main(args):
    print("모델 로드 중...")
    t0 = time.perf_counter()
    estimator = setup_sam_3d_body(
        hf_repo_id="facebook/sam-3d-body-dinov3",
        detector_name="yolo_pose",
        detector_model=os.path.join(parent_dir, args.detector_model),
        local_checkpoint_path=os.path.join(parent_dir, "checkpoints/sam-3d-body-dinov3"),
    )
    sync()
    print(f"모델 로드: {time.perf_counter() - t0:.1f}s (1회성, 프레임당 시간에 미포함)\n")

    cam_int = {cam: get_cam_int_tensor(cam) for cam in CAMS}
    ext, proj = load_extrinsics()

    frames = list(range(args.start, args.start + args.num * args.step, args.step))
    records = []  # (frame, infer_per_cam{}, infer_total, merge, total)

    for fi, fnum in enumerate(frames):
        frame = f"{fnum:05d}"
        cam_outputs = {}
        infer_times = {}
        t_frame = time.perf_counter()

        for cam in CAMS:
            img_path = os.path.join(FRAMES_DIR_TPL.format(cam=cam), f"{frame}.jpg")
            if not os.path.exists(img_path):
                continue
            sync()
            t1 = time.perf_counter()
            outputs = estimator.process_one_image(
                img_path, hand_box_source="yolo_pose", cam_int=cam_int[cam])
            sync()
            infer_times[cam] = time.perf_counter() - t1
            if not outputs:
                continue
            out = outputs[0]
            kp3d = out["pred_keypoints_3d"]
            if hasattr(kp3d, "cpu"):
                kp3d = kp3d.cpu().numpy()
            kp2d = out.get("pred_keypoints_2d")
            if kp2d is not None and hasattr(kp2d, "cpu"):
                kp2d = kp2d.cpu().numpy()
            cam_outputs[cam] = {
                "kp3d": np.asarray(kp3d),
                "cam_t": np.asarray(out["pred_cam_t"], dtype=float),
                "kp2d": np.asarray(kp2d) if kp2d is not None else None,
            }

        if not cam_outputs:
            print(f"[{frame}] 검출 없음 → 스킵")
            continue

        t2 = time.perf_counter()
        merge_one_frame(cam_outputs, ext, proj)
        merge_time = time.perf_counter() - t2
        total = time.perf_counter() - t_frame

        is_warmup = fi < args.warmup
        records.append((frame, infer_times, sum(infer_times.values()), merge_time, total, is_warmup))
        tag = " (워밍업, 통계 제외)" if is_warmup else ""
        print(f"[{frame}] 총 {total*1000:7.1f}ms | 추론 {sum(infer_times.values())*1000:7.1f}ms "
              f"({', '.join(f'{c[-3:]}: {v*1000:.0f}' for c, v in infer_times.items())}) "
              f"| 병합 {merge_time*1000:.2f}ms{tag}")

    valid = [r for r in records if not r[5]]
    if not valid:
        print("측정된 프레임 없음")
        return

    totals = np.array([r[4] for r in valid]) * 1000
    infers = np.array([r[2] for r in valid]) * 1000
    merges = np.array([r[3] for r in valid]) * 1000

    print("\n" + "=" * 62)
    print(f"프레임당 처리 시간 (워밍업 {args.warmup}프레임 제외, n={len(valid)})")
    print("=" * 62)
    print(f"  3캠 추론 합계 : {infers.mean():7.1f} ± {infers.std():5.1f} ms")
    for cam in CAMS:
        ts = np.array([r[1][cam] for r in valid if cam in r[1]]) * 1000
        if len(ts):
            print(f"    - {cam}    : {ts.mean():7.1f} ± {ts.std():5.1f} ms")
    print(f"  병합(변환+삼각측량): {merges.mean():7.2f} ± {merges.std():5.2f} ms")
    print(f"  프레임 총계   : {totals.mean():7.1f} ± {totals.std():5.1f} ms"
          f"  (min {totals.min():.1f} / max {totals.max():.1f})")
    print(f"  처리 속도     : {1000/totals.mean():.2f} FPS")
    print("=" * 62)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=100, help="시작 프레임 번호")
    parser.add_argument("--num", type=int, default=20, help="측정 프레임 수")
    parser.add_argument("--step", type=int, default=1, help="프레임 간격")
    parser.add_argument("--warmup", type=int, default=3, help="통계에서 제외할 워밍업 프레임 수")
    parser.add_argument("--detector_model", type=str, default="checkpoints/yolo/yolo11m-pose.pt",
                        help="YOLO 모델 경로 (.pt 또는 .engine)")
    main(parser.parse_args())
