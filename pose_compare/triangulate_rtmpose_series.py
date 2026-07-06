"""
RTMPose 2D 결과를 score 가중 DLT 삼각측량해 3D 스켈레톤 시리얼 생성 + 품질 평가.

- 관절별로 score >= thr 인 카메라만 사용 (최소 2캠, 미달 시 NaN)
- DLT 각 행에 score 가중치 적용
- 평가: 재투영 오차, 뼈 길이 시간 안정성/좌우 대칭 (SAM 시리얼과 비교 가능 지표)

출력: output/rtmpose_v1/skeleton_series_tri.npz / .json
"""

import argparse
import glob
import json
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, ROOT)

import numpy as np

from cam_intrinsics import INTRINSICS

CAMS = ["cam104", "cam105", "cam106"]
NUM_KP = 17  # COCO

# COCO17: 0nose 1Leye 2Reye 3Lear 4Rear 5Lsho 6Rsho 7Lelb 8Relb
#         9Lwri 10Rwri 11Lhip 12Rhip 13Lknee 14Rknee 15Lank 16Rank
BONES = {
    "shoulder": (5, 6), "hip_width": (11, 12),
    "thigh_L": (11, 13), "thigh_R": (12, 14),
    "shin_L": (13, 15), "shin_R": (14, 16),
    "uarm_L": (5, 7), "uarm_R": (6, 8),
    "farm_L": (7, 9), "farm_R": (8, 10),
}


def projection_matrices():
    d = np.load(os.path.join(ROOT, "extrinsics_4_set_secnario.npz"), allow_pickle=True)
    P, ext = {}, {}
    for cam in CAMS:
        R, t = d[f"{cam}_R"], d[f"{cam}_t"]
        R_cw, t_cw = R.T, -R.T @ t
        P[cam] = INTRINSICS[cam]["camera_matrix"] @ np.hstack([R_cw, t_cw.reshape(3, 1)])
        ext[cam] = (R, t)
    return P, ext


def triangulate_weighted(Ps, pts2d, weights):
    A = []
    for P, (x, y), w in zip(Ps, pts2d, weights):
        A.append(w * (x * P[2] - P[0]))
        A.append(w * (y * P[2] - P[1]))
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    return X[:3] / X[3]


def main(args):
    run_dir = os.path.join(ROOT, "output", args.run_name)
    P, _ = projection_matrices()

    frames = sorted({os.path.basename(p).split("_")[0]
                     for cam in CAMS
                     for p in glob.glob(os.path.join(run_dir, cam, "*_keypoints3d_000.json"))})
    print(f"{len(frames)} 프레임 발견")

    out_frames, series, n_cams_used = [], [], []
    reproj_errs = []

    for frame in frames:
        cams_data = {}
        for cam in CAMS:
            p = os.path.join(run_dir, cam, f"{frame}_keypoints3d_000.json")
            if os.path.exists(p):
                with open(p) as f:
                    d = json.load(f)
                cams_data[cam] = (np.array(d["pred_keypoints_2d"]), np.array(d["conf"]))
        if len(cams_data) < 2:
            continue

        kp3d = np.full((NUM_KP, 3), np.nan)
        for j in range(NUM_KP):
            Ps, pts, ws = [], [], []
            for cam, (kp2d, conf) in cams_data.items():
                if conf[j] >= args.thr:
                    Ps.append(P[cam])
                    pts.append(kp2d[j])
                    ws.append(conf[j])
            if len(Ps) < 2:
                continue

            # 아웃라이어 제거: 재투영 오차가 큰 카메라를 빼며 재시도
            while True:
                X = triangulate_weighted(Ps, pts, ws)
                errs = []
                for Pm, pt in zip(Ps, pts):
                    uvw = Pm @ np.append(X, 1.0)
                    errs.append(np.linalg.norm(uvw[:2] / uvw[2] - pt))
                errs = np.array(errs)
                if errs.max() <= args.max_reproj or len(Ps) <= 2:
                    break
                worst = int(errs.argmax())
                Ps.pop(worst); pts.pop(worst); ws.pop(worst)

            # 2캠으로도 재투영이 크게 틀어지면 신뢰 불가 -> NaN
            if errs.max() > args.max_reproj:
                continue
            kp3d[j] = X
            reproj_errs.extend(errs.tolist())

        out_frames.append(frame)
        series.append(kp3d)
        n_cams_used.append(len(cams_data))

    series = np.stack(series)  # (N,17,3) mm, NaN 포함 가능
    np.savez_compressed(
        os.path.join(run_dir, "skeleton_series_tri.npz"),
        frames=np.array(out_frames), keypoints=series,
        num_cams=np.array(n_cams_used))
    with open(os.path.join(run_dir, "skeleton_series_tri.json"), "w") as f:
        json.dump({"method": "score-weighted DLT triangulation",
                   "format": "coco17", "unit": "mm",
                   "frames": out_frames,
                   "keypoints_world_mm": series.tolist()}, f)
    print(f"저장: {run_dir}/skeleton_series_tri.npz  shape {series.shape}")

    # ===== 품질 지표 =====
    re = np.array(reproj_errs)
    print(f"\n재투영 오차: mean {re.mean():.1f}px, median {np.median(re):.1f}px, p90 {np.percentile(re,90):.1f}px")

    print(f"\n뼈 길이 (n={len(series)}프레임, NaN 제외):")
    for name, (a, b) in BONES.items():
        L = np.linalg.norm(series[:, a] - series[:, b], axis=1)
        L = L[~np.isnan(L)]
        if len(L):
            print(f"  {name:10s} {L.mean():6.0f} ± {L.std():5.0f} mm  (n={len(L)})")

    pel = (series[:, 11] + series[:, 12]) / 2
    z = pel[:, 2][~np.isnan(pel[:, 2])]
    print(f"\n골반 높이(Z): mean {z.mean():.0f}mm, std {z.std():.0f}mm")
    nan_rate = np.isnan(series[:, :, 0]).mean()
    print(f"NaN(삼각측량 불가 관절) 비율: {nan_rate*100:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="rtmpose_v1")
    parser.add_argument("--thr", type=float, default=0.4, help="관절 score 임계값")
    parser.add_argument("--max_reproj", type=float, default=30.0,
                        help="허용 재투영 오차(px) — 초과 카메라 제거/관절 기각")
    main(parser.parse_args())
