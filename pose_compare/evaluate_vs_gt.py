"""
Pseudo-GT(멀티뷰 삼각측량) 대비 각 모델의 3D 정확도 평가.

기준(pseudo-GT): RTMPose 2D의 3캠 score가중 삼각측량 (rtmpose_v2/skeleton_series_tri.npz)
  - 기하학적 구속, 재투영 오차 median ~7px로 검증됨, 단안 깊이추정 불필요
비교 대상(단안 3D): SAM 3D Body(body), BodyPose3DNet(perf)
  - 카메라별 단안 추정 -> 세계좌표 변환 후 GT와 비교

공통 13관절(nose, 양 어깨/팔꿈치/손목/엉덩이/무릎/발목)로 통일.
지표:
  - Absolute MPJPE: 세계좌표 절대 오차 (깊이/스케일 포함, "방 안 어디" 정확도)
  - Root-rel MPJPE: 골반 정렬 후 (자세 형태 정확도, ROM/각도 용)
  - PA-MPJPE: Procrustes 정렬 후 (스케일·회전 제거한 순수 형태)
"""

import json
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, ROOT)

import numpy as np

CAMS = ["cam104", "cam105", "cam106"]
ext = np.load(os.path.join(ROOT, "extrinsics_4_set_secnario.npz"), allow_pickle=True)
EXT = {c: (ext[f"{c}_R"], ext[f"{c}_t"]) for c in CAMS}

COMMON = ["nose", "L-sho", "R-sho", "L-elb", "R-elb", "L-wri", "R-wri",
          "L-hip", "R-hip", "L-knee", "R-knee", "L-ank", "R-ank"]
COCO = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
MHR = [0, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
BP34 = [15, 20, 21, 22, 23, 24, 25, 1, 2, 4, 5, 7, 8]
LHIP, RHIP = 7, 8  # COMMON 내 인덱스


def to_world(kp_cam_mm, cam):
    R, t = EXT[cam]
    return (R @ kp_cam_mm.T).T + t


def load_sam(frame, cam):
    p = os.path.join(ROOT, "output/series_v2", cam, f"{frame}_keypoints3d_000.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    kp = (np.array(d["pred_keypoints_3d"]) + np.array(d["pred_cam_t"])) * 1000.0
    return to_world(kp[MHR], cam)


def load_bp(frame, cam):
    p = os.path.join(ROOT, "output/bodypose3d_v1", cam, f"{frame}_keypoints3d_000.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return to_world(np.array(d["pose3d_mm"])[BP34], cam)


def procrustes_align(S1, S2):
    """S1을 S2에 스케일+회전+이동 정렬."""
    mu1, mu2 = S1.mean(0), S2.mean(0)
    X1, X2 = S1 - mu1, S2 - mu2
    var1 = (X1 ** 2).sum()
    U, s, Vt = np.linalg.svd(X1.T @ X2)
    Z = np.eye(3)
    Z[-1, -1] = np.sign(np.linalg.det(U @ Vt))
    R = Vt.T @ Z @ U.T
    scale = s.sum() / var1
    return scale * (S1 @ R.T) + (mu2 - scale * (R @ mu1))


def evaluate(loader, name):
    gt = np.load(os.path.join(ROOT, "output/rtmpose_v2/skeleton_series_tri.npz"))
    gt_frames = list(gt["frames"])
    gt_kp = gt["keypoints"]  # (N,17,3) world mm COCO, NaN 가능

    abs_e, rel_e, pa_e = [], [], []
    per_joint = [[] for _ in COMMON]
    n_samples = 0

    for i, frame in enumerate(gt_frames):
        g = gt_kp[i][COCO]  # (13,3)
        for cam in CAMS:
            pred = loader(frame, cam)
            if pred is None:
                continue
            valid = ~np.isnan(g).any(axis=1)
            if valid.sum() < 4:
                continue
            n_samples += 1

            # Absolute
            d = np.linalg.norm(pred[valid] - g[valid], axis=1)
            abs_e.append(d.mean())

            # Root-relative (골반=엉덩이 중점) — GT 양 엉덩이가 유효할 때만
            if valid[LHIP] and valid[RHIP]:
                pr = pred - (pred[LHIP] + pred[RHIP]) / 2
                gr = g - (g[LHIP] + g[RHIP]) / 2
                dr = np.linalg.norm(pr[valid] - gr[valid], axis=1)
                rel_e.append(dr.mean())
                for j in np.where(valid)[0]:
                    per_joint[j].append(np.linalg.norm(pr[j] - gr[j]))

            # PA (모든 관절 유효할 때만)
            if valid.all():
                aligned = procrustes_align(pred, g)
                pa_e.append(np.linalg.norm(aligned - g, axis=1).mean())

    print(f"\n[{name}]  (샘플 {n_samples} = 프레임×카메라)")
    print(f"  Absolute MPJPE : {np.mean(abs_e):7.0f} mm  (median {np.median(abs_e):.0f})")
    print(f"  Root-rel MPJPE : {np.mean(rel_e):7.0f} mm  (median {np.median(rel_e):.0f})")
    print(f"  PA-MPJPE       : {np.mean(pa_e):7.0f} mm  (n={len(pa_e)})")
    return per_joint


print("=" * 64)
print("Pseudo-GT = RTMPose 3캠 삼각측량 (재투영 median 7px로 검증)")
print("공통 13관절 기준, 단위 mm")
print("=" * 64)
sam_pj = evaluate(load_sam, "SAM 3D Body (body 경로)")
bp_pj = evaluate(load_bp, "BodyPose3DNet (performance)")

print("\n" + "=" * 64)
print("관절별 Root-rel MPJPE (형태 오차, mm) — 다리가 더 나쁜지 확인")
print("=" * 64)
print(f"{'관절':10s} {'SAM':>8s} {'BodyPose3D':>12s}")
for j, name in enumerate(COMMON):
    s = np.mean(sam_pj[j]) if sam_pj[j] else float("nan")
    b = np.mean(bp_pj[j]) if bp_pj[j] else float("nan")
    print(f"{name:10s} {s:8.0f} {b:12.0f}")
