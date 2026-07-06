"""
SAM(series_v2) vs BodyPose3D(bodypose3d_v1) 멀티뷰 일치도 통계 비교.

각 모델별로: 프레임마다 3캠 세계좌표 스켈레톤의 쌍별 평균거리 -> 분포 요약.
(모델별 자기 키포인트 전체 사용 — 모델 내부 일관성 지표라 공정)
"""

import glob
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


def load_world_sam(json_path, cam):
    with open(json_path) as f:
        d = json.load(f)
    kp = (np.array(d["pred_keypoints_3d"]) + np.array(d["pred_cam_t"])) * 1000.0
    R, t = EXT[cam]
    return (R @ kp.T).T + t


def load_world_bp3d(json_path, cam):
    with open(json_path) as f:
        d = json.load(f)
    kp = np.array(d["pose3d_mm"])
    R, t = EXT[cam]
    return (R @ kp.T).T + t


def consistency_per_frame(run_dir, loader):
    frames = sorted({os.path.basename(p).split("_")[0]
                     for cam in CAMS
                     for p in glob.glob(os.path.join(run_dir, cam, "*_keypoints3d_000.json"))})
    result = {}
    for frame in frames:
        world = {}
        for cam in CAMS:
            p = os.path.join(run_dir, cam, f"{frame}_keypoints3d_000.json")
            if os.path.exists(p):
                world[cam] = loader(p, cam)
        if len(world) < 3:
            continue  # 3캠 프레임만 비교 (공정성)
        cams = list(world)
        dists = [np.linalg.norm(world[a] - world[b], axis=1).mean()
                 for i, a in enumerate(cams) for b in cams[i + 1:]]
        result[frame] = np.mean(dists)
    return result


def summarize(name, r):
    v = np.array(list(r.values()))
    print(f"{name:24s} n={len(v):3d}  mean {v.mean():7.0f}  median {np.median(v):7.0f}  "
          f"p90 {np.percentile(v, 90):7.0f}  min {v.min():6.0f}  max {v.max():7.0f}  (mm)")
    return r


sam = consistency_per_frame(os.path.join(ROOT, "output/series_v2"), load_world_sam)
bp = consistency_per_frame(os.path.join(ROOT, "output/bodypose3d_v1"), load_world_bp3d)

print("프레임별 3캠 세계좌표 일치도 (낮을수록 좋음, 3캠 모두 검출된 프레임만)")
print("-" * 95)
summarize("SAM 3D Body (body)", sam)
summarize("BodyPose3DNet (perf)", bp)

# 공통 프레임 직접 비교
common = sorted(set(sam) & set(bp))
if common:
    s = np.array([sam[f] for f in common])
    b = np.array([bp[f] for f in common])
    win = (s < b).sum()
    print(f"\n공통 {len(common)}프레임 직접 비교: SAM 우세 {win}, BodyPose3D 우세 {len(common)-win}")
    print(f"  공통 프레임 평균: SAM {s.mean():.0f}mm vs BodyPose3D {b.mean():.0f}mm")
