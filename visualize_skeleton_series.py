"""
skeleton_series.npz 시리얼 검증용 시각화.
- 골반(엉덩이 중점) 궤적 (mean vs median)
- 샘플 프레임 스켈레톤
- 프레임별 mean/median 차이 (카메라 간 불일치 지표)

Usage: python visualize_skeleton_series.py <run_dir>
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def set_axes_equal(ax, kp):
    """x/y/z 축 범위를 동일하게 맞춰 스켈레톤이 일그러지지 않게 한다."""
    center = (kp.max(axis=0) + kp.min(axis=0)) / 2
    half = (kp.max(axis=0) - kp.min(axis=0)).max() / 2
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect([1, 1, 1])


# MHR70 인덱스 (sam_3d_body/metadata/mhr70.py 기준)
# 0:nose 1:Leye 2:Reye 3:Lear 4:Rear 5:Lshoulder 6:Rshoulder 7:Lelbow 8:Relbow
# 9:Lhip 10:Rhip 11:Lknee 12:Rknee 13:Lankle 14:Rankle
# 15,16:Ltoes 17:Lheel 18,19:Rtoes 20:Rheel 41:Rwrist 62:Lwrist 69:neck
BODY_CONNECTIONS = [
    # 얼굴
    (0, 1), (0, 2), (1, 3), (2, 4),
    # 목-어깨
    (69, 5), (69, 6), (0, 69),
    # 팔 (어깨-팔꿈치-손목)
    (5, 7), (6, 8), (7, 62), (8, 41),
    # 몸통
    (5, 9), (6, 10), (9, 10),
    # 다리 (엉덩이-무릎-발목)
    (9, 11), (10, 12), (11, 13), (12, 14),
    # 발 (발목-뒤꿈치/발가락)
    (13, 17), (14, 20), (13, 15), (14, 18),
]


def main(run_dir):
    d = np.load(os.path.join(run_dir, "skeleton_series.npz"))
    frames = d["frames"]
    mean_kp = d["mean"]      # (N, 70, 3)
    median_kp = d["median"]
    print(f"{len(frames)} frames ({frames[0]}..{frames[-1]})")

    pelvis_mean = (mean_kp[:, 9] + mean_kp[:, 10]) / 2
    pelvis_median = (median_kp[:, 9] + median_kp[:, 10]) / 2
    disagree = np.linalg.norm(mean_kp - median_kp, axis=2).mean(axis=1)  # (N,)

    fig = plt.figure(figsize=(18, 10))

    # 1) 골반 궤적 top-view
    ax = fig.add_subplot(231)
    ax.plot(pelvis_mean[:, 0], pelvis_mean[:, 1], "b-", lw=0.8, label="mean")
    ax.plot(pelvis_median[:, 0], pelvis_median[:, 1], "r-", lw=0.8, label="median")
    ax.set_title("Pelvis trajectory (top view, XY)")
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
    ax.legend(); ax.axis("equal")

    # 2) 골반 높이(Z) 시계열
    ax = fig.add_subplot(232)
    ax.plot(pelvis_mean[:, 2], "b-", lw=0.8, label="mean")
    ax.plot(pelvis_median[:, 2], "r-", lw=0.8, label="median")
    ax.set_title("Pelvis Z over frames")
    ax.set_xlabel("frame idx"); ax.set_ylabel("Z (mm)")
    ax.legend()

    # 3) mean/median 불일치
    ax = fig.add_subplot(233)
    ax.plot(disagree, "k-", lw=0.8)
    ax.set_title("mean vs median gap (avg over 70 kps)")
    ax.set_xlabel("frame idx"); ax.set_ylabel("mm")

    # 4-6) 샘플 스켈레톤 3개 (median)
    sample_idx = [0, len(frames) // 2, len(frames) - 1]
    for k, si in enumerate(sample_idx):
        ax = fig.add_subplot(2, 3, 4 + k, projection="3d")
        kp = median_kp[si]
        ax.scatter(kp[:, 0], kp[:, 1], kp[:, 2], c="lightblue", s=8, alpha=0.4)
        for i, j in BODY_CONNECTIONS:
            ax.plot([kp[i, 0], kp[j, 0]], [kp[i, 1], kp[j, 1]], [kp[i, 2], kp[j, 2]], "b-", lw=1.5)
        set_axes_equal(ax, kp)
        ax.set_title(f"median skeleton @ frame {frames[si]}")

    out_path = os.path.join(run_dir, "skeleton_series_vis.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    print(f"저장: {out_path}")
    print(f"mean/median gap: avg {disagree.mean():.0f} mm, max {disagree.max():.0f} mm (frame {frames[disagree.argmax()]})")


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Fast-SAM-3D-Body/output/series_full")
    main(run_dir)
