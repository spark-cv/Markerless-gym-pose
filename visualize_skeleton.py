import numpy as np
import json
import os
import glob
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# MHR70 키포인트 인덱스 (sam_3d_body/metadata/mhr70.py 기준)
# 0:nose, 1:left_eye, 2:right_eye, 3:left_ear, 4:right_ear
# 5:left_shoulder, 6:right_shoulder, 7:left_elbow, 8:right_elbow
# 9:left_hip, 10:right_hip, 11:left_knee, 12:right_knee
# 13:left_ankle, 14:right_ankle, 15,16:left_toes, 17:left_heel
# 18,19:right_toes, 20:right_heel, 41:right_wrist, 62:left_wrist, 69:neck

def set_axes_equal(ax, kp):
    """x/y/z 축 범위를 동일하게 맞춰 스켈레톤이 일그러지지 않게 한다."""
    center = (kp.max(axis=0) + kp.min(axis=0)) / 2
    half = (kp.max(axis=0) - kp.min(axis=0)).max() / 2
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect([1, 1, 1])


BODY_CONNECTIONS = [
    # 얼굴
    (0, 1), (0, 2), (1, 3), (2, 4),
    # 목-어깨
    (69, 5), (69, 6), (0, 69),
    # 팔 (어깨-팔꿈치-손목)
    (5, 7), (6, 8),
    (7, 62), (8, 41),
    # 몸통
    (5, 9), (6, 10),
    (9, 10),
    # 다리 (엉덩이-무릎-발목)
    (9, 11), (10, 12),
    (11, 13), (12, 14),
    # 발 (발목-뒤꿈치/발가락)
    (13, 17), (14, 20), (13, 15), (14, 18),
]

def visualize(run_dir, frame="00100"):
    merged_path = os.path.join(run_dir, f"{frame}_merged_skeleton_mean.json")
    if not os.path.exists(merged_path):
        print(f"파일 없음: {merged_path}")
        return

    with open(merged_path) as f:
        data = json.load(f)

    merged = np.array(data["merged_keypoints_world_mm"])
    per_cam = data["per_camera_keypoints_world_mm"]

    fig = plt.figure(figsize=(16, 8))

    # 왼쪽: 카메라별 비교
    ax1 = fig.add_subplot(121, projection='3d')
    colors = {'cam104': 'red', 'cam105': 'green', 'cam106': 'blue'}

    for cam, kp in per_cam.items():
        kp = np.array(kp)
        ax1.scatter(kp[:, 0], kp[:, 1], kp[:, 2],
                   c=colors[cam], s=10, alpha=0.5, label=cam)

    ax1.scatter(merged[:, 0], merged[:, 1], merged[:, 2],
               c='black', s=30, alpha=1.0, label='merged')
    all_kp = np.concatenate([np.array(k) for k in per_cam.values()] + [merged])
    set_axes_equal(ax1, all_kp)
    ax1.set_title('카메라별 비교')
    ax1.legend()
    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')

    # 오른쪽: merged 스켈레톤 (body만)
    ax2 = fig.add_subplot(122, projection='3d')

    # body joints만 표시 (0-16, 63-69)
    body_idx = list(range(17)) + list(range(63, 70))
    body_kp = merged[body_idx]

    ax2.scatter(merged[:, 0], merged[:, 1], merged[:, 2],
               c='lightblue', s=10, alpha=0.3)
    ax2.scatter(body_kp[:, 0], body_kp[:, 1], body_kp[:, 2],
               c='blue', s=40)

    for i, j in BODY_CONNECTIONS:
        if i < len(merged) and j < len(merged):
            ax2.plot([merged[i, 0], merged[j, 0]],
                    [merged[i, 1], merged[j, 1]],
                    [merged[i, 2], merged[j, 2]], 'b-', linewidth=2)

    set_axes_equal(ax2, merged)
    ax2.set_title('Merged 스켈레톤')
    ax2.set_xlabel('X (mm)')
    ax2.set_ylabel('Y (mm)')
    ax2.set_zlabel('Z (mm)')

    out_path = os.path.join(run_dir, f"{frame}_skeleton_vis.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"저장 완료: {out_path}")
    plt.close()

if __name__ == "__main__":
    output_base = os.path.expanduser("~/Fast-SAM-3D-Body/output")
    run_dirs = sorted(glob.glob(os.path.join(output_base, "2*")))
    run_dir = run_dirs[-1]
    frame = sys.argv[1] if len(sys.argv) > 1 else "00100"

    print(f"run_dir: {run_dir}")
    visualize(run_dir, frame=frame)
