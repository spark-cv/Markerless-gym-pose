import numpy as np
import json
import os
import glob
import sys

EXTRINSICS_PATH = os.path.expanduser("~/Fast-SAM-3D-Body/extrinsics_4_set_secnario.npz")

def load_extrinsics(path):
    d = np.load(path, allow_pickle=True)
    extrinsics = {}
    for cam in ["cam104", "cam105", "cam106"]:
        extrinsics[cam] = {
            "R": d[f"{cam}_R"],
            "t": d[f"{cam}_t"],
        }
    return extrinsics

def merge_skeletons(run_dir, frame="00100", method="mean"):
    extrinsics = load_extrinsics(EXTRINSICS_PATH)
    world_keypoints = []
    cam_list = []

    for cam in ["cam104", "cam105", "cam106"]:
        json_path = os.path.join(run_dir, cam, f"{frame}_keypoints3d_000.json")
        if not os.path.exists(json_path):
            print(f"[{cam}] 파일 없음 → 스킵")
            continue

        with open(json_path) as f:
            data = json.load(f)

        kp3d = np.array(data["pred_keypoints_3d"])   # (70, 3) 미터 단위 상대좌표
        cam_t = np.array(data["pred_cam_t"])          # (3,) 미터 단위

        # 카메라 좌표계 실제 3D (미터 -> mm)
        kp_cam = (kp3d + cam_t) * 1000.0

        R = extrinsics[cam]["R"]
        t = extrinsics[cam]["t"]

        # 카메라 좌표 -> 세계 좌표
        kp_world = (R @ kp_cam.T).T + t
        world_keypoints.append(kp_world)
        cam_list.append(cam)
        print(f"[{cam}] mean world pos: {kp_world.mean(axis=0).round(0)}")

    if len(world_keypoints) == 0:
        print("ERROR: 키포인트 없음")
        return

    world_keypoints_arr = np.stack(world_keypoints, axis=0)

    if method == "mean":
        merged = np.mean(world_keypoints_arr, axis=0)
    else:
        merged = np.median(world_keypoints_arr, axis=0)

    print(f"\n통합 스켈레톤 ({method}): {merged.shape}")
    print(f"merged mean pos: {merged.mean(axis=0).round(0)}")

    out_path = os.path.join(run_dir, f"{frame}_merged_skeleton_{method}.json")
    with open(out_path, "w") as f:
        json.dump({
            "frame": frame,
            "method": method,
            "num_cameras": len(cam_list),
            "cameras_used": cam_list,
            "merged_keypoints_world_mm": merged.tolist(),
            "per_camera_keypoints_world_mm": {
                cam: world_keypoints[i].tolist()
                for i, cam in enumerate(cam_list)
            }
        }, f, indent=2)

    print(f"저장 완료: {out_path}")
    return merged

if __name__ == "__main__":
    output_base = os.path.expanduser("~/Fast-SAM-3D-Body/output")
    run_dirs = sorted(glob.glob(os.path.join(output_base, "2*")))

    if not run_dirs:
        print("ERROR: output 폴더에 실행 결과 없음")
        sys.exit(1)

    run_dir = run_dirs[-1]
    frame = sys.argv[1] if len(sys.argv) > 1 else "00100"

    print(f"run_dir: {run_dir}")
    print(f"frame: {frame}")
    print("=" * 50)

    merge_skeletons(run_dir, frame=frame, method="mean")
    merge_skeletons(run_dir, frame=frame, method="median")
