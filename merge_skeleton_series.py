"""
배치 추론 결과(run_dir/cam10x/*_keypoints3d_000.json)를 프레임별로 병합하여
하나의 스켈레톤 시리얼을 만든다.

일그러짐 방지를 위해 카메라별 좌표를 통일한 뒤 병합한다:
  1) 각 카메라 스켈레톤을 골반(엉덩이 11,12 중점) 기준 상대좌표로 정렬
  2) 상대좌표(형태)만 mean/median 병합 -> 위치 불일치가 형태를 깨지 않음
  3) 골반 세계좌표는 2D 키포인트 삼각측량으로 결정 (불가 시 카메라별 골반 median)

Usage:
  python merge_skeleton_series.py <run_dir>
출력:
  <run_dir>/skeleton_series.npz          (frames, mean, median, num_cams, root, root_source)
  <run_dir>/skeleton_series_mean.json
  <run_dir>/skeleton_series_median.json
"""

import glob
import json
import os
import sys

import numpy as np

EXTRINSICS_PATH = os.path.expanduser("~/Fast-SAM-3D-Body/extrinsics_4_set_secnario.npz")
CAMS = ["cam104", "cam105", "cam106"]
# MHR70 인덱스: 9=left_hip, 10=right_hip (sam_3d_body/metadata/mhr70.py)
L_HIP, R_HIP = 9, 10

# intrinsics (cam_intrinsics.py와 동일해야 함)
# 프레임은 newCameraMatrix=원본 K로 undistort된 이미지 기준
INTRINSICS = {
    "cam104": np.array([
        [2.3180774188916334e+03, 0., 1.9159505726899624e+03],
        [0., 2.3146583843298572e+03, 1.0770475131019089e+03],
        [0., 0., 1.]
    ]),
    "cam105": np.array([
        [2.2964102884352205e+03, 0., 1.8933880340028275e+03],
        [0., 2.2936954479313008e+03, 1.0821122261559974e+03],
        [0., 0., 1.]
    ]),
    "cam106": np.array([
        [2.3837186103533672e+03, 0., 1.9868073110615101e+03],
        [0., 2.3826515950201829e+03, 1.0935062758772856e+03],
        [0., 0., 1.]
    ]),
}


def load_extrinsics(path):
    """npz의 R,t는 카메라 포즈(카메라->세계)."""
    d = np.load(path, allow_pickle=True)
    return {cam: {"R": d[f"{cam}_R"], "t": d[f"{cam}_t"]} for cam in CAMS}


def projection_matrices(extrinsics):
    """세계->픽셀 투영행렬 P = K @ [R_cw | t_cw] (포즈의 역변환)."""
    P = {}
    for cam in CAMS:
        R, t = extrinsics[cam]["R"], extrinsics[cam]["t"]
        R_cw = R.T
        t_cw = -R.T @ t
        P[cam] = INTRINSICS[cam] @ np.hstack([R_cw, t_cw.reshape(3, 1)])
    return P


def triangulate_point(Ps, pts2d):
    """DLT로 단일 3D점 삼각측량. Ps: (3,4) 리스트, pts2d: (2,) 리스트"""
    A = []
    for P, (x, y) in zip(Ps, pts2d):
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    return X[:3] / X[3]


def collect_frames(run_dir):
    frames = set()
    for cam in CAMS:
        for p in glob.glob(os.path.join(run_dir, cam, "*_keypoints3d_000.json")):
            frames.add(os.path.basename(p).split("_")[0])
    return sorted(frames)


def merge_series(run_dir):
    extrinsics = load_extrinsics(EXTRINSICS_PATH)
    proj = projection_matrices(extrinsics)
    frames = collect_frames(run_dir)
    if not frames:
        print("ERROR: keypoints3d 파일 없음")
        sys.exit(1)
    print(f"{len(frames)} 프레임 발견 ({frames[0]}..{frames[-1]})")

    out_frames, means, medians, num_cams, roots, root_sources = [], [], [], [], [], []

    for frame in frames:
        shapes = []        # 골반 기준 상대좌표 (형태)
        cam_roots = []     # 카메라별 골반 세계좌표
        tri_Ps, tri_hips = [], []

        for cam in CAMS:
            json_path = os.path.join(run_dir, cam, f"{frame}_keypoints3d_000.json")
            if not os.path.exists(json_path):
                continue
            with open(json_path) as f:
                data = json.load(f)
            kp3d = np.array(data["pred_keypoints_3d"])       # (70,3) m
            cam_t = np.array(data["pred_cam_t"])              # (3,) m
            kp_cam = (kp3d + cam_t) * 1000.0                  # mm, 카메라 좌표
            R, t = extrinsics[cam]["R"], extrinsics[cam]["t"]
            kp_world = (R @ kp_cam.T).T + t                   # mm, 세계 좌표

            pelvis = (kp_world[L_HIP] + kp_world[R_HIP]) / 2
            shapes.append(kp_world - pelvis)                  # 좌표 통일: 골반 원점
            cam_roots.append(pelvis)

            # 삼각측량용 2D 골반 (엉덩이 중점 픽셀)
            if "pred_keypoints_2d" in data:
                kp2d = np.array(data["pred_keypoints_2d"])
                tri_Ps.append(proj[cam])
                tri_hips.append((kp2d[L_HIP] + kp2d[R_HIP]) / 2)

        if not shapes:
            continue

        shapes = np.stack(shapes, axis=0)                     # (n_cam, 70, 3)

        # 통일된 골반 세계좌표: 삼각측량 우선, 안 되면 카메라별 골반의 median
        if len(tri_Ps) >= 2:
            root = triangulate_point(tri_Ps, tri_hips)
            root_source = "triangulation"
        else:
            root = np.median(np.stack(cam_roots), axis=0)
            root_source = "median_cam_root"

        out_frames.append(frame)
        means.append(np.mean(shapes, axis=0) + root)
        medians.append(np.median(shapes, axis=0) + root)
        num_cams.append(len(shapes))
        roots.append(root)
        root_sources.append(root_source)

    means = np.stack(means)
    medians = np.stack(medians)
    num_cams = np.array(num_cams)
    roots = np.stack(roots)

    npz_path = os.path.join(run_dir, "skeleton_series.npz")
    np.savez_compressed(
        npz_path,
        frames=np.array(out_frames),
        mean=means,
        median=medians,
        num_cams=num_cams,
        root=roots,
        root_source=np.array(root_sources),
    )
    print(f"저장: {npz_path}  (mean/median shape: {means.shape})")

    for method, arr in [("mean", means), ("median", medians)]:
        json_path = os.path.join(run_dir, f"skeleton_series_{method}.json")
        with open(json_path, "w") as f:
            json.dump({
                "method": f"{method} (pelvis-aligned shape + triangulated root)",
                "num_frames": len(out_frames),
                "frames": out_frames,
                "num_cams_per_frame": num_cams.tolist(),
                "root_source_per_frame": root_sources,
                "keypoints_world_mm": arr.tolist(),
            }, f)
        print(f"저장: {json_path}")

    for n in sorted(set(num_cams.tolist())):
        print(f"  {n}캠 병합 프레임: {(num_cams == n).sum()}")
    n_tri = sum(1 for s in root_sources if s == "triangulation")
    print(f"  골반 삼각측량 프레임: {n_tri}/{len(root_sources)}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_dir = sys.argv[1]
    else:
        candidates = sorted(glob.glob(os.path.expanduser("~/Fast-SAM-3D-Body/output/series_*")))
        if not candidates:
            print("ERROR: run_dir 지정 필요")
            sys.exit(1)
        run_dir = candidates[-1]
    print(f"run_dir: {run_dir}")
    merge_series(run_dir)
