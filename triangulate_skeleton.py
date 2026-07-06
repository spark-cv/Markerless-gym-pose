import numpy as np
import json
import os
import glob
import sys
import cv2

# ============================================================
# 카메라 파라미터
# ============================================================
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
    d = np.load(path, allow_pickle=True)
    extrinsics = {}
    for cam in ["cam104", "cam105", "cam106"]:
        R = d[f"{cam}_R"]
        t = d[f"{cam}_t"]
        # 세계->카메라 변환 행렬 P = K @ [R | t]
        # extrinsic의 R,t가 카메라 위치(세계좌표)라면 역변환 필요
        # R_cw = R.T, t_cw = -R.T @ t
        R_cw = R.T
        t_cw = -R.T @ t
        extrinsics[cam] = {"R": R_cw, "t": t_cw}
    return extrinsics

def get_projection_matrix(K, R, t):
    """P = K @ [R | t]"""
    Rt = np.hstack([R, t.reshape(3, 1)])
    return K @ Rt

def triangulate_points(proj_matrices, points_2d):
    """
    DLT 삼각측량
    proj_matrices: list of (3,4) projection matrices
    points_2d: list of (N, 2) 2D points
    returns: (N, 3) 3D points
    """
    N = points_2d[0].shape[0]
    points_3d = []

    for i in range(N):
        A = []
        for P, pt in zip(proj_matrices, points_2d):
            x, y = pt[i]
            A.append(x * P[2] - P[0])
            A.append(y * P[2] - P[1])
        A = np.array(A)
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        X = X / X[3]
        points_3d.append(X[:3])

    return np.array(points_3d)

def triangulate_skeleton(run_dir, frame="00100"):
    extrinsics_path = os.path.expanduser("~/Fast-SAM-3D-Body/extrinsics_4_set_secnario.npz")
    extrinsics = load_extrinsics(extrinsics_path)

    proj_matrices = []
    all_kp2d = []
    cam_list = []

    for cam in ["cam104", "cam105", "cam106"]:
        json_path = os.path.join(run_dir, cam, f"{frame}_keypoints3d_000.json")
        if not os.path.exists(json_path):
            print(f"[{cam}] 파일 없음 → 스킵")
            continue

        with open(json_path) as f:
            data = json.load(f)

        if "pred_keypoints_2d" not in data:
            print(f"[{cam}] pred_keypoints_2d 없음 → 스킵")
            continue

        kp2d = np.array(data["pred_keypoints_2d"])  # (70, 2)
        K = INTRINSICS[cam]
        R = extrinsics[cam]["R"]
        t = extrinsics[cam]["t"]
        P = get_projection_matrix(K, R, t)

        proj_matrices.append(P)
        all_kp2d.append(kp2d)
        cam_list.append(cam)
        print(f"[{cam}] 2D 키포인트 {kp2d.shape[0]}개 로드")

    if len(proj_matrices) < 2:
        print("ERROR: 최소 2개 카메라 필요")
        return

    # 삼각측량
    points_3d = triangulate_points(proj_matrices, all_kp2d)
    print(f"\n삼각측량 완료: {points_3d.shape}")
    print(f"3D 좌표 mean: {points_3d.mean(axis=0).round(1)} mm")
    print(f"3D 좌표 범위 x: [{points_3d[:,0].min():.0f}, {points_3d[:,0].max():.0f}]")
    print(f"3D 좌표 범위 y: [{points_3d[:,1].min():.0f}, {points_3d[:,1].max():.0f}]")
    print(f"3D 좌표 범위 z: [{points_3d[:,2].min():.0f}, {points_3d[:,2].max():.0f}]")

    # 저장
    out_path = os.path.join(run_dir, f"{frame}_triangulated_skeleton.json")
    with open(out_path, "w") as f:
        json.dump({
            "frame": frame,
            "method": "triangulation",
            "num_cameras": len(cam_list),
            "cameras_used": cam_list,
            "keypoints_3d_world_mm": points_3d.tolist(),
        }, f, indent=2)

    print(f"\n저장 완료: {out_path}")
    return points_3d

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

    triangulate_skeleton(run_dir, frame=frame)
