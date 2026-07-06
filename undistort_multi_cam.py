import cv2
import numpy as np
import os
import glob
from tqdm import tqdm

# === 카메라 파라미터 ===
CAMERAS = {
    "cam104": {
        "camera_matrix": np.array([
            [2.3180774188916334e+03, 0., 1.9159505726899624e+03],
            [0., 2.3146583843298572e+03, 1.0770475131019089e+03],
            [0., 0., 1.]
        ]),
        "dist_coeffs": np.array([
            3.6364814710061690e+00, 6.5826334498156802e-01,
            9.2649886849708877e-05, -9.6701394331097812e-05,
            -4.6789450605766225e-02, 4.0748641803503372e+00,
            2.1032794259021754e+00, -3.8727555499822652e-02,
            0., 0., 0., 0., 0., 0.
        ])
    },
    "cam105": {
        "camera_matrix": np.array([
            [2.2964102884352205e+03, 0., 1.8933880340028275e+03],
            [0., 2.2936954479313008e+03, 1.0821122261559974e+03],
            [0., 0., 1.]
        ]),
        "dist_coeffs": np.array([
            3.0194636830203221e+00, 2.5880530031750537e-01,
            1.2089823505004489e-04, 9.9285560074198346e-05,
            -7.0183826650159140e-02, 3.4619832734534524e+00,
            1.4408413530213104e+00, -1.6991806580962246e-01,
            0., 0., 0., 0., 0., 0.
        ])
    },
    "cam106": {
        "camera_matrix": np.array([
            [2.3837186103533672e+03, 0., 1.9868073110615101e+03],
            [0., 2.3826515950201829e+03, 1.0935062758772856e+03],
            [0., 0., 1.]
        ]),
        "dist_coeffs": np.array([
            5.0691133250374820e+00, 4.0051777937706463e+00,
            1.8554969319707737e-04, -1.0810762359125664e-04,
            3.1612593908535508e-01, 5.4937335761530308e+00,
            6.1055726685443368e+00, 1.5097078423713950e+00,
            0., 0., 0., 0., 0., 0.
        ])
    }
}

def undistort_camera(cam_id, params):
    input_folder = os.path.expanduser(f"~/frames_{cam_id}")
    output_folder = os.path.expanduser(f"~/frames_undistorted_{cam_id}")

    if not os.path.exists(input_folder):
        print(f"[{cam_id}] 입력 폴더 없음: {input_folder} → 스킵")
        return

    os.makedirs(output_folder, exist_ok=True)
    image_files = sorted(glob.glob(os.path.join(input_folder, "*.jpg")))

    if len(image_files) == 0:
        print(f"[{cam_id}] 이미지 없음 → 스킵")
        return

    print(f"\n[{cam_id}] {len(image_files)}개 프레임 처리 시작...")

    sample = cv2.imread(image_files[0])
    h, w = sample.shape[:2]

    # 새 카메라 행렬 = 원본 K (focal/주점 보존, 크롭 없음)
    # getOptimalNewCameraMatrix를 쓰면 보정 후 유효 K가 바뀌어
    # (비등방 fx/fy 포함) 추론·삼각측량에 쓰는 K와 어긋난다.
    map1, map2 = cv2.initUndistortRectifyMap(
        params["camera_matrix"], params["dist_coeffs"], None,
        params["camera_matrix"], (w, h), cv2.CV_16SC2
    )

    for img_path in tqdm(image_files, desc=cam_id):
        img = cv2.imread(img_path)
        undistorted = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
        out_path = os.path.join(output_folder, os.path.basename(img_path))
        cv2.imwrite(out_path, undistorted)

    print(f"[{cam_id}] 완료! → {output_folder}")

# 전체 실행 (import 시 실행되지 않도록 가드)
if __name__ == "__main__":
    for cam_id, params in CAMERAS.items():
        undistort_camera(cam_id, params)

    print("\n전체 완료!")
