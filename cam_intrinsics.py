# cam_intrinsics.py
# 카메라별 intrinsic 파라미터 모음
# demo_human.py와 같은 폴더에 넣어두세요
#
# 주의: 입력 프레임은 undistort_multi_cam.py로 왜곡 보정하되
# newCameraMatrix=원본 K 로 리매핑한 이미지여야 한다.
# (그래야 보정 후 이미지의 유효 intrinsics가 아래 원본 K와 일치)

import numpy as np
import torch

INTRINSICS = {
    "cam104": {
        "camera_matrix": np.array([
            [2.3180774188916334e+03, 0., 1.9159505726899624e+03],
            [0., 2.3146583843298572e+03, 1.0770475131019089e+03],
            [0., 0., 1.]
        ])
    },
    "cam105": {
        "camera_matrix": np.array([
            [2.2964102884352205e+03, 0., 1.8933880340028275e+03],
            [0., 2.2936954479313008e+03, 1.0821122261559974e+03],
            [0., 0., 1.]
        ])
    },
    "cam106": {
        "camera_matrix": np.array([
            [2.3837186103533672e+03, 0., 1.9868073110615101e+03],
            [0., 2.3826515950201829e+03, 1.0935062758772856e+03],
            [0., 0., 1.]
        ])
    },
}

def get_cam_int_tensor(camera_id):
    """카메라 ID로 intrinsic 텐서 반환"""
    if camera_id not in INTRINSICS:
        print(f"[WARNING] {camera_id} 없음, FOV estimator 사용")
        return None
    cam_matrix = INTRINSICS[camera_id]["camera_matrix"]
    return torch.tensor(cam_matrix, dtype=torch.float32).unsqueeze(0)
