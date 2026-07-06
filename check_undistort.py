import cv2
import numpy as np
import os

# 확인할 프레임 번호

frame_num = input("확인할 프레임 번호 입력 (기본 251): ") or "251"
FRAME = "00100"

cameras = ["cam104", "cam105", "cam106"]
images = []

for cam in cameras:
    path = os.path.expanduser(f"~/frames_undistorted_{cam}/{FRAME}.jpg")
    if not os.path.exists(path):
        print(f"[{cam}] 파일 없음: {path}")
        # 빈 이미지로 대체
        images.append(np.zeros((480, 640, 3), dtype=np.uint8))
        continue

    img = cv2.imread(path)
    h, w = img.shape[:2]

    # 1920x1080으로 리사이즈 (너무 크면 화면에 안 들어가므로)
    img = cv2.resize(img, (1280, 720))

    # 카메라 이름 텍스트 추가
    cv2.putText(img, cam, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
    images.append(img)
    print(f"[{cam}] 로드 완료: {w}x{h}")

# 세로로 3개 합치기
combined = np.vstack(images)

output_path = os.path.expanduser("~/Fast-SAM-3D-Body/output/check_undistort.jpg")
os.makedirs(os.path.dirname(output_path), exist_ok=True)
cv2.imwrite(output_path, combined)
print(f"\n저장 완료: {output_path}")
print(f"Windows에서 보기: \\\\wsl$\\Ubuntu\\root\\Fast-SAM-3D-Body\\output\\check_undistort.jpg")
