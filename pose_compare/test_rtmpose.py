import os, sys, cv2
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(THIS_DIR, ".."))

from rtmlib import Body, draw_skeleton

# mode: 'performance'(rtmpose-m급) / 'balanced' / 'lightweight'
body = Body(mode='performance', backend='onnxruntime', device='cuda')

img = cv2.imread(os.path.expanduser("~/frames_undistorted_cam105/00251.jpg"))
keypoints, scores = body(img)   # keypoints: (사람수, 17, 2), scores: (사람수, 17)
print("사람 수:", keypoints.shape[0], "| 키포인트:", keypoints.shape)
print("scores 평균:", scores[0].mean().round(3))

vis = draw_skeleton(img.copy(), keypoints, scores, kpt_thr=0.3)
cv2.imwrite(os.path.join(THIS_DIR, "out", "rtmpose_00251.jpg"), vis)
print("저장: out/rtmpose_00251.jpg")