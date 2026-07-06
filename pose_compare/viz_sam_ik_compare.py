"""SAM 메쉬 오버레이: full 경로(IK/키포인트 프롬프트 포함) vs body 경로(제거) 비교."""
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import cv2
import numpy as np
from notebook.utils import setup_sam_3d_body
from sam_3d_body.visualization.renderer import Renderer

estimator = setup_sam_3d_body(
    hf_repo_id="facebook/sam-3d-body-dinov3",
    detector_name="yolo_pose",
    detector_model="./checkpoints/yolo/yolo11m-pose.engine",
    local_checkpoint_path="./checkpoints/sam-3d-body-dinov3",
)

tests = [("dancing", "notebook/images/dancing.jpg"),
         ("cam105_00251", os.path.expanduser("~/frames_undistorted_cam105/00251.jpg"))]

for name, img_path in tests:
    img = cv2.imread(img_path)
    panels = []
    for itype, label in [("full", "full (IK/kp prompt 포함)"), ("body", "body (kp prompt 제거)")]:
        out = estimator.process_one_image(img_path, hand_box_source="yolo_pose",
                                          inference_type=itype)[0]
        verts = np.asarray(out["pred_vertices"])
        cam_t = np.asarray(out["pred_cam_t"])
        fl = float(out["focal_length"])
        renderer = Renderer(focal_length=fl, faces=estimator.faces)
        ov = (renderer(verts, cam_t, img.copy().astype(np.float32),
                       mesh_base_color=(0.8, 0.9, 1.0), scene_bg_color=(1, 1, 1)) * 255).astype(np.uint8)
        x1, y1, x2, y2 = [int(v) for v in out["bbox"]]
        crop = ov[max(0, y1 - 60):y2 + 60, max(0, x1 - 90):x2 + 90]
        crop = cv2.resize(crop, (int(crop.shape[1] * 820 / crop.shape[0]), 820))
        cv2.putText(crop, label, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
        panels.append(crop)
        print(f"[{name}][{itype}] cam_t={cam_t.round(2)}")
    out_path = os.path.join(THIS_DIR, "out", f"sam_ik_compare_{name}.jpg")
    cv2.imwrite(out_path, np.concatenate(panels, axis=1))
    print("저장:", out_path)
