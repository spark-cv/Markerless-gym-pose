"""
YOLO11-seg로 사람 크롭 + 배경 제거 (시각화용).

각 카메라 프레임에서 가장 큰 사람을 찾아 마스크로 배경을 제거하고
바운딩박스 기준으로 크롭해서 저장한다.

Usage:
  python person_cutout.py --frame 251 --bg transparent
  python person_cutout.py --frame 251 --bg black --margin 0.1
출력:
  output/cutout/{frame}_{cam}_cutout.png
  output/cutout/{frame}_concat.jpg   (3캠 나란히 비교용)
"""

import argparse
import os

import cv2
import numpy as np
from ultralytics import YOLO

CAMS = ["cam104", "cam105", "cam106"]
FRAMES_DIR_TPL = os.path.expanduser("~/frames_undistorted_{cam}")
PERSON_CLS = 0


def cutout_person(model, img_path, bg="transparent", margin=0.05,
                  imgsz=1280, sam_model=None, feather=3):
    """가장 큰 사람의 배경 제거 크롭을 반환. 사람 없으면 None."""
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # retina_masks=True: 마스크를 원본 해상도로 직접 계산 (계단 현상 감소)
    results = model(img, classes=[PERSON_CLS], imgsz=imgsz,
                    retina_masks=True, verbose=False)[0]
    if results.masks is None or len(results.masks) == 0:
        return None

    # 가장 큰 박스의 사람 선택
    boxes = results.boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    i = int(areas.argmax())

    if sam_model is not None:
        # YOLO 박스를 SAM2 프롬프트로 사용해 고품질 마스크로 리파인
        sam_res = sam_model(img, bboxes=[boxes[i].tolist()], verbose=False)[0]
        mask = sam_res.masks.data[0].cpu().numpy()
    else:
        mask = results.masks.data[i].cpu().numpy()

    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = (mask > 0.5).astype(np.uint8)

    x1, y1, x2, y2 = boxes[i]
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))

    crop = img[y1:y2, x1:x2]
    m = mask[y1:y2, x1:x2]

    # 경계 페더링: 알파를 살짝 블러해 부드러운 가장자리
    alpha = m.astype(np.float32)
    if feather > 0:
        k = feather * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)

    if bg == "transparent":
        out = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
        out[:, :, 3] = (alpha * 255).astype(np.uint8)
    else:
        color = {"black": 0, "white": 255}[bg]
        bg_img = np.full_like(crop, color, dtype=np.uint8)
        out = (crop * alpha[:, :, None] + bg_img * (1 - alpha[:, :, None])).astype(np.uint8)
    return out


def main(args):
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "cutout")
    os.makedirs(out_dir, exist_ok=True)
    frame = f"{args.frame:05d}"

    model = YOLO(args.model)
    sam_model = None
    if args.refine_sam:
        from ultralytics import SAM
        sam_model = SAM(args.sam_model)

    panels = []
    for cam in CAMS:
        img_path = os.path.join(FRAMES_DIR_TPL.format(cam=cam), f"{frame}.jpg")
        if not os.path.exists(img_path):
            print(f"[{cam}] 이미지 없음")
            continue
        out = cutout_person(model, img_path, bg=args.bg, margin=args.margin,
                            imgsz=args.imgsz, sam_model=sam_model, feather=args.feather)
        if out is None:
            print(f"[{cam}] 사람 미검출")
            continue
        ext = "png" if args.bg == "transparent" else "jpg"
        out_path = os.path.join(out_dir, f"{frame}_{cam}_cutout.{ext}")
        cv2.imwrite(out_path, out)
        print(f"[{cam}] 저장: {out_path}  ({out.shape[1]}x{out.shape[0]})")

        panel = out[:, :, :3] if out.shape[2] == 4 else out
        panels.append(panel)

    # 3캠 비교용 가로 연결 (높이 통일)
    if len(panels) >= 2:
        hmax = max(p.shape[0] for p in panels)
        resized = [cv2.resize(p, (int(p.shape[1] * hmax / p.shape[0]), hmax)) for p in panels]
        concat = np.concatenate(resized, axis=1)
        concat_path = os.path.join(out_dir, f"{frame}_concat.jpg")
        cv2.imwrite(concat_path, concat)
        print(f"비교 이미지: {concat_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=int, default=251)
    parser.add_argument("--bg", choices=["transparent", "black", "white"], default="transparent")
    parser.add_argument("--margin", type=float, default=0.05, help="박스 여유 비율")
    parser.add_argument("--model", type=str, default="checkpoints/yolo/yolo11m-seg.pt")
    parser.add_argument("--imgsz", type=int, default=1280, help="세그멘테이션 추론 해상도")
    parser.add_argument("--feather", type=int, default=3, help="경계 페더링 강도(px), 0=끔")
    parser.add_argument("--refine_sam", action="store_true", help="SAM2로 마스크 리파인")
    parser.add_argument("--sam_model", type=str, default="checkpoints/yolo/sam2.1_b.pt")
    main(parser.parse_args())
