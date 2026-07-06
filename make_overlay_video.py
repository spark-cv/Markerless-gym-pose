"""
배치 결과(run_dir/cam10x/*_keypoints3d_000.json)의 2D 키포인트를
프레임 위에 그려 육안 검증용 오버레이 영상을 만든다. (추가 추론 없음)

Usage:
  python make_overlay_video.py                     # 최신 series_v2, 3캠 나란히
  python make_overlay_video.py --run_dir ./output/series_v2 --fps 5 --height 720
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np

CAMS = ["cam104", "cam105", "cam106"]
FRAMES_DIR_TPL = os.path.expanduser("~/frames_undistorted_{cam}")

# 스켈레톤 정의: MHR70 (SAM) / BP34 (BodyPose3DNet)
SKELETONS = {
    "mhr70": {
        "connections": [
            (0, 1), (0, 2), (1, 3), (2, 4),
            (69, 5), (69, 6), (0, 69),
            (5, 7), (6, 8), (7, 62), (8, 41),
            (5, 9), (6, 10), (9, 10),
            (9, 11), (10, 12), (11, 13), (12, 14),
            (13, 17), (14, 20), (13, 15), (14, 18),
        ],
        "points": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                   15, 16, 17, 18, 19, 20, 41, 62, 69],
    },
    "bp34": {
        "connections": [
            (0, 1), (0, 2), (1, 4), (2, 5), (4, 7), (5, 8),
            (7, 13), (8, 14), (7, 9), (8, 10),
            (0, 3), (3, 6),
            (6, 20), (6, 21), (20, 22), (21, 23), (22, 24), (23, 25),
            (6, 15), (15, 16), (15, 17), (16, 18), (17, 19),
        ],
        "points": list(range(26)),
    },
    "coco17": {
        "connections": [
            (0, 1), (0, 2), (1, 3), (2, 4),
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16),
        ],
        "points": list(range(17)),
    },
}
BODY_CONNECTIONS = SKELETONS["mhr70"]["connections"]
BODY_IDX = SKELETONS["mhr70"]["points"]


def draw_skeleton(img, kp2d, bbox=None):
    for i, j in BODY_CONNECTIONS:
        p1, p2 = kp2d[i], kp2d[j]
        cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 0), 3)
    for i in BODY_IDX:
        cv2.circle(img, (int(kp2d[i][0]), int(kp2d[i][1])), 5, (0, 0, 255), -1)
    if bbox is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 160, 0), 2)
    return img


def main(args):
    global BODY_CONNECTIONS, BODY_IDX
    BODY_CONNECTIONS = SKELETONS[args.skeleton]["connections"]
    BODY_IDX = SKELETONS[args.skeleton]["points"]
    run_dir = args.run_dir
    frames = sorted({os.path.basename(p).split("_")[0]
                     for cam in CAMS
                     for p in glob.glob(os.path.join(run_dir, cam, "*_keypoints3d_000.json"))})
    if not frames:
        print("ERROR: keypoints JSON 없음")
        return
    print(f"{len(frames)} 프레임 ({frames[0]}..{frames[-1]})")

    writer = None
    name = "overlay_3cam_crop.mp4" if args.crop else "overlay_3cam.mp4"
    out_path = os.path.join(run_dir, name)

    for fi, frame in enumerate(frames):
        panels = []
        for cam in CAMS:
            img_path = os.path.join(FRAMES_DIR_TPL.format(cam=cam), f"{frame}.jpg")
            img = cv2.imread(img_path)
            if img is None:
                img = np.zeros((2160, 3840, 3), np.uint8)
            json_path = os.path.join(run_dir, cam, f"{frame}_keypoints3d_000.json")
            bbox = None
            if os.path.exists(json_path):
                with open(json_path) as f:
                    data = json.load(f)
                bbox = data.get("bbox")
                if "pred_keypoints_2d" in data:
                    draw_skeleton(img, np.array(data["pred_keypoints_2d"]), bbox)
            else:
                cv2.putText(img, "no detection", (100, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 6)

            if args.crop:
                # 사람 중심 고정 크기 크롭 (검증용 확대). 미검출 시 화면 중앙.
                h, w = img.shape[:2]
                if bbox is not None:
                    cx = (bbox[0] + bbox[2]) / 2
                    cy = (bbox[1] + bbox[3]) / 2
                else:
                    cx, cy = w / 2, h / 2
                cw, ch = args.crop_size
                x1 = int(np.clip(cx - cw / 2, 0, w - cw))
                y1 = int(np.clip(cy - ch / 2, 0, h - ch))
                img = img[y1:y1 + ch, x1:x1 + cw]
            h, w = img.shape[:2]
            img = cv2.resize(img, (int(w * args.height / h), args.height))
            cv2.putText(img, f"{cam}  frame {frame}", (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            panels.append(img)

        row = np.concatenate(panels, axis=1)
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, args.fps, (row.shape[1], row.shape[0]))
        writer.write(row)
        if (fi + 1) % 20 == 0:
            print(f"  {fi + 1}/{len(frames)}")

    writer.release()
    print(f"저장: {out_path}  ({len(frames)}프레임, {args.fps}fps → {len(frames)/args.fps:.0f}초)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str,
                        default=os.path.expanduser("~/Fast-SAM-3D-Body/output/series_v2"))
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--height", type=int, default=720, help="패널 1개 높이(px)")
    parser.add_argument("--crop", action="store_true", help="사람 중심 확대 크롭")
    parser.add_argument("--crop_size", type=int, nargs=2, default=[900, 1300],
                        help="크롭 영역 크기 (가로 세로, 원본 px)")
    parser.add_argument("--skeleton", choices=list(SKELETONS), default="mhr70",
                        help="키포인트 포맷 (SAM=mhr70, BodyPose3DNet=bp34)")
    main(parser.parse_args())
