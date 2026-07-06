"""
운동 구간 분할 결과를 영상으로 시각화.

cam105 프레임 위에 SAM MHR70 2D 스켈레톤을 그리고,
현재 상태(운동 #N: 운동명 / 이동 중) + 반복수 + 하단 타임라인 바를 오버레이.
운동 구간은 초록, 이동 구간은 회색.

Usage: python make_segment_video.py [run=sam_full] [--cam cam105] [--fps_out 30]
"""

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment import segment

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FRAMES_TPL = os.path.expanduser("~/frames_undistorted_{cam}")

# MHR70 body 연결
CONN = [(0, 1), (0, 2), (1, 3), (2, 4), (69, 5), (69, 6), (0, 69),
        (5, 7), (6, 8), (7, 62), (8, 41), (5, 9), (6, 10), (9, 10),
        (9, 11), (10, 12), (11, 13), (12, 14), (13, 17), (14, 20),
        (13, 15), (14, 18)]
PTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 41, 62, 69]


def draw_skel(img, kp, color):
    for i, j in CONN:
        if i < len(kp) and j < len(kp):
            p, q = kp[i], kp[j]
            if not (np.isnan(p).any() or np.isnan(q).any()):
                cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), color, 3)
    for i in PTS:
        if i < len(kp) and not np.isnan(kp[i]).any():
            cv2.circle(img, (int(kp[i][0]), int(kp[i][1])), 5, (0, 0, 255), -1)


def main(args):
    if args.method == "template":
        from argparse import Namespace
        import segment_template as ST
        st_args = Namespace(run=args.run, radius=700, min_frames=15,
                            act_thr=args.act_thr, speed_thr=args.speed_thr,
                            corr=0.55, min_reps=2, fps=30.0,
                            mincutoff=1.0, beta=0.02, debug=False)
        results, frames, root, act, stations = ST.main(st_args)
        out_name = "segment_video_template.mp4"
    else:
        results, frames, root, speed, act, bouts = segment(
            args.run, args.speed_thr, args.min_bout, 30.0, args.bridge, args.act_thr,
            args.act_override, args.shift, args.pad)
        out_name = "segment_video.mp4"

    # 프레임번호 → (상태, 라벨, 색)
    fmap = {}
    # 운동명 한글 → 영문 (OpenCV가 한글 미지원)
    EX_EN = {"숄더/체스트 프레스": "Shoulder/Chest Press", "레그 프레스": "Leg Press",
             "바이셉 컬": "Bicep Curl", "스쿼트": "Squat", "데드리프트": "Deadlift",
             "펙덱 플라이": "Pec Deck Fly", "레그 익스텐션": "Leg Extension",
             "레그 컬": "Leg Curl", "랫 풀다운": "Lat Pulldown", "로우": "Row",
             "팔굽혀펴기": "Push-up", "운동 중(미분류)": "Exercising (unclassified)"}
    for r in results:
        f0, f1 = r["frame_range"]
        ex_en = EX_EN.get(r["exercise"], r["exercise"])
        for f in range(f0, f1 + 1):
            fmap[f] = (r["bout"], ex_en, r["reps"], (0, 200, 0))

    cam = args.cam
    cam_dir = os.path.join(ROOT, "output", args.run, cam)
    kp_files = {os.path.basename(p).split("_")[0]: p
                for p in glob.glob(os.path.join(cam_dir, "*_keypoints3d_000.json"))}

    if args.out:
        out_name = args.out
    f_lo, f_hi = int(frames[0]), int(frames[-1])
    total_s = (f_hi - f_lo) / 30.0
    H = 720
    writer = None
    out_path = os.path.join(os.path.dirname(__file__), out_name)

    for f in range(f_lo, f_hi + 1, args.frame_step):
        fs = f"{f:05d}"
        img = cv2.imread(os.path.join(FRAMES_TPL.format(cam=cam), f"{fs}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]

        entry = fmap.get(f)
        is_ex = entry is not None
        if is_ex:
            bout_n, ex_en, reps, color = entry
        else:
            ex_en, reps, color = None, None, (150, 150, 150)
        if fs in kp_files:
            data = json.load(open(kp_files[fs]))
            if "pred_keypoints_2d" in data:
                draw_skel(img, np.array(data["pred_keypoints_2d"]), color)

        img = cv2.resize(img, (int(w * H / h), H))
        W = img.shape[1]

        # 상단 정보 패널 (한글 미지원 → 운동명 영문 표기)
        panel = img.copy()
        cv2.rectangle(panel, (0, 0), (W, 78), (0, 0, 0), -1)
        img = cv2.addWeighted(panel, 0.5, img, 0.5, 0)
        if is_ex:
            cv2.putText(img, f"t={f/30.0:5.1f}s  BOUT #{bout_n}: {ex_en}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(img, f"reps: {reps}", (15, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 0), 2)
        else:
            cv2.putText(img, f"t={f/30.0:5.1f}s  TRANSITION", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        # 하단 타임라인 바
        bar_y, bar_h = H - 30, 18
        cv2.rectangle(img, (15, bar_y), (W - 15, bar_y + bar_h), (60, 60, 60), -1)
        bw = W - 30
        for r in results:
            x0 = 15 + int(bw * (r["frame_range"][0] - f_lo) / (f_hi - f_lo))
            x1 = 15 + int(bw * (r["frame_range"][1] - f_lo) / (f_hi - f_lo))
            cv2.rectangle(img, (x0, bar_y), (x1, bar_y + bar_h), (0, 180, 0), -1)
        cx = 15 + int(bw * (f - f_lo) / (f_hi - f_lo))
        cv2.line(img, (cx, bar_y - 4), (cx, bar_y + bar_h + 4), (0, 255, 255), 2)

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, args.fps_out, (W, H))
        writer.write(img)

    writer.release()
    print(f"\n저장: {out_path}  ({total_s:.0f}초 구간, {args.fps_out}fps 출력)")
    print(f"운동 구간 {len(results)}개:")
    for r in results:
        print(f"  #{r['bout']} {r['t0']:.0f}~{r['t1']:.0f}s  {r['exercise']} ({r['reps']}회)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", default="sam_full")
    p.add_argument("--method", choices=["activity", "template"], default="activity")
    p.add_argument("--cam", default="cam105")
    p.add_argument("--act_thr", type=float, default=120.0)
    p.add_argument("--speed_thr", type=float, default=250.0)
    p.add_argument("--min_bout", type=float, default=0.8)
    p.add_argument("--bridge", type=float, default=0.5)
    p.add_argument("--act_override", type=float, default=900.0)
    p.add_argument("--shift", type=float, default=0.2)
    p.add_argument("--pad", type=float, default=0.0)
    p.add_argument("--out", type=str, default=None, help="출력 파일명 (미지정 시 기본)")
    p.add_argument("--frame_step", type=int, default=1)
    p.add_argument("--fps_out", type=float, default=30.0)
    main(p.parse_args())
