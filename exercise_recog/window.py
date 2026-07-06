"""
짧은 윈도우 슬라이딩 분석 — 긴 시퀀스를 잘라 구간별 운동/신뢰도 타임라인 출력.
실시간 배포와 동일한 방식(슬라이딩 윈도우). 긴 혼합 윈도우의 저신뢰 문제를 해결.

Usage: python window.py [run=rtmpose_dense] [--win 90] [--stride 30] [--fps 30]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classify import classify
from features import extract


def main(args):
    npz = os.path.join(os.path.dirname(__file__), "..", "output", args.run,
                       "skeleton_series_tri.npz")
    kp = np.load(npz)["keypoints"]
    N = len(kp)
    print(f"전체 {N}프레임 ({N/args.fps:.1f}초) · 윈도우 {args.win}f({args.win/args.fps:.1f}s) "
          f"· stride {args.stride}f\n")
    print(f"{'구간(s)':>12s} {'운동':16s} {'신뢰도':>6s} {'반복':>4s}  주관절")
    print("-" * 60)

    for st in range(0, max(1, N - args.win + 1), args.stride):
        seg = kp[st:st + args.win]
        feats = extract(seg, fps=args.fps)
        name, conf, _, _ = classify(feats)
        t0, t1 = st / args.fps, (st + args.win) / args.fps
        flag = "  ← 고신뢰" if conf >= args.conf_thr else ""
        print(f"{t0:5.1f}~{t1:4.1f}  {name:16s} {conf:6.2f} {feats['reps']:4d}  "
              f"{feats['primary_joint']}{flag}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", default="rtmpose_dense")
    p.add_argument("--win", type=int, default=90, help="윈도우 길이(프레임)")
    p.add_argument("--stride", type=int, default=30)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--conf_thr", type=float, default=0.6)
    main(p.parse_args())
