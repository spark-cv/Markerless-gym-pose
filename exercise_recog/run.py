"""
하이브리드 운동 인식 — end-to-end.

흐름:
  스켈레톤 3D 시리얼
   → 특징 추출(관절각·반복)
   → 전통 규칙 분류기 (운동명 + 신뢰도)
   → [신뢰도 게이팅]
        높음 → 그대로 채택 (LLM은 코칭만)
        낮음 → LLM 2차 분류로 폴백
   → LLM 자연어 자세 피드백

Usage: python run.py [run_name=rtmpose_dense] [--conf_thr 0.6]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classify import classify
from features import extract, to_text
import llm_feedback as L


def main(args):
    npz = os.path.join(os.path.dirname(__file__), "..", "output", args.run,
                       "skeleton_series_tri.npz")
    kp = np.load(npz)["keypoints"]
    feats = extract(kp, fps=args.fps)
    ftext = to_text(feats)

    print("=" * 60)
    print("입력 특징")
    print("=" * 60)
    print(ftext)

    # 1) 전통 분류기 (실시간 경로)
    name, conf, scores, _ = classify(feats)
    print("\n" + "=" * 60)
    print(f"[전통 분류기] {name}  (신뢰도 {conf:.2f})")
    print("  점수:", {k: round(v, 2) for k, v in sorted(scores.items(), key=lambda x: -x[1])})

    llm_on = L.available()
    final = name
    source = "전통 분류기"

    if llm_on:
        print(f"  (LLM 모델: {L.resolve_model()})")

    # 2) 신뢰도 게이팅
    if conf < args.conf_thr:
        print(f"\n[게이팅] 신뢰도 {conf:.2f} < {args.conf_thr} → LLM 2차 의견 요청")
        if llm_on:
            try:
                verdict = L.classify_llm(ftext)
                print(f"[LLM 분류] {verdict}")
                final, source = verdict, "LLM 폴백"
            except Exception as e:
                print(f"[LLM 오류] {e} → 전통 결과 유지")
        else:
            print("[LLM] Ollama 미가동 → 전통 결과 유지")
    else:
        print(f"\n[게이팅] 신뢰도 충분 → 전통 결과 채택 (LLM은 코칭만)")

    # 3) LLM 자연어 코칭
    print("\n" + "=" * 60)
    print("자세 피드백 (LLM)")
    print("=" * 60)
    if llm_on:
        try:
            coach_target = name if source == "전통 분류기" else final
            print(L.coach(coach_target, feats["reps"], ftext))
        except Exception as e:
            print(f"(LLM 코칭 오류: {e})")
    else:
        print("(Ollama 미가동 — 서버 기동 후 재실행하면 자연어 피드백 제공)")

    print("\n" + "=" * 60)
    print(f"최종: {final}  ·  반복 {feats['reps']}회  ·  판정원: {source}")
    print("=" * 60)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", default="rtmpose_dense")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--conf_thr", type=float, default=0.6)
    main(p.parse_args())
