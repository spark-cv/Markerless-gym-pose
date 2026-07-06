"""
규칙 기반 운동 분류기 (전통, 빠름, 결정적).

관절 가동범위·골반/손목 높이 변화로 운동 시그니처를 매칭해
운동명 + 신뢰도(confidence)를 출력. 신뢰도가 낮으면 하이브리드가 LLM에 폴백.
"""

import numpy as np

# 각 운동의 시그니처: 특징 -> (기대 상태). high=큰 가동/변화, low=작음
# 채점은 관측이 기대와 맞으면 +가중치.
TEMPLATES = {
    "숄더/체스트 프레스": {
        "elbow": "high", "shoulder": "high", "wrist_z": "high",
        "knee": "low", "pelvis_z": "low",
    },
    "스쿼트": {
        "knee": "high", "hip": "high", "pelvis_z": "high",
        "elbow": "low", "shoulder": "low",
    },
    "레그 프레스": {
        "knee": "high", "hip": "high", "pelvis_z": "low",
        "elbow": "low", "shoulder": "low", "wrist_z": "low",
    },
    "바이셉 컬": {
        "elbow": "high", "shoulder": "low", "wrist_z": "low",
        "knee": "low", "pelvis_z": "low",
    },
    "데드리프트": {
        "hip": "high", "knee": "high", "pelvis_z": "high",
        "elbow": "low", "shoulder": "low",
    },
}

# 임계값(도/mm): 이 값 이상이면 high
THR = {"elbow": 70, "shoulder": 60, "knee": 60, "hip": 60,
       "pelvis_z": 250, "wrist_z": 400}


def _level(feats):
    """관측 특징을 high/low 상태로 환산."""
    r = feats["range"]
    def span(*names):
        vals = [r[n][2] for n in names if not np.isnan(r[n][2])]
        return max(vals) if vals else 0.0
    obs = {
        "elbow": span("L_elbow", "R_elbow"),
        "shoulder": span("L_shoulder", "R_shoulder"),
        "knee": span("L_knee", "R_knee"),
        "hip": span("L_hip", "R_hip"),
        "pelvis_z": 0.0 if np.isnan(feats["pelvis_z_range"]) else feats["pelvis_z_range"],
        "wrist_z": 0.0 if np.isnan(feats["wrist_z_range"]) else feats["wrist_z_range"],
    }
    return {k: ("high" if v >= THR[k] else "low", v) for k, v in obs.items()}


# 변별력 가중치 — 운동을 가르는 핵심 신호에 큰 점수
WEIGHT = {"pelvis_z": 3.0, "wrist_z": 3.0, "elbow": 1.5,
          "knee": 1.5, "hip": 1.0, "shoulder": 1.0}


def classify(feats):
    """return (운동명, confidence[0~1], 점수표, 관측레벨)"""
    obs = _level(feats)
    scores = {}
    for name, sig in TEMPLATES.items():
        s, total = 0.0, 0.0
        for key, want in sig.items():
            w = WEIGHT.get(key, 1.0)
            total += w
            lvl, val = obs[key]
            if lvl == want:
                s += w
        scores[name] = s / total
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    best, best_s = ranked[0]
    second_s = ranked[1][1] if len(ranked) > 1 else 0.0
    # 신뢰도 = 최고점 × (최고-차순위 마진)
    conf = best_s * (0.5 + 0.5 * (best_s - second_s))
    return best, float(np.clip(conf, 0, 1)), scores, obs


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from features import extract
    run = sys.argv[1] if len(sys.argv) > 1 else "rtmpose_dense"
    d = np.load(os.path.join(os.path.dirname(__file__), "..", "output", run,
                             "skeleton_series_tri.npz"))
    feats = extract(d["keypoints"])
    name, conf, scores, obs = classify(feats)
    print("관측 레벨:")
    for k, (lvl, v) in obs.items():
        print(f"  {k:9s}: {lvl:4s} ({v:.0f})")
    print("\n점수:", {k: round(v, 2) for k, v in scores.items()})
    print(f"\n예측: {name}  (신뢰도 {conf:.2f})")
