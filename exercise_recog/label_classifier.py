"""
라벨 기반 운동 분류 (few-shot).
사용자가 라벨한 운동 구간의 '관절 ROM 시그니처'를 저장 → 새 bout을 가장 가까운 라벨로 분류.
조잡한 고정 템플릿 대신 실제 라벨 데이터로 분류한다.
"""
import json
import os

import numpy as np

from features import angle_series, interp_nan, ANGLE_DEFS

JOINTS = list(ANGLE_DEFS.keys())  # 8개: L/R knee, hip, elbow, shoulder
HERE = os.path.dirname(os.path.abspath(__file__))
LABELS_PATH = os.path.join(HERE, "labels.json")


def signature(coco_seg):
    """관절 ROM 벡터(정규화) — 어떤 관절이 얼마나 움직이는지의 패턴.
    One-Euro로 각도 지터를 줄여 노이즈성 ROM(예: 앉은 자세의 가짜 고관절 움직임)을 억제."""
    from one_euro import one_euro
    ang = angle_series(coco_seg)
    rom = np.array([np.ptp(one_euro(interp_nan(ang[j]), freq=30.0, mincutoff=1.0, beta=0.015))
                    for j in JOINTS], dtype=float)
    n = np.linalg.norm(rom)
    return rom / n if n > 1e-6 else rom


def load_coco(run):
    import segment as S
    npz = np.load(os.path.join(HERE, "..", "output", run, "skeleton_series.npz"))
    frames = np.array([int(f) for f in npz["frames"]])
    return npz["median"][:, S.MHR70_TO_COCO], frames


def build_library(labels_path=LABELS_PATH):
    """labels.json → {운동명: [시그니처...]}"""
    if not os.path.exists(labels_path):
        return {}
    labels = json.load(open(labels_path, encoding="utf-8"))
    cache, lib = {}, {}
    for ex, ranges in labels.items():
        for run, t0, t1 in ranges:
            if run not in cache:
                cache[run] = load_coco(run)
            coco, frames = cache[run]
            t = frames / 30.0
            m = (t >= t0) & (t <= t1)
            if m.sum() >= 5:
                lib.setdefault(ex, []).append(signature(coco[m]))
    return lib


def classify(coco_seg, lib):
    """새 bout → (운동명, 유사도). 라이브러리 비면 (None, 0)."""
    if not lib:
        return None, 0.0
    sig = signature(coco_seg)
    best, best_sim = None, -1.0
    for ex, sigs in lib.items():
        sim = max(float(np.dot(sig, s)) for s in sigs)
        if sim > best_sim:
            best_sim, best = sim, ex
    return best, best_sim
