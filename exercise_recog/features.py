"""
스켈레톤 3D 시리얼 → 관절 각도 시계열 + 운동 특징 추출.

입력: COCO17 3D 키포인트 시리얼 (N, 17, 3) mm (RTMPose 삼각측량 결과)
출력: 관절 각도 시계열, 반복 횟수, 움직임 요약 (전통 분류기 + LLM 입력용)

COCO17: 0nose 5Lsho 6Rsho 7Lelb 8Relb 9Lwri 10Rwri
        11Lhip 12Rhip 13Lknee 14Rknee 15Lank 16Rank
"""

import numpy as np

# (관절명, A, B, C) — B를 꼭짓점으로 한 A-B-C 각도
ANGLE_DEFS = {
    "L_knee": (11, 13, 15), "R_knee": (12, 14, 16),
    "L_hip": (5, 11, 13), "R_hip": (6, 12, 14),
    "L_elbow": (5, 7, 9), "R_elbow": (6, 8, 10),
    "L_shoulder": (11, 5, 7), "R_shoulder": (12, 6, 8),
}


def joint_angle(a, b, c):
    """B 꼭짓점 각도(도). 점 하나라도 NaN이면 NaN."""
    ba, bc = a - b, c - b
    if np.isnan(ba).any() or np.isnan(bc).any():
        return np.nan
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))


def angle_series(kp):
    """(N,17,3) -> {관절명: (N,) 각도 시계열}"""
    out = {}
    for name, (a, b, c) in ANGLE_DEFS.items():
        out[name] = np.array([joint_angle(kp[t, a], kp[t, b], kp[t, c])
                              for t in range(len(kp))])
    return out


def interp_nan(x):
    """NaN 선형 보간 (양끝은 최근값)."""
    x = x.copy()
    idx = np.arange(len(x))
    good = ~np.isnan(x)
    if good.sum() < 2:
        return x
    x[~good] = np.interp(idx[~good], idx[good], x[good])
    return x


def count_reps(signal, min_amp=25.0):
    """
    각도 신호의 골(최소)을 세서 반복 횟수 추정.
    min_amp: 골-마루 최소 진폭(도) — 노이즈 제거.
    return: (반복수, 골 인덱스 리스트)
    """
    s = interp_nan(signal)
    if np.all(np.isnan(s)):
        return 0, []
    # 평활화
    k = 5
    s = np.convolve(s, np.ones(k) / k, mode="same")
    lo, hi = np.nanmin(s), np.nanmax(s)
    if hi - lo < min_amp:
        return 0, []
    mid = (lo + hi) / 2
    reps, valleys = 0, []
    below = False
    vmin, vidx = None, None
    for i, v in enumerate(s):
        if v < mid:
            if not below:
                below, vmin, vidx = True, v, i
            elif v < vmin:
                vmin, vidx = v, i
        else:
            if below:
                reps += 1
                valleys.append(vidx)
                below = False
    return reps, valleys


def extract(kp, fps=30.0):
    """전체 특징 묶음 추출."""
    ang = angle_series(kp)
    feats = {"angles": ang, "n_frames": len(kp), "fps": fps}

    rng = {}  # 관절별 가동범위
    for name, s in ang.items():
        si = interp_nan(s)
        if np.all(np.isnan(si)):
            rng[name] = (np.nan, np.nan, np.nan)
        else:
            rng[name] = (np.nanmin(si), np.nanmax(si), np.nanmax(si) - np.nanmin(si))
    feats["range"] = rng

    # 골반 높이(Z) 변화 — 스쿼트/착석 구분
    pelvis_z = (kp[:, 11, 2] + kp[:, 12, 2]) / 2
    pz = interp_nan(pelvis_z)
    feats["pelvis_z_range"] = float(np.nanmax(pz) - np.nanmin(pz)) if not np.all(np.isnan(pz)) else np.nan

    # 손목 높이(Z) 변화 — 프레스 구분
    wrist_z = (kp[:, 9, 2] + kp[:, 10, 2]) / 2
    wz = interp_nan(wrist_z)
    feats["wrist_z_range"] = float(np.nanmax(wz) - np.nanmin(wz)) if not np.all(np.isnan(wz)) else np.nan

    # 가장 크게 움직인 관절로 반복 카운트
    mover = max(rng, key=lambda n: rng[n][2] if not np.isnan(rng[n][2]) else -1)
    reps, valleys = count_reps(ang[mover])
    feats["primary_joint"] = mover
    feats["reps"] = reps
    feats["valleys"] = valleys
    feats["tempo_s"] = (len(kp) / fps / reps) if reps else np.nan
    return feats


def to_text(feats):
    """LLM 입력용 자연어 요약."""
    r = feats["range"]
    dur = feats["n_frames"] / feats["fps"]
    lines = [f"{dur:.1f}초간 운동 동작 관측:"]
    for name in ["L_knee", "R_knee", "L_hip", "R_hip", "L_elbow", "R_elbow", "L_shoulder", "R_shoulder"]:
        lo, hi, span = r[name]
        if not np.isnan(span) and span > 8:
            lines.append(f"- {name}: {lo:.0f}°~{hi:.0f}° (가동범위 {span:.0f}°)")
    if not np.isnan(feats["pelvis_z_range"]):
        lines.append(f"- 골반 높이 변화: {feats['pelvis_z_range']:.0f}mm")
    if not np.isnan(feats["wrist_z_range"]):
        lines.append(f"- 손목 높이 변화: {feats['wrist_z_range']:.0f}mm")
    lines.append(f"- 주 움직임 관절: {feats['primary_joint']}, 추정 반복: {feats['reps']}회")
    return "\n".join(lines)


if __name__ == "__main__":
    import os
    import sys
    run = sys.argv[1] if len(sys.argv) > 1 else "rtmpose_dense"
    d = np.load(os.path.join(os.path.dirname(__file__), "..", "output", run,
                             "skeleton_series_tri.npz"))
    feats = extract(d["keypoints"])
    print(to_text(feats))
