"""
연속 영상의 운동 구간 분할(temporal segmentation) + 구간별 분류.

원리: 사람이 기구에서 운동할 땐 골반이 한 자리에 머물고,
      다른 기구로 이동할 땐 골반 세계좌표가 크게 움직인다.
  → 골반 정지 구간 = 운동 bout, 이동 구간 = 전환.
각 운동 bout를 features+classify로 개별 분류한다.

입력: SAM 병합 시리얼 (output/<run>/skeleton_series.npz, MHR70 median + triangulated root)
Usage: python segment.py [run=sam_full] [--speed_thr 200] [--min_bout 1.5]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classify import classify
from features import extract, to_text, angle_series, interp_nan

# MHR70 인덱스 → COCO17 순서 (classify/features 재사용용)
# COCO17: nose,Leye,Reye,Lear,Rear,Lsho,Rsho,Lelb,Relb,Lwri,Rwri,Lhip,Rhip,Lknee,Rknee,Lank,Rank
MHR70_TO_COCO = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]


def smooth(x, k=9):
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="same")


def med_filter(x, k=15):
    n = len(x); out = x.copy(); h = k // 2
    for i in range(n):
        out[i] = np.median(x[max(0, i - h):min(n, i + h + 1)])
    return out


def robust_pelvis_speed(frames, root, ncam, fps, win=15):
    """3캠 프레임만 신뢰 → 보간 + 메디안필터 + One-Euro → 윈도우 변위 속도(mm/s).
    One-Euro로 위치 노이즈 스파이크를 제거해 '운동 중인데 걷기로 오제외'를 방지."""
    from one_euro import one_euro
    root = root.copy()
    bad = ncam < 3
    for c in range(2):  # x,y
        col = root[:, c].copy()
        col[bad] = np.nan
        idx = np.arange(len(col)); good = ~np.isnan(col)
        if good.sum() >= 2:
            col[~good] = np.interp(idx[~good], idx[good], col[good])
        col = med_filter(col, 15)
        root[:, c] = one_euro(col, freq=fps, mincutoff=0.3, beta=0.002)
    # 순변위 속도: [i-win,i] 평균위치 vs [i,i+win] 평균위치 (제자리 지터 상쇄, 진짜 이동만)
    n = len(root)
    sp = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - win), min(n, i + win + 1)
        before = root[a:i + 1, :2].mean(axis=0)
        after = root[i:b, :2].mean(axis=0)
        sp[i] = np.linalg.norm(after - before) / (win / fps)
    return sp, root


def limb_activity(coco, fps):
    """주요 관절각의 시간변화 합(deg/s) = 사지 운동량. 운동중=높음, 휴식=낮음."""
    ang = angle_series(coco)
    act = np.zeros(len(coco))
    for name in ["L_knee", "R_knee", "L_elbow", "R_elbow",
                 "L_hip", "R_hip", "L_shoulder", "R_shoulder"]:
        a = smooth(interp_nan(ang[name]), 5)
        act += np.abs(np.diff(a, prepend=a[0])) * fps
    return smooth(act, 9)


def segment(run, speed_thr=250.0, min_bout=0.8, fps=30.0, bridge=0.5, act_thr=120.0,
            act_override=900.0, shift=0.0, pad=0.0, sit_trim=True):
    npz = np.load(os.path.join(os.path.dirname(__file__), "..", "output", run,
                               "skeleton_series.npz"))
    frames = np.array([int(f) for f in npz["frames"]])
    med = npz["median"]               # (N,70,3) MHR70 world mm
    ncam = npz["num_cams"]
    coco = med[:, MHR70_TO_COCO]      # (N,17,3) COCO 레이아웃
    N = len(frames)

    # 두 신호: ① 골반 이동(걷기 제외) ② 사지 운동량(실제 운동 여부)
    speed, root = robust_pelvis_speed(frames, npz["root"], ncam, fps)
    act = limb_activity(coco, fps)
    # 운동 중 = 사지 활동량 충분 AND (골반 정지 OR 활동량이 매우 높음=격한 운동)
    # 격한 운동은 골반 위치가 노이즈로 흔들려도 걷기 게이트에 안 걸리게 override
    active = (act > act_thr) & ((speed < speed_thr) | (act > act_override))

    def runs(mask):
        out, i = [], 0
        while i < N:
            if mask[i]:
                j = i
                while j < N and mask[j]:
                    j += 1
                out.append([i, j]); i = j
            else:
                i += 1
        return out

    # 짧은 비활동 틈(bridge초 미만, 동작 사이 정점 등) 병합 → 길이 필터
    merged = []
    for r in runs(active):
        if merged and (frames[r[0]] - frames[merged[-1][1] - 1]) / fps < bridge:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    bouts = [(a, b) for a, b in merged
             if (frames[min(b, N - 1)] - frames[a]) / fps >= min_bout]

    # 앉기 기반 트림: 좌식 운동은 골반 Z가 뚝 떨어짐 → 앉은 구간만 남겨 스트레칭 제거
    if sit_trim:
        pz = smooth(interp_nan((med[:, 9, 2] + med[:, 10, 2]) / 2), 9)
        standing_z = np.nanpercentile(pz, 75)
        seated_thr = standing_z - 180  # 180mm 이상 낮으면 '앉음'
        trimmed = []
        for a, b in bouts:
            seated = np.where(pz[a:b + 1] < seated_thr)[0]
            if len(seated) >= int(0.5 * fps):   # 좌식 운동 → 앉은 구간으로 트림
                trimmed.append((a + seated[0], a + seated[-1]))
            else:                                # 서서 하는 운동 → 그대로
                trimmed.append((a, b))
        bouts = trimmed

    # 타이밍 보정: shift(전체를 늦춤) + pad(양끝 확장) — 프레임 인덱스 기준
    ds = int(round(shift * fps))
    dp = int(round(pad * fps))
    bouts = [(max(0, a + ds - dp), min(N - 1, b + ds + dp)) for a, b in bouts]

    print(f"전체 {len(frames)}프레임 ({(frames[-1]-frames[0])/fps:.0f}초), "
          f"활동임계 {act_thr}deg/s · 이동임계 {speed_thr}mm/s")
    print(f"감지된 운동 구간: {len(bouts)}개\n")
    print(f"{'#':>2s} {'구간(s)':>14s} {'길이':>5s}  {'운동':16s} {'신뢰도':>6s} {'반복':>4s}")
    print("-" * 64)

    # 라벨 라이브러리 (있으면 우선 사용)
    lib = {}
    try:
        from label_classifier import build_library, classify as label_classify
        lib = build_library()
    except Exception:
        lib = {}

    results = []
    for n, (a, b) in enumerate(bouts):
        seg = coco[a:b]
        feats = extract(seg, fps=fps)
        # 확신 있을 때만 분류, 아니면 "운동 중(미분류)" — 틀린 추측 금지
        if lib:
            lname, lsim = label_classify(seg, lib)
            if lname and lsim >= 0.92:
                name, conf, src = lname, lsim, "label"
            else:
                name, conf, src = "운동 중(미분류)", lsim, "unverified"
        else:
            name, conf, _, _ = classify(feats); src = "rule"
        t0, t1 = frames[a] / fps, frames[min(b, N - 1)] / fps
        print(f"{n+1:2d} {t0:6.1f}~{t1:5.1f} {t1-t0:5.1f}s  {name:16s} {conf:6.2f} {feats['reps']:4d} [{src}]")
        results.append({"bout": n + 1, "t0": t0, "t1": t1,
                        "exercise": name, "conf": conf, "reps": feats["reps"],
                        "feat_text": to_text(feats), "frame_range": (int(frames[a]), int(frames[min(b, N-1)]))})

    return results, frames, root, speed, act, bouts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", default="sam_full")
    p.add_argument("--act_thr", type=float, default=120.0, help="운동 판정 사지 활동량(deg/s)")
    p.add_argument("--speed_thr", type=float, default=250.0, help="걷기 제외 골반속도(mm/s)")
    p.add_argument("--min_bout", type=float, default=0.8, help="최소 운동 구간 길이(s)")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--bridge", type=float, default=0.5, help="동작 사이 틈 병합 한계(s)")
    p.add_argument("--act_override", type=float, default=900.0, help="이 활동량 넘으면 걷기게이트 무시")
    p.add_argument("--shift", type=float, default=0.2, help="구간 전체를 늦추는 보정(s)")
    p.add_argument("--pad", type=float, default=0.0, help="구간 양끝 확장(s)")
    p.add_argument("--plot", action="store_true", help="분할 시각화 저장")
    p.add_argument("--llm", action="store_true", help="구간별 LLM 분류 폴백 + 코칭")
    p.add_argument("--conf_thr", type=float, default=0.6)
    args = p.parse_args()
    results, frames, root, speed, act, bouts = segment(
        args.run, args.speed_thr, args.min_bout, args.fps, args.bridge, args.act_thr,
        args.act_override, args.shift, args.pad)

    # 구간별 LLM 분류 폴백 + 코칭 (옵션)
    if args.llm and results:
        import llm_feedback as L
        if L.available():
            print("\n" + "=" * 64)
            print(f"구간별 LLM 분석 (모델: {L.resolve_model()})")
            print("=" * 64)
            for r in results:
                print(f"\n[구간 {r['bout']}] {r['t0']:.0f}~{r['t1']:.0f}s")
                final = r["exercise"]
                if r["conf"] < args.conf_thr:
                    try:
                        v = L.classify_llm(r["feat_text"])
                        print(f"  신뢰도 낮음({r['conf']:.2f}) → LLM 분류: {v}")
                        final = v
                    except Exception as e:
                        print(f"  LLM 분류 오류: {e}")
                else:
                    print(f"  전통 분류 채택: {final} ({r['conf']:.2f})")
                try:
                    print("  코칭:", L.coach(final, r["reps"], r["feat_text"]))
                except Exception as e:
                    print(f"  코칭 오류: {e}")
        else:
            print("\n[LLM] Ollama 미가동 — 'ollama serve' 후 --llm 재실행")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = frames / args.fps
        fig, ax = plt.subplots(2, 1, figsize=(14, 7))
        ax[0].plot(t, root[:, 0], label="pelvis X")
        ax[0].plot(t, root[:, 1], label="pelvis Y")
        for a, b in bouts:
            ax[0].axvspan(frames[a]/args.fps, frames[min(b, len(frames)-1)]/args.fps,
                          color="green", alpha=0.2)
        ax[0].set_title("Pelvis world position (green = exercise bout)"); ax[0].legend(); ax[0].set_ylabel("mm")
        for n, (a, b) in enumerate(bouts):
            ax[0].text((frames[a]+frames[min(b,len(frames)-1)])/2/args.fps,
                       ax[0].get_ylim()[1]*0.85, f"#{n+1}", ha="center", fontsize=11, color="g")
        for a, b in bouts:
            ax[1].axvspan(frames[a]/args.fps, frames[min(b, len(frames)-1)]/args.fps,
                          color="green", alpha=0.2)
        ax[1].plot(t, act, "b-", lw=0.9, label="limb activity")
        ax[1].axhline(args.act_thr, color="r", ls="--", label="activity threshold")
        ax[1].set_title("Limb activity (exercise=high, rest=low)")
        ax[1].set_xlabel("sec"); ax[1].set_ylabel("deg/s"); ax[1].legend()
        out = os.path.join(os.path.dirname(__file__), "out_segment.png")
        os.makedirs(os.path.dirname(out), exist_ok=True) if os.path.dirname(out) else None
        plt.tight_layout(); plt.savefig(out, dpi=120)
        print(f"\n시각화 저장: {out}")
