"""
템플릿 기반 운동 구간 분할 (2-pass, unsupervised).

아이디어:
  1) 부트스트랩: 활동량+골반정지로 후보 운동 구간을 거칠게 잡음
  2) 공간 클러스터링: 후보의 골반(x,y)을 모아 '운동 스테이션(기구)' 학습
  3) 스테이션별 동작 템플릿: 주 관절각의 1회 반복 주기를 autocorrelation으로 추출
  4) 템플릿 매칭: 그 스테이션 영역의 동작을 템플릿과 비교(정규화 상관) →
     유사 동작이 시작된 순간~끝까지를 운동으로 확정 + 반복 카운트

Usage: python segment_template.py [run=sam_full] [--radius 700] [--corr 0.6]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment import robust_pelvis_speed, limb_activity, MHR70_TO_COCO
from features import angle_series, interp_nan, extract, to_text, ANGLE_DEFS, count_reps
from classify import classify


def cluster_stations(xy, radius, min_frames):
    """활동 프레임 골반(x,y)을 거리 기반 그리디 클러스터링 → 스테이션 중심."""
    centers, counts = [], []
    for p in xy:
        if np.isnan(p).any():
            continue
        if centers:
            d = [np.linalg.norm(p - c) for c in centers]
            j = int(np.argmin(d))
            if d[j] < radius:
                counts[j] += 1
                centers[j] = centers[j] + (p - centers[j]) / counts[j]
                continue
        centers.append(p.astype(float).copy()); counts.append(1)
    keep = [(c, n) for c, n in zip(centers, counts) if n >= min_frames]
    return keep


def contiguous_runs(mask):
    out, i, N = [], 0, len(mask)
    while i < N:
        if mask[i]:
            j = i
            while j < N and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def split_by_gap(idxs, gap):
    """정렬된 인덱스를 gap 이상 떨어진 지점에서 그룹 분할."""
    if not idxs:
        return []
    groups, cur = [], [idxs[0]]
    for x in idxs[1:]:
        if x - cur[-1] > gap:
            groups.append(cur); cur = [x]
        else:
            cur.append(x)
    groups.append(cur)
    return groups


def find_period(sig, fps, min_p=0.7, max_p=4.0):
    """autocorrelation으로 반복 주기(프레임) 추정. 실패 시 None."""
    s = sig - np.nanmean(sig)
    s = np.nan_to_num(s)
    ac = np.correlate(s, s, mode="full")[len(s) - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = int(min_p * fps), min(int(max_p * fps), len(ac) - 1)
    if hi <= lo:
        return None
    peak = lo + int(np.argmax(ac[lo:hi]))
    return peak if ac[peak] > 0.3 else None


def match_template(sig, template, T, corr_thr):
    """정규화 상관으로 템플릿 반복 위치 검출 → rep 인덱스 리스트."""
    tt = template - template.mean()
    tn = tt / (np.linalg.norm(tt) + 1e-9)
    corr = np.full(len(sig), -1.0)
    for s in range(0, len(sig) - T):
        w = sig[s:s + T]
        w = w - w.mean()
        corr[s] = np.dot(w, tn) / (np.linalg.norm(w) + 1e-9)
    # 피크 검출 (corr_thr 이상, 최소 0.6T 간격)
    reps, last = [], -10 ** 9
    order = np.argsort(-corr)
    chosen = []
    for s in order:
        if corr[s] < corr_thr:
            break
        if all(abs(s - c) >= 0.6 * T for c in chosen):
            chosen.append(s)
    return sorted(chosen)


def main(args):
    npz = np.load(os.path.join(os.path.dirname(__file__), "..", "output", args.run,
                               "skeleton_series.npz"))
    frames = np.array([int(f) for f in npz["frames"]])
    med = npz["median"]
    coco = med[:, MHR70_TO_COCO]
    fps = args.fps
    N = len(frames)

    from one_euro import one_euro as _oe
    # --- Pass 1: 부트스트랩 후보 (활동량 + 골반정지) ---
    speed, root = robust_pelvis_speed(frames, npz["root"], npz["num_cams"], fps)
    # 골반 위치에도 One-Euro 적용 → 스테이션 할당 안정화
    root = root.copy()
    root[:, 0] = _oe(root[:, 0], freq=fps, mincutoff=0.5, beta=0.005)
    root[:, 1] = _oe(root[:, 1], freq=fps, mincutoff=0.5, beta=0.005)
    act = limb_activity(coco, fps)
    active = (act > args.act_thr) & (speed < args.speed_thr)

    # --- Pass 2: 스테이션 클러스터링 (활동 프레임 골반) ---
    stations = cluster_stations(root[active][:, :2], args.radius, args.min_frames)
    print(f"학습된 운동 스테이션: {len(stations)}개")
    for k, (c, n) in enumerate(stations):
        print(f"  스테이션 {k+1}: 중심 ({c[0]:.0f},{c[1]:.0f})mm, 활동프레임 {n}")

    from one_euro import one_euro
    ang = angle_series(coco)
    # One-Euro 필터로 지터 억제 (반복 동작은 보존)
    ang_i = {name: one_euro(interp_nan(s), freq=fps,
                            mincutoff=args.mincutoff, beta=args.beta)
             for name, s in ang.items()}

    # 각 프레임을 가장 가까운 스테이션 하나에만 할당 (시간 중복 방지)
    centers = [c for c, _ in stations]
    assign = np.full(N, -1)
    for i in range(N):
        if np.isnan(root[i, :2]).any():
            continue
        d = [np.linalg.norm(root[i, :2] - c) for c in centers]
        j = int(np.argmin(d))
        if d[j] < args.radius:
            assign[i] = j

    results = []
    for k, (center, _) in enumerate(stations):
        in_st = assign == k
        idx = np.where(in_st)[0]
        if len(idx) < args.min_frames:
            continue
        a0, a1 = idx[0], idx[-1]

        # 이 스테이션의 활동 프레임 + 연속 활동 런
        st_active = active & in_st
        act_idx = np.where(st_active)[0]
        if len(act_idx) < int(0.6 * fps):
            if args.debug:
                print(f"  [st{k+1}] 활동프레임 부족 {len(act_idx)}")
            continue
        rom = {nm: np.ptp(ang_i[nm][act_idx]) for nm in ANGLE_DEFS}
        sig_joint = max(rom, key=rom.get)

        # 주기·템플릿: 가장 긴 연속 활동 런에서 valley 검출로 주기 추정 (robust)
        runs = contiguous_runs(st_active)
        longest = max(runs, key=lambda r: r[1] - r[0])
        run_sig = ang_i[sig_joint][longest[0]:longest[1]]
        nrep, valleys = count_reps(run_sig, min_amp=30)
        # 최소 주기 0.7s 제약 — 너무 가까운 valley는 노이즈로 보고 병합
        min_gap = int(0.7 * fps)
        vf = []
        for v in valleys:
            if not vf or v - vf[-1] >= min_gap:
                vf.append(v)
        T = int(np.median(np.diff(vf))) if len(vf) >= 2 else None
        valleys = vf
        if args.debug:
            print(f"  [st{k+1}] sig={sig_joint} ROM={rom[sig_joint]:.0f}° "
                  f"run={len(run_sig)}f valleys={len(valleys)} period={T}")
        if T is None or T < 5 or len(run_sig) < T:
            continue
        v0 = valleys[0] if valleys[0] + T <= len(run_sig) else 0
        template = run_sig[v0:v0 + T]

        # 템플릿 매칭: 스테이션 전체 span에서 반복 위치 → 전역 프레임 인덱스
        sig = ang_i[sig_joint][a0:a1 + 1]
        reps_g = sorted(a0 + r for r in match_template(sig, template, T, args.corr))
        if args.debug:
            print(f"  [st{k+1}] reps matched={len(reps_g)}")

        # 반복을 시간 간격(>1.5*T)으로 분할 → 각 그룹이 한 세트(bout 후보)
        for g in split_by_gap(reps_g, gap=max(int(1.5 * T), int(1.2 * fps))):
            if len(g) < args.min_reps:
                continue
            b0, b1 = g[0], min(N - 1, g[-1] + T)
            # bout 중심이 이 스테이션에 할당된 경우만 (오할당 방지)
            mid = (b0 + b1) // 2
            if assign[mid] != k:
                continue
            feats = extract(coco[b0:b1 + 1], fps=fps)
            name, conf, _, _ = classify(feats)
            results.append({"station": k + 1, "b0": b0, "b1": b1,
                            "exercise": name, "conf": conf, "reps": len(g),
                            "sig_joint": sig_joint, "period_s": T / fps,
                            "feat_text": to_text(feats)})

    # 시간 겹침 정리: 50% 이상 겹치면 반복 많은 쪽 유지
    results.sort(key=lambda r: r["b0"])
    keep = []
    for r in results:
        ov = next((q for q in keep
                   if min(r["b1"], q["b1"]) - max(r["b0"], q["b0"])
                   > 0.5 * min(r["b1"] - r["b0"], q["b1"] - q["b0"])), None)
        if ov is None:
            keep.append(r)
        elif r["reps"] > ov["reps"]:
            keep[keep.index(ov)] = r
    keep.sort(key=lambda r: r["b0"])

    print(f"\n{'#':>2s} {'스테이션':>6s} {'구간(s)':>13s} {'주관절':10s} {'주기':>5s} {'운동':16s} {'반복':>4s}")
    print("-" * 72)
    final = []
    for bid, r in enumerate(keep, 1):
        t0, t1 = frames[r["b0"]] / fps, frames[r["b1"]] / fps
        print(f"{bid:2d} {r['station']:6d} {t0:6.1f}~{t1:5.1f} {r['sig_joint']:10s} "
              f"{r['period_s']:4.1f}s {r['exercise']:16s} {r['reps']:4d}")
        r.update({"bout": bid, "t0": t0, "t1": t1,
                  "frame_range": (int(frames[r["b0"]]), int(frames[r["b1"]]))})
        final.append(r)

    print(f"\n총 운동 구간: {len(final)}개")
    return final, frames, root, act, stations


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", default="sam_full")
    p.add_argument("--radius", type=float, default=700, help="스테이션 반경(mm)")
    p.add_argument("--min_frames", type=int, default=15, help="스테이션 최소 활동프레임")
    p.add_argument("--act_thr", type=float, default=120.0)
    p.add_argument("--speed_thr", type=float, default=250.0)
    p.add_argument("--corr", type=float, default=0.55, help="템플릿 매칭 상관 임계")
    p.add_argument("--min_reps", type=int, default=2, help="구간 최소 반복")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--mincutoff", type=float, default=1.0, help="One-Euro mincutoff(Hz)")
    p.add_argument("--beta", type=float, default=0.02, help="One-Euro beta(속도 적응)")
    p.add_argument("--debug", action="store_true")
    main(p.parse_args())
