"""
One-Euro 필터 (Casiez et al. 2012) — 속도 적응형 저역통과.
느릴 때 강하게 평활(지터 제거), 빠를 때 약하게(지연 최소) → 반복 동작 보존.
"""
import math

import numpy as np


def _alpha(cutoff, freq):
    tau = 1.0 / (2 * math.pi * cutoff)
    te = 1.0 / freq
    return 1.0 / (1.0 + tau / te)


def one_euro(x, freq=30.0, mincutoff=1.0, beta=0.02, dcutoff=1.0):
    """1D 신호에 One-Euro 필터 적용."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.copy()
    out = np.empty_like(x)
    out[0] = x[0]
    x_prev, dx_prev = x[0], 0.0
    a_d = _alpha(dcutoff, freq)
    for i in range(1, len(x)):
        dx = (x[i] - x_prev) * freq
        dx_hat = a_d * dx + (1 - a_d) * dx_prev
        cutoff = mincutoff + beta * abs(dx_hat)
        a = _alpha(cutoff, freq)
        x_hat = a * x[i] + (1 - a) * x_prev
        out[i] = x_hat
        x_prev, dx_prev = x_hat, dx_hat
    return out
