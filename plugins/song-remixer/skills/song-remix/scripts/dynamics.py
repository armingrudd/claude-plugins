"""Gain processors for the remix: a feed-forward compressor, a soft clipper run at 4x the sample rate, a
peak limiter and the sidechain duck. Each returns a gain curve (or processed audio) and changes nothing
else, so the voice's samples stay the original's (only its gain moves: check.py divides it out)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402
from scipy.ndimage import maximum_filter1d, uniform_filter1d  # noqa: E402

SR = C.SR


def smooth_db(gdb, att, rel, D=32):
    """Smoothing of a gain curve in dB (negative = reduction) with an attack and a release, on every D-th sample."""
    q = gdb[::D]
    out = np.empty_like(q)
    ca, cr = np.exp(-D / (att * SR)), np.exp(-D / (rel * SR))
    cur = 0.0
    for i, v in enumerate(q):
        cur = v + (cur - v) * (ca if v < cur else cr)
        out[i] = cur
    return np.interp(np.arange(len(gdb)), np.arange(len(out)) * D, out)


def comp_gain(x, thr, ratio, knee=6.0, att=0.01, rel=0.15, win=0.01):
    """Feed-forward compressor, stereo-linked, level from a 10 ms RMS: the gain curve (linear)."""
    lv = 10 * np.log10(np.maximum(uniform_filter1d((np.asarray(x, dtype=np.float64) ** 2).mean(1), int(win * SR)), 1e-20))
    over = lv - thr
    gdb = np.where(over <= -knee / 2, 0.0,
                   np.where(over >= knee / 2, -(1 - 1 / ratio) * over, -(1 - 1 / ratio) * (over + knee / 2) ** 2 / (2 * knee)))
    return 10 ** (smooth_db(gdb, att, rel) / 20)


def knee_clip(x, ceil, knee_db):
    """Linear up to knee_db under the ceiling, then a tanh curve that reaches the ceiling (slope 1 at the knee)."""
    a = ceil * 10 ** (-knee_db / 20)
    m = np.abs(x)
    over = m > a
    y = x.copy()
    y[over] = np.sign(x[over]) * (a + (ceil - a) * np.tanh((m[over] - a) / (ceil - a)))
    return y


def os_clip(x, ceil, knee_db, os_=4, blk=1 << 18, pad=512):
    """knee_clip at 4x the sample rate (no aliasing from the clipped peaks), block by block."""
    out = np.empty_like(x)
    n = len(x)
    for s in range(0, n, blk):
        a, b = max(0, s - pad), min(n, s + blk + pad)
        up = ss.resample_poly(x[a:b], os_, 1, axis=0)
        dn = ss.resample_poly(knee_clip(up, ceil, knee_db), 1, os_, axis=0)
        out[s:min(n, s + blk)] = dn[s - a:s - a + min(blk, n - s)]
    return out


def limiter_gain(peak, ceil, rel_s=0.08, D=32):
    """Peak limiter: instant attack over a 3 ms look-around, release rel_s: the gain curve (linear)."""
    W = int(0.003 * SR)
    req = np.minimum(1.0, ceil / np.maximum(maximum_filter1d(peak, 2 * W + 1), 1e-9))
    rq = req[::D]
    g_ = np.empty_like(rq)
    cur = 1.0
    rel = np.exp(-D / (rel_s * SR))
    for i, r in enumerate(rq):
        cur = r if r < cur else r + (cur - r) * rel
        g_[i] = cur
    g_ = np.minimum(np.interp(np.arange(len(peak)), np.arange(len(g_)) * D, g_), req)
    return np.minimum(uniform_filter1d(g_, W), req)


def sung_level(x) -> float:
    """RMS (dB) of a vocal bus over the stretches where it sings (50 ms level over 0.3 x its 99th percentile)."""
    e = np.sqrt(np.maximum(uniform_filter1d((np.asarray(x, dtype=np.float64) ** 2).mean(1), int(0.05 * SR)), 0))
    nz = e[e > 1e-5]
    if not len(nz):
        return -120.0
    act = e > 0.3 * np.percentile(nz, 99)
    return float(10 * np.log10(np.mean((np.asarray(x, dtype=np.float64)[act] ** 2).mean(1)) + 1e-20))


def duck(kick_times, n: int, depth: np.ndarray, rel_s: float):
    """Sidechain gain (n,): each kick ducks by depth (per sample, 0-1) and recovers over rel_s."""
    t_all = np.arange(n) / SR
    kt = np.sort(np.asarray(kick_times, dtype=np.float64))
    if not len(kt):
        return np.ones(n, dtype=np.float32)
    idx = np.searchsorted(kt, t_all, side="right") - 1
    since = np.where(idx >= 0, t_all - kt[np.maximum(idx, 0)], 99.0)
    d = (1 - np.clip(since / rel_s, 0, 1)) ** 1.6 * np.clip(since / 0.004, 0, 1)
    dep = ss.sosfiltfilt(C.sos("low", 20), depth)
    return (1 - dep * d).astype(np.float32)
