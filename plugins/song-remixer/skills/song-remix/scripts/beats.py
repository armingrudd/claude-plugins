"""Beat grids from audio: onset strength, tempo candidates, one steady grid fitted to the onsets (its beat
where the hits start to rise, where a beat finder hears them), the feel and a local-tempo scan. Used by
analyze.py (the original) and check.py (the remix).

The grid is fitted, not tracked beat by beat: pop and dance recordings are made on a click, so one tempo
and one phase fit the whole song (or each part of it, when it changes tempo) to a few milliseconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

RATE = 22050
HOP = 128
FPS = RATE / HOP                  # 172.3 onset frames a second (5.8 ms)
NFFT = 512


def frame_time(i):
    """Time (s) of onset frame i: the centre of the later of the two STFT frames it compares."""
    return (NFFT / 2 + HOP * (np.asarray(i, dtype=np.float64) + 1)) / RATE


def time_frame(t):
    return np.asarray(t, dtype=np.float64) * RATE / HOP - NFFT / 2 / HOP - 1


def onset_env(x, sr: int = C.SR, weights=(1.0, 0.8, 0.4)) -> np.ndarray:
    """Spectral flux in log bands, the lows (kick) weighted most and the highs (hats) least, so the
    grid locks to kicks and snares rather than to offbeat hats. Normalized to unit standard deviation."""
    m = C.mono(x).astype(np.float32)
    y = ss.resample_poly(m, RATE, sr).astype(np.float32) if sr != RATE else m
    f, _, S = ss.stft(y, fs=RATE, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    mag = np.abs(S).astype(np.float32)
    edges = np.geomspace(40, 10000, 25)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (f >= a) & (f < b)
        if not sel.any():
            sel = np.zeros_like(f, dtype=bool)
            sel[int(np.argmin(np.abs(f - (a + b) / 2)))] = True
        rows.append(mag[sel].sum(0))
    B = np.array(rows)
    B = B / (B.mean(1, keepdims=True) + 1e-9)
    L = np.log1p(10 * B)
    fl = np.maximum(0, np.diff(L, axis=1))
    centres = np.sqrt(edges[:-1] * edges[1:])
    w = np.where(centres < 200, weights[0], np.where(centres < 2000, weights[1], weights[2]))
    o = (w[:, None] * fl).sum(0) / w.sum()
    o = np.maximum(0, o - uniform_filter1d(o, int(0.4 * FPS)))
    return (o / (o.std() + 1e-9)).astype(np.float64)


def flux_env(x, sr: int = C.SR) -> np.ndarray:
    """The onsets weighed as the Beat Saber mapper's beat finder weighs them, for check.py's beat lock where that
    plugin is not installed: the rise of every frequency bin's log magnitude, summed over the bins. A broadband hit
    (a kick's click, a snare) rises in many bins and counts most; a bass note's attack, in a few low ones, little.
    onset_env weighs every band alike and the lows most, which finds an original's beat in its drums; in a remix
    whose band and bass pulse across its beat (the original's beat a beat and a half of the remix's) it can hear that
    pulse over the kick where the mapper hears the kick (the self-test's 12/8 song remixed at 144: 96 found, the
    mapper's 144; with this one 144). The local mean taken off and unit standard deviation, as onset_env (fit_grid's
    thresholds are in those units)."""
    m = C.mono(x).astype(np.float32)
    y = ss.resample_poly(m, RATE, sr).astype(np.float32) if sr != RATE else m
    _, _, S = ss.stft(y, fs=RATE, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    L = np.log1p(100.0 * np.abs(S).astype(np.float32))
    o = np.maximum(0, np.diff(L, axis=1)).sum(0).astype(np.float64)
    o = np.maximum(0, o - uniform_filter1d(o, int(0.4 * FPS)))
    return o / (o.std() + 1e-9)


def prior(bpm, centre: float = 120.0, width: float = 0.7):
    return np.exp(-0.5 * (np.log2(np.asarray(bpm, dtype=np.float64) / centre) / width) ** 2)


def tempo_candidates(o, lo: float = 60.0, hi: float = 200.0, n: int = 5) -> list[tuple[float, float]]:
    """[(bpm, score)] best first: the onsets' autocorrelation at the beat period and its multiples,
    weighted by a broad preference for 90-160 BPM."""
    x = o - o.mean()
    m = len(x)
    F = np.fft.rfft(x, 2 * m)
    ac = np.fft.irfft(F * np.conj(F))[:m]
    ac = ac / (ac[0] + 1e-12)
    bpms = np.arange(lo, hi + 1e-9, 0.1)
    lags = 60 * FPS / bpms
    lag_idx = np.arange(m)
    comb = sum(np.interp(lags * k, lag_idx, ac) / k for k in (1, 2, 3, 4)) / sum(1 / k for k in (1, 2, 3, 4))
    sc = comb * prior(bpms)
    peaks, _ = ss.find_peaks(sc, distance=int(3 / 0.1))
    peaks = sorted(peaks, key=lambda i: -sc[i])[:n]
    return [(float(bpms[i]), float(sc[i])) for i in peaks]


def comb_fit(o, bpm_lo: float, bpm_hi: float, step: float, phase_step: float = 0.5, a: int = 0, b: int | None = None):
    """The tempo and phase (onset frames) that put the most onset strength on the beats of [a, b):
    (mean strength on the beats, bpm, phase frame)."""
    b = len(o) if b is None else b
    seg = o[a:b]
    idx = np.arange(len(seg))
    best = (-1.0, None, None)
    for bpm in np.arange(bpm_lo, bpm_hi + 1e-9, step):
        p = 60 * FPS / bpm
        nb = int((len(seg) - p) // p)
        if nb < 4:
            continue
        ph = np.arange(0, p, phase_step)
        v = np.interp(ph[:, None] + p * np.arange(nb)[None, :], idx, seg).mean(1)
        i = int(np.argmax(v))
        if v[i] > best[0]:
            best = (float(v[i]), float(bpm), float(ph[i] + a))
    return best


def peaks_near(o, phase: float, period: float, win: float = 1 / 6, thr: float = 0.5, a: int = 0, b: int | None = None):
    """For each grid beat in [a, b): the strongest onset within +-win of a beat, interpolated: (k, frame, strength)."""
    b = len(o) if b is None else b
    k0 = int(np.ceil((a - phase) / period))
    k1 = int(np.floor((b - 1 - phase) / period))
    out = []
    for k in range(k0, k1 + 1):
        c = phase + k * period
        lo, hi = int(np.floor(c - win * period)), int(np.ceil(c + win * period)) + 1
        if lo < 1 or hi >= len(o) - 1:
            continue
        j = lo + int(np.argmax(o[lo:hi]))
        if o[j] < thr or j in (lo, hi - 1):
            continue
        y0, y1, y2 = o[j - 1], o[j], o[j + 1]
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        out.append((k, j + float(np.clip(d, -0.5, 0.5)), float(y1)))
    return out


def ls_fit(o, phase: float, period: float, a: int = 0, b: int | None = None, iters: int = 4):
    """Least-squares fit of phase and period to the onset peaks near the beats (outliers dropped):
    (phase, period, residual ms, peaks used, [(k, residual ms)])."""
    used = []
    for _ in range(iters):
        pk = peaks_near(o, phase, period, a=a, b=b)
        if len(pk) < 8:
            break
        k = np.array([p[0] for p in pk], dtype=np.float64)
        t = np.array([p[1] for p in pk])
        w = np.sqrt(np.array([p[2] for p in pk]))
        r = t - (phase + k * period)
        mad = np.median(np.abs(r - np.median(r))) + 0.3
        keep = np.abs(r - np.median(r)) < 3 * mad
        A = np.stack([np.ones(keep.sum()), k[keep]], 1) * w[keep, None]
        sol, *_ = np.linalg.lstsq(A, t[keep] * w[keep], rcond=None)
        phase, period = float(sol[0]), float(sol[1])
        used = [(int(kk), float(tt)) for kk, tt in zip(k[keep], t[keep])]
    if not used:
        return phase, period, float("nan"), 0, []
    k = np.array([u[0] for u in used], dtype=np.float64)
    t = np.array([u[1] for u in used])
    res = (t - (phase + k * period)) / FPS * 1000
    return phase, period, float(np.sqrt(np.mean(res ** 2))), len(used), list(zip(k.astype(int).tolist(), res.tolist()))


def fit_grid(o, bpm: float | None = None, lo: float = 60.0, hi: float = 200.0, a: int = 0, b: int | None = None):
    """A steady grid on onset frames [a, b): dict(bpm, phase (frames), period (frames), residual_ms, used,
    candidates, residuals)."""
    cands = tempo_candidates(o[a:b], lo, hi) if bpm is None else [(float(bpm), 1.0)]
    tried = []
    for c, sc in cands[:3]:
        s, bb, ph = comb_fit(o, c * 0.985, c * 1.015, 0.02, 1.0, a, b)
        if bb is None:
            continue
        s, bb, ph = comb_fit(o, bb - 0.03, bb + 0.03, 0.002, 0.25, a, b)
        tried.append((s * prior(bb) if bpm is None else s, s, bb, ph))
    if not tried:
        raise ValueError("no steady beat found")
    tried.sort(key=lambda x: -x[0])
    _, s, bb, ph = tried[0]
    phase, period, res, used, rr = ls_fit(o, ph, 60 * FPS / bb, a, b)
    return dict(bpm=60 * FPS / period, phase=phase, period=period, residual_ms=res, used=used, strength=s,
                candidates=[(round(c, 2), round(sc, 3)) for c, sc in cands], residuals=rr)


def drift(residuals, parts: int = 4) -> list[float]:
    """Median residual (ms) in each quarter of the beats used: a steady grid has them all within ~10 ms."""
    if not residuals:
        return []
    r = np.array(residuals, dtype=np.float64)
    chunks = np.array_split(r[np.argsort(r[:, 0])], parts)
    return [float(np.median(c[:, 1])) if len(c) else float("nan") for c in chunks]


def local_tempi(o, bpm: float, win_s: float = 24.0, hop_s: float = 8.0, tol: float = 0.06):
    """[(time s, local bpm, strength)]: the best tempo within +-tol of bpm in sliding windows."""
    out = []
    w, h = int(win_s * FPS), int(hop_s * FPS)
    for a in range(0, max(1, len(o) - w + 1), h):
        s, bb, _ = comb_fit(o, bpm * (1 - tol), bpm * (1 + tol), 0.05, 1.0, a, a + w)
        if bb is not None:
            out.append((float(frame_time(a + w / 2)), bb, s))
    return out


def beat_feel(envs, times, bins: int = 48, thr: float = 1.5) -> dict:
    """How the beats divide: in three (a triplet feel: a song in 6/8 or 12/8, its beat the dotted
    quarter) or in two and four (straight 8ths and 16ths). Each onset envelope is folded on the beats
    (`times`, one beat from each to the next), `bins` points a beat, and the profiles are added; its
    3rd harmonic against the mean of its 2nd and 4th says which: onsets a third of a beat apart make
    the 3rd, a half or a quarter apart the 2nd and the 4th (the beat itself makes all three alike, and
    the grid's phase changes none). A shuffle (swung 8ths) counts as three. Returns the subdivision
    (3 or 4), that ratio and the harmonics."""
    times = np.asarray(times, dtype=np.float64)
    prof = np.zeros(bins)
    for o in envs:
        p, n = np.zeros(bins), 0
        for t0, t1 in zip(times[:-1], times[1:]):
            fi = np.round(time_frame(t0 + (t1 - t0) * np.arange(bins) / bins)).astype(int)
            if fi[0] < 1 or fi[-1] >= len(o) - 1:
                continue
            p += np.maximum(np.maximum(o[fi - 1], o[fi]), o[fi + 1])     # (a frame's jitter either way)
            n += 1
        if n and p.max() > 0:
            prof += p / p.max()
    F = np.abs(np.fft.rfft(prof - prof.mean()))
    h2, h3, h4 = (float(F[i]) for i in (2, 3, 4))
    ratio = h3 / ((h2 + h4) / 2 + 1e-9)
    return dict(subdivision=3 if ratio > thr else 4, ratio=round(ratio, 2), harmonics=[round(h, 3) for h in (h2, h3, h4)])

