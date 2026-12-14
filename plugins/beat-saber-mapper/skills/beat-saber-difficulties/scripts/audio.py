"""Audio features for mapping: onset strength, onsets and loudness.

Needs numpy and soundfile (libsndfile reads the Ogg Vorbis .egg files that
Beat Saber uses). Results are cached next to nothing: call `analyze` once
per song and reuse the object.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np
import soundfile as sf

HOP = 512
NFFT = 2048


@dataclass
class Audio:
    sr: int
    duration: float
    hop_s: float
    flux: np.ndarray        # onset strength per frame, 0..1
    flux_low: np.ndarray    # onset strength, bass band (kick)
    flux_high: np.ndarray   # onset strength, upper bands (snare/hats/vocals)
    rms: np.ndarray         # loudness per frame, 0..1
    onsets: np.ndarray      # onset times (s)
    _sorted_flux: np.ndarray
    centroid: np.ndarray | None = None   # spectral centroid (Hz) per frame

    def frame(self, t: float) -> int:
        return int(np.clip(round(t / self.hop_s), 0, len(self.flux) - 1))

    def strength(self, t: float, win: float = 0.035) -> float:
        """Strongest onset strength within +-win seconds of t (0..1)."""
        a, b = self.frame(t - win), self.frame(t + win)
        return float(self.flux[a:b + 1].max())

    def percentile(self, t: float, win: float = 0.035) -> float:
        """Where the onset strength near t ranks among all frames (0..1)."""
        v = self.strength(t, win)
        return float(np.searchsorted(self._sorted_flux, v) / len(self._sorted_flux))

    def loudness(self, t0: float, t1: float) -> float:
        a, b = self.frame(t0), self.frame(t1)
        return float(self.rms[a:max(b, a + 1)].mean())

    def nearest_onset(self, t: float) -> float:
        if len(self.onsets) == 0:
            return float("inf")
        i = np.searchsorted(self.onsets, t)
        best = float("inf")
        for j in (i - 1, i):
            if 0 <= j < len(self.onsets):
                best = min(best, abs(self.onsets[j] - t))
        return best


def estimate_tempo(a: "Audio", lo: float = 70.0, hi: float = 200.0) -> float:
    """Main tempo in BPM from the autocorrelation of the onset strength.

    Beat Saber mappers usually pick a BPM between ~80 and ~180, so tempos are
    weighted towards 120 and octave errors are resolved towards that range.
    """
    x = a.flux - a.flux.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0] if ac[0] else 1.0
    lags = np.arange(1, n)
    bpm = 60.0 / (lags * a.hop_s)
    sel = (bpm >= lo) & (bpm <= hi)
    lag_sel, bpm_sel = lags[sel], bpm[sel]
    # a beat period also explains its double/half: add those autocorrelations
    strength = ac[lag_sel].copy()
    for mult in (2, 4):
        idx = lag_sel * mult
        ok = idx < n
        strength[ok] += 0.5 * ac[idx[ok]]
    prior = np.exp(-0.5 * (np.log2(bpm_sel / 120.0) / 0.9) ** 2)
    k = int(np.argmax(strength * prior))
    # parabolic refinement of the lag
    lag = float(lag_sel[k])
    if 0 < k < len(lag_sel) - 1:
        y0, y1, y2 = strength[k - 1] * prior[k - 1], strength[k] * prior[k], strength[k + 1] * prior[k + 1]
        den = y0 - 2 * y1 + y2
        if den:
            lag += 0.5 * (y0 - y2) / den * (lag_sel[k + 1] - lag_sel[k])
    return 60.0 / (lag * a.hop_s)


PRIOR_WEIGHT = 1.5       # a beat the beat model hears raises the onset envelope near it by this much of its 95th percentile
PRIOR_WIDTH = 0.1        # ... evenly over this share of a beat before and after it


def track_beats(a: "Audio", bpm: float, tightness: float = 120.0, prior=None, down=None,
                stretches=None) -> np.ndarray:
    """Beat times (s) by dynamic programming (Ellis 2007): follow strong onsets
    while keeping beat-to-beat spacing close to the tempo. Handles songs whose
    tempo drifts (live recordings). prior (and down): beat (and downbeat) times a trained beat
    tracker heard (beat_model): each raises the envelope evenly around it (PRIOR_WIDTH), so the
    beat follows them where the song's strongest onsets are its off-beats (hi-hats, an off-beat
    bass), at the same tempo, and within that stretch still sits where the onsets are: the model's
    beats come 10-40 ms after them in some songs, and a beat already on them does not move.
    stretches: (from s, to s, beat s) where the song keeps another tempo (beat_model.tempo_stretches:
    a slower chorus): the spacing kept close to that beat there."""
    period = 60.0 / bpm / a.hop_s
    env = a.flux / (a.flux.std() + 1e-9)
    # smooth with a short window so near-misses still count
    win = np.exp(-0.5 * (np.arange(-int(period / 8) - 1, int(period / 8) + 2) / max(period / 32, 1)) ** 2)
    env = np.convolve(env, win / win.sum(), mode="same")
    if prior is not None and len(prior):
        h = PRIOR_WEIGHT * float(np.percentile(env, 95))
        w = max(1, int(round(PRIOR_WIDTH * period)))
        bump = np.zeros_like(env)
        for t in list(prior) + list(down if down is not None else ()):
            f = int(round(float(t) / a.hop_s))
            bump[max(f - w, 0):max(min(f + w + 1, len(env)), 0)] = h
        env = env + bump
    n = len(env)
    score = env.copy()
    back = -np.ones(n, dtype=int)
    per = np.full(n, period)                               # (the beat expected to end at each frame)
    for s0, s1, b_s in stretches or ():
        per[max(int(s0 / a.hop_s), 0):max(int(s1 / a.hop_s) + 1, 0)] = float(b_s) / a.hop_s
    lo, hi = int(round(per.min() / 2)), int(round(per.max() * 2))
    taus = np.arange(lo, hi + 1)
    penalty = -tightness * (np.log(taus / period)) ** 2
    log_taus = np.log(taus)
    for t in range(lo, n):
        prev = t - taus
        ok = prev >= 0
        pen = penalty[ok] if per[t] == period else -tightness * (log_taus[ok] - np.log(per[t])) ** 2
        cand = score[prev[ok]] + pen
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[t] = env[t] + cand[j]
            back[t] = prev[ok][j]
    # best end point in the last beat period
    tail = max(n - int(period), 0)
    t = tail + int(np.argmax(score[tail:]))
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    beats = np.array(beats[::-1], dtype=float) * a.hop_s
    # extend at the start so the grid covers the intro
    if len(beats) >= 2:
        p = np.median(np.diff(beats[:8]))
        pre = []
        b0 = beats[0] - p
        while b0 > -1e-6:
            pre.append(b0)
            b0 -= p
        beats = np.concatenate([np.array(pre[::-1]), beats])
    return beats


def refine_tempo(beats: np.ndarray, bpm: float) -> float:
    """The tempo the tracked beats really keep. A beat interval is a whole number of analysis
    frames (11.6 ms), so the median interval rounds the tempo (128 BPM comes out 129.2); a
    straight line through all the beats (each counted from the one before, so a skipped or
    doubled beat does not throw it, outliers dropped) gives it to a few hundredths."""
    bt = np.asarray(beats, dtype=float)
    if len(bt) < 16:
        return float(bpm)
    ibi = 60.0 / bpm
    k = np.concatenate([[0.0], np.cumsum(np.maximum(1.0, np.round(np.diff(bt) / ibi)))])
    keep = np.ones(len(bt), bool)
    slope = ibi
    for _ in range(4):
        slope, icpt = np.polyfit(k[keep], bt[keep], 1)
        res = np.abs(bt - (icpt + slope * k))
        keep = res < max(0.03, float(np.percentile(res, 80)))
    fit = 60.0 / slope
    return float(fit) if abs(fit - bpm) / bpm < 0.03 else float(bpm)


def comb_score(a: "Audio", bpm: float, flux: np.ndarray | None = None) -> float:
    """How well a steady grid at this tempo (at its best phase) lands on the song's sounds (`flux`: the
    onset strength of one band, a.flux_low for the kick; default the whole mix)."""
    flux = a.flux if flux is None else flux
    t = np.arange(len(flux)) * a.hop_s
    ibi = 60.0 / bpm
    g = np.arange(0.0, a.duration - ibi, ibi)
    return max(float(np.interp(g + ph, t, flux).mean()) for ph in np.arange(0.0, ibi, 0.006))


# A riff in dotted eighths over a four-on-the-floor kick can win the beat tracker at 2/3 of the beat
# (a 132 BPM dance song found at 88): the tempo 3:2 from the one found (either way) whose grid lands
# KICK_GRID_GAIN times better on the kick, and on the whole mix at least KICK_GRID_MIX as well, is the
# song's beat. (Of 160 songs, the one found at 88 had 1.38 and the mix's grid equal; no other came over
# 1.10 with the mix's at 0.97 or more.)
KICK_GRID_GAIN = 1.25
KICK_GRID_MIX = 0.97


def kick_tempo(a: "Audio", bpm: float) -> float:
    """The tempo 3:2 from `bpm` (either way, 70-220 BPM) whose grid lands KICK_GRID_GAIN times better on the
    kick (a.flux_low) and at least KICK_GRID_MIX as well on the whole mix: the song's beat under a riff the
    beat tracker took for it. Else bpm."""
    kick, mix = comb_score(a, bpm, a.flux_low), comb_score(a, bpm)
    for r in (1.5, 2 / 3):
        if not 70 <= bpm * r <= 220:
            continue
        alt = comb_tempo(a, comb_tempo(a, bpm * r), span=0.0004)
        if comb_score(a, alt, a.flux_low) >= KICK_GRID_GAIN * kick and comb_score(a, alt) >= KICK_GRID_MIX * mix:
            return alt
    return bpm


def comb_tempo(a: "Audio", bpm: float, span: float = 0.015) -> float:
    """The steady tempo (within +-span of bpm) whose beat grid, at its best phase, lands on the
    strongest sounds over the whole song. Beat tracking can lose its place for a few beats; a
    grid over the whole song cannot, and finds the tempo to ~0.03%."""
    t = np.arange(len(a.flux)) * a.hop_s
    best = (-1.0, bpm)
    for b in bpm * (1 + np.linspace(-span, span, 121)):
        ibi = 60.0 / b
        g = np.arange(0.0, a.duration - ibi, ibi)
        if len(g) < 16:
            return float(bpm)
        sc = max(float(np.interp(g + ph, t, a.flux).mean()) for ph in np.arange(0.0, ibi, 0.006))
        if sc > best[0]:
            best = (sc, float(b))
    return best[1]


BPM_RANGE = (70.0, 220.0)    # the tempos find_beats takes a song's beat at (and beat_model a tempo change at)
# A whole BPM (as songs are made at) for the tempo measured when its grid keeps within BPM_WHOLE_DRIFT_S of the
# measured tempo's from the song's middle to its ends: the blocks on the grid's lines go there (SNAP_S 12 ms) and
# the wiki keeps a measured decimal BPM that fits better. (Of 160 songs, 115 measured within 0.05 BPM of a whole
# one: 101 within 4.5 ms, the measuring's own noise on songs made at a whole BPM; 11 at 5.4-17.5 ms, a rip a hair
# fast or a band without a click, were rounded until 1.9.0, their grid up to 35 ms off the music by the end.)
BPM_WHOLE_DRIFT_S = 0.005


def find_beats(a: "Audio") -> tuple[float, np.ndarray]:
    """Tempo + beat times. Tries tempos related by 3:2 / 4:3 (the usual mistakes
    with swung or triplet-feel music) and keeps the one whose beats land on the
    strongest sounds. When none of them tracks 8 beats (a clip of a few seconds): the
    first estimate, tracked as it is (until 1.9.1 that stopped with a TypeError)."""
    base = estimate_tempo(a)
    env = a.flux
    mean_env = env.mean() + 1e-9
    best = None
    for r in (1.0, 1.5, 2 / 3, 4 / 3, 0.75):
        bpm = base * r
        if not BPM_RANGE[0] <= bpm <= BPM_RANGE[1]:
            continue
        beats = track_beats(a, bpm)
        if len(beats) < 8:
            continue
        idx = np.clip(np.round(beats / a.hop_s).astype(int), 0, len(env) - 1)
        on = np.array([env[max(i - 2, 0):i + 3].max() for i in idx]).mean() / mean_env
        # small preference for the first estimate and for 90-180 BPM
        pref = (1.04 if r == 1.0 else 1.0) * (1.0 if 90 <= bpm <= 180 else 0.95)
        s = on * pref
        if best is None or s > best[0]:
            ibi = np.median(np.diff(beats))
            best = (s, 60.0 / ibi, beats)
    if best is None:
        return round(float(base), 3), track_beats(a, base)
    bpm, beats = refine_tempo(best[2], best[1]), best[2]
    exact = comb_tempo(a, bpm)
    exact = comb_tempo(a, exact, span=0.0004)              # then finer, around it (~0.001%)
    exact = kick_tempo(a, exact)                           # (the kick's beat over a riff 3:2 from it)
    if abs(exact - best[1]) / best[1] > 0.003:           # tracked at a period that was off: track again
        beats = track_beats(a, exact)
    return round(whole_bpm(exact, a.duration), 3), beats


def whole_bpm(bpm: float, duration: float) -> float:
    """The whole BPM nearest a measured tempo when its grid keeps within BPM_WHOLE_DRIFT_S of the measured
    one's from the song's middle to its ends (a song made at a whole BPM), else the tempo as measured."""
    whole = float(round(bpm))
    return whole if duration / 2 * abs(bpm - whole) / bpm <= BPM_WHOLE_DRIFT_S else float(bpm)


BALLAD_BPM = 80.0        # a felt pulse slower than this is a ballad's (music_profile)
# rock by its guitars: the louder frames' median share of their energy in the guitar band (1-6 kHz) at least
# GUITAR_ROCK, with a kick on at most GUITAR_KICK_MAX of the beats (more is a dance song's four on the floor).
# (Tried on songs whose type was known, it found about two in five rock songs, half of them typed hip-hop or
# four-on-the-floor before, against one in a hundred and thirty of the others. On a library of 160 songs,
# 2026-12-14: 10 of 20 rock and metal songs, and 2 others with loud guitars; the older rule by brightness and
# backbeat, dropped in 1.9.0, found 1 more and took 5 others for rock, pop and dance songs and a disco cover.)
GUITAR_ROCK = 0.27
GUITAR_KICK_MAX = 0.93


def music_profile(a: "Audio", beats: np.ndarray, bpm: float) -> dict:
    """Rough type of music from the audio, to pick fitting general dance moves.

    kick_every_beat: share of beats with a clear bass hit (four-on-the-floor ~ high)
    offbeat: how strong the half-beats are compared with the beats (syncopation)
    punch: how percussive the song is; bright: how much treble; loud_steady: how evenly loud
    guitar_band: the louder frames' share of energy in 1-6 kHz (distorted guitars: rock)
    """
    if len(beats) < 8:
        return {"family": "pop"}
    # fold very fast tempos to the felt pulse (hip-hop at 86 BPM is often tracked at 172); not under the
    # ballad line (a 156-159 BPM rock or dance song is no 78-79 BPM ballad)
    eff = bpm
    bt = beats
    punch0 = float(a.flux.mean())
    if bpm / 2 >= BALLAD_BPM:
        eff, bt = bpm / 2, beats[::2]
    elif bpm < 80 and punch0 >= 0.15:
        eff = bpm * 2          # a punchy song tracked at half speed
    bt = bt[(bt > 1) & (bt < a.duration - 1)]
    fr = lambda t: min(max(int(round(t / a.hop_s)), 0), len(a.flux) - 1)  # noqa: E731
    pk = lambda arr, t: arr[max(fr(t) - 2, 0):fr(t) + 3].max()  # noqa: E731
    low = np.array([pk(a.flux_low, t) for t in bt])
    high = np.array([pk(a.flux_high, t) for t in bt])
    kick_every_beat = float((low > max(0.25, np.percentile(a.flux_low, 80))).mean())
    # four-on-the-floor: bass hits about equally strong on every beat (low spread)
    kick_spread = float(np.std(low) / (np.mean(low) + 1e-9))
    # backbeat: snare (treble) stronger on beats 2 and 4 than on 1 and 3
    backbeat = float(max(high[1::2].mean(), high[0::2].mean()) / (min(high[1::2].mean(), high[0::2].mean()) + 1e-9))
    mids = (bt[:-1] + bt[1:]) / 2
    on = np.array([pk(a.flux, t) for t in bt]).mean()
    off = np.array([pk(a.flux, t) for t in mids]).mean()
    offbeat = float(off / (on + 1e-9))
    punch = float(a.flux.mean())
    bright = float(np.median(a.centroid)) if a.centroid is not None else 2000.0
    loud_steady = float(1.0 - np.std(a.rms) / (np.mean(a.rms) + 1e-9))
    g = getattr(a, "guitar", None)
    guitar = float(np.median(g[a.rms >= np.percentile(a.rms, 30)])) if g is not None and len(g) == len(a.rms) else None
    if eff < BALLAD_BPM or punch < 0.08:
        fam = "ballad"
    elif guitar is not None and guitar >= GUITAR_ROCK and kick_every_beat <= GUITAR_KICK_MAX:
        fam = "rock"           # (distorted guitars fill the guitar band; a kick on nearly every beat is a dance song's)
    elif eff <= 105 and (kick_spread >= 0.45 or backbeat >= 1.25):
        fam = "hiphop"
    elif 110 <= eff <= 140 and kick_every_beat >= 0.7 and kick_spread < 0.45:
        fam = "four_on_floor"
    else:
        fam = "pop"
    return {"family": fam, "bpm": round(bpm, 1), "felt_bpm": round(eff, 1), "kick_every_beat": round(kick_every_beat, 2),
            "kick_spread": round(kick_spread, 2), "backbeat": round(backbeat, 2), "offbeat": round(offbeat, 2),
            "punch": round(punch, 3), "bright_hz": round(bright), "loud_steady": round(loud_steady, 2),
            **({"guitar_band": round(guitar, 3)} if guitar is not None else {})}


def beat_time(beats: np.ndarray, pos: float) -> float:
    """Time (s) of a fractional beat position on the tracked grid (extrapolates at the ends)."""
    k = int(np.floor(pos))
    if len(beats) < 2:
        return float(pos)
    if k < 0:
        return float(beats[0] + pos * (beats[1] - beats[0]))
    if k >= len(beats) - 1:
        p = beats[-1] - beats[-2]
        return float(beats[-1] + (pos - (len(beats) - 1)) * p)
    return float(beats[k] + (pos - k) * (beats[k + 1] - beats[k]))


def _xcorr_lag(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag k (frames) maximising corr(x[t], y[t-k]), and the correlation there."""
    x = (x - x.mean()) / (x.std() + 1e-9)
    y = (y - y.mean()) / (y.std() + 1e-9)
    n = len(x) + len(y)
    f = np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n))
    c = np.fft.irfft(f, n)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([c[:max_lag + 1], c[-max_lag:]])
    k = int(np.argmax(vals))
    overlap = max(min(len(x), len(y)) - abs(lags[k]), 1)
    return int(lags[k]), float(vals[k] / overlap)


def _band_feat(a: "Audio") -> np.ndarray:
    """Log band energies smoothed over ~50 ms: a fingerprint that survives re-encoding."""
    b = a.bands.astype(np.float64)
    k = np.ones(5) / 5
    return np.stack([np.convolve(b[:, i], k, mode="same") for i in range(b.shape[1])], axis=1)


def sound_similarity(a: "Audio", t_ref: float, times, length: float = 0.4) -> np.ndarray:
    """How much the sound starting at each of `times` is like the one starting at t_ref (-1..1):
    the melody-range band energies (about 200 Hz - 4 kHz) over `length` seconds, with the overall
    swell of loudness taken out. A sung word that comes back (a chorus's hook, a chant) scores high
    wherever it is sung again, over other drums too; the same backing bar without the word scores
    low."""
    F = getattr(a, "_sim_feat", None)
    if F is None:
        F = _band_feat(a)[:, 4:14]
        F = F - np.convolve(F.mean(axis=1), np.ones(101) / 101, mode="same")[:, None]
        a._sim_feat = F
    n = max(1, int(round(length / a.hop_s)))

    def vec(t):
        f = a.frame(t)
        v = F[f:f + n]
        if len(v) < n:
            v = np.vstack([v, np.zeros((n - len(v), F.shape[1]))])
        v = v.ravel() - v.mean()
        return v / (np.linalg.norm(v) + 1e-9)

    ref = vec(t_ref)
    return np.array([float(ref @ vec(t)) for t in times])


def align_pieces(base: "Audio", other: "Audio", win_s: float = 4.0, hop_s: float = 1.0) -> list[dict]:
    """Line up two recordings of the same song, piece by piece (handles different edits).

    For each `win_s` chunk of `other` (every `hop_s`), find where it best matches in
    `base`. Returns one dict per chunk: other_t (chunk centre), shift_s (add to other
    times), corr (0..1 match quality)."""
    fb, fo = _band_feat(base), _band_feat(other)
    hop = base.hop_s
    if abs(other.hop_s - hop) > 1e-9:
        # different sample rates -> different frame lengths: resample onto base's frame grid
        t_o = np.arange(len(fo)) * other.hop_s
        t_new = np.arange(0, t_o[-1], hop)
        fo = np.stack([np.interp(t_new, t_o, fo[:, i]) for i in range(fo.shape[1])], axis=1)
    W, H = int(win_s / hop), int(hop_s / hop)
    nb = len(fb)
    nfft = 1 << int(np.ceil(np.log2(nb + W)))
    # Pearson correlation of the chunk with every base window, per band then summed.
    # Centring the chunk per band removes each base window's band means automatically;
    # the base window variance comes from running sums.
    FB = np.fft.rfft(fb, nfft, axis=0)
    c1 = np.concatenate([np.zeros((1, fb.shape[1])), np.cumsum(fb, axis=0)])
    c2 = np.concatenate([np.zeros((1, fb.shape[1])), np.cumsum(fb ** 2, axis=0)])
    s1 = c1[W:] - c1[:-W]
    s2 = c2[W:] - c2[:-W]
    base_var = (s2 - s1 ** 2 / W).sum(axis=1)        # sum over bands of window variance * W
    out = []
    for s in range(0, len(fo) - W, H):
        chunk = fo[s:s + W]
        chunk = chunk - chunk.mean(axis=0, keepdims=True)
        e_o = float((chunk ** 2).sum())
        if e_o < 1e-3:                                 # silence: nothing to match
            continue
        FC = np.fft.rfft(chunk[::-1], nfft, axis=0)
        c = np.fft.irfft(FB * FC, nfft, axis=0).sum(axis=1)[W - 1:W - 1 + len(base_var)]
        ncc = c / (np.sqrt(np.maximum(base_var, 1e-9) * e_o))
        def refined(j):
            frac = 0.0
            if 0 < j < len(ncc) - 1:
                den = ncc[j - 1] - 2 * ncc[j] + ncc[j + 1]
                if den:
                    frac = 0.5 * (ncc[j - 1] - ncc[j + 1]) / den
            return (j + frac - s) * hop
        j = int(np.argmax(ncc))
        # the next-best places too (a repeated chorus matches in several places): the five
        # strongest peaks at least a second apart
        cands, sep, work = [], int(1.0 / hop), ncc.copy()
        for _ in range(5):
            k = int(np.argmax(work))
            if not np.isfinite(work[k]) or work[k] < 0.25:
                break
            cands.append((refined(k), float(ncc[k])))
            work[max(0, k - sep):k + sep + 1] = -np.inf
        out.append({"other_t": (s + W / 2) * hop, "shift_s": refined(j), "corr": float(ncc[j]), "cands": cands})
    return out


def piecewise_map(pieces: list[dict], min_corr: float = 0.55, tol_s: float = 0.04):
    """Clean the chunk matches into a time map other->base.

    A chunk is trusted when it matches well and agrees with a neighbour (so a
    single lucky match in the wrong place is ignored). Returns a function
    t_other -> t_base (or None where that part of `other` has no match)."""
    good = []
    for i, p in enumerate(pieces):
        if p["corr"] < min_corr:
            continue
        nb = [q for q in pieces[max(0, i - 2):i + 3] if q is not p and q["corr"] >= min_corr]
        if any(abs(q["shift_s"] - p["shift_s"]) <= tol_s for q in nb):
            good.append(p)
    ts = np.array([g["other_t"] for g in good])
    sh = np.array([g["shift_s"] for g in good])

    def f(t: float):
        if len(ts) == 0:
            return None
        i = int(np.argmin(np.abs(ts - t)))
        if abs(ts[i] - t) > 1.6:       # no trusted chunk near this moment
            return None
        # use the median shift of trusted chunks around it that agree with the nearest one
        near = sh[(np.abs(ts - t) <= 2.1) & (np.abs(sh - sh[i]) <= tol_s)]
        return float(t + np.median(near))
    return f, good


def align(base: "Audio", other: "Audio", max_shift_s: float = 15.0) -> dict:
    """How many seconds to add to `other`'s times to land on the same moment in `base`.

    Also checks the two recordings run at the same speed (same edit): the lag
    is measured again on the first and last third and must agree."""
    max_lag = int(max_shift_s / base.hop_s)
    lag, corr = _xcorr_lag(base.flux, other.flux, max_lag)
    hop = base.hop_s
    # refine around the lag in the first and last thirds
    parts = []
    n = min(len(base.flux), len(other.flux))
    for a0, a1 in ((0, n // 3), (2 * n // 3, n)):
        seg_b = base.flux[a0:a1]
        o0 = max(a0 - lag - int(1 / hop), 0)
        seg_o = other.flux[o0:o0 + (a1 - a0) + int(2 / hop)]
        if len(seg_o) < 50 or len(seg_b) < 50:
            continue
        l2, c2 = _xcorr_lag(seg_b, seg_o, int(1.5 / hop))
        parts.append(((l2 + (a0 - o0)) * hop, c2))
    drift = abs(parts[0][0] - parts[-1][0]) if len(parts) == 2 else None
    return {"shift_s": lag * hop, "corr": corr, "parts": parts, "drift_s": drift,
            "same_recording": corr > 0.3 and (drift is None or drift < 0.03)}


def _norm(x: np.ndarray) -> np.ndarray:
    hi = np.percentile(x, 99.5) if len(x) else 1.0
    return np.clip(x / (hi if hi > 0 else 1.0), 0, 1)


def analyze(path: str | Path) -> Audio:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    au = analyze_array(y.mean(axis=1), sr)
    au.path = str(path)                 # (sabers.py hears it again as the preview does)
    return au


def analyze_array(y: np.ndarray, sr: int) -> Audio:
    """analyze() for samples already read (mono): a separated part of the song, say."""
    y = np.asarray(y, dtype=np.float32)
    dur = len(y) / sr
    # centre the frames: frame i covers i*HOP +- NFFT/2, so its time is i*HOP
    y = np.pad(y, (NFFT // 2, NFFT // 2))
    if len(y) < NFFT:
        y = np.pad(y, (0, NFFT - len(y)))
    n_frames = 1 + (len(y) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    win = np.hanning(NFFT).astype(np.float32)
    frames = y[idx] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))
    logmag = np.log1p(100.0 * mag)
    diff = np.maximum(logmag[1:] - logmag[:-1], 0)
    diff = np.vstack([np.zeros((1, diff.shape[1]), dtype=diff.dtype), diff])
    freqs = np.fft.rfftfreq(NFFT, 1.0 / sr)
    low = freqs < 150
    flux = _norm(diff.sum(axis=1))
    flux_low = _norm(diff[:, low].sum(axis=1))
    flux_high = _norm(diff[:, ~low].sum(axis=1))
    rms = _norm(np.sqrt((frames ** 2).mean(axis=1)))
    hop_s = HOP / sr

    # Peak picking: local maximum over +-50 ms that stands out of the local average.
    w = max(1, int(0.05 / hop_s))
    avg_w = max(1, int(0.5 / hop_s))
    pad = np.pad(flux, (w, w), mode="edge")
    local_max = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1).max(axis=1)
    kernel = np.ones(2 * avg_w + 1) / (2 * avg_w + 1)
    local_avg = np.convolve(flux, kernel, mode="same")
    peaks = np.where((flux >= local_max) & (flux > local_avg + 0.08) & (flux > 0.1))[0]
    onsets = peaks * hop_s
    centroid = (mag * freqs[None, :]).sum(axis=1) / (mag.sum(axis=1) + 1e-9)
    # 16 log-spaced band energies (60 Hz - 8 kHz): a fingerprint for lining up two recordings
    edges = np.geomspace(60, min(8000, sr / 2 - 1), 17)
    bands = np.stack([np.log1p((mag[:, (freqs >= lo) & (freqs < hi)] ** 2).sum(axis=1))
                      for lo, hi in zip(edges[:-1], edges[1:])], axis=1).astype(np.float32)
    # the harmony: energy per pitch class (110 Hz - 4 kHz), each frame's share: two bars playing the
    # same chords match here even where the drums differ (choreo.py finds the parts played again)
    sel = (freqs >= 110) & (freqs <= 4000)
    pcs = (np.round(12 * np.log2(freqs[sel] / 440.0)) % 12).astype(int)
    fold = np.zeros((int(sel.sum()), 12), dtype=np.float32)
    fold[np.arange(int(sel.sum())), pcs] = 1.0
    ch = (mag[:, sel] ** 2) @ fold
    chroma = (ch / (ch.sum(axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    au = Audio(sr, dur, hop_s, flux, flux_low, flux_high, rms, onsets, np.sort(flux), centroid)
    au.path = None
    au.bands = bands
    au.chroma = chroma
    au.tonal = _tonal_hold(logmag, freqs)
    au.sing = _melody_onsets(diff, freqs, au.tonal)
    # each frame's share of its energy in the guitar band (1-6 kHz): distorted guitars fill it (music_profile)
    pw = mag ** 2
    au.guitar = (pw[:, (freqs >= 1000) & (freqs <= 6000)].sum(axis=1) / (pw.sum(axis=1) + 1e-12)).astype(np.float32)
    return au


def _melody_onsets(diff: np.ndarray, freqs: np.ndarray, tonal: np.ndarray) -> np.ndarray:
    """Per frame, 0..1: a sung or played note starting (a voice's syllable, a violin's note):
    a rise in the melody range (250 Hz - 4 kHz) that becomes a steady tone right after. A drum
    hit rises too, but it is noise, not a tone, so it scores low."""
    m = (freqs >= 250) & (freqs < 4000)
    rise = _norm(diff[:, m].sum(axis=1))
    after = np.concatenate([tonal[3:], np.zeros(3, dtype=tonal.dtype)])    # ~35 ms later: a tone?
    raw = rise * np.clip((after - 0.35) / 0.4, 0.0, 1.0)
    top = float(np.percentile(raw, 99.5)) if len(raw) else 0.0
    return np.clip(raw / top, 0.0, 1.0) if top > 1e-6 else raw   # relative to the song: its clearest sung notes = 1


def _tonal_hold(logmag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Per frame, 0..1: a note held in the melody range (a sung or bowed tone, 250 Hz - 4 kHz):
    the spectrum there keeps its shape from one moment to the following one (~45 ms on), as it
    does while a voice or a violin holds a note and does not over drums, strums or speech."""
    m = (freqs >= 250) & (freqs < 4000)
    x = logmag[:, m].astype(np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    x /= (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    lag = 4
    sim = np.zeros(len(x), dtype=np.float32)
    sim[lag:] = (x[lag:] * x[:-lag]).sum(axis=1)
    sim = np.convolve(sim, np.ones(5) / 5, mode="same")
    return np.clip(sim, 0.0, 1.0)
