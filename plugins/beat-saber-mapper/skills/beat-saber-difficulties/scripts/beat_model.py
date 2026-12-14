"""The beats and downbeats a trained beat tracker hears in a recording (Beat This!, optional:
`pip install beat-this`, on PyTorch like the voice separators), kept in the cache with the separated
voices (vocals.cache_dir), one file per recording.

The plugin's own tracker (audio.track_beats) follows the song's strongest onsets at its tempo. In
some songs those are the off-beats (hi-hats, an off-beat bass or synth stab, claps between the
kicks): its beat then sits half a beat off the music's, and the levels' strong places, Easy's
steady pulse and every dance count with it. Of 36 library songs that have a human map next to
generated levels, 11 had the generated blocks mostly on the mapper's half beats; the model's beats
fell on the mapper's beats in all of them but one, where the mapper's own grid is ambiguous.
build_levels pulls the tracker onto the model's beats (track_beats' prior) when it is installed."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

MODEL = "beat_this final0"          # (the checkpoint, as the cache's files name it)


def available() -> bool:
    """Whether the beat tracker is installed (beat_this and PyTorch)."""
    try:
        import beat_this  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def beats(src: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """(beat times, downbeat times) in seconds of the recording `src`, as the model hears them; kept
    in the cache and reused while the recording is the same. None when the model is not installed and
    never ran on it, or it fails (said on stderr)."""
    import vocals as V
    key = V._key_of(Path(src))
    if key is None:
        return None
    p = V.cache_dir() / f"{key}.beats.npz"
    if p.exists():
        try:
            with np.load(p) as z:
                if str(z["model"]) == MODEL:
                    return np.asarray(z["beats"], float), np.asarray(z["downbeats"], float)
        except Exception:
            pass
    if not available():
        return None
    try:
        import soundfile as sf
        import torch
        from beat_this.inference import Audio2Beats
        y, sr = sf.read(str(src), dtype="float32", always_2d=True)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        bt, db = Audio2Beats(checkpoint_path="final0", device=dev, dbn=False)(y, sr)
        bt, db = np.asarray(bt, float), np.asarray(db, float)
        V.write_whole(p, lambda t: np.savez(t, beats=bt, downbeats=db, model=MODEL))
        return bt, db
    except Exception as e:
        print(f"beat model skipped: {e}", file=sys.stderr)
        return None


def cached(src: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """beats() when the model already ran on `src`, without running it (for the checks): None when the
    cache has no beats of this model for it (another checkpoint's, or a file that does not load; until
    1.9.0 beats() then ran the model, and a check judged on beats the build never used)."""
    import vocals as V
    key = V._key_of(Path(src))
    p = V.cache_dir() / f"{key}.beats.npz" if key is not None else None
    if p is None or not p.exists():
        return None
    try:
        with np.load(p) as z:
            if str(z["model"]) == MODEL:
                return np.asarray(z["beats"], float), np.asarray(z["downbeats"], float)
    except Exception:
        pass
    return None


TEMPO_FIT = 0.05   # the model's beat (the median of its spacings) is the grid's, twice it or half it, to this
#                    share, or it is not used ...
TEMPO_FIT_SHARE = 0.6   # ... unless this share of its spacings is that beat, to TEMPO_STEADY: the median is a whole
#                    0.02 s frame of the model's, 5% of a 158 BPM beat, and a medley's beat failed by it (63% of its
#                    spacings on the beat); a song whose model hears its beat half the time (52%) stays as tracked
MOVED = 0.5        # the tracked beat had more than this share of the model's beats on its half beats: noted
DOWNBEATS_BETTER = 0.2   # a model whose beat wavers between two levels: its downbeats pull the beat over where
#                    they sit off the tracked beats (MOVED of them on its half beats or thirds) and this much more of
#                    them land on the beat after (a song tracked half a beat off, its model counting the beat and
#                    twice it by turns, kept its blocks on the off-beats: 72% of the downbeats on the half beats)
# a tempo change: the model's beats keep another tempo than the song's, this much faster or slower ...
TEMPO_CHANGE = 0.08
TEMPO_CHANGE_BEATS = 16    # ... for at least this many beats in a row,
TEMPO_STEADY = 0.06        # ... steadily (TEMPO_STEADY_SHARE of their spacings within this share of their median: a
TEMPO_STEADY_SHARE = 0.85  # beat the model misses or adds where the tempo turns is no wander),
# ... not twice or half it, or four times (to TEMPO_RATIO_TOL): the model counting another level of the same beat (a
# half-time feel), which at the song's tempo is within a few percent of it, as the tracker follows anyway ...
TEMPO_OCTAVES = (2.0, 0.5, 4.0, 0.25)
TEMPO_RATIO_TOL = 0.04
# ... and in these ratios to it (3:2, 4:3...) not the model counting another level either (a 6/8 song's eighths, its
# dotted beat): there the song's own beat as tracked from its onsets alone holds the model's beats on the subdivision
# the ratio puts them on (2: its beats and half beats), TEMPO_HELD of them or more, on its beats or half a beat off
# them (where the tracked beat sits half a beat off the music's); a medley's part at 103 BPM in a 158 BPM song is a
# tempo change (44% held), a click track's dotted beat is not (100%)
TEMPO_RATIOS = {1.5: 3, 2 / 3: 2, 4 / 3: 4, 0.75: 3, 3.0: 3, 1 / 3: 1}
TEMPO_HELD = 0.75
TEMPO_BETTER = 1.1         # kept where the beat tracked at that tempo lands on this much more of the song's onsets


def tempo_stretches(bt, period_s: float) -> list[tuple[float, float, float]]:
    """Where the model's beats keep another steady tempo than the song's (period_s: its beat in
    seconds) for TEMPO_CHANGE_BEATS or more: (from, to, their beat in seconds) each. A slower chorus,
    a faster last part: the plugin's tracker keeps one tempo, and there drifts across the music's beat
    (a chorus a fifth slower had a quarter of its blocks on the beat). Not where they vary, at twice or half
    the song's tempo (TEMPO_OCTAVES: the model counting another level of its beat), nor at a tempo the
    tracker never takes a song's beat at (audio.BPM_RANGE: a noisy intro's beats 0.12 s apart). Those in
    another simple ratio to it (TEMPO_RATIOS: 3:2...) can be another level too: on_beat looks at them
    again (another_level)."""
    from audio import BPM_RANGE
    bt = filled(bt)
    if len(bt) < TEMPO_CHANGE_BEATS + 2 or period_s <= 0:
        return []
    ibi = np.diff(bt)
    k = 4
    med = np.array([np.median(ibi[max(0, i - k):i + k + 1]) for i in range(len(ibi))])
    r = med / period_s
    odd = (np.abs(r - 1) > TEMPO_CHANGE) & np.all([np.abs(r / q - 1) > TEMPO_RATIO_TOL for q in TEMPO_OCTAVES], axis=0)
    out, i = [], 0
    while i < len(odd):
        if not odd[i]:
            i += 1
            continue
        j = i
        while j < len(odd) and odd[j] and abs(med[j] / med[i] - 1) <= TEMPO_CHANGE:
            j += 1
        seg = ibi[i:j]
        b = float(np.median(seg)) if j > i else 0.0
        near = np.flatnonzero(np.abs(seg / max(b, 1e-9) - 1) <= TEMPO_STEADY) if j > i else np.zeros(0, int)
        if j - i >= TEMPO_CHANGE_BEATS and len(near) >= TEMPO_STEADY_SHARE * (j - i):
            a0, a1 = i + int(near[0]), i + int(near[-1]) + 1     # (from its first beat at that tempo to its last)
            # (its beat: the line through its beats, not their spacings' median, a whole 0.02 s frame of the
            # model's: a chorus at 98.6 BPM by its onsets, 98.55 by the line, its spacings' median 100.0)
            b = float(np.polyfit(np.arange(a1 - a0 + 1), bt[a0:a1 + 1], 1)[0]) if a1 > a0 else 0.0
            if a1 - a0 >= TEMPO_CHANGE_BEATS and b > 0 and BPM_RANGE[0] <= 60.0 / b <= BPM_RANGE[1]:
                out.append((float(bt[a0]), float(bt[a1]), b))
        i = max(j, i + 1)
    return out


def filled(bt) -> np.ndarray:
    """The model's beats with the beats it missed put back (a spacing 2-4 times the median of the spacings
    around it, to TEMPO_STEADY, split evenly) and those it added taken out (one between two short spacings
    that make that median together), twice over: a slower part's beats it heard only now and then (a
    stretch with a missed beat in eight was no steady tempo for it), and counted one by one where a
    stretch's tempo is the line through them."""
    bt = np.asarray(bt, float)
    for _ in range(2):
        if len(bt) < 3:
            return bt
        ibi = np.diff(bt)
        med = np.array([np.median(ibi[max(0, i - 4):i + 5]) for i in range(len(ibi))])
        out, i = [float(bt[0])], 0
        while i < len(ibi):
            x = ibi[i]
            if (i + 1 < len(ibi) and max(x, ibi[i + 1]) < 0.75 * med[i]
                    and abs((x + ibi[i + 1]) / med[i] - 1) <= TEMPO_STEADY):
                out.append(float(bt[i + 2]))                # (the beat between them is one it added)
                i += 2
                continue
            n = int(round(x / med[i])) if med[i] > 0 else 1
            if 2 <= n <= 4 and abs(x / (n * med[i]) - 1) <= TEMPO_STEADY:
                out += [float(bt[i]) + x * j / n for j in range(1, n)]
            out.append(float(bt[i + 1]))
            i += 1
        bt = np.asarray(out)
    return bt


def model_fit(bt, bpm: float) -> tuple[float | None, float]:
    """Whether the model's beat is the song's (bpm), twice it or half it: (1.0, 2.0, 0.5 or None, the song's
    beat over the model's). By the median of the model's spacings (TEMPO_FIT), else by the share of them
    that is one of those beats (TEMPO_FIT_SHARE: then the ratio is the mean of those)."""
    ibi = np.diff(np.asarray(bt, float))
    period = 60.0 / bpm
    ratio = period / float(np.median(ibi))
    fit = next((r for r in (1.0, 2.0, 0.5) if abs(ratio / r - 1) <= TEMPO_FIT), None)
    if fit is None:
        for r in (1.0, 2.0, 0.5):
            near = ibi[np.abs(ibi / (period / r) - 1) <= TEMPO_STEADY]
            if len(near) >= TEMPO_FIT_SHARE * len(ibi):
                return r, period / float(np.mean(near))
    return fit, ratio


def held(grid, ts, div: int, shift: float = 0.0, tol: float = 0.08) -> float:
    """Of the times ts inside the beat `grid`, the share within tol of a beat of a point that divides the
    grid's beats into div (1: its beats, 2: beats and half beats...), the points moved by shift of a beat."""
    g = np.asarray(grid, float)
    got = []
    for t in np.asarray(ts, float):
        k = int(np.searchsorted(g, t)) - 1
        if k < 0 or k + 1 >= len(g) or g[k + 1] <= g[k]:
            continue
        x = ((t - g[k]) / (g[k + 1] - g[k]) - shift) * div
        got.append(abs(x - round(x)) <= tol * div)
    return float(np.mean(got)) if got else 0.0


def another_level(s, bt, period_s: float, grid) -> bool:
    """Whether the stretch s (tempo_stretches) is the model counting another level of the song's beat: its
    tempo in a simple ratio to the song's (TEMPO_RATIOS) and the song's beat `grid` (tracked from its onsets
    alone) holding its beats on the subdivision that ratio puts them on, or half a beat off them (TEMPO_HELD)."""
    q = period_s / s[2]
    r = next((x for x in TEMPO_RATIOS if abs(q / x - 1) <= TEMPO_RATIO_TOL), None)
    if r is None:
        return False
    fb = filled(bt)
    ts = fb[(fb >= s[0]) & (fb <= s[1])]
    return max(held(grid, ts, TEMPO_RATIOS[r]), held(grid, ts, TEMPO_RATIOS[r], 0.5)) >= TEMPO_HELD


def onset_fit(a, grid, t0: float, t1: float) -> float:
    """The song's mean onset strength at the beats of `grid` from t0 to t1 (how well a beat sits on
    the music's hits there)."""
    g = np.asarray(grid, float)
    g = g[(g >= t0) & (g <= t1)]
    if not len(g):
        return 0.0
    env = a.flux
    idx = np.clip(np.round(g / a.hop_s).astype(int), 0, len(env) - 1)
    return float(np.mean([env[max(i - 2, 0):i + 3].max() for i in idx]))


def strong_beats(bt, db) -> np.ndarray:
    """Of the beats of a model that counts twice as fast as the grid (its beats fall on the grid's beats
    and half beats alike, so they cannot tell a beat half a beat off), the grid's: every other one from
    each of its bars' first beats (its downbeats). Empty without downbeats."""
    bt = np.asarray(bt, float)
    db = np.asarray(db, float)
    k = np.searchsorted(bt, db - 0.03)                      # (each downbeat's place among the beats)
    k = np.unique(k[k < len(bt)])
    if not len(k):
        return np.zeros(0)
    bar = np.maximum(np.searchsorted(k, np.arange(len(bt)), side="right") - 1, 0)
    count = np.arange(len(bt)) - k[bar]                     # (beats before the first bar count back from it)
    return bt[count % 2 == 0]


# The model's beats where they run evenly at the song's beat (or twice it) for a while, a stretch: one whose beat sits
# AGREE_S or more off both its neighbours' while those keep one beat across it is the model following another layer
# of the music there (a line a sixteenth early): left out, and the song's beat carried across it (a soundtrack's beat
# ran 170-190 ms early for 5-8 s twice, and its every other beat, counted from each downbeat, switched halves wherever
# the model put in a beat of its own, the levels built on those beats there)
RUN_TOL = 0.15     # each spacing of a stretch within this share of the model's beat ...
RUN_MIN = 8        # ... for this many of its beats or more
AGREE_S = 0.04
AGREE_TEMPO = 0.03   # ... a stretch left out keeps their tempo to this share (another tempo there is a tempo change)
NEAR = 0.25        # a downbeat this share of the model's beat from one of its beats is on it (else between: a push)
GAP_FILL_MAX = 4   # ... and across a gap of at most this many of the song's beats between two even stretches, or a
GAP_FAST = 1.5     # longer one where it counts this many times its own beats or more (sixteenths: not a tempo change)


def even_stretches(fb, m: float) -> list[np.ndarray]:
    """The runs of the model's beats fb that keep its beat m (seconds) evenly: each spacing within RUN_TOL of it,
    RUN_MIN beats or more each."""
    fb = np.asarray(fb, float)
    sp = np.diff(fb)
    ok = np.abs(sp / m - 1) <= RUN_TOL
    out, i = [], 0
    while i < len(sp):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < len(sp) and ok[j]:
            j += 1
        if j - i + 1 >= RUN_MIN:
            out.append(fb[i:j + 1])
        i = j
    return out


def carried_off(x, y, sx: float, sy: float) -> float:
    """How far the beats of stretch y sit from the beat of stretch x carried on across the gap between them
    (sx, sy: each one's beat in seconds, at the song's beat; carried at their mean, wrapped to half a beat)."""
    s_ = (sx + sy) / 2
    return float((y[0] - x[-1] + s_ / 2) % s_ - s_ / 2)


def carried(x, y, sx: float, sy: float) -> np.ndarray:
    """The beats between stretch x's last and stretch y's first, spread evenly at about their beat (sx, sy)."""
    n = int(round((y[0] - x[-1]) / ((sx + sy) / 2)))
    return np.asarray([float(x[-1] + k * (y[0] - x[-1]) / n) for k in range(1, n)]) if n >= 2 else np.zeros(0)


def spread_over(r, s: float, t0: float, t1: float) -> np.ndarray:
    """Stretch r's beats carried on at its beat s (seconds) back to t0 and on to t1."""
    back = r[0] - s * np.arange(int((r[0] - t0) / s), 0, -1)
    on = r[-1] + s * np.arange(1, int((t1 - r[-1]) / s) + 1)
    return np.concatenate([back, r, on])


def steady_prior(bt, db, period: float, fit: float, a=None):
    """The model's beats at the song's beat (period: its beat in seconds; fit 1: its own beats, fit 2: it counts
    twice as fast, its every other beat) without the stretches that follow another layer of the music (AGREE_S, at
    their neighbours' tempo: AGREE_TEMPO), the song's beat carried across them and across short gaps between its even
    stretches (GAP_FILL_MAX) from both sides, and the downbeats on the beats it keeps: (prior, downbeats, [(from, to)
    left out]). Fit 2: in each even stretch the half most of its downbeats there sit on (a tie: the half that keeps
    the beat of the nearest stretch decided; strong_beats, counting from each downbeat, switched halves wherever the
    model counted sixteenths or put in a beat of its own); elsewhere strong_beats' beats. A longer gap gets the beat
    carried across only where the model counts faster there (GAP_FAST): a slower or freer part keeps its own beats.
    With the song's analysis `a`, a stretch is left out only where its neighbours' beat, carried across it, lands on
    the music's hits (onset_fit) from the first's start to the last's end as well as its own beat carried over them
    does: a chorus where the model found the kick after verses where it followed a quieter layer is the one to
    keep. None when there is no even stretch (fit 2: or no downbeat on one)."""
    m = period / fit
    fb = filled(bt)
    runs = even_stretches(fb, m)
    if not runs:
        return None
    db = np.asarray(db, float)
    slope = [float(np.polyfit(np.arange(len(r), dtype=float), r, 1)[0]) * fit for r in runs]
    spans = [(float(r[0]) - NEAR * m, float(r[-1]) + NEAR * m) for r in runs]
    if fit == 2.0:
        par = []
        for r in runs:
            v = [0, 0]
            for d in db[(db >= r[0] - NEAR * m) & (db <= r[-1] + NEAR * m)]:
                k = int(np.argmin(np.abs(r - d)))
                if abs(r[k] - d) <= NEAR * m:
                    v[k % 2] += 1
            par.append(None if v[0] == v[1] else int(v[1] > v[0]))
        if all(p is None for p in par):
            return None
        for i in range(len(runs)):
            if par[i] is None:                              # (the half that keeps the beat of the nearest decided one)
                q = min((j for j in range(len(runs)) if par[j] is not None), key=lambda j: abs(j - i))
                ref = runs[q][par[q]::2]
                par[i] = int(np.argmin([abs(carried_off(ref, runs[i][h::2], slope[q], slope[i]) if q < i
                                            else carried_off(runs[i][h::2], ref, slope[i], slope[q])) for h in (0, 1)]))
        runs = [r[p::2] for r, p in zip(runs, par)]
        own = strong_beats(bt, db)
    else:
        own = np.asarray(bt, float)
    keep = list(range(len(runs)))
    out_: list = []
    changed = True
    while changed and len(keep) >= 3:
        changed = False
        for n_ in range(1, len(keep) - 1):
            p, r, q = keep[n_ - 1], keep[n_], keep[n_ + 1]
            if (abs(carried_off(runs[p], runs[q], slope[p], slope[q])) <= AGREE_S
                    and abs(slope[r] / ((slope[p] + slope[q]) / 2) - 1) <= AGREE_TEMPO
                    and abs(slope[p] / slope[q] - 1) <= AGREE_TEMPO
                    and abs(carried_off(runs[p], runs[r], slope[p], slope[r])) > AGREE_S
                    and abs(carried_off(runs[r], runs[q], slope[r], slope[q])) > AGREE_S
                    and runs[r][-1] - runs[r][0] < (runs[p][-1] - runs[p][0]) + (runs[q][-1] - runs[q][0])
                    and (a is None or onset_fit(a, np.concatenate([runs[p], carried(runs[p], runs[q], slope[p], slope[q]),
                                                                  runs[q]]), runs[p][0], runs[q][-1])
                         >= onset_fit(a, spread_over(runs[r], slope[r], runs[p][0], runs[q][-1]), runs[p][0], runs[q][-1]))):
                out_.append((float(runs[r][0]), float(runs[r][-1])))
                keep.pop(n_)
                changed = True
                break
    fills, covered = [], list(spans)
    for p, q in zip(keep, keep[1:]):                       # (the song's beat carried across, where both sides keep it)
        x, y = runs[p], runs[q]
        n = int(round((y[0] - x[-1]) / ((slope[p] + slope[q]) / 2)))
        across = any(x[-1] < t0 and t1 < y[0] for t0, t1 in out_)
        fast = int(np.sum((fb > x[-1]) & (fb < y[0]))) >= GAP_FAST * (n - 1) * fit
        if n >= 2 and (across or n <= GAP_FILL_MAX or fast) and abs(carried_off(x, y, slope[p], slope[q])) <= AGREE_S:
            fills += list(carried(x, y, slope[p], slope[q]))
            covered.append((float(x[-1]), float(y[0])))
    prior = np.asarray(sorted([float(t) for t in own if not any(lo <= t <= hi for lo, hi in covered)]
                              + [float(t) for i in keep for t in runs[i]] + fills))
    gone = [(t0 - NEAR * m, t1 + NEAR * m) for t0, t1 in out_]
    on = [float(d) for d in db if not any(lo <= d <= hi for lo, hi in gone)
          and len(prior) and float(np.min(np.abs(prior - d))) <= NEAR * m]
    return prior, np.asarray(on, float), out_


DOWNBEAT_FILL_TOL = 0.12   # two downbeats a whole number of the song's beats apart, to this share of a beat ...
DOWNBEAT_FILL_MAX = 8      # ... and at most this many: the beats between them filled in evenly


def from_downbeats(db, period: float) -> np.ndarray:
    """The song's beats from the model's downbeats alone (its bars, at whatever level it counts its beats):
    between two downbeats a whole number of the song's beats apart (period: its beat in seconds), those
    beats evenly; elsewhere (a gap, a bar of another length) the downbeat alone."""
    db = np.sort(np.asarray(db, float))
    out = []
    for d0, d1 in zip(db[:-1], db[1:]):
        n = int(round((d1 - d0) / period))
        if 1 <= n <= DOWNBEAT_FILL_MAX and abs((d1 - d0) / n - period) <= DOWNBEAT_FILL_TOL * period:
            out += [d0 + k * (d1 - d0) / n for k in range(n)]
        else:
            out.append(float(d0))
    if len(db):
        out.append(float(db[-1]))
    return np.asarray(out)


def bar_beats(bt, db) -> float:
    """The median number of the model's beats in its bars (from one of its downbeats to the next); 0 with
    fewer than three downbeats."""
    k = np.unique(np.searchsorted(np.asarray(bt, float), np.asarray(db, float) - 0.03))
    return float(np.median(np.diff(k))) if len(k) >= 3 else 0.0


def three_halves(bt, db) -> np.ndarray:
    """Of the beats of a model that counts two eighths of a 6/8 song's dotted beat (the song's beat is a
    beat and a half of its: its beats fall on the song's beats and on their thirds alike), the song's: each
    of its bars' first beats (its downbeats) and every beat and a half after it, up to the next bar (a
    half: the middle between two of its beats). An empty array without downbeats (until 1.9.1 this said None)."""
    bt = np.asarray(bt, float)
    db = np.asarray(db, float)
    k = np.unique(np.searchsorted(bt, db - 0.03))
    k = k[k < len(bt)]
    out = []
    for j, i0 in enumerate(k):
        i1 = int(k[j + 1]) if j + 1 < len(k) else len(bt)
        x = float(i0)
        while x < i1 - 1e-6 and int(x) + 1 < len(bt):
            i = int(x)
            out.append(float(bt[i]) if x == i else 0.5 * float(bt[i] + bt[i + 1]))
            x += 1.5
    return np.asarray(out)


def on_beat(a, src, bpm: float, grid, run: bool = True) -> tuple[np.ndarray, dict]:
    """The song's beat `grid` (tracked at bpm by audio.track_beats or find_beats) pulled onto the beats
    the model hears in the recording `src` (beats(); with run=False only when it ran on it already,
    cached(): what the checks judge a level's timing on, as the build that ran it placed the blocks):
    where the song's strongest onsets are its off-beats the tracker's beat sits half a beat off the
    music's. Used when the model's beat is the grid's, twice it (then only its beats on the grid's:
    strong_beats), half it, or two thirds of it in bars of three of its beats (a 6/8 song's dotted beat
    counted in two eighths: then its bars' first beats and the beats a beat and a half after them,
    three_halves; a model at 3:2 in bars of four hears another beat; a song tracked a
    third of a beat off the music's had its blocks on the weakest eighth of the groove). At the grid's beat
    or twice it, its beats where they run evenly (steady_prior: a stretch where it followed another layer of
    the music left out and the beat carried across, "left_out"; of a model counting twice as fast, each
    stretch's half its downbeats sit on). Returns (the beat, how: {"status": "used", "not installed",
    "failed", "not run" or "another beat", "ratio", "fit", the share of the model's beats on the beat and
    on the half beats before ("on0", "half0") and after ("on1", "half1"), "downbeats"}). A model whose beat fits none of those (it wavers between two levels of
    the song's beat) is still used through its downbeats where they sit off the tracked beats (DOWNBEATS_BETTER;
    "by": "downbeats", the shares then of its downbeats)."""
    import audio as A
    got = beats(src) if run else cached(src)
    if got is None:
        return grid, {"status": ("failed" if available() else "not installed") if run else "not run"}
    bt, db = got
    if len(bt) < 16:
        return grid, {"status": "failed"}
    fit, ratio = model_fit(bt, bpm)
    down, left_out = db, []
    if fit is None and abs(ratio / 1.5 - 1) <= TEMPO_FIT and bar_beats(bt, db) == 3:
        fit, prior = 1.5, three_halves(bt, db)              # (two eighths of a dotted beat: bars of three of them)
    else:
        prior = (strong_beats(bt, db) if fit == 2.0 else bt) if fit is not None else np.zeros(0)
        steady = steady_prior(bt, db, 60.0 / bpm, fit, a) if fit in (1.0, 2.0) else None
        if steady is not None:                              # (without the stretches that follow another layer)
            prior, down, left_out = steady
    if len(prior) < 8:
        # (its beat wavers between two levels of the song's, or another: its downbeats, the bars' first beats
        # at any level, still say where the beat is when they sit off the tracked one)
        d0, dh0 = share_on(grid, db)
        dt0 = share_thirds(grid, db)
        if len(db) >= 8 and d0 < MOVED and max(dh0, dt0) >= MOVED:
            new = A.track_beats(a, bpm, prior=from_downbeats(db, 60.0 / bpm), down=db)
            d1, dh1 = share_on(new, db)
            if d1 >= MOVED and d1 >= d0 + DOWNBEATS_BETTER:
                return new, {"status": "used", "ratio": round(ratio, 3), "fit": None, "by": "downbeats", "on0": d0,
                             "half0": max(dh0, dt0), "on1": d1, "half1": dh1, "downbeats": db, "tempo_changes": []}
        return grid, {"status": "another beat", "ratio": round(ratio, 3)}
    new = A.track_beats(a, bpm, prior=prior, down=down)
    # where the song changes tempo, the beat tracked at that tempo there, kept where it lands clearly
    # better on the song's hits than the one tempo does
    changes = []
    if fit == 1.0:
        cand = [s for s in tempo_stretches(bt, 60.0 / bpm) if not another_level(s, bt, 60.0 / bpm, grid)]
        if cand:
            moved = A.track_beats(a, bpm, prior=prior, down=down, stretches=cand)
            changes = [s for s in cand if onset_fit(a, moved, s[0], s[1]) >= TEMPO_BETTER * onset_fit(a, new, s[0], s[1])]
            if changes:
                new = moved if len(changes) == len(cand) else A.track_beats(a, bpm, prior=prior, down=down, stretches=changes)
    on0, half0 = share_on(grid, prior)
    on1, half1 = share_on(new, prior)
    if on1 < on0:                                           # (no better on the model's beats: as tracked)
        new, on1, half1, changes, left_out = grid, on0, half0, [], []
    return new, {"status": "used", "ratio": round(ratio, 3), "fit": fit, "on0": on0, "half0": half0, "on1": on1,
                 "half1": half1, "downbeats": db, "tempo_changes": changes, "left_out": left_out}


def share_thirds(grid, ts, tol: float = 0.08) -> float:
    """Of the times ts inside the grid (beat times), the share within tol (of the beat) of a third of a beat
    after one or before the next (a 6/8 song's eighths)."""
    g = np.asarray(grid, float)
    ts = np.asarray(ts, float)
    if len(g) < 3 or not len(ts):
        return 0.0
    j = np.searchsorted(g, ts)
    ok = (j >= 1) & (j < len(g))
    fr = (ts[ok] - g[j[ok] - 1]) / (g[j[ok]] - g[j[ok] - 1])
    return float(np.mean(np.minimum(np.abs(fr - 1 / 3), np.abs(fr - 2 / 3)) < tol)) if len(fr) else 0.0


def share_on(grid, ts, tol: float = 0.15) -> tuple[float, float]:
    """Of the times ts inside the grid (beat times), the share within tol of a beat of the grid and the
    share within tol of the middle between two (as shares of the beat)."""
    g = np.asarray(grid, float)
    ts = np.asarray(ts, float)
    if len(g) < 3 or not len(ts):
        return 0.0, 0.0
    j = np.searchsorted(g, ts)
    ok = (j >= 1) & (j < len(g))
    fr = (ts[ok] - g[j[ok] - 1]) / (g[j[ok]] - g[j[ok] - 1])
    if not len(fr):
        return 0.0, 0.0
    return float(np.mean(np.minimum(fr, 1 - fr) < tol)), float(np.mean(np.abs(fr - 0.5) < tol))
