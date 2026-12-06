"""Walls that follow the music (built in: placement.py and create_song.py use these).

- **No beat, no cubes.** Where a song has no beat to play (a sound-effect or spoken intro, a quiet
  break: weak and uneven beats or hardly any sound, no drums, no singing; 4 s or more), its levels
  put no cubes, only
  the song's most important hits, and walls follow the sounds there instead: a thin wall on each
  clear sound, as tall as it is loud, on the outer lanes in turn (the bars of a spectrum display,
  as human maps fill such intros), and from Normal on a wall to lean away from on the strongest
  ones (Expert and Expert+: now and then one to duck under). They stop well before the cubes come.
- **The music's beat beside the track** (format v3 and v4; a v2 wall is full height or a duck wall
  only): in the song's loudest eight bars, a short wall outside the grid on both sides on each
  beat, as tall as the beat is strong. Outside the four lanes they are never in the way, and they
  come once a song.
"""
from __future__ import annotations

import random

import numpy as np

from bsmap import Wall

BEATLESS_PCT = 0.6       # the bar's beats' onset strength (median percentile; the bar and its neighbours) below this,
BEATLESS_LOUD = 0.6      # the bar this quiet against the song's median bar (BEATLESS_HUSH: whatever its beats),
BEATLESS_DRUMS = 0.6     # the drums (when separated) below this share of their median bar,
BEATLESS_VOICE = 0.3     # and no singing: the voice below this share of its loud bars (separated), or of the clearest notes
BEATLESS_HUSH = 0.25     # (a bar this quiet: footsteps or a ticking clock in time are no beat to play)
BEATLESS_MIN_S = 4.0     # a stretch this long at least (and two bars)
LEAD_S = 2.5             # no walls in the song's first seconds
CLEAR_S = 1.5            # walls stop this long before a cube (and start this long after one)
PULSE_BEATS = 1 / 16     # a music-bar wall: a thin plate
PULSE_GAP_S = {"Easy": 0.9, "Normal": 0.6, "Hard": 0.45, "Expert": 0.35, "ExpertPlus": 0.3}
PULSE_MIN = 0.25         # a sound this loud at least against the loudest in its stretch gets a wall
DODGE_GAP_S = {"Normal": 4.0, "Hard": 3.0, "Expert": 2.5, "ExpertPlus": 2.0}    # a wall to lean away from, this far apart
DODGE_BEATS = {"Normal": 1.5, "Hard": 1.0, "Expert": 1.0, "ExpertPlus": 1.0}
DUCK_EVERY = {"Expert": 3, "ExpertPlus": 2}      # every n-th of them one to duck under
SHOW_BARS = 8            # the loudest part's bars that get the beat beside the track


def _bars(beats, bar: int) -> list[tuple[float, float, list[float]]]:
    """The song's bars from its bar phase: (start, end, its four beat times)."""
    b = np.asarray(beats, dtype=float)
    return [(float(b[i]), float(b[i + 4]), [float(x) for x in b[i:i + 4]]) for i in range(bar, len(b) - 4, 4)]


def _smooth(v: list[float]) -> list[float]:
    return [float(np.nanmedian(v[max(0, i - 1):i + 2])) for i in range(len(v))]


def beatless_spans(a, beats, bar: int) -> list[tuple[float, float]]:
    """(start s, end s) of the stretches with no beat to play: two bars and BEATLESS_MIN_S at least
    of weak beats in a quiet stretch with no drums and no singing (see the module's notes)."""
    bars = _bars(beats, bar)
    if len(bars) < 3:
        return []
    parts = getattr(a, "parts", None) or {}
    dr, vo = parts.get("drums"), parts.get("vocals")
    sing = getattr(a, "sing", None)
    pc, ld, dl, vl = [], [], [], []
    for t0, t1, bt in bars:
        pc.append(float(np.median([a.percentile(t) for t in bt])))
        ld.append(a.loudness(t0, t1))
        dl.append(dr.loud(t0, t1) if dr is not None else np.nan)
        if vo is not None:
            vl.append(vo.loud(t0, t1))
        elif sing is not None and len(sing):
            seg = sing[a.frame(t0):a.frame(t1) + 1]
            vl.append(float(np.percentile(seg, 80)) if len(seg) else 0.0)
        else:
            vl.append(0.0)
    ld_med = float(np.median(ld)) or 1.0
    ld = [x / ld_med for x in ld]
    if dr is not None:
        d_med = float(np.median(dl)) or 1.0
        dl = [x / d_med for x in dl]
    if vo is not None:
        v_ref = float(np.percentile(vl, 90)) or 1.0
        vl = [x / v_ref for x in vl]
    pc, ld, dl, vl = _smooth(pc), _smooth(ld), _smooth(dl) if dr is not None else dl, _smooth(vl)
    flat = [(pc[i] < BEATLESS_PCT or ld[i] < BEATLESS_HUSH) and ld[i] < BEATLESS_LOUD and vl[i] < BEATLESS_VOICE
            and (dr is None or dl[i] < BEATLESS_DRUMS) for i in range(len(bars))]
    out, i = [], 0
    while i < len(bars):
        if not flat[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(bars) and flat[j + 1]:
            j += 1
        t0, t1 = bars[i][0], bars[j][1]
        if j > i and t1 - t0 >= BEATLESS_MIN_S:
            out.append((t0, t1))
        i = j + 1
    # a line of the timed lyrics is singing (a shout the separated voice hardly shows): the stretch
    # stops before it and goes on after it
    for l0, _, l1 in getattr(a, "lyrics", None) or []:
        out = [p for s0, s1 in out for p in ((s0, min(s1, l0 - 0.5)), (max(s0, l1 + 0.5), s1))
               if p[1] - p[0] >= BEATLESS_MIN_S] if any(s0 < l1 + 0.5 and l0 - 0.5 < s1 for s0, s1 in out) else out
    return [(round(s0, 3), round(s1, 3)) for s0, s1 in out]


def in_spans(t: float, spans) -> bool:
    return any(t0 <= t < t1 for t0, t1 in spans)


def _wall(t: float, d_beats: float, bpm: float, x: int, y: int, w: int, h: int) -> Wall:
    return Wall(round(t * bpm / 60.0, 4), x, y, round(d_beats, 4), w, h, t, t + d_beats * 60.0 / bpm)


def span_walls(notes, a, bpm: float, diff: str, spans, seed: int = 0) -> list[Wall]:
    """The walls of the stretches with no beat (beatless_spans): music bars on the clear sounds,
    a lean or a duck on the strongest; clear of every cube by CLEAR_S."""
    if not spans:
        return []
    rng = random.Random(seed)
    nts = sorted(n.t for n in notes)
    onsets = np.asarray(getattr(a, "onsets", []), dtype=float)
    out: list[Wall] = []
    side = rng.choice((0, 3))
    lean = rng.choice((1, 2))
    dodges = 0
    for s0, s1 in spans:
        # the parts of the stretch clear of cubes (a hook or the final hit may stay in it)
        cuts = [t for t in nts if s0 - CLEAR_S < t < s1 + CLEAR_S]
        edges = [max(s0, LEAD_S)] + [x for t in cuts for x in (t - CLEAR_S, t + CLEAR_S)] + [s1]
        prev = [t for t in nts if t <= s0]
        if prev:
            edges[0] = max(edges[0], prev[-1] + CLEAR_S)
        nxt = [t for t in nts if t >= s1]
        if nxt:
            edges[-1] = min(edges[-1], nxt[0] - CLEAR_S)
        for f0, f1 in zip(edges[0::2], edges[1::2]):
            if f1 - f0 < 1.0:
                continue
            ts = [float(t) for t in onsets if f0 <= t < f1]
            if not ts:
                continue
            st = {t: a.strength(t) for t in ts}
            top = max(st.values()) or 1.0
            picked: list[float] = []
            for t in sorted(ts, key=lambda t: -st[t]):
                if st[t] >= PULSE_MIN * top and all(abs(t - p) >= PULSE_GAP_S[diff] for p in picked):
                    picked.append(t)
            picked.sort()
            last_dodge = -99.0
            for t in picked:
                rel = st[t] / top
                if diff in DODGE_GAP_S and rel >= 0.7 and t - last_dodge >= DODGE_GAP_S[diff] \
                        and t + DODGE_BEATS[diff] * 60.0 / bpm <= f1:
                    dodges += 1
                    last_dodge = t
                    if diff in DUCK_EVERY and dodges % DUCK_EVERY[diff] == 0:
                        out.append(_wall(t, DODGE_BEATS[diff], bpm, 0, 2, 4, 3))      # (duck: the whole width, from the top row)
                    else:
                        out.append(_wall(t, DODGE_BEATS[diff], bpm, lean, 0, 1, 5))  # (lean: a middle lane, full height)
                        lean = 3 - lean
                    continue
                h = 1 + int(round(4 * rel))
                out.append(_wall(t, PULSE_BEATS, bpm, side, 0, 1, h))
                side = 3 - side
    out.sort(key=lambda w: w.b)
    return out


def show_walls(notes, a, bpm: float, beats, bar: int, spans=()) -> list[Wall]:
    """The music's beat beside the track (format v3 and v4): outside the grid on both sides, on
    each beat of the song's loudest SHOW_BARS bars with cubes, as tall as the beat is strong."""
    bars = _bars(beats, bar)
    if len(bars) < SHOW_BARS + 2 or not notes:
        return []
    t_first, t_last = min(n.t for n in notes), max(n.t for n in notes)
    ld = [a.loudness(t0, t1) for t0, t1, _ in bars]
    out: list[Wall] = []
    # the loudest run of bars with cubes
    ok = [t_first <= t0 and t1 <= t_last + 0.5 and not in_spans(t0, spans) for t0, t1, _ in bars]
    best, k0 = -1.0, None
    for k in range(len(bars) - SHOW_BARS + 1):
        if all(ok[k:k + SHOW_BARS]):
            s = sum(ld[k:k + SHOW_BARS])
            if s > best:
                best, k0 = s, k
    if k0 is not None:
        pcs = [a.percentile(t) for t0, t1, bt in bars[k0:k0 + SHOW_BARS] for t in bt]
        lo = min(pcs)
        span = (max(pcs) - lo) or 1.0
        i = 0
        for t0, t1, bt in bars[k0:k0 + SHOW_BARS]:
            for t in bt:
                h = 1 + int(round(4 * (pcs[i] - lo) / span))
                out += [_wall(t, PULSE_BEATS, bpm, x, 0, 1, h) for x in (-1, 4)]
                i += 1
    out.sort(key=lambda w: (w.b, w.x))
    return out

