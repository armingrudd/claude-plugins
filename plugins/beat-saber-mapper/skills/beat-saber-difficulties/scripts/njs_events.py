"""NJS events (level files v4.1, game 1.40 and later): the note jump speed eased lower in a level's
calm passages, so the blocks float in slower there, and eased back to the base speed after them.

The BSMG wiki (map format; intermediate mapping, variable NJS): an NJS event sets the level's note
speed as an offset d from its base NJS, reached by easing from the previous event's time to its own
(easing e from the shared table: -1 none, 0 linear, 1 in-quad, 2 out-quad, 3 in-out-quad, ... 30,
100-102; p = keep the previous event's value up to here). Below the base the jump distance stays
the same and the blocks fly slower (more time to read them); above it the reaction time stays the
same. Variable NJS is used only with a purpose, to show the music or to make a passage easier to
read, and generally not to make a level harder; within about 25% of the base NJS (further makes the
reaction time or jump distance uncomfortable); smooth easings for changes the player plays through
(none only for a sharp visual effect: a sudden change makes the timing hard to read); and rises
spread over time, since a quick rise slows the far blocks down or even sends them backwards.

What official levels do (the plugin's 1.6 study of the game's own levels: 45 of 120 v4.1 Standard
levels have NJS events, at every difficulty): they lower the NJS where the level is calmer (about
3/4 of the density elsewhere), mostly in the middle of a song, for a few seconds up to about 20 s,
with ramps of 1 to 4 beats; most offsets are small (median -8% of the base where one is set).

The generator: in Hard, Expert and Expert+ levels written in v4.1, up to MAX_SPANS of the level's
calm passages (CALM_MIN_S long at least, its swings at CALM_DENS of the level's usual density or
less, the music at CALM_LOUD of its usual loudness or less) get the NJS DIP lower: eased down (in
and out) over RAMP_BEATS so it is lower by the time the passage's first block comes into view,
held until its last block is cut, and eased back up over RISE_BEATS. ScoreSaber ranks only levels
with one NJS throughout, so a level with NJS events cannot be ranked there (generated levels are
not made for ranking; the report says so).
"""
from __future__ import annotations

import bisect
import math

LEVELS = ("Hard", "Expert", "ExpertPlus")
DIP = 0.12              # the NJS this share lower in a calm passage (wiki: within 25%; official median 8%)
LIMIT = 0.25            # the wiki's comfortable range around the base NJS
CALM_MIN_S = 8.0        # a calm passage lasts this long at least (first to last swing)
CALM_DENS = 0.7         # ... its swings at this share of the level's usual density or less (official ~0.76)
CALM_LOUD = 0.85        # ... and the music at this share of its usual loudness or less
CALM_WIN_S = 2.0        # density and loudness over this long on each side of a swing
CALM_GAP_S = 4.0        # calm swings this far apart at most are one passage
MIN_SWINGS = 4          # a passage holds this many swings at least
MAX_SPANS = 2           # at most this many passages a level
RAMP_BEATS = 2.0        # eased down over this many beats (official ramps 1-4 beats, median 1.75) ...
RISE_BEATS = 4.0        # ... and back up over this many (rises spread out, as the wiki asks)
MIN_RAMP_S = 1.0        # each ramp this long at least
EASE = 3                # in-out quad: smooth at both ends
SEP_S = 2.0             # one dip's rise and the next one's fall this far apart at least
SLOW_FAR = 0.5          # check.py: a rise that takes this share of a far block's speed away is too quick


# ---------------------------------------------------------------------------- easings

def _pow_in(k):
    return lambda x: x ** k


def _pow_out(k):
    return lambda x: 1 - (1 - x) ** k


def _pow_io(k):
    return lambda x: 2 ** (k - 1) * x ** k if x < 0.5 else 1 - (-2 * x + 2) ** k / 2


def _bounce_out(x):
    n, d = 7.5625, 2.75
    if x < 1 / d:
        return n * x * x
    if x < 2 / d:
        x -= 1.5 / d
        return n * x * x + 0.75
    if x < 2.5 / d:
        x -= 2.25 / d
        return n * x * x + 0.9375
    x -= 2.625 / d
    return n * x * x + 0.984375


_C1 = 1.70158
_C2 = _C1 * 1.525
_C3 = _C1 + 1
_EASINGS = {
    0: lambda x: x,
    1: _pow_in(2), 2: _pow_out(2), 3: _pow_io(2),
    4: lambda x: 1 - math.cos(x * math.pi / 2), 5: lambda x: math.sin(x * math.pi / 2),
    6: lambda x: -(math.cos(math.pi * x) - 1) / 2,
    7: _pow_in(3), 8: _pow_out(3), 9: _pow_io(3),
    10: _pow_in(4), 11: _pow_out(4), 12: _pow_io(4),
    13: _pow_in(5), 14: _pow_out(5), 15: _pow_io(5),
    16: lambda x: 0.0 if x <= 0 else 2 ** (10 * x - 10),
    17: lambda x: 1.0 if x >= 1 else 1 - 2 ** (-10 * x),
    18: lambda x: 0.0 if x <= 0 else 1.0 if x >= 1 else (2 ** (20 * x - 10) / 2 if x < 0.5 else (2 - 2 ** (-20 * x + 10)) / 2),
    19: lambda x: 1 - math.sqrt(max(0.0, 1 - x * x)), 20: lambda x: math.sqrt(max(0.0, 1 - (x - 1) ** 2)),
    21: lambda x: ((1 - math.sqrt(max(0.0, 1 - (2 * x) ** 2))) / 2 if x < 0.5
                   else (math.sqrt(max(0.0, 1 - (-2 * x + 2) ** 2)) + 1) / 2),
    22: lambda x: _C3 * x ** 3 - _C1 * x * x, 23: lambda x: 1 + _C3 * (x - 1) ** 3 + _C1 * (x - 1) ** 2,
    24: lambda x: ((2 * x) ** 2 * ((_C2 + 1) * 2 * x - _C2)) / 2 if x < 0.5
    else ((2 * x - 2) ** 2 * ((_C2 + 1) * (x * 2 - 2) + _C2) + 2) / 2,
    25: lambda x: 0.0 if x <= 0 else 1.0 if x >= 1 else -(2 ** (10 * x - 10)) * math.sin((x * 10 - 10.75) * 2 * math.pi / 3),
    26: lambda x: 0.0 if x <= 0 else 1.0 if x >= 1 else 2 ** (-10 * x) * math.sin((x * 10 - 0.75) * 2 * math.pi / 3) + 1,
    27: lambda x: 0.0 if x <= 0 else 1.0 if x >= 1 else (
        -(2 ** (20 * x - 10) * math.sin((20 * x - 11.125) * 2 * math.pi / 4.5)) / 2 if x < 0.5
        else 2 ** (-20 * x + 10) * math.sin((20 * x - 11.125) * 2 * math.pi / 4.5) / 2 + 1),
    28: lambda x: 1 - _bounce_out(1 - x), 29: _bounce_out,
    30: lambda x: (1 - _bounce_out(1 - 2 * x)) / 2 if x < 0.5 else (1 + _bounce_out(2 * x - 1)) / 2,
}
_EASINGS[100] = _EASINGS[24]     # (the game's own in-out back, elastic and bounce: close to the common ones)
_EASINGS[101] = _EASINGS[27]
_EASINGS[102] = _EASINGS[30]


def ease(e: int, x: float) -> float:
    """Easing e of the shared table at x (0..1). None (-1) holds the old value up to the event."""
    x = min(max(x, 0.0), 1.0)
    if e == -1:
        return 1.0 if x >= 1.0 else 0.0
    return float(_EASINGS.get(e, _EASINGS[0])(x))


# ---------------------------------------------------------------------------- reading

def read(raw: dict) -> list[tuple[float, int, int, float]]:
    """A v4.1 level's NJS events as (beat, p, e, d), in order (none in older files)."""
    ev, data = raw.get("njsEvents") or [], raw.get("njsEventData") or []
    out = []
    for o in ev:
        i = int(o.get("i", 0))
        x = data[i] if 0 <= i < len(data) else {}
        out.append((float(o.get("b", 0)), int(x.get("p", 0)), int(x.get("e", 0)), float(x.get("d", 0))))
    return sorted(out, key=lambda r: r[0])


def curve(events) -> list[tuple[float, float, float, float, int]]:
    """The NJS offset's course as pieces (t0, t1, d0, d1, e) from events (t, p, e, d), t in any unit."""
    pieces, t_prev, d_prev = [], 0.0, 0.0
    for t, p, e, d in events:
        d = d_prev if p else d
        pieces.append((t_prev, t, d_prev, d, e))
        t_prev, d_prev = t, d
    pieces.append((t_prev, math.inf, d_prev, d_prev, 0))
    return pieces


def offset_at(pieces, t: float) -> float:
    for t0, t1, d0, d1, e in pieces:
        if t < t1:
            if t1 <= t0:
                return d1
            return d0 + (d1 - d0) * ease(e, (t - t0) / (t1 - t0))
    return pieces[-1][3] if pieces else 0.0


# ---------------------------------------------------------------------------- the generator

def calm_passages(times: list[float], a) -> list[tuple[float, float, int]]:
    """(first swing, last swing, swings) of each calm passage of a level with swings at `times`
    (each swing's first block, in s): its swings at CALM_DENS of the level's usual density or less
    and the music at CALM_LOUD of its usual loudness or less, CALM_MIN_S long, MIN_SWINGS swings."""
    ts = sorted(times)
    if len(ts) < 20:
        return []
    w = CALM_WIN_S
    dens = [(bisect.bisect_right(ts, t + w) - bisect.bisect_left(ts, t - w)) / (2 * w) for t in ts]
    loud = [a.loudness(max(0.0, t - w), t + w) for t in ts]
    md, ml = sorted(dens)[len(dens) // 2], sorted(loud)[len(loud) // 2]
    calm = [dens[i] <= CALM_DENS * md and loud[i] <= CALM_LOUD * ml for i in range(len(ts))]
    out, i = [], 0
    while i < len(ts):
        if not calm[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(ts) and calm[j + 1] and ts[j + 1] - ts[j] <= CALM_GAP_S:
            j += 1
        if ts[j] - ts[i] >= CALM_MIN_S and j - i + 1 >= MIN_SWINGS:
            out.append((ts[i], ts[j], j - i + 1))
        i = j + 1
    return out


def plan(lv, a, bpm: float, hj_s: float, times: list[float]) -> list[dict]:
    """The level's NJS events, {t (s), p, e, d}: none, or the base from the start and a dip for
    each of up to MAX_SPANS calm passages (the longest), apart from each other."""
    if lv.difficulty not in LEVELS or not lv.njs or len(times) < 20:
        return []
    beat = 60.0 / bpm
    d = -min(LIMIT * lv.njs, max(0.5, round(DIP * lv.njs * 2) / 2))
    ramp, rise = max(RAMP_BEATS * beat, MIN_RAMP_S), max(RISE_BEATS * beat, 2 * MIN_RAMP_S)
    spans = sorted(calm_passages(times, a), key=lambda s: s[0] - s[1])[:MAX_SPANS]
    dips, ts = [], sorted(times)
    for t0, t1, _ in sorted(spans):
        # lower by the time the passage's first block comes into view; with a block of the busier
        # part still on its way then, start lowering once that one is cut
        k = bisect.bisect_left(ts, t0)
        fall = max(0.0, t0 - hj_s - ramp, ts[k - 1] if k > 0 else 0.0)
        if fall >= t1 or (dips and fall < dips[-1][3] + SEP_S):
            continue
        dips.append((fall, fall + ramp, t1, t1 + rise))
    if not dips:
        return []
    ev = [{"t": 0.0, "p": 0, "e": -1, "d": 0.0}]
    for fall, fall_end, hold_end, rise_end in dips:
        if fall <= 0.0:                             # a passage that opens the level: low from the start
            ev[0]["d"] = d
        else:
            ev += [{"t": round(fall, 4), "p": 1, "e": -1, "d": 0.0}, {"t": round(fall_end, 4), "p": 0, "e": EASE, "d": d}]
        ev += [{"t": round(hold_end, 4), "p": 1, "e": -1, "d": 0.0}, {"t": round(rise_end, 4), "p": 0, "e": EASE, "d": 0.0}]
    return ev


def as_beats(ev: list[dict], to_beat) -> list[dict]:
    """The events with their times as the level file's beats: {b, p, e, d}."""
    return [{"b": round(to_beat(x["t"]), 4), "p": x["p"], "e": x["e"], "d": x["d"]} for x in ev]


# ---------------------------------------------------------------------------- the check

def faults(events_s, njs: float, hj_s: float, times: list[float]) -> list[str]:
    """What the wiki's rules say about a level's NJS events (times in s), where blocks are in view
    (effects with no block on its way are left alone): an offset beyond LIMIT of the base NJS, a
    sudden change (easing none), a rise so quick that the far blocks lose SLOW_FAR of their speed or
    more (or move backwards)."""
    if not events_s or njs <= 0:
        return []
    out = []
    pieces = curve(events_s)
    ts = sorted(times)

    def in_view(t0: float, t1: float) -> bool:
        """a block on its way at some moment from t0 to t1 (it comes into view hj_s before its cut;
        one cut at t0 is gone)"""
        k = bisect.bisect_right(ts, t0)
        return k < len(ts) and ts[k] <= t1 + hj_s
    far = [(t, offset_at(pieces, t)) for t in ts if abs(offset_at(pieces, t)) > LIMIT * njs + 1e-6]
    if far:
        t, d = max(far, key=lambda x: abs(x[1]))
        out.append(f"the NJS is {d:+.1f} from its base {njs:g} at {t:.2f} s: more than {LIMIT:.0%} of the base")
    for t0, t1, d0, d1, e in pieces:
        # (an event at the level's start sets the NJS it opens with: nothing changes in play. Until 1.9.1 it
        # counted as a sudden change from the base, as a level opening on a calm passage has it: plan)
        if e == -1 and abs(d1 - d0) > 1e-6 and 0.0 < t1 < math.inf and in_view(t1, t1):
            out.append(f"a sudden NJS change ({d0:+.1f} to {d1:+.1f}) at {t1:.2f} s with blocks in view")
            break
    for t0, t1, d0, d1, e in pieces:
        if d1 <= d0 or t1 >= math.inf or t1 <= t0 or not in_view(t0, t1):
            continue
        steps = 40
        rate = max((d0 + (d1 - d0) * ease(e, (k + 1) / steps)) - (d0 + (d1 - d0) * ease(e, k / steps))
                   for k in range(steps)) / ((t1 - t0) / steps)
        speed = njs + d0                           # (the slowest speed in the rise)
        if rate * hj_s >= SLOW_FAR * speed:
            out.append(f"the NJS rises {d1 - d0:.1f} in {t1 - t0:.2f} s at {t0:.2f} s: far blocks "
                       + ("move backwards" if rate * hj_s >= speed else "nearly stop"))
            break
    return out
