"""Walls that follow the music (built in: placement.py and create_song.py use these).

- **No beat, no blocks.** Where a song has no beat to play (a sound-effect or spoken intro, a quiet
  break: weak and uneven beats or hardly any sound, no drums, no singing; 4 s or more), its levels
  put no blocks, only
  the song's most important hits, and walls follow the sounds there instead, in one of three
  styles that take turns from stretch to stretch (a song's quiet parts do not all look alike):
  *pulse*, a thin wall on each clear sound, as tall as it is loud, on the outer lanes in turn (the
  bars of a spectrum display, as human maps fill such intros), with a wall to lean away from on
  the strongest sounds from Normal on (Expert and Expert+: now and then one to crouch under);
  *sway*, the bars outside the lanes and on the strongest sounds a lean wall two lanes wide, the
  sides in turn (the body sways with the music); *gate*, the bars on both outer lanes at once, the
  player passing through them, crouching now and then on Expert and Expert+. They stop well before
  the blocks come.
- **Lean and crouch with the blocks** (move_walls): official maps make the player move a few times a
  minute (1.3 on Easy to 5.9 on Expert+): lean walls two lanes wide and full height, short, often
  alternating sides two to four beats apart (a zig-zag), on Hard and up half of them with the blocks
  on the free side, mostly in the bottom row (lean and hit), and crouch walls over the whole width
  with bottom-row blocks under them. Generated levels do the same where the blocks already allow it:
  where all of them play on one side for a moment, a lean wall over the other two lanes; where all
  of them play in the bottom row (Hard and up), now and then a crouch wall over them; on Easy and
  Normal only leans in the gaps between phrases (the mapping wiki: no lean or crouch walls with
  blocks there). Never on a block, bomb, arc or chain, never in a cut's way, never hiding a block that
  comes after, never beside another wall; at most the official rate, less in smooth songs.
- **The dance's own leans** (body_walls): where the song's moves file says the dancers lean to one
  side or go down on a count (a pose's body mark: song-moves.md), a lean wall over the other two
  lanes or a crouch wall makes the player do the same there, before any wall the blocks alone allow,
  up to official maps' median rate of moving walls (BODY_RATE). Where blocks come soon after in those
  two lanes' lower rows (a sway's other side, a beat later), the lean wall is a head-height one (from
  the top row up, as move_walls' "high" walls): the head still leans out of it, and the bottom and
  middle rows behind it stay in sight. The same rules as move_walls: never
  on anything in the lanes or in a cut's way, crouches only from Hard, on Easy and Normal leans only
  where no block comes, timed for the body. A move that cannot get its wall is counted, with why,
  in the report (body_walls).
- **Timed for the body** (the mapping wiki and the fitness mapping guide it links): the body moves
  slower than the hands, so a wall comes a little after the sound it belongs to: a lean wall
  LEAN_LAG after it (1/4 beat, 1/3 from 150 BPM, 1/2 above 250), a crouch wall DUCK_LAG after it
  (1/2 beat, 2/3 from 150 BPM). A lean starts on a forehand (a down swing) and never comes with a
  cut toward its wall (that sways the head into it); leans LEAN_GAP_S apart at least. A crouch comes
  with a down swing in the bottom row (the hands come down into it, none rising just before), is
  short (DUCK_MAX_S at most: longer and the player just stays down) and DUCK_GAP_S from the next.
- **The music's beat beside the track** (format v3 and v4; a v2 wall is full height or a crouch wall
  only): in the song's loudest four bars, a short wall outside the grid on both sides on each
  beat, as tall as the beat is strong. Outside the four lanes they are never in the way, and they
  come once a song (official maps have 8-10 walls a minute outside the lanes, not more).
"""
from __future__ import annotations

import random
import zlib

import numpy as np

from bsmap import WALL_HIDE_S, Wall, entry_cells

BEATLESS_PCT = 0.6       # the bar's beats' onset strength (median percentile of four beats in a row, the bar's or a
                         # half bar before or after it: the best; the bar and its neighbours) below this,
BEATLESS_LOUD = 0.6      # the bar this quiet against the song's median bar (BEATLESS_HUSH: whatever its beats),
BEATLESS_DRUMS = 0.6     # the drums (when separated) below this share of their median bar,
BEATLESS_VOICE = 0.3     # and no singing: the voice below this share of its loud bars (separated), or of the clearest notes
BEATLESS_HUSH = 0.25     # (a bar this quiet: footsteps or a ticking clock in time are no beat to play)
BEATLESS_MIN_S = 4.0     # a stretch this long at least (and two bars)
LEAD_S = 2.5             # no walls in the song's first seconds
CLEAR_S = 1.5            # walls stop this long before a block (and start this long after one)
PULSE_BEATS = 1 / 16     # a music-bar wall: a thin plate
PULSE_GAP_S = {"Easy": 0.9, "Normal": 0.6, "Hard": 0.45, "Expert": 0.35, "ExpertPlus": 0.3}
PULSE_MIN = 0.25         # a sound this loud at least against the loudest in its stretch gets a wall
DODGE_GAP_S = {"Normal": 4.0, "Hard": 3.0, "Expert": 2.5, "ExpertPlus": 2.0}    # a wall to lean away from, this far apart
DODGE_BEATS = {"Normal": 1.5, "Hard": 1.0, "Expert": 1.0, "ExpertPlus": 1.0}
DUCK_EVERY = {"Expert": 3, "ExpertPlus": 2}      # every n-th of them one to crouch under
SHOW_BARS = 4            # the loudest part's bars that get the beat beside the track
SPAN_STYLES = ("pulse", "sway", "gate")    # the beatless stretches' looks, in turn
# Lean and crouch walls with the blocks (move_walls)
MOVE_RATE = {"Easy": 1.0, "Normal": 2.0, "Hard": 3.0, "Expert": 3.5, "ExpertPlus": 4.5}   # a minute at most (official
                         # medians 1.3, 2.9, 4.1, 4.4, 5.9), times the song's wall factor; the beatless dodges count
LEAN_BEATS = {"Easy": 0.5, "Normal": 0.5, "Hard": 0.5, "Expert": 0.25, "ExpertPlus": 0.25}   # how long a lean wall
DUCK_BEATS = {"Hard": 0.5, "Expert": 0.5, "ExpertPlus": 0.25}
DUCK_SHARE = {"Hard": 0.2, "Expert": 0.3, "ExpertPlus": 0.3}     # of the moving walls, at most
MOVE_PAD_S = 0.3         # the wall's cells clear of everything this long before it
WITH_S = 0.2             # blocks this close to the wall are played with it (on the free side, or under a crouch wall)
GAP_CLEAR_S = 0.4        # a lean in a gap: no block this close
HIGH_SEEN_S = 0.4        # a head-height lean wall (from the top row up) hides the middle row behind it this long
WALL_NEAR_S = 0.5        # no other wall in the lanes this close
ZIG_BEATS = (2.0, 4.0)   # a lean the other way this far after one: a zig-zag (...
ZIG_MAX = 4              # ... of at most this many walls)
GROUP_BEATS = 8.0        # a wall (or zig-zag) this far from the next at least (a run of leans sways on: no wall right after)
LEAN_LAG = ((150.0, 1 / 4), (250.0, 1 / 3), (float("inf"), 1 / 2))   # (below this BPM, a lean wall this many beats after its sound)
DUCK_LAG = ((150.0, 1 / 2), (float("inf"), 2 / 3))                   # (... a crouch wall: the wiki asks 1/2 beat at least)
LEAN_GAP_S = {"Easy": 1.0, "Normal": 1.0, "Hard": 1.0, "Expert": 1.0, "ExpertPlus": 0.6}   # leans this far apart at least
DUCK_GAP_S = 3.0         # crouch walls this far apart at least (the wiki: about 3 s; under 2 s is extremely hard)
DUCK_MAX_S = 0.4         # a crouch wall this long at most
BODY_RATE = {"Easy": 1.3, "Normal": 2.9, "Hard": 4.1, "Expert": 4.4, "ExpertPlus": 5.9}   # the dance's own leans
                         # and crouches: up to official maps' median of moving walls a minute (all of them, times the
                         # song's wall factor; move_walls adds its own only below MOVE_RATE)
DOWN_CUTS = (1, 6, 7)    # forehands: a lean starts on one, a crouch comes with one
UP_CUTS = (0, 4, 5)


def lag_beats(bpm: float, table) -> float:
    """How many beats after its sound a wall comes at this tempo (LEAN_LAG or DUCK_LAG)."""
    return next(lag for top, lag in table if bpm < top)


def _crouch(w) -> bool:
    """A wall to crouch under: over both middle lanes from the top row down (not from the floor)."""
    from bsmap import wall_covers
    return w.d > 0 and w.y >= 2 and wall_covers(w, 1, 2) and wall_covers(w, 2, 2)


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
    # a bar's beats: the four of it, or four in a row half a bar or less before or after it, whichever
    # sound clearest (until 1.9.0 the bar's own four alone: a motif on beats 3, 4 and 1, two of each
    # bar's beats, was no beat to play where the bars start on its beat 1, a beat where they start on
    # its beat 3: a piano intro with no blocks as the beat model's downbeats moved the bars)
    pb = [a.percentile(float(t)) for t in beats]
    for k, (t0, t1, bt) in enumerate(bars):
        i0 = bar + 4 * k
        pc.append(max(float(np.median(pb[j:j + 4])) for j in range(max(0, i0 - 2), min(i0 + 2, len(pb) - 4) + 1)))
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
    a lean or a crouch on the strongest; clear of every block by CLEAR_S."""
    if not spans:
        return []
    rng = random.Random(seed)
    nts = sorted(n.t for n in notes)
    onsets = np.asarray(getattr(a, "onsets", []), dtype=float)
    out: list[Wall] = []
    side = rng.choice((0, 3))
    lean = rng.choice((1, 2))
    sway = rng.choice((0, 2))
    k0 = rng.randrange(len(SPAN_STYLES))
    dodges = 0
    for si, (s0, s1) in enumerate(spans):
        style = SPAN_STYLES[(k0 + si) % len(SPAN_STYLES)]
        # the parts of the stretch clear of blocks (a hook or the final hit may stay in it)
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
            beat = 60.0 / bpm
            tl, td = lag_beats(bpm, LEAN_LAG) * beat, lag_beats(bpm, DUCK_LAG) * beat
            for t in picked:
                rel = st[t] / top
                if diff in DODGE_GAP_S and rel >= 0.7 and t - last_dodge >= DODGE_GAP_S[diff] \
                        and t + td + DODGE_BEATS[diff] * beat <= f1:
                    dodges += 1
                    last_dodge = t
                    # (each a little after its sound: the body follows the music a moment later)
                    if diff in DUCK_EVERY and dodges % DUCK_EVERY[diff] == 0 and style != "sway":
                        out.append(_wall(t + td, min(DODGE_BEATS[diff], DUCK_MAX_S / beat), bpm, 0, 2, 4, 3))   # (crouch wall:
                        # the whole width, from the top row; short)
                    elif style == "sway":
                        out.append(_wall(t + tl, DODGE_BEATS[diff], bpm, sway, 0, 2, 5))  # (lean: two lanes, full height)
                        sway = 2 - sway
                    elif style == "gate":                       # (both outer lanes: a gate to pass through)
                        out += [_wall(t + tl, DODGE_BEATS[diff], bpm, x, 0, 1, 5) for x in (0, 3)]
                    elif diff == "Normal":                      # (Easy and Normal: two lanes wide, nothing to guess)
                        out.append(_wall(t + tl, DODGE_BEATS[diff], bpm, 0 if lean == 1 else 2, 0, 2, 5))
                        lean = 3 - lean
                    else:
                        out.append(_wall(t + tl, DODGE_BEATS[diff], bpm, lean, 0, 1, 5))  # (lean: a middle lane, full height)
                        lean = 3 - lean
                    continue
                h = 1 + int(round(4 * rel))
                if style == "gate":
                    out += [_wall(t, PULSE_BEATS, bpm, x, 0, 1, h) for x in (0, 3)]
                else:                                           # (sway: the bars outside the lanes)
                    x = side if style == "pulse" else (-1 if side == 0 else 4)
                    out.append(_wall(t, PULSE_BEATS, bpm, x, 0, 1, h))
                side = 3 - side
    out.sort(key=lambda w: w.b)
    return out


def show_walls(notes, a, bpm: float, beats, bar: int, spans=()) -> list[Wall]:
    """The music's beat beside the track (format v3 and v4): outside the grid on both sides, on
    each beat of the song's loudest SHOW_BARS bars with blocks, as tall as the beat is strong."""
    bars = _bars(beats, bar)
    if len(bars) < SHOW_BARS + 2 or not notes:
        return []
    t_first, t_last = min(n.t for n in notes), max(n.t for n in notes)
    ld = [a.loudness(t0, t1) for t0, t1, _ in bars]
    out: list[Wall] = []
    # the loudest run of bars with blocks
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


def _moving(w) -> bool:
    """A wall the player has to move for: it covers a middle lane at head height."""
    from bsmap import wall_covers
    return w.d > 0 and (wall_covers(w, 1, 2) or wall_covers(w, 2, 2) or wall_covers(w, 1, 1) or wall_covers(w, 2, 1))


def _points(notes, bombs, arcs, chains, bpm: float) -> list[tuple[float, int, int]]:
    """(s, lane, row) of everything in the lanes: blocks, bombs, the arcs' curves, the chains' links (a point
    between two lanes or rows in both: elements.arc_cells; until 1.9.1 rounded half to even, and an arc's
    curve clipped at the right edge, 3.5, counted as a lane 4 no wall stands in)."""
    from elements import arc_cells, arc_path
    pts = [(n.t, n.x, n.y) for n in notes] + [(b.t, b.x, b.y) for b in bombs]
    pts += [(t, cx, cy) for s in arcs for t, x, y in arc_path(s, bpm) for cx, cy in arc_cells(x, y)]
    for ch in chains:
        k = max(2, int(ch.get("sc", 3)))
        for i in range(k):
            f = i / (k - 1)
            t = (ch["b"] + f * (ch["tb"] - ch["b"])) * 60.0 / bpm
            pts += [(t, cx, cy) for cx, cy in arc_cells(ch["x"] + f * (ch["tx"] - ch["x"]), ch["y"] + f * (ch["ty"] - ch["y"]))]
    return pts


def _high_clear(pts, t0: float, t1: float, lanes) -> bool:
    """Is there room for a head-height lean wall (from the top row up) over `lanes` from t0 to t1:
    nothing in those lanes from MOVE_PAD_S before it to MOVE_PAD_S after it, nothing in their middle row
    for HIGH_SEEN_S after it, nothing in their top row while it hides that row (WALL_HIDE_S)?"""
    return not any(t0 - MOVE_PAD_S <= t <= t1 + (WALL_HIDE_S + 0.01 if y == 2 else HIGH_SEEN_S if y == 1 else MOVE_PAD_S)
                   and x in lanes for t, x, y in pts)


def move_walls(notes, bombs, arcs, chains, walls, a, bpm: float, beats, diff: str, factor: float = 0.8,
               seed: int = 0, spans=()) -> list[Wall]:
    """Lean and crouch walls with the blocks (see the module's notes): candidates on the beats (and
    halves from Hard on) where the blocks allow one, then the strongest of them, spaced out (a
    zig-zag where the sides alternate), up to MOVE_RATE a minute with the walls already there that
    make the player move. `spans`: the beatless stretches (their walls are span_walls')."""
    if len(notes) < 8 or diff not in MOVE_RATE:
        return []
    rng = random.Random(seed)
    beat = 60.0 / bpm
    t_first, t_last = min(n.t for n in notes), max(n.t for n in notes)
    minutes = max((t_last - t_first) / 60.0, 0.5)
    want = int(MOVE_RATE[diff] * min(max(factor, 0.3), 1.2) * minutes) - sum(1 for w in walls if _moving(w))
    if want <= 0:
        return []
    pts = _points(notes, bombs, arcs, chains, bpm)
    hard = diff in ("Hard", "Expert", "ExpertPlus")
    from bsmap import DIR_VEC
    lean_lag, duck_lag = lag_beats(bpm, LEAN_LAG) * beat, lag_beats(bpm, DUCK_LAG) * beat
    duck_s = {d_: min(DUCK_BEATS[d_] * beat, DUCK_MAX_S) for d_ in DUCK_BEATS}
    ducks_there = [w.t for w in walls if _crouch(w)]
    grid = [float(t) for t in beats] if beats is not None and len(beats) else \
        [t_first + k * beat for k in range(int((t_last - t_first) / beat) + 1)]
    if hard:
        grid += [(x + y) / 2 for x, y in zip(grid, grid[1:])]
    grid = sorted(t for t in grid if t_first + beat <= t <= t_last - beat)

    def near_wall(t0, t1) -> bool:
        from bsmap import wall_covers
        return any(w.t < t1 + WALL_NEAR_S and w.t_end > t0 - WALL_NEAR_S
                   and any(wall_covers(w, x, y) for x in range(4) for y in range(3)) for w in walls)

    def clear(t0, t1, cells) -> bool:
        return not any(t0 - MOVE_PAD_S <= t <= t1 + WALL_HIDE_S + 0.01 and (x, y) in cells for t, x, y in pts)

    cands = []
    for t in grid:                                          # (t: the sound; the wall comes a little after it)
        if in_spans(t, spans):
            continue
        st = a.percentile(t)
        on = [n for n in notes if abs(n.t - t) <= WITH_S]   # (the cuts on the sound)
        for kind in ("lean0", "lean2", "high0", "high2", "duck"):
            if kind == "duck":
                if diff not in DUCK_BEATS:
                    continue
                tw = t + duck_lag
                t1 = tw + duck_s[diff]
                # nothing above the bottom row around it, nothing in the top row behind it
                if any(t - MOVE_PAD_S <= p[0] <= t1 + MOVE_PAD_S and p[2] >= 1 for p in pts) or \
                        any(t1 < p[0] <= t1 + WALL_HIDE_S + 0.01 and p[2] == 2 for p in pts):
                    continue
                under = [n for n in notes if t - WITH_S <= n.t <= t1 + WITH_S]
                # its sound cut downwards in the bottom row (the hands come down into the crouch), not
                # too soon after another crouch
                if not under or not on or any(n.d not in DOWN_CUTS or n.y != 0 for n in on) or near_wall(tw, t1) \
                        or any(abs(x - tw) < DUCK_GAP_S for x in ducks_there):
                    continue
                cands.append((2.5 + st, tw, kind, t1))
                continue
            x0 = 0 if kind.endswith("0") else 2
            tw = t + lean_lag
            t1 = tw + LEAN_BEATS[diff] * beat
            lanes = (x0, x0 + 1)
            cells = {(x, y) for x in lanes for y in range(3)}
            if kind.startswith("lean"):                     # (full height: hides all it passes in front of)
                ok = clear(tw, t1, cells)
            else:                                           # (head height: the top row behind it, the middle row a moment)
                ok = _high_clear(pts, tw, t1, lanes)
            if not ok or near_wall(tw, t1):
                continue
            close = [n for n in notes if t - GAP_CLEAR_S <= n.t <= t1 + GAP_CLEAR_S]
            with_ = [n for n in notes if t - WITH_S <= n.t <= t1 + WITH_S]
            base = 0.0 if kind.startswith("lean") else -0.4         # (full-height leans first, as official maps)
            toward = -1 if x0 == 0 else 1                           # (a cut that way sways the head into the wall)
            if not close:
                cands.append((1.0 + base + st, tw, kind, t1))   # (a lean in a gap between phrases)
            elif hard and with_ and all(n.y <= 1 and not (entry_cells(n.x, n.y, n.d) & cells)
                                        and DIR_VEC.get(n.d, (0, 0))[0] != toward for n in with_):
                bottom = sum(n.y == 0 for n in with_) / len(with_)
                # (a lean starts on a forehand, a down swing, and is left on a backhand)
                fore = 0.4 if on and all(n.d in DOWN_CUTS for n in on) else -0.4 if any(n.d in UP_CUTS for n in on) else 0.0
                cands.append((2.0 + base + st + 0.5 * bottom + fore, tw, kind, t1))
                # (lean and hit: the blocks on the free side)
    # a lean that could be answered by one the other way: a zig-zag
    leans = [(t, k[-1]) for _, t, k, _ in cands if k != "duck"]
    cands = [(sc + (0.5 if k != "duck" and any(s2 != k[-1] and ZIG_BEATS[0] * beat <= abs(t2 - t) <= ZIG_BEATS[1] * beat
                                                 for t2, s2 in leans) else 0.0), t, k, t1) for sc, t, k, t1 in cands]
    rng.shuffle(cands)
    cands.sort(key=lambda c: -c[0])
    chosen: list[tuple[float, str, float, int]] = []     # (t, kind, t1, group)
    ducks_max = int(DUCK_SHARE.get(diff, 0) * want + 0.5)
    groups: dict[int, int] = {}
    for sc, t, kind, t1 in cands:
        if len(chosen) >= want:
            break
        if kind == "duck" and (sum(1 for c in chosen if c[1] == "duck") >= ducks_max
                               or any(c[1] == "duck" and abs(c[0] - t) < DUCK_GAP_S for c in chosen)):
            continue
        if any(abs(c[0] - t) < max(ZIG_BEATS[0] * beat, LEAN_GAP_S[diff]) for c in chosen):
            continue
        zig = [c for c in chosen if kind != "duck" and c[1] != "duck" and c[1][-1] != kind[-1]
               and ZIG_BEATS[0] * beat <= abs(c[0] - t) <= ZIG_BEATS[1] * beat and groups[c[3]] < ZIG_MAX]
        others = [c for c in chosen if abs(c[0] - t) < GROUP_BEATS * beat and not any(c is z for z in zig)]
        if zig and all(any(o[3] == z[3] for z in zig) for o in others):
            g = zig[0][3]
        elif not others:
            g = len(groups)
        else:
            continue
        groups[g] = groups.get(g, 0) + 1
        chosen.append((t, kind, t1, g))
    out = []
    for t, kind, t1, _ in chosen:
        if kind == "duck":
            out.append(_wall(t, duck_s[diff] / beat, bpm, 0, 2, 4, 3))
        elif kind.startswith("lean"):
            out.append(_wall(t, LEAN_BEATS[diff], bpm, 0 if kind.endswith("0") else 2, 0, 2, 5))
        else:
            out.append(_wall(t, LEAN_BEATS[diff], bpm, 0 if kind.endswith("0") else 2, 2, 2, 3))
    out.sort(key=lambda w: w.b)
    return out


def _accent(w) -> bool:
    """An accent wall (elements.make_walls makes them as elements.AccentWall). Until 1.9.1 any wall one lane
    wide on an outer lane with nothing to move for counted: a stretch with no beat lost its pulse and gate
    walls (span_walls), and a long one its idle walls, where the dance leaned or went down."""
    from elements import AccentWall
    return isinstance(w, AccentWall)


def body_walls(moves, notes, bombs, arcs, chains, walls, a, bpm: float, beats, diff: str, factor: float = 0.8,
               spans=()) -> tuple[list[Wall], list, dict]:
    """Walls that make the player lean or crouch with the dancers (see the module's notes): `moves`,
    [(s, "left" | "right" | "down"[, key])] the counts the song's dance leans or goes down on
    (figures.body_moves; key: the figure and count, so a part that comes back gets the same walls).
    -> (the walls, the accent walls they take the place of (to be taken out: the dance's wall comes
    first), {"moves": counts in reach, "walls": walls made, "left_out": {why: how many}})."""
    note: dict = {"moves": 0, "walls": 0, "left_out": {}}
    if not moves or len(notes) < 8 or diff not in BODY_RATE:
        return [], [], note

    def why(r, n=1):
        note["left_out"][r] = note["left_out"].get(r, 0) + n
    beat = 60.0 / bpm
    t_first, t_last = min(n.t for n in notes), max(n.t for n in notes)
    minutes = max((t_last - t_first) / 60.0, 0.5)
    want = int(BODY_RATE[diff] * min(max(factor, 0.3), 1.2) * minutes + 0.5) - sum(1 for w in walls if _moving(w))
    pts = _points(notes, bombs, arcs, chains, bpm)
    hard = diff in ("Hard", "Expert", "ExpertPlus")
    from bsmap import DIR_VEC, wall_covers
    lean_lag, duck_lag = lag_beats(bpm, LEAN_LAG) * beat, lag_beats(bpm, DUCK_LAG) * beat
    duck_s = {d_: min(DUCK_BEATS[d_] * beat, DUCK_MAX_S) for d_ in DUCK_BEATS}
    ducks_there = [w.t for w in walls if _crouch(w)]

    def near_wall(t0, t1) -> bool:                         # (an accent wall makes way)
        return any(not _accent(w) and w.t < t1 + WALL_NEAR_S and w.t_end > t0 - WALL_NEAR_S
                   and any(wall_covers(w, x, y) for x in range(4) for y in range(3)) for w in walls)

    def clear(t0, t1, cells) -> bool:
        return not any(t0 - MOVE_PAD_S <= t <= t1 + WALL_HIDE_S + 0.01 and (x, y) in cells for t, x, y in pts)

    cands = []
    for mv in sorted(moves):
        t, kind = float(mv[0]), mv[1]
        key = str(mv[2]) if len(mv) > 2 else kind
        if t < max(LEAD_S, t_first + beat) or t > t_last - beat:
            continue                                        # (out of the blocks' reach: no move to make)
        note["moves"] += 1
        if in_spans(t, spans):
            why("in a stretch with no beat (its own walls)")
            continue
        st = a.percentile(t)
        on = [n for n in notes if abs(n.t - t) <= WITH_S]   # (the cuts on the count)
        same = (zlib.crc32(key.encode()) % 1000) / 1e4      # (the same count of the same move: the same pick)
        if kind == "down":
            if diff not in DUCK_BEATS:
                why("a crouch below Hard")
                continue
            tw = t + duck_lag
            t1 = tw + duck_s[diff]
            if any(t - MOVE_PAD_S <= p[0] <= t1 + MOVE_PAD_S and p[2] >= 1 for p in pts) or \
                    any(t1 < p[0] <= t1 + WALL_HIDE_S + 0.01 and p[2] == 2 for p in pts):
                why("a block above the bottom row")
                continue
            if any(n.d not in DOWN_CUTS for n in on):       # (the hands come down into a crouch)
                why("a cut that rises into the crouch")
                continue
            if near_wall(tw, t1) or any(abs(x - tw) < DUCK_GAP_S for x in ducks_there):
                why("another wall too close")
                continue
            cands.append((3.0 + st + same, tw, "duck", t1))
            continue
        x0 = 2 if kind == "left" else 0                     # (a lean to the left: the wall over the right lanes)
        tw = t + lean_lag
        t1 = tw + LEAN_BEATS[diff] * beat
        lanes = (x0, x0 + 1)
        cells = {(x, y) for x in lanes for y in range(3)}
        tall = clear(tw, t1, cells)
        if not tall:
            # (blocks soon after it in those lanes' lower rows, a sway's other side: a head-height wall over
            # them instead, as move_walls' "high" walls; the head still leans out of it)
            if not _high_clear(pts, tw, t1, lanes):
                why("a block on the wall's side")
                continue
            cells = {(x, 2) for x in lanes}
        if near_wall(tw, t1):
            why("another wall too close")
            continue
        close = [n for n in notes if t - GAP_CLEAR_S <= n.t <= t1 + GAP_CLEAR_S]
        with_ = [n for n in notes if t - WITH_S <= n.t <= t1 + WITH_S]
        toward = -1 if x0 == 0 else 1                       # (a cut that way sways the head into the wall)
        if close and not hard:
            why("blocks with it (Easy and Normal lean only between phrases)")
            continue
        if any(n.y == 2 or entry_cells(n.x, n.y, n.d) & cells or DIR_VEC.get(n.d, (0, 0))[0] == toward for n in with_):
            why("a cut toward the wall or in the top row")
            continue
        fore = 0.4 if on and all(n.d in DOWN_CUTS for n in on) else -0.4 if any(n.d in UP_CUTS for n in on) else 0.0
        cands.append((3.0 + st + fore + same - (0.0 if tall else 0.4), tw, ("lean" if tall else "high") + str(x0), t1))
    if want <= 0:
        if cands:                                           # (each move left out counts)
            why("the level's walls already make the player move as often as official maps do", len(cands))
        return [], [], note
    leans = [(t, k[-1]) for _, t, k, _ in cands if k != "duck"]
    cands = [(sc + (0.5 if k != "duck" and any(s2 != k[-1] and ZIG_BEATS[0] * beat <= abs(t2 - t) <= ZIG_BEATS[1] * beat
                                                 for t2, s2 in leans) else 0.0), t, k, t1) for sc, t, k, t1 in cands]
    cands.sort(key=lambda c: (-c[0], c[1]))
    chosen: list[tuple[float, str, float, int]] = []     # (t, kind, t1, group)
    ducks_max = max(1, int(DUCK_SHARE.get(diff, 0) * want + 0.5)) if diff in DUCK_SHARE else 0
    groups: dict[int, int] = {}
    for sc, t, kind, t1 in cands:
        if len(chosen) >= want:
            why("over the official rate of moving walls")
            continue
        if kind == "duck" and (sum(1 for c in chosen if c[1] == "duck") >= ducks_max
                               or any(c[1] == "duck" and abs(c[0] - t) < DUCK_GAP_S for c in chosen)):
            why("crouches too close together or too many")
            continue
        if any(abs(c[0] - t) < max(ZIG_BEATS[0] * beat, LEAN_GAP_S[diff]) for c in chosen):
            why("another of the dance's walls too close")
            continue
        zig = [c for c in chosen if kind != "duck" and c[1] != "duck" and c[1][-1] != kind[-1]
               and ZIG_BEATS[0] * beat <= abs(c[0] - t) <= ZIG_BEATS[1] * beat and groups[c[3]] < ZIG_MAX]
        others = [c for c in chosen if abs(c[0] - t) < GROUP_BEATS * beat and not any(c is z for z in zig)]
        if zig and all(any(o[3] == z[3] for z in zig) for o in others):
            g = zig[0][3]
        elif not others:
            g = len(groups)
        else:
            why("another of the dance's walls too close")
            continue
        groups[g] = groups.get(g, 0) + 1
        chosen.append((t, kind, t1, g))
    out = []
    for t, kind, t1, _ in chosen:
        if kind == "duck":
            out.append(_wall(t, duck_s[diff] / beat, bpm, 0, 2, 4, 3))
        elif kind.startswith("lean"):
            out.append(_wall(t, LEAN_BEATS[diff], bpm, int(kind[-1]), 0, 2, 5))
        else:                                               # (head height)
            out.append(_wall(t, LEAN_BEATS[diff], bpm, int(kind[-1]), 2, 2, 3))
    out.sort(key=lambda w: w.b)
    note["walls"] = len(out)
    dropped = [w for w in walls if _accent(w) and any(w.t < c[2] + WALL_NEAR_S and w.t_end > c[0] - WALL_NEAR_S
                                                       for c in chosen)]
    if dropped:
        note["accent_walls_replaced"] = len(dropped)
    return out, dropped, note
