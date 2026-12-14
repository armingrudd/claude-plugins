"""Multi-note hits: stacks, windows and towers (two or three blocks of one hand at one moment, all
cut by one swing) on the song's hardest single-hand hits; in the v2 format, which has no chains,
each chain written as a slider instead (an arrow block with dots trailing along its cut); and the
shapes check.py judges in any level.

The mapping wiki (bsmg.wiki; references/mapping-wiki.md) ranks the hit types by how much weight they
give a sound: a single block, a two-block slider or chain, a stack, a three-block slider or chain, a
window, a tower (dots in place of arrows a little less). A stack is a moderate accent (percussion), a
window an intense one (its empty middle keeps the view open), a tower the strongest. The blocks of
one hit run ALONG the swing and point the same way: one above the other in one lane for a down or up
cut, side by side in one row for a left or right cut, along the diagonal for a diagonal cut. Two
blocks of one hand side by side ACROSS the swing are hitbox abuse (loloppe notes), and blocks of one
hit pointing different ways an awkward curve: never made. By difficulty: Easy none; Normal a few
stacks, with plenty of time around them and an unambiguous setup (no windows, towers or sliders
longer than two); Hard stacks and sliders two blocks long, not overused; Expert all of them; Expert+
anything good, but no tower right after another (excessive towers). The same sound gets the same
hit type: the hardest hits get them, by one threshold for the whole song.

How many, and where, from Beat Games' own levels (689 Standard levels of 138 songs): stacks a minute,
median [upper quartile], Normal 0.5 [2.1], Hard 1.6 [5.5], Expert 6.4 [11.4], Expert+ 12 [21] (on Easy
in a fifth of the levels, too few for a median above 0; the wiki: none). 80% of the stacks land on
the beat, as two-hand hits do (83%; single blocks 42%), on sounds as hard as the two-hand hits'. Rows:
bottom and middle of one lane (cut down or up) most of all (60-84%), middle and top more from Expert
on (12%, Expert+ 25%), two in a low row cut left or right 10-14%. The other hand cuts at the same
moment in 2-5% of them below Expert, 11-16% from Expert on. Windows (top and bottom row of one lane)
in 39% of the Expert+ levels and 7% of Expert; towers (all three rows of one lane) in 14% of Expert+,
almost never below. Dot sliders: next to none (those levels use chains).
"""
from __future__ import annotations

import bisect
import math

from bsmap import (DIR_VEC, STACK_S, Note, blocked_entry, default_njs, mode_entry_window, opposite_cuts, wall_covers, wall_hides,
                   wall_keeps_out)

STACKS_PER_MIN = {"Normal": 0.5, "Hard": 1.5, "Expert": 5.0, "ExpertPlus": 9.0}   # at most (fewer hard hits: fewer)
WINDOWS_PER_MIN = {"Expert": 0.2, "ExpertPlus": 0.8}
TOWERS_PER_MIN = {"ExpertPlus": 0.3}
WINDOW_PCT = 0.99         # a window on a hit at least this hard against the whole song (its onset strength's rank) ...
TOWER_PCT = 0.995         # ... a tower at least this hard ...
TOWER_LOUD = 1.1          # ... in a passage at least this loud against the song's median 4 s
WITH_OTHER = {"Normal": 0.0, "Hard": 0.05, "Expert": 0.12, "ExpertPlus": 0.16}   # stacks with the other hand cutting too, a share
ROOM_BEATS = {"Normal": 1.5, "Hard": 1.0, "Expert": 0.5, "ExpertPlus": 0.5}   # the hand free this long before and after ...
ROOM_S = {"Normal": 0.7, "Hard": 0.45, "Expert": 0.3, "ExpertPlus": 0.25}       # ... and at least this many seconds
GAP_S = {"Normal": 6.0, "Hard": 3.0, "Expert": 1.0, "ExpertPlus": 0.6}          # multi-note hits this far apart at least
TOWER_GAP_S = 4.0         # towers this far apart at least (one right after another: excessive towers)
HAND_LEAD = 2             # a hand this many multi-note hits ahead of the other waits (the colours stay even)
ON_BEAT_S = 0.04          # a block this close to a beat (from Expert on also a half beat) is on it
EYE_SPOTS = {(1, 1), (2, 1)}   # straight in front of the eyes: no block added there below Expert
NEAR_S = 2.0              # (s) the blocks around a hit that its checks look at

SLIDER_GAP_S = 0.032      # a v2 slider's dots at most this far apart (the glossary: about 15-17 ms; human sliders 1/16 beat)
ONE_MOMENT_S = 0.005      # blocks this close are at one moment (a slider's first dot comes later: not beside its arrow)
SLIDER_LEN = {"Normal": 2, "Hard": 2, "Expert": 3, "ExpertPlus": 3}   # blocks in a slider, the head included


# ---------------------------------------------------------------------------- shapes (any level)

def groups(notes) -> list[list]:
    """Each hand's blocks at one moment (within STACK_S of the first), two or more: one hit."""
    out = []
    for c in (0, 1):
        hand = sorted((n for n in notes if n.c == c), key=lambda n: n.t)
        i = 0
        while i < len(hand):
            j = i + 1
            while j < len(hand) and hand[j].t - hand[i].t <= STACK_S:
                j += 1
            if j - i >= 2:
                out.append(hand[i:j])
            i = j
    return out


def shape(group) -> str:
    """What one hand's blocks at one moment make: "stack" (two side by side along the cut),
    "window" (two with one empty cell between, along the cut), "tower" (three in a line along the
    cut), "along" (any other line along the cut: longer, or wider apart), "across" (side by side
    across the cut: hitbox abuse), "awkward" (arrows pointing different ways), "dots" (no arrow),
    "scattered" (not in one line), "unknown" (one way that is none of the game's eight, a Mapping
    Extensions angle: no line along it to judge; until 1.9.1 a KeyError, and check.py stopped)."""
    arrows = {n.d for n in group if n.d != 8}
    if len(arrows) > 1:
        return "awkward"
    if not arrows:
        return "dots"
    way = next(iter(arrows))
    if way not in DIR_VEC:
        return "unknown"
    vx, vy = DIR_VEC[way]
    cells = sorted({(n.x, n.y) for n in group})
    if len(cells) < len(group):
        return "scattered"                                  # (two on one spot: check.py's own problem)
    side = {x * -vy + y * vx for x, y in cells}             # (the same for cells on one line along the cut)
    if len(side) == 1:
        along = sorted(cells, key=lambda p: p[0] * vx + p[1] * vy)
        steps = [max(abs(q[0] - p[0]), abs(q[1] - p[1])) for p, q in zip(along, along[1:])]
        if steps == [1]:
            return "stack"
        if steps == [2]:
            return "window"
        if steps == [1, 1]:
            return "tower"
        return "along"
    if len({x * vx + y * vy for x, y in cells}) == 1:
        return "across"
    return "scattered"


def clutter(group) -> bool:
    """A dot beside an arrow in one hit (the wiki's visual clutter: make both arrows). At one moment:
    a slider's first dot a hair after its arrow (within STACK_S) trails it, as a slider should."""
    return any(n.d == 8 and m.d != 8 and abs(n.t - m.t) <= ONE_MOMENT_S for n in group for m in group)


def sliders(notes, bpm: float) -> list[list]:
    """Each hand's runs of moments a hair apart (at most 1/8 beat and 0.11 s), cut in one swing:
    sliders (an arrow, then dots trailing along the cut). Each run is a list of moments (lists of
    blocks)."""
    beat = 60.0 / bpm
    out = []
    for c in (0, 1):
        hand = sorted((n for n in notes if n.c == c), key=lambda n: n.t)
        moments, i = [], 0
        while i < len(hand):
            j = i + 1
            while j < len(hand) and hand[j].t - hand[i].t <= STACK_S:
                j += 1
            moments.append(hand[i:j])
            i = j
        run = moments[:1]
        for m in moments[1:]:
            dt = m[0].t - run[-1][0].t
            if dt <= 0.11 and dt <= beat / 8 + 1e-3:
                run.append(m)
                continue
            if len(run) >= 2:
                out.append(run)
            run = [m]
        if len(run) >= 2:
            out.append(run)
    return out


def slider_faults(run, bpm: float) -> list[str]:
    """What breaks the ranking criteria's slider rules in one slider: an arrow after a dot (a slider
    starts with its arrow, then dots), mixed spacing (one precision all along), a bend over 45
    degrees, or more than one bend."""
    out = []
    dot = False
    for m in run:
        if dot and any(n.d != 8 for n in m):
            out.append("an arrow after a dot")
            break
        dot = dot or any(n.d == 8 for n in m)
    gaps = [(q[0].t - p[0].t) * bpm / 60.0 for p, q in zip(run, run[1:])]
    if len(gaps) >= 2 and max(gaps) - min(gaps) > max(0.25 * min(gaps), 1 / 96):
        out.append("mixed spacing")
    pts = [(sum(n.x for n in m) / len(m), sum(n.y for n in m) / len(m)) for m in run]
    vecs = [(q[0] - p[0], q[1] - p[1]) for p, q in zip(pts, pts[1:]) if (q[0], q[1]) != (p[0], p[1])]
    bends = 0
    for u, v in zip(vecs, vecs[1:]):
        cos = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
        if ang > 45.5:
            out.append("a bend over 45 degrees")
            break
        if ang > 1:
            bends += 1
    if bends > 1:
        out.append("more than one bend")
    return out


def counts(notes) -> dict:
    """How many stacks, windows and towers (and other multi-note hits) a level has."""
    out: dict = {}
    for g in groups(notes):
        k = shape(g)
        out[k] = out.get(k, 0) + 1
    return out


# ---------------------------------------------------------------------------- generated levels

def _clash(r, b) -> bool:
    """Red block r and blue block b of one moment swinging into each other (check.py's rule: side by
    side, one swinging toward the other, or a handclap)."""
    return (r.y == b.y and b.x - r.x == 1 and (r.d in (3, 5, 7) or b.d in (2, 4, 6))) or \
        (r.d in (3, 5, 7) and b.d in (2, 4, 6) and abs(r.y - b.y) < 2)


def _shapes(n, kind: str, diff: str) -> list[list[tuple[int, int]]]:
    """The cells a hit of this kind adds to block n, along its cut: the bottom two rows first."""
    vx, vy = DIR_VEC[n.d]
    if kind == "stack":
        opts = [[(n.x + vx, n.y + vy)], [(n.x - vx, n.y - vy)]]
    elif vx:
        return []                                           # (windows and towers: one lane, cut down or up)
    elif kind == "window":
        opts = [[(n.x, n.y + 2 * vy)], [(n.x, n.y - 2 * vy)]]
    else:
        opts = [[(n.x, y) for y in range(3) if y != n.y]]
    low = diff in ("Normal", "Hard")
    out = []
    for cells in opts:
        every = cells + [(n.x, n.y)]
        if not all(0 <= x <= 3 and 0 <= y <= 2 for x, y in cells):
            continue
        if low and (any(y == 2 for _, y in every) or any(p in EYE_SPOTS for p in cells)):
            continue                                        # (official Normal and Hard stacks keep to the low rows)
        if vx and any(x > 1 if n.c == 0 else x < 2 for x, _ in every):
            continue                                        # (across the grid: each hand on its own side)
        out.append(cells)
    out.sort(key=lambda cells: max(y for _, y in cells + [(n.x, n.y)]))
    return out


class _Level:
    """What the checks of one level need, built once."""

    def __init__(self, lv, bpm: float, arcs: list, chains: list):
        import elements as E
        import placement as PL
        self.PL = PL
        self.diff = d = lv.difficulty
        self.notes = sorted(lv.notes, key=lambda n: n.t)
        self.times = [n.t for n in self.notes]
        self.beat = 60.0 / bpm
        # (an NJS of 0, left out, as the level's default: until 1.9.1 read as 10, the slow window)
        self.entry = mode_entry_window("Standard", lv.njs if lv.njs > 0.01 else default_njs(d))
        self.vision = PL.VISION_S[d]
        self.cross = PL.CROSS_S[d]
        self.total = len(self.notes)
        self.top = sum(n.y == 2 for n in self.notes)
        self.corner = sum(n.y == 2 and n.x in (0, 3) for n in self.notes)
        self.arcs, self.arc_ends = [], set()
        for s in arcs:
            hs, ts = E.arc_spots(s)
            head = E.cube_at(lv.notes, float(s.get("b", 0.0)), s.get("c", 0), spot=hs)
            tail = E.cube_at(lv.notes, float(s.get("tb", 0.0)), s.get("c", 0), spot=ts)
            if head is not None and tail is not None:
                self.arcs.append((head, tail))
                self.arc_ends |= {id(head), id(tail)}
        self.chain_heads, self.chain_cells = set(), []
        for ch in chains:
            head = E.cube_at(lv.notes, float(ch["b"]), ch["c"], spot=(ch["x"], ch["y"]))
            if head is None:
                continue
            self.chain_heads.add(id(head))
            vx, vy = DIR_VEC.get(ch["d"], (0, 0))
            k = max(abs(ch["tx"] - ch["x"]), abs(ch["ty"] - ch["y"]))
            self.chain_cells.append((head.t, {(ch["x"] + j * vx, ch["y"] + j * vy) for j in range(k + 1)}))

    def near(self, t: float, w: float = NEAR_S) -> list:
        i, j = bisect.bisect_left(self.times, t - w), bisect.bisect_right(self.times, t + w)
        return self.notes[i:j]

    def faults(self, ns) -> tuple[int, int, int, int]:
        """What check.py counts among these blocks: vision blocks, quick crossovers, blocked swings,
        two-hand hits swinging into each other."""
        by_t: dict = {}
        for n in ns:
            by_t.setdefault(round(n.t, 2), []).append(n)
        clash = sum(1 for g in by_t.values() for r in g if r.c == 0 for b in g if b.c == 1 and _clash(r, b))
        return (len(self.PL.vision_blocks(ns, self.vision)), len(self.PL.crossovers(ns, self.cross)),
                len(blocked_entry(ns, self.entry)), clash)

    def fits(self, n, cells: list, kind: str):
        """The new blocks of the hit, when they break none of the generated levels' rules; else None."""
        PL, d = self.PL, self.diff
        new = [Note(n.b, x, y, n.c, n.d, 0, n.t) for x, y in cells]
        tops = sum(m.y == 2 for m in new)
        if tops:
            cap = PL.TOP_CAP.get(d)
            corners = sum(m.y == 2 and m.x in (0, 3) for m in new)
            if cap is None or self.top + tops > cap * (self.total + len(new)) or \
                    (corners and self.corner + corners > PL.CORNER_CAP[d] * (self.total + len(new))):
                return None
        near = self.near(n.t)
        keep_free = set(cells)
        if kind == "window":
            keep_free.add((n.x, (n.y + cells[0][1]) // 2))  # (the window's open middle)
        w = max(self.vision, 0.3)
        if any(o is not n and abs(o.t - n.t) <= w and (o.x, o.y) in keep_free for o in near):
            return None
        for o in near:                                      # (the other hand's block at this moment)
            if o.c != n.c and abs(o.t - n.t) <= STACK_S:
                for m in new:
                    r, b = (m, o) if m.c == 0 else (o, m)
                    if r.x >= b.x or _clash(r, b):
                        return None
                    if m.y == 2 and o.y == 2 and opposite_cuts(m.d, o.d):
                        return None                     # (a torn pose: both hands in the top row cutting opposite ways)
        if any(x > y for x, y in zip(self.faults(near + new), self.faults(near))):
            return None
        import elements as E
        for head, tail in self.arcs:
            if head.t - 0.5 <= n.t <= tail.t + 0.5 and not E.arc_path_clear(head, tail, new):
                return None
        for t0, cc in self.chain_cells:
            if abs(t0 - n.t) <= 0.5 * self.beat and any((m.x, m.y) in cc for m in new):
                return None
        return new

    def add(self, new: list) -> None:
        for m in new:
            i = bisect.bisect_right(self.times, m.t)
            self.notes.insert(i, m)
            self.times.insert(i, m.t)
        self.total += len(new)
        self.top += sum(m.y == 2 for m in new)
        self.corner += sum(m.y == 2 and m.x in (0, 3) for m in new)


def add_multi_hits(lv, a, beats, bpm: float, arcs: list, chains: list) -> dict:
    """Stacks, windows and towers on a generated Standard level's hardest single-hand hits (see the
    module's notes), each only where it breaks none of the rules the level keeps (vision, crossovers,
    blocked swings, the hands' room, the top row's share, arcs' and chains' ways). Adds the blocks to
    lv.notes; returns how many of each it made. Run before bombs and walls (they keep off blocks)."""
    d = lv.difficulty
    if d not in STACKS_PER_MIN or lv.characteristic != "Standard" or len(lv.notes) < 20 or a is None:
        return {}
    import numpy as np
    import placement as PL
    L = _Level(lv, bpm, arcs, chains)
    ns = L.notes
    minutes = max((ns[-1].t - ns[0].t) / 60.0, 0.5)
    left = {"tower": int(round(TOWERS_PER_MIN.get(d, 0.0) * minutes)),
            "window": int(round(WINDOWS_PER_MIN.get(d, 0.0) * minutes)),
            "stack": int(round(STACKS_PER_MIN[d] * minutes))}
    room = max(ROOM_BEATS[d] * L.beat, ROOM_S[d])
    bt = np.asarray(beats, dtype=float) if beats is not None and len(beats) else np.arange(0.0, ns[-1].t + 1.0, L.beat)
    halves = (bt[:-1] + bt[1:]) / 2.0

    def on(t: float, grid) -> bool:
        if not len(grid):
            return False
        i = int(np.searchsorted(grid, t))
        return any(abs(grid[j] - t) <= ON_BEAT_S for j in (i - 1, i) if 0 <= j < len(grid))

    # each hand's moments (one block each, here: a generated level has no multi-note hits yet)
    hand = {c: [n for n in ns if n.c == c] for c in (0, 1)}
    idx = {id(n): i for c in (0, 1) for i, n in enumerate(hand[c])}
    hand_t = {c: [n.t for n in hand[c]] for c in (0, 1)}

    def other_at(n) -> bool:
        ts = hand_t[1 - n.c]
        i = bisect.bisect_left(ts, n.t - STACK_S)
        return i < len(ts) and abs(ts[i] - n.t) <= STACK_S

    # how hard the level's two-hand hits are: a single-hand hit at least that hard may get one (with
    # no two-hand hits, the hardest tenth of its hits)
    pairs = [n.t for n in hand[0] if other_at(n)]
    strengths = [a.strength(t) for t in pairs] or [a.strength(n.t) for n in ns]
    ref = float(np.median(strengths)) if pairs else float(np.percentile(strengths, 90))
    quarter = [a.loudness(t, t + 4.0) for t in np.arange(ns[0].t, ns[-1].t, 4.0)]
    med_loud = float(np.median(quarter)) if quarter else 0.0
    reset = PL.reset_window(d)

    cands = []
    for n in ns:
        if n.d == 8 or id(n) in L.arc_ends or id(n) in L.chain_heads:
            continue
        h, i = hand[n.c], idx[id(n)]
        prev = h[i - 1] if i else None
        nxt = h[i + 1] if i + 1 < len(h) else None
        if (prev is not None and n.t - prev.t < room) or (nxt is not None and nxt.t - n.t < room):
            continue
        if any(head.c == n.c and head.t < n.t < tail.t for head, tail in L.arcs):
            continue                                        # (no block of a colour under its own arc)
        whole = on(n.t, bt)
        if not whole and (d in ("Normal", "Hard") or not on(n.t, halves)):
            continue                                        # (official stacks: 80% on the beat, 15% on the half beat)
        s = a.strength(n.t)
        if s < ref:
            continue
        if d in ("Normal", "Hard") and prev is not None and n.t - prev.t < reset:
            # an unambiguous setup: the hand's cut before swings the other way (or the hand rested)
            if prev.d == 8 or prev.d not in DIR_VEC:
                continue
            (x0, y0), (x1, y1) = DIR_VEC[prev.d], DIR_VEC[n.d]
            if (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1)) > math.cos(math.radians(134)):
                continue
        with_other = other_at(n)
        if with_other and not WITH_OTHER.get(d):
            continue
        cands.append((s + (0.05 if whole else 0.0), n, with_other))
    cands.sort(key=lambda c: -c[0])

    made = {"stack": 0, "window": 0, "tower": 0}
    others = 0
    placed: list[float] = []
    towers: list[float] = []
    by_hand = [0, 0]
    plan_total = sum(left.values())

    def try_hit(n, with_other) -> bool:
        """The most intense hit n's sound gets that fits (a tower, a window, else a stack)."""
        nonlocal others
        if not any(left.values()) or any(abs(t - n.t) < GAP_S[d] for t in placed):
            return False
        pct = a.percentile(n.t)
        loud = a.loudness(n.t - 2.0, n.t + 2.0) / med_loud if med_loud > 0 else 1.0
        kinds = []
        if left["tower"] and pct >= TOWER_PCT and loud >= TOWER_LOUD and not any(abs(t - n.t) < TOWER_GAP_S for t in towers):
            kinds.append("tower")
        if left["window"] and pct >= WINDOW_PCT:
            kinds.append("window")
        if left["stack"] and (not with_other or others < WITH_OTHER.get(d, 0.0) * max(plan_total, 1)):
            kinds.append("stack")
        for kind in kinds:
            new = next((nw for nw in (L.fits(n, cells, kind) for cells in _shapes(n, kind, d)) if nw), None)
            if new is None:
                continue
            L.add(new)
            lv.notes.extend(new)
            made[kind] += 1
            left[kind] -= 1
            by_hand[n.c] += 1
            others += kind == "stack" and with_other
            placed.append(n.t)
            if kind == "tower":
                towers.append(n.t)
            return True
        return False
    # the hardest hits first; a hand already HAND_LEAD hits ahead of the other waits (the hands stay
    # even, as official levels keep their colours): the hits that waited are tried again, in order, each
    # once its hand is no longer that far ahead, round after round while one is made (until 1.9.1 all
    # of them in one second round with no lead kept: one hand could take every multi-note hit)
    waiting = []
    for _, n, with_other in cands:
        if by_hand[n.c] - by_hand[1 - n.c] >= HAND_LEAD:
            waiting.append((n, with_other))
            continue
        try_hit(n, with_other)
    while waiting:
        still = []
        for n, with_other in waiting:
            if by_hand[n.c] - by_hand[1 - n.c] >= HAND_LEAD:
                still.append((n, with_other))
            else:
                try_hit(n, with_other)
        if len(still) == len(waiting):
            break
        waiting = still
    if any(made.values()):
        lv.notes.sort(key=lambda n: (n.t, n.c, n.x, n.y))
    return {f"{k}s": v for k, v in made.items() if v}


# ---------------------------------------------------------------------------- v2: chains as sliders

def chains_as_sliders(lv, bpm: float) -> int:
    """The v2 format has no chains: write each of the level's chains as a slider instead (its head
    block, then a dot in each cell along its cut that the chain's slices reached, a hair apart, as
    maps made before chains existed did): at most SLIDER_LEN blocks in all (two on Normal and Hard).
    A dot goes only where nothing else is (blocks, bombs, walls) and where it adds nothing check.py
    counts (vision blocks, quick crossovers, blocked swings). Returns how many sliders it made."""
    chains = (getattr(lv, "raw", None) or {}).get("burstSliders") or []
    longest = SLIDER_LEN.get(lv.difficulty, 0)
    if not chains or longest < 2 or lv.characteristic != "Standard":
        return 0
    import elements as E
    # (the dots a hair apart, the snap human sliders use first, but further than STACK_S: else they would
    # be read as one moment with the arrow; at a fast tempo a coarser snap)
    step = next((f for f in (1 / 16, 1 / 24, 1 / 32, 1 / 48, 1 / 12, 1 / 8) if STACK_S < f * 60.0 / bpm <= SLIDER_GAP_S),
                1 / 48)
    L = _Level(lv, bpm, [], [])
    added, made = [], 0
    for ch in chains:
        head = E.cube_at(lv.notes, float(ch["b"]), ch["c"], spot=(ch["x"], ch["y"]))
        vx, vy = DIR_VEC.get(ch.get("d", 8), (0, 0))
        if head is None or not (vx or vy):
            continue
        k = max(abs(ch["tx"] - ch["x"]), abs(ch["ty"] - ch["y"]))
        before = len(added)
        for j in range(1, min(k, longest - 1) + 1):
            m = Note(round(head.b + j * step, 4), head.x + j * vx, head.y + j * vy, head.c, 8, 0,
                     head.t + j * step * 60.0 / bpm)
            if not (0 <= m.x <= 3 and 0 <= m.y <= 2) \
                    or any(o is not head and abs(o.t - m.t) <= 0.3 and (o.x, o.y) == (m.x, m.y) for o in lv.notes + added) \
                    or any(abs(b.t - m.t) <= 0.15 and max(abs(b.x - m.x), abs(b.y - m.y)) <= 1 for b in lv.bombs) \
                    or any((w.t - 0.05 <= m.t <= w.t_end + 0.05 and wall_covers(w, m.x, m.y)) or wall_hides(w, m)
                           or wall_keeps_out(w, m) for w in lv.walls):
                break
            near = L.near(m.t)
            if any(x > y for x, y in zip(L.faults(near + [m]), L.faults(near))):
                break
            L.add([m])
            added.append(m)
        made += len(added) > before
    if added:
        lv.notes = sorted(lv.notes + added, key=lambda n: (n.t, n.c, n.x, n.y))
    return made
