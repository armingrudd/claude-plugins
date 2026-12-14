"""Arcs, chains, bombs and walls for generated levels, placed the way official and human maps use them.

Which ones a song gets follows what the song is (song_character, measured on official maps):
  - arcs: in songs with singing or a held lead instrument (none in the EDM instrumentals). Flow
    arcs link a hand's cut to its next one while the voice sings on (1-2 beats), the voice's held
    notes, runs and pairs get theirs; on Expert and Expert+ the other hand may play under one;
  - chains: cut in one swing (the slices arrive with the head), on drum rolls, hard bass hits and
    flourishes, more in rock, hip-hop and dance songs;
  - walls: short side walls on the hardest hits, more in rock and EDM, hardly any in smooth songs;
  - bombs: a few, mostly in electronic songs, never where the sabers swing.

Rules that keep them fair:
  - an arc joins two cuts of the same hand that swing opposite ways, with nothing in its way;
  - a chain's hand has nothing else to do right after it, and its slices' cells are free;
  - a bomb sits on a beat with no note, away from the blocks, arcs and the sabers' paths;
  - walls only in lanes with no notes, bombs or arc paths while they pass and right after.
"""
from __future__ import annotations

import math

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np
import random

from bsmap import Bomb, Note, Wall, blocked_entry, stack_mates, swing_parity, wall_covers

# Upper limits for the looser arcs (a sound ringing on in the mix, no voice separated): elements only
# where they clearly fit (an arc needs a sound held from one hit to the next, a bomb a free beat).
ARCS_PER_MIN = {"Easy": 2, "Normal": 3, "Hard": 4, "Expert": 5, "ExpertPlus": 6}
# official maps: bombs rare below Expert, mostly in electronic songs (x song_character's "bombs")
BOMBS_PER_MIN = {"Easy": 0.0, "Normal": 0.3, "Hard": 1.0, "Expert": 2.0, "ExpertPlus": 2.5}
ARC_MIN_FIT = 0.5         # how clearly the music must hold a sound between the two hits
BOMB_CLEARANCE_S = {"Easy": 0.6, "Normal": 0.5, "Hard": 0.4, "Expert": 0.3, "ExpertPlus": 0.25}
ARC_LEN = {"Easy": 2.0, "Normal": 1.5, "Hard": 1.5, "Expert": 1.0, "ExpertPlus": 1.0}
VEC = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}


def _seg_dist(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    if dx == dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _held(a, t0: float, t1: float) -> float:
    """0..1: does the sound started at t0 keep ringing until t1, with nothing new struck in between?
    (a sung or played note held over the gap, which is what an arc should show)"""
    if t1 - t0 < 0.3:
        return 0.0
    head = a.loudness(t0, t0 + 0.12)
    if head <= 0.05:
        return 0.0
    i0, i1 = a.frame(t0 + 0.15), a.frame(t1 - 0.1)
    if i1 <= i0:
        return 0.0
    keeps = float(a.rms[i0:i1].min()) / head               # stays loud the whole way
    struck = float(a.flux[i0:i1].max())                     # no new hit in between
    if keeps < 0.6 or struck > 0.55:
        return 0.0
    return min(1.0, keeps) * (1.0 - struck)


TONAL_HELD = 0.62        # a held sung/bowed note keeps the melody-range spectrum this steady (audio.tonal)
ARC_MELODY_BOOST = 1.5   # a song made mostly of held notes gets up to (1 + this) times the arcs


def _melody_held(a, t0: float, t1: float) -> float:
    """0..1: a note sung or bowed (voice, violin) held from the hit at t0 to the one at t1: the
    melody range stays one steady tone over the whole gap, and the music is not quiet."""
    tonal = getattr(a, "tonal", None)
    if tonal is None or t1 - t0 < 0.35:
        return 0.0
    i0, i1 = a.frame(t0 + 0.1), a.frame(t1 - 0.05)
    if i1 - i0 < 3 or a.loudness(t0, t1) < 0.12:
        return 0.0
    seg = tonal[i0:i1]
    typical, low = float(np.median(seg)), float(np.percentile(seg, 20))
    if low < TONAL_HELD - 0.15:                             # the tone breaks off somewhere in the gap
        return 0.0
    return max(0.0, min(1.0, (typical - TONAL_HELD + 0.1) / 0.25))


def melody_share(a) -> float:
    """0..1: how much of the song (its louder part) is held melody: a ballad sung or played on
    strings is high, a drum-driven or rapped song low."""
    tonal = getattr(a, "tonal", None)
    if tonal is None:
        return 0.0
    w = max(1, int(0.5 / a.hop_s))
    held = np.convolve(tonal, np.ones(w) / w, mode="same")
    loud = a.rms > 0.2
    return float((held[loud] > TONAL_HELD).mean()) if loud.any() else 0.0


def arc_landing_cells(head: Note, tail: Note) -> set[tuple[int, int]]:
    """Cells next to the arc's landing block on the sides the swing arrives from: the side the
    line comes in from (towards the head) and the side the tail's cut enters from."""
    from bsmap import entry_cells
    cells = set(entry_cells(tail.x, tail.y, tail.d))
    sx = (head.x > tail.x) - (head.x < tail.x)
    sy = (head.y > tail.y) - (head.y < tail.y)
    if sx or sy:
        cells |= {(tail.x + sx, tail.y + sy), (tail.x + sx, tail.y), (tail.x, tail.y + sy)}
    cells.discard((tail.x, tail.y))
    return {(x, y) for x, y in cells if 0 <= x <= 3 and 0 <= y <= 2}


def arc_blocked(head: Note, tail: Note, notes: list[Note], window: float = 0.3) -> bool:
    """An arc curves out before it lands, so any block touching its landing block (or its start block)
    around that moment is in the way, on whatever side; plus the cells it arrives through."""
    cells = arc_landing_cells(head, tail)
    for n in notes:
        if n is head or n is tail:
            continue
        if abs(n.t - tail.t) <= window and (max(abs(n.x - tail.x), abs(n.y - tail.y)) <= 1 or (n.x, n.y) in cells):
            return True
        if abs(n.t - head.t) <= window and max(abs(n.x - head.x), abs(n.y - head.y)) <= 1:
            return True
    return False


def _clear_arc_way(head: Note, tail: Note, notes: list[Note], used: set, free_s: float = 0.3,
                   diff: str | None = None, keep=(), taken=None) -> bool:
    """While one saber follows a held note on an arc, the other keeps the beat; where its blocks
    are in the arc's way, they step a lane or two outward (to their own side, a spot free for
    free_s, and one the difficulty allows: no top row on Easy and Normal, nothing at eye height
    in the two middle lanes below Expert). True when that clears the way; otherwise nothing moves.
    Never a block in `used` (arc ends, chains' first blocks) nor one cut at one moment with another
    of its hand (a stack, a pair of dots: stepped alone it would break their shape); never onto a
    spot `taken(x, y, t)` says something else holds then (a chain's links); and no step that puts a
    block in the way of an arc already made (keep: their (head, tail) blocks; arc_path_clear), or
    the steps are taken back. Until 1.9.1 none of these was checked: a chain's first block stepped
    aside and left its chain behind, one block of a stack stepped alone, and an arc made before was
    crowded and went."""
    moved = []
    ok = True
    top = 1 if diff in ("Easy", "Normal") else 2
    from bsmap import STACK_S
    # (the arcs already made whose way a step here could reach, and whether it is clear now)
    near = [(h, t) for h, t in keep if h.t < tail.t + 0.3 and t.t > head.t - 0.2 and not (h is head and t is tail)]
    was = [arc_path_clear(h, t, notes) for h, t in near]
    for n in notes:
        if n.c == head.c or id(n) in used or not head.t + 0.05 < n.t < tail.t + 0.15:
            continue
        if arc_path_clear(head, tail, [n]):
            continue
        if any(o is not n and o.c == n.c and abs(o.t - n.t) <= STACK_S for o in notes):
            ok = False                                      # (a stack's block stays with its stack)
            break
        step = -1 if n.c == 0 else 1
        # (a lane or two outward; else a row up, there or a lane out: the first spot that clears the way
        # and keeps the arcs made before clear)
        for x, y in ((n.x + step, n.y), (n.x + 2 * step, n.y), (n.x, n.y + 1), (n.x + step, n.y + 1)):
            if not 0 <= x <= 3 or not 0 <= y <= min(top, 1 + (n.y >= 1)) \
                    or (x in (1, 2) and y == 1 and diff in ("Easy", "Normal", "Hard")) \
                    or any(o is not n and abs(o.t - n.t) <= free_s and (o.x, o.y) == (x, y) for o in notes) \
                    or (taken is not None and taken(x, y, n.t)):
                continue
            ox, oy = n.x, n.y
            n.x, n.y = x, y
            if arc_path_clear(head, tail, [n]) and all(arc_path_clear(h, t, notes) for (h, t), w in zip(near, was) if w):
                moved.append((n, ox, oy))
                break
            n.x, n.y = ox, oy
        else:
            ok = False
            break
    if ok and moved and arc_path_clear(head, tail, notes) \
            and all(arc_path_clear(h, t, notes) for (h, t), w in zip(near, was) if w):
        return True
    for n, x, y in reversed(moved):
        n.x, n.y = x, y
    return False


ARC_WAY_PAD_S = 0.1       # a block counts as on an arc's curve where the arc runs this long before or after it


def _curve(head: Note, tail: Note) -> list[tuple[float, float, float]]:
    """The curve of an arc from block head to block tail, in seconds (arc_path at 60 BPM, the blocks' times as
    beats: one beat a second)."""
    return arc_path({"b": head.t, "c": head.c, "x": head.x, "y": head.y, "d": head.d, "mu": 1,
                     "tb": tail.t, "tx": tail.x, "ty": tail.y, "tc": tail.d, "tmu": 1, "m": 0}, 60.0)


def arc_path_clear(head: Note, tail: Note, notes: list[Note]) -> bool:
    """Nothing in an arc's way: no block on its curve while it runs, where the arc is as the block
    comes (on_arc_path, ARC_WAY_PAD_S either side: the blade reaches a little ahead of the hand), and
    none touching its landing block, on the sides it arrives through, as it lands. (Blocks beside the
    curve are fine: while one saber follows the voice on an arc, the other keeps the beat there.)
    Until 1.9.1 a block next to any point of the curve counted, wherever the arc was as it came."""
    path = [_curve(head, tail)]
    for n in notes:
        if n is head or n is tail or (n.c != head.c and (abs(n.t - head.t) < 0.01 or abs(n.t - tail.t) < 0.01)):
            continue                                        # (the other saber's block of a double at either end)
        if stack_mates(n, head) or stack_mates(n, tail):
            continue                                        # (a stack at an end: the same swing cuts it)
        if head.t + 0.1 < n.t < tail.t - 0.1 and on_arc_path(path, n.t, n.x, n.y, near=0.9, pad_s=ARC_WAY_PAD_S):
            return False
        if abs(n.t - tail.t) <= 0.15 and max(abs(n.x - tail.x), abs(n.y - tail.y)) <= 1 and (n.x, n.y) in arc_landing_cells(head, tail):
            return False
    return True


def chain_cells(ch: dict) -> tuple[set, set]:
    """A chain's (v3 dict: make_chains) cells: (its first block's and the ones its slices reach along its cut,
    as make_chains keeps them free; the slices' alone)."""
    vx, vy = VEC.get(ch.get("d", 8), (0, 0))
    k = max(abs(ch["tx"] - ch["x"]), abs(ch["ty"] - ch["y"]))
    links = {(ch["x"] + j * vx, ch["y"] + j * vy) for j in range(1, k + 1)}
    return links | {(ch["x"], ch["y"])}, links


def chains_at(notes: list[Note], chains: list[dict], sec_of=None) -> list[tuple[float, int, set, set]]:
    """(time s, colour, every cell, the slices' cells: chain_cells) of each chain, timed by its first block
    (sec_of(beat) where that is not found)."""
    out = []
    for ch in chains or []:
        head = cube_at(notes, float(ch["b"]), ch["c"], spot=(ch["x"], ch["y"]))
        t = head.t if head is not None else sec_of(float(ch["b"])) if sec_of is not None else None
        if t is not None:
            out.append((t, ch["c"], *chain_cells(ch)))
    return out


def over_chain(head: Note, tail: Note, spots: list) -> bool:
    """Does the arc from block head to block tail run over a chain of the other hand (spots: chains_at):
    one of its slices on the arc's curve where the arc runs as the chain is cut (on_arc_path, as a
    block)? Until 1.9.1 nothing judged a chain's slices against an arc."""
    path = None
    for t, c, _, links in spots:
        if c == head.c or not head.t - ARC_WAY_PAD_S <= t <= tail.t + ARC_WAY_PAD_S:
            continue
        path = path or [_curve(head, tail)]
        if any(on_arc_path(path, t, x, y, near=0.9, pad_s=ARC_WAY_PAD_S) for x, y in links):
            return True
    return False


def cube_at(notes: list[Note], b: float, c: int, tol: float = 0.002, spot: tuple | None = None) -> Note | None:
    """The block of colour c at beat b (an arc's end, written rounded to 4 decimals: a hair off); with
    `spot` (x, y), the one there when the moment has more than one (a stack, a pair of dots)."""
    near = [n for n in notes if n.c == c and abs(n.b - b) < tol]
    if spot is not None and len(near) > 1:
        near = [n for n in near if (n.x, n.y) == tuple(spot)] or near
    return min(near, key=lambda n: abs(n.b - b)) if near else None


def arc_spots(s: dict, nd: list | None = None) -> tuple[tuple, tuple]:
    """An arc's head and tail spots (x, y) on the grid: a v3 slider's x/y and tx/ty, a v4 arc's
    rows in the level's colorNotesData (nd)."""
    if "hi" in s and nd is not None:
        from bsmap import _row
        h, t = _row(nd, s.get("hi", 0)), _row(nd, s.get("ti", 0))
        return (h.get("x", 0), h.get("y", 0)), (t.get("x", 0), t.get("y", 0))
    return (s.get("x", 0), s.get("y", 0)), (s.get("tx", 0), s.get("ty", 0))


def blocked_arcs(notes: list[Note], raw: dict | None) -> list[tuple[int, Note, Note]]:
    """The arcs of a level file (any version) with a block in their way (arc_path_clear: on the curve
    while it runs, or crowding where it lands), as check.py, the preview and fix_arcs judge them:
    (the arc's place in the file's list of arcs, its head block, its tail block) for each. The blocks at
    the ends of arcs never count as in another arc's way (a chain of arcs, each landing where the next
    starts; the two hands' arcs over one sung line). An arc whose blocks are not found is not judged."""
    from bsmap import arc_end_spots
    spots = arc_end_spots(raw) if raw else []
    linked = {(round(b, 3), c) for hb, c, tb, _, _ in spots for b in (hb, tb)}
    out = []
    for i, (hb, c, tb, hs, ts) in enumerate(spots):
        head, tail = cube_at(notes, hb, c, spot=hs), cube_at(notes, tb, c, spot=ts)
        if head is None or tail is None:
            continue
        others = [n for n in notes if n is head or n is tail or (round(n.b, 3), n.c) not in linked]
        if not arc_path_clear(head, tail, others):
            out.append((i, head, tail))
    return out


def crowded_arcs(notes: list[Note], arcs: list[dict]) -> list[dict]:
    """The arcs with a block in their way (arc_path_clear: on the curve while it runs, or crowding
    where it lands; the preview marks them). Matched to their head and tail blocks by beat and
    colour; an arc whose blocks are not found is not judged here."""
    out = []
    for s in arcs:
        hs, ts = arc_spots(s)
        head = cube_at(notes, float(s.get("b", 0.0)), s.get("c", 0), spot=hs)
        tail = cube_at(notes, float(s.get("tb", 0.0)), s.get("c", 0), spot=ts)
        if head is not None and tail is not None and not arc_path_clear(head, tail, notes):
            out.append(s)
    return out


BURST_LINK_S = 0.55       # an arc this short sharing a block with another of its hand: an arced burst's link (audit.py)
TAIL_STOP_EARLY_S = 0.35  # a sung ending's arc lands no sooner than this before the singing stops (audit.py's limit)
HELD_END_EARLY_S = 0.15   # a held note's arc lands no sooner than this before the note ends (audit.ARC_END_EARLY_S)


def tail_window(sp: dict) -> tuple[float, float]:
    """Where a sung ending's arc, or a held hook word's (a followed span with "tail"), may land: near the hit planned
    for it (t1: from 0.32 s before, a hook word's from 0.32 s before where it is sung to, "sung", to 0.42 s after) and,
    for an ending, no sooner than TAIL_STOP_EARLY_S before the singing stops ("stop") nor later than ARC_TAIL_SLACK_S
    after it, as the audit takes it. Until 1.9.0 only near the hit: one planned 0.2 s before the singing stopped let
    the arc land half a second early, and the audit listed it (a second arc was then added beside it)."""
    t1 = float(sp["t1"])
    lo, hi = max(t1, float(sp.get("sung") or t1)) - 0.32, t1 + 0.42
    if sp.get("stop") is not None:
        lo, hi = max(lo, float(sp["stop"]) - TAIL_STOP_EARLY_S), min(hi, max(t1, float(sp["stop"]) + ARC_TAIL_SLACK_S))
    return lo, hi


def landing_window(sp: dict) -> tuple[float, float]:
    """Where a voice span's arc (a followed span of kind "arc") may land, as audit.py takes it: a sung ending's or a
    held hook word's in tail_window; a held note's from HELD_END_EARLY_S before the note ends (t1: where the build
    has it end, cut at the start of another arc it is sung on into or at a dance's count) to ARC_TAIL_SLACK_S after
    it; a lead instrument's phrase by ARC_TAIL_SLACK_S after its end. Until 1.9.0 a held note's arc took the hand's
    next block however early (a bar played again could bring one 0.22 s before the note ended), and the audit
    listed it."""
    t1 = float(sp["t1"])
    if sp.get("tail"):
        return tail_window(sp)
    if sp.get("lead"):
        return float("-inf"), t1 + ARC_TAIL_SLACK_S
    return t1 - HELD_END_EARLY_S, t1 + ARC_TAIL_SLACK_S


NEXT_SUNG_S = 0.15        # an arc over a voice span lands at most this long after the next syllable the voice attacks


def next_sung(sp: dict, a=None) -> float | None:
    """When the voice attacks its next syllable after a voice span of kind "arc" (a lead instrument's phrase: when
    the lead plays its next note): from the song's analysis `a` (its separated voice, its lead), else the span's own
    "next" when it carries one; None when neither tells."""
    if a is None:
        return sp.get("next")
    if sp.get("lead"):
        ld = getattr(a, "lead", None)
        return ld.next_start(sp["t1"] - 0.05) if ld is not None else None
    va = getattr(getattr(getattr(a, "voice", None), "a", None), "onsets", None)
    nxt = [float(u) for u in (va if va is not None else []) if u >= sp["t1"] - 0.05]
    return min(nxt) if nxt else None


def span_lands(sp: dict, t0: float, t1: float, a=None) -> bool:
    """Whether an arc over a voice span of kind "arc" (sp: a held note, a hook word, a sung ending, a lead's
    phrase), from its first block at t0, lands on a block at t1 by make_arcs' timing: 0.4-2.8 s after it
    starts (a sung ending's or a hook word's 0.2-5 s), in landing_window(sp), and not on over the next words:
    by NEXT_SUNG_S after the next syllable the voice attacks (a lead's phrase: its next note; next_sung). One
    rule for make_arcs, choreo.arc_lands and the One Saber build (until 1.9.1 each kept its own, and the other
    two left out the next syllable)."""
    short, long_ = (0.2, 5.0) if sp.get("tail") else (0.4, 2.8)
    lo, hi = landing_window(sp)
    if not short <= t1 - t0 <= long_ or not lo <= t1 <= hi:
        return False
    nx = next_sung(sp, a)
    return nx is None or t1 <= nx + NEXT_SUNG_S


def run_orphans(notes: list[Note], arcs: list[dict], gone: set) -> set:
    """The ids of arced bursts' links left alone once the links beside them go (gone: those arcs' ids, a block in
    their way: crowded_arcs). A link (an arc at most BURST_LINK_S long, timed by its blocks) that shares a block with
    a gone arc of its hand and with none of its hand left reads as a stray arc on its own: it goes too, its blocks
    staying. Until 1.9.0 it stayed, and the audit took it for a hook word's arc landing far short."""
    def ends(s):
        c = int(s.get("c", 0))
        return {(round(float(s.get("b", 0.0)), 3), c), (round(float(s.get("tb", 0.0)), 3), c)}
    out = set()
    for s in arcs:
        if id(s) in gone:
            continue
        hs, ts = arc_spots(s)
        head = cube_at(notes, float(s.get("b", 0.0)), s.get("c", 0), spot=hs)
        tail = cube_at(notes, float(s.get("tb", 0.0)), s.get("c", 0), spot=ts)
        if head is None or tail is None or tail.t - head.t > BURST_LINK_S:
            continue
        nb = [o for o in arcs if o is not s and int(o.get("c", 0)) == int(s.get("c", 0)) and ends(o) & ends(s)]
        if nb and all(id(o) in gone for o in nb):
            out.add(id(s))
    return out


def arc_path(arc: dict, bpm: float, steps: int = 16) -> list[tuple[float, float, float]]:
    """Where an arc runs: (seconds, x, y) along its curve, which leaves the head block in its cut
    direction and comes into the tail block against the tail's cut direction."""
    k = 60.0 / bpm
    t0, t1 = arc["b"] * k, arc["tb"] * k
    p0 = (arc["x"], arc["y"])
    p3 = (arc["tx"], arc["ty"])
    v0 = VEC.get(arc["d"], (0, 0))
    v3 = VEC.get(arc.get("tc", 8), (0, 0))
    p1 = (p0[0] + 1.5 * v0[0], p0[1] + 1.5 * v0[1])
    p2 = (p3[0] - 1.5 * v3[0], p3[1] - 1.5 * v3[1])
    out = []
    for i in range(steps + 1):
        u = i / steps
        w = ((1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3)
        x = sum(wi * pi[0] for wi, pi in zip(w, (p0, p1, p2, p3)))
        y = sum(wi * pi[1] for wi, pi in zip(w, (p0, p1, p2, p3)))
        out.append((t0 + u * (t1 - t0), max(-0.5, min(3.5, x)), max(-0.5, min(2.5, y))))
    return out


def arc_point(path: list, t: float) -> tuple[float, float]:
    """Where an arc (its path: arc_path) is at moment t, in the path's own time: between the two points of
    its curve around t; its first point before it starts, its last after it lands."""
    if t <= path[0][0]:
        return path[0][1], path[0][2]
    for (ta, xa, ya), (tb, xb, yb) in zip(path, path[1:]):
        if t <= tb:
            f = (t - ta) / (tb - ta) if tb > ta else 1.0
            return xa + f * (xb - xa), ya + f * (yb - ya)
    return path[-1][1], path[-1][2]


def on_arc_path(paths: list, t: float, x: float, y: float, near: float = 1.1, pad_s: float = 0.15) -> bool:
    """Is (x, y) at moment t on or next to one of the arcs (see arc_path) where that arc runs at that
    moment: within `near` of its curve from pad_s before t to pad_s after (the saber following it is
    there then; a block or bomb next to a part of the curve the arc reaches at another moment is not in
    its way). t and pad_s in the paths' own time (seconds, or beats for paths made at 60 BPM). Until
    1.9.1 any point of the curve counted while the arc ran: a block or bomb by its far end as it began
    was in its way (arcs refused, blocks stepped aside for nothing, marks in the preview and
    fix_cubes.py)."""
    for path in paths:
        t0, t1 = path[0][0], path[-1][0]
        if not t0 - pad_s <= t <= t1 + pad_s:
            continue
        lo, hi = max(t0, t - pad_s), min(t1, t + pad_s)
        pts = [arc_point(path, lo)] + [(px, py) for pt, px, py in path if lo < pt < hi] + [arc_point(path, hi)]
        if any(_seg_dist(x, y, ax, ay, bx, by) < near for (ax, ay), (bx, by) in zip(pts, pts[1:])):
            return True
    return False


def arc_cells(x: float, y: float) -> set[tuple[int, int]]:
    """The grid cells (lane, row) a point of an arc's curve (arc_path) or of a chain's links is in: the
    lane and row whose width holds it, both where it lies on the line between two (the curve's clipped
    edge, 3.5, is lane 3's). Until 1.9.1 the walls rounded it half to even: 3.5 went to a lane 4 off the
    grid (a wall in lane 3 stood over an arc swinging out past it) and 2.5 to lane 2 alone."""
    lanes = {min(3, max(0, math.floor(x + 0.5))), min(3, max(0, math.ceil(x - 0.5)))}
    rows = {min(2, max(0, math.floor(y + 0.5))), min(2, max(0, math.ceil(y - 0.5)))}
    return {(lx, ly) for lx in lanes for ly in rows}


def _sung(a, t: float) -> float:
    """A sung or played melody note starting near t (audio.sing), 0..1."""
    sing = getattr(a, "sing", None)
    if sing is None:
        return 0.0
    return float(sing[a.frame(t - 0.035):a.frame(t + 0.035) + 1].max())


def make_arcs(notes: list[Note], a, bpm: float, diff: str, rng: random.Random, spans: list | None = None) -> list[dict]:
    """Arcs where a sound is held from one hit of a hand to its next: a note held over
    the gap (the mix keeps ringing), or a sung or bowed note held in the melody (a voice, a
    violin). Songs made mostly of held melody get a few more; never a lot."""
    dur_min = (notes[-1].t - notes[0].t) / 60 if len(notes) > 1 else 1
    share = melody_share(a)
    want = int(round(ARCS_PER_MIN[diff] * dur_min * (1.0 + ARC_MELODY_BOOST * min(1.0, share / 0.4))))
    beat = 60.0 / bpm
    cands = []
    for c in (0, 1):
        hand = [n for n in notes if n.c == c]
        for x, y in zip(hand, hand[1:]):
            dt = y.t - x.t
            if not (max(0.45, 0.9 * beat) <= dt <= 2.4) or x.d == 8 or y.d == 8:
                continue
            # with the voice separated and the lyrics known, the arcs follow the voice only: these
            # looser ones (a sound ringing on in the mix) land between lines over silence
            if getattr(a, "voice", None) is not None and getattr(a, "lyrics", None):
                continue
            # the other hand mostly resting in between (an arc over a stream of hits reads as noise)
            if sum(1 for n in notes if n.c != c and x.t < n.t < y.t) > (1 if dt > 1.0 else 0):
                continue
            # never a block next to where the arc lands, on the side it arrives from
            if arc_blocked(x, y, notes) or not arc_path_clear(x, y, notes):
                continue
            held = max(_held(a, x.t, y.t), _melody_held(a, x.t, y.t))
            # best where the voice or the melody starts the held note right on the arc's first block
            score = held + 0.25 * _sung(a, x.t) + 0.2 * math.exp(-abs(dt / beat - ARC_LEN[diff]))
            cands.append((score, x, y))
    cands.sort(key=lambda z: -z[0])
    arcs, used = [], set()
    made: list = []                                         # ((head, tail) blocks of the arcs made: a block
    #                                                         stepped aside for a later one keeps out of their way)
    # first the voice's arc runs: each syllable's block linked to the next one of that hand
    heads: set = set()
    # a word sung twice in a row (a pair of doubles): each saber's block on the first word linked
    # to its block on the second
    for sp in spans or []:
        if sp["kind"] != "pairarc":
            continue
        links = []
        for c in (0, 1):
            x = next((n for n in notes if n.c == c and abs(n.t - sp["t0"]) < 0.02 and n.d != 8), None)
            y = next((n for n in notes if n.c == c and abs(n.t - sp["t1"]) < 0.02 and n.d != 8), None)
            if x is None or y is None or id(x) in heads or not arc_path_clear(x, y, notes):
                break
            links.append((x, y))
        if len(links) < 2:
            continue                                        # (both sabers or neither: one saber's short link alone,
        for x, y in links:                                  # where a double became one hand's hit, reads as a stray)
            heads.add(id(x))
            used.add(id(x))
            used.add(id(y))
            made.append((x, y))
            arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                         "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    for sp in spans or []:
        if sp["kind"] != "arcrun":
            continue
        # every block of that hand from the burst's first syllable to its last (however each was
        # placed: a syllable's block is one, also where the hand was set up for a big hit there)
        cubes = sorted((n for n in notes if n.c == sp["c"] and sp["t0"] - 0.02 <= n.t <= sp["t1"] + 0.02 and n.d != 8),
                       key=lambda n: n.t)
        if len(cubes) < 3:
            continue                                        # (two blocks are no burst: one arc between them reads as a stray)
        free_s = {"Easy": 0.6, "Normal": 0.5, "Hard": 0.45, "Expert": 0.3, "ExpertPlus": 0.25}.get(diff, 0.3)
        mine = {id(n) for n in cubes}
        links = list(zip(cubes, cubes[1:]))
        sung = [True] * len(links)
        if getattr(a, "voice", None) is not None:
            # (no link the voice does not sing through, by the audit's rule for every arc, audit.ARC_SUNG: a burst
            # copied onto a moment the voice does not sing would get one over silence; nor one that would be left
            # with no link beside it, a stray arc on its own, as run_orphans takes one; until 1.9.1 every link was
            # made)
            import audit as AU
            sung = [AU.sung_share(a.voice, x.t, y.t) >= AU.ARC_SUNG for x, y in links]
            sung = [ok and ((i > 0 and sung[i - 1]) or (i + 1 < len(sung) and sung[i + 1])) for i, ok in enumerate(sung)]
        for (x, y), ok in zip(links, sung):
            others = [n for n in notes if id(n) not in mine or n is x or n is y]    # (its own blocks never block it)
            if not ok or id(x) in heads \
                    or (not arc_path_clear(x, y, others) and not _clear_arc_way(x, y, others, used, free_s, diff, keep=made)):
                continue
            heads.add(id(x))                                # one arc's last block starts the next one
            used.add(id(x))
            used.add(id(y))
            made.append((x, y))
            arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                         "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    # then the voice's held notes: the saber that hit where the note starts follows it to its
    # next block, which comes as the note ends (placement gives that hand the hit there); with no
    # block of that hand by then, no arc (an arc running on over silence, or ending in the air
    # with no block, reads wrong). A dot there takes the arc too, the arc coming into it the other
    # way from its start, as the hand's flow goes on (the wiki's ranking rules: on a dot an arc
    # follows the parity)
    for sp in spans or []:
        if sp["kind"] != "arc":
            continue
        x = next((n for n in notes if n.c == sp["c"] and abs(n.t - sp["t0"]) < 0.02 and n.d != 8), None)
        if x is None or id(x) in heads:
            continue
        y = next((n for n in sorted(notes, key=lambda n: n.t) if n.c == x.c and n.t > x.t + 0.05), None)
        # (a chain's last syllable or a hook word: a short last link is fine, landing near the end; a
        # sung ending is followed to where it stops) ... and not on over the next words: it lands by
        # the next syllable the voice attacks (a lead instrument's phrase: by its next note): span_lands
        if y is None or not span_lands(sp, x.t, y.t, a):
            continue
        tc, dot = (REVERSE[x.d], y.d) if y.d == 8 else (y.d, None)
        y.d = tc                                            # (its way judged as the arc comes in)
        try:
            clear = arc_path_clear(x, y, notes) or _clear_arc_way(x, y, notes, used, {"Easy": 0.6, "Normal": 0.5, "Hard": 0.45, "Expert": 0.3, "ExpertPlus": 0.25}.get(diff, 0.3), diff, keep=made)
        finally:
            if dot is not None:
                y.d = dot
        if not clear:
            continue
        heads.add(id(x))
        used.add(id(x))
        used.add(id(y))
        made.append((x, y))
        arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                     "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": tc, "tmu": 1, "m": 0})
    for score, x, y in cands:
        if len(arcs) >= want or score < ARC_MIN_FIT:
            break
        if id(x) in used or id(y) in used:   # one arc starts or ends on a note at most
            continue
        if arc_blocked(x, y, notes) or not arc_path_clear(x, y, notes):
            continue                         # (judged again: a block stepped aside for a voice arc above may
        #                                      be in its way now; until 1.9.1 only as the blocks were at first)
        used.add(id(x))
        used.add(id(y))
        arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                     "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    turn_arc_heads(notes, arcs)
    arcs.sort(key=lambda s: s["b"])
    return arcs


# ---------------------------------------------------------------------------
# which elements suit the song (measured on official maps: elements follow what the song is)
# ---------------------------------------------------------------------------
CHAR_CHAINS = {"hiphop": 1.0, "rock": 1.0, "four_on_floor": 0.8, "pop": 0.7, "ballad": 0.3}
CHAR_WALLS = {"rock": 1.3, "four_on_floor": 1.2, "hiphop": 1.0, "pop": 0.8, "ballad": 0.3}
CHAR_BOMBS = {"four_on_floor": 1.5, "hiphop": 0.8, "pop": 0.6, "rock": 0.5, "ballad": 0.2}
SUNG_LOUD = 0.1          # the separated voice sings where it is at least this share of its loud level (-20 dB)
HELD_TONAL = 0.55        # the other instruments hold a tone where their held-tone measure is this high ...
HELD_LOUD = 0.18         # ... and they are at least this share of their loud level


def _voice_level(a):
    """(the separated voice's loudness per frame, its loud level), cached on the song's audio."""
    v = getattr(a, "voice", None)
    if v is None:
        return None, 1.0
    got = getattr(a, "_voice_loud", None)
    if got is None:
        got = a._voice_loud = float(np.percentile(v.a.rms, 90)) or 1.0
    return v.a.rms, got


def voice_on(a, t0: float, t1: float) -> float:
    """0..1: how much of t0..t1 the separated voice sings through (none without it)."""
    rms, loud = _voice_level(a)
    if rms is None:
        return 0.0
    v = a.voice.a
    i0, i1 = v.frame(t0), v.frame(t1)
    if i1 <= i0:
        return 0.0
    return float((rms[i0:i1] >= SUNG_LOUD * loud).mean())


def part_held(a, t0: float, t1: float) -> float:
    """0..1: how much of t0..t1 the other instruments hold a tone (a bowed violin, a synth or organ
    lead, a sax): from the separated part (vocals.parts) when there is one, else from the mix."""
    p = (getattr(a, "parts", None) or {}).get("other")
    if p is None:
        return _melody_held(a, t0, t1)
    i0, i1 = p.frame(t0 + 0.05), p.frame(t1 - 0.05)
    if i1 - i0 < 3:
        return 0.0
    loud = getattr(p, "_loud", None)
    if loud is None:
        loud = p._loud = float(np.percentile(p.level, 90)) or 1.0
    on = (p.level[i0:i1] >= HELD_LOUD * loud) & (p.tonal[i0:i1] >= HELD_TONAL)
    return float(on.mean())


def song_character(a, profile: dict | None = None) -> dict:
    """Which elements suit the song, from what it is. Official maps put arcs in the songs with
    singing or a held lead instrument (none in the EDM instrumentals), chains on the bass hits and
    flourishes of rock, hip-hop and dance songs, walls on the hardest hits of rock and EDM (hardly
    any in smooth songs), bombs mostly in electronic songs. Returns the song's sung share, held-lead
    share and a factor for each element (1 = the usual)."""
    fam = (profile or {}).get("family", "pop")
    loud = a.rms > 0.2
    sung = None
    rms, vl = _voice_level(a)
    if rms is not None and loud.any():
        n = min(len(rms), len(loud))
        sung = float((rms[:n] >= SUNG_LOUD * vl)[loud[:n]].mean()) if loud[:n].any() else 0.0
    p = (getattr(a, "parts", None) or {}).get("other")
    if p is not None and loud.any():
        n = min(len(p.level), len(loud))
        lv = float(np.percentile(p.level, 90)) or 1.0
        held = float(((p.level[:n] >= HELD_LOUD * lv) & (p.tonal[:n] >= HELD_TONAL))[loud[:n]].mean())
    else:
        held = melody_share(a)
    melodic = max(sung or 0.0, held)
    return {"family": fam, "sung": None if sung is None else round(sung, 2), "held_lead": round(held, 2),
            "arcs": round(min(1.0, max(0.0, (melodic - 0.12) / 0.38)), 2),
            "chains": CHAR_CHAINS.get(fam, 0.7), "walls": CHAR_WALLS.get(fam, 0.8),
            "bombs": round(CHAR_BOMBS.get(fam, 0.6) * (1.3 if sung is not None and sung < 0.1 else 1.0), 2)}


def flow_fit(a, t0: float, t1: float) -> float:
    """0..1: how well a flow arc from t0 to t1 fits the music: inside a sung line, how much of it the
    voice sings through; outside the lines (or with no voice), how much of it a lead instrument holds
    its note; with no lyrics, the better of the two. (connector_arcs builds on it, audit.py judges by it.)"""
    lines = [(l0 - 0.3, (l1 or l0 + 4.0) + 0.3) for l0, _, l1 in (getattr(a, "lyrics", None) or [])]
    ld = getattr(a, "lead", None)
    lead = ld.on(t0, t1) if ld is not None else 0.0         # (a lead instrument's line where nobody sings: lead.py)
    if lines:
        inside = any(l0 <= t0 and t1 <= l1 for l0, l1 in lines)
        return voice_on(a, t0, t1) if inside and getattr(a, "voice", None) is not None else max(part_held(a, t0, t1), lead)
    return max(voice_on(a, t0, t1), part_held(a, t0, t1), lead)


ARCS_SUNG = {"Easy": 5, "Normal": 8, "Hard": 10, "Expert": 12, "ExpertPlus": 13}   # per minute, a song sung all through
CONNECT_OTHER_HAND = {"Easy": 0, "Normal": 0, "Hard": 1, "Expert": 3, "ExpertPlus": 4}
CONNECT_FIT = 0.7         # the voice sings (or a lead holds) through at least this much of the gap
CONNECT_RUN_MAX = 4       # at most this many arcs one after another on one hand (bowing)
LEAD_CONNECT = {"Easy": 3, "Normal": 5, "Hard": 8, "Expert": 10, "ExpertPlus": 12}   # a minute a lead instrument plays


def connector_arcs(notes: list[Note], arcs: list[dict], a, bpm: float, diff: str, rng: random.Random,
                   character: dict | None = None, chains: list | None = None) -> list[dict]:
    """Arcs linking a hand's cut to its next one while the voice sings on (or a lead instrument
    holds its note) between them: the flow arcs of official maps (1-2 beats long, from a cut to that
    hand's following cut, over legato singing or a bowed or held lead). On Expert and Expert+ the
    other hand may keep playing under one (a one-hand arc); arcs may follow one another on one
    hand (the bow going back and forth). How many follows the song (song_character's "arcs"):
    a song sung all through gets ARCS_SUNG per minute, counting the arcs it has; an instrumental
    without a held lead none. Returns the new arcs (`arcs` is not changed).
    A chain's first block (chains: make_chains' dicts) starts and ends no arc and never steps aside,
    nothing steps onto a chain's cells, and no arc runs over a chain of the other hand (over_chain).
    Whether an arc's way is clear is judged as the blocks stand when it is picked, and the other
    hand's blocks step aside only where every arc made before stays clear. Until 1.9.1 a chain's
    first block could step away from its chain (the caller dropped the arcs ending on one only after
    the steps), and the way was judged as the blocks stood before any stepped aside for an arc
    picked earlier."""
    fac = (character or {}).get("arcs", 0.0)
    if fac <= 0 or len(notes) < 4:
        return []
    dur_min = (notes[-1].t - notes[0].t) / 60
    # (a lead instrument's phrases where nobody sings, lead.py: arcs along them too, as official
    # violin maps chain them block to block; LEAD_CONNECT a minute the lead plays)
    ld = getattr(a, "lead", None)
    want = int(round(ARCS_SUNG[diff] * fac * dur_min + (LEAD_CONNECT[diff] * ld.minutes if ld is not None else 0.0))) - len(arcs)
    if want <= 0:
        return []
    beat = 60.0 / bpm
    heads = {(round(s["b"], 3), s["c"]) for s in arcs}
    tails = {(round(s["tb"], 3), s["c"]) for s in arcs}
    others_max = CONNECT_OTHER_HAND[diff]
    spots = chains_at(notes, chains)                        # (the chains: time, colour, cells, slices' cells)
    chained = {id(n) for ch in chains or [] for n in notes if n.c == ch["c"] and abs(n.b - float(ch["b"])) < 0.002}

    def on_chain(x: int, y: int, t: float) -> bool:
        """A cell a chain keeps free around its moment (make_chains: its first block's and its slices', half a beat)."""
        return any(abs(t - tc) < 0.5 * beat and (x, y) in cells for tc, _, cells, _ in spots)
    cands = []
    for c in (0, 1):
        hand = sorted((n for n in notes if n.c == c), key=lambda n: n.t)
        for x, y in zip(hand, hand[1:]):
            dt = y.t - x.t
            if not max(0.4, 0.75 * beat) <= dt <= min(2.4, 2.25 * beat) or x.d == 8 or y.d == 8:
                continue
            if swing_parity(c, x.d) == swing_parity(c, y.d):
                continue                                    # (an arc between two cuts the same way: a flow break)
            if (round(x.b, 3), c) in heads or (round(y.b, 3), c) in tails or id(x) in chained or id(y) in chained:
                continue
            if sum(1 for n in notes if n.c != c and x.t + 0.05 < n.t < y.t - 0.05) > others_max:
                continue
            if over_chain(x, y, spots):
                continue
            fit = flow_fit(a, x.t, y.t)
            if fit < CONNECT_FIT:
                continue
            clear = not arc_blocked(x, y, notes) and arc_path_clear(x, y, notes)
            # (over a lead instrument's phrase, as on the voice's held notes: the other hand's blocks
            # in the way may step outward, _clear_arc_way, when the arc is picked)
            stepping = ld is not None and ld.on(x.t, y.t) >= 0.5
            if not clear and not stepping:
                continue
            score = fit + 0.25 * math.exp(-abs(dt / beat - 1.5)) + 0.25 * _sung(a, x.t) + 0.05 * rng.random()
            cands.append((score, x, y, stepping))
    cands.sort(key=lambda z: -z[0])
    ends = heads | tails
    used = {id(n) for n in notes if (round(n.b, 3), n.c) in ends} | chained    # (arc ends and chains stay where they are)
    # (the arcs made before, by their blocks: a block stepped aside for a new arc keeps out of their way)
    made = [(h, t) for s in arcs
            for h, t in [(cube_at(notes, float(s["b"]), s["c"], spot=(s["x"], s["y"])),
                          cube_at(notes, float(s["tb"]), s["c"], spot=(s["tx"], s["ty"])))]
            if h is not None and t is not None]
    free_s = {"Easy": 0.6, "Normal": 0.5, "Hard": 0.45, "Expert": 0.3, "ExpertPlus": 0.25}.get(diff, 0.3)
    new: list[dict] = []
    nxt = {(round(s["b"], 3), s["c"]): (round(s["tb"], 3), s["c"]) for s in arcs}     # head -> tail
    prv = {v: k for k, v in nxt.items()}                                              # tail -> head

    def run_through(kx, ky) -> int:
        """Arcs in a row on one hand with x->y added (one ending where the next starts: the bow turns)."""
        n, k = 1, kx
        while k in prv:
            n, k = n + 1, prv[k]
        k = ky
        while k in nxt:
            n, k = n + 1, nxt[k]
        return n
    for score, x, y, stepping in cands:
        if len(new) >= want:
            break
        kx, ky = (round(x.b, 3), x.c), (round(y.b, 3), y.c)
        if kx in heads or ky in tails or run_through(kx, ky) > CONNECT_RUN_MAX:
            continue
        # (judged as the blocks stand now: one stepped aside for an arc picked before may be in this
        # one's way)
        if not (not arc_blocked(x, y, notes) and arc_path_clear(x, y, notes)) \
                and not (stepping and (arc_path_clear(x, y, notes)
                                       or _clear_arc_way(x, y, notes, used, free_s, diff, keep=made, taken=on_chain))):
            continue
        made.append((x, y))
        used.update((id(x), id(y)))
        heads.add(kx)
        tails.add(ky)
        nxt[kx], prv[ky] = ky, kx
        new.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                    "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    new.sort(key=lambda s: s["b"])
    return new


ARC_REST_S = 0.9          # a hand still this long before its next block may reset (swing the same way again)
ARC_TURN_MAX = 6          # at most this many blocks turn with an arc's first one
FLIP = {0: 1, 1: 0, 4: 6, 6: 4, 5: 7, 7: 5, 2: 3, 3: 2}
REVERSE = {0: 1, 1: 0, 2: 3, 3: 2, 4: 7, 7: 4, 5: 6, 6: 5}     # a cut the other way along its line


def same_way_arcs(notes: list[Note], arcs: list[dict]) -> list[dict]:
    """Arcs whose first and last block swing the same way (both down, say) with no block of that
    hand between: the arc carries the saber on, and it must come back with nothing to cut, a
    flow break players read as wrong. A hand may reset after a rest, but not along an arc."""
    out = []
    for s in arcs:
        hand = [n for n in notes if n.c == s["c"] and s["b"] - 1e-3 <= n.b <= s["tb"] + 1e-3]
        head = next((n for n in hand if abs(n.b - s["b"]) < 1e-3), None)
        tail = next((n for n in hand if abs(n.b - s["tb"]) < 1e-3), None)
        if head is None or tail is None or len(hand) != 2:
            continue
        if swing_parity(head.c, head.d) and swing_parity(head.c, head.d) == swing_parity(tail.c, tail.d):
            out.append(s)
    return out


def turn_arc_heads(notes: list[Note], arcs: list[dict]) -> int:
    """For each same-way arc (same_way_arcs), turn its first block the other way (down to up, a
    left cut to a right one), and with it the blocks that hand played since it last rested
    ARC_REST_S, so the hand's flow before it still alternates. Not when that would turn half of
    a two-hand hit, another arc's end, or put a block in another's swing. When that run leads back
    to a double, the single block right before the arc's first one is taken out instead, and the
    first one alone turns (down, [right], arc, down becomes down, up, arc, down). Where the first
    block is tied (half of a double, the end of the arc before it), the last block turns instead,
    with the hand's blocks after it until it rests (or, with a long run after it, the single block
    right after it goes and the last one alone turns). Each way is tried in that order, the first
    that works kept; one that puts a block in the arc's own way (its curve turned onto the other
    hand's blocks: arc_path_clear) does not work. Until 1.9.0 the first way the hand's blocks allowed
    was taken whatever it did to the arc's curve (the arc then went as crowded), and when it failed
    no other was tried. Else the arc goes (taken out of arcs, in place). Returns how many arcs were
    turned."""
    ends = {}
    for s in arcs:
        ends.setdefault((round(s["b"], 3), s["c"]), []).append(s)
        ends.setdefault((round(s["tb"], 3), s["c"]), []).append(s)
    turned = 0
    for s in same_way_arcs(notes, arcs):
        hand = sorted((n for n in notes if n.c == s["c"] and n.b <= s["b"] + 1e-3), key=lambda n: n.t)
        run = [hand[-1]]
        for p, q in zip(hand[-2::-1], hand[::-1]):
            if q.t - p.t >= ARC_REST_S:
                break
            run.append(p)
        later = sorted((n for n in notes if n.c == s["c"] and n.b >= s["tb"] - 1e-3), key=lambda n: n.t)
        tail_run = later[:1]
        for p, q in zip(later, later[1:]):
            if q.t - p.t >= ARC_REST_S:
                break
            tail_run.append(q)

        def single(n):
            return not any(o.c != n.c and abs(o.t - n.t) < 0.02 for o in notes)

        def free_end(n):
            return not any(e is not s for e in ends.get((round(n.b, 3), n.c), []))
        was_clear = not crowded_arcs(notes, [s])

        def turn_run(blocks, key):
            """The arc's head run (key "d") or tail run ("tc") turned, when nothing blocks."""
            if not blocks or len(blocks) > ARC_TURN_MAX or any(n.d not in FLIP for n in blocks) \
                    or not all(map(single, blocks)) or not all(map(free_end, blocks)):
                return False
            before = len(blocked_entry(notes))
            for n in blocks:
                n.d = FLIP[n.d]
            if len(blocked_entry(notes)) > before or (was_clear and crowded_arcs(notes, [s])):
                for n in blocks:
                    n.d = FLIP[n.d]
                return False
            s[key] = blocks[0].d
            return True

        def turn_one(blocks, key):
            """blocks[0] (the arc's first or last block) alone turned and blocks[1] (the hand's block right
            before or after it) left out, where the hand's flow then alternates (blocks[2])."""
            if len(blocks) < 3 or blocks[0].d not in FLIP or not single(blocks[0]) or not free_end(blocks[0]) \
                    or not single(blocks[1]) or not free_end(blocks[1]):
                return False
            end, gone = blocks[0], blocks[1]
            rest = [n for n in notes if n is not gone]
            before = len(blocked_entry(rest))
            end.d = FLIP[end.d]
            if len(blocked_entry(rest)) > before or swing_parity(end.c, end.d) == swing_parity(blocks[2].c, blocks[2].d) \
                    or (was_clear and crowded_arcs(rest, [s])):
                end.d = FLIP[end.d]
                return False
            notes.remove(gone)
            s[key] = end.d
            return True
        if turn_run(run, "d") or turn_one(run, "d") or turn_run(tail_run, "tc") or turn_one(tail_run, "tc"):
            turned += 1
    # an arc that still swings the same way at both ends (a single block into a powerful double,
    # both ends tied to the hands' flow) goes: a wrong arc reads as broken, a missing one does not
    left = {id(s) for s in same_way_arcs(notes, arcs)}
    arcs[:] = [s for s in arcs if id(s) not in left]
    return turned

ARC_TAIL_SLACK_S = 0.65   # (as in placement.py) an arc on a held note lands this soon after it ends
ROLL_GAP_S = (0.045, 0.09)  # a drum roll's hits come this fast (a thirty-second note at most tempos) ...
ROLL_MIN = 5                # ... at least this many, evenly


def find_rolls(a) -> list[tuple[float, float, int]]:
    """Drum rolls and quick flutters: [(start s, end s, hits)]. Hits in the upper bands (snare,
    hand drums, hi-hats) at least ROLL_MIN in a row, evenly ROLL_GAP_S apart, louder than the
    song's usual."""
    fh = a.flux_high
    w = 3
    pk = [i for i in range(w, len(fh) - w) if fh[i] == fh[i - w:i + w + 1].max() and fh[i] > 0.12]
    pt = np.array(pk) * a.hop_s
    out = []
    i = 0
    while i < len(pt):
        j = i
        while j + 1 < len(pt) and ROLL_GAP_S[0] <= pt[j + 1] - pt[j] <= ROLL_GAP_S[1] and pt[j + 1] - pt[i] <= 1.2:
            j += 1
        n = j - i + 1
        gaps = np.diff(pt[i:j + 1])
        if n >= ROLL_MIN and np.std(gaps) < 0.3 * np.median(gaps):
            out.append((float(pt[i]), float(pt[j]), n))
            i = j + 1
        else:
            i += 1
    return out


CHAINS_PER_MIN = {"Easy": 0.0, "Normal": 0.5, "Hard": 1.5, "Expert": 2.5, "ExpertPlus": 3.5}   # (x song_character)
CHAIN_LINK = {"Normal": (3, 1), "Hard": (4, 1), "Expert": (5, 2), "ExpertPlus": (5, 2)}   # slices, cells it reaches
CHAIN_SPAN_BEATS = 1 / 24   # official chains: the tail 1/24-1/16 beat after the head, all cut in one swing
CHAIN_GAP_S = 1.0           # chains at least this far apart
BASS_HIT = 0.6              # a bass note starting this hard (the separated bass; 1 = its hardest) ...
BASS_TOP = 0.85             # ... and among the song's hardest bass hits (this percentile): a chain fits
FLOURISH_N = 3              # this many quick notes of the other instruments right after a block: a flourish


def _bass_hit(a, t: float) -> float:
    """0..1: a hard bass note starting at t (the separated bass part; else the mix's low band)."""
    p = (getattr(a, "parts", None) or {}).get("bass")
    if p is None:
        return float(a.flux_low[a.frame(t - 0.035):a.frame(t + 0.035) + 1].max())
    v = p.strength(t)
    top = getattr(p, "_top", None)
    if top is None:
        on = p.flux[[p.frame(x) for x in p.onsets]] if len(p.onsets) else p.flux
        top = p._top = float(np.percentile(on, 100 * BASS_TOP)) if len(on) else 1.0
    return v if v >= max(BASS_HIT, top) else 0.0


def _flourish(a, t: float) -> int:
    """How many quick notes the other instruments play in the 0.4 s after t (a guitar or violin run)."""
    p = (getattr(a, "parts", None) or {}).get("other")
    if p is None or not len(p.onsets):
        return 0
    i0, i1 = np.searchsorted(p.onsets, t + 0.03), np.searchsorted(p.onsets, t + 0.4)
    return int(i1 - i0)


def make_chains(notes: list[Note], a, bpm: float, diff: str, rng: random.Random, spans: list | None = None,
                arc_ends: set | None = None, character: dict | None = None, arcs: list | None = None) -> list[dict]:
    """Chains (burst sliders: an arrow block and a trail of slices, all cut in one swing) on a burst
    in the song: a drum roll or quick flutter (find_rolls), a hard bass hit, or a flourish
    of the other instruments (a guitar or violin run) starting on a block.
    Shaped like official chains: the slices reach one or two cells on along the cut, arriving at
    once with the head (CHAIN_SPAN_BEATS). How many follows the song (song_character's "chains",
    CHAINS_PER_MIN). arc_ends: (beat, color) of blocks arcs start or end on: no chain there. arcs: the
    level's arcs (v3 dicts): no slice on the curve of the other hand's arc where it runs as the chain is
    cut (on_arc_path, as a block in its way; a shorter chain where that clears it). Until 1.9.1 nothing
    judged a chain's slices against an arc."""
    if diff not in CHAIN_LINK or len(notes) < 2:
        return []
    dur_min = (notes[-1].t - notes[0].t) / 60
    want = int(round(CHAINS_PER_MIN[diff] * (character or {}).get("chains", 0.7) * dur_min))
    want = max(want, min(2, len(find_rolls(a))))           # (a drum roll is always worth one)
    if want <= 0:
        return []
    beat = 60.0 / bpm
    sc, reach = CHAIN_LINK[diff]
    by_c = {c: sorted((n for n in notes if n.c == c), key=lambda n: n.t) for c in (0, 1)}
    rolls = [t0 for t0, _, _ in find_rolls(a)]
    paths = [(s["c"], arc_path(s, bpm)) for s in arcs or []]
    cands = []
    for n in notes:
        if n.d == 8 or (round(n.b, 4), n.c) in (arc_ends or set()):
            continue
        roll = any(abs(n.t - t0) <= 0.08 for t0 in rolls)
        bass = _bass_hit(a, n.t)
        fl = _flourish(a, n.t)
        why = 3.0 if roll else 2.0 + bass if bass else 1.5 + 0.1 * fl if fl >= FLOURISH_N else 0.0
        if not why:
            continue
        # the hand must be free right after (the chain is all cut in the head's swing)
        hand = by_c[n.c]
        i = hand.index(n)
        if i + 1 < len(hand) and hand[i + 1].t - n.t < max(0.3, 0.5 * beat):
            continue
        vx, vy = VEC[n.d]
        for k in range(reach, 0, -1):
            tx, ty = n.x + k * vx, n.y + k * vy
            if not (0 <= tx <= 3 and 0 <= ty <= 2):
                continue
            cells = {(n.x + j * vx, n.y + j * vy) for j in range(1, k + 1)}
            if any(m is not n and abs(m.t - n.t) < 0.5 * beat and (m.x, m.y) in cells | {(n.x, n.y)} for m in notes):
                continue
            if any(c_ != n.c and any(on_arc_path([p_], n.t, cx, cy, near=0.9, pad_s=ARC_WAY_PAD_S) for cx, cy in cells)
                   for c_, p_ in paths):
                continue                                    # (its slices on the other hand's arc as it runs there)
            cands.append((why + 0.05 * rng.random(), n, tx, ty))
            break
    cands.sort(key=lambda z: -z[0])
    chains, taken = [], []
    for _, n, tx, ty in cands:
        if len(chains) >= want:
            break
        if any(abs(n.t - t) < CHAIN_GAP_S for t in taken):
            continue
        taken.append(n.t)
        chains.append({"b": round(n.b, 4), "x": n.x, "y": n.y, "c": n.c, "d": n.d,
                       "tb": round(n.b + CHAIN_SPAN_BEATS, 4), "tx": tx, "ty": ty, "sc": sc, "s": 1.0})
    chains.sort(key=lambda s: s["b"])
    return chains


BOMB_REACH_S = 1.2       # a bomb is not where a hand reaches for a block coming this soon after it


def in_reach(x: int, y: int, t: float, notes: list[Note]) -> Note | None:
    """The block a hand reaches up for past cell (x, y) at time t: a bomb in the middle or top row
    with a block coming in that row, a lane or less from it, within BOMB_REACH_S (the hand rises
    to where the bomb just was; a generated bomb there has no purpose). Low bombs beside low blocks
    stay allowed: human maps have them in about half their bombs. None if none."""
    if y < 1:
        return None
    for n in notes:
        if 0 < n.t - t <= BOMB_REACH_S and n.y == y and abs(n.x - x) <= 1:
            return n
    return None


def bombs_in_reach(notes: list[Note], bombs: list[Bomb]) -> list[tuple]:
    """(bomb, block) pairs: a bomb in the spot a hand reaches into for its next block (in_reach)."""
    out = []
    for b in bombs:
        n = in_reach(b.x, b.y, b.t, notes)
        if n is not None:
            out.append((b, n))
    return out


BOMB_CELLS = [(x, 0) for x in (0, 3, 1, 2)] + [(x, 2) for x in (1, 2)]   # where generated bombs go (bottom row first)


def bomb_cell_free(x: int, y: int, bt: float, notes: list[Note], hands: dict, paths: list, clear: float,
                   walls=(), blades=None) -> bool:
    """Whether a generated bomb may go in cell (x, y) at bt seconds: away from blocks (`clear` s), from
    the path of every arc, from where a hand reaches for its next block (in_reach), from a hand's
    straight way between its hit before and after, out of every wall, and with `blades`
    (sabers.Blades) at least sabers.BLADE_CLEAR from where the sabers swing as the preview moves them
    (the wind-up before a cut, the follow-through after it, where a blade waits in between)."""
    for n in notes:
        if abs(n.t - bt) < clear and max(abs(n.x - x), abs(n.y - y)) <= 1:
            return False
    if on_arc_path(paths, bt, x, y):
        return False
    # not where a hand reaches for its next block (a top-row bomb just before a top-row block)
    if in_reach(x, y, bt, notes) is not None:
        return False
    # not on the line a hand travels between its hit before and after
    # (only matters when that hand is actually moving at the bomb's moment)
    for hn in hands.values():
        prev = next((n for n in reversed(hn) if n.t <= bt), None)
        nxt = next((n for n in hn if n.t > bt), None)
        if prev and nxt and nxt.t - prev.t < 1.0 and _seg_dist(x, y, prev.x, prev.y, nxt.x, nxt.y) < 0.9:
            return False
    if any(w.t - 0.1 <= bt <= w.t_end + 0.1 and w.d > 0 and wall_covers(w, x, y) for w in walls):
        return False
    if blades is not None:
        import sabers as SB
        if blades.clearance(bt, x, y)[0] < SB.BLADE_CLEAR + SB.PLACE_MARGIN:
            return False
    return True


def make_bombs(notes: list[Note], a, bpm: float, diff: str, rng: random.Random, beats, arcs: list | None = None,
               blades=None, character: dict | None = None) -> list[Bomb]:
    """A few bombs on free beats, each in a cell bomb_cell_free allows (away from the blocks, the arcs and
    the hands' paths; with `blades`, from where the sabers swing as the preview moves them). How many
    follows the song (song_character's "bombs": electronic songs more, ballads hardly any)."""
    rate = BOMBS_PER_MIN[diff] * (character or {}).get("bombs", 1.0)
    paths = [arc_path(s, bpm) for s in (arcs or [])]
    if not rate or len(notes) < 4:
        return []
    clear = BOMB_CLEARANCE_S[diff]
    dur_min = (notes[-1].t - notes[0].t) / 60
    want = int(round(rate * dur_min))
    ts = [n.t for n in notes]
    hands = {c: [n for n in notes if n.c == c] for c in (0, 1)}
    cands = []
    grid = list(beats)
    if diff in ("Hard", "Expert", "ExpertPlus"):          # half beats too on harder levels
        grid += [(x + y) / 2 for x, y in zip(beats, beats[1:])]
    for bt in grid:
        if bt < notes[0].t + 1 or bt > notes[-1].t - 1:
            continue
        if any(abs(t - bt) < 0.08 for t in ts):
            continue
        cands.append((float(a.flux_low[a.frame(bt)]), bt))
    cands.sort(key=lambda z: -z[0])
    bombs = []
    for strength, bt in cands:
        if len(bombs) >= want:
            break
        cells = list(BOMB_CELLS)
        rng.shuffle(cells)
        cells.sort(key=lambda xy: xy[1] != 0)      # bottom row first, like human maps
        if not all(abs(bt - b.t) > 0.5 for b in bombs):
            continue
        for (x, y) in cells:
            if bomb_cell_free(x, y, bt, notes, hands, paths, clear, blades=blades):
                bombs.append(Bomb(round(bt * bpm / 60.0, 4), x, y, bt))
                break
    bombs.sort(key=lambda b: b.b)
    return bombs


BOMB_STACK_S = 0.02    # (the ranking criteria and check.py: bombs on one spot at least 20 ms apart)


def clear_bomb_paths(notes: list[Note], bombs: list[Bomb], bpm: float, diff: str, arcs: list | None, blades,
                     walls=()) -> list[tuple[Bomb, Bomb | None]]:
    """Every bomb the sabers swing within sabers.BLADE_CLEAR of (`blades`, as the preview moves them)
    moves to the nearest cell at the same moment that bomb_cell_free allows and no other bomb holds
    then (none on it within BOMB_STACK_S: a bomb laid on another is one the player sees once, which
    check.py counts against the level), or goes: (bomb, where it is now: the same bomb, a moved one,
    or None) for each. The others stay exactly where they are."""
    import sabers as SB
    paths = [arc_path(s, bpm) for s in (arcs or [])]
    hands = {c: [n for n in notes if n.c == c] for c in (0, 1)}
    clear = BOMB_CLEARANCE_S.get(diff, 0.3)
    stay = [blades.clearance(b.t, b.x, b.y)[0] >= SB.BLADE_CLEAR for b in bombs]
    held: dict = {}                                         # (cell -> moments a bomb is there: those that stay, those moved)
    for b, ok in zip(bombs, stay):
        if ok:
            held.setdefault((b.x, b.y), []).append(b.t)

    def taken(x: int, y: int, t: float) -> bool:
        return any(abs(u - t) < BOMB_STACK_S for u in held.get((x, y), ()))
    out = []
    for b, ok in zip(bombs, stay):
        if ok:
            out.append((b, b))
            continue
        cells = sorted((xy for xy in BOMB_CELLS if xy != (b.x, b.y)),
                       key=lambda xy: (abs(xy[0] - b.x) + abs(xy[1] - b.y), xy[1] != 0, xy[0]))
        spot = next((xy for xy in cells if not taken(xy[0], xy[1], b.t)
                     and bomb_cell_free(xy[0], xy[1], b.t, notes, hands, paths, clear, walls, blades)), None)
        if spot is not None:
            held.setdefault(spot, []).append(b.t)
        out.append((b, Bomb(b.b, spot[0], spot[1], b.t) if spot else None))
    return out


WALL_BEATS = {"Easy": (1.0, 2.0), "Normal": (1.0, 1.5), "Hard": (0.5, 1.0), "Expert": (0.5, 0.75), "ExpertPlus": (0.25, 0.5)}
WALL_HIT_PCT = 0.9        # a wall starts on one of the song's hardest hits (onset strength percentile) ...
WALL_BOTH_PCT = 0.985     # ... on the very hardest, on both sides at once
WALL_HIDE_S = 1.0         # (a wall's lane stays clear of blocks this long after it passes: it hides them; as check.py)


class AccentWall(Wall):
    """An accent wall (make_walls): the walls the dance's leans and crouches take the place of
    (music_walls.body_walls tells them from the others by this kind; until 1.9.1 by their shape, one
    lane wide on an outer lane, and a stretch with no beat lost its pulse and gate walls there)."""


def make_walls(notes: list[Note], bombs: list[Bomb], a, bpm: float, diff: str, budget_s_per_min: float,
               rng: random.Random, arcs: list | None = None, character: dict | None = None,
               beats=None) -> list[Wall]:
    """Accent walls, the way official maps use them: short side-lane walls (a beat or less on the
    harder levels) that start on the song's hardest hits, on one side or, on the very hardest, both,
    while the blocks go on in the middle. Only in lanes with no block, bomb or arc path while the wall
    passes and right after (it hides them): an arc's path in every lane its curve passes through
    (arc_cells; until 1.9.1 rounded half to even, and the right edge of an arc swinging out past lane 3
    counted as lane 4: a lane-3 wall could stand over it). How much follows the song (song_character's
    "walls": rock and EDM more, smooth songs hardly any), around the human maps' wall time per minute.
    Returns AccentWalls."""
    if len(notes) < 2:
        return []
    beat = 60.0 / bpm
    budget = budget_s_per_min * (character or {}).get("walls", 0.8) * (notes[-1].t - notes[0].t) / 60.0
    objs = [(n.t, n.x, n.y) for n in notes] + [(b.t, b.x, b.y) for b in bombs]
    objs += [(t, cx, cy) for s in (arcs or []) for t, x, y in arc_path(s, bpm) for cx, cy in arc_cells(x, y)]
    walls, used = [], 0.0

    def free(t0, t1, x):
        # (a hundredth over the hiding time: the file's beats are rounded, and a block exactly
        # WALL_HIDE_S after the wall must still count as hidden once the level is read back)
        for (t, ox, _) in objs:
            if t0 - 0.3 <= t <= t1 + WALL_HIDE_S + 0.01 and ox == x:
                return False
        return all(not (t0 < wl.t_end + 0.3 and wl.t < t1 + 0.3) or wl.x != x for wl in walls)
    # where: the beats (and halves on the harder levels) the music hits hardest
    grid = list(beats) if beats is not None and len(beats) else [notes[0].t + k * beat
                                                                    for k in range(int((notes[-1].t - notes[0].t) / beat) + 1)]
    if diff in ("Hard", "Expert", "ExpertPlus"):
        grid += [(x + y) / 2 for x, y in zip(grid, grid[1:])]
    cands = sorted(((a.percentile(t), t) for t in grid if notes[0].t + beat <= t <= notes[-1].t - beat),
                   reverse=True)
    side = rng.choice((0, 3))
    for pct, t0 in cands:
        if used >= budget or pct < WALL_HIT_PCT:
            break
        length = beat * rng.choice(WALL_BEATS[diff])
        sides = [side, 3 - side] if pct >= WALL_BOTH_PCT else [side, 3 - side][:1]
        placed = False
        for x in sides:
            if free(t0, t0 + length, x):
                walls.append(AccentWall(round(t0 * bpm / 60.0, 4), x, 0, round(length * bpm / 60.0, 4), 1, 5, t0, t0 + length))
                used += length
                placed = True
            elif len(sides) == 1 and free(t0, t0 + length, 3 - x):
                walls.append(AccentWall(round(t0 * bpm / 60.0, 4), 3 - x, 0, round(length * bpm / 60.0, 4), 1, 5, t0, t0 + length))
                used += length
                placed = True
        if placed:
            side = 3 - side                                 # (the next accent on the other side)
    clear_wall_entries(notes, walls, bpm)
    walls.sort(key=lambda wl: wl.b)
    return walls


WALL_ENTRY_CUT_S = 0.2     # a generated wall keeps this far from a block on its swing's side (as fix_walls.py cuts)
WALL_ENTRY_PAD_S = WALL_ENTRY_CUT_S - 0.005   # a wall this close in time to a block counts as beside it (check.py,
                                              # the preview): fix_walls.py's window, a wall just gone included


def wall_entry_blocks(notes: list[Note], walls: list[Wall], pad: float = WALL_ENTRY_PAD_S) -> list:
    """(block, wall) pairs: a wall right beside a block (within `pad` s) on the side its swing comes
    from (a "->" block with a wall on its left): the saber would have to come through the wall."""
    from bsmap import entry_cells, wall_covers
    out = []
    for n in notes:
        cells = entry_cells(n.x, n.y, n.d)
        if not cells:
            continue
        for w in walls:
            if w.t - pad <= n.t <= w.t_end + pad and any(wall_covers(w, cx, cy) for cx, cy in cells):
                out.append((n, w))
                break
    return out


def clear_wall_entries(notes: list[Note], walls: list[Wall], bpm: float) -> int:
    """Walls are scenery: where one stands on the side a block's swing comes from, up to
    WALL_ENTRY_CUT_S before or after the block (fix_walls.py's window, so it finds nothing to cut in
    a generated level), the wall is cut short around that block (the longer part kept, dropped when
    too short; of the wall's own kind: an AccentWall stays one). Returns how many."""
    done = 0
    for _ in range(len(walls) * 2 + 5):
        hits = wall_entry_blocks(notes, walls, WALL_ENTRY_CUT_S - 0.005)
        if not hits:
            break
        n, w = hits[0]
        parts = [(w.t, n.t - WALL_ENTRY_CUT_S), (n.t + WALL_ENTRY_CUT_S, w.t_end)]
        t0, t1 = max(parts, key=lambda p: p[1] - p[0])
        walls.remove(w)
        if t1 - t0 >= 0.3:
            walls.append(type(w)(round(t0 * bpm / 60.0, 4), w.x, w.y, round((t1 - t0) * bpm / 60.0, 4), w.w, w.h, t0, t1))
        done += 1
    return done


def lights_v3(events_v2: list[dict]) -> list[dict]:
    return [{"b": e["_time"], "et": e["_type"], "i": e["_value"], "f": e.get("_floatValue", 1)} for e in events_v2]


class _Table:
    """A v4 data table: equal shapes are stored once and referred to by index."""

    def __init__(self):
        self.rows: list[dict] = []
        self.index: dict = {}

    def add(self, **row) -> int:
        key = tuple(sorted(row.items()))
        if key not in self.index:
            self.index[key] = len(self.rows)
            self.rows.append(row)
        return self.index[key]


def beatmap_v4(notes, walls, bombs, arcs, chains, version: str = "4.1.0", njs=None) -> dict:
    """A v4 level file. arcs and chains come in as the v3 dicts make_arcs/make_chains produce; njs:
    NJS events {b, p, e, d} (njs_events.py), written in 4.1 and later (the first with them)."""
    nd, bd, od, ad, cd = _Table(), _Table(), _Table(), _Table(), _Table()
    out = {
        "version": version,
        "colorNotes": [{"b": round(n.b, 4), "r": 0, "i": nd.add(x=n.x, y=n.y, c=n.c, d=n.d, a=0)} for n in notes],
        "bombNotes": [{"b": round(b.b, 4), "r": 0, "i": bd.add(x=b.x, y=b.y)} for b in bombs],
        "arcs": [{"hb": s["b"], "tb": s["tb"], "hr": 0, "tr": 0,
                  "hi": nd.add(x=s["x"], y=s["y"], c=s["c"], d=s["d"], a=0),
                  "ti": nd.add(x=s["tx"], y=s["ty"], c=s["c"], d=s["tc"], a=0),
                  "ai": ad.add(m=s.get("mu", 0), tm=s.get("tmu", 0), a=s.get("m", 0))} for s in arcs],  # (no mu: 0, as v3 reads; until 1.9.1 1)
        "chains": [{"hb": s["b"], "tb": s["tb"], "hr": 0, "tr": 0,
                    "i": nd.add(x=s["x"], y=s["y"], c=s["c"], d=s["d"], a=0),
                    "ci": cd.add(tx=s["tx"], ty=s["ty"], c=s["sc"], s=s["s"])} for s in chains],
        "obstacles": [{"b": round(w.b, 4), "r": (w.src or {}).get("r", 0),
                       "i": od.add(x=w.x, y=w.y, d=round(w.d, 4), w=w.w, h=w.h)} for w in walls],
    }
    out.update({"colorNotesData": nd.rows, "bombNotesData": bd.rows, "arcsData": ad.rows, "chainsData": cd.rows,
                "obstaclesData": od.rows})
    if version.split(".")[:2] >= ["4", "1"]:
        jd = _Table()
        out.update({"njsEvents": [{"b": x["b"], "i": jd.add(p=x["p"], e=x["e"], d=x["d"])} for x in njs or []]})
        out["njsEventData"] = jd.rows
    order = ["version", "colorNotes", "colorNotesData", "bombNotes", "bombNotesData", "arcs", "arcsData", "chains",
             "chainsData", "obstacles", "obstaclesData", "njsEvents", "njsEventData"]
    return {k: out[k] for k in order if k in out}


def lightshow_v4(events_v2: list[dict]) -> dict:
    """A v4 lightshow file from simple light events (only needed when the song has none)."""
    td = _Table()
    return {"version": "4.0.0",
            "basicEvents": [{"b": e["_time"], "i": td.add(t=e["_type"], i=e["_value"], f=e.get("_floatValue", 1))} for e in events_v2],
            "basicEventsData": td.rows, "colorBoostEvents": [], "colorBoostEventsData": [], "waypoints": [], "waypointsData": [],
            "indexFilters": [], "eventBoxGroups": [], "lightColorEventBoxes": [], "lightColorEvents": [],
            "lightRotationEventBoxes": [], "lightRotationEvents": [], "lightTranslationEventBoxes": [],
            "lightTranslationEvents": [], "fxEventBoxes": [], "floatFxEvents": [],
            "basicEventTypesWithKeywords": {"d": []}, "useNormalEventsAsCompatibleEvents": True}


def beatmap_v2(notes, walls, bombs, events_v2) -> dict:
    """A v2 level file: blocks, bombs, walls and lights in one file. The v2 format has no
    chains (and arcs only in its last revision), so a v2 level carries neither."""
    objs = [{"_time": round(n.b, 4), "_lineIndex": n.x, "_lineLayer": n.y, "_type": n.c, "_cutDirection": n.d} for n in notes]
    objs += [{"_time": round(b.b, 4), "_lineIndex": b.x, "_lineLayer": b.y, "_type": 3, "_cutDirection": 0} for b in bombs]
    objs.sort(key=lambda o: (o["_time"], o["_type"]))
    return {"_version": "2.0.0",
            "_notes": objs,
            # v2 walls are full height (type 0) or a crouch wall (type 1), in the four lanes (the
            # walls beside the track, outside them, are left out)
            "_obstacles": [{"_time": round(w.b, 4), "_lineIndex": w.x, "_type": 1 if w.y >= 2 else 0,
                            "_duration": round(w.d, 4), "_width": w.w} for w in walls if 0 <= w.x and w.x + w.w <= 4],
            "_events": [{"_time": e["_time"], "_type": e["_type"], "_value": e["_value"]} for e in events_v2]}


def beatmap_v3(notes, walls, bombs, arcs, chains, lights) -> dict:
    """A v3 level file. `lights`: lightshow.v3_parts (basic events, colour boost, light groups), or
    simple v2-style light events."""
    if isinstance(lights, list):
        lights = {"basicBeatmapEvents": lights_v3(lights)}
    return {
        "version": "3.3.0",
        "bpmEvents": [], "rotationEvents": [],
        "colorNotes": [{"b": round(n.b, 4), "x": n.x, "y": n.y, "c": n.c, "d": n.d, "a": 0} for n in notes],
        "bombNotes": [{"b": b.b, "x": b.x, "y": b.y} for b in bombs],
        "obstacles": [{"b": w.b, "x": w.x, "y": w.y, "d": w.d, "w": w.w, "h": w.h} for w in walls],
        "sliders": arcs, "burstSliders": chains, "waypoints": [],
        "basicBeatmapEvents": lights.get("basicBeatmapEvents", []),
        "colorBoostBeatmapEvents": lights.get("colorBoostBeatmapEvents", []),
        "lightColorEventBoxGroups": lights.get("lightColorEventBoxGroups", []),
        "lightRotationEventBoxGroups": lights.get("lightRotationEventBoxGroups", []), "lightTranslationEventBoxGroups": [],
        "vfxEventBoxGroups": [], "_fxEventsCollection": {"_fl": [], "_il": []},
        "basicEventTypesWithKeywords": {"d": []}, "useNormalEventsAsCompatibleEvents": True, "customData": {},
    }
