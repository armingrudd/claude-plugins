"""Arcs, chains, bombs and walls for generated levels, placed the way human maps use them.

Rates and shapes measured from the human v3 levels (arcs/chains exist only in v3):

            arcs/min  chains   bombs/min  walls
  Easy        10       none      ~1       side lanes
  Normal      11       none      ~1.5     + centre lanes
  Hard        19       rare      ~3       + duck (crouch) walls
  Expert      23       rare      ~4
  Expert+     25       ~3/min    ~6

Rules that keep them fair:
  - an arc joins two hits of the same hand 0.75-3 beats apart, preferably where
    the music holds a sound (a sung note, a pad) between the two hits;
  - a chain starts on a hit followed by fast sounds, points the way the hit swings,
    and only where that hand has nothing else to do for a moment;
  - a bomb sits on a strong beat with no note, never next to where a hand is,
    or on the line a hand travels between two hits; mostly the bottom row;
  - walls only in lanes (or above the head) with no notes or bombs nearby.
"""
from __future__ import annotations

import math

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np
import random

from bsmap import Bomb, Note, Wall, blocked_entry, swing_parity, wall_covers

# Upper limits, well below what human v3 maps use: elements only where they clearly fit
# (an arc needs a sound held from one hit to the next, a chain a fast run, a bomb a free beat).
ARCS_PER_MIN = {"Easy": 2, "Normal": 3, "Hard": 4, "Expert": 5, "ExpertPlus": 6}
# official maps: bombs rare below Expert (chains: CHAINS_MAX, on drum rolls only)
BOMBS_PER_MIN = {"Easy": 0.0, "Normal": 0.3, "Hard": 1.0, "Expert": 2.0, "ExpertPlus": 2.0}
ARC_MIN_FIT = 0.5         # how clearly the music must hold a sound between the two hits
BOMB_CLEARANCE_S = {"Easy": 0.6, "Normal": 0.5, "Hard": 0.4, "Expert": 0.3, "ExpertPlus": 0.25}
ARC_LEN = {"Easy": 2.0, "Normal": 1.5, "Hard": 1.5, "Expert": 1.0, "ExpertPlus": 1.0}
CHAIN_SHAPE = {"Normal": (3, 0.5), "Hard": (4, 0.7), "Expert": (4, 0.75), "ExpertPlus": (4, 1.0)}   # slices, squish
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
    """Cells next to the arc's landing cube on the sides the swing arrives from: the side the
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
    """An arc curves out before it lands, so any cube touching its landing cube (or its start cube)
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


def _clear_arc_way(head: Note, tail: Note, notes: list[Note], used: set, free_s: float = 0.3) -> bool:
    """While one saber follows a held note on an arc, the other keeps the beat; where its cubes
    are in the arc's way, they step a lane or two outward (to their own side, a spot free for
    free_s). True when that clears the way; otherwise nothing moves."""
    moved = []
    ok = True
    for n in notes:
        if n.c == head.c or id(n) in used or not head.t + 0.05 < n.t < tail.t + 0.15:
            continue
        if arc_path_clear(head, tail, [n]):
            continue
        step = -1 if n.c == 0 else 1
        # (a lane or two outward; else a row up, there or a lane out)
        for x, y in ((n.x + step, n.y), (n.x + 2 * step, n.y), (n.x, n.y + 1), (n.x + step, n.y + 1)):
            if not 0 <= x <= 3 or not 0 <= y <= 1 + (n.y >= 1) \
                    or any(o is not n and abs(o.t - n.t) <= free_s and (o.x, o.y) == (x, y) for o in notes):
                continue
            moved.append((n, n.x, n.y))
            n.x, n.y = x, y
            if arc_path_clear(head, tail, [n]):
                break
        else:
            ok = False
            break
    if ok and moved and arc_path_clear(head, tail, notes):
        return True
    for n, x, y in reversed(moved):
        n.x, n.y = x, y
    return False


def arc_path_clear(head: Note, tail: Note, notes: list[Note]) -> bool:
    """Nothing in an arc's way: no cube on its curve while it runs, and none touching its landing
    cube, on the sides it arrives through, as it lands. (Cubes beside the curve are fine: while
    one saber follows the voice on an arc, the other keeps the beat there.)"""
    arc = {"b": head.t, "c": head.c, "x": head.x, "y": head.y, "d": head.d, "mu": 1,
           "tb": tail.t, "tx": tail.x, "ty": tail.y, "tc": tail.d, "tmu": 1, "m": 0}
    path = [arc_path(arc, 60.0)]                            # in seconds (60 BPM: one beat a second)
    for n in notes:
        if n is head or n is tail or (n.c != head.c and (abs(n.t - head.t) < 0.01 or abs(n.t - tail.t) < 0.01)):
            continue                                        # (the other saber's cube of a double at either end)
        if head.t + 0.1 < n.t < tail.t - 0.1 and on_arc_path(path, n.t, n.x, n.y, near=0.9, pad_s=0.05):
            return False
        if abs(n.t - tail.t) <= 0.15 and max(abs(n.x - tail.x), abs(n.y - tail.y)) <= 1 and (n.x, n.y) in arc_landing_cells(head, tail):
            return False
    return True


def cube_at(notes: list[Note], b: float, c: int, tol: float = 0.002) -> Note | None:
    """The cube of colour c at beat b (an arc's end, written rounded to 4 decimals: a hair off)."""
    near = [n for n in notes if n.c == c and abs(n.b - b) < tol]
    return min(near, key=lambda n: abs(n.b - b)) if near else None


def crowded_arcs(notes: list[Note], arcs: list[dict]) -> list[dict]:
    """The arcs with a cube in their way (arc_path_clear: on the curve while it runs, or crowding
    where it lands; the preview marks them). Matched to their head and tail cubes by beat and
    colour; an arc whose cubes are not found is not judged here."""
    out = []
    for s in arcs:
        head = cube_at(notes, float(s.get("b", 0.0)), s.get("c", 0))
        tail = cube_at(notes, float(s.get("tb", 0.0)), s.get("c", 0))
        if head is not None and tail is not None and not arc_path_clear(head, tail, notes):
            out.append(s)
    return out


def arc_path(arc: dict, bpm: float, steps: int = 16) -> list[tuple[float, float, float]]:
    """Where an arc runs: (seconds, x, y) along its curve, which leaves the head cube in its cut
    direction and comes into the tail cube against the tail's cut direction."""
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


def on_arc_path(paths: list, t: float, x: float, y: float, near: float = 1.1, pad_s: float = 0.15) -> bool:
    """Is (x, y) at moment t on or next to the path of one of the arcs (see arc_path)?"""
    for path in paths:
        if not path[0][0] - pad_s <= t <= path[-1][0] + pad_s:
            continue
        if any(math.hypot(px - x, py - y) < near for _, px, py in path):
            return True
    return False


def _sung(a, t: float) -> float:
    """A sung or played melody note starting near t (audio.sing), 0..1."""
    sing = getattr(a, "sing", None)
    if sing is None:
        return 0.0
    return float(sing[a.frame(t - 0.035):a.frame(t + 0.035) + 1].max())


def make_arcs(notes: list[Note], a, bpm: float, diff: str, rng: random.Random, spans: list | None = None) -> list[dict]:
    """Arcs where the music holds a sound from one hit of a hand to its next: a note held over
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
            # never a cube next to where the arc lands, on the side it arrives from
            if arc_blocked(x, y, notes) or not arc_path_clear(x, y, notes):
                continue
            held = max(_held(a, x.t, y.t), _melody_held(a, x.t, y.t))
            # best where the voice or the melody starts the held note right on the arc's first cube
            score = held + 0.25 * _sung(a, x.t) + 0.2 * math.exp(-abs(dt / beat - ARC_LEN[diff]))
            cands.append((score, x, y))
    cands.sort(key=lambda z: -z[0])
    arcs, used = [], set()
    # first the voice's arc runs: each syllable's cube linked to the next one of that hand
    heads: set = set()
    # a word sung twice in a row (a pair of doubles): each saber's cube on the first word linked
    # to its cube on the second
    for sp in spans or []:
        if sp["kind"] != "pairarc":
            continue
        for c in (0, 1):
            x = next((n for n in notes if n.c == c and abs(n.t - sp["t0"]) < 0.02 and n.d != 8), None)
            y = next((n for n in notes if n.c == c and abs(n.t - sp["t1"]) < 0.02 and n.d != 8), None)
            if x is None or y is None or id(x) in heads or not arc_path_clear(x, y, notes):
                continue
            heads.add(id(x))
            used.add(id(x))
            used.add(id(y))
            arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                         "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    for sp in spans or []:
        if sp["kind"] != "arcrun":
            continue
        # every cube of that hand from the burst's first syllable to its last (however each was
        # placed: a syllable's cube is one, also where the hand was set up for a big hit there)
        cubes = sorted((n for n in notes if n.c == sp["c"] and sp["t0"] - 0.02 <= n.t <= sp["t1"] + 0.02 and n.d != 8),
                       key=lambda n: n.t)
        if len(cubes) < 3:
            continue                                        # (two cubes are no burst: one arc between them reads as a stray)
        free_s = {"Easy": 0.6, "Normal": 0.5, "Hard": 0.45, "Expert": 0.3, "ExpertPlus": 0.25}.get(diff, 0.3)
        mine = {id(n) for n in cubes}
        for x, y in zip(cubes, cubes[1:]):
            others = [n for n in notes if id(n) not in mine or n is x or n is y]    # (its own cubes never block it)
            if id(x) in heads or (not arc_path_clear(x, y, others) and not _clear_arc_way(x, y, others, used, free_s)):
                continue
            heads.add(id(x))                                # one arc's last cube starts the next one
            used.add(id(x))
            used.add(id(y))
            arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                         "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    # then the voice's held notes: the saber that hit where the note starts follows it to its
    # next cube, which comes as the note ends (placement gives that hand the hit there); with no
    # cube of that hand by then, no arc (an arc running on over silence, or ending in the air
    # with no cube, reads wrong)
    for sp in spans or []:
        if sp["kind"] != "arc":
            continue
        x = next((n for n in notes if n.c == sp["c"] and abs(n.t - sp["t0"]) < 0.02 and n.d != 8), None)
        if x is None or id(x) in heads:
            continue
        y = next((n for n in sorted(notes, key=lambda n: n.t) if n.c == x.c and n.t > x.t + 0.05), None)
        # (a chain's last syllable or a hook word: a short last link is fine, landing near the end)
        short = 0.2 if sp.get("tail") else 0.4
        long_ = 5.0 if sp.get("tail") else 2.8                # (a sung ending is followed to where it stops)
        if y is None or y.d == 8 or not short <= y.t - x.t <= long_ or y.t > sp["t1"] + ARC_TAIL_SLACK_S \
                or (sp.get("tail") and not sp["t1"] - 0.32 <= y.t <= sp["t1"] + 0.42):
            continue
        # ... and not on over the next words: it lands by the next syllable the voice attacks
        va = getattr(getattr(getattr(a, "voice", None), "a", None), "onsets", None)
        nxt = [u for u in (va if va is not None else []) if u >= sp["t1"] - 0.05]
        if nxt and y.t > min(nxt) + 0.15:
            continue
        if not arc_path_clear(x, y, notes) and not _clear_arc_way(x, y, notes, used, {"Easy": 0.6, "Normal": 0.5, "Hard": 0.45, "Expert": 0.3, "ExpertPlus": 0.25}.get(diff, 0.3)):
            continue
        heads.add(id(x))
        used.add(id(x))
        used.add(id(y))
        arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                     "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    for score, x, y in cands:
        if len(arcs) >= want or score < ARC_MIN_FIT:
            break
        if id(x) in used or id(y) in used:   # one arc starts or ends on a note at most
            continue
        used.add(id(x))
        used.add(id(y))
        arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                     "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    turn_arc_heads(notes, arcs)
    arcs.sort(key=lambda s: s["b"])
    return arcs


ARC_REST_S = 0.9          # a hand still this long before its next cube may reset (swing the same way again)
ARC_TURN_MAX = 6          # at most this many cubes turn with an arc's first one
FLIP = {0: 1, 1: 0, 4: 6, 6: 4, 5: 7, 7: 5, 2: 3, 3: 2}


def same_way_arcs(notes: list[Note], arcs: list[dict]) -> list[dict]:
    """Arcs whose first and last cube swing the same way (both down, say) with no cube of that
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
    """For each same-way arc (same_way_arcs), turn its first cube the other way (down to up, a
    left cut to a right one), and with it the cubes that hand played since it last rested
    ARC_REST_S, so the hand's flow before it still alternates. Not when that would turn half of
    a two-hand hit, another arc's end, or put a cube in another's swing. When that run leads back
    to a double, the single cube right before the arc's first one is taken out instead, and the
    first one alone turns (down, [right], arc, down becomes down, up, arc, down). Where the first
    cube is tied (half of a double, the end of the arc before it), the last cube turns instead,
    with the hand's cubes after it until it rests. Else the arc goes (taken out of arcs, in
    place). Returns how many arcs were turned."""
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

        def single(n):
            return not any(o.c != n.c and abs(o.t - n.t) < 0.02 for o in notes)

        def free_end(n):
            return not any(e is not s for e in ends.get((round(n.b, 3), n.c), []))
        if len(run) > ARC_TURN_MAX or any(n.d not in FLIP for n in run) or not all(map(single, run)) \
                or not all(map(free_end, run)):
            # the hand's run leads back to a double: instead the single cube right before the
            # arc's first one goes, so the first one turns with no other change (down, up, arc, down)
            head = run[0]
            if len(run) < 3 or head.d not in FLIP or not single(head) or not free_end(head) \
                    or not single(run[1]) or not free_end(run[1]):
                # the first cube is tied (half of a double, another arc's end): the last cube
                # turns instead, with the hand's cubes after it until it rests
                later = sorted((n for n in notes if n.c == s["c"] and n.b >= s["tb"] - 1e-3), key=lambda n: n.t)
                tail_run = later[:1]
                for p, q in zip(later, later[1:]):
                    if q.t - p.t >= ARC_REST_S:
                        break
                    tail_run.append(q)
                if not tail_run or len(tail_run) > ARC_TURN_MAX or any(n.d not in FLIP for n in tail_run) \
                        or not all(map(single, tail_run)) or not all(map(free_end, tail_run)):
                    # a long run after it: the single cube right after the last one goes, and the
                    # last one alone turns (down, arc, down, [left], down-right: ..., up, down-right)
                    if len(tail_run) < 3 or tail_run[0].d not in FLIP or not single(tail_run[0]) \
                            or not free_end(tail_run[0]) or not single(tail_run[1]) or not free_end(tail_run[1]):
                        continue
                    t0n, gone = tail_run[0], tail_run[1]
                    rest = [n for n in notes if n is not gone]
                    before = len(blocked_entry(rest))
                    t0n.d = FLIP[t0n.d]
                    if len(blocked_entry(rest)) > before or swing_parity(t0n.c, t0n.d) == swing_parity(tail_run[2].c, tail_run[2].d):
                        t0n.d = FLIP[t0n.d]
                        continue
                    notes.remove(gone)
                    s["tc"] = t0n.d
                    turned += 1
                    continue
                before = len(blocked_entry(notes))
                for n in tail_run:
                    n.d = FLIP[n.d]
                if len(blocked_entry(notes)) > before:
                    for n in tail_run:
                        n.d = FLIP[n.d]
                    continue
                s["tc"] = tail_run[0].d
                turned += 1
                continue
            before = len(blocked_entry([n for n in notes if n is not run[1]]))
            head.d = FLIP[head.d]
            if len(blocked_entry([n for n in notes if n is not run[1]])) > before or \
                    swing_parity(run[2].c, run[2].d) == swing_parity(head.c, head.d):
                head.d = FLIP[head.d]
                continue
            notes.remove(run[1])
            s["d"] = head.d
            turned += 1
            continue
        before = len(blocked_entry(notes))
        for n in run:
            n.d = FLIP[n.d]
        if len(blocked_entry(notes)) > before:
            for n in run:
                n.d = FLIP[n.d]
            continue
        s["d"] = run[0].d
        turned += 1
    # an arc that still swings the same way at both ends (a single cube into a powerful double,
    # both ends tied to the hands' flow) goes: a wrong arc reads as broken, a missing one does not
    left = {id(s) for s in same_way_arcs(notes, arcs)}
    arcs[:] = [s for s in arcs if id(s) not in left]
    return turned


ARC_TAIL_SLACK_S = 0.65   # (as in placement.py) an arc on a held note lands this soon after it ends
ROLL_GAP_S = (0.045, 0.09)  # a drum roll's hits come this fast (a thirty-second note at most tempos) ...
ROLL_MIN = 5                # ... at least this many, evenly
CHAINS_MAX = {"Easy": 0, "Normal": 2, "Hard": 3, "Expert": 5, "ExpertPlus": 6}   # per level (official maps: 2.5-6)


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


def make_chains(notes: list[Note], a, bpm: float, diff: str, rng: random.Random, spans: list | None = None,
                arc_ends: set | None = None) -> list[dict]:
    """Chains (burst sliders: an arrow cube and a short trail of slices, cut in one swing) where
    the song plays a drum roll or a quick flutter (find_rolls): the cube on the roll's first hit,
    the slices for the flutter after it, kept short like official chains. A song without rolls
    gets none. arc_ends: (beat, color) of cubes arcs start or end on: no chain there."""
    want = CHAINS_MAX.get(diff, 0)
    if not want or len(notes) < 2:
        return []
    beat = 60.0 / bpm
    sc, squish = CHAIN_SHAPE[diff]
    cands = []
    for t0, t1, n_hits in find_rolls(a):
        for n in notes:
            if abs(n.t - t0) > 0.08 or n.d == 8 or (round(n.b, 4), n.c) in (arc_ends or set()):
                continue
            vx, vy = VEC[n.d]
            tx, ty = n.x + vx, n.y + vy
            if not (0 <= tx <= 3 and 0 <= ty <= 2):
                continue
            nxt = next((m for m in notes if m.c == n.c and m.t > n.t), None)
            if nxt is not None and nxt.t - n.t < 0.25 * beat + 0.2:
                continue                                    # the hand must be free for the chain
            if any(m.c != n.c and abs(m.t - n.t) < 0.5 * beat and (m.x, m.y) in ((n.x, n.y), (tx, ty)) for m in notes):
                continue
            cands.append((n_hits + a.strength(t0), n, tx, ty))
            break
    cands.sort(key=lambda z: -z[0])
    chains = []
    for _, n, tx, ty in cands[:want]:
        chains.append({"b": round(n.b, 4), "x": n.x, "y": n.y, "c": n.c, "d": n.d,
                       "tb": round(n.b + 0.25, 4), "tx": tx, "ty": ty, "sc": sc, "s": squish})
    chains.sort(key=lambda s: s["b"])
    return chains


BOMB_REACH_S = 1.2       # a bomb is not where a hand reaches for a cube coming this soon after it


def in_reach(x: int, y: int, t: float, notes: list[Note]) -> Note | None:
    """The cube a hand reaches up for past cell (x, y) at time t: a bomb in the middle or top row
    with a cube coming in that row, a lane or less from it, within BOMB_REACH_S (the hand rises
    to where the bomb just was; a generated bomb there has no purpose). Low bombs beside low cubes
    stay allowed: human maps have them in about half their bombs. None if none."""
    if y < 1:
        return None
    for n in notes:
        if 0 < n.t - t <= BOMB_REACH_S and n.y == y and abs(n.x - x) <= 1:
            return n
    return None


def bombs_in_reach(notes: list[Note], bombs: list[Bomb]) -> list[tuple]:
    """(bomb, cube) pairs: a bomb in the spot a hand reaches into for its next cube (in_reach)."""
    out = []
    for b in bombs:
        n = in_reach(b.x, b.y, b.t, notes)
        if n is not None:
            out.append((b, n))
    return out


BOMB_CELLS = [(x, 0) for x in (0, 3, 1, 2)] + [(x, 2) for x in (1, 2)]   # where generated bombs go (bottom row first)


def bomb_cell_free(x: int, y: int, bt: float, notes: list[Note], hands: dict, paths: list, clear: float,
                   walls=(), blades=None) -> bool:
    """Whether a generated bomb may go in cell (x, y) at bt seconds: away from cubes (`clear` s), from
    the path of every arc, from where a hand reaches for its next cube (in_reach), from the line a
    hand travels between its hit before and after, out of every wall, and with `blades`
    (sabers.Blades) at least sabers.BLADE_CLEAR from where the sabers swing as the preview moves them
    (the wind-up before a cut, the follow-through after it, where a blade waits in between)."""
    for n in notes:
        if abs(n.t - bt) < clear and max(abs(n.x - x), abs(n.y - y)) <= 1:
            return False
    if on_arc_path(paths, bt, x, y):
        return False
    # not where a hand reaches for its next cube (a top-row bomb just before a top-row cube)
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
               blades=None) -> list[Bomb]:
    """A few bombs on free beats, each in a cell bomb_cell_free allows (away from the cubes, the arcs and
    the hands' paths; with `blades`, from where the sabers swing as the preview moves them)."""
    rate = BOMBS_PER_MIN[diff]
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


def clear_bomb_paths(notes: list[Note], bombs: list[Bomb], bpm: float, diff: str, arcs: list | None, blades,
                     walls=()) -> list[tuple[Bomb, Bomb | None]]:
    """Every bomb the sabers swing within sabers.BLADE_CLEAR of (`blades`, as the preview moves them)
    moves to the nearest cell at the same moment that bomb_cell_free allows, or goes: (bomb, where it
    is now: the same bomb, a moved one, or None) for each. The others stay exactly where they are."""
    import sabers as SB
    paths = [arc_path(s, bpm) for s in (arcs or [])]
    hands = {c: [n for n in notes if n.c == c] for c in (0, 1)}
    clear = BOMB_CLEARANCE_S.get(diff, 0.3)
    out = []
    for b in bombs:
        if blades.clearance(b.t, b.x, b.y)[0] >= SB.BLADE_CLEAR:
            out.append((b, b))
            continue
        cells = sorted((xy for xy in BOMB_CELLS if xy != (b.x, b.y)),
                       key=lambda xy: (abs(xy[0] - b.x) + abs(xy[1] - b.y), xy[1] != 0, xy[0]))
        spot = next((xy for xy in cells if bomb_cell_free(xy[0], xy[1], b.t, notes, hands, paths, clear, walls, blades)), None)
        out.append((b, Bomb(b.b, spot[0], spot[1], b.t) if spot else None))
    return out


def make_walls(notes: list[Note], bombs: list[Bomb], a, bpm: float, diff: str, budget_s_per_min: float,
               rng: random.Random, arcs: list | None = None) -> list[Wall]:
    """Side-lane walls (all levels), centre-lane walls (Normal+), duck walls (Hard+), only where
    nothing else is: no cube, bomb or arc path in the cells a wall takes away."""
    if len(notes) < 2:
        return []
    beat = 60.0 / bpm
    budget = budget_s_per_min * (notes[-1].t - notes[0].t) / 60.0
    objs = [(n.t, n.x, n.y) for n in notes] + [(b.t, b.x, b.y) for b in bombs]
    objs += [(t, int(round(x)), int(round(y))) for s in (arcs or []) for t, x, y in arc_path(s, bpm)]
    kinds = [("side", 0, 0, 1, 5), ("side", 3, 0, 1, 5)]
    if diff != "Easy":
        kinds += [("centre", 1, 0, 1, 5), ("centre", 2, 0, 1, 5)]
    if diff in ("Hard", "Expert", "ExpertPlus"):
        kinds += [("duck", 0, 2, 4, 3)]
    walls, used = [], 0.0

    def free(t0, t1, kind, x):
        # Cells the player can't reach while the wall passes:
        #  side wall      -> its own lane
        #  centre wall    -> its lane AND everything beyond it (you lean to the other side)
        #  duck wall      -> every row above the bottom one (you are crouching)
        if kind == "side":
            lanes, rows = {x}, {0, 1, 2}
        elif kind == "centre":
            lanes, rows = ({0, 1} if x == 1 else {2, 3}), {0, 1, 2}
        else:
            lanes, rows = {0, 1, 2, 3}, {1, 2}
        # A wall also hides what comes right behind it: keep its lanes clear for a
        # while after it passes (about a second), not only while it passes.
        hide = max(1.0, 2 * beat)
        for (t, ox, oy) in objs:
            if t0 - 0.4 <= t <= t1 + hide and ox in lanes and oy in rows:
                return False
        return all(not (t0 < wl.t_end + 0.5 and wl.t < t1 + 0.5) for wl in walls)

    # candidate start times: every beat of the song, longest-quiet first per lane
    t = notes[0].t + 2 * beat
    starts = []
    while t < notes[-1].t - 2 * beat:
        starts.append(t)
        t += beat
    rng.shuffle(starts)
    for t0 in starts:
        if used >= budget:
            break
        for kind, x, y, w, h in rng.sample(kinds, len(kinds)):
            length = beat * (rng.choice((1, 2)) if kind == "duck" else rng.choice((1, 2, 3)))
            if free(t0, t0 + length, kind, x):
                walls.append(Wall(round(t0 * bpm / 60.0, 4), x, y, round(length * bpm / 60.0, 4), w, h, t0, t0 + length))
                used += length
                break
    clear_wall_entries(notes, walls, bpm)
    walls.sort(key=lambda wl: wl.b)
    return walls


WALL_ENTRY_PAD_S = 0.1     # a wall this close in time to a cube counts as beside it


def wall_entry_blocks(notes: list[Note], walls: list[Wall]) -> list:
    """(cube, wall) pairs: a wall right beside a cube on the side its swing comes from (a "->"
    cube with a wall on its left): the saber would have to come through the wall."""
    from bsmap import entry_cells, wall_covers
    out = []
    for n in notes:
        cells = entry_cells(n.x, n.y, n.d)
        if not cells:
            continue
        for w in walls:
            if w.t - WALL_ENTRY_PAD_S <= n.t <= w.t_end + WALL_ENTRY_PAD_S and any(wall_covers(w, cx, cy) for cx, cy in cells):
                out.append((n, w))
                break
    return out


def clear_wall_entries(notes: list[Note], walls: list[Wall], bpm: float) -> int:
    """Walls are scenery: where one stands on the side a cube's swing comes from, the wall is cut
    short around that cube (the longer part kept, dropped when too short). Returns how many."""
    done = 0
    for _ in range(len(walls) * 2 + 5):
        hits = wall_entry_blocks(notes, walls)
        if not hits:
            break
        n, w = hits[0]
        parts = [(w.t, n.t - 0.2), (n.t + 0.2, w.t_end)]
        t0, t1 = max(parts, key=lambda p: p[1] - p[0])
        walls.remove(w)
        if t1 - t0 >= 0.3:
            walls.append(Wall(round(t0 * bpm / 60.0, 4), w.x, w.y, round((t1 - t0) * bpm / 60.0, 4), w.w, w.h, t0, t1))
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


def beatmap_v4(notes, walls, bombs, arcs, chains, version: str = "4.1.0") -> dict:
    """A v4 level file. arcs and chains come in as the v3 dicts make_arcs/make_chains produce."""
    nd, bd, od, ad, cd = _Table(), _Table(), _Table(), _Table(), _Table()
    out = {
        "version": version,
        "colorNotes": [{"b": round(n.b, 4), "r": 0, "i": nd.add(x=n.x, y=n.y, c=n.c, d=n.d, a=0)} for n in notes],
        "bombNotes": [{"b": round(b.b, 4), "r": 0, "i": bd.add(x=b.x, y=b.y)} for b in bombs],
        "arcs": [{"hb": s["b"], "tb": s["tb"], "hr": 0, "tr": 0,
                  "hi": nd.add(x=s["x"], y=s["y"], c=s["c"], d=s["d"], a=0),
                  "ti": nd.add(x=s["tx"], y=s["ty"], c=s["c"], d=s["tc"], a=0),
                  "ai": ad.add(m=s.get("mu", 1), tm=s.get("tmu", 1), a=s.get("m", 0))} for s in arcs],
        "chains": [{"hb": s["b"], "tb": s["tb"], "hr": 0, "tr": 0,
                    "i": nd.add(x=s["x"], y=s["y"], c=s["c"], d=s["d"], a=0),
                    "ci": cd.add(tx=s["tx"], ty=s["ty"], c=s["sc"], s=s["s"])} for s in chains],
        "obstacles": [{"b": round(w.b, 4), "r": (w.src or {}).get("r", 0),
                       "i": od.add(x=w.x, y=w.y, d=round(w.d, 4), w=w.w, h=w.h)} for w in walls],
    }
    out.update({"colorNotesData": nd.rows, "bombNotesData": bd.rows, "arcsData": ad.rows, "chainsData": cd.rows,
                "obstaclesData": od.rows})
    if version.split(".")[:2] >= ["4", "1"]:
        out.update({"njsEvents": [], "njsEventData": []})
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
    """A v2 level file: cubes, bombs, walls and lights in one file. The v2 format has no
    chains (and arcs only in its last revision), so a v2 level carries neither."""
    objs = [{"_time": round(n.b, 4), "_lineIndex": n.x, "_lineLayer": n.y, "_type": n.c, "_cutDirection": n.d} for n in notes]
    objs += [{"_time": round(b.b, 4), "_lineIndex": b.x, "_lineLayer": b.y, "_type": 3, "_cutDirection": 0} for b in bombs]
    objs.sort(key=lambda o: (o["_time"], o["_type"]))
    return {"_version": "2.0.0",
            "_notes": objs,
            # v2 walls are full height (type 0) or a crouch wall (type 1)
            "_obstacles": [{"_time": round(w.b, 4), "_lineIndex": w.x, "_type": 1 if w.y >= 2 else 0,
                            "_duration": round(w.d, 4), "_width": w.w} for w in walls],
            "_events": [{"_time": e["_time"], "_type": e["_type"], "_value": e["_value"]} for e in events_v2]}


def beatmap_v3(notes, walls, bombs, arcs, chains, events_v2) -> dict:
    return {
        "version": "3.3.0",
        "bpmEvents": [], "rotationEvents": [],
        "colorNotes": [{"b": round(n.b, 4), "x": n.x, "y": n.y, "c": n.c, "d": n.d, "a": 0} for n in notes],
        "bombNotes": [{"b": b.b, "x": b.x, "y": b.y} for b in bombs],
        "obstacles": [{"b": w.b, "x": w.x, "y": w.y, "d": w.d, "w": w.w, "h": w.h} for w in walls],
        "sliders": arcs, "burstSliders": chains, "waypoints": [],
        "basicBeatmapEvents": lights_v3(events_v2), "colorBoostBeatmapEvents": [],
        "lightColorEventBoxGroups": [], "lightRotationEventBoxGroups": [], "lightTranslationEventBoxGroups": [],
        "vfxEventBoxGroups": [], "_fxEventsCollection": {"_fl": [], "_il": []},
        "basicEventTypesWithKeywords": {"d": []}, "useNormalEventsAsCompatibleEvents": True, "customData": {},
    }
