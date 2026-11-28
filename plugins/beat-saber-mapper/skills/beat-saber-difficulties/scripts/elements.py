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
import random

from bsmap import Bomb, Note, Wall

# Upper limits, well below what human v3 maps use: elements only where they clearly fit
# (an arc needs a sound held from one hit to the next, a chain a fast run, a bomb a free beat).
ARCS_PER_MIN = {"Easy": 2, "Normal": 3, "Hard": 4, "Expert": 5, "ExpertPlus": 6}
# official maps: chains from Normal (~2-6 per song), bombs rare below Expert
CHAINS_PER_MIN = {"Easy": 0, "Normal": 0.5, "Hard": 0.8, "Expert": 1.2, "ExpertPlus": 2.0}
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


def _sustain(a, t0: float, t1: float) -> float:
    """0..1: how much the music holds a sound (loud but few new onsets) between t0 and t1."""
    if t1 - t0 < 0.2:
        return 0.0
    i0, i1 = a.frame(t0 + 0.08), a.frame(t1 - 0.08)
    if i1 <= i0:
        return 0.0
    flux = float(a.flux[i0:i1].mean())
    loud = float(a.rms[i0:i1].mean())
    return max(0.0, min(1.0, loud * 1.5)) * max(0.0, 1.0 - flux / (a.flux.mean() * 2 + 1e-9))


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


def make_arcs(notes: list[Note], a, bpm: float, diff: str, rng: random.Random) -> list[dict]:
    dur_min = (notes[-1].t - notes[0].t) / 60 if len(notes) > 1 else 1
    want = int(round(ARCS_PER_MIN[diff] * dur_min))
    cands = []
    for c in (0, 1):
        hand = [n for n in notes if n.c == c]
        for x, y in zip(hand, hand[1:]):
            gb = y.b - x.b
            if not 1.0 <= gb <= 2.0 or x.d == 8 or y.d == 8:
                continue
            # the other hand must not be busy in between (an arc over a stream of hits reads as noise)
            if any(n.c != c and x.t < n.t < y.t for n in notes):
                continue
            # never a cube next to where the arc lands, on the side it arrives from
            if arc_blocked(x, y, notes):
                continue
            score = _held(a, x.t, y.t) + 0.2 * math.exp(-abs(gb - ARC_LEN[diff]))
            cands.append((score, x, y))
    cands.sort(key=lambda z: -z[0])
    arcs, used = [], set()
    for score, x, y in cands:
        if len(arcs) >= want or score < ARC_MIN_FIT:
            break
        if id(x) in used:      # one arc starts on a note at most
            continue
        used.add(id(x))
        arcs.append({"b": round(x.b, 4), "c": x.c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                     "tb": round(y.b, 4), "tx": y.x, "ty": y.y, "tc": y.d, "tmu": 1, "m": 0})
    arcs.sort(key=lambda s: s["b"])
    return arcs


def make_chains(notes: list[Note], a, bpm: float, diff: str, rng: random.Random) -> list[dict]:
    rate = CHAINS_PER_MIN[diff]
    if not rate or len(notes) < 2:
        return []
    dur_min = (notes[-1].t - notes[0].t) / 60
    want = int(round(rate * dur_min))
    beat = 60.0 / bpm
    sc, squish = CHAIN_SHAPE[diff]
    cands = []
    for i, n in enumerate(notes):
        if n.d == 8:
            continue
        vx, vy = VEC[n.d]
        tx, ty = n.x + vx, n.y + vy
        if not (0 <= tx <= 3 and 0 <= ty <= 2):
            continue
        # the hand must be free for the chain plus a little
        nxt = next((m for m in notes[i + 1:] if m.c == n.c), None)
        if nxt is not None and nxt.t - n.t < 0.5 * beat + 0.25:
            continue
        # nothing of the other hand in the cells the chain passes through, meanwhile
        if any(m.c != n.c and abs(m.t - n.t) < 0.5 * beat and (m.x, m.y) in ((n.x, n.y), (tx, ty)) for m in notes):
            continue
        # fast sounds right after the hit
        busy = sum(a.strength(n.t + k * beat / 4) for k in (1, 2))
        cands.append((busy, n, tx, ty))
    cands.sort(key=lambda z: -z[0])
    chains, taken = [], []
    for busy, n, tx, ty in cands:
        if len(chains) >= want:
            break
        if any(abs(n.t - t) < 4 * beat for t in taken):   # spread them out
            continue
        taken.append(n.t)
        chains.append({"b": round(n.b, 4), "x": n.x, "y": n.y, "c": n.c, "d": n.d,
                       "tb": round(n.b + 0.25, 4), "tx": tx, "ty": ty, "sc": sc, "s": squish})
    chains.sort(key=lambda s: s["b"])
    return chains


def make_bombs(notes: list[Note], a, bpm: float, diff: str, rng: random.Random, beats) -> list[Bomb]:
    rate = BOMBS_PER_MIN[diff]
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
    bombs, last = [], -9.0
    for strength, bt in cands:
        if len(bombs) >= want:
            break
        cells = [(x, 0) for x in (0, 3, 1, 2)] + [(x, 2) for x in (1, 2)]
        rng.shuffle(cells)
        cells.sort(key=lambda xy: xy[1] != 0)      # bottom row first, like human maps
        for (x, y) in cells:
            ok = True
            for n in notes:
                if abs(n.t - bt) < clear and max(abs(n.x - x), abs(n.y - y)) <= 1:
                    ok = False
                    break
            if not ok:
                continue
            # not on the line a hand travels between its hit before and after
            # (only matters when that hand is actually moving at the bomb's moment)
            for c, hn in hands.items():
                prev = next((n for n in reversed(hn) if n.t <= bt), None)
                nxt = next((n for n in hn if n.t > bt), None)
                if prev and nxt and nxt.t - prev.t < 1.0 and _seg_dist(x, y, prev.x, prev.y, nxt.x, nxt.y) < 0.9:
                    ok = False
                    break
            if ok and all(abs(bt - b.t) > 0.5 for b in bombs):
                bombs.append(Bomb(round(bt * bpm / 60.0, 4), x, y, bt))
                break
    bombs.sort(key=lambda b: b.b)
    return bombs


def make_walls(notes: list[Note], bombs: list[Bomb], a, bpm: float, diff: str, budget_s_per_min: float,
               rng: random.Random) -> list[Wall]:
    """Side-lane walls (all levels), centre-lane walls (Normal+), duck walls (Hard+), only where nothing else is."""
    if len(notes) < 2:
        return []
    beat = 60.0 / bpm
    budget = budget_s_per_min * (notes[-1].t - notes[0].t) / 60.0
    objs = [(n.t, n.x, n.y) for n in notes] + [(b.t, b.x, b.y) for b in bombs]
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
    walls.sort(key=lambda wl: wl.b)
    return walls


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
