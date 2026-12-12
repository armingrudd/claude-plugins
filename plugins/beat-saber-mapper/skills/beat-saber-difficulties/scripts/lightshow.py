"""A song's lights, made for the environment it is played in.

Each of the game's environments has lights of its own (references/environment-lights.json, read
from the game): the older ones are lit only by basic light events, each event type one set of
lights (the left lasers, the rings, the track, a logo...); the newer ones mostly by light groups
(event box groups), where an event lights a group's elements all at once or one after another,
and turns them. Writing the same events for every environment leaves most of a newer one dark and
switches odd things in some older ones (rain, a mode, a character), so the lights are made from
what the song's environment has:

- the song falls into sections by how loud it is (calm, building, loud, peak); each section has
  its colour, the next one the other colour;
- each hand's cuts flash the lights on its side of the environment in its own colour;
- the beat pulses the lights in the middle; rings and other shapes light up bar by bar, in a wave
  through their elements when it gets loud; the steady lights of the scene (floor, buildings,
  ambient light) take the section's colour, brighter when it is louder;
- rings spin and laser speeds change with the sections, and in the newer environments the lights
  that turn sway further the louder it gets (and settle when it is calm);
- the strongest hits of the loud parts flash white where the environment has white light, and the
  peaks switch to the boost colours;
- the lights come up with the music; a beat after the last cut they fade, nothing lights up
  again, and they go out, the turning lights back where they started.

Event types an environment uses for something other than light (rain, a laser mode, a character,
tower heights, the old rotation events) are never written. The v2 format has no light groups, no
white and no transitions, so a v2 song keeps to basic events (look.py gives it an older
environment). make() plans the show in seconds; the writers put it on the song's beats.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np

REF_PATH = Path(__file__).resolve().parent.parent / "references" / "environment-lights.json"

LEVEL_BRIGHT = (0.55, 0.8, 1.0, 1.2)      # a flash's brightness by section level (calm, building, loud, peak)
SCENE_BRIGHT = (0.25, 0.4, 0.55, 0.7)     # the steady lights of the scene
SWAY_DEG = (0.0, 20.0, 35.0, 50.0)        # how far the turning lights sway, by section level
SPEEDS = ((1, 2), (3, 4), (5, 6), (7, 8))  # laser speeds by section level (two, so a change re-aims them)
FLASH_BEATS = 1.0                          # a hand flash fades out over at most this many beats
OUT_BEATS = 4                              # the lights go out this many beats after the last cut
MAX_ROTATING = 6                           # light groups that sway, at most
MAX_HAND_GROUPS = 2                        # light groups per side that flash with a hand's cuts

# words that mark an environment track as no light, whatever its toolbar says
_NOT_LIGHT = {"video", "alpha", "mask", "gradient", "displacement", "noise", "iridescence", "scratches", "switch",
              "strength", "transforms", "movement", "scale", "offset"}
_LASER = {"laser", "lasers", "beam", "beams", "spot", "spots", "spotlight", "spotlights", "projector", "projectors",
          "rays", "lashers", "flags", "sunbeams"}
_SHAPE = {"ring", "rings", "circle", "circles", "square", "squares", "arc", "arcs", "tunnel", "tunnels", "triangle",
          "chevron", "cones", "diamond", "spheres", "cubes", "corners", "lines", "heart", "teeth", "radial", "rainbow",
          "gate", "spike"}
_SCENE = {"floor", "runway", "lane", "lanes", "track", "platform", "player", "players", "stands", "spectrogram",
          "spectrograms", "window", "windows", "buildings", "building", "mountain", "mountains", "sky", "background",
          "ambient", "particles", "dust", "water", "aurora", "moon", "sun", "fire", "display", "screens", "house",
          "houses", "roofs", "roof", "pillar", "pillars", "towers", "tower", "logo", "logos", "stage", "stairs", "panels",
          "trains", "vinyls", "speaker", "silhouette", "contour", "face", "eyes", "strings", "column", "columns",
          "underground", "environment", "door", "ceiling", "goal", "field", "castle", "interior", "bloom", "cherry"}

_ENVS: dict | None = None


def environments() -> dict:
    """The game's environments by the name maps use, with their lights."""
    global _ENVS
    if _ENVS is None:
        _ENVS = json.loads(REF_PATH.read_text(encoding="utf-8"))["environments"]
    return _ENVS


def _key(s) -> str:
    return "".join(ch for ch in str(s or "").lower() if ch.isalnum())


def spec(env: str | None) -> dict:
    """An environment's lights (with its map name as "id"); the default environment's when unknown."""
    envs = environments()
    if env in envs:
        return {**envs[env], "id": env}
    k = _key(env)
    for n, v in envs.items():
        if k and k in (_key(n), _key(n.removesuffix("Environment")), _key(v.get("name"))):
            return {**v, "id": n}
    return {**envs["DefaultEnvironment"], "id": "DefaultEnvironment"}


def has_groups(env: str | None) -> bool:
    """Whether the environment is lit mostly by light groups (the v2 format cannot light it)."""
    return bool(spec(env)["groups"])


def _words(name: str) -> list[str]:
    return re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name)).lower())


def _side(name: str) -> str:
    w = set(_words(name))
    left, right = bool(w & {"left", "l"}), bool(w & {"right", "r"})
    return "L" if left and not right else "R" if right and not left else "C"


def _kind(name: str) -> str:
    w = set(_words(name))
    return "laser" if w & _LASER else "shape" if w & _SHAPE else "scene" if w & _SCENE else "other"


# ---------------------------------------------------------------------------
# the show
# ---------------------------------------------------------------------------
@dataclass
class Cue:
    """One event box group: a light group's events from `t` (seconds) on, each (offset in beats, ...).
    Colour events: (offset, "on" | "to" | "hold", colour 0 left / 1 right / 2 white, brightness);
    rotation events: (offset, easing -1 instant / 3 in and out, degrees)."""
    t: float
    g: int
    kind: str                      # "color" or "rotation"
    events: list
    w: float = 0.0                 # beats from the first element to the last (a wave through the group)
    reverse: bool = False
    dist: float = 0.0              # brightness (colour) or degrees (rotation) from the first element to the last
    axis: int = 0                  # rotation: 0 x, 1 y, 2 z


@dataclass
class Show:
    env: str
    basic: list = field(default_factory=list)      # (seconds, type, value, brightness)
    boost: list = field(default_factory=list)      # (seconds, on)
    cues: list = field(default_factory=list)       # Cue

    def basic_events(self, to_beat) -> list[dict]:
        """The basic light events as v2-style dicts (_time in beats, _floatValue the brightness)."""
        return [{"_time": round(float(to_beat(t)), 4), "_type": typ, "_value": v, "_floatValue": round(f, 3)}
                for t, typ, v, f in sorted(self.basic, key=lambda e: (e[0], e[1]))]


@dataclass
class _Bar:
    t0: float
    t1: float
    level: int
    colour: int
    k: int                         # the bar's number within its section
    beats: list


@dataclass
class _Plan:
    spb: float
    bars: list
    sections: list                 # (t0, t1, level, colour)
    hits: list                     # (t, hand, big, huge, level, bar index, fade beats)
    start: float
    last: float                    # the last cut
    out: float                     # the lights are out


def _plan(notes, beats, a, bpm: float) -> _Plan | None:
    spb = 60.0 / float(bpm)
    bt = np.asarray([float(b) for b in beats if 0 <= float(b) < a.duration], dtype=float)
    if len(bt) < 8:
        return None
    ns = sorted(notes, key=lambda n: n.t)
    first = ns[0].t if ns else float(bt[0])
    last = ns[-1].t if ns else float(bt[-1])
    starts = bt[::4]
    ends = np.append(starts[1:], starts[-1] + 4 * spb)
    e = np.array([a.loudness(t0, t1) for t0, t1 in zip(starts, ends)])
    es = np.array([float(np.median(e[max(0, i - 1):i + 2])) for i in range(len(e))])
    body = float(np.median(es))
    music = next((i for i, v in enumerate(es) if v >= 0.3 * body), 0)        # where the music comes in
    near_first = max(0, int(np.searchsorted(starts, first - 2 * spb, side="right")) - 1)
    i0 = min(music, near_first)
    i1 = max(i0, int(np.searchsorted(starts, last, side="right")) - 1)       # the bar of the last cut
    sel = es[i0:i1 + 1]
    q1, q2, q3 = (float(x) for x in np.quantile(sel, [0.35, 0.7, 0.9]))
    lev = [0 if v < q1 else 1 if v < q2 else 2 if v < q3 else 3 for v in sel]
    runs: list[list[int]] = []                                               # [first bar, level, bars]
    for i, lv in enumerate(lev):
        if runs and runs[-1][1] == lv:
            runs[-1][2] += 1
        else:
            runs.append([i, lv, 1])
    merged: list[list[int]] = []
    for r in runs:                                     # a lone bar goes with the section before it
        if merged and (r[2] < 2 or merged[-1][1] == r[1]):
            merged[-1][2] += r[2]
        else:
            merged.append(list(r))
    if len(merged) > 1 and merged[0][2] < 2:           # (a lone first bar with the section after it)
        merged[1][0], merged[1][2] = merged[0][0], merged[1][2] + merged[0][2]
        merged.pop(0)
    sections, bars = [], []
    for si, (b0, lv, n) in enumerate(merged):
        colour = (si + 1) % 2                          # the first section blue, then red, then blue...
        j0, j1 = i0 + b0, i0 + b0 + n                  # (bars j0 .. j1-1)
        sections.append((float(starts[j0]), float(ends[j1 - 1]), lv, colour))
        for k, j in enumerate(range(j0, j1)):
            bars.append(_Bar(float(starts[j]), float(ends[j]), lv, colour ^ ((k // 8) % 2 if lv >= 2 else 0), k,
                             [float(x) for x in bt[4 * j:4 * j + 4]]))
    bar_t = [b.t0 for b in bars]
    strength = [a.percentile(n.t) for n in ns]
    where = [max(0, min(len(bars) - 1, int(np.searchsorted(bar_t, n.t, side="right")) - 1)) for n in ns]
    big_q = float(np.quantile(strength, 0.9)) if strength else 1.0
    # the hits that flash white: the strongest of the loud sections, at most one a bar (many cuts can
    # share the top strength, so the cap keeps it an accent)
    loud = [p for p, bi in zip(strength, where) if bars[bi].level >= 2]
    huge_q = float(np.quantile(loud, 0.9)) if loud else 2.0
    flashed: set = set()
    huge = []
    for p, bi in zip(strength, where):
        huge.append(bars[bi].level >= 2 and p >= huge_q and bi not in flashed)
        if huge[-1]:
            flashed.add(bi)
    nxt: dict = {}
    hits = []
    for n, p, bi, hg in reversed(list(zip(ns, strength, where, huge))):
        gap = (nxt.get(n.c, n.t + 4 * spb) - n.t) / spb          # beats to the same hand's next cut
        nxt[n.c] = n.t
        hits.append((n.t, int(n.c), p >= big_q, hg, bars[bi].level, bi, max(0.25, min(FLASH_BEATS, 0.9 * gap))))
    hits.reverse()
    out = min(a.duration, last + OUT_BEATS * spb)
    return _Plan(spb, bars, sections, hits, float(starts[i0]), last, out)


def _val(colour: int, mode: str, v2: bool) -> int:
    """A basic light event's value: 1-4 blue (the right colour), 5-8 red (the left), 9-12 white;
    on, flash, fade, transition. v2.0.0 has no white and no transition."""
    if mode == "off":
        return 0
    if v2:
        colour = 0 if colour == 2 else colour
        mode = "on" if mode == "to" else mode
    return {0: 5, 1: 1, 2: 9}[colour] + {"on": 0, "flash": 1, "fade": 2, "to": 3}[mode]


def _basic_roles(sp: dict, v2: bool = False) -> dict:
    """What each of the environment's light events does in the show. A v2 file uses the light events
    up to type 9 only (the oldest readers do not take the later types as lights)."""
    lights = [(t, n) for t, role, n in sp["basic"] if role == "light" and not set(_words(n)) & _NOT_LIGHT
              and (t < 10 or not v2)]
    amb = [t for t, n in lights if "ambient" in _words(n)]
    place = [t for t, n in lights if set(_words(n)) & {"player", "players", "platform"} and t not in amb]
    rest = [(t, n) for t, n in lights if t not in amb and t not in place]
    left = [t for t, n in rest if _side(n) == "L"]
    right = [t for t, n in rest if _side(n) == "R"]
    mid = [(t, n) for t, n in rest if _side(n) == "C"]
    rings = [t for t, n in mid if set(_words(n)) & {"ring", "rings"}]
    others = [(t, n) for t, n in mid if t not in rings]
    beat = next((t for t, n in others if _kind(n) == "laser"), None)
    if beat is None and others:
        beat = 0 if any(t == 0 for t, _ in others) else others[0][0]
    accent = 4 if any(t == 4 for t, _ in others) and beat != 4 else next((t for t, _ in reversed(others) if t != beat), None)
    extras = [t for t, _ in others if t not in (beat, accent)]
    if not left and not right:                          # no lights on the sides: the hands share the others
        pool = extras if len(extras) >= 2 else []
        left, right, extras = pool[:len(pool) // 2], pool[len(pool) // 2:], [t for t in extras if t not in pool]
    if bool(left) != bool(right):                       # (lights on one side only: they flash for both hands)
        left = right = left or right
    return {"amb": amb, "place": place, "left": left, "right": right, "rings": rings, "beat": beat, "accent": accent,
            "extras": extras, "spin": [t for t, role, _ in sp["basic"] if role == "ring_spin"],
            "zoom": [t for t, role, _ in sp["basic"] if role == "ring_zoom"],
            "speed": [t for t, role, _ in sp["basic"] if role == "speed"]}


def _basic_show(show: Show, plan: _Plan, sp: dict, white: bool, v2: bool) -> None:
    r = _basic_roles(sp, v2)
    spb = plan.spb

    def add(t, typ, colour, mode, f=1.0):
        if typ is not None and t >= 0:
            show.basic.append((round(t, 4), typ, _val(colour, mode, v2), float(f)))

    def every(lst, t, colour, mode, f=1.0):
        for typ in lst:
            add(t, typ, colour, mode, f)
    lit = [t for t in [r["beat"], r["accent"]] + r["rings"] + r["extras"] + r["left"] + r["right"] + r["place"] + r["amb"]
           if t is not None]
    lit = list(dict.fromkeys(lit))
    for si, (t0, t1, lv, col) in enumerate(plan.sections):
        f = LEVEL_BRIGHT[lv]
        every(r["amb"], t0, col, "on" if v2 or si == 0 else "to", SCENE_BRIGHT[lv] * 2)
        every([x for x in [r["beat"], r["accent"]] + r["extras"] if x is not None], t0, col,
              "flash" if lv >= 2 else "fade", f)
        for typ in r["spin"]:
            show.basic.append((round(t0, 4), typ, 0, 1.0))
        if si:
            for typ in r["zoom"]:
                show.basic.append((round(t0, 4), typ, 0, 1.0))
    for bar in plan.bars:
        lv, col, k, f = bar.level, bar.colour, bar.k, LEVEL_BRIGHT[bar.level]
        other = 1 - col
        if lv == 0:
            if k % 2 == 0:
                every(r["rings"], bar.t0, col, "fade", f)
                every(r["extras"], bar.t0, col, "fade", f * 0.8)
            add(bar.t0, r["beat"], col, "fade", f)
        elif lv < 3:
            every(r["rings"], bar.t0, col, "fade", f)
        else:
            every(r["rings"], bar.t0, col, "flash", f)
            every(r["rings"], bar.t0 + 2 * spb, other, "fade", f)
        if lv >= 2:
            every(r["place"], bar.t0, col, "fade", f)
        if lv >= 1 and k % 2 == 0 or k == 0:
            for typ in r["speed"]:
                show.basic.append((round(bar.t0, 4), typ, SPEEDS[lv][(k // 2) % 2], 1.0))
        if (lv == 0 and k % 4 == 0) or (lv == 1 and k % 2 == 0) or lv >= 2:
            for typ in r["spin"]:
                show.basic.append((round(bar.t0, 4), typ, 0, 1.0))
        if lv == 3 and k % 4 == 2:
            for typ in r["zoom"]:
                show.basic.append((round(bar.t0, 4), typ, 0, 1.0))
        for j, t in enumerate(bar.beats):
            if lv == 1:
                add(t, r["beat"], col if j % 2 == 0 else other, "flash", f)
            elif lv >= 2:
                add(t, r["beat"], col, "fade", f)
                if lv == 3:
                    add(t + spb / 2, r["beat"], other, "fade", f * 0.8)
            if lv >= 1 and r["extras"]:
                add(t, r["extras"][(4 * k + j) % len(r["extras"])], col if k % 2 == 0 else other, "fade", f)
    for t, hand, big, huge, lv, bi, _ in plan.hits:
        side = r["left"] if hand == 0 else r["right"]
        if side:
            use = side if lv >= 2 else [side[bi % len(side)]]
            every(use, t, hand, "flash" if lv >= 1 else "fade", LEVEL_BRIGHT[lv])
        if huge:
            every([x for x in (r["accent"], r["beat"]) if x is not None], t, 2 if white else hand, "flash", 1.2)
        elif big:
            add(t, r["accent"], hand, "flash", LEVEL_BRIGHT[lv])
            every(r["place"], t, hand, "flash", LEVEL_BRIGHT[lv])
    if plan.sections:                                   # the end: everything fades, then goes out
        end = round(min(plan.last + spb, plan.out), 4)
        show.basic[:] = [e for e in show.basic if e[0] < end or e[1] not in lit]   # (nothing lights up after it)
        col = plan.sections[-1][3]
        every(lit, end, col, "fade", 1.0)
        every(lit, plan.out, col, "off")
        for typ in r["speed"]:
            show.basic.append((round(plan.out, 4), typ, 0, 1.0))


def _group_roles(sp: dict) -> dict:
    groups = [g for g in sp["groups"] if not set(_words(g["name"])) & _NOT_LIGHT]
    lit = [g for g in groups if "color" in g["tracks"]]
    hand: dict = {"L": [], "R": []}
    for s in "LR":
        c = sorted((g for g in lit if _side(g["name"]) == s),
                   key=lambda g: (_kind(g["name"]) != "laser", _kind(g["name"]) != "shape", g["id"]))
        hand[s] = c[:MAX_HAND_GROUPS]
    if not hand["L"] or not hand["R"]:
        hand = {"L": [], "R": []}
    used = {g["id"] for s in "LR" for g in hand[s]}
    rest = [g for g in lit if g["id"] not in used]
    beat = [g for g in rest if _kind(g["name"]) == "laser"][:4]
    used |= {g["id"] for g in beat}
    scene = [g for g in rest if g["id"] not in used and _kind(g["name"]) == "scene"]
    shape = [g for g in rest if g["id"] not in used and g not in scene]
    if not beat:
        beat, shape = shape[:2], shape[2:]
    turning = [g for g in groups if {"rotX", "rotY", "rotZ"} & set(g["tracks"])]
    turning.sort(key=lambda g: ("color" not in g["tracks"], _kind(g["name"]) != "laser", _kind(g["name"]) != "shape", g["id"]))
    return {"hand": hand, "beat": beat, "shape": shape, "scene": scene, "turn": turning[:MAX_ROTATING]}


def _axis(g: dict) -> tuple[int, float]:
    """The axis a group turns on, and how much further than the others (rings spin on z)."""
    tr = set(g["tracks"])
    if "rotZ" in tr and (_kind(g["name"]) == "shape" or not tr & {"rotX", "rotY"}):
        return 2, 2.0
    return (1, 1.0) if "rotY" in tr else (0, 1.0) if "rotX" in tr else (2, 2.0)


def _group_show(show: Show, plan: _Plan, sp: dict, white: bool) -> None:
    r = _group_roles(sp)
    spb = plan.spb

    def cue(t, g, events, **kw):
        if t >= 0:
            show.cues.append(Cue(round(t, 4), g["id"], "color", events, **kw))
    for t, hand, big, huge, lv, bi, fade in plan.hits:
        side = r["hand"]["L" if hand == 0 else "R"]
        if not side:
            continue
        colour = 2 if huge and white else hand
        for g in (side if lv >= 2 else [side[bi % len(side)]]):
            cue(t, g, [(0, "on", colour, LEVEL_BRIGHT[lv] + (0.2 if big else 0)), (round(fade, 3), "to", colour, 0.0)])
    for bar in plan.bars:
        lv, col, k = bar.level, bar.colour, bar.k
        other = 1 - col
        bl = bar.t1 - bar.t0
        beats_in_bar = max(1.0, bl / spb)
        for g in r["beat"]:
            if lv == 0:
                cue(bar.t0, g, [(0, "on", col, 0.5), (round(beats_in_bar - 0.5, 3), "to", col, 0.05)])
                continue
            for j, t in enumerate(bar.beats):
                c = col if lv >= 2 or j % 2 == 0 else other
                cue(t, g, [(0, "on", c, LEVEL_BRIGHT[lv]), (0.75, "to", c, 0.0)],
                    w=(0.0, 0.0, 0.25, 0.5)[lv], reverse=lv == 3 and j % 2 == 1)
        for i, g in enumerate(r["shape"]):
            c = col if i % 2 == 0 else other
            if lv == 0:
                if k % 2 == 0:
                    cue(bar.t0, g, [(0, "on", c, 0.5), (round(2 * beats_in_bar - 0.5, 3), "to", c, 0.2)], w=2.0)
            elif lv < 3:
                for h in ((0,) if lv == 1 else (0, 2)):
                    span = beats_in_bar if lv == 1 else beats_in_bar / 2
                    cue(bar.t0 + h * spb, g, [(0, "on", c, LEVEL_BRIGHT[lv]), (round(span - 0.5, 3), "to", c, 0.15)],
                        w=1.0 if lv == 1 else 0.5)
            else:
                for j, t in enumerate(bar.beats):
                    cue(t, g, [(0, "on", c, LEVEL_BRIGHT[lv]), (0.9, "to", c, 0.2)], w=0.25, reverse=j % 2 == 1)
    for t, hand, big, huge, lv, bi, _ in plan.hits:     # (first: a flash on a part's first beat wins over its glow)
        if huge and r["scene"]:
            col = plan.bars[bi].colour
            for g in r["scene"]:
                cue(t, g, [(0, "on", 2 if white else hand, 1.0), (1.0, "to", col, SCENE_BRIGHT[lv])])
    for si, (t0, t1, lv, col) in enumerate(plan.sections):
        b = SCENE_BRIGHT[lv]
        for g in r["scene"]:
            cue(t0, g, [(0, "on", col, min(1.2, b * 1.6)), (2.0, "to", col, b)])
    end = round(min(plan.last + spb, plan.out), 4)
    if plan.sections:                                   # the end: every lit group fades, then goes out
        show.cues[:] = [c for c in show.cues if c.t < end]                       # (nothing lights up after it)
        col = plan.sections[-1][3]
        for g in r["beat"] + r["shape"] + r["scene"] + r["hand"]["L"] + r["hand"]["R"]:
            cue(end, g, [(0, "on", col, 0.8), (2.0, "to", col, 0.0)])
            cue(plan.out, g, [(0, "on", col, 0.0)])
    # the lights that turn: still from the start, swaying from side to side in the louder sections
    # (further the louder, the right side mirroring the left), settling in the calm ones
    for gi, g in enumerate(r["turn"]):
        axis, more = _axis(g)
        sign = -1.0 if _side(g["name"]) == "R" or (gi % 2 and _side(g["name"]) == "C") else 1.0

        def turn(t, deg, ease, g=g, axis=axis, more=more, last=False):
            if t >= 0 and (last or t < end):            # (after the fade begins only the way back)
                fan = abs(deg) * 0.5
                show.cues.append(Cue(round(t, 4), g["id"], "rotation", [(0, ease, round(deg - fan / 2, 2))],
                                     dist=round(fan, 2), axis=axis))
        turn(plan.start, 0.0, -1)
        angle = 0.0
        for t0, t1, lv, _ in plan.sections:
            turn(t0, angle, -1)                         # (holds until the section's first sway)
            if lv == 0:
                if angle:
                    turn(min(t1, t0 + 8 * spb), 0.0, 3)
                    angle = 0.0
                continue
            per = 1 if lv == 3 else 2
            sec_bars = [b for b in plan.bars if t0 <= b.t0 < t1]
            for i in range(per - 1, len(sec_bars), per):
                angle = sign * more * SWAY_DEG[lv] * (1 if (i // per) % 2 == 0 else -1)
                turn(sec_bars[i].t1, angle, 3)
        turn(plan.out, 0.0, 3, last=True)


def _boost(show: Show, plan: _Plan, sp: dict) -> None:
    """Colour boost in the peaks (the custom colour schemes the plugin writes have boost colours in
    every environment; an environment's own scheme may have none, and then nothing changes)."""
    if not any(role == "boost" for _, role, _ in sp["basic"]):
        return
    on = False
    for t0, t1, lv, _ in plan.sections:
        if (lv == 3) != on:
            on = lv == 3
            show.boost.append((round(t0, 4), on))
    if on:
        show.boost.append((round(plan.out, 4), False))


def make(notes, beats, a, bpm: float, env: str | None = None, fmt: str = "v3") -> Show:
    """The song's lights for its environment `env` (a map name, e.g. "WeaveEnvironment"; None: the
    default environment), from its cuts (`notes`, the level the lights follow), its beats (seconds)
    and its audio. `fmt` "v2" keeps to what v2 files have (basic events, no white, no transitions)."""
    sp = spec(env)
    show = Show(env=sp["id"])
    plan = _plan(notes, beats, a, bpm)
    if plan is None:
        return show
    v2 = fmt == "v2"
    white = bool(sp["white"]) and not v2
    _basic_show(show, plan, sp, white, v2)
    if not v2 and sp["groups"]:
        _group_show(show, plan, sp, white)
    _boost(show, plan, sp)
    show.basic.sort(key=lambda e: (e[0], e[1]))
    show.boost.sort()
    seen, cues = set(), []
    for c in sorted(show.cues, key=lambda c: (c.t, c.kind, c.g)):     # (one cue per group and moment: the first)
        key = (c.t, c.kind, c.g)
        if key not in seen:
            seen.add(key)
            cues.append(c)
    show.cues = cues
    return show


# ---------------------------------------------------------------------------
# writing it: v2 events, v3 level parts, a v4 lightshow file
# ---------------------------------------------------------------------------
def plain_beats(bpm: float):
    """Seconds to beats on a plain grid."""
    return lambda t: float(t) * float(bpm) / 60.0


def v2_events(show: Show, to_beat) -> list[dict]:
    """The v2 `_events`: the basic light events and colour boost (type 5, 1 on and 0 off)."""
    ev = [{"_time": e["_time"], "_type": e["_type"], "_value": e["_value"]} for e in show.basic_events(to_beat)]
    ev += [{"_time": round(float(to_beat(t)), 4), "_type": 5, "_value": 1 if on else 0} for t, on in show.boost]
    return sorted(ev, key=lambda e: (e["_time"], e["_type"]))


def v3_parts(show: Show, to_beat) -> dict:
    """The lights of a v3 level file: basic events, colour boost, and the light groups' colour and
    rotation event box groups."""
    color, rotation = [], []
    for c in show.cues:                     # (fields left at their defaults are left out, as the editors write v3)
        b = round(float(to_beat(c.t)), 4)
        filt = {"f": 1, "p": 1, "t": 0, **({"r": 1} if c.reverse else {})}
        if c.kind == "color":
            color.append({"b": b, "g": c.g, "e": [{
                "f": filt, "w": c.w, "d": 1, "r": c.dist, "t": 1,
                "e": [{"b": round(float(off), 4), "i": {"on": 0, "to": 1, "hold": 2}[mode], "c": col, "s": round(br, 3)}
                      for off, mode, col, br in c.events]}]})
        else:
            rotation.append({"b": b, "g": c.g, "e": [{
                "f": filt, "w": c.w, "d": 1, "s": c.dist, "t": 1, "a": c.axis,
                "l": [{"b": round(float(off), 4), "e": ease, "r": deg} for off, ease, deg in c.events]}]})
    return {"basicBeatmapEvents": [{"b": e["_time"], "et": e["_type"], "i": e["_value"], "f": e["_floatValue"]}
                                   for e in show.basic_events(to_beat)],
            "colorBoostBeatmapEvents": [{"b": round(float(to_beat(t)), 4), "o": bool(on)} for t, on in show.boost],
            "lightColorEventBoxGroups": color, "lightRotationEventBoxGroups": rotation}


class _Table:
    """A v4 data table: equal rows are stored once and referred to by index."""

    def __init__(self):
        self.rows: list[dict] = []
        self.index: dict = {}

    def add(self, **row) -> int:
        key = tuple(sorted(row.items()))
        if key not in self.index:
            self.index[key] = len(self.rows)
            self.rows.append(row)
        return self.index[key]


def v4_lightshow(show: Show, to_beat) -> dict:
    """A v4 lightshow file. Every field is written, defaults too (an omitted colour-event easing
    means a linear transition and an omitted brightness means off)."""
    basic, boost, filters = _Table(), _Table(), _Table()
    cbox, cev, rbox, rev = _Table(), _Table(), _Table(), _Table()
    groups = []
    for c in show.cues:
        fi = filters.add(f=1, p=1, t=0, r=1 if c.reverse else 0, c=0, n=0, s=0, l=0, d=0)
        if c.kind == "color":
            bi = cbox.add(w=c.w, d=1, s=c.dist, t=1, b=0, e=0)
            lst = [{"b": round(float(off), 4),
                    "i": cev.add(p=1 if mode == "hold" else 0, e=-1 if mode in ("on", "hold") else 0, c=col,
                                 b=round(br, 3), f=0, sb=0, sf=0)} for off, mode, col, br in c.events]
            kind = 1
        else:
            bi = rbox.add(w=c.w, d=1, s=c.dist, t=1, b=0, e=0, a=c.axis, f=0)
            lst = [{"b": round(float(off), 4), "i": rev.add(p=0, e=ease, l=0, r=deg, d=0)} for off, ease, deg in c.events]
            kind = 2
        groups.append({"t": kind, "b": round(float(to_beat(c.t)), 4), "g": c.g, "e": [{"f": fi, "e": bi, "l": lst}]})
    return {"version": "4.0.0",
            "basicEvents": [{"b": e["_time"], "i": basic.add(t=e["_type"], i=e["_value"], f=e["_floatValue"])}
                            for e in show.basic_events(to_beat)],
            "basicEventsData": basic.rows,
            "colorBoostEvents": [{"b": round(float(to_beat(t)), 4), "i": boost.add(b=1 if on else 0)} for t, on in show.boost],
            "colorBoostEventsData": boost.rows, "waypoints": [], "waypointsData": [],
            "indexFilters": filters.rows, "eventBoxGroups": groups,
            "lightColorEventBoxes": cbox.rows, "lightColorEvents": cev.rows,
            "lightRotationEventBoxes": rbox.rows, "lightRotationEvents": rev.rows,
            "lightTranslationEventBoxes": [], "lightTranslationEvents": [], "fxEventBoxes": [], "floatFxEvents": [],
            "basicEventTypesWithKeywords": {"d": []}, "useNormalEventsAsCompatibleEvents": True}


def summary(show: Show) -> dict:
    """What the show uses, for the report."""
    sp = spec(show.env)
    kinds: dict = {}
    for c in show.cues:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    return {"environment": show.env, "basic_events": len(show.basic), "boost_switches": len(show.boost),
            "light_groups": len({c.g for c in show.cues if c.kind == "color"}), "group_events": kinds.get("color", 0),
            "turning_groups": len({c.g for c in show.cues if c.kind == "rotation"}),
            "white": bool(sp["white"]) and any(v in (9, 10, 11, 12) for _, _, v, _ in show.basic)
            or any(e[2] == 2 for c in show.cues if c.kind == "color" for e in c.events)}
