"""Read and write Beat Saber custom levels (Info.dat v2/v4, beatmap v2/v3/v4).

Everything is converted into one simple in-memory model so the analysis,
generator and checker never have to care which file version a map uses.
Only the standard library is used here.

The formats in short:
  v2  Info.dat: _difficultyBeatmapSets[] (one per mode) with _difficultyBeatmaps[].
      Level: _notes (type 0/1 block, 3 bomb), _obstacles (type 2, v2.6: a wall at its own row and
      height), _events (lights; type 100: a tempo change, its BPM in _floatValue) in one file.
  v3  Same Info.dat. Level: colorNotes, bombNotes, obstacles, sliders (arcs), burstSliders
      (chains), bpmEvents (tempo changes, per level), basicBeatmapEvents (lights).
  v4  Info.dat: song{}, audio{}, one flat difficultyBeatmaps[] list; every level names its
      beatmapDataFilename and a (shared) lightshowDataFilename.
      Level: every object is split in two: a list of moments (colorNotes: beat b, rotation
      r, index i) pointing into a table of shapes (colorNotesData: x, y, c, d, a). The same
      for bombNotes/bombNotesData, obstacles/obstaclesData (d = length in beats, w, h),
      arcs/arcsData (head and tail beats hb/tb, hi/ti = indices into colorNotesData,
      ai -> {m, tm, a}), chains/chainsData (hb, tb, i = head block, ci -> {tx, ty, c = links,
      s = squish}). Lights live in the lightshow file (basicEvents/basicEventsData).
      Tempo lives in AudioData.dat: bpmData regions {si, ei (sample range), sb, eb (beat
      range)}, shared by all levels.
  A v2 song may have the same tempo regions in BPMInfo.dat (_regions: _startSampleIndex,
  _endSampleIndex, _startBeat, _endBeat), written by the official editor, which also writes them
  into every level as its BPM events; a level without events of its own is timed by them here.
  Official files (v3/v4) leave out every field whose value is 0.
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

DIFFS = ["Easy", "Normal", "Hard", "Expert", "ExpertPlus"]
DIFF_RANK = {"Easy": 1, "Normal": 3, "Hard": 5, "Expert": 7, "ExpertPlus": 9}
DIFF_SHOWN = {"Easy": "Easy", "Normal": "Normal", "Hard": "Hard", "Expert": "Expert", "ExpertPlus": "Expert+"}  # as the game names them


def level_names(text: str) -> list[str]:
    """A --levels list ("Hard,Expert+") as the files name the difficulties ("Hard", "ExpertPlus"): either
    name, in any case. ValueError naming a name that is neither (until 1.9.1 check.py and audit.py took
    "Expert+" for a level of that name and checked nothing)."""
    known = {k.lower(): k for k in DIFFS} | {v.lower(): k for k, v in DIFF_SHOWN.items()}
    out = []
    for name in (x.strip() for x in str(text).split(",")):
        if not name:
            continue
        d = known.get(name.lower().replace(" ", ""))
        if d is None:
            raise ValueError(f"no such difficulty: {name!r} (one of {', '.join(DIFFS)}, or Expert+)")
        out.append(d)
    return out


GENERATED_LABEL = "{} (generated)"     # the label of a level this plugin made: "Expert+ (generated)"
# --strict (check.py, fix_cubes.py, fix_arcs.py, fix_walls.py, fix_wiki.py): hold every level, a mapper's and an
# official one too, to the rules this plugin keeps for the levels it makes (Level.strict). Off, a mapper's
# style is kept: those rules are only warnings in a level the plugin did not make, and the fixers leave it.
STRICT_ALL = False

# Cut directions: 0 up, 1 down, 2 left, 3 right, 4 up-left, 5 up-right,
# 6 down-left, 7 down-right, 8 any (dot)
DIR_NAMES = ["up", "down", "left", "right", "up-left", "up-right", "down-left", "down-right", "dot"]
FLIP = {0: 1, 1: 0, 2: 3, 3: 2, 4: 6, 6: 4, 5: 7, 7: 5, 8: 8}  # reverse the swing


def swing_parity(color: int, direction: int) -> str | None:
    """'fore' or 'back' for a swing, None for a dot.

    Down-ish swings are forehands for both hands. For sideways swings the
    right hand (blue, color 1) moves left on a forehand, the left hand
    (red, color 0) moves right on a forehand.
    """
    if direction in (1, 6, 7):
        return "fore"
    if direction in (0, 4, 5):
        return "back"
    if direction == 2:
        return "fore" if color == 1 else "back"
    if direction == 3:
        return "back" if color == 1 else "fore"
    return None


DIR_VEC = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}
DIR_STEP = {3: 0, 5: 1, 0: 2, 4: 3, 2: 4, 6: 5, 1: 6, 7: 7}      # (a cut's direction in 45-degree steps, counter-clockwise)
_BY_STEP = {v: k for k, v in DIR_STEP.items()}


def turned_like(d: int, od: int, nd: int) -> int:
    """An arc's own direction `d` at a block cut `od` that now cuts `nd`: turned the same way. A block
    turned over (FLIP) turns d over too; any other turn rotates d by the same angle, so two arcs a mapper
    drew from one block with their own directions (curving apart) keep their spread. A dot that becomes
    an arrow gives d its direction; a block that becomes a dot, or a d that is a dot, leaves d as it is."""
    if od == nd or nd == 8 or d == 8 or d not in DIR_STEP:
        return d
    if od == 8 or od not in DIR_STEP:
        return nd
    if nd == FLIP[od]:
        return FLIP[d]
    return _BY_STEP[(DIR_STEP[d] + DIR_STEP[nd] - DIR_STEP[od]) % 8]


def entry_cells(x: int, y: int, d: int) -> set[tuple[int, int]]:
    """Grid cells the saber passes through just before cutting a block at (x, y) in direction d:
    the side the swing enters from. A down cut enters from above, a left cut from the right;
    a diagonal from the corner and its two neighbours. Dots have no fixed side."""
    if d not in DIR_VEC:
        return set()
    dx, dy = DIR_VEC[d]
    cells = {(x - dx, y - dy)}
    if dx and dy:
        cells |= {(x - dx, y), (x, y - dy)}
    return {(cx, cy) for cx, cy in cells if 0 <= cx <= 3 and 0 <= cy <= 2}


ENTRY_EPS = 0.001   # (s) a block exactly a window behind counts the same as built and as read back from the file


def entry_window(njs: float) -> float:
    """How long after a block another block still counts as being in the way of its swing (s).
    Blocks that arrive together always count; a block that follows counts while it is within
    about 2.4 m (0.2 s at the easy levels' speed, less on fast levels), that far behind
    included (a builder's times and the file's rounded beats differ by a hair). Blocks that came
    earlier never count: they have been cut already."""
    return (0.2 if not njs or njs <= 12 else max(0.1, 2.4 / njs)) + ENTRY_EPS


def mode_entry_window(characteristic: str, njs: float) -> float:
    """entry_window for a level of this mode. With one saber only a block arriving with it counts:
    the block after it is the one the saber cuts next, and swinging on from a block to one beside or
    above it, 1/8 beat later, is how One Saber levels move (a human One Saber Expert does it about
    once every eight blocks)."""
    return 0.02 if characteristic == "OneSaber" else entry_window(njs)


STACK_S = 0.02   # (s) blocks of one hand this close are one moment
CUT_UPS, CUT_DOWNS = frozenset({0, 4, 5}), frozenset({1, 6, 7})


def opposite_cuts(d1: int, d2: int) -> bool:
    """One cut up (straight or diagonal), the other down: two hands cutting so at one moment, both in
    the top row, are a torn pose (a dance's pose with both arms up, one of them turned over: check.py
    warns of it, fix_cubes.py's pass 11 turns it back and no generated level makes one)."""
    return (d1 in CUT_UPS and d2 in CUT_DOWNS) or (d1 in CUT_DOWNS and d2 in CUT_UPS)


# Crossed arms on a two-hand hit (red right of blue), as official maps cross them: 1.5% of their Hard
# two-hand hits, 2.9% of Expert, 8.8% of Expert+, next to none on Easy and Normal. Mostly both hands
# cutting down side by side, then both up (or both dots), the rows at most one apart; now and then
# opening (red cutting right, blue left, in one row), or one arm high over the other (two rows apart:
# the arms pass each other). Any other crossed pair swings the arms into each other (as two diagonal
# cuts toward each other do: preview.py marks them) or twists them.
ARM_DOWN, ARM_UP = {1, 6, 7}, {0, 4, 5}


def arm_cross(r, b) -> bool:
    """Is red block r with blue block b, one two-hand hit with red right of blue, a cross official maps
    play (see ARM_DOWN)? False for a pair that is not crossed."""
    if r.x <= b.x:
        return False
    if abs(r.y - b.y) >= 2:
        return True
    if r.d in (2, 4, 6) and b.d in (3, 5, 7):
        return False                                        # (red cutting left, blue right: into each other)
    return ((r.d in ARM_DOWN and b.d in ARM_DOWN) or (r.d in ARM_UP and b.d in ARM_UP) or (r.d == 8 and b.d == 8)
            or (r.y == b.y and r.d == 3 and b.d == 2))


def stack_mates(a, b) -> bool:
    """Two blocks of one hand at one moment, cut the same way (or one of them a dot): a stack, which
    one swing cuts (mappers use them; the generator puts them on hard hits: multihits.py). Neither
    is in the other's way."""
    return a.c == b.c and abs(a.t - b.t) <= STACK_S and (a.d == b.d or a.d == 8 or b.d == 8)


def blocked_entry(notes: list, window: float = 0.2) -> list[tuple]:
    """Pairs (a, b) where block b sits on the side block a's swing enters from, arriving with a
    or up to `window` seconds after it (b not a's stack-mate: the same swing cuts both)."""
    out = []
    srt = sorted(notes, key=lambda n: n.t)
    for i, a in enumerate(srt):
        cells = entry_cells(a.x, a.y, a.d)
        if not cells:
            continue
        for b in srt[max(0, i - 3):i + 8]:
            if b is not a and -0.02 <= b.t - a.t <= window and (b.x, b.y) in cells and not stack_mates(a, b):
                out.append((a, b))
    return out


INWARD_CUTS = ((3, 5, 7), (2, 4, 6))   # the left hand cutting right, the right hand cutting left: towards the other hand
MOMENT_S = 0.011                       # (s) blocks of both hands this close are one two-hand hit


def swing_clash(rx: int, ry: int, rd: int, bx: int, by: int, bd: int) -> bool:
    """A two-hand hit whose hands swing into each other: the left hand's block (rx, ry, cut rd) and the
    right hand's (bx, by, cut bd) side by side with one cutting towards the other, or both cutting
    inwards at heights where they meet (one high and one low, two rows apart, pass each other), or one above
    the other in one lane cutting towards each other (vertical_clash). Stricter
    than check.py's rule (hands_clash): crossed hands cutting apart count too, so a block turned or moved
    by the generator's passes never makes such a pair (check.py judges it by the crossed-arms rule)."""
    return (ry == by and bx - rx == 1 and (rd in INWARD_CUTS[0] or bd in INWARD_CUTS[1])) or \
        (rd in INWARD_CUTS[0] and bd in INWARD_CUTS[1] and abs(ry - by) < 2) or vertical_clash(rx, ry, rd, bx, by, bd)


UP_CUTS, DOWN_CUTS = (0, 4, 5), (1, 6, 7)


def vertical_clash(rx: int, ry: int, rd: int, bx: int, by: int, bd: int) -> bool:
    """A two-hand hit in one lane, one block above the other, the upper cut down and the lower cut up: the two
    swings run into each other (each starts where the other's block is). Human and official maps never play it
    (the other way round, the upper cut up and the lower down, the hands part: official maps play that). Until
    1.9.4 no rule had it, and 7 of a library's generated levels did."""
    if rx != bx or ry == by:
        return False
    (_, td), (_, ld) = ((ry, rd), (by, bd)) if ry > by else ((by, bd), (ry, rd))
    return td in DOWN_CUTS and ld in UP_CUTS


def hands_clash(r, b) -> bool:
    """check.py's rule, and the preview's: red block r and blue block b of one two-hand hit swing into each
    other (swing_clash) with red left of blue or in its lane. Crossed hands (red right of blue) cutting apart
    open the arms (red cutting right and blue left in one row is an official cross: arm_cross); the
    crossed-arms rule judges those. Until 1.9.1 check.py counted them as swinging into each other too."""
    return r.x <= b.x and swing_clash(r.x, r.y, r.d, b.x, b.y, b.d)


def two_hand_pairs(notes: list, within: float = MOMENT_S) -> list[tuple]:
    """(red, blue): a red and a blue block at most `within` seconds apart, one two-hand hit (until 1.9.1
    check.py paired blocks by their times rounded to 10 ms: two blocks 2 ms apart across a rounding edge
    were no hit)."""
    blues = sorted((n for n in notes if n.c == 1), key=lambda n: n.t)
    ts = [n.t for n in blues]
    out = []
    for r in (n for n in notes if n.c == 0):
        i = bisect.bisect_left(ts, r.t - within - 1e-9)
        while i < len(ts) and ts[i] <= r.t + within + 1e-9:
            out.append((r, blues[i]))
            i += 1
    return out


# A crossed two-hand hit official maps play (arm_cross) is played only when each hand has the time to get
# there: of the library's human Hard-to-Expert+ levels' 1070 hands in such crosses, those that come from a
# block 0-1 lanes away had 0.21 s at the least (2nd percentile 0.23 s), 2 lanes 0.23 s at the 2nd percentile,
# and 3 lanes (across the grid) 0.23 s at the least, 0.30 s at the 5th percentile; their crosses three lanes
# wide had 0.31 s at the least. The generator crosses neighbouring lanes only (placement.cross_arms).
CROSS_HAND_S = (0.2, 0.2, 0.22, 0.3)    # (s) by the lanes a hand travels from its own block before
CROSS_WIDE_S = 0.3                      # (s) a cross three lanes wide: both hands this long at the least


def cross_fault(r, b, notes: list, wide: bool = True, hands: dict | None = None) -> str | None:
    """What is wrong with red block r and blue block b, one two-hand hit crossed as official maps cross
    (arm_cross: red right of blue): "rushed" when a hand comes from its own block before (STACK_S or more
    earlier) sooner than CROSS_HAND_S gives for the lanes it travels, or a cross three lanes wide with
    either hand less than CROSS_WIDE_S from its block before; "wide" (when `wide`: a generated level, which
    crosses neighbouring lanes only) when its lanes are two or more apart; else None (also for a pair that
    is no such cross). `hands`: {colour: _hand_times(notes, colour)}, to look the blocks before up
    faster. (Until 1.9.3 no rule looked at a cross's width or time: a cross from one edge of the grid to the
    other a quarter second after the hands' blocks there was kept, and passed.)"""
    if r.x <= b.x or not arm_cross(r, b):
        return None
    gaps = []
    for n in (r, b):
        h, ts = hands[n.c] if hands is not None else _hand_times(notes, n.c)
        i = bisect.bisect_left(ts, n.t - STACK_S + 1e-9)
        if i == 0:
            continue
        p = h[i - 1]
        gap = n.t - p.t
        gaps.append(gap)
        if gap < CROSS_HAND_S[min(3, abs(n.x - p.x))]:
            return "rushed"
    if r.x - b.x >= 3 and gaps and min(gaps) < CROSS_WIDE_S:
        return "rushed"
    if wide and r.x - b.x >= 2:
        return "wide"
    return None


def _hand_times(notes: list, c: int) -> tuple[list, list]:
    """(a hand's blocks sorted by time, their times)."""
    h = sorted((m for m in notes if m.c == c), key=lambda m: m.t)
    return h, [m.t for m in h]


def bad_crosses(notes: list, wide: bool = True) -> list[tuple]:
    """(red, blue, "rushed" or "wide") for each two-hand hit (two_hand_pairs) crossed as official maps cross
    but too quickly for the lanes the hands travel, or (`wide`: a generated level) wider than neighbouring
    lanes (cross_fault): what check.py reports and fix_cubes.py uncrosses."""
    hands = {c: _hand_times(notes, c) for c in (0, 1)}
    out = []
    for r, b in two_hand_pairs(notes):
        why = cross_fault(r, b, notes, wide, hands) if r.x > b.x else None
        if why:
            out.append((r, b, why))
    return out


def _into_mates(n, x: int, d: int, mates: list) -> bool:
    """Whether block n, at lane x cut d, would swing into a block of the other hand hit with it."""
    return any(swing_clash(x, n.y, d, m.x, m.y, m.d) if n.c == 0 else swing_clash(m.x, m.y, m.d, x, n.y, d)
               for m in mates)


def _entry_free(near: list, n, window: float) -> bool:
    """Block n, where it is now, neither on the side the swing of a block of `near` enters from (one
    arriving with n or up to `window` seconds before it) nor with one of them on its own swing's
    entry side (as blocked_entry pairs them; a stack-mate is cut by the same swing)."""
    own = entry_cells(n.x, n.y, n.d)
    for m in near:
        if m is n or stack_mates(m, n):
            continue
        dt = n.t - m.t
        if (-0.02 <= dt <= window and (n.x, n.y) in entry_cells(m.x, m.y, m.d)) or (-window <= dt <= 0.02 and (m.x, m.y) in own):
            return False
    return True


def clear_entry_sides(notes: list, window: float = 0.2, top: bool = True) -> int:
    """Fix blocks whose swing would enter through another block: first try another direction
    with the same forehand/backhand (so the hand's flow is unchanged) whose entry side is free,
    else move the other block one lane away (from a block in the same lane: towards its own hand's
    side, so it does not cross over), else one row away in its lane (away from the first block's
    row first; `top`: the top row may be used). The block moved goes only where it is in no other
    block's way and none in its own (else the two blocks' fixes would move it to and fro), crosses
    no hand it was clear of, and leaves eye height straight ahead free. Neither makes a two-hand hit
    swing into each other (a down cut turned inward beside the other hand's turned the same way).
    Returns how many were fixed."""
    fixed = 0
    srt = sorted(notes, key=lambda n: n.t)

    def mates(n):
        return [m for m in srt if m.c != n.c and m.c in (0, 1) and abs(m.t - n.t) <= MOMENT_S]

    def crossed(n, x, others):
        return any((x >= o.x) if n.c == 0 else (x <= o.x) for o in others)
    for _ in range(8):
        bad = blocked_entry(srt, window)
        if not bad:
            break
        for a, b in bad:
            if (b.x, b.y) not in entry_cells(a.x, a.y, a.d):
                continue                                   # already fixed in this pass
            near = [(n.x, n.y) for n in srt if n is not a and -0.02 <= n.t - a.t <= window]
            par = swing_parity(a.c, a.d)
            am = mates(a)
            options = [d for d in range(8) if swing_parity(a.c, d) == par and not (entry_cells(a.x, a.y, d) & set(near))
                       and not _into_mates(a, a.x, d, am)]
            if options:
                # closest direction to the original
                a.d = min(options, key=lambda d: (DIR_VEC[d][0] - DIR_VEC[a.d][0]) ** 2 + (DIR_VEC[d][1] - DIR_VEC[a.d][1]) ** 2)
                fixed += 1
                continue
            around = [n for n in srt if n is not b and abs(n.t - b.t) <= window + 0.02]
            taken = set(near) | {(a.x, a.y)} | {(n.x, n.y) for n in around}
            other = [n for n in around if n.c in (0, 1) and n.c != b.c]
            away = 1 if b.x > a.x else -1 if b.x < a.x else (-1 if b.c == 0 else 1)
            rows = sorted((y for y in (b.y - 1, b.y + 1) if 0 <= y <= (2 if top else 1)),
                          key=lambda y: (-abs(y - a.y), y))
            spots = [(nx, b.y) for nx in (b.x + away, b.x - away) if 0 <= nx <= 3
                     and (crossed(b, b.x, other) or not crossed(b, nx, other))] + [(b.x, y) for y in rows]
            bm, was = mates(b), (b.x, b.y)
            for sx, sy in spots:
                if (sx, sy) in taken or (sx in (1, 2) and sy == 1):
                    continue                               # (taken, or eye height straight ahead)
                b.x, b.y = sx, sy
                if not _into_mates(b, sx, b.d, bm) and _entry_free(around, b, window):
                    fixed += 1
                    break
                b.x, b.y = was
    return fixed


@dataclass
class Note:
    b: float      # time in beats
    x: int        # lane 0..3 (left to right)
    y: int        # layer 0..2 (bottom to top)
    c: int        # 0 red/left hand, 1 blue/right hand
    d: int        # cut direction (see DIR_NAMES)
    a: int = 0    # angle offset (v3+)
    t: float = 0.0  # time in seconds (filled by Level.timeline)


@dataclass
class Bomb:
    b: float
    x: int
    y: int
    t: float = 0.0


@dataclass
class Wall:
    b: float
    x: int
    y: int
    d: float      # duration in beats
    w: int
    h: int
    t: float = 0.0
    t_end: float = 0.0
    src: dict | None = None   # the original JSON object (written back unchanged)


def wall_covers(w: Wall, x: int, y: int) -> bool:
    """Does the wall cover grid cell (x, y)? Negative widths/heights extend left/down (vanilla draws
    them that way, e.g. width -3 at lane 0 sits outside the lanes); zero width covers nothing."""
    x0, x1 = sorted((w.x, w.x + w.w))
    y0, y1 = sorted((w.y, w.y + w.h))
    return x0 <= x < x1 and y0 <= y < y1


WALL_HIDE_S = 1.0   # (s) a block coming this soon after a wall in its cell is hidden behind it
WALL_REACH_S = 0.2  # (s) a wall this close in time to a block can keep the player from reaching it


def wall_hides(w: Wall, n) -> bool:
    """Is block n hidden behind floor wall w: in the wall's lanes and rows (a wall one row high hides
    a bottom-row block; the player sees a block higher up over it), arriving up to WALL_HIDE_S after
    the wall has passed? (fix_walls.py cuts such a wall.)"""
    return w.y == 0 and w.w < 4 and w.t_end < n.t <= w.t_end + WALL_HIDE_S and wall_covers(w, n.x, n.y)


def wall_keeps_out(w: Wall, n) -> bool:
    """Does wall w keep the player from reaching block n, the two meeting within WALL_REACH_S: a crouch
    wall (three lanes wide or more, from the top row down) over a block in the middle or top row, or a
    one-lane wall in a middle lane with the block in its lane or beyond it? (fix_walls.py cuts it.)"""
    if not (w.t - WALL_REACH_S <= n.t <= w.t_end + WALL_REACH_S):
        return False
    return (w.y >= 2 and w.w >= 3 and n.y >= 1) or \
        (w.y == 0 and w.w == 1 and ((w.x == 1 and n.x <= 1) or (w.x == 2 and n.x >= 2)))


class WallIndex:
    """A level's walls by time, so a rule need not test every wall against every block (wall art can hold
    tens of thousands of walls; until 1.9.1 check.py tested them all, block by block). near(t): the walls
    whose time from `before` seconds ahead of their start to `after` past their end (either way round, for
    a negative length) holds t, as a list. A rule that can hold only for a block that close to a wall finds
    with near(t) what it finds with every wall."""

    BIN_S = 1.0          # (s) the index's steps
    WIDE_S = 600.0       # a wall reaching further than this is kept apart and given for every moment

    def __init__(self, walls, before: float, after: float):
        self.walls = list(walls)
        self._bins: dict[int, list] = {}
        self._wide: list = []
        for w in self.walls:
            lo, hi = min(w.t, w.t_end) - before, max(w.t, w.t_end) + after
            if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo > self.WIDE_S:
                self._wide.append(w)
                continue
            for k in range(math.floor(lo / self.BIN_S), math.floor(hi / self.BIN_S) + 1):
                self._bins.setdefault(k, []).append(w)

    def near(self, t: float) -> list:
        if not math.isfinite(t):
            return self.walls
        return self._bins.get(math.floor(t / self.BIN_S), []) + self._wide


def wall_index(walls) -> WallIndex:
    """A WallIndex reaching as far as wall_hides, wall_keeps_out, a block inside a wall and a wall beside a
    block (elements.wall_entry_blocks) look, with a little to spare."""
    return WallIndex(walls, WALL_REACH_S + 0.05, max(WALL_HIDE_S, WALL_REACH_S) + 0.05)


def mod_positioned(src: dict | None) -> bool:
    """A wall placed by Noodle Extensions / Mapping Extensions: the unmodded game ignores that
    placement and draws it at its plain x/y instead, usually right in the lanes."""
    if not src:
        return False
    cd = src.get("customData") or src.get("_customData") or {}
    if "coordinates" in cd or "_position" in cd:
        return True
    return src.get("_type", 0) >= 1000 or src.get("_width", 0) >= 1000


@dataclass
class Level:
    """One difficulty of one song."""
    difficulty: str
    characteristic: str
    filename: str
    version: str
    njs: float
    offset: float
    notes: list[Note] = field(default_factory=list)
    bombs: list[Bomb] = field(default_factory=list)
    walls: list[Wall] = field(default_factory=list)
    arcs: int = 0
    chains: int = 0
    raw: dict = field(default_factory=dict)   # the original JSON, for lighting etc.
    # tempo changes belong to each level file (v3 bpmEvents); None = use the song's single BPM
    bpm_changes: list | None = None
    # the song's tempo, set when the song times the level (Song.timeline): for what needs its jump in
    # seconds without being given the song (preview.find_problems' One Saber view marks)
    bpm: float | None = field(default=None, compare=False, repr=False)

    @property
    def generated(self) -> bool:
        """Made by this tool (never learn from or compare against these)."""
        return self.filename.endswith(".generated.dat")

    @property
    def strict(self) -> bool:
        """Held to every rule this plugin keeps for the levels it makes: a level it made, or with --strict
        (STRICT_ALL) any level. (Where a level came from, for its timing, the ladder or the voice, stays
        `generated`.)"""
        return self.generated or STRICT_ALL


@dataclass
class Song:
    folder: Path
    info_path: Path
    info: dict
    info_version: str
    title: str
    artist: str
    bpm: float
    song_file: str
    song_offset: float           # seconds (v2 _songTimeOffset)
    levels: list[Level] = field(default_factory=list)
    bpm_changes: list[tuple[float, float]] = field(default_factory=list)  # (beat, bpm)
    # v4 AudioData.dat tempo regions, shared by all levels: (sec0, sec1, beat0, beat1)
    regions: list[tuple[float, float, float, float]] = field(default_factory=list)

    # ---- time conversion -------------------------------------------------
    def beat_to_sec(self, beat: float, changes: list | None = None) -> float:
        if not changes and self.regions:
            r = next((r for r in self.regions if beat < r[3]), self.regions[-1])
            return r[0] + (beat - r[2]) * (r[1] - r[0]) / (r[3] - r[2])
        changes = changes or [(0.0, self.bpm)]
        sec, last_b, last_bpm = 0.0, 0.0, self.bpm
        for cb, cbpm in changes:
            if cb > beat:
                break
            sec += (cb - last_b) * 60.0 / last_bpm
            last_b, last_bpm = cb, cbpm
        return sec + (beat - last_b) * 60.0 / last_bpm

    def sec_to_beat(self, sec: float) -> float:
        """Beat number of a moment for a level without tempo events of its own (the song's
        single BPM, or the v4 tempo regions)."""
        if self.regions:
            r = next((r for r in self.regions if sec < r[1]), self.regions[-1])
            return r[2] + (sec - r[0]) * (r[3] - r[2]) / (r[1] - r[0])
        return sec * self.bpm / 60.0

    def timeline(self, lvl: Level) -> Level:
        ch = lvl.bpm_changes
        lvl.bpm = self.bpm
        for n in lvl.notes:
            n.t = self.beat_to_sec(n.b, ch)
        for o in lvl.bombs:
            o.t = self.beat_to_sec(o.b, ch)
        for w in lvl.walls:
            w.t = self.beat_to_sec(w.b, ch)
            w.t_end = self.beat_to_sec(w.b + max(w.d, 0), ch)
        lvl.notes.sort(key=lambda n: (n.b, n.c, n.x, n.y))
        lvl.bombs.sort(key=lambda o: o.b)
        lvl.walls.sort(key=lambda w: w.b)
        return lvl

    def level(self, difficulty: str, characteristic: str = "Standard") -> Level | None:
        for lv in self.levels:
            if lv.difficulty == difficulty and lv.characteristic == characteristic:
                return lv
        return None


def _find_info(folder: Path) -> Path:
    for name in ("Info.dat", "info.dat"):
        p = folder / name
        if p.exists():
            return p
    for p in folder.iterdir():
        if p.name.lower() == "info.dat":
            return p
    raise FileNotFoundError(f"No Info.dat in {folder}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


class OutsideFolder(ValueError):
    """A file name in a song's Info.dat (or in a tool's record in .bsmapper) that leads out of the song's folder
    (folder_file)."""


# Windows' device names: a file named so (with any extension, in any folder) is the device, not a file
DEVICE_NAMES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"{p}{i}" for p in ("COM", "LPT")
                                                                          for i in [*"123456789", "\u00b9", "\u00b2", "\u00b3"])})


def folder_file(folder, name, field: str = "the file name", source: str = "Info.dat") -> Path | None:
    """The path of the file `name` (from `source`'s `field`: Info.dat, or a tool's record) in the song's folder
    (or a folder in it); None for no name (blank, or not text). Refused (OutsideFolder) when it leads out of the
    folder or names no file in it: an absolute or rooted path, a drive letter, a ".." part, the folder itself,
    a path that resolves outside it (through a link), or a Windows device name (CON, NUL, COM1, "aux.dat" ...).
    (Until 1.9.1 the tools joined these names to the folder as they were: a downloaded map naming "../x" or an
    absolute path had them read, overwrite or move a file outside its folder; a device name read or wrote the
    device.)"""
    if not isinstance(name, str) or not name.strip():
        return None
    w = PureWindowsPath(name)                       # (both separators, drive letters and roots, on any system)
    bad = bool(w.drive or w.root or not w.parts or ".." in w.parts
               or any(x.split(".")[0].rstrip(" ").upper() in DEVICE_NAMES for x in w.parts))
    p = Path(folder) / name
    if not bad:
        try:
            r, top = p.resolve(), Path(folder).resolve()
            r.relative_to(top)
            bad = r == top
        except (OSError, ValueError, RuntimeError):
            bad = True
    if bad:
        raise OutsideFolder(f"{field} {name!r} in {source} leads out of the song's folder")
    return p


def check_record_names(folder, items, source: str) -> None:
    """Refuse (OutsideFolder) a tool's record in .bsmapper (`source`) that names a file outside the song's folder
    (`items`: (field, name)): an --undo reads, writes, moves and deletes the files its record names, and a
    downloaded song can bring its own .bsmapper. (Until 1.9.1 a crafted record made an --undo do that anywhere.)
    The rule is folder_file's; a name it lets through stays inside any folder in the song it is joined to (the
    backup folders too)."""
    for field, name in items:
        try:
            folder_file(folder, name, field, source)
        except OutsideFolder as e:
            raise OutsideFolder(f"{Path(folder).name}: {e}; nothing done") from None


def info_file_names(info) -> list[tuple[str, object]]:
    """(field, name) for each file a song's Info.dat names, v2 or v4: the audio, its preview, the cover, the
    audio data, and each level's file and lightshow."""
    if not isinstance(info, dict):
        return []
    out = [(k, info[k]) for k in ("_songFilename", "_coverImageFilename", "coverImageFilename", "songPreviewFilename")
           if k in info]
    au = info.get("audio")
    if isinstance(au, dict):
        out += [(f"audio.{k}", au[k]) for k in ("songFilename", "audioDataFilename") if k in au]
    for i, b in enumerate(info.get("difficultyBeatmaps") or []):
        if isinstance(b, dict):
            out += [(f"difficultyBeatmaps[{i}].{k}", b[k]) for k in ("beatmapDataFilename", "lightshowDataFilename") if k in b]
    for i, st in enumerate(info.get("_difficultyBeatmapSets") or []):
        for j, b in enumerate((st.get("_difficultyBeatmaps") or []) if isinstance(st, dict) else []):
            if isinstance(b, dict) and "_beatmapFilename" in b:
                out.append((f"_difficultyBeatmapSets[{i}]._difficultyBeatmaps[{j}]._beatmapFilename", b["_beatmapFilename"]))
    return out


def check_info_names(folder, info) -> None:
    """Refuse (OutsideFolder) a song whose Info.dat names a file outside its folder, saying which field: the
    tools read, write back and move the files a song names (load_song checks every song it reads)."""
    for field, name in info_file_names(info):
        try:
            folder_file(folder, name, field)
        except OutsideFolder as e:
            raise OutsideFolder(f"{Path(folder).name}: {e}; the song is refused") from None


def _row(table: list, i) -> dict:
    """Row i of a v4 shape table ({} when the file points past it: a damaged file still loads)."""
    try:
        i = int(i)
    except (TypeError, ValueError):
        return {}
    return table[i] if 0 <= i < len(table) and isinstance(table[i], dict) else {}


def _version_of(d: dict) -> str:
    """A file's format version. Level data built in memory carries none: then its keys tell."""
    v = d.get("version") or d.get("_version")
    if v:
        return str(v)
    if any(k in d for k in ("colorNotesData", "arcsData", "chainsData", "bombNotesData", "obstaclesData")):
        return "4.0.0"
    if any(k in d for k in ("colorNotes", "sliders", "burstSliders", "bombNotes", "basicBeatmapEvents")):
        return "3.0.0"
    return "2.0.0"


def _positive(v) -> bool:
    """A number above 0 (a tempo event's tempo)."""
    try:
        return float(v) > 0
    except (TypeError, ValueError):
        return False


def parse_beatmap(data: dict) -> tuple[str, list[Note], list[Bomb], list[Wall], int, int, list[tuple[float, float]]]:
    ver = _version_of(data)
    notes: list[Note] = []
    bombs: list[Bomb] = []
    walls: list[Wall] = []
    arcs = chains = 0
    bpm_events: list[tuple[float, float]] = []
    major = ver.split(".")[0]
    if major == "2":
        for n in data.get("_notes", []):
            typ = n.get("_type", 0)
            if typ in (0, 1):
                notes.append(Note(float(n.get("_time", 0)), int(n.get("_lineIndex", 0)), int(n.get("_lineLayer", 0)), int(typ), int(n.get("_cutDirection", 8))))
            elif typ == 3:
                bombs.append(Bomb(float(n.get("_time", 0)), int(n.get("_lineIndex", 0)), int(n.get("_lineLayer", 0))))
        for o in data.get("_obstacles", []):
            typ = o.get("_type", 0)
            # (v2.6's free wall, type 2, gives its own row and height; until 1.9.1 it was read as a crouch wall)
            y, h = (0, 5) if typ == 0 else (int(o.get("_lineLayer", 0)), int(o.get("_height", 5))) if typ == 2 else (2, 3)
            walls.append(Wall(float(o.get("_time", 0)), int(o.get("_lineIndex", 0)), y, float(o.get("_duration", 0)), int(o.get("_width", 1)), h, src=o))
        arcs = len(data.get("_sliders", []))
        # the level's own tempo changes (an event of type 100, the tempo in _floatValue), as the game reads
        # them; until 1.9.1 a v2 level was timed at the song's one BPM whatever its events said
        bpm_events = [(float(e.get("_time", 0)), float(e["_floatValue"])) for e in data.get("_events", [])
                      if isinstance(e, dict) and e.get("_type") == 100 and _positive(e.get("_floatValue"))]
    elif major == "3":
        # Official files leave out every field whose value is 0, so a missing field means 0
        # (a missing "d" is an UP cut, not a dot).
        for n in data.get("colorNotes", []):
            notes.append(Note(float(n.get("b", 0)), int(n.get("x", 0)), int(n.get("y", 0)), int(n.get("c", 0)), int(n.get("d", 0)), int(n.get("a", 0))))
        for o in data.get("bombNotes", []):
            bombs.append(Bomb(float(o.get("b", 0)), int(o.get("x", 0)), int(o.get("y", 0))))
        for o in data.get("obstacles", []):
            walls.append(Wall(float(o.get("b", 0)), int(o.get("x", 0)), int(o.get("y", 0)), float(o.get("d", 0)), int(o.get("w", 0)), int(o.get("h", 0)), src=o))
        arcs = len(data.get("sliders", []))
        chains = len(data.get("burstSliders", []))
        bpm_events = [(float(e.get("b", 0)), float(e.get("m", 0))) for e in data.get("bpmEvents", []) if e.get("m")]
    elif major == "4":
        nd = data.get("colorNotesData", [])
        for n in data.get("colorNotes", []):
            m = _row(nd, n.get("i", 0))
            notes.append(Note(float(n.get("b", 0)), int(m.get("x", 0)), int(m.get("y", 0)), int(m.get("c", 0)), int(m.get("d", 0)), int(m.get("a", 0))))
        bd = data.get("bombNotesData", [])
        for o in data.get("bombNotes", []):
            m = _row(bd, o.get("i", 0))
            bombs.append(Bomb(float(o.get("b", 0)), int(m.get("x", 0)), int(m.get("y", 0))))
        od = data.get("obstaclesData", [])
        for o in data.get("obstacles", []):
            m = _row(od, o.get("i", 0))
            # (its custom data with it, the moment's or its shape's, as a v2 or v3 wall's: mod_positioned sees a
            # mod's wall art; until 1.9.1 a v4 wall's was left out)
            # (both, the moment's over its shape's: until 1.9.3 only one of them, so a Noodle wall's coordinates in
            # its shape row were not seen when its moment had custom data of its own)
            cd = {**(m.get("customData") or {}), **(o.get("customData") or {})}
            walls.append(Wall(float(o.get("b", 0)), int(m.get("x", 0)), int(m.get("y", 0)), float(m.get("d", 0)), int(m.get("w", 0)), int(m.get("h", 0)),
                              src={"b": o.get("b", 0), "r": o.get("r", 0), **{k: m.get(k, 0) for k in ("x", "y", "d", "w", "h")},
                                   **({"customData": cd} if cd else {})}))
        arcs = len(data.get("arcs", []))
        chains = len(data.get("chains", []))
    else:
        raise ValueError(f"Unsupported beatmap version {ver}")
    return ver, notes, bombs, walls, arcs, chains, bpm_events


class _Rows:
    """A v4 data table being built: equal rows are stored once and referred to by index. `rows`: a
    file's own table to add to (its rows keep their places)."""

    def __init__(self, rows: list[dict] | None = None):
        self.rows: list[dict] = list(rows or [])
        self._index: dict = {}
        for i, r in enumerate(self.rows):
            self._index.setdefault(self._key(r), i)

    @staticmethod
    def _key(row: dict):
        """A row's key: its fields, or with one holding a list or a dict (custom data) its JSON (until 1.9.1
        such a row stopped the table with a TypeError)."""
        try:
            key = tuple(sorted(row.items()))
            hash(key)
            return key
        except TypeError:
            return ("json", json.dumps(row, sort_keys=True, default=str))

    def add(self, **row) -> int:
        key = self._key(row)
        if key not in self._index:
            self._index[key] = len(self.rows)
            self.rows.append(row)
        return self._index[key]


def v4_to_v3(d: dict) -> dict:
    """A v4 level's objects in the v3 layout (colorNotes, bombNotes, obstacles, sliders, burstSliders),
    for the tools that work on v3 files; v3_to_v4 writes them back. What v3 has no field for (an
    object's rotation lane r, an arc's head and tail rotations and angle offsets) rides along in
    fields starting with "_". The timing stays the song's (v4 levels have no tempo events of their own).
    An object's custom data (a mod's colours or positions) rides along too: its moment's as the v3 object's
    customData, its shape's as _dcd (an arc's or chain's head and tail blocks' shapes: _hcd, _tcd), and an
    arc's tail block of another colour than its head as _tcol. Until 1.9.1 every fixer's round trip dropped
    them, and wrote an arc's tail block in its head's colour."""
    nd = d.get("colorNotesData", [])
    bd, od, ad, cd = (d.get(k, []) for k in ("bombNotesData", "obstaclesData", "arcsData", "chainsData"))

    def extra(o: dict, **keys) -> dict:
        return {k: o.get(v, 0) for k, v in keys.items() if o.get(v, 0)}

    def custom(moment: dict, **rows) -> dict:
        out = {"customData": moment["customData"]} if moment.get("customData") else {}
        out.update({k: r["customData"] for k, r in rows.items() if r.get("customData")})
        return out
    notes = []
    for n in d.get("colorNotes", []):
        m = _row(nd, n.get("i", 0))
        notes.append({"b": n.get("b", 0), "x": m.get("x", 0), "y": m.get("y", 0), "c": m.get("c", 0), "d": m.get("d", 0),
                      "a": m.get("a", 0), **extra(n, _r="r"), **custom(n, _dcd=m)})
    bombs = []
    for o in d.get("bombNotes", []):
        m = _row(bd, o.get("i", 0))
        bombs.append({"b": o.get("b", 0), "x": m.get("x", 0), "y": m.get("y", 0), **extra(o, _r="r"), **custom(o, _dcd=m)})
    walls = []
    for o in d.get("obstacles", []):
        m = _row(od, o.get("i", 0))
        walls.append({"b": o.get("b", 0), "x": m.get("x", 0), "y": m.get("y", 0), "d": m.get("d", 0), "w": m.get("w", 0),
                      "h": m.get("h", 0), **extra(o, _r="r"), **custom(o, _dcd=m)})
    arcs = []
    for s in d.get("arcs", []):
        h, t, a = _row(nd, s.get("hi", 0)), _row(nd, s.get("ti", 0)), _row(ad, s.get("ai", 0))
        arcs.append({"b": s.get("hb", 0), "c": h.get("c", 0), "x": h.get("x", 0), "y": h.get("y", 0), "d": h.get("d", 0),
                     "mu": a.get("m", 0), "tb": s.get("tb", 0), "tx": t.get("x", 0), "ty": t.get("y", 0), "tc": t.get("d", 0),
                     "tmu": a.get("tm", 0), "m": a.get("a", 0), **extra(s, _hr="hr", _tr="tr"),
                     **extra(h, _ha="a"), **extra(t, _ta="a"), **custom(s, _dcd=a, _hcd=h, _tcd=t),
                     **({"_tcol": t.get("c", 0)} if t.get("c", 0) != h.get("c", 0) else {})})
    chains = []
    for s in d.get("chains", []):
        h, c = _row(nd, s.get("i", 0)), _row(cd, s.get("ci", 0))
        chains.append({"b": s.get("hb", 0), "x": h.get("x", 0), "y": h.get("y", 0), "c": h.get("c", 0), "d": h.get("d", 0),
                       "tb": s.get("tb", 0), "tx": c.get("tx", 0), "ty": c.get("ty", 0), "sc": c.get("c", 0), "s": c.get("s", 0),
                       **extra(s, _hr="hr", _tr="tr"), **extra(h, _ha="a"), **custom(s, _dcd=c, _hcd=h)})
    return {"version": "3.3.0", "bpmEvents": [], "rotationEvents": [], "colorNotes": notes, "bombNotes": bombs,
            "obstacles": walls, "sliders": arcs, "burstSliders": chains, "waypoints": [], "basicBeatmapEvents": [],
            "colorBoostBeatmapEvents": [], "lightColorEventBoxGroups": [], "lightRotationEventBoxGroups": [],
            "lightTranslationEventBoxGroups": [], "basicEventTypesWithKeywords": {"d": []},
            "useNormalEventsAsCompatibleEvents": True}


def v3_to_v4(d3: dict, like: dict) -> dict:
    """v4_to_v3's v3 layout written back as the v4 level file `like` (its version and everything else it
    holds, such as NJS events, stay; its objects are replaced). The custom data v4_to_v3 carried goes back
    where it was."""
    nd, bd, od, ad, cd = _Rows(), _Rows(), _Rows(), _Rows(), _Rows()
    out = {k: v for k, v in like.items()}

    def custom(o: dict, key: str = "customData") -> dict:
        return {"customData": o[key]} if o.get(key) else {}
    out["colorNotes"] = [{"b": o.get("b", 0), "r": o.get("_r", 0),
                          "i": nd.add(x=o.get("x", 0), y=o.get("y", 0), c=o.get("c", 0), d=o.get("d", 0), a=o.get("a", 0),
                                      **custom(o, "_dcd")), **custom(o)}
                         for o in d3.get("colorNotes", [])]
    out["bombNotes"] = [{"b": o.get("b", 0), "r": o.get("_r", 0), "i": bd.add(x=o.get("x", 0), y=o.get("y", 0), **custom(o, "_dcd")),
                         **custom(o)} for o in d3.get("bombNotes", [])]
    out["obstacles"] = [{"b": o.get("b", 0), "r": o.get("_r", 0),
                         "i": od.add(x=o.get("x", 0), y=o.get("y", 0), d=o.get("d", 0), w=o.get("w", 0), h=o.get("h", 0),
                                     **custom(o, "_dcd")), **custom(o)}
                        for o in d3.get("obstacles", [])]
    out["arcs"] = [{"hb": s.get("b", 0), "tb": s.get("tb", 0), "hr": s.get("_hr", 0), "tr": s.get("_tr", 0),
                    "hi": nd.add(x=s.get("x", 0), y=s.get("y", 0), c=s.get("c", 0), d=s.get("d", 0), a=s.get("_ha", 0),
                                 **custom(s, "_hcd")),
                    "ti": nd.add(x=s.get("tx", 0), y=s.get("ty", 0), c=s.get("_tcol", s.get("c", 0)), d=s.get("tc", 0),
                                 a=s.get("_ta", 0), **custom(s, "_tcd")),
                    "ai": ad.add(m=s.get("mu", 0), tm=s.get("tmu", 0), a=s.get("m", 0), **custom(s, "_dcd")), **custom(s)}
                   for s in d3.get("sliders", [])]
    out["chains"] = [{"hb": s.get("b", 0), "tb": s.get("tb", 0), "hr": s.get("_hr", 0), "tr": s.get("_tr", 0),
                      "i": nd.add(x=s.get("x", 0), y=s.get("y", 0), c=s.get("c", 0), d=s.get("d", 0), a=s.get("_ha", 0),
                                  **custom(s, "_hcd")),
                      "ci": cd.add(tx=s.get("tx", 0), ty=s.get("ty", 0), c=s.get("sc", 0), s=s.get("s", 0), **custom(s, "_dcd")),
                      **custom(s)}
                     for s in d3.get("burstSliders", [])]
    out.update({"colorNotesData": nd.rows, "bombNotesData": bd.rows, "obstaclesData": od.rows, "arcsData": ad.rows,
                "chainsData": cd.rows})
    order = ["version", "colorNotes", "colorNotesData", "bombNotes", "bombNotesData", "arcs", "arcsData", "chains",
             "chainsData", "obstacles", "obstaclesData"]
    return {**{k: out[k] for k in order if k in out}, **{k: v for k, v in out.items() if k not in order}}


def lights_v4_to_v3(ls: dict) -> tuple[list[dict], list[dict]]:
    """A v4 lightshow file's basic light events and colour boosts in the v3 form (basicBeatmapEvents,
    colorBoostBeatmapEvents). Its event box groups are left out (the v3 form of those differs)."""
    bd, cd = ls.get("basicEventsData", []), ls.get("colorBoostEventsData", [])
    basic = []
    for e in ls.get("basicEvents", []):
        m = _row(bd, e.get("i", 0))
        basic.append({"b": e.get("b", 0), "et": m.get("t", 0), "i": m.get("i", 0), "f": m.get("f", 0)})
    boost = [{"b": e.get("b", 0), "o": bool(_row(cd, e.get("i", 0)).get("b", 0))} for e in ls.get("colorBoostEvents", [])]
    return basic, boost


def arc_ends(data: dict) -> list[tuple[float, int, float]]:
    """(head beat, colour, tail beat) of every arc in a level file of any version."""
    major = _version_of(data).split(".")[0]
    if major == "2":
        return [(float(s.get("_headTime", 0)), int(s.get("_colorType", 0)), float(s.get("_tailTime", 0))) for s in data.get("_sliders", [])]
    if major == "3":
        return [(float(s.get("b", 0)), int(s.get("c", 0)), float(s.get("tb", 0))) for s in data.get("sliders", [])]
    nd = data.get("colorNotesData", [])
    return [(float(s.get("hb", 0)), int(_row(nd, s.get("hi", 0)).get("c", 0)), float(s.get("tb", 0))) for s in data.get("arcs", [])]


def arc_end_spots(data: dict) -> list[tuple[float, int, float, tuple[int, int], tuple[int, int]]]:
    """arc_ends with where each arc starts and lands on the grid: (head beat, colour, tail beat,
    (head x, y), (tail x, y)). An arc's end block is the block of its colour there at that beat (with a
    stack or a pair of dots at an end, the one at the arc's own spot)."""
    major = _version_of(data).split(".")[0]
    if major == "2":
        return [(float(s.get("_headTime", 0)), int(s.get("_colorType", 0)), float(s.get("_tailTime", 0)),
                 (int(s.get("_headLineIndex", 0)), int(s.get("_headLineLayer", 0))),
                 (int(s.get("_tailLineIndex", 0)), int(s.get("_tailLineLayer", 0)))) for s in data.get("_sliders", [])]
    if major == "3":
        return [(float(s.get("b", 0)), int(s.get("c", 0)), float(s.get("tb", 0)),
                 (int(s.get("x", 0)), int(s.get("y", 0))), (int(s.get("tx", 0)), int(s.get("ty", 0))))
                for s in data.get("sliders", [])]
    nd = data.get("colorNotesData", [])
    out = []
    for s in data.get("arcs", []):
        h, t = _row(nd, s.get("hi", 0)), _row(nd, s.get("ti", 0))
        out.append((float(s.get("hb", 0)), int(h.get("c", 0)), float(s.get("tb", 0)),
                    (int(h.get("x", 0)), int(h.get("y", 0))), (int(t.get("x", 0)), int(t.get("y", 0)))))
    return out


def read_tempo_regions(folder: Path, info: dict) -> list[tuple[float, float, float, float]]:
    """v4: the tempo regions in AudioData.dat as (sec0, sec1, beat0, beat1)."""
    name = info.get("audio", {}).get("audioDataFilename")
    # (a name that names no file, blank or not text, as none: until 1.9.1 a blank one read the song folder)
    p = folder_file(folder, name, "audio.audioDataFilename")
    if not p or not p.is_file():
        return []
    ad = read_json(p)
    freq = float(ad.get("songFrequency", 44100)) or 44100.0
    out = []
    for r in ad.get("bpmData", []):
        s0, s1, b0, b1 = float(r.get("si", 0)) / freq, float(r.get("ei", 0)) / freq, float(r.get("sb", 0)), float(r.get("eb", 0))
        if s1 > s0 and b1 > b0:
            out.append((s0, s1, b0, b1))
    return sorted(out)


def set_level_entry(song: Song, diff: str, filename: str, njs: float, offset: float, label: str, like: str | None = None,
                    characteristic: str = "Standard") -> None:
    """Add (or replace) a level of the given mode (Standard, OneSaber) in the song's Info.dat data,
    v2 or v4. Colours, environment and lightshow are copied from the existing Standard level `like`
    (a difficulty name), else from any existing level. Nothing is written to disk here."""
    info = song.info
    if song.info_version.startswith("4"):
        ents = info.setdefault("difficultyBeatmaps", [])
        std = [e for e in ents if e.get("characteristic") == "Standard"]
        src = next((e for e in std if e.get("difficulty") == like), None) or (std[-1] if std else (ents[0] if ents else {}))
        e = json.loads(json.dumps(src))
        e.update({"characteristic": characteristic, "difficulty": diff, "noteJumpMovementSpeed": njs,
                  "noteJumpStartBeatOffset": offset, "beatmapDataFilename": filename})
        e["beatmapAuthors"] = {"mappers": [label], "lighters": list(src.get("beatmapAuthors", {}).get("lighters", []))}
        if filename.endswith(".generated.dat"):
            # a level this plugin made takes its neighbour's colours and environment, not what is the
            # neighbour's own: a mapper's label ("Expert+ (mapper)") and the mods it asks for (the lights
            # and their maker follow the lightshow file it shows: create_song.lightshow_for_entry)
            cd = e.get("customData")
            if isinstance(cd, dict):
                for k in ("difficultyLabel", "requirements", "suggestions", "warnings", "information"):
                    cd.pop(k, None)
                if not cd:
                    e.pop("customData")
        ents[:] = [x for x in ents if not (x.get("characteristic") == characteristic and x.get("difficulty") == diff)]
        ents.append(e)
        modes = []
        for x in ents:
            if x.get("characteristic") not in modes:
                modes.append(x.get("characteristic"))
        ents.sort(key=lambda x: (modes.index(x.get("characteristic")), DIFF_RANK.get(x.get("difficulty"), 0)))
        return
    sets = info.setdefault("_difficultyBeatmapSets", [])
    std_set = next((s for s in sets if s.get("_beatmapCharacteristicName") == "Standard"), None)
    the_set = next((s for s in sets if s.get("_beatmapCharacteristicName") == characteristic), None)
    if the_set is None:                                     # (a mode the song has no level of yet)
        the_set = {"_beatmapCharacteristicName": characteristic, "_difficultyBeatmaps": []}
        if characteristic == "Standard":
            sets.insert(0, the_set)
        else:
            sets.append(the_set)
    ents = the_set["_difficultyBeatmaps"]
    anyone = [e for s in sets for e in s.get("_difficultyBeatmaps", [])]
    std_ents = std_set["_difficultyBeatmaps"] if std_set is not None else []
    src = (next((e for e in std_ents if e.get("_difficulty") == like), None) or (ents[-1] if ents else None)
           or (std_ents[-1] if std_ents else (anyone[0] if anyone else {})))
    e = json.loads(json.dumps(src))
    e.update({"_difficulty": diff, "_difficultyRank": DIFF_RANK[diff], "_beatmapFilename": filename,
              "_noteJumpMovementSpeed": njs, "_noteJumpStartBeatOffset": offset})
    cd = e.setdefault("_customData", {})
    for k in ("_requirements", "_suggestions", "_warnings", "_information"):
        cd.pop(k, None)                                     # a generated level needs no mods
    cd["_difficultyLabel"] = label
    ents[:] = [x for x in ents if x.get("_difficulty") != diff]
    ents.append(e)
    ents.sort(key=lambda x: x.get("_difficultyRank", 0))


def object_end(song: "Song") -> float | None:
    """Where the last object of the song's levels ends, in seconds of its audio: a block, a bomb, the
    end of a wall, the tail of an arc or a chain (every level its Info.dat lists). None when it has none."""
    ends: list[float] = []
    for lv in song.levels:
        ends += [n.t for n in lv.notes] + [b.t for b in lv.bombs] + [w.t_end for w in lv.walls]
        raw = lv.raw or {}
        tails = [s.get("tb", 0) for k in ("sliders", "burstSliders", "arcs", "chains")
                 for s in raw.get(k, []) if isinstance(s, dict)]
        tails += [s.get("_tailTime", 0) for s in raw.get("_sliders", []) if isinstance(s, dict)]
        ends += [song.beat_to_sec(float(tb), lv.bpm_changes) for tb in tails]
    return max(ends) if ends else None


def read_bpminfo(folder: Path) -> list[tuple[float, float, float, float]]:
    """v2: the tempo regions in BPMInfo.dat as (sec0, sec1, beat0, beat1); [] when there is none."""
    p = next((q for q in folder.iterdir() if q.name.lower() == "bpminfo.dat"), None) if folder.is_dir() else None
    if p is None:
        return []
    try:
        d = read_json(p)
    except (ValueError, OSError):
        return []
    freq = float(d.get("_songFrequency", 44100)) or 44100.0
    out = []
    for r in d.get("_regions", []):
        s0, s1 = float(r.get("_startSampleIndex", 0)) / freq, float(r.get("_endSampleIndex", 0)) / freq
        b0, b1 = float(r.get("_startBeat", 0)), float(r.get("_endBeat", 0))
        if s1 > s0 and b1 > b0:
            out.append((s0, s1, b0, b1))
    return sorted(out)


def says_more(region: tuple[float, float, float, float], bpm: float) -> bool:
    """A single tempo region that is not simply the song's BPM from the start."""
    s0, s1, b0, b1 = region
    return abs((b1 - b0) / (s1 - s0) * 60.0 - bpm) > 1e-3 or s0 > 1e-6 or b0 > 1e-6


def level_format(song: "Song") -> str:
    """The format new levels of this song are written in: v4 when its Info.dat is v4 and its levels
    are v4 files (or it has none yet), else v3. A v4 Info.dat over older level files (upgrade_song.py
    --length: the song list shows its length) keeps taking v3 levels, each with its own lights."""
    if not song.info_version.startswith("4"):
        return "v3"
    files = [lv.version for lv in song.levels]
    return "v4" if not files or any(v.startswith("4") for v in files) else "v3"


def audio_shift(folder: str | Path) -> float:
    """How much later everything sounds in a generated song's own audio than in the recording it was
    made from (the build's audio prep, .bsmapper/audio_prep.json: a lead-in added, silence cut at its
    start); 0.0 when not known. The tools' times are the song's own: minus this, the recording's (as
    its lyrics file and its video have them)."""
    prep = Path(folder) / ".bsmapper" / "audio_prep.json"
    try:
        return float(json.loads(prep.read_text(encoding="utf-8")).get("shift_s", 0.0)) if prep.exists() else 0.0
    except (ValueError, OSError, AttributeError, TypeError):
        return 0.0


def shift_note(folder: str | Path) -> str | None:
    """A line saying which clock the tools' times are on, for a song whose audio was moved from its
    recording (audio_shift); None when it was not."""
    s = audio_shift(folder)
    if abs(s) <= 0.001:
        return None
    return (f"times on the song's own audio, {abs(s):.2f} s {'later' if s > 0 else 'earlier'} than on the recording "
            f"it was made from ({'a lead-in added' if s > 0 else 'silence cut at its start'})")


def load_song(folder: str | Path, with_levels: bool = True) -> Song:
    folder = Path(folder)
    info_path = _find_info(folder)
    info = read_json(info_path)
    # (a song naming a file outside its folder is refused: until 1.9.1 the tools used its names as they were)
    check_info_names(folder, info)
    iver = _version_of(info)
    if iver.startswith("4"):
        song = Song(folder, info_path, info, iver, info.get("song", {}).get("title", ""),
                    info.get("song", {}).get("author", ""), float(info.get("audio", {}).get("bpm", 120)),
                    info.get("audio", {}).get("songFilename", ""), 0.0)
        entries = [(b.get("characteristic", "Standard"), b.get("difficulty"), b.get("beatmapDataFilename"),
                    float(b.get("noteJumpMovementSpeed", 0)), float(b.get("noteJumpStartBeatOffset", 0)))
                   for b in info.get("difficultyBeatmaps", [])]
        # only a tempo map that says something the BPM doesn't (as a v2 song's BPMInfo.dat below): one
        # region from the start at the song's BPM times every level as the BPM does, and a v4 Info.dat
        # over older level files (upgrade_song.py --length) carries just that
        song.regions = read_tempo_regions(folder, info)
        if len(song.regions) == 1 and not says_more(song.regions[0], song.bpm):
            song.regions = []
        if len(song.regions) > 1:
            song.bpm_changes = [(r[2], (r[3] - r[2]) / (r[1] - r[0]) * 60.0) for r in song.regions]   # "has tempo changes"
    else:
        song = Song(folder, info_path, info, iver, info.get("_songName", ""), info.get("_songAuthorName", ""),
                    float(info.get("_beatsPerMinute", 120)), info.get("_songFilename", ""),
                    float(info.get("_songTimeOffset", 0) or 0))
        entries = []
        for s in info.get("_difficultyBeatmapSets", []):
            for b in s.get("_difficultyBeatmaps", []):
                entries.append((s.get("_beatmapCharacteristicName", "Standard"), b.get("_difficulty"), b.get("_beatmapFilename"),
                                float(b.get("_noteJumpMovementSpeed", 0)), float(b.get("_noteJumpStartBeatOffset", 0))))
        regions = read_bpminfo(folder)
        # only a tempo map that says something the BPM doesn't (several tempos, or another one)
        if regions and (len(regions) > 1 or says_more(regions[0], song.bpm)):
            song.regions = regions
            if len(regions) > 1:
                song.bpm_changes = [(r[2], (r[3] - r[2]) / (r[1] - r[0]) * 60.0) for r in regions]   # "has tempo changes"
    if not with_levels:
        return song
    for ch, diff, fn, njs, off in entries:
        # (an entry naming no file is left out, as a missing file: check.py reports both; until 1.9.1 it
        # stopped every tool, the song folder read as a level file)
        p = folder_file(folder, fn)
        if p is None or not p.is_file():
            continue
        raw = read_json(p)
        ver, notes, bombs, walls, arcs, chains, bpm_ev = parse_beatmap(raw)
        changes = None
        if bpm_ev:
            uniq = {round(m, 3) for _, m in bpm_ev}
            if len(uniq) > 1 or abs(list(uniq)[0] - song.bpm) > 1e-3:
                changes = sorted(bpm_ev)
                if not changes or changes[0][0] > 0:
                    changes = [(0.0, song.bpm)] + changes
                if not song.bpm_changes:
                    song.bpm_changes = changes   # "this song has tempo changes" (first level found)
        if changes is None and iver.startswith("4") and info.get("audio", {}).get("bpmChanges"):
            # v4 keeps the tempo map in the audio data, shared by all levels
            changes = sorted((float(b), float(m)) for b, m in info["audio"]["bpmChanges"])
            if changes[0][0] > 0:
                changes = [(0.0, song.bpm)] + changes
            song.bpm_changes = song.bpm_changes or changes
        lvl = Level(diff, ch, fn, ver, njs, off, notes, bombs, walls, arcs, chains, raw, changes)
        song.levels.append(lvl)
    for lvl in song.levels:
        song.timeline(lvl)
    return song


# ---- game timing --------------------------------------------------------
def default_njs(difficulty: str) -> float:
    return {"Easy": 10, "Normal": 10, "Hard": 10, "Expert": 12, "ExpertPlus": 16}.get(difficulty, 10)


def half_jump_beats(bpm: float, njs: float, offset: float) -> float:
    """Beat Saber's half jump duration (in beats), as the game computes it."""
    if njs <= 0.01:
        njs = 10
    beat_sec = 60.0 / bpm
    hj = 4.0
    while njs * beat_sec * hj > 17.999:
        hj /= 2.0
    hj += offset
    return max(hj, 0.25)


def reaction_time_ms(bpm: float, njs: float, offset: float) -> float:
    return half_jump_beats(bpm, njs, offset) * 60.0 / bpm * 1000.0


def jump_distance(bpm: float, njs: float, offset: float) -> float:
    return njs * (60.0 / bpm) * half_jump_beats(bpm, njs, offset) * 2.0


# a generated level's jump, by the mapping wiki: its reaction time table puts Easy and Normal at
# 750-1200 ms ("over 1200 only for looks"), and its downmapping guide keeps the jump distance (2 x
# NJS x the reaction time) at 24-30 m for every level of a spread; at note speed 10 both hold only
# at 1200 ms and 24 m (the official maps' Easy to Hard use about 1.3 s: not followed)
REACTION_MAX_MS = 1200.0
JUMP_DISTANCE_M = (24.0, 30.0)


def reaction_in_range(njs: float, target_ms: float) -> float:
    """The reaction time (ms) nearest `target_ms` that is at most REACTION_MAX_MS and gives a jump
    distance in JUMP_DISTANCE_M at note speed `njs` (under note speed 10 the two cannot both hold:
    the jump distance wins)."""
    if njs <= 0:
        return target_ms
    lo, hi = (m / (2.0 * njs) * 1000.0 for m in JUMP_DISTANCE_M)
    return min(max(min(target_ms, REACTION_MAX_MS), lo), hi)


def offset_for_reaction(bpm: float, njs: float, target_ms: float) -> float:
    """Pick the note offset that gives roughly the wanted reaction time."""
    base = half_jump_beats(bpm, njs, 0.0)
    want = target_ms / 1000.0 * bpm / 60.0
    return round(want - base, 3)


# the note speed (NJS) of each difficulty, the plugin's ranges: Easy to Hard from the generator's own
# 10/11/12 (generate.NJS_BASE) up to what human maps of the difficulty keep, Expert and Expert+ around the
# human medians (14 and 17, difficulty-rules.md); and each level of a song flies faster than the one below
# it, by NJS_STEP at least (as the generator climbs from Easy to Hard). The generator keeps its levels in
# them, check.py notes a level out of them, fix_speed.py puts a song's levels in them. Each range leaves
# room for a step up from the top of the one below.
NJS_RANGE = {"Easy": (10.0, 10.0), "Normal": (11.0, 12.0), "Hard": (12.0, 14.0), "Expert": (14.0, 17.0),
             "ExpertPlus": (16.0, 19.0)}
NJS_STEP = 1.0


def njs_in_range(diff: str, njs: float, below: float | None = None, above: float | None = None) -> float:
    """The note speed nearest `njs` in the difficulty's NJS_RANGE, faster than the level below (`below`: its
    NJS) by NJS_STEP at least, and slower than the level above (`above`, a song's own level a new one is made
    under) by as much. A level above too slow for that (an old map's Expert at 10) still wins: the new level is
    never faster than it (as before 1.9.4), and the song is out of the ranges as a whole (check.py notes it,
    fix_speed.py --all-levels mends it). A difficulty with no range (a custom name) keeps its speed."""
    rng = NJS_RANGE.get(diff)
    if rng is None:
        return float(njs) if above is None else float(min(njs, above))
    lo, hi = rng
    floor = lo if below is None else min(max(lo, below + NJS_STEP), hi)
    ceil = hi if above is None else min(hi, above - NJS_STEP)
    if ceil < floor:
        return float(min(max(njs, floor), above))
    return float(min(max(njs, floor), ceil))


def speed_ladder(levels: list[tuple[str, float, bool]]) -> list[float]:
    """Each level's note speed in the plugin's ranges, from a characteristic's levels (difficulty, NJS (0: the
    game's default), may it change) in order from the easiest: a level that may change goes to the nearest
    speed in its difficulty's range that is faster than the level below it by NJS_STEP (njs_in_range); one
    that may not keeps its own. A level already in its range and faster than the one below keeps its speed."""
    out, prev = [], None
    for diff, njs, may in levels:
        cur = float(njs) if njs and njs > 0.01 else float(default_njs(diff))
        new = njs_in_range(diff, cur, prev) if may else cur
        out.append(new)
        prev = new
    return out


def speed_faults(levels: list[tuple[str, float]]) -> list[tuple[int, str]]:
    """A characteristic's levels (difficulty, NJS) in order from the easiest that are out of the plugin's
    speeds: (index, why) for a level outside its difficulty's NJS_RANGE or not faster than the level below
    it by NJS_STEP."""
    out, prev = [], None
    for i, (diff, njs) in enumerate(levels):
        cur = float(njs) if njs and njs > 0.01 else float(default_njs(diff))
        rng = NJS_RANGE.get(diff)
        if rng and not rng[0] - 1e-6 <= cur <= rng[1] + 1e-6:
            out.append((i, f"note speed {cur:g} is outside {diff}'s {rng[0]:g}-{rng[1]:g}"))
        elif prev is not None and cur < prev[1] + NJS_STEP - 1e-6:
            out.append((i, f"note speed {cur:g} is not faster than the {prev[0]}'s {prev[1]:g}"))
        prev = (diff, cur)
    return out


def game_draws(ch: str) -> bool:
    """Whether the game's font has the character: Latin letters (accented and extended ones too), their
    punctuation and the common symbols. The song list shows "?" for any other (a Cyrillic, Greek, Persian or
    Japanese title or name)."""
    o = ord(ch)
    return o <= 0x024F or 0x1E00 <= o <= 0x1EFF or 0x2000 <= o <= 0x20CF or 0x2100 <= o <= 0x214F


def undrawn(text: str) -> str:
    """The characters of `text` the game shows as "?" (game_draws), each once, in order."""
    return "".join(dict.fromkeys(ch for ch in (text or "") if not ch.isspace() and not game_draws(ch)))


def game_text(text: str) -> str:
    """`text` with its Cyrillic and Greek letters written in Latin letters (align's letter tables: "Иван" ->
    "Ivan"), a capital as a capital (a word all in capitals stays so); the game's font has neither script.
    Letters of other scripts stay (written by their letters alone, a Persian or Arabic word loses its vowels:
    a name in them is better spelled by hand)."""
    if not text or not undrawn(text):
        return text
    import align
    out = []
    for i, ch in enumerate(text):
        if not (0x0370 <= ord(ch) <= 0x03FF or 0x1F00 <= ord(ch) <= 0x1FFF or 0x0400 <= ord(ch) <= 0x04FF):
            out.append(ch)
            continue
        t = align._letter(ch.lower())
        if ch.isupper() and t:
            near = [c for c in (text[i - 1] if i else "", text[i + 1] if i + 1 < len(text) else "") if c.isalpha()]
            t = t.upper() if near and all(c.isupper() for c in near) else t[0].upper() + t[1:]
        out.append(t)
    return "".join(out)


def jump_for_speed(bpm: float, njs_old: float, offset_old: float, njs_new: float) -> float:
    """The note offset (noteJumpStartBeatOffset) for a level whose note speed goes from njs_old to njs_new:
    its reaction time as it was, held to the mapping wiki's jump (reaction_in_range: at most
    REACTION_MAX_MS, the jump distance in JUMP_DISTANCE_M), the offset rounded to 3 decimals and then
    stepped by 0.001 until the jump is within those limits as the game computes it (the jump distance first:
    at note speed 10 the two meet at 1200 ms and 24 m)."""
    rt = reaction_in_range(njs_new, reaction_time_ms(bpm, njs_old, offset_old))
    off = offset_for_reaction(bpm, njs_new, rt)
    lo, hi = JUMP_DISTANCE_M
    for _ in range(200):
        jd = jump_distance(bpm, njs_new, off)
        if jd < lo:
            off = round(off + 0.001, 3)
        elif jd > hi:
            off = round(off - 0.001, 3)
        elif (reaction_time_ms(bpm, njs_new, off) > REACTION_MAX_MS
              and jump_distance(bpm, njs_new, round(off - 0.001, 3)) >= lo):
            off = round(off - 0.001, 3)
        else:
            break
    return off
