"""Fix the block problems check.py reports in levels this plugin generated earlier (before a rule
existed), without building the level again: the rest of the level stays exactly as it is.

Usage:
    python fix_cubes.py <song folder> [<song folder> ...] [--levels Normal,Hard] [--strict] [--dry-run] [--undo [--force]]

Levels this plugin made; with --strict every level, a mapper's and an official one too (in the others only a
block drawn twice goes: a file error, not style).

What it changes, with the same passes a new build runs (placement.py):
  1. A block right behind a block of the other colour on the same spot, or behind one of its own
     colour on the spot straight in front of the eyes (the middle row's centre lanes; not one swing
     cutting both), a vision block, moves a lane towards its own hand's side, else to the nearest
     free spot that crosses nothing.
  2. A block of one hand on or beyond the other hand's lane right after it (a quick crossover) moves
     back to its own side.
  3. A block whose swing enters through another block turns to a free direction of the same swing,
     else the other block steps a lane away. In a One Saber level only a block arriving with it counts
     (the block after it is the saber's next cut, as check.py and the preview judge it).
  4. Two-hand hits never end up on one spot or with crossed hands.
  5. A hand cutting the same way again with no time to reset (a flow break, as check.py counts it
     and the preview marks it) gets the block turned to the closest direction that turns far enough
     (placement's last flow pass, smooth_turns); where no direction does (a two-hand hit that would
     swing into the other hand) it becomes a dot, and on Easy, which has no dots, the hand's previous
     cut is turned. A dot is cut the other way from the hand's cut before it (either way only 2 s
     after it): in "down, dot, up" the dot becomes an arrow, or the block after it turns, whichever
     leaves the level's other checks clean (turn_dot_breaks; until 1.9.1 such a break was not seen).
     A block cut at a Mapping Extensions angle is never turned; the flow is not judged across it.
  6. An arc whose two blocks swing the same way (down, arc, down) gets its first block turned, or
     the single block before it left out (elements.turn_arc_heads, as a new build does); one that
     can be fixed neither way is taken out (the report's arcs_removed).
  7. A bomb in the middle or top row where a hand reaches up for a block in that row a lane from
     it, up to 1.2 s later (elements.in_reach), is taken out.
  8. A bomb the sabers swing within 0.4 m of, as the preview moves them (the wind-up before a cut,
     the follow-through after it, where a blade waits between cuts: sabers.py), moves to the
     nearest cell at the same moment where a new build could put it (elements.clear_bomb_paths),
     else it is taken out. With the song's audio (and its libraries) the swings' strength follows
     the music, as in the preview.
  9. A bomb on an arc's path (the saber following the arc would go through it; the preview's
     "arcbomb") is taken out; the arc and its blocks stay.
 10. In a One Saber level, a block hidden on screen behind a nearer block for half its time or more
     (view.py: the preview's camera looks down the lanes, so a middle-row block hides a bottom-row
     one coming soon after it in its lane) moves where it shows, else the block in front of it does:
     another lane of its row or a spot of another row, the least added travel first (view.clear_view,
     as a new build does). The blocks move as check.py and the preview move them: at the speed the
     level's NJS events set (v4.1), on the song's tempo map (until 1.9.1 always at the base NJS).
 11. A two-hand hit cut opposite ways in the top row (one hand up, the other down: a pose with one
     arm turned over, check.py's warning; levels generated before 1.5.3 have it where a hand came
     into a figure on the other swing) is put right where the hands' flow allows: around it, one
     hand's blocks over a stretch turn over (the same spots, cut the other way), or that hand sits
     the pose out and the other plays it alone, as a new build does (turn_torn: the cheapest plan
     of each hand's swings; a flow break is never made, and the hands' same-way repeats and sharp
     turns stay under check.py's limits). It runs on its own: a level with no other problem gets
     only this pass. The level is then checked as check.py checks it: where the repair brings a
     note or problem the level did not have (blocks sat out leaving it below its density range, or
     its new rating as close to a neighbour's in the song's ladder as check.py notes), or a level
     already below that range loses more than 2% of its swings per second, it is done again turning
     blocks only, else the poses stay (the report's torn_check says why).
Arcs and chains move with their blocks (an arc's head or tail, a chain's head and its links), and turn
only where their block turned, by as much (turned_like): an arc a mapper gave a direction of its own
(two arcs from one block curving apart) keeps it wherever its block stays as it was. A chain whose head
turns has its links turned with it (it goes, its head staying a block, where they would leave the grid).
A block the passes take out goes back on the nearest spot of its hand's grid where it breaks no rule
and leaves the flow no worse (a block taken out of down-up-down leaves down-down); only one with
no such spot is taken out, together with an arc or chain that starts or ends on it. A two-hand
hit left swinging into each other (side by side, a hand cutting towards the other) is parted.
Walls are not touched: run fix_walls.py --only-generated afterwards if check.py reports walls.

Only *.generated.dat levels (human mappers' levels are theirs; there these are warnings), v2, v3 and v4 (a v4
level is worked on as v3 data and written back as v4).
One fix runs on every level, a mapper's too, before the others: a block drawn twice (the
same moment, spot, colour and direction: a copy in the file, which the player sees as one block
and can cut once) loses its copy (the report's copies_removed).
Each changed file is first copied to <song>/.bsmapper/<file>.before-fix_cubes; --undo puts it back,
never over a change made after it (by another tool, or by hand in an editor: until 1.9.1 a hand edit
was put back over without a word), unless --force, which loses that change.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import v3_to_v4, v4_to_v3  # noqa: E402
from bsmap import (CUT_DOWNS, CUT_UPS, DIFF_RANK, DIR_STEP, DIR_VEC, FLIP, STACK_S, opposite_cuts, turned_like, arm_cross, blocked_entry, clear_entry_sides, entry_cells,  # noqa: E402
                   bad_crosses, hands_clash, load_song, mode_entry_window, swing_clash, swing_parity, two_hand_pairs,
                   wall_index)
from metrics import DOT_FRESH_S, DOT_LEAD_S, OPPOSITE, SWING_MERGE_S, dot_ways, flow_breaks, parity_breaks, swing_dir, swing_exit_dir, swings  # noqa: E402
from preview import FLOW_RESET_S  # noqa: E402
import placement as PL  # noqa: E402
import elements as EL  # noqa: E402
import view as VW  # noqa: E402
import restore  # noqa: E402

SUFFIX = ".before-fix_cubes"
ARC_FIELDS = ("b", "c", "x", "y", "d", "mu", "tb", "tx", "ty", "tc", "tmu", "m")


def problems(notes, diff, njs, mode: str = "Standard") -> tuple[int, int, int, int, int]:
    """(vision blocks, quick crossovers, blocked swings, crossed or stacked two-hand hits, flow
    breaks: a hand cutting the same way again with no time to reset, as check.py counts them and the
    preview marks them: metrics.flow_breaks). mode: the level's characteristic (One Saber has its own
    rule for blocked swings)."""
    return (len(PL.vision_blocks(notes, PL.VISION_S[diff])), len(PL.crossovers(notes, PL.CROSS_S[diff])),
            len(blocked_entry(notes, mode_entry_window(mode, njs))), len(_bad_doubles(notes, diff)), _flow_breaks(notes))


def _bad_doubles(notes, diff: str | None = None) -> list:
    """(red, blue) of two-hand hits crossed or on one spot. From Hard on a single pair crossed the way
    official maps cross the arms (bsmap.arm_cross) is no fault."""
    out = []
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 3), []).append(n)
    for group in by_t.values():
        rs, bs = [n for n in group if n.c == 0], [n for n in group if n.c == 1]
        crossable = diff in ("Hard", "Expert", "ExpertPlus") and len(rs) == 1 and len(bs) == 1
        for r in rs:
            for b in bs:
                if (r.x > b.x and not (crossable and arm_cross(r, b))) or (r.x, r.y) == (b.x, b.y):
                    out.append((r, b))
    return out


def _fix_doubles(notes, diff: str | None = None) -> None:
    """A two-hand hit left crossed or stacked: red to the left of blue, keeping rows. Where a hand
    cuts a stack (two blocks or more at that moment: one swing), the hands' stacks move as pieces,
    sideways outward by the fewest lanes in all, so no two blocks ever end up on one spot (moving
    each crossed pair on its own put one block of a stack on the other's spot)."""
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 3), []).append(n)
    for group in by_t.values():
        if not _bad_doubles(group, diff):
            continue
        rs, bs = [n for n in group if n.c == 0], [n for n in group if n.c == 1]
        if len(rs) == 1 and len(bs) == 1:
            r, b = rs[0], bs[0]
            lo, hi = min(r.x, b.x), max(r.x, b.x)
            if lo == hi:
                lo, hi = (lo - 1, lo) if lo >= 2 else (lo, lo + 1)
            r.x, b.x = lo, hi
            continue
        best = None
        for dr in range(0, -4, -1):                         # (red's stack left, blue's right)
            for db in range(0, 4):
                if any(not 0 <= n.x + dr <= 3 for n in rs) or any(not 0 <= n.x + db <= 3 for n in bs):
                    continue
                red, blue = [(n.x + dr, n.y) for n in rs], [(n.x + db, n.y) for n in bs]
                if len(set(red + blue)) < len(red) + len(blue) or any(rx > bx for rx, _ in red for bx, _ in blue):
                    continue
                if best is None or db - dr < best[0]:
                    best = (db - dr, dr, db)
        if best is not None:
            for n in rs:
                n.x += best[1]
            for n in bs:
                n.x += best[2]


def _in_double(notes, n) -> bool:
    return any(o is not n and o.c != n.c and abs(o.t - n.t) <= 0.01 for o in notes)


def _move_single(notes, n, diff) -> bool:
    """Move single block n to the nearest spot (own side first) that is free around its time and
    crosses nothing; True if it moved."""
    vw, cw = PL.VISION_S[diff], PL.CROSS_S[diff]
    top = diff not in ("Easy", "Normal")
    side = -1 if n.c == 0 else 1
    for x, y in ((n.x + side, n.y), (n.x, n.y + 1), (n.x + side, n.y + 1), (n.x + 2 * side, n.y),
                 (n.x - side, n.y), (n.x, n.y - 1), (n.x + side, n.y - 1)):
        if not (0 <= x <= 3 and 0 <= y <= (2 if top else 1)) or (n.c == 0 and x == 3) or (n.c == 1 and x == 0):
            continue
        if any(o is not n and abs(o.t - n.t) <= vw and (o.x, o.y) == (x, y) for o in notes):
            continue
        if PL._crosses(notes, n, x, cw):
            continue
        n.x, n.y = x, y
        return True
    return False


def _clean_around(notes, cubes, diff) -> bool:
    """No vision block or quick crossover involves any of `blocks`, and no two blocks share a spot."""
    t0, t1 = min(n.t for n in cubes) - 1.0, max(n.t for n in cubes) + 1.0
    near = [n for n in notes if t0 <= n.t <= t1]
    ids = {id(n) for n in cubes}
    for a, b in PL.vision_blocks(near, PL.VISION_S[diff]) + PL.crossovers(near, PL.CROSS_S[diff]):
        if id(a) in ids or id(b) in ids:
            return False
    return not any(o is not n and abs(o.t - n.t) <= 0.01 and (o.x, o.y) == (n.x, n.y) for n in cubes for o in near)


def _move_double(notes, n, diff) -> bool:
    """Move the two-hand hit n belongs to as one piece (its shape and cut directions stay): a lane
    sideways, a row up or down, or its two blocks a lane further apart. True if it moved."""
    top = diff not in ("Easy", "Normal")
    pair = [n] + [o for o in notes if o is not n and o.c != n.c and abs(o.t - n.t) <= 0.01][:1]
    if len(pair) < 2:
        return False
    r, b = (pair[0], pair[1]) if pair[0].c == 0 else (pair[1], pair[0])
    home = (r.x, r.y, b.x, b.y)
    for rx, ry, bx, by in ((r.x - 1, r.y, b.x - 1, b.y), (r.x + 1, r.y, b.x + 1, b.y),
                           (r.x - 1, r.y, b.x, b.y), (r.x, r.y, b.x + 1, b.y),
                           (r.x, r.y + 1, b.x, b.y + 1), (r.x, r.y - 1, b.x, b.y - 1)):
        if not all(0 <= v <= 3 for v in (rx, bx)) or not all(0 <= v <= (2 if top else 1) for v in (ry, by)):
            continue
        if rx >= bx or rx == 3 or bx == 0:
            continue
        r.x, r.y, b.x, b.y = rx, ry, bx, by
        if _clean_around(notes, [r, b], diff):
            return True
        r.x, r.y, b.x, b.y = home
    return False


def keep_doubles(notes, diff) -> None:
    """A vision block or quick crossover that involves a two-hand hit: a single block in it moves;
    between two doubles, the later double moves as one piece. A strong double keeps its shape
    (the build's passes would move or drop the later block, often half of the double)."""
    for _ in range(3):
        pairs = PL.vision_blocks(notes, PL.VISION_S[diff]) + PL.crossovers(notes, PL.CROSS_S[diff])
        busy = False
        for a, b in pairs:
            da, db = _in_double(notes, a), _in_double(notes, b)
            if db and not da:
                busy |= _move_single(notes, a, diff)
            elif da and not db:
                busy |= _move_single(notes, b, diff)
            elif da and db:
                busy |= _move_double(notes, b, diff) or _move_double(notes, a, diff)
        if not busy:
            break


INWARD = ((3, 5, 7), (2, 4, 6))     # red cutting right, blue cutting left: towards the other hand


def _clash(r, b) -> bool:
    """A two-hand hit whose hands swing into each other (bsmap.swing_clash, the preview's rule: both inward
    one high and one low, two rows apart, pass each other; one above the other in a lane cutting towards each
    other, which until 1.9.4 this rule did not have, and a block moved for it could stay so)."""
    return swing_clash(r.x, r.y, r.d, b.x, b.y, b.d)


def _clashes(notes) -> list:
    """(red, blue) two-hand hits swinging into each other as check.py counts them: the blocks of both hands
    within MOMENT_S (bsmap.two_hand_pairs), red left of blue or in its lane (bsmap.hands_clash; crossed hands
    are the crossed-arms rule's). Until 1.9.1 paired by their times rounded to 10 ms (a hit 2 ms apart across
    a rounding edge was none) and crossed hands cutting apart counted too (an official cross was parted)."""
    return [(r, b) for r, b in two_hand_pairs(notes) if hands_clash(r, b)]


def _flow_breaks(notes, t0: float = -math.inf, t1: float = math.inf) -> int:
    """The level's flow breaks (a hand cutting (nearly) the same way again with no time to reset) as check.py
    counts them, those whose second swing starts between t0 and t1 (default all): metrics.flow_breaks over
    the whole level, where a dot is the swing the flow needs, the other way from the hand's cut before it (a
    turned block's way goes on through the dots after it), and a Mapping Extensions angle is not judged
    across. Until 1.9.1 a copy of the rule here, counted within a second of a changed block, took every dot
    as cut either way ("down, dot, up" was no break) and stopped on an angle (KeyError)."""
    return sum(1 for _, sw in flow_breaks(notes) if t0 <= sw[0].t <= t1)


def _fits(notes, n, diff, njs, mode: str = "Standard", walls=None) -> bool:
    """n, where it is now, breaks none of the rules: vision, crossover, one spot, clash, blocked swing, and a
    wall on the side its swing comes from (walls: the level's, a bsmap.WallIndex; until 1.9.3 not looked at:
    a dot was turned to cut left with a wall right of it)."""
    if not _clean_around(notes, [n], diff):
        return False
    if walls is not None and EL.wall_entry_blocks([n], walls.near(n.t)):
        return False
    if any(_clash(o, n) if o.c == 0 else _clash(n, o) for o in notes if o.c != n.c and abs(o.t - n.t) <= MOMENT_S + 1e-9):
        return False                                    # (one two-hand hit as check.py pairs it: until 1.9.1 within 10 ms)
    near = [o for o in notes if abs(o.t - n.t) <= 1.0]
    return not any(n is a or n is b for a, b in blocked_entry(near, mode_entry_window(mode, njs)))


def _spots(n, diff, home):
    """Every spot of the hand's grid, nearest to `home` first (own side before the other), and the other
    rows of `home`'s own lane where that is on the other hand's side (a mapper's crossed figure: parted
    by rows, the arms staying crossed as the mapper crossed them)."""
    top = 2 if diff not in ("Easy", "Normal") else 1
    own = (lambda x: x <= 2) if n.c == 0 else (lambda x: x >= 1)
    cells = [(x, y) for x in range(4) for y in range(top + 1) if own(x) or x == home[0]]
    return sorted(cells, key=lambda p: (abs(p[0] - home[0]) + abs(p[1] - home[1]), (p[0] > 1) == (n.c == 0)))


def rescue(notes, removed, diff, njs, mode: str = "Standard", walls=None) -> int:
    """A block the passes took out goes back on the nearest spot where it breaks no rule and leaves the
    hand's flow no worse than without it (taking a block out of a down-up-down can leave down-down).
    Returns how many came back."""
    back = 0
    for n, home in removed:
        without = _flow_breaks(notes)
        notes.append(n)
        notes.sort(key=lambda o: o.t)
        for x, y in _spots(n, diff, home):
            n.x, n.y = x, y
            if _fits(notes, n, diff, njs, mode, walls) and _flow_breaks(notes) <= without:
                back += 1
                break
        else:
            notes.remove(n)
    return back


PAIR_MOVE_MAX = 3   # (cells) how far a two-hand hit's blocks may move together, both moves added up


def _move_one(notes, r, b, diff, njs, mode, walls=None) -> bool:
    """One block of the clashing hit to the nearest spot where the hands no longer meet."""
    for n in (b, r):
        home = (n.x, n.y)
        for x, y in (p for p in _spots(n, diff, home) if p != home):
            n.x, n.y = x, y
            if _fits(notes, n, diff, njs, mode, walls) and not _clash(r, b):
                return True
        n.x, n.y = home
    return False


def _move_both(notes, r, b, diff, njs, mode, walls=None) -> bool:
    """Both blocks, the smallest moves together that part them: two blocks cutting inwards on the middle
    row need one to go up and the other down (moving either alone leaves them a row apart)."""
    hr, hb = (r.x, r.y), (b.x, b.y)
    dist = lambda p, h: abs(p[0] - h[0]) + abs(p[1] - h[1])  # noqa: E731
    pairs = sorted(((p, q) for p in _spots(r, diff, hr) if p != hr for q in _spots(b, diff, hb) if q != hb
                    if dist(p, hr) + dist(q, hb) <= PAIR_MOVE_MAX),
                   key=lambda pq: (dist(pq[0], hr) + dist(pq[1], hb), abs(dist(pq[0], hr) - dist(pq[1], hb))))
    for (rx, ry), (bx, by) in pairs:
        r.x, r.y, b.x, b.y = rx, ry, bx, by
        if not _clash(r, b) and _fits(notes, r, diff, njs, mode, walls) and _fits(notes, b, diff, njs, mode, walls):
            return True
    (r.x, r.y), (b.x, b.y) = hr, hb
    return False


def _turn_one(notes, r, b, diff, njs, mode, walls=None) -> bool:
    """One block turned out of the inward set, where no move parts the hit (Easy and Normal have two
    rows only, so "one high, one low" cannot happen there): of both blocks, the turn that leaves the
    cut closest to the mapper's own, with the hand still flowing (at least 90 degrees from its cut
    before and after, within FLOW_RESET_S); side by side, where turning one leaves the other cutting
    into it, both turn (two downs side by side, the commonest double). A block of a stack is left (its
    swing cuts the others)."""
    tries = []
    for n in (r, b):
        # (nor a block cut at a Mapping Extensions angle, none of the nine directions: until 1.9.1 a KeyError)
        if n.d not in DIR_VEC or any(o is not n and o.c == n.c and abs(o.t - n.t) <= SWING_MERGE_S for o in notes):
            continue
        same = [o for o in notes if o.c == n.c and o is not n and o.d != 8]
        prev = next((o for o in reversed(same) if n.t - FLOW_RESET_S <= o.t < n.t - SWING_MERGE_S), None)
        nxt = next((o for o in same if n.t + SWING_MERGE_S < o.t <= n.t + FLOW_RESET_S), None)
        v0 = DIR_VEC[n.d]
        for d in range(8):
            if d == n.d or d in INWARD[n.c]:
                continue
            v = DIR_VEC[d]
            if any(o is not None and o.d in DIR_VEC and DIR_VEC[o.d][0] * v[0] + DIR_VEC[o.d][1] * v[1] > 0.01 for o in (prev, nxt)):
                continue
            tries.append((-(v0[0] * v[0] + v0[1] * v[1]), n.c, id(n), n, d))
    flow = _flow_breaks(notes)
    tries.sort(key=lambda z: z[:3])
    for _, _, _, n, d in tries:
        old = n.d
        n.d = d
        if not _clash(r, b) and _fits(notes, n, diff, njs, mode, walls) and _flow_breaks(notes) <= flow:
            return True
        n.d = old
    pairs = [(x, y) for x in tries if x[3] is r for y in tries if y[3] is b]
    for (_, _, _, _, dr), (_, _, _, _, db) in sorted(pairs, key=lambda p: p[0][0] + p[1][0]):
        old = (r.d, b.d)
        r.d, b.d = dr, db
        if not _clash(r, b) and _fits(notes, r, diff, njs, mode, walls) and _fits(notes, b, diff, njs, mode, walls) \
                and _flow_breaks(notes) <= flow:
            return True
        r.d, b.d = old
    return False


def part_clashes(notes, diff, njs, mode: str = "Standard", walls=None) -> None:
    """A two-hand hit left swinging into each other (side by side, a hand cutting towards the other,
    or both cutting inwards at heights where they meet): one of its blocks moves to the nearest spot
    where they no longer do (for both cutting inwards: one high and one low, two rows apart); else
    both move (two inward blocks on one row: one up, one down); else, where no move parts them (Easy
    and Normal), one block turns out of the inward set as little as the hand's flow allows (both,
    side by side)."""
    for r, b in _clashes(notes):
        if hands_clash(r, b) and not _move_one(notes, r, b, diff, njs, mode, walls):
            if not _move_both(notes, r, b, diff, njs, mode, walls):
                _turn_one(notes, r, b, diff, njs, mode, walls)


def _along(sw, d: int) -> bool:
    """A swing of several blocks (a stack, a window) is cut along their line (placement's rule)."""
    dx, dy = sw[-1].x - sw[0].x, sw[-1].y - sw[0].y
    vx, vy = DIR_VEC[d]
    return len(sw) < 2 or (dx, dy) == (0, 0) or dx * vy - dy * vx == 0


def _dot_way(hand: list, i: int) -> int:
    """The way the flow cuts dot swing i of a hand's swings (metrics.flow_breaks): the other way from the
    hand's cut before it, through the dots between (a flow break after it has such a cut)."""
    k = i
    while swing_dir(hand[k]) == 8:
        k -= 1
    way = swing_exit_dir(hand[k])
    return way if (i - k) % 2 == 0 else OPPOSITE[way]


def turn_dot_breaks(notes, diff, njs, mode: str = "Standard", walls=None) -> int:
    """Flow breaks after a dot, which placement's flow pass leaves as they are (it takes a dot as cut either
    way; check.py's rule, metrics.flow_breaks, takes it as cut back the other way from the hand's cut before it,
    so in "down, dot, up" the hand cuts up twice): the dot becomes an arrow, or the hand's swing after it
    turns (a stack along its line; on Easy only up, down, left or right), whichever leaves the level the
    fewest flow breaks with no block breaking another rule (_fits: vision, crossover, one spot, hands
    swinging into each other, blocked swings) and its sharp turns and same-swing repeats within check.py's
    limits (or no more than before), then the fewest of these, then the smallest turn (a dot's from the
    way the flow cuts it), the dot first. A break nothing removes so stays (check.py reports it). Returns
    how many were turned. (Until 1.9.1 fix_cubes did not see these breaks: its own copy of the flow rule
    took every dot as either way.)"""
    allowed = (0, 1, 2, 3) if diff == "Easy" else tuple(range(8))
    sharp_limit = max(SHARP_PER100, sharp_per100(notes, diff))
    rep_limit = max(repeat_limit(diff), repeats_per100(notes))
    done, tried = 0, set()
    while True:
        todo = [(pv, sw) for pv, sw in flow_breaks(notes) if swing_dir(pv) == 8 and (id(pv[0]), id(sw[0])) not in tried]
        if not todo:
            return done
        pv, sw = todo[0]
        tried.add((id(pv[0]), id(sw[0])))
        hand = swings([n for n in sorted(notes, key=lambda n: n.t) if n.c == pv[0].c])
        way = _dot_way(hand, next(i for i, h in enumerate(hand) if h[0] is pv[0]))
        d = swing_dir(sw)
        opts = [(_angle(way, o), 0, o, pv) for o in allowed if _along(pv, o)]
        if all(n.d in (8, d) for n in sw):                # (a flick, cut two ways, stays as it is)
            opts += [(_angle(d, o), 1, o, sw) for o in allowed if o != d and _along(sw, o)]
        before, best = _flow_breaks(notes), None
        for cost, kind, o, cubes in opts:
            moved = [n for n in cubes if kind == 0 or n.d != 8]   # (the dot's blocks; the swing's arrows)
            old = [n.d for n in moved]
            for n in moved:
                n.d = o
            left = _flow_breaks(notes)
            if left < before and all(_fits(notes, n, diff, njs, mode, walls) for n in moved):
                sharp, rep = sharp_per100(notes, diff), repeats_per100(notes)
                score = (left, sharp, rep, cost, kind)
                if sharp <= sharp_limit + 1e-9 and rep <= rep_limit + 1e-9 and (best is None or score < best[0]):
                    best = (score, moved, o)
            for n, od in zip(moved, old):
                n.d = od
        if best is not None:
            for n in best[1]:
                n.d = best[2]
            done += 1


def _off_walls(notes, before: dict, walls) -> None:
    """A block a pass that does not see the walls (placement's, bsmap's) turned or moved so that a wall stands on
    the side its swing comes from (check.py's rule) goes back as it was (`before`: {id: (x, y, d)} before the
    pass), with the rest of its hand's hit. (Until 1.9.3 nothing here looked at the walls.)"""
    if walls is None:
        return
    for n in notes:
        old = before.get(id(n))
        if old is None or old == (n.x, n.y, n.d) or not EL.wall_entry_blocks([n], walls.near(n.t)):
            continue
        was = copy.copy(n)
        was.x, was.y, was.d = old
        if EL.wall_entry_blocks([was], walls.near(n.t)):
            continue                                    # (it had one already)
        for m in notes:
            if m.c == n.c and abs(m.t - n.t) <= SWING_MERGE_S and id(m) in before:
                m.x, m.y, m.d = before[id(m)]


def _smooth_turns(notes, diff, njs, mode: str = "Standard", walls=None) -> None:
    """The build's last flow pass (placement.smooth_turns: no turn under 90 degrees), then the breaks after
    a dot it leaves (turn_dot_breaks). A block cut at a Mapping Extensions angle (none of the nine
    directions) goes through the first as a dot, which it does not judge the flow across (nor does
    check.py's rule across an angle), and comes back as it was (until 1.9.1 it stopped fix_cubes: KeyError)."""
    angles = [(n, n.d) for n in notes if n.d not in DIR_VEC and n.d != 8]
    for n, _ in angles:
        n.d = 8
    before = {id(n): (n.x, n.y, n.d) for n in notes}
    try:
        PL.smooth_turns(notes, diff, njs)
    finally:
        for n, d in angles:
            n.d = d
            before[id(n)] = (n.x, n.y, d)
    _off_walls(notes, before, walls)
    turn_dot_breaks(notes, diff, njs, mode, walls)


def uncross(notes, diff, njs, mode: str = "Standard", walls=None, wide: bool = True) -> int:
    """Two-hand hits crossed as official maps cross, but too quickly for the lanes the hands travel or (`wide`:
    a generated level, which crosses neighbouring lanes only) wider (bsmap.bad_crosses, check.py's rule): the
    two blocks swap lanes, else go to the nearest spots on their own sides, uncrossed, breaking no rule (_fits:
    vision, crossover, one spot, the hands swinging into each other, blocked swings, walls). Their cuts stay,
    so the flow (the 1.9.2 dot rule too) stays as it was. Returns how many were uncrossed. (Until 1.9.3 such
    crosses stayed: a cross from one edge of the grid to the other a quarter second after the hands' blocks
    there passed.)"""
    if diff in ("Easy", "Normal"):
        return 0
    done = 0
    for r, b, _ in bad_crosses(notes, wide):
        if r.x <= b.x or r not in notes or b not in notes:
            continue
        home = (r.x, r.y, b.x, b.y)
        dist = lambda p, h: abs(p[0] - h[0]) + abs(p[1] - h[1])  # noqa: E731
        hr, hb = (home[2], home[1]), (home[0], home[3])         # (swapped: each in the other's lane)
        tries = [(hr, hb)] + sorted(((p, q) for p in _spots(r, diff, hr)[:6] for q in _spots(b, diff, hb)[:6]
                                     if p[0] < q[0] and (p, q) != (hr, hb)),
                                    key=lambda pq: dist(pq[0], hr) + dist(pq[1], hb))
        for (rx, ry), (bx, by) in tries:
            r.x, r.y, b.x, b.y = rx, ry, bx, by
            if rx < bx and not hands_clash(r, b) and _fits(notes, r, diff, njs, mode, walls) \
                    and _fits(notes, b, diff, njs, mode, walls):
                done += 1
                break
        else:
            r.x, r.y, b.x, b.y = home
    return done


def _cross_count(notes, lvl) -> int:
    """check.py's crossed hits too quick or (a generated level) too wide (bsmap.bad_crosses), from Hard on."""
    return 0 if lvl.difficulty in ("Easy", "Normal") else len(bad_crosses(notes, lvl.generated))


def fix_notes(notes, diff, njs, mode: str = "Standard", walls=None, wide: bool = True) -> list:
    """Run the build's passes until the four rules hold (or six rounds), then put back what they
    took out where a spot allows and part two-hand hits that swing into each other. No block is turned
    or moved so that one of the level's walls (`walls`) stands on the side its swing comes from (check.py's
    rule; until 1.9.3 the walls were not looked at). Returns the notes left."""
    notes = sorted(notes, key=lambda n: n.t)
    home = {id(n): (n, (n.x, n.y)) for n in notes}
    wi = wall_index(walls) if walls else None
    keep_doubles(notes, diff)
    for _ in range(6):
        for step in (lambda: PL.clear_vision(notes, diff), lambda: PL.clear_crossings(notes, diff),
                     lambda: _fix_doubles(notes, diff),
                     lambda: clear_entry_sides(notes, mode_entry_window(mode, njs), diff not in ("Easy", "Normal"))):
            before = {id(n): (n.x, n.y, n.d) for n in notes}
            step()
            _off_walls(notes, before, wi)
        _smooth_turns(notes, diff, njs, mode, wi)          # (the build's last flow pass: no turn under 90 degrees)
        if not any(problems(notes, diff, njs, mode)):
            break
    kept = {id(n) for n in notes}
    rescue(notes, [v for k, v in home.items() if k not in kept], diff, njs, mode, wi)
    part_clashes(notes, diff, njs, mode, wi)
    uncross(notes, diff, njs, mode, wi, wide)               # (crosses too quick or too wide: bsmap.cross_fault)
    _smooth_turns(notes, diff, njs, mode, wi)              # (parting a two-hand hit can turn a block)
    return notes


# Pass 11: two-hand poses cut opposite ways. Of the library's human maps' two-hand hits in one row,
# 6% of the top row's are cut one hand up and the other down, 14% of the middle row's and 12% of the
# bottom row's (a stretch low down); of levels generated before 1.5.3, 35% of the top row's, a hand
# come into a figure on the other swing and played it turned over. Around each top-row one, every
# swing of a hand is kept, turned over or sat out at the least cost of these (the other hand as it
# is; then the other hand, around the same pose):
TORN_UPS, TORN_DOWNS = CUT_UPS, CUT_DOWNS
TORN_ROW_W = (1.0, 3.0, 10.0)     # a pose cut opposite ways in the bottom, middle, top row
TORN_AROUND_S = 5.0               # (s) how far from a top-row one a hand's blocks may change
W_TURN, W_SIT = 0.4, 5.0          # a block turned over; a block sat out (taken out: the other hand plays the pose alone)
W_BREAK = 1e6                     # a flow break (the same way again within FLOW_RESET_S): never made
W_SNAP, W_QUICK, W_SLOW = 12.0, 4.0, 1.0   # the same swing again (forehand after forehand) within FLOW_RESET_S,
#                                   sooner than the difficulty lets a hand reset (placement.RESET_S), later
W_SHARP = 6.0                     # a sharp turn (check.py's: under 90 degrees within reset_window, 135 within 0.3 s)
PARITY_S = 2.0                    # (metrics.parity_breaks: the same swing again this soon counts)
SHARP_PER100 = 2.0                # (check.py notes more sharp turns than this per 100 blocks)
MOMENT_S = 0.011                  # (s) blocks of both hands this close are one two-hand hit
STATS_PATH = Path(__file__).resolve().parent.parent / "references" / "corpus-stats.json"
_KEEP, _TURN, _SIT = 0, 1, 2


_opposite = opposite_cuts


def torn_poses(notes, rows=(2,)) -> list:
    """(red, blue) two-hand hits in a row of `rows` (default the top one, as check.py warns) whose
    hands cut opposite ways: one up (or up-left, up-right), the other down. Paired as check.py pairs them
    (bsmap.two_hand_pairs: within MOMENT_S; until 1.9.1 by their times rounded to 10 ms)."""
    return [(r, b) for r, b in two_hand_pairs(notes) if r.y in rows and b.y == r.y and _opposite(r.d, b.d)]


def repeat_limit(diff: str) -> float:
    """check.py's limit on a level's same-swing repeats per 100 swings (human maps' third quartile for
    the difficulty, at least 2)."""
    try:
        st = json.loads(STATS_PATH.read_text(encoding="utf-8"))["difficulty"][diff]["parity_breaks_per100"]
        return max(float(st["p75"]), 2.0)
    except (OSError, KeyError, TypeError, ValueError):
        return 2.0


def repeats_per100(notes) -> float:
    """Same-swing repeats (a hand's forehand after a forehand within 2 s) per 100 swings, as check.py counts."""
    sws = swings(sorted(notes, key=lambda n: n.t))
    return 100.0 * parity_breaks(sws) / max(1, len(sws))


def _angle(d0: int, d1: int) -> float:
    (x0, y0), (x1, y1) = DIR_VEC[d0], DIR_VEC[d1]
    return math.degrees(math.acos(max(-1.0, min(1.0, (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1))))))


def _sharp(d0: int, d1: int, dt: float) -> bool:
    """check.py's sharp turn between a hand's cuts dt seconds apart (within its reset window). A cut at a
    Mapping Extensions angle (none of the nine directions) is not judged (until 1.9.1 a KeyError)."""
    if d0 not in DIR_VEC or d1 not in DIR_VEC:
        return False
    ang = _angle(d0, d1)
    return (dt < 0.3 and ang < 135) or ang < 90


def sharp_per100(notes, diff: str) -> float:
    """Sharp turns per 100 blocks as check.py counts them (metrics.sharp_turns): one hand's next cut turning less
    than 90 degrees within placement.reset_window, or less than 135 within 0.3 s, a dot the swing the flow
    needs (until 1.9.1 dots were left out)."""
    import metrics
    reset_s = PL.reset_window(diff) if diff in PL.RESET_S else 1.0
    return 100.0 * metrics.sharp_turns(notes, reset_s) / max(1, len(notes))


class _TornHand:
    """One hand's swings around a top-row torn pose (`span`, seconds): what each may do (be kept, turned
    over, sat out) and what that costs; solve() finds the cheapest plan, the other hand as it is."""

    def __init__(self, notes, c, diff, entry_w, sliders, chains, walls, span, scale, sit=True):
        self.c, self.diff, self.scale = c, diff, scale
        self.reset_s = PL.reset_window(diff) if diff in PL.RESET_S else 1.0
        self.sws = [s for s in swings(notes) if s[0].c == c]
        n_sw = len(self.sws)
        others = [n for n in notes if n.c != c]
        ot = [n.t for n in others]
        index = {id(n): i for i, s in enumerate(self.sws) for n in s}
        self.dot = [swing_dir(s) == 8 for s in self.sws]
        self.t0 = [s[0].t for s in self.sws]
        self.t1 = [s[-1].t for s in self.sws]
        # (a cut at a Mapping Extensions angle, none of the nine directions, is never turned over: pinned below)
        self.ent = [(swing_dir(s), FLIP.get(swing_dir(s), swing_dir(s))) for s in self.sws]
        self.ext = [(swing_exit_dir(s), FLIP.get(swing_exit_dir(s), swing_exit_dir(s))) for s in self.sws]
        self.par = [(swing_parity(c, e), swing_parity(c, f)) for e, f in self.ent]
        self.arrows = [sum(1 for n in s if n.d != 8) for s in self.sws]
        self.mates = [others[bisect.bisect_left(ot, s[0].t - MOMENT_S):bisect.bisect_right(ot, s[-1].t + MOMENT_S)]
                      for s in self.sws]
        self.torn = []                                    # (cost as it is, cost turned over)
        for s, mates in zip(self.sws, self.mates):
            k = f = 0.0
            for n in s:
                for o in mates:
                    if n.d != 8 and o.d != 8 and o.y == n.y and abs(o.t - n.t) <= MOMENT_S:
                        k += TORN_ROW_W[n.y] * _opposite(n.d, o.d)
                        f += TORN_ROW_W[n.y] * _opposite(FLIP.get(n.d, n.d), o.d)
            self.torn.append((k, f))
        self.lo = bisect.bisect_left(self.t0, span[0])
        self.hi = bisect.bisect_right(self.t0, span[1])
        free = [self.lo <= i < self.hi for i in range(n_sw)]
        # (by beat: the passes before this one may have moved a chain's head; the hand cuts one swing there)
        heads = {round(ch.get("b", 0), 3) for ch in chains if ch.get("c", 0) == c}
        head = [any(round(n.b, 3) in heads for n in s) for s in self.sws]
        # (a chain's head stays: its links point its way; so do a slider's blocks, cut in the swing's order)
        pinned = [not free[i] or self.dot[i] or head[i] or s[-1].t - s[0].t > STACK_S or any(n.d not in FLIP for n in s)
                  for i, s in enumerate(self.sws)]
        # an arc's two blocks in neighbouring swings turn over together (unless that puts a block in the
        # arc's way); any other arc end stays
        self.tied = [False] * n_sw                        # tied[i]: swings i and i+1 do the same
        arc_end = [False] * n_sw
        linked = _arc_linked(sliders)
        for a in sliders:
            if a.get("c", 0) != c:
                continue
            ends = [EL.cube_at(notes, a.get(kb, 0), c, spot=(a.get(kx, 0), a.get(ky, 0)))
                    for kb, kx, ky in (("b", "x", "y"), ("tb", "tx", "ty"))]
            ix = [index.get(id(e)) if e is not None else None for e in ends]
            for i in ix:
                if i is not None:
                    arc_end[i] = True
            if None not in ix and ix[1] == ix[0] + 1 and _arc_turns_clear(ends[0], ends[1], self.sws[ix[0]] + self.sws[ix[1]],
                                                                          notes, linked):
                self.tied[ix[0]] = True
            else:
                for i in ix:
                    if i is not None:
                        pinned[i] = True
        spread = True
        while spread:
            spread = False
            for i in range(n_sw - 1):
                if self.tied[i] and pinned[i] != pinned[i + 1]:
                    pinned[i] = pinned[i + 1] = spread = True
        at = [n.t for n in notes]
        self.can_turn = [not pinned[i] and self._turn_fits(i, notes, at, entry_w, walls) for i in range(n_sw)]
        # a block sat out: a single one (no arc's or chain's end), alone or the half of a top-row torn pose
        self.can_sit = [sit and free[i] and len(s) == 1 and not self.dot[i] and not arc_end[i] and not head[i]
                        and (self.torn[i][0] >= TORN_ROW_W[2] or not any(abs(o.t - s[0].t) <= MOMENT_S for o in self.mates[i]))
                        for i, s in enumerate(self.sws)]

    def _turn_fits(self, i, notes, at, entry_w, walls) -> bool:
        """Swing i turned over neither has a block's swing come through another block or a wall nor the
        hands swing into each other, where they did not before."""
        sw = self.sws[i]
        mine = {id(m) for m in sw}
        for n in sw:
            if n.d == 8:
                continue
            near = [m for m in notes[bisect.bisect_left(at, n.t - 0.02):bisect.bisect_right(at, n.t + entry_w)] if m is not n]
            if self._blocks(n, FLIP[n.d], near, mine) > self._blocks(n, n.d, near, mine):
                return False
            turned = copy.copy(n)
            turned.d = FLIP[n.d]
            if walls and len(EL.wall_entry_blocks([turned], walls)) > len(EL.wall_entry_blocks([n], walls)):
                return False
            for o in self.mates[i]:
                if abs(o.t - n.t) <= MOMENT_S:
                    now = _clash(turned, o) if self.c == 0 else _clash(o, turned)
                    if now and not (_clash(n, o) if self.c == 0 else _clash(o, n)):
                        return False
        return True

    @staticmethod
    def _blocks(n, d, near, mine) -> int:
        """Blocks on the side block n's swing comes from when cut d (bsmap.blocked_entry's rule; the blocks
        of its own swing turn with it)."""
        cells = entry_cells(n.x, n.y, d)
        count = 0
        for m in near:
            if (m.x, m.y) not in cells:
                continue
            md = FLIP[m.d] if id(m) in mine and d != n.d else m.d
            if m.c == n.c and abs(m.t - n.t) <= STACK_S and (md == d or md == 8 or d == 8):
                continue                                  # (a stack: one swing cuts both)
            count += 1
        return count

    def _cost(self, i, a) -> float:
        if a == _KEEP:
            return self.torn[i][0]
        if a == _TURN:
            return W_TURN * self.arrows[i] + self.torn[i][1]
        return W_SIT

    def _step(self, st, j, b) -> tuple[float, tuple]:
        """(cost, state) of the hand's next swing j done as b says, after state st = (swing i, its action,
        the swing the hand is on after it (after a dot, the other one), its last cut that is no dot as
        (swing, action)); i -1: no swing before."""
        i, a, e, la = st
        if self.dot[j]:
            return 0.0, (j, b, None if e is None else "back" if e == "fore" else "fore", la)
        p = self.par[j][b]
        cost = 0.0
        if i >= 0:
            way = self._leaves(i, a, la) if self.t0[j] - self.t1[i] < FLOW_RESET_S else None
            if way is not None and self.ent[j][b] in DIR_VEC and self.ext[j][b] in DIR_VEC:
                (x0, y0), (x1, y1) = DIR_VEC[way], DIR_VEC[self.ent[j][b]]
                if x0 * x1 + y0 * y1 > 0.01:
                    cost += W_BREAK
            gap = self.t0[j] - self.t0[i]
            if e is not None and p == e and gap < PARITY_S:
                cost += W_SNAP if gap < FLOW_RESET_S else self.scale * (W_SLOW if gap >= PL.RESET_S[self.diff] else W_QUICK)
        if la is not None and self._sharp_after(la, j, b):
            cost += self.scale * W_SHARP
        return cost, (j, b, p, (j, b))

    def _sharp_after(self, la, j, b) -> bool:
        """Swing j, done as b says, is a sharp turn as check.py counts it (metrics.sharp_turns) after the hand's
        last cut that is no dot (la: (swing, action)) and the dots between: each dot read as a swing of its own,
        back the other way from the cut before it, straight or 45 degrees (dot_ways; any way DOT_FRESH_S after
        it), or, DOT_LEAD_S or closer to the hand's swing before or after it, a part of that swing; sharp only
        when every reading is. (Until 1.9.3 the dots were skipped: "down, dot, down" cost a sharp turn here,
        down after down, which check.py does not count, and a plan could turn it to break the flow instead.)"""
        k, ak = la
        w0, d1 = self.ext[k][ak], self.ent[j][b]
        if w0 not in OPPOSITE or d1 not in DIR_VEC or self.ent[k][ak] not in DIR_VEC:
            return False
        reads = [(w0, self.t1[k], w0)]                  # (way, time, the straight line)
        chain = [m for m in range(k + 1, j) if self.dot[m]]   # (a swing between that is no dot is sat out)
        times = [self.t1[k]] + [self.t0[m] for m in chain] + [self.t0[j]]
        for q, m in enumerate(chain):
            new = []
            for w, t, line in reads:
                if self.t0[m] - t >= DOT_FRESH_S:
                    return False
                new += [(o, self.t1[m], OPPOSITE[line]) for o in dot_ways(line)]
            if self.t0[m] - times[q] <= DOT_LEAD_S or times[q + 2] - self.t1[m] <= DOT_LEAD_S:
                new += reads
            reads = list(dict.fromkeys(new))
        judged = [(w, t) for w, t, _ in reads if 0.02 < self.t0[j] - t < self.reset_s + 1e-6]
        return bool(judged) and len(judged) == len(reads) and all(_sharp(w, d1, self.t0[j] - t) for w, t in judged)

    def _leaves(self, i, a, la) -> int | None:
        """The way the hand leaves swing i, done as a says, for the flow rule (metrics.flow_breaks): its last
        cut; a dot's, the other way from the hand's cut before it (la: its last swing that is no dot, and
        how it was done), through the dots between. None where a dot comes in fresh (DOT_FRESH_S after
        the hand's swing before), after no cut, or after a Mapping Extensions angle. (Until 1.9.1 a dot
        was taken as cut either way: a plan could make "down, dot, up".)"""
        if not self.dot[i]:
            return self.ext[i][a] if self.ent[i][a] in DIR_VEC and self.ext[i][a] in DIR_VEC else None
        if la is None or self.ent[la[0]][la[1]] not in DIR_VEC:
            return None
        k, ak = la
        way, t = self.ext[k][ak], self.t0[k]
        for m in range(k + 1, i + 1):
            if not self.dot[m]:
                continue                                  # (a swing sat out: not cut)
            if way not in OPPOSITE or self.t0[m] - t >= DOT_FRESH_S:
                return None
            way, t = OPPOSITE[way], self.t0[m]
        return way

    def solve(self) -> tuple[float, dict]:
        """The cheapest plan for the swings in the span: (how much cheaper than keeping them as they are,
        {swing: _TURN or _SIT} for those that change). A dynamic program over the hand's swings from the
        last one before the span that is no dot (kept, its swing known) to the first one after it."""
        n, lo, hi = len(self.sws), self.lo, self.hi
        if lo >= hi:
            return 0.0, {}
        s0 = lo - 1
        while s0 >= 0 and self.dot[s0]:
            s0 -= 1
        s1 = hi
        while s1 < n and self.dot[s1]:
            s1 += 1
        last = min(s1, n - 1)
        start = (s0, _KEEP, self.par[s0][_KEEP], (s0, _KEEP)) if s0 >= 0 else (-1, _KEEP, None, None)
        best = {start: (0.0, None, None)}                 # state -> (cost, state before, swing sat out)
        at = {s0: [start]}
        for j in range(s0 + 1, last + 1):
            acts = (_KEEP, _TURN) if lo <= j < hi and self.can_turn[j] else (_KEEP,)
            for i in (j - 1, j - 2):
                sit = i == j - 2                          # (swing j-1 sat out; never two in a row)
                if sit and not (lo <= j - 1 < hi and self.can_sit[j - 1]):
                    continue
                for st in at.get(i, ()):
                    c0 = best[st][0] + (W_SIT if sit else 0.0)
                    for b in acts:
                        if not sit and i >= 0 and self.tied[i] and st[1] != b:
                            continue
                        sc, key = self._step(st, j, b)
                        cost = c0 + sc + self._cost(j, b)
                        if key not in best:
                            at.setdefault(j, []).append(key)
                        elif cost >= best[key][0] - 1e-9:
                            continue
                        best[key] = (cost, st, j - 1 if sit else None)
        ends = [(best[st][0], st, None) for st in at.get(last, ())]
        if s1 >= n and lo <= n - 1 < hi and self.can_sit[n - 1] and n - 2 >= s0:
            ends += [(best[st][0] + W_SIT, st, n - 1) for st in at.get(n - 2, ())]
        if not ends:
            return 0.0, {}
        cost, st, sat = min(ends, key=lambda z: z[0])
        plan = {}
        if sat is not None:
            plan[sat] = _SIT
        while st is not None and st[0] >= 0:
            plan[st[0]] = st[1]
            _, st, sat = best[st]
            if sat is not None:
                plan[sat] = _SIT
        base, st = 0.0, start                             # (keeping every swing as it is)
        for j in range(s0 + 1, last + 1):
            sc, st = self._step(st, j, _KEEP)
            base += sc + self._cost(j, _KEEP)
        return base - cost, {i: a for i, a in plan.items() if a != _KEEP and lo <= i < hi}

    def apply(self, notes, plan: dict) -> tuple[int, int]:
        """Turn over and take out what the plan says; (blocks turned, blocks taken out)."""
        turned, gone = 0, set()
        for i, a in plan.items():
            for n in self.sws[i]:
                if a == _TURN and n.d != 8:
                    n.d = FLIP[n.d]
                    turned += 1
                elif a == _SIT:
                    gone.add(id(n))
        if gone:
            notes[:] = [n for n in notes if id(n) not in gone]
        return turned, len(gone)


def _arc_linked(sliders) -> set:
    """(beat, colour) of every arc's end: the blocks of a chain of arcs never block each other (check.py)."""
    return {(round(s.get(k, 0), 3), s.get("c", 0)) for s in sliders for k in ("b", "tb")}


def _arc_clear(head, tail, notes, linked) -> bool:
    """check.py's rule: nothing in the arc's way (on its curve, or crowding where it lands)."""
    others = [n for n in notes if n is head or n is tail or (round(n.b, 3), n.c) not in linked]
    return EL.arc_path_clear(head, tail, others)


def _arc_turns_clear(head, tail, cubes, notes, linked) -> bool:
    """An arc whose two swings (`blocks`) turn over stays clear, or was not before."""
    if not _arc_clear(head, tail, notes, linked):
        return True
    for n in cubes:
        n.d = FLIP.get(n.d, n.d)
    try:
        return _arc_clear(head, tail, notes, linked)
    finally:
        for n in cubes:
            n.d = FLIP.get(n.d, n.d)


def arcs_in_the_way(notes, sliders) -> int:
    """Arcs with a block in their way, as check.py counts them."""
    linked = _arc_linked(sliders)
    bad = 0
    for s in sliders:
        c = s.get("c", 0)
        head = EL.cube_at(notes, s.get("b", 0), c, spot=(s.get("x", 0), s.get("y", 0)))
        tail = EL.cube_at(notes, s.get("tb", 0), c, spot=(s.get("tx", 0), s.get("ty", 0)))
        bad += head is not None and tail is not None and not _arc_clear(head, tail, notes, linked)
    return bad


def _torn_spans(notes) -> list[tuple[float, float]]:
    """The stretches within TORN_AROUND_S of a top-row torn pose, overlapping ones joined."""
    out: list[tuple[float, float]] = []
    for t in sorted(r.t for r, _ in torn_poses(notes)):
        if out and t - TORN_AROUND_S <= out[-1][1]:
            out[-1] = (out[-1][0], t + TORN_AROUND_S)
        else:
            out.append((t - TORN_AROUND_S, t + TORN_AROUND_S))
    return out


def _turn_torn_once(notes, diff, entry_w, sliders, chains, walls, scale, sit) -> tuple[int, int]:
    turned = sat = 0
    for _ in range(2):                                    # (a second round for what the first left)
        spans = _torn_spans(notes)
        if not spans:
            break
        for span in spans:
            done: set = set()
            while len(done) < 2:                          # (the hand whose plan gains most first, then the other)
                tries = []
                for c in (0, 1):
                    if c not in done:
                        hand = _TornHand(notes, c, diff, entry_w, sliders, chains, walls, span, scale, sit)
                        gain, plan = hand.solve()
                        if plan and gain > 0.05:
                            tries.append((gain, c, hand, plan))
                if not tries:
                    break
                _, c, hand, plan = max(tries, key=lambda z: (z[0], -z[1]))
                t, s = hand.apply(notes, plan)
                turned, sat = turned + t, sat + s
                done.add(c)
    return turned, sat


def turn_torn(notes, diff, njs, mode, sliders, chains, walls, sit: bool = True) -> tuple[int, int]:
    """Pass 11 (Standard levels): put right the two-hand poses cut opposite ways in the top row, each
    hand's blocks around them turned over or sat out where that costs least (_TornHand; sit=False: none
    sat out). `notes` is changed in place (turned blocks' directions, sat-out blocks taken out of the
    list); sliders and chains as in the level file (arcs' ends turn with their blocks when the file is
    written). Where the result would have more vision blocks, crossovers, blocked swings, flow breaks,
    hands swinging into each other, same-way arcs, arcs with a block in their way or blocks swung at
    through a wall, the level stays as it was; where it would have more same-swing repeats or sharp
    turns than check.py allows (and than before), those cost more and the plans are made again.
    Returns (blocks turned over, blocks sat out)."""
    if mode != "Standard" or not torn_poses(notes):
        return 0, 0
    notes.sort(key=lambda n: n.t)
    entry_w = mode_entry_window(mode, njs)
    keep, dirs = list(notes), [(n, n.d) for n in notes]

    def measures():
        return problems(notes, diff, njs, mode) + (len(_clashes(notes)), len(EL.same_way_arcs(notes, sliders)),
                                                    len(EL.wall_entry_blocks(notes, walls)), arcs_in_the_way(notes, sliders))
    before = measures()
    limit = max(repeat_limit(diff), repeats_per100(notes))
    sharp_limit = max(SHARP_PER100, sharp_per100(notes, diff))
    for scale in (1.0, 2.0, 4.0, 8.0):
        turned, sat = _turn_torn_once(notes, diff, entry_w, sliders, chains, walls, scale, sit)
        if not turned and not sat:
            return 0, 0
        if all(a <= b for a, b in zip(measures(), before)) and repeats_per100(notes) <= limit + 1e-9 \
                and sharp_per100(notes, diff) <= sharp_limit + 1e-9:
            return turned, sat
        notes[:] = keep
        for n, d in dirs:
            n.d = d
    return 0, 0


def _key(b, c, x, y):
    return (round(b, 3), c, x, y)


def _entries_of(notes, entries: list) -> dict | None:
    """{id(block): its own entry in the file} for a v3 or v2 level's blocks (`entries`: its colorNotes, or its _notes'
    blocks): the entry of
    the block's beat, colour, spot and cut, and of two such (a block drawn twice) the one in the same place in
    file order (the loader keeps that order among them: it sorts the blocks by beat, colour and spot, and the
    sort is stable). None when a block has no entry of its own. (Until 1.9.1 two blocks of one colour on one
    spot at one moment, cut different ways, sent the level to a pairing in file order with the loader's
    sorted blocks: an entry was written with another block's place, a double came out crossed.)"""
    free: dict = {}
    for o in entries:
        if "_time" in o:                                    # (a v2 entry)
            k = (float(o.get("_time", 0)), int(o.get("_type", 0)), int(o.get("_lineIndex", 0)), int(o.get("_lineLayer", 0)),
                 int(o.get("_cutDirection", 0)))
        else:
            k = (float(o.get("b", 0)), int(o.get("c", 0)), int(o.get("x", 0)), int(o.get("y", 0)), int(o.get("d", 0)))
        free.setdefault(k, []).append(o)
    out = {}
    for n in notes:
        q = free.get((n.b, n.c, n.x, n.y, n.d))
        if not q:
            return None
        out[id(n)] = q.pop(0)
    return out


def _chain_turned(s: dict, od: int, nd: int) -> bool:
    """A chain whose head block turned from od to nd: its links go the way the head now cuts (the tail
    turned about the head as the head did). False when the tail would leave the grid."""
    dx, dy = s.get("tx", 0) - s.get("x", 0), s.get("ty", 0) - s.get("y", 0)
    if nd == FLIP.get(od):
        if od in (0, 1):                                    # (up/down turned over: the tail mirrors up/down)
            dy = -dy
        elif od in (2, 3):
            dx = -dx
        else:                                               # (a diagonal turned over keeps its side: FLIP)
            dy = -dy
    else:
        k = (DIR_STEP.get(nd, 0) - DIR_STEP.get(od, 0)) % 8
        a = math.radians(45 * k)
        dx, dy = round(dx * math.cos(a) - dy * math.sin(a)), round(dx * math.sin(a) + dy * math.cos(a))
    tx, ty = s.get("x", 0) + dx, s.get("y", 0) + dy
    if not (0 <= tx <= 3 and 0 <= ty <= 2) or (dx, dy) == (0, 0):
        return False
    s["d"], s["tx"], s["ty"] = nd, tx, ty
    return True


def drop_copies(raw: dict | None) -> tuple[dict | None, int]:
    """A v2 or v3 level file without the copies of blocks drawn twice (the same moment, spot, colour
    and direction; the first stays). Returns (the new level JSON, or None when it has none; how many)."""
    if not raw:
        return None, 0
    from bsmap import _version_of
    ver = _version_of(raw)[:1]
    if ver == "3":
        key = lambda o: (round(float(o.get("b", 0)), 3), o.get("c", 0), o.get("x", 0), o.get("y", 0), o.get("d", 0))  # noqa: E731
        field, cube = "colorNotes", (lambda o: True)
    elif ver == "2":
        key = lambda o: (round(float(o.get("_time", 0)), 3), o.get("_type"), o.get("_lineIndex", 0),  # noqa: E731
                         o.get("_lineLayer", 0), o.get("_cutDirection", 0))
        field, cube = "_notes", (lambda o: o.get("_type") in (0, 1))
    else:
        return None, 0
    seen, keep = set(), []
    for o in raw.get(field, []):
        if cube(o):
            k = key(o)
            if k in seen:
                continue
            seen.add(k)
        keep.append(o)
    gone = len(raw.get(field, [])) - len(keep)
    if not gone:
        return None, 0
    out = json.loads(json.dumps(raw))
    out[field] = keep
    return out, gone


def _reparsed(song, lvl, raw: dict):
    """The level read again from `raw` (a changed copy of its file)."""
    from bsmap import Level, parse_beatmap
    ver, notes, bombs, walls, arcs, chains, _ = parse_beatmap(raw)
    cur = Level(lvl.difficulty, lvl.characteristic, lvl.filename, ver, lvl.njs, lvl.offset, notes, bombs, walls,
                arcs, chains, raw, lvl.bpm_changes)
    song.timeline(cur)
    return cur


def _view_of(lvl, bpm: float | None, njs_ev=None) -> dict | None:
    """A One Saber level's view as view.hidden_cubes and view.clear_view take it (njs; hj, the half jump in
    seconds; far, how far blocks appear; motion, how they move), None for other levels. The blocks move as
    check.py and the preview move them (view.level_motion): at the speed the level's NJS events set, `njs_ev`
    their times in seconds on the song's tempo map (preview.njs_events_s; v4_to_v3's copy of a v4.1 level has
    none), else as read from a v4.1 level file (until 1.9.1 always at the base NJS: a block an NJS dip hides,
    which check.py reports, was never moved)."""
    if not bpm or lvl.characteristic != "OneSaber":
        return None
    from bsmap import default_njs
    njs = lvl.njs if lvl.njs > 0.01 else default_njs(lvl.difficulty)
    hj, far = VW.jump(bpm, njs, lvl.offset)
    return {"njs": njs, "hj": hj, "far": far, "motion": VW.level_motion(lvl, bpm, njs_ev)}


def _hidden_in_view(notes, view) -> int:
    return len(VW.hidden_cubes(notes, **view)) if view else 0


def _arc_bombs(sliders: list, bombs) -> set:
    """(beat, x, y) of each bomb on an arc's path, as the preview marks it ("arcbomb")."""
    paths = [EL.arc_path(s, 60.0) for s in sliders]        # (in beats: 60 BPM = one beat a second)
    if not paths:
        return set()
    return {(round(b.b, 3), b.x, b.y) for b in bombs if EL.on_arc_path(paths, b.b, b.x, b.y, near=0.9, pad_s=0.1)}


def _fix_level_v2(lvl, bpm: float | None = None, torn: str = "full") -> tuple[dict | None, dict]:
    """A v2 level (a song whose other levels are v2 gets v2 levels): blocks and bombs share _notes;
    the format has no arcs or chains, so only the block passes and the bomb rule run."""
    raw = json.loads(json.dumps(lvl.raw))
    if raw.get("_sliders"):
        return None, {"skipped": "v2 file with arcs (not handled)"}
    entries = raw.get("_notes", [])
    cubes = [o for o in entries if o.get("_type") in (0, 1)]
    # (each block with its own entry, as in a v3 file: until 1.9.3 two blocks of one colour on one spot at one
    # moment, cut different ways, left the level "skipped" with nothing written)
    entry_of = _entries_of(lvl.notes, cubes) if len(cubes) == len(lvl.notes) else None
    if entry_of is None:
        return None, {"skipped": "blocks do not match the file"}
    keys = ("vision", "crossovers", "blocked", "doubles", "flow_breaks", "same_way_arcs", "bombs_in_reach", "clashes",
            "hidden_in_view", "bad_crosses", "torn_poses")
    view = _view_of(lvl, bpm)
    before = problems(lvl.notes, lvl.difficulty, lvl.njs, lvl.characteristic) + (0, len(EL.bombs_in_reach(lvl.notes, lvl.bombs)), len(_clashes(lvl.notes)),
                                                                                 _hidden_in_view(lvl.notes, view), _cross_count(lvl.notes, lvl), _torn_count(lvl))
    stats = {"before": dict(zip(keys, before))}
    if not any(before):
        return None, stats
    old = {id(n): (n.x, n.y, n.d) for n in lvl.notes}
    others = any(before[:-1])                               # (a level with only torn poses gets only pass 11)
    left = fix_notes(list(lvl.notes), lvl.difficulty, lvl.njs, lvl.characteristic, lvl.walls, lvl.generated) if others \
        else sorted(lvl.notes, key=lambda n: n.t)
    view_moves = VW.clear_view(left, lvl.difficulty, walls=lvl.walls, **view) if view else 0
    turned, sat_out = turn_torn(left, lvl.difficulty, lvl.njs, lvl.characteristic, [], [], lvl.walls,
                                sit=torn == "full") if torn != "off" else (0, 0)
    if not others and not turned and not sat_out:
        return None, {**stats, "after": stats["before"]}
    kept = {id(n) for n in left}
    reach = {(round(b.b, 3), b.x, b.y) for b, _ in EL.bombs_in_reach(left, lvl.bombs)}
    out = []
    for n in lvl.notes:
        if id(n) in kept:
            o = dict(entry_of[id(n)])
            o["_lineIndex"], o["_lineLayer"], o["_cutDirection"] = n.x, n.y, n.d
            out.append(o)
    out += [o for o in entries if o.get("_type") not in (0, 1)
            and not (o.get("_type") == 3 and (round(float(o.get("_time", 0)), 3), o.get("_lineIndex", 0), o.get("_lineLayer", 0)) in reach)]
    raw["_notes"] = sorted(out, key=lambda o: o.get("_time", 0))
    after = problems(left, lvl.difficulty, lvl.njs, lvl.characteristic) + (0, len(EL.bombs_in_reach(left, [b for b in lvl.bombs if (round(b.b, 3), b.x, b.y) not in reach])),
                                                                           len(_clashes(left)), _hidden_in_view(left, view),
                                                                           _cross_count(left, lvl), _torn_count(lvl, left))
    stats.update({"after": dict(zip(keys, after)),
                  "cubes_changed": sum(1 for n in left if (n.x, n.y, n.d) != old[id(n)]),
                  "cubes_removed": len(lvl.notes) - len(left), "bombs_removed": len(reach)})
    if turned or sat_out:
        stats.update({"torn_turned": turned, "torn_sat_out": sat_out})
    if view:
        stats["view_moves"] = view_moves
    if not (stats["cubes_changed"] or stats["cubes_removed"] or reach):    # (nothing changed: until 1.9.1 rewritten all the same)
        return None, stats
    return raw, stats


def _torn_count(lvl, notes=None) -> int:
    """Top-row two-hand poses cut opposite ways (pass 11), in a Standard level."""
    return len(torn_poses(lvl.notes if notes is None else notes)) if lvl.characteristic == "Standard" else 0


def fix_level(lvl, bpm: float | None = None, torn: str = "full", njs_ev=None) -> tuple[dict | None, dict]:
    """Fix one v2 or v3 level; returns (new level JSON or None if nothing changed, stats). `bpm`: the
    song's tempo, for a One Saber level's view (pass 10). `torn`: pass 11 in "full", "turn" (no block
    sat out) or "off". `njs_ev`: the NJS events of the v4.1 level `lvl` is the v3 copy of, in seconds
    (preview.njs_events_s), for the view: its blocks move at the speed they set."""
    if lvl.version.startswith("2"):
        return _fix_level_v2(lvl, bpm, torn)
    if not lvl.version.startswith("3"):
        return None, {"skipped": f"version {lvl.version} (v2 and v3 files only)"}
    raw = json.loads(json.dumps(lvl.raw))
    if "sliders" in raw:                                    # (files leave out every field that is 0; the passes read them all)
        raw["sliders"] = [{**{k: 0 for k in ARC_FIELDS}, **s} for s in raw["sliders"]]
    src = raw.get("colorNotes", [])
    if len(src) != len(lvl.notes):
        return None, {"skipped": "block count does not match the file"}
    entry_of = _entries_of(lvl.notes, src)                  # (each block with its own entry: the loader sorts the blocks)
    if entry_of is None:
        return None, {"skipped": "blocks do not match the file"}
    keys = ("vision", "crossovers", "blocked", "doubles", "flow_breaks", "same_way_arcs", "bombs_in_reach", "clashes",
            "bombs_on_arcs", "hidden_in_view", "bad_crosses", "torn_poses")
    view = _view_of(lvl, bpm, njs_ev)
    before = problems(lvl.notes, lvl.difficulty, lvl.njs, lvl.characteristic) + (len(EL.same_way_arcs(lvl.notes, raw.get("sliders", []))),
                                                                                 len(EL.bombs_in_reach(lvl.notes, lvl.bombs)), len(_clashes(lvl.notes)),
                                                                                 len(_arc_bombs(raw.get("sliders", []), lvl.bombs)),
                                                                                 _hidden_in_view(lvl.notes, view), _cross_count(lvl.notes, lvl), _torn_count(lvl))
    stats = {"before": dict(zip(keys, before))}
    if not any(before):
        return None, stats
    old = {id(n): (n.x, n.y, n.d) for n in lvl.notes}
    others = any(before[:-1])                               # (a level with only torn poses gets only pass 11)
    left = fix_notes(list(lvl.notes), lvl.difficulty, lvl.njs, lvl.characteristic, lvl.walls, lvl.generated) if others \
        else sorted(lvl.notes, key=lambda n: n.t)
    view_moves = VW.clear_view(left, lvl.difficulty, walls=lvl.walls, **view) if view else 0
    turned, sat_out = turn_torn(left, lvl.difficulty, lvl.njs, lvl.characteristic, raw.get("sliders", []),
                                raw.get("burstSliders", []), lvl.walls, sit=torn == "full") if torn != "off" else (0, 0)
    if not others and not turned and not sat_out:
        return None, {**stats, "after": stats["before"]}
    arcs_before = len(raw.get("sliders", []))
    own_dirs = {id(s): (s.get("d", 0), s.get("tc", 0)) for s in raw.get("sliders", [])}
    EL.turn_arc_heads(left, raw.get("sliders", []))         # (an arc's first block turned, or the one before it left out;
    arcs_removed = arcs_before - len(raw.get("sliders", []))  # an arc neither end of which can turn goes)
    for s in raw.get("sliders", []):                        # (its arcs turn below with their blocks, as every arc does)
        s["d"], s["tc"] = own_dirs[id(s)]
    kept = {id(n) for n in left}
    # a bomb where a hand reaches for its next block goes (the blocks, not the bombs, are the level)
    reach = {(round(b.b, 3), b.x, b.y) for b, _ in EL.bombs_in_reach(left, lvl.bombs)}
    raw["bombNotes"] = [o for o in raw.get("bombNotes", []) if (round(float(o.get("b", 0)), 3), o.get("x", 0), o.get("y", 0)) not in reach]
    bombs_left = [b for b in lvl.bombs if (round(b.b, 3), b.x, b.y) not in reach]
    # where each block was -> (how it was cut, where it is now and how it is cut; None: taken out). An arc's
    # or a chain's own direction is compared with how its block was cut, not with how it is cut now: an arc
    # a mapper gave its own direction keeps it where its block stayed as it was
    moved: dict = {}
    for n in lvl.notes:
        ox, oy, od = old[id(n)]
        moved[_key(n.b, n.c, ox, oy)] = (od, (n.x, n.y, n.d)) if id(n) in kept else None
    new_notes = []
    for n in lvl.notes:
        if id(n) not in kept:
            continue
        o = dict(entry_of[id(n)])
        o["x"], o["y"], o["d"] = n.x, n.y, n.d
        new_notes.append(o)
    raw["colorNotes"] = new_notes
    arcs_out, arcs_moved, arcs_dropped = [], 0, 0
    for s in raw.get("sliders", []):
        c = s.get("c", 0)
        h = moved.get(_key(s.get("b", 0), c, s.get("x", 0), s.get("y", 0)), "same")
        t = moved.get(_key(s.get("tb", 0), c, s.get("tx", 0), s.get("ty", 0)), "same")
        if h is None or t is None:
            arcs_dropped += 1
            continue
        changed = False
        for end, kx, ky, kd in ((h, "x", "y", "d"), (t, "tx", "ty", "tc")):
            if end == "same":
                continue
            od, (nx, ny, nd) = end
            want = (nx, ny, turned_like(s.get(kd, 0), od, nd))
            if want != (s.get(kx, 0), s.get(ky, 0), s.get(kd, 0)):
                s[kx], s[ky], s[kd] = want
                changed = True
        arcs_moved += changed
        arcs_out.append(s)
    raw["sliders"] = arcs_out
    chains_out, chains_moved, chains_dropped = [], 0, 0
    for s in raw.get("burstSliders", []):
        h = moved.get(_key(s.get("b", 0), s.get("c", 0), s.get("x", 0), s.get("y", 0)), "same")
        if h is None:
            chains_dropped += 1
            continue
        if h != "same":
            od, (nx, ny, nd) = h
            changed = False
            if (nx, ny) != (s.get("x", 0), s.get("y", 0)):
                dx, dy = nx - s.get("x", 0), ny - s.get("y", 0)
                s["x"], s["y"] = nx, ny
                s["tx"] = min(3, max(0, s.get("tx", 0) + dx))
                s["ty"] = min(2, max(0, s.get("ty", 0) + dy))
                changed = True
            if nd == 8 and od != 8:                         # (its head became a dot: a chain needs an arrow)
                chains_dropped += 1
                continue
            if nd != od and od != 8:                        # (its head turned: its links go the way it now cuts)
                if not _chain_turned(s, od, nd):
                    chains_dropped += 1                     # (the turned chain would leave the grid: it goes, its head stays)
                    continue
                changed = True
            chains_moved += changed
        chains_out.append(s)
    raw["burstSliders"] = chains_out
    # a bomb on an arc's path, the arcs as the passes left them, goes (the arc and its blocks stay)
    on_arcs = _arc_bombs(raw["sliders"], bombs_left)
    raw["bombNotes"] = [o for o in raw.get("bombNotes", []) if (round(float(o.get("b", 0)), 3), o.get("x", 0), o.get("y", 0)) not in on_arcs]
    bombs_left = [b for b in bombs_left if (round(b.b, 3), b.x, b.y) not in on_arcs]
    after = problems(left, lvl.difficulty, lvl.njs, lvl.characteristic) + (len(EL.same_way_arcs(left, raw.get("sliders", []))),
                                                                            len(EL.bombs_in_reach(left, bombs_left)), len(_clashes(left)),
                                                                            len(_arc_bombs(raw["sliders"], bombs_left)), _hidden_in_view(left, view),
                                                                            _cross_count(left, lvl), _torn_count(lvl, left))
    changed = sum(1 for n in left if (n.x, n.y, n.d) != old[id(n)])
    stats.update({"after": dict(zip(keys, after)),
                  "cubes_changed": changed, "cubes_removed": len(lvl.notes) - len(left),
                  "arc_ends_moved": arcs_moved, "arcs_removed": arcs_dropped + arcs_removed,
                  "chains_moved": chains_moved, "chains_removed": chains_dropped, "bombs_removed": len(reach),
                  "bombs_on_arcs_removed": len(on_arcs)})
    if turned or sat_out:
        stats.update({"torn_turned": turned, "torn_sat_out": sat_out})
    if view:
        stats["view_moves"] = view_moves
    # (until 1.9.1 a level whose problems no pass could mend came back as changed: rewritten and recorded on
    # every run with nothing in it changed, its "last" change stamped again)
    if not (changed or len(left) < len(lvl.notes) or arcs_moved or arcs_dropped or arcs_removed or chains_moved
            or chains_dropped or reach or on_arcs):
        return None, stats
    return raw, stats


def fix_bomb_paths(song, lvl, data: dict | None, onset=None, duration: float | None = None,
                   lights: list | None = None) -> tuple[dict | None, dict]:
    """Pass 8 on the level as the passes above left it (`data`, None: the file as it is): each bomb the
    sabers swing within sabers.BLADE_CLEAR of moves to the nearest cell at the same moment a new build
    could put it in and no other bomb holds (elements.clear_bomb_paths), or goes. `lights`: the level's
    light events as the game shows them (preview.light_events), for a level worked on as v3 data whose
    lights are not in it (a v4 level: its song's lightshow file); the saber model weighs each swing by
    them, as check.py and the preview do. Returns (the new level JSON, or `data` when no bomb changed;
    stats)."""
    import copy
    import sabers as SB
    from bsmap import Level, _version_of, parse_beatmap
    raw = data if data is not None else lvl.raw
    if not raw or _version_of(raw)[:1] not in ("2", "3"):
        return data, {}
    ver, notes, bombs, walls, arcs, chains, _ = parse_beatmap(raw)
    if not bombs or not notes:
        return data, {}
    cur = Level(lvl.difficulty, lvl.characteristic, lvl.filename, ver, lvl.njs, lvl.offset, notes, bombs, walls,
                arcs, chains, raw, lvl.bpm_changes)
    song.timeline(cur)
    sliders = [{**{k: 0 for k in ARC_FIELDS}, **s} for s in raw.get("sliders", [])] if ver.startswith("3") else []   # (zero fields left out)
    moved = EL.clear_bomb_paths(cur.notes, cur.bombs, song.bpm, lvl.difficulty, sliders,
                                SB.level_blades(song, cur, onset, duration, lights), cur.walls)
    change = {(round(b.b, 3), b.x, b.y): new for b, new in moved if new is not b}
    stats = {"bombs_on_blades": len(change), "bombs_moved": sum(1 for v in change.values() if v is not None),
             "bombs_removed_from_blades": sum(1 for v in change.values() if v is None)}
    if not change:
        return data, stats
    out = copy.deepcopy(raw)
    if ver.startswith("3"):
        kept = []
        for o in out.get("bombNotes", []):
            k = (round(float(o.get("b", 0)), 3), o.get("x", 0), o.get("y", 0))
            if k not in change:
                kept.append(o)
            elif change[k] is not None:
                kept.append({**o, "x": change[k].x, "y": change[k].y})
        out["bombNotes"] = kept
    else:
        kept = []
        for o in out.get("_notes", []):
            k = (round(float(o.get("_time", 0)), 3), o.get("_lineIndex", 0), o.get("_lineLayer", 0))
            if o.get("_type") != 3 or k not in change:
                kept.append(o)
            elif change[k] is not None:
                kept.append({**o, "_lineIndex": change[k].x, "_lineLayer": change[k].y})
        out["_notes"] = kept
    return out, stats


_CHECK_STATS: dict = {}
THIN_LOSS = 0.02                  # a level already below its difficulty's usual density loses at most this share of it
_DENSITY = {"sps": "swings per second", "peak_sps_4s": "busiest 4 s (swings/s)"}


def _check_level(song, lvl) -> dict:
    """check.py's report on a level, read without the audio (its rating needs none)."""
    import check
    if not _CHECK_STATS:
        _CHECK_STATS.update(json.loads(check.STATS_PATH.read_text(encoding="utf-8")))
    return check.check_level(song, lvl, _CHECK_STATS, None)


def _rating(r: dict) -> float | None:
    """A level's rating as check.py's ladder takes it (levels with fewer than 2 blocks left out)."""
    import difficulty
    return difficulty.score(r["metrics"]) if r["notes"] >= 2 else None


def _check_messages(song, lvl) -> tuple[dict, dict, float | None]:
    """What check.py reports for a level, read without the audio: ({the message with its numbers left
    out: the message}, {density measure: (its value, the difficulty's usual lowest: p10)}, its rating)."""
    import re
    r = _check_level(song, lvl)
    st = _CHECK_STATS["difficulty"].get(lvl.difficulty, {})
    density = {k: (r["metrics"][k], st[k]["p10"]) for k in _DENSITY if r["metrics"].get(k) is not None and k in st}
    said = r["problems"] + [w for w in r["warnings"] if w != r.get("feel_note")] + r.get("feel", [])   # (each measure on its own)
    return {re.sub(r"[0-9]+(?:\.[0-9]+)?", "#", m): m for m in said}, density, _rating(r)


def _ladder_step(gap: float | None) -> str | None:
    """check.py's ladder note on two neighbouring levels the higher of which is rated `gap` above the other."""
    from ladder import MIN_STEP
    return None if gap is None or gap >= MIN_STEP else "out of order" if gap < 0 else "about the same level"


def _ladder_news(song, lvl, r0: float | None, r1: float | None, ratings: dict) -> list[str]:
    """check.py's ladder notes (each mode's levels a step apart, as rated) that the level's rating going
    from r0 to r1 would bring with the nearest level below or above it in its mode. `ratings`: (mode,
    difficulty) -> each level's rating as it is now, or the level as this run changed it (rated here when
    needed), filled in from the song's levels where missing."""
    from bsmap import Level
    if r0 is None or r1 is None:
        return []
    rank = lambda lv: DIFF_RANK.get(lv.difficulty, 0)  # noqa: E731
    same = [lv for lv in song.levels if lv.characteristic == lvl.characteristic and rank(lv) != rank(lvl) and len(lv.notes) >= 2]
    out = []
    for other, up in ((max((lv for lv in same if rank(lv) < rank(lvl)), key=rank, default=None), True),
                      (min((lv for lv in same if rank(lv) > rank(lvl)), key=rank, default=None), False)):
        if other is None:
            continue
        key = (other.characteristic, other.difficulty)
        ro = ratings.get(key, other)
        if isinstance(ro, Level):
            ro = ratings[key] = _rating(_check_level(song, ro))
        if ro is None:
            continue
        note = _ladder_step(r1 - ro if up else ro - r1)
        if note and note != _ladder_step(r0 - ro if up else ro - r0):
            (lo, rlo), (hi, rhi) = ((other.difficulty, ro), (lvl.difficulty, r1)) if up else ((lvl.difficulty, r1), (other.difficulty, ro))
            out.append(f"{lo} ({rlo:.2f}) and {hi} ({rhi:.2f}) are {note}: ladder.py evens the ladder")
    return out


def fix_level_checked(song, lvl, bpm: float | None = None, ratings: dict | None = None,
                      njs_ev=None) -> tuple[dict | None, dict]:
    """fix_level, keeping pass 11's changes only where check.py then reports nothing it did not before
    (a density below the difficulty's usual range, from the blocks sat out, say; or, with the level's new
    rating, two neighbours in the song's ladder about the same level) and a density already below that
    range loses no more than THIN_LOSS of it: else the level is fixed again with no block sat out, and if
    that reports something new too, without pass 11 (the report's torn_check: what check.py would have
    reported). `ratings`: (mode, difficulty) -> the rating of each of the song's levels as it is now
    (pass the same dict for all of a song's levels: this level's goes in it, or the level as changed, to be
    rated when a later level's ladder check needs it). `lvl` is left as it is (each try works on a fresh
    copy). `njs_ev`: as fix_level takes it."""
    if not _torn_count(lvl):
        # (on a fresh copy too: until 1.9.1 the passes moved and turned the song's own blocks here, and a later
        # level's ladder check rated this one as the passes had left them, the blocks they took out still in it)
        data, stats = fix_level(_reparsed(song, lvl, lvl.raw), bpm, njs_ev=njs_ev)
        if ratings is not None:
            ratings[(lvl.characteristic, lvl.difficulty)] = lvl if data is None else _reparsed(song, lvl, data)
        return data, stats
    ratings = {} if ratings is None else ratings
    before, dens0, r0 = _check_messages(song, lvl)
    data, stats, why, r_new = None, {}, [], None
    for torn in ("full", "turn", "off"):
        data, stats = fix_level(_reparsed(song, lvl, lvl.raw), bpm, torn, njs_ev)
        if torn == "off" or data is None or not (stats.get("torn_turned") or stats.get("torn_sat_out")):
            break
        after, dens1, r1 = _check_messages(song, _reparsed(song, lvl, data))
        new = [m for k, m in after.items() if k not in before]
        new += [f"{_DENSITY[k]} {dens1[k][0]:.2f} from {v:.2f}, already below the usual {lvl.difficulty} range "
                f"({p10:.2f}): more than {THIN_LOSS:.0%} less" for k, (v, p10) in dens0.items()
                if v < p10 and k in dens1 and dens1[k][0] < v * (1 - THIN_LOSS)]
        new += _ladder_news(song, lvl, r0, r1, ratings)
        if not new:
            r_new = r1
            break
        why.append(f"{'with' if torn == 'full' else 'without'} blocks sat out: {new[0]}")
    if why:
        stats["torn_check"] = why
    if r_new is None:                                       # (no pass 11 kept: the level as it is, or as the other passes left it)
        r_new = r0 if data is None else _check_messages(song, _reparsed(song, lvl, data))[2]
    ratings[(lvl.characteristic, lvl.difficulty)] = r_new
    return data, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--levels", help="comma list of difficulties (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back the level files from before fix_cubes (not over a "
                    "change made after it: see --force)")
    ap.add_argument("--force", action="store_true",
                    help="with --undo: put the files back also over a change made after this tool's (by another "
                         "tool, or by hand in an editor): that change is lost")
    ap.add_argument("--strict", action="store_true",
                    help="every level, mappers' and official ones too (default: only the levels this plugin made; in "
                         "the others only blocks drawn twice)")
    args = ap.parse_args(argv)
    if args.force and not args.undo:
        sys.exit("--force goes with --undo only.")
    import bsmap
    bsmap.STRICT_ALL = bool(args.strict)                # (each run its own: never left on for a later one)
    want = set(args.levels.split(",")) if args.levels else None
    for folder in map(Path, args.songs):
        if args.undo:
            # (the level's own file: "Expert" must not also undo ExpertPlus)
            files = {l.filename for l in load_song(folder).levels if l.difficulty in want} if want else None
            for line in restore.undo_edits(folder, "fix_cubes", files, force=args.force):
                print(line)
            continue
        song = load_song(folder)
        hear = {}                                            # (the song's onset curve, read once when a level has bombs)
        ratings: dict = {}                                   # (each level's rating as it now is: pass 11 keeps the ladder)
        for lvl in song.levels:
            if want and lvl.difficulty not in want:
                continue
            v4_file = lvl.raw if lvl.version.startswith("4") else None
            lights = njs_ev = None
            if v4_file is not None:                         # (a v4 file: worked on as v3 data, written back as v4)
                if lvl.bombs:                               # (its lights are in the song's lightshow file, not in the v3 copy)
                    import preview as PV
                    lights = PV.light_events(song, lvl)
                if lvl.characteristic == "OneSaber":        # (its NJS events, for the view: nor are they)
                    import preview as PV
                    njs_ev = PV.njs_events_s(song, lvl)
                lvl = _reparsed(song, lvl, v4_to_v3(v4_file))
            copied, twice = drop_copies(lvl.raw)            # (a block drawn twice: a file error, in any level)
            if not lvl.strict:                              # (a mapper's level: only with --strict)
                if copied is None:
                    continue
                stats = {"copies_removed": twice}
                print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {json.dumps(stats)}")
                if not args.dry_run:
                    restore.record_edit(folder, lvl.filename, "fix_cubes", SUFFIX, stats, song.info_path.name)
                    out = v3_to_v4(copied, v4_file) if v4_file is not None else copied
                    (folder / lvl.filename).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                    restore.record_left(folder, lvl.filename, "fix_cubes")   # (the file as left: --undo sees a later hand edit)
                continue
            if copied is not None:
                lvl = _reparsed(song, lvl, copied)
            data, stats = fix_level_checked(song, lvl, song.bpm, ratings, njs_ev)
            if copied is not None:
                stats["copies_removed"] = twice
                if data is None:
                    data = copied
            if lvl.bombs:
                if not hear:
                    import sabers as SB
                    hear.update(onset=SB.song_onset(song), duration=SB.song_duration(song))
                data, bstats = fix_bomb_paths(song, lvl, data, hear["onset"], hear["duration"], lights)
                stats.update(bstats)
            print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {json.dumps(stats)}")
            if data is None or args.dry_run:
                continue
            restore.record_edit(folder, lvl.filename, "fix_cubes", SUFFIX, stats, song.info_path.name)
            if v4_file is not None:
                data = v3_to_v4(data, v4_file)
            (folder / lvl.filename).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            restore.record_left(folder, lvl.filename, "fix_cubes")       # (the file as left: --undo sees a later hand edit)


if __name__ == "__main__":
    sys.exit(main())
