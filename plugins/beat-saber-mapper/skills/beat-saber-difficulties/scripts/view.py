"""What the player sees of the cubes flying in: the preview page's own camera and grid
(preview_page.html, preview_gl.js: lanes 0.6 m apart, rows at 0.8 / 1.35 / 1.9 m, cubes 0.44 m, the
eye 1.7 m high and 2.3 m behind the cutting plane, pitched 0.11 rad down; a cube appears half a jump
away, grows in over the first 12% of its way and rises from 0.35 m into its row over the first 35%).
A cube is hidden while its centre (its arrow) lies inside the face of a nearer cube not yet cut.

Used for One Saber levels (one_saber.py, check.py, the preview, fix_cubes.py). With one saber every
cube comes down the same few lanes, and the eye looks down them: a middle-row cube hides a bottom-row
cube coming 0.3-0.5 s after it in its lane, and a cube on a spot hides the next one there for a while
even past the vision window (placement.vision_blocks). Human One Saber levels have 2 cubes in 7,690
hidden for half their time on screen or more, leaving out quick chops on one bottom-row spot (the
second cube right behind the first, as mappers use them; 7 more)."""
from __future__ import annotations

import bisect
import math
from collections import Counter

LANE_W, ROW_H, ROW0, HALF = 0.6, 0.55, 0.8, 0.22      # (m) lanes, rows, the bottom row's height, half a cube
CAM_Y, CAM_Z, PITCH, FLOOR_Y = 1.7, -2.3, 0.11, 0.35  # the eye's height, how far behind, its pitch; cubes rise from FLOOR_Y
_CP, _SP = math.cos(PITCH), math.sin(PITCH)
STEPS = 24            # moments looked at over a cube's time on screen
CUT_LEAD_S = 0.1      # (its last 0.1 s is left out: the saber is on it)
HIDDEN_SHARE = 0.5    # a cube behind a nearer one this share of its time on screen or more is hidden
CLEAR_SHARE = 0.25    # a cube moved to be seen is hidden less than this
NEAR_BEFORE_S, NEAR_AFTER_S = 1.0, 1.5   # a move must hide no cube this close before / after it more than before


def jump(bpm: float, njs: float, offset: float) -> tuple[float, float]:
    """(half jump in seconds: how long a cube is on screen; how far away it appears, m) for a level."""
    from bsmap import half_jump_beats
    hj = half_jump_beats(bpm, njs, offset) * 60.0 / bpm
    return hj, hj * njs


def _rise(z: float, far: float) -> float:
    q = max(0.0, min(1.0, (far - z) / (far * 0.35 + 0.01)))
    return 1 - (1 - q) ** 3


def _proj(n, t: float, njs: float, far: float):
    """Where cube n shows at moment t: (screen x, screen y, half its size on screen, its distance),
    or None while it is not on screen."""
    z = (n.t - t) * njs
    if z <= 0 or z > far:
        return None
    X = (n.x - 1.5) * LANE_W
    Y = FLOOR_Y + (ROW0 + n.y * ROW_H - FLOOR_Y) * _rise(z, far)
    ry, rz = Y - CAM_Y, z - CAM_Z
    zc = -ry * _SP + rz * _CP
    yc = ry * _CP + rz * _SP
    grow = max(0.05, min(1.0, (far - z) / (far * 0.12 + 0.01)))
    return X / zc, -yc / zc, HALF * grow / zc, z


class Sight:
    """The cubes of one level as the player sees them (sorted by time; keep `ns` and `times` in step
    after moving a cube: they hold the cubes themselves, so a move is seen at once)."""

    def __init__(self, notes, njs: float, hj: float, far: float):
        self.ns = sorted(notes, key=lambda n: n.t)
        self.times = [n.t for n in self.ns]
        self.njs, self.hj, self.far = njs, hj, far

    def hiders(self, m) -> list:
        """At each of STEPS moments of m's time on screen, the nearer cube hiding its arrow (or None)."""
        t0, t1 = m.t - self.hj, m.t - CUT_LEAD_S
        if t1 <= t0:
            return []
        out = []
        j = bisect.bisect_left(self.times, m.t)
        for k in range(STEPS):
            t = t0 + (t1 - t0) * (k + 0.5) / STEPS
            pm = _proj(m, t, self.njs, self.far)
            hit = None
            if pm is not None:
                for o in self.ns[bisect.bisect_right(self.times, t):j]:     # (still coming, before m)
                    if o is m:
                        continue
                    po = _proj(o, t, self.njs, self.far)
                    if po is not None and po[3] < pm[3] and abs(pm[0] - po[0]) < po[2] and abs(pm[1] - po[1]) < po[2]:
                        hit = o
                        break
            out.append(hit)
        return out

    def share(self, m) -> float:
        """The share of m's time on screen its arrow is hidden behind a nearer cube."""
        h = self.hiders(m)
        return sum(o is not None for o in h) / STEPS if h else 0.0

    def front(self, m):
        """The nearer cube that hides m the longest (None: none does)."""
        c = Counter(id(o) for o in self.hiders(m) if o is not None)
        if not c:
            return None
        i = c.most_common(1)[0][0]
        return next(o for o in self.ns if id(o) == i)


def hidden_cubes(notes, njs: float, hj: float, far: float, limit: float = HIDDEN_SHARE) -> list:
    """(cube, share, the cube in front) for each cube hidden behind a nearer one for `limit` of its
    time on screen or more, in time order. Not a cube cut by the same swing as the one in front
    (metrics.swings: a stack, a burst), nor the second of two quick cubes on one bottom-row spot (a
    chop on one spot, as mappers use them)."""
    from metrics import swings
    sight = Sight(notes, njs, hj, far)
    swing_of = {id(n): i for i, sw in enumerate(swings(sight.ns)) for n in sw}
    out = []
    for m in sight.ns:
        share = sight.share(m)
        if share < limit:
            continue
        o = sight.front(m)
        if o is None or swing_of[id(o)] == swing_of[id(m)]:
            continue
        if o.c == m.c and (o.x, o.y) == (m.x, m.y) and m.y == 0:
            continue
        out.append((m, share, o))
    return out


def level_hidden(lvl, bpm: float, limit: float = HIDDEN_SHARE) -> list:
    """hidden_cubes() for a level whose cubes are timed (song.timeline), at the song's tempo."""
    from bsmap import default_njs
    njs = lvl.njs if lvl.njs > 0.01 else default_njs(lvl.difficulty)
    hj, far = jump(bpm, njs, lvl.offset)
    return hidden_cubes(lvl.notes, njs, hj, far, limit)


def clear_view(notes, diff: str, njs: float, hj: float, far: float, mode: str = "OneSaber", walls=()) -> int:
    """Each cube hidden_cubes() lists moves to another lane of its row where it shows (hidden less
    than CLEAR_SHARE), the nearest lane first; where none does, the cube in front of it moves so. A
    move counts only where no other cube is on that spot within the level's vision window, no swing
    then enters through another cube (bsmap.blocked_entry), there is no new vision block, and no cube
    from NEAR_BEFORE_S before to NEAR_AFTER_S after it is hidden more than before (or than
    CLEAR_SHARE), and, with the level's `walls`, the cube is in no wall, hidden behind none, kept out
    of reach by none and has none on the side its swing comes from. Cubes of a stack (two or more of
    one hand at one moment) stay. Directions never change. Returns how many cubes moved."""
    import placement as PL
    from bsmap import blocked_entry, mode_entry_window
    vw = PL.VISION_S.get(diff, 0.3)
    win = mode_entry_window(mode, njs)
    moved = 0
    for m, _, o in hidden_cubes(notes, njs, hj, far):
        sight = Sight(notes, njs, hj, far)
        if sight.share(m) < HIDDEN_SHARE:
            continue                                        # (an earlier move freed it)
        for c in (m, o):
            if any(p is not c and p.c == c.c and abs(p.t - c.t) <= 0.02 for p in notes):
                continue                                    # (a stack: one swing cuts it, it moves whole or not at all)
            if _move_lane(notes, sight, c, m, vw, win, PL, blocked_entry, walls):
                moved += 1
                break
    return moved


def _walls_ok(c, walls) -> bool:
    """Cube c, where it is now, is in no wall, hidden behind none, kept out of reach by none, and has
    none on the side its swing comes from (what check.py and the preview mark)."""
    if not walls:
        return True
    import elements as EL
    from bsmap import wall_covers, wall_hides, wall_keeps_out
    for w in walls:
        if (w.t - 0.02 <= c.t <= w.t_end and w.d > 0 and wall_covers(w, c.x, c.y)) or wall_hides(w, c) or wall_keeps_out(w, c):
            return False
    return not EL.wall_entry_blocks([c], walls)


def _move_lane(notes, sight, c, m, vw, win, PL, blocked_entry, walls=()) -> bool:
    """Move cube c to the nearest other lane of its row where m shows and nothing gets worse."""
    near = [p for p in sight.ns if c.t - NEAR_BEFORE_S - 1.0 <= p.t <= c.t + NEAR_AFTER_S + 1.0]
    judged = [p for p in near if c.t - NEAR_BEFORE_S <= p.t <= c.t + NEAR_AFTER_S and p is not m]
    before = {id(p): sight.share(p) for p in judged}
    blocked0 = len(blocked_entry(near, win))
    vision0 = len(PL.vision_blocks(near, vw))
    home = c.x
    for x in sorted((x for x in range(4) if x != home), key=lambda x: (abs(x - home), x)):
        if any(p is not c and abs(p.t - c.t) <= vw and (p.x, p.y) == (x, c.y) for p in near):
            continue
        c.x = x
        if _walls_ok(c, walls) and sight.share(m) < CLEAR_SHARE and (c is m or sight.share(c) < CLEAR_SHARE) \
                and len(blocked_entry(near, win)) <= blocked0 and len(PL.vision_blocks(near, vw)) <= vision0 \
                and all(sight.share(p) <= max(before[id(p)], CLEAR_SHARE) for p in judged):
            return True
        c.x = home
    return False
