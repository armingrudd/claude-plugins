"""What the player sees of the blocks flying in: the preview page's own camera and grid
(preview_page.html, preview_gl.js: lanes 0.6 m apart, rows at 0.8 / 1.35 / 1.9 m, blocks 0.44 m, the
eye 1.7 m high and 2.3 m behind the cutting plane, pitched 0.11 rad down; a block appears half a jump
away, grows in over the first 12% of its way and rises from 0.35 m into its row over the first 35%),
moving as the page moves them (Motion: at the level's NJS, or at the speed its NJS events set).
A block is hidden while its centre (its arrow) lies inside the face of a nearer block not yet cut.

Used for One Saber levels (one_saber.py, check.py, the preview, fix_cubes.py). With one saber every
block comes down the same few lanes, and the eye looks down them: a middle-row block hides a bottom-row
block coming 0.3-0.5 s after it in its lane, and a block on a spot hides the next one there for a while
even past the vision window (placement.vision_blocks). Human One Saber levels have 2 blocks in 7,690
hidden for half their time on screen or more, leaving out quick chops on one bottom-row spot (the
second block right behind the first, as mappers use them; 7 more)."""
from __future__ import annotations

import bisect
import math
from collections import Counter

LANE_W, ROW_H, ROW0, HALF = 0.6, 0.55, 0.8, 0.22      # (m) lanes, rows, the bottom row's height, half a block
CAM_Y, CAM_Z, PITCH, FLOOR_Y = 1.7, -2.3, 0.11, 0.35  # the eye's height, how far behind, its pitch; blocks rise from FLOOR_Y
_CP, _SP = math.cos(PITCH), math.sin(PITCH)
STEPS = 24            # moments looked at over a block's time on screen
CUT_LEAD_S = 0.1      # (its last 0.1 s is left out: the saber is on it)
HIDDEN_SHARE = 0.5    # a block behind a nearer one this share of its time on screen or more is hidden
CLEAR_SHARE = 0.25    # a block moved to be seen is hidden less than this
NEAR_BEFORE_S, NEAR_AFTER_S = 1.0, 1.5   # a move must hide no block this close before / after it more than before


def jump(bpm: float, njs: float, offset: float) -> tuple[float, float]:
    """(half jump in seconds: how long a block is on screen; how far away it appears, m) for a level."""
    from bsmap import half_jump_beats
    hj = half_jump_beats(bpm, njs, offset) * 60.0 / bpm
    return hj, hj * njs


def _rise(z: float, far: float) -> float:
    q = max(0.0, min(1.0, (far - z) / (far * 0.35 + 0.01)))
    return 1 - (1 - q) ** 3


MOTION_DT = 0.01      # (s) the page's step for the way blocks travel with NJS events (levelMotion)


class Motion:
    """How the page moves a level's blocks (preview_page.html, levelMotion): at its base NJS, or with
    NJS events (level files v4.1: (seconds, p, e, d), njs_events.py) at the speed they set, eased between
    them and never under 0.5 m/s. z(tc, t): how far a block cut at tc is at moment t; far(t): where
    blocks come into view (a lower speed keeps the base distance, a higher one the time to react).
    (Until 1.9.1 view.py moved every block at the base NJS, though the page slows them in an NJS dip.)"""

    def __init__(self, njs: float, far: float, events_s=(), last: float = 0.0):
        import njs_events as NE
        self.njs, self.far0 = njs, far
        self.pieces = NE.curve([tuple(e) for e in events_s]) if events_s else []
        self._off = lambda t: NE.offset_at(self.pieces, t)
        self.P: list[float] = []
        if not self.pieces:
            return
        n = int(math.ceil((last + 30.0) / MOTION_DT)) + 2
        P, j = [0.0] * n, 0
        for k in range(1, n):                       # (the page's sums: the speed at each step's middle)
            t = (k - 0.5) * MOTION_DT
            while j < len(self.pieces) - 1 and t >= self.pieces[j][1]:
                j += 1
            t0, t1, d0, d1, e = self.pieces[j]
            off = d1 if t1 <= t0 else d0 if d0 == d1 else d0 + (d1 - d0) * NE.ease(e, (t - t0) / (t1 - t0))
            P[k] = P[k - 1] + max(0.5, njs + off) * MOTION_DT
        self.P = P

    def pos(self, t: float) -> float:
        """The way travelled from the start to moment t (m)."""
        P, n = self.P, len(self.P)
        if not P or t <= 0:
            return t * self.njs
        x = t / MOTION_DT
        k = int(math.floor(x))
        return P[n - 1] + (t - (n - 1) * MOTION_DT) * self.njs if k >= n - 1 else P[k] + (P[k + 1] - P[k]) * (x - k)

    def z(self, tc: float, t: float) -> float:
        return self.pos(tc) - self.pos(t) if self.P else (tc - t) * self.njs

    def far(self, t: float) -> float:
        if not self.P:
            return self.far0
        return self.far0 * max(1.0, max(0.5, self.njs + self._off(t)) / self.njs)

    def appears(self, tc: float, hj: float) -> float:
        """The moment a block cut at tc comes into view (hj before it at the base speed)."""
        if not self.P:
            return tc - hj
        lo, hi = tc - hj, tc
        while self.z(tc, lo) <= self.far(lo):      # (slower: on screen longer)
            lo -= hj
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if self.z(tc, mid) <= self.far(mid) else (mid, hi)
        return hi


def _proj(n, t: float, njs: float, far: float, z: float | None = None):
    """Where block n shows at moment t: (screen x, screen y, half its size on screen, its distance),
    or None while it is not on screen. `z`: its distance then (Motion.z), by default at the base speed
    `njs`; `far`: where blocks come into view then."""
    z = (n.t - t) * njs if z is None else z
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
    """The blocks of one level as the player sees them (sorted by time; keep `ns` and `times` in step
    after moving a block: they hold the blocks themselves, so a move is seen at once). `motion`: how
    they move (Motion, with the level's NJS events); None: at the base NJS."""

    def __init__(self, notes, njs: float, hj: float, far: float, motion: Motion | None = None):
        self.ns = sorted(notes, key=lambda n: n.t)
        self.times = [n.t for n in self.ns]
        self.njs, self.hj, self.far = njs, hj, far
        self.motion = motion if motion is not None and motion.P else None

    def hiders(self, m) -> list:
        """At each of STEPS moments of m's time on screen, the nearer block hiding its arrow (or None)."""
        mo = self.motion
        t0, t1 = (m.t - self.hj) if mo is None else mo.appears(m.t, self.hj), m.t - CUT_LEAD_S
        if t1 <= t0:
            return []
        out = []
        j = bisect.bisect_left(self.times, m.t)
        for k in range(STEPS):
            t = t0 + (t1 - t0) * (k + 0.5) / STEPS
            far = self.far if mo is None else mo.far(t)
            pm = _proj(m, t, self.njs, far, None if mo is None else mo.z(m.t, t))
            hit = None
            if pm is not None:
                for o in self.ns[bisect.bisect_right(self.times, t):j]:     # (still coming, before m)
                    if o is m:
                        continue
                    po = _proj(o, t, self.njs, far, None if mo is None else mo.z(o.t, t))
                    if po is not None and po[3] < pm[3] and abs(pm[0] - po[0]) < po[2] and abs(pm[1] - po[1]) < po[2]:
                        hit = o
                        break
            out.append(hit)
        return out

    def share(self, m) -> float:
        """The share of m's time on screen its arrow is hidden behind a nearer block."""
        h = self.hiders(m)
        return sum(o is not None for o in h) / STEPS if h else 0.0

    def front(self, m):
        """The nearer block that hides m the longest (None: none does)."""
        c = Counter(id(o) for o in self.hiders(m) if o is not None)
        if not c:
            return None
        i = c.most_common(1)[0][0]
        return next(o for o in self.ns if id(o) == i)


def hidden_cubes(notes, njs: float, hj: float, far: float, limit: float = HIDDEN_SHARE, motion: Motion | None = None) -> list:
    """(block, share, the block in front) for each block hidden behind a nearer one for `limit` of its
    time on screen or more, in time order. Not a block cut by the same swing as the one in front
    (metrics.swings: a stack, a burst), nor the second of two quick blocks on one bottom-row spot (a
    chop on one spot, as mappers use them). `motion`: how the blocks move (Motion; None: at `njs`)."""
    from metrics import swings
    sight = Sight(notes, njs, hj, far, motion)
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


def level_motion(lvl, bpm: float, njs_ev=None) -> Motion | None:
    """How the page moves a timed level's blocks (Motion), when it has NJS events (v4.1): `njs_ev`, their
    times in seconds ((t, p, e, d), as preview.njs_events_s gives them with the song's tempo); None: read
    from the level file, timed on the level's own blocks (preview.level_clock). None without events."""
    from bsmap import default_njs
    if njs_ev is None:
        if not lvl.raw or not str(lvl.version).startswith("4"):
            return None
        import njs_events as NE
        from preview import level_clock
        sec = level_clock(lvl, bpm)
        njs_ev = [(sec(b), p, e, d) for b, p, e, d in NE.read(lvl.raw)]
    if not njs_ev or not lvl.notes:
        return None
    njs = lvl.njs if lvl.njs > 0.01 else default_njs(lvl.difficulty)
    return Motion(njs, jump(bpm, njs, lvl.offset)[1], njs_ev, max(n.t for n in lvl.notes))


def level_hidden(lvl, bpm: float, limit: float = HIDDEN_SHARE, njs_ev=None) -> list:
    """hidden_cubes() for a level whose blocks are timed (song.timeline), at the song's tempo, its blocks
    moving as the page moves them (level_motion: with its NJS events; until 1.9.1 always at the base NJS)."""
    from bsmap import default_njs
    njs = lvl.njs if lvl.njs > 0.01 else default_njs(lvl.difficulty)
    hj, far = jump(bpm, njs, lvl.offset)
    return hidden_cubes(lvl.notes, njs, hj, far, limit, level_motion(lvl, bpm, njs_ev))


def clear_view(notes, diff: str, njs: float, hj: float, far: float, mode: str = "OneSaber", walls=(),
               motion: Motion | None = None) -> int:
    """Each block hidden_cubes() lists, or the block in front of it, moves to where the hidden one shows
    (hidden less than CLEAR_SHARE, or only behind the block before it on its own bottom-row spot: a chop,
    which hidden_cubes leaves): another lane of its row, or a spot of another row (ROW_REACH rows at most;
    Easy and Normal keep to the two bottom rows). Of those, the move that adds least to the hand's travel
    from its block before to its block after first (a chop on one spot stays whole), then the shortest,
    one in its own row before one in another, the hidden block before the one in front. A
    move counts only where no other block is on that spot within the level's vision window, no swing
    then enters through another block (bsmap.blocked_entry), there is no new vision block, and no block
    from NEAR_BEFORE_S before to NEAR_AFTER_S after it is hidden more than before (or than
    CLEAR_SHARE), and, with the level's `walls`, the block is in no wall, hidden behind none, kept out
    of reach by none and has none on the side its swing comes from. Blocks of a stack (two or more of
    one hand at one moment) stay. Directions never change. `motion`: how the blocks move (Motion, with
    the level's NJS events; None: at `njs`). Returns how many blocks moved."""
    import placement as PL
    from bsmap import blocked_entry, mode_entry_window
    vw = PL.VISION_S.get(diff, 0.3)
    win = mode_entry_window(mode, njs)
    moved = 0
    for m, _, o in hidden_cubes(notes, njs, hj, far, motion=motion):
        sight = Sight(notes, njs, hj, far, motion)
        if sight.share(m) < HIDDEN_SHARE:
            continue                                        # (an earlier move freed it)
        free = [c for c in (m, o)                           # (a stack: one swing cuts it, it moves whole or not at all)
                if not any(p is not c and p.c == c.c and abs(p.t - c.t) <= 0.02 for p in notes)]
        if _move_one(notes, sight, free, m, vw, win, PL, blocked_entry, walls, 1 if diff in ("Easy", "Normal") else 2):
            moved += 1
    return moved


def _walls_ok(c, walls) -> bool:
    """Block c, where it is now, is in no wall, hidden behind none, kept out of reach by none, and has
    none on the side its swing comes from (what check.py and the preview mark)."""
    if not walls:
        return True
    import elements as EL
    from bsmap import wall_hides, wall_keeps_out
    from preview import in_wall
    for w in walls:
        # (in a wall as check.py and the preview count it: until 1.9.1 also up to 20 ms before the wall)
        if in_wall(w, c) or wall_hides(w, c) or wall_keeps_out(w, c):
            return False
    return not EL.wall_entry_blocks([c], walls)


ROW_REACH = 2     # (rows) how far the view pass may move a block up or down, where no lane of its row serves


def _shows(sight, m) -> bool:
    """m shows as the marks count it: hidden less than CLEAR_SHARE, or only behind blocks of its own hand
    on its own bottom-row spot (a chop on one spot, which hidden_cubes leaves)."""
    if sight.share(m) < CLEAR_SHARE:
        return True
    return all(o.c == m.c and (o.x, o.y) == (m.x, m.y) and m.y == 0 for o in sight.hiders(m) if o is not None)


def _try(notes, sight, c, m, spots, vw, win, PL, blocked_entry, walls) -> bool:
    """Move block c to the first of `spots` where m shows and nothing gets worse (else it stays)."""
    near = [p for p in sight.ns if c.t - NEAR_BEFORE_S - 1.0 <= p.t <= c.t + NEAR_AFTER_S + 1.0]
    judged = [p for p in near if c.t - NEAR_BEFORE_S <= p.t <= c.t + NEAR_AFTER_S and p is not m]
    before = {id(p): sight.share(p) for p in judged}
    blocked0 = len(blocked_entry(near, win))
    vision0 = len(PL.vision_blocks(near, vw))
    home = (c.x, c.y)
    for x, y in spots:
        if any(p is not c and abs(p.t - c.t) <= vw and (p.x, p.y) == (x, y) for p in near):
            continue
        c.x, c.y = x, y
        if _walls_ok(c, walls) and _shows(sight, m) and (c is m or _shows(sight, c)) \
                and len(blocked_entry(near, win)) <= blocked0 and len(PL.vision_blocks(near, vw)) <= vision0 \
                and all(sight.share(p) <= max(before[id(p)], CLEAR_SHARE) for p in judged):
            return True
        c.x, c.y = home
    return False


def _travel(notes, c, x: int, y: int) -> float:
    """How far c's hand moves from its block before to (x, y) and on to its block after (grid cells)."""
    hand = [p for p in notes if p.c == c.c and p is not c]
    prev = max((p for p in hand if p.t < c.t - 0.02), key=lambda p: p.t, default=None)
    nxt = min((p for p in hand if p.t > c.t + 0.02), key=lambda p: p.t, default=None)
    return sum(math.hypot(p.x - x, p.y - y) for p in (prev, nxt) if p is not None)


def _move_one(notes, sight, blocks, m, vw, win, PL, blocked_entry, walls=(), top: int = 2) -> bool:
    """One of `blocks` to another lane of its row or a spot of another row (ROW_REACH rows at most, none
    above `top`) where m shows and nothing gets worse: the move adding least to its hand's travel first,
    then the shortest, one in its own row first, the hidden block m before the one in front."""
    tries = []
    for c in blocks:
        t0 = _travel(notes, c, c.x, c.y)
        for x in range(4):
            for y in range(min(top, 2) + 1) if c.y <= top else [c.y]:
                if (x, y) != (c.x, c.y) and abs(y - c.y) <= ROW_REACH:
                    tries.append((round(_travel(notes, c, x, y) - t0, 3), abs(x - c.x) + abs(y - c.y), y != c.y,
                                  c is not m, c, (x, y)))
    for *_, c, spot in sorted(tries, key=lambda z: z[:4]):
        if _try(notes, sight, c, m, [spot], vw, win, PL, blocked_entry, walls):
            return True
    return False
