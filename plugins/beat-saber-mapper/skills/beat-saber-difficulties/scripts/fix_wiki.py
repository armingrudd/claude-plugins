"""Mend the mapping wiki's and the ranking criteria's rules for multi-block hits, sliders, bombs, walls and
turned blocks (multihits.py and check.py), the least way that keeps the hit.

Usage:
    python fix_wiki.py <song folder> [<song folder> ...] [--levels Normal,Hard] [--strict] [--dry-run] [--undo [--force]]

  hits    one hand's blocks at one moment that are hitbox abuse (side by side across their cut), an awkward
          curve (arrows pointing different ways), any multi-block hit on Easy, or a window, tower or three
          blocks or more on Normal and Hard:
            1. awkward: the arrows turned one way (one of the hit's own directions; first the one that flows
               from the hand's cut before and into the one after),
            2. a stack of two along the cut, from the hit's own blocks (one dropped from a tower) or with one
               moved beside the other (Expert and Expert+ first; Hard after a single block for a moved one;
               never on Easy; on Normal only after a single block),
            3. one block kept (the one the hand's path from its cut before to its cut after passes closest;
               on Easy and Normal one in the two bottom rows first), the others go.
  sliders one hand's moments a hair apart (multihits.sliders): on Easy only the first moment stays, on Normal
          and Hard two blocks at most, and on any level the longest start with no fault the ranking criteria
          name (an arrow after a dot, mixed spacing, a bend over 45 degrees, more than one bend). An arrow
          after a dot is first mended keeping every block: the dots made arrows the way the slider cuts (its
          arrows all point one way), else the arrows after its first one made dots.
  bombs   a bomb less than 20 ms after another on the same spot goes.
  walls   a wall the player must dodge that is gone in under 15 ms (a flash) goes, and so does a wall with a
          negative length, width or height (a fake wall); a wall over both middle lanes too low to crouch
          under is only listed.
  angles  a block turned off its direction (an arrow's angle offset not 0, a dot's not a multiple of 45) is
          set straight (the nearest allowed angle).

A block an arc starts or ends on is never taken away, and moves and turns with its arc (the arc's own
direction turned by as much: bsmap.turned_like); a block that heads a chain is neither moved nor taken away.
Each change is kept only if the problem goes, no other of these problems comes within KEEP_S, and no
preview mark within KEEP_S grows; what cannot be mended so is listed (LEFT).

Levels this plugin made (*.generated.dat) by default: check.py holds them to these rules. With --strict
every level, a mapper's and an official one too (otherwise their style: check.py only warns about these
there). Works on v3 and v4 level files (a v2 level is listed and left). Each changed file is first copied to
<song>/.bsmapper/<file>.before-fix_wiki; --undo puts it back, never over a change made after it (by
another tool, or by hand in an editor: until 1.9.1 a hand edit was put back over without a word),
unless --force, which loses that change.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import restore  # noqa: E402
from bsmap import DIR_VEC, Level as BLevel, load_song, parse_beatmap, turned_like, v3_to_v4, v4_to_v3  # noqa: E402

SUFFIX = ".before-fix_wiki"
KEEP_S = 2.0          # a change is judged by the problems and the preview's marks this close to it
FLOW_S = 1.5          # the hand's cut before / after this long ago counts for the flow
SAME_S = 0.07         # blocks this close to the hit are part of it
LOW = ("Easy", "Normal")
FLASH_S = 0.015       # a wall to dodge gone sooner is a flash (check.py)


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def wiki_problems(lv, bpm: float, t0: float | None = None, t1: float | None = None) -> list[tuple]:
    """(kind, what, blocks, s) for each problem, as check.py counts them: hits ("across", "awkward", "easy",
    "big"), sliders ("easy", "long", or the ranking criteria's faults) and bombs on one spot ("stacked")."""
    import elements as E
    import multihits as MH
    d = lv.difficulty
    out = []
    for g in MH.groups(lv.notes):
        k = MH.shape(g)
        if k in ("across", "awkward"):
            out.append(("hit", k, g, g[0].t))
        elif d == "Easy":
            out.append(("hit", "easy", g, g[0].t))
        elif d in ("Normal", "Hard") and (len(g) >= 3 or k == "window"):
            out.append(("hit", "big", g, g[0].t))
    for r in MH.sliders(lv.notes, bpm):
        if d == "Easy":
            out.append(("run", "easy", r, r[0][0].t))
        elif d in ("Normal", "Hard") and sum(len(m) for m in r) >= 3:
            out.append(("run", "long", r, r[0][0].t))
        else:
            f = MH.slider_faults(r, bpm)
            if f:
                out.append(("run", ",".join(f), r, r[0][0].t))
    last: dict = {}
    for b in sorted(lv.bombs, key=lambda o: o.t):
        if (b.x, b.y) in last and b.t - last[(b.x, b.y)] < E.BOMB_STACK_S:
            out.append(("bomb", "stacked", [b], b.t))
        else:
            last[(b.x, b.y)] = b.t
    if t0 is not None:
        out = [p for p in out if t0 <= p[3] <= t1]
    return out


def run_ok(run, d: str, bpm: float) -> bool:
    import multihits as MH
    if len(run) < 2:
        return True
    if d == "Easy":
        return False
    if d in ("Normal", "Hard") and sum(len(m) for m in run) > 2:
        return False
    return not MH.slider_faults(run, bpm)


def hit_ok(g, d: str) -> bool:
    """One hand's blocks at one moment after a change: one block, or a stack, window or tower the level allows."""
    import multihits as MH
    if len(g) <= 1:
        return True
    k = MH.shape(g)
    if d == "Easy" or k not in ("stack", "window", "tower", "dots"):
        return False
    return not (d in ("Normal", "Hard") and (len(g) >= 3 or k == "window"))


class Work:
    """One level's blocks as the plugin reads them (lv) and as its file holds them (lv.raw, v3 layout), changed
    together, each change giving back a function that undoes it."""

    def __init__(self, lv):
        self.lv, self.raw = lv, lv.raw
        self.by_key = collections.defaultdict(list)
        for o in self.raw.get("colorNotes", []):
            self.by_key[self.key(o)].append(o)
        self.arc_heads = collections.defaultdict(list)
        self.arc_tails = collections.defaultdict(list)
        for s in self.raw.get("sliders", []):
            self.arc_heads[(round(float(s.get("b", 0)), 3), s.get("c", 0), s.get("x", 0), s.get("y", 0))].append(s)
            self.arc_tails[(round(float(s.get("tb", 0)), 3), s.get("c", 0), s.get("tx", 0), s.get("ty", 0))].append(s)
        self.chain_heads = {(round(float(s.get("b", 0)), 3), s.get("c", 0), s.get("x", 0), s.get("y", 0))
                            for s in self.raw.get("burstSliders", [])}

    @staticmethod
    def key(o) -> tuple:
        return (round(float(o.get("b", 0)), 3), o.get("c", 0), o.get("x", 0), o.get("y", 0), o.get("d", 0))

    @staticmethod
    def nkey(n) -> tuple:
        return (round(n.b, 3), n.c, n.x, n.y, n.d)

    def raw_of(self, n):
        lst = self.by_key.get(self.nkey(n)) or []
        return lst[0] if lst else None

    def pinned(self, n) -> bool:
        """An arc's end (not to be taken away) or a chain's head (not to be moved or taken away)."""
        k = self.nkey(n)[:4]
        return k in self.chain_heads or bool(self.arc_heads.get(k)) or bool(self.arc_tails.get(k))

    def chained(self, n) -> bool:
        return self.nkey(n)[:4] in self.chain_heads

    def remove(self, n):
        o = self.raw_of(n)
        lst = self.by_key[self.nkey(n)]
        lst.remove(o)
        notes = self.raw["colorNotes"]
        i = next(j for j, x in enumerate(notes) if x is o)
        del notes[i]
        li = next(j for j, x in enumerate(self.lv.notes) if x is n)
        del self.lv.notes[li]

        def undo():
            notes.insert(i, o)
            lst.append(o)
            self.lv.notes.insert(li, n)
        return undo

    def change(self, n, x=None, y=None, d=None):
        """Move and/or turn block n; an arc on it moves with it and turns by as much."""
        o = self.raw_of(n)
        old = (n.x, n.y, n.d)
        k4 = self.nkey(n)[:4]
        heads, tails = list(self.arc_heads.get(k4, [])), list(self.arc_tails.get(k4, []))
        saved = [(s, dict(s)) for s in heads + tails]
        self.by_key[self.nkey(n)].remove(o)
        nx, ny, nd = (n.x if x is None else x), (n.y if y is None else y), (n.d if d is None else d)
        n.x, n.y, n.d = nx, ny, nd
        o["x"], o["y"], o["d"] = nx, ny, nd
        self.by_key[self.nkey(n)].append(o)
        nk4 = self.nkey(n)[:4]
        for s in heads:
            s["x"], s["y"], s["d"] = nx, ny, turned_like(s.get("d", 0), old[2], nd)
        for s in tails:
            s["tx"], s["ty"], s["tc"] = nx, ny, turned_like(s.get("tc", 0), old[2], nd)
        if nk4 != k4:
            for s in heads:
                self.arc_heads[k4].remove(s)
                self.arc_heads[nk4].append(s)
            for s in tails:
                self.arc_tails[k4].remove(s)
                self.arc_tails[nk4].append(s)

        def undo():
            self.by_key[self.nkey(n)].remove(o)
            if nk4 != k4:
                for s in heads:
                    self.arc_heads[nk4].remove(s)
                    self.arc_heads[k4].append(s)
                for s in tails:
                    self.arc_tails[nk4].remove(s)
                    self.arc_tails[k4].append(s)
            n.x, n.y, n.d = old
            o["x"], o["y"], o["d"] = old
            for s, before in saved:
                s.clear()
                s.update(before)
            self.by_key[self.nkey(n)].append(o)
        return undo

    def remove_bomb(self, b) -> None:
        bombs = self.raw.get("bombNotes", [])
        k = (round(b.b, 3), b.x, b.y)
        same = [j for j, o in enumerate(bombs) if (round(float(o.get("b", 0)), 3), o.get("x", 0), o.get("y", 0)) == k]
        if len(same) >= 2:                                  # (an exact copy: one of them goes)
            del bombs[same[-1]]
        elif same:                                          # (a hair after another on the spot)
            del bombs[same[0]]
        li = next(j for j, x in enumerate(self.lv.bombs) if x is b)
        del self.lv.bombs[li]


def flow_neighbours(lv, c: int, t0: float, t1: float):
    hand = [n for n in lv.notes if n.c == c]
    prev = next((n for n in reversed(hand) if t0 - FLOW_S <= n.t < t0 - SAME_S), None)
    nxt = next((n for n in hand if t1 + SAME_S < n.t <= t1 + FLOW_S), None)
    return prev, nxt


def keep_order(lv, g, d: str, W: Work) -> list:
    """The hit's blocks, the one to keep first: on the hand's path from its cut before to its cut after."""
    prev, nxt = flow_neighbours(lv, g[0].c, g[0].t, g[-1].t)

    def score(n):
        s = 0.0
        if prev is not None:
            s += _dist((prev.x, prev.y), (n.x, n.y))
        if nxt is not None:
            s += _dist((n.x, n.y), (nxt.x, nxt.y))
        return (not W.pinned(n), d in LOW and n.y == 2, s, n.y, abs(n.x - (1 if n.c == 0 else 2)))
    return sorted(g, key=score)


def dir_order(lv, g) -> list[int]:
    """The hit's own arrow directions, the one that flows best first (not the way the hand cut just before or
    cuts just after), then the commonest."""
    prev, nxt = flow_neighbours(lv, g[0].c, g[0].t, g[-1].t)
    cnt = collections.Counter(n.d for n in g if n.d != 8)

    def score(dd):
        v = DIR_VEC[dd]
        bad = 0
        for o in (prev, nxt):
            if o is not None and o.d != 8:
                u = DIR_VEC[o.d]
                bad += (u[0] * v[0] + u[1] * v[1]) > 0
        return (bad, -cnt[dd], dd)
    return sorted(cnt, key=score)


def _working_copy(song, lvl):
    """The level as v3 data of its own (a v4 file read as v3; written back as v4), read again from it."""
    raw = v4_to_v3(lvl.raw) if lvl.version.startswith("4") else copy.deepcopy(lvl.raw)
    ver, notes, bombs, walls, arcs, chains, _ = parse_beatmap(raw)
    cur = BLevel(lvl.difficulty, lvl.characteristic, lvl.filename, ver, lvl.njs, lvl.offset, notes, bombs, walls,
                 arcs, chains, raw, lvl.bpm_changes)
    song.timeline(cur)
    return cur


def fix_level(song, lvl) -> tuple[dict | None, dict, list[str]]:
    """(the changed level file, or None; stats; one line per change and per problem left)."""
    import music_walls as MW
    import preview
    from bsmap import wall_covers
    bpm = song.bpm
    d = lvl.difficulty
    song.timeline(lvl)
    probs = wiki_problems(lvl, bpm)
    thin = [w for w in lvl.walls if w.w > 0 and w.h > 0 and 0 <= w.t_end - w.t < FLASH_S and MW._moving(w)]
    fake = [w for w in lvl.walls if w.d < 0 or w.w < 0 or w.h < 0]
    dash = [w for w in lvl.walls if w.d > 0 and w.w > 0 and w.h > 0 and wall_covers(w, 1, 1) and wall_covers(w, 2, 1)]
    turned = [n for n in lvl.notes if (n.a % 45 if n.d == 8 else n.a)]
    stats = {"fixed": 0, "left": 0}
    if not (probs or thin or fake or dash or turned):
        return None, stats, []
    lv = _working_copy(song, lvl)
    W = Work(lv)
    log: list[str] = []
    gone_w = {(round(w.b, 3), w.x, w.y, round(w.d, 3), w.w, w.h) for w in thin + fake}
    if gone_w:
        bad = collections.Counter((round(w.b, 3), w.x, w.y, round(w.d, 3), w.w, w.h) for w in thin + fake)
        keep = []
        for o in W.raw.get("obstacles", []):
            k = (round(float(o.get("b", 0)), 3), o.get("x", 0), o.get("y", 0), round(float(o.get("d", 0)), 3),
                 o.get("w", 0), o.get("h", 0))
            if bad[k] > 0:
                bad[k] -= 1
                continue
            keep.append(o)
        n_gone = len(W.raw.get("obstacles", [])) - len(keep)
        if n_gone:
            W.raw["obstacles"] = keep
            lv.walls[:] = [w for w in lv.walls if (round(w.b, 3), w.x, w.y, round(w.d, 3), w.w, w.h) not in gone_w]
            stats["fixed"] += n_gone
            if thin:
                log.append(f"{len(thin)} walls under 15 ms out (e.g. {thin[0].t:.2f} s)")
            if fake:
                log.append(f"{len(fake)} walls with a negative size out (e.g. {fake[0].t:.2f} s)")
        if sum(bad.values()):
            stats["left"] += sum(bad.values())
            log.append(f"{sum(bad.values())} short or fake walls not found in the file LEFT")
    for w in dash:
        stats["left"] += 1
        log.append(f"{w.t:.2f} s a wall over both middle lanes too low to crouch under LEFT (the mapper's to move)")
    for n in (x for x in lv.notes if (x.a % 45 if x.d == 8 else x.a)):
        o = W.raw_of(n)
        if o is None:
            stats["left"] += 1
            log.append(f"{n.t:.2f} s a turned block not found in the file LEFT")
            continue
        a = (round(n.a / 45.0) * 45) % 360 if n.d == 8 else 0
        if a > 180:
            a -= 360
        o["a"] = a
        n.a = a
        stats["fixed"] += 1
        log.append(f"{n.t:.2f} s {'RB'[n.c]}({n.x},{n.y}) set straight")

    def marks(t):
        return collections.Counter(q["kind"] for q in preview.find_problems(lv, bpm=bpm) if t - KEEP_S <= q["t"] <= t + KEEP_S)

    def wiki_near(t):
        return collections.Counter((p[0], p[1]) for p in wiki_problems(lv, bpm, t - KEEP_S, t + KEEP_S))

    def try_outcome(t, apply, ok_shape) -> bool:
        """Apply a change (a list of undo functions back); keep it when the problem goes and nothing near gets worse."""
        m0, w0 = marks(t), wiki_near(t)
        undos = apply()
        if undos is None:
            return False
        m1, w1 = marks(t), wiki_near(t)
        good = ok_shape() and sum(w1.values()) < sum(w0.values()) and not any(w1[k] > w0[k] for k in w1) \
            and not any(m1[k] > m0[k] for k in m1)
        if not good:
            for u in reversed(undos):
                u()
        return good

    left_at: dict = {}                                      # ((kind, s) -> why a problem was left as it is)
    for _round in range(4):
        probs = wiki_problems(lv, bpm)
        if not probs:
            break
        changed = False
        # bombs first, then sliders, then hits (a slider cut down may leave a hit at its start)
        for kind, what, objs, t in sorted(probs, key=lambda p: ({"bomb": 0, "run": 1, "hit": 2}[p[0]], p[3])):
            if kind == "bomb":
                b = objs[0]
                if any(x is b for x in lv.bombs):
                    W.remove_bomb(b)
                    stats["fixed"] += 1
                    changed = True
                    log.append(f"{t:.2f} s bomb ({b.x},{b.y}) on another out")
                continue
            if kind == "run":
                run = objs
                if not all(any(x is n for x in lv.notes) for m in run for n in m):
                    continue                                # (changed by an earlier fix this round)
                if any(W.raw_of(n) is None for m in run for n in m):
                    left_at[(kind, t)] = f"{t:.2f} s slider: a block not found in the file LEFT"
                    continue
                fixed = False
                arrows = [n for m in run for n in m if n.d != 8]
                if "an arrow after a dot" in what and arrows and len({n.d for n in arrows}) == 1:
                    dd, first = arrows[0].d, arrows[0]
                    later = [n for m in run for n in m if n.d != 8 and n is not first]
                    for label, turn in (("its dots made arrows", [(n, dd) for m in run for n in m if n.d == 8]),
                                        ("its arrows after the first made dots", [(n, 8) for n in later])):
                        if not turn or any(W.chained(n) for n, _ in turn):
                            continue

                        def apply(turn=turn):
                            return [W.change(n, d=nd) for n, nd in turn]
                        if try_outcome(t, apply, lambda: True):
                            stats["fixed"] += 1
                            changed = fixed = True
                            log.append(f"{t:.2f} s {'RB'[run[0][0].c]} slider ({what}): {label}")
                            break
                for k in range(len(run) - 1, 0, -1):
                    if fixed:
                        break
                    if not run_ok(run[:k], d, bpm):
                        continue
                    gone = [n for m in run[k:] for n in m]
                    if any(W.pinned(n) for n in gone):
                        continue

                    def apply(gone=gone):
                        return [W.remove(n) for n in gone]
                    if try_outcome(t, apply, lambda: True):
                        stats["fixed"] += 1
                        changed = fixed = True
                        log.append(f"{t:.2f} s {'RB'[run[0][0].c]} slider ({what}) cut to {k} of {len(run)} moments")
                        break
                if not fixed:
                    left_at[(kind, t)] = f"{t:.2f} s {'RB'[run[0][0].c]} slider ({what}) LEFT"
                continue
            g = objs
            if not all(any(x is n for x in lv.notes) for n in g):
                continue
            if any(W.raw_of(n) is None for n in g):
                left_at[(kind, t)] = f"{t:.2f} s {what}: a block not found in the file LEFT"
                continue
            c = g[0].c
            order = keep_order(lv, g, d, W)
            others_at = [n for n in lv.notes if abs(n.t - g[0].t) <= SAME_S and not any(n is x for x in g)]

            def free(x, y, others_at=others_at):
                return 0 <= x <= 3 and 0 <= y <= 2 and not any((o.x, o.y) == (x, y) for o in others_at)

            outcomes = []                                   # (label, apply)
            if what == "awkward":
                for dd in dir_order(lv, g):
                    def apply(dd=dd, g=g):
                        if any(W.chained(n) and n.d != dd for n in g if n.d != 8):
                            return None
                        return [W.change(n, d=dd) for n in g if n.d not in (8, dd)]
                    outcomes.append((f"arrows turned {dd}", apply))

            def stacks(move: bool, g=g, order=order, free=free, c=c):
                res = []
                for p in order:
                    dirs = [p.d] if p.d != 8 else dir_order(lv, g)
                    for dd in dirs:
                        if dd == 8:
                            continue
                        vx, vy = DIR_VEC[dd]
                        for side in (-1, 1):
                            cx, cy = p.x + side * vx, p.y + side * vy
                            q_here = next((q for q in g if q is not p and (q.x, q.y) == (cx, cy)), None)
                            if (q_here is None and not move) or (q_here is not None and move):
                                continue
                            if q_here is None and (not free(cx, cy) or any((q.x, q.y) == (cx, cy) for q in g)):
                                continue
                            if q_here is None and d in LOW and cy == 2:
                                continue
                            q = q_here or next((q for q in sorted(g, key=lambda q: _dist((q.x, q.y), (cx, cy)))
                                                if q is not p and not W.chained(q)), None)
                            if q is None:
                                continue
                            rest = [n for n in g if n is not p and n is not q]
                            if any(W.pinned(n) for n in rest):
                                continue

                            def apply(p=p, q=q, dd=dd, cx=cx, cy=cy, rest=rest):
                                # (a chain's first block keeps its cut: its links go its way. Until 1.9.1 the
                                # block already on the stack's other spot was turned even when a chain starts
                                # on it, its links left pointing the old way)
                                if any(W.chained(n) and n.d not in (8, dd) for n in (p, q)):
                                    return None
                                u = [W.remove(n) for n in rest]
                                if p.d not in (8, dd):
                                    u.append(W.change(p, d=dd))
                                if (q.x, q.y) != (cx, cy) or q.d not in (8, dd):
                                    u.append(W.change(q, x=cx, y=cy, d=dd if q.d != 8 else 8))
                                return u
                            res.append((f"a stack {'RB'[c]}({p.x},{p.y})+({cx},{cy}) d{dd}" + (" (one moved)" if move else ""), apply))
                return res

            def singles(g=g, order=order, c=c):
                res = []
                for p in order:
                    rest = [n for n in g if n is not p]
                    if any(W.pinned(n) for n in rest):
                        continue

                    def apply(rest=rest):
                        return [W.remove(n) for n in rest]
                    res.append((f"one block kept {'RB'[c]}({p.x},{p.y}) d{p.d}", apply))
                return res

            if d == "Easy":
                outcomes += singles()
            elif d == "Normal":
                outcomes += singles() + stacks(False) + stacks(True)
            elif d == "Hard":
                outcomes += stacks(False) + singles() + stacks(True)
            else:
                outcomes += stacks(False) + stacks(True) + singles()
            fixed = False
            for label, apply in outcomes:
                def ok_shape(c=c, g=g):
                    now = [n for n in lv.notes if n.c == c and abs(n.t - g[0].t) <= SAME_S]
                    return hit_ok(now, d)
                if try_outcome(t, apply, ok_shape):
                    stats["fixed"] += 1
                    changed = fixed = True
                    log.append(f"{t:.2f} s {what}: {label}")
                    break
            if not fixed:
                left_at[(kind, t)] = (f"{t:.2f} s {what} "
                                      + " ".join(f"{'RB'[n.c]}({n.x},{n.y})d{n.d}" for n in g) + " LEFT")
        if not changed:
            break
    for kind, what, objs, t in wiki_problems(lv, bpm):          # (what is left now: each listed once)
        stats["left"] += 1
        log.append(left_at.get((kind, t), f"{t:.2f} s {kind} ({what}) LEFT"))
    if not stats["fixed"]:
        return None, stats, log
    data = lv.raw
    return (v3_to_v4(data, lvl.raw) if lvl.version.startswith("4") else data), stats, log


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--levels", help="comma list of difficulties (default: all)")
    ap.add_argument("--strict", action="store_true",
                    help="every level, mappers' and official ones too (default: only the levels this plugin made)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back the level files from before fix_wiki (not over a "
                    "change made after it: see --force)")
    ap.add_argument("--force", action="store_true",
                    help="with --undo: put the files back also over a change made after this tool's (by another "
                         "tool, or by hand in an editor): that change is lost")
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
            for line in restore.undo_edits(folder, "fix_wiki", files, force=args.force):
                print(line)
            continue
        song = load_song(folder)
        for lvl in song.levels:
            if (want and lvl.difficulty not in want) or not lvl.strict or not (lvl.notes or lvl.bombs or lvl.walls):
                continue
            if lvl.version.startswith("2"):
                print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: a v2 level file, left as it is")
                continue
            data, stats, log = fix_level(song, lvl)
            if not log:
                continue
            print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {json.dumps(stats)}")
            for line in log:
                print(f"  {line}")
            if data is None or args.dry_run:
                continue
            restore.record_edit(folder, lvl.filename, "fix_wiki", SUFFIX, stats, song.info_path.name)
            (folder / lvl.filename).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            restore.record_left(folder, lvl.filename, "fix_wiki")        # (the file as left: --undo sees a later hand edit)


if __name__ == "__main__":
    sys.exit(main())
