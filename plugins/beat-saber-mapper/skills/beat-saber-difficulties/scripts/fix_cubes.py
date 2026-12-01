"""Fix the cube problems check.py reports in levels this plugin generated earlier (before a rule
existed), without building the level again: the rest of the level stays exactly as it is.

Usage:
    python fix_cubes.py <song folder> [<song folder> ...] [--levels Normal,Hard] [--dry-run] [--undo]

What it changes, with the same passes a new build runs (placement.py):
  1. A cube right behind a cube of the other colour on the same spot (a vision block) moves a lane
     towards its own hand's side, else to the nearest free spot that crosses nothing.
  2. A cube of one hand on or beyond the other hand's lane right after it (a quick crossover) moves
     back to its own side.
  3. A cube whose swing enters through another cube turns to a free direction of the same swing,
     else the other cube steps a lane away.
  4. Two-hand hits never end up on one spot or with crossed hands.
  5. A hand cutting the same way again with no time to reset (a flow break, as the preview marks
     it) gets the cube turned to the closest direction that turns far enough (placement's last
     flow pass, smooth_turns).
  6. An arc whose two cubes swing the same way (down, arc, down) gets its first cube turned, or
     the single cube before it left out (elements.turn_arc_heads, as a new build does); one that
     can be fixed neither way is taken out (the report's arcs_removed).
  7. A bomb in the middle or top row where a hand reaches up for a cube in that row a lane from
     it, up to 1.2 s later (elements.in_reach), is taken out.
  8. A bomb the sabers swing within 0.4 m of, as the preview moves them (the wind-up before a cut,
     the follow-through after it, where a blade waits between cuts: sabers.py), moves to the
     nearest cell at the same moment where a new build could put it (elements.clear_bomb_paths),
     else it is taken out. With the song's audio (and its libraries) the swings' strength follows
     the music, as in the preview.
Arcs and chains move with their cubes (an arc's head or tail, a chain's head and its links).
A cube the passes take out goes back on the nearest spot of its hand's grid where it breaks no rule
and leaves the flow no worse (a cube taken out of down-up-down leaves down-down); only one with
no such spot is taken out, together with an arc or chain that starts or ends on it. A two-hand
hit left swinging into each other (side by side, a hand cutting towards the other) is parted.
Walls are not touched: run fix_walls.py --only-generated afterwards if check.py reports walls.

Only *.generated.dat levels, v2 or v3 (human mappers' levels are theirs; there these are warnings).
Each changed file is first copied to <song>/.bsmapper/<file>.before-fix_cubes; --undo puts it back.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import DIR_VEC, blocked_entry, clear_entry_sides, entry_window, load_song  # noqa: E402
from metrics import swing_dir, swings  # noqa: E402
from preview import FLOW_RESET_S  # noqa: E402
import placement as PL  # noqa: E402
import elements as EL  # noqa: E402

BACKUP_DIR = ".bsmapper"
SUFFIX = ".before-fix_cubes"
ARC_FIELDS = ("b", "c", "x", "y", "d", "mu", "tb", "tx", "ty", "tc", "tmu", "m")


def problems(notes, diff, njs) -> tuple[int, int, int, int, int]:
    """(vision blocks, quick crossovers, blocked swings, crossed or stacked two-hand hits, flow
    breaks: a hand cutting the same way again with no time to reset, as the preview marks them)."""
    return (len(PL.vision_blocks(notes, PL.VISION_S[diff])), len(PL.crossovers(notes, PL.CROSS_S[diff])),
            len(blocked_entry(notes, entry_window(njs))), len(_bad_doubles(notes)), _flow_breaks(notes, -1e9, 1e9))


def _bad_doubles(notes) -> list:
    out = []
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 3), []).append(n)
    for group in by_t.values():
        rs, bs = [n for n in group if n.c == 0], [n for n in group if n.c == 1]
        for r in rs:
            for b in bs:
                if r.x > b.x or (r.x, r.y) == (b.x, b.y):
                    out.append((r, b))
    return out


def _fix_doubles(notes) -> None:
    """A two-hand hit left crossed or stacked: red to the left of blue, keeping rows."""
    for r, b in _bad_doubles(notes):
        lo, hi = min(r.x, b.x), max(r.x, b.x)
        if lo == hi:
            lo, hi = (lo - 1, lo) if lo >= 2 else (lo, lo + 1)
        r.x, b.x = lo, hi


def _in_double(notes, n) -> bool:
    return any(o is not n and o.c != n.c and abs(o.t - n.t) <= 0.01 for o in notes)


def _move_single(notes, n, diff) -> bool:
    """Move single cube n to the nearest spot (own side first) that is free around its time and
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
    """No vision block or quick crossover involves any of `cubes`, and no two cubes share a spot."""
    t0, t1 = min(n.t for n in cubes) - 1.0, max(n.t for n in cubes) + 1.0
    near = [n for n in notes if t0 <= n.t <= t1]
    ids = {id(n) for n in cubes}
    for a, b in PL.vision_blocks(near, PL.VISION_S[diff]) + PL.crossovers(near, PL.CROSS_S[diff]):
        if id(a) in ids or id(b) in ids:
            return False
    return not any(o is not n and abs(o.t - n.t) <= 0.01 and (o.x, o.y) == (n.x, n.y) for n in cubes for o in near)


def _move_double(notes, n, diff) -> bool:
    """Move the two-hand hit n belongs to as one piece (its shape and cut directions stay): a lane
    sideways, a row up or down, or its two cubes a lane further apart. True if it moved."""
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
    """A vision block or quick crossover that involves a two-hand hit: a single cube in it moves;
    between two doubles, the later double moves as one piece. A strong double keeps its shape
    (the build's passes would move or drop the later cube, often half of the double)."""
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
    """A two-hand hit whose hands swing into each other (the preview's rule)."""
    return (r.y == b.y and b.x - r.x == 1 and (r.d in INWARD[0] or b.d in INWARD[1])) or (r.d in INWARD[0] and b.d in INWARD[1])


def _clashes(notes) -> list:
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 2), []).append(n)
    return [(r, b) for g in by_t.values() for r in g if r.c == 0 for b in g if b.c == 1 and _clash(r, b)]


def _flow_breaks(notes, t0: float, t1: float) -> int:
    """Same hand cutting (nearly) the same way again with no time to reset, between t0 and t1."""
    near = [n for n in notes if t0 - 2.0 <= n.t <= t1 + 2.0]
    count = 0
    for c in (0, 1):
        prev = None
        for sw in (s for s in swings(near) if s[0].c == c):
            d = swing_dir(sw)
            if d == 8:
                prev = None
                continue
            if prev is not None and sw[0].t - prev[1] < FLOW_RESET_S and t0 <= sw[0].t <= t1:
                (x0, y0), (x1, y1) = DIR_VEC[prev[0]], DIR_VEC[d]
                count += x0 * x1 + y0 * y1 > 0.01
            prev = (d, sw[-1].t)
    return count


def _fits(notes, n, diff, njs) -> bool:
    """n, where it is now, breaks none of the rules: vision, crossover, one spot, clash, blocked swing."""
    if not _clean_around(notes, [n], diff):
        return False
    if any(_clash(o, n) if o.c == 0 else _clash(n, o) for o in notes if o.c != n.c and abs(o.t - n.t) <= 0.01):
        return False
    near = [o for o in notes if abs(o.t - n.t) <= 1.0]
    return not any(n is a or n is b for a, b in blocked_entry(near, entry_window(njs)))


def _spots(n, diff, home):
    """Every spot of the hand's grid, nearest to `home` first (own side before the other)."""
    top = 2 if diff not in ("Easy", "Normal") else 1
    own = (lambda x: x <= 2) if n.c == 0 else (lambda x: x >= 1)
    cells = [(x, y) for x in range(4) for y in range(top + 1) if own(x)]
    return sorted(cells, key=lambda p: (abs(p[0] - home[0]) + abs(p[1] - home[1]), (p[0] > 1) == (n.c == 0)))


def rescue(notes, removed, diff, njs) -> int:
    """A cube the passes took out goes back on the nearest spot where it breaks no rule and leaves the
    hand's flow no worse than without it (taking a cube out of a down-up-down can leave down-down).
    Returns how many came back."""
    back = 0
    for n, home in removed:
        t0, t1 = n.t - 1.0, n.t + 1.0
        without = _flow_breaks(notes, t0, t1)
        notes.append(n)
        notes.sort(key=lambda o: o.t)
        for x, y in _spots(n, diff, home):
            n.x, n.y = x, y
            if _fits(notes, n, diff, njs) and _flow_breaks(notes, t0, t1) <= without:
                back += 1
                break
        else:
            notes.remove(n)
    return back


def part_clashes(notes, diff, njs) -> None:
    """A two-hand hit left swinging into each other (side by side, a hand cutting towards the other):
    one of its cubes moves to the nearest spot where they no longer do."""
    for r, b in _clashes(notes):
        if r.d in INWARD[0] and b.d in INWARD[1]:
            continue                       # (both cut inwards: no spot helps; the directions are the level's)
        for n in (b, r):
            home = (n.x, n.y)
            for x, y in _spots(n, diff, home)[1:]:
                n.x, n.y = x, y
                if _fits(notes, n, diff, njs) and not _clash(r, b):
                    break
            else:
                n.x, n.y = home
                continue
            break


def fix_notes(notes, diff, njs) -> list:
    """Run the build's passes until the four rules hold (or six rounds), then put back what they
    took out where a spot allows and part two-hand hits that swing into each other. Returns the
    notes left."""
    notes = sorted(notes, key=lambda n: n.t)
    home = {id(n): (n, (n.x, n.y)) for n in notes}
    keep_doubles(notes, diff)
    for _ in range(6):
        PL.clear_vision(notes, diff)
        PL.clear_crossings(notes, diff)
        _fix_doubles(notes)
        clear_entry_sides(notes, entry_window(njs))
        PL.smooth_turns(notes, diff, njs)                  # (the build's last flow pass: no turn under 90 degrees)
        if not any(problems(notes, diff, njs)):
            break
    kept = {id(n) for n in notes}
    rescue(notes, [v for k, v in home.items() if k not in kept], diff, njs)
    part_clashes(notes, diff, njs)
    PL.smooth_turns(notes, diff, njs)                      # (parting a two-hand hit can turn a cube)
    return notes


def _key(b, c, x, y):
    return (round(b, 3), c, x, y)


def _fix_level_v2(lvl) -> tuple[dict | None, dict]:
    """A v2 level (a song whose other levels are v2 gets v2 levels): cubes and bombs share _notes;
    the format has no arcs or chains, so only the cube passes and the bomb rule run."""
    raw = json.loads(json.dumps(lvl.raw))
    if raw.get("_sliders"):
        return None, {"skipped": "v2 file with arcs (not handled)"}
    entries = raw.get("_notes", [])
    cubes = [o for o in entries if o.get("_type") in (0, 1)]
    by_key = {_key(o.get("_time", 0), o.get("_type"), o.get("_lineIndex", 0), o.get("_lineLayer", 0)): o for o in cubes}
    if len(cubes) != len(lvl.notes) or len(by_key) != len(cubes):
        return None, {"skipped": "cubes do not match the file"}
    keys = ("vision", "crossovers", "blocked", "doubles", "flow_breaks", "same_way_arcs", "bombs_in_reach", "clashes")
    before = problems(lvl.notes, lvl.difficulty, lvl.njs) + (0, len(EL.bombs_in_reach(lvl.notes, lvl.bombs)), len(_clashes(lvl.notes)))
    stats = {"before": dict(zip(keys, before))}
    if not any(before):
        return None, stats
    entry_of = {id(n): by_key.get(_key(n.b, n.c, n.x, n.y)) for n in lvl.notes}
    if any(v is None for v in entry_of.values()):
        return None, {"skipped": "cubes do not match the file"}
    old = {id(n): (n.x, n.y, n.d) for n in lvl.notes}
    left = fix_notes(list(lvl.notes), lvl.difficulty, lvl.njs)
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
    after = problems(left, lvl.difficulty, lvl.njs) + (0, len(EL.bombs_in_reach(left, [b for b in lvl.bombs if (round(b.b, 3), b.x, b.y) not in reach])),
                                                       len(_clashes(left)))
    stats.update({"after": dict(zip(keys, after)),
                  "cubes_changed": sum(1 for n in left if (n.x, n.y, n.d) != old[id(n)]),
                  "cubes_removed": len(lvl.notes) - len(left), "bombs_removed": len(reach)})
    return raw, stats


def fix_level(lvl) -> tuple[dict | None, dict]:
    """Fix one v2 or v3 level; returns (new level JSON or None if nothing changed, stats)."""
    if lvl.version.startswith("2"):
        return _fix_level_v2(lvl)
    if not lvl.version.startswith("3"):
        return None, {"skipped": f"version {lvl.version} (v2 and v3 files only)"}
    raw = json.loads(json.dumps(lvl.raw))
    if "sliders" in raw:                                    # (files leave out every field that is 0; the passes read them all)
        raw["sliders"] = [{**{k: 0 for k in ARC_FIELDS}, **s} for s in raw["sliders"]]
    src = raw.get("colorNotes", [])
    if len(src) != len(lvl.notes):
        return None, {"skipped": "cube count does not match the file"}
    # (pair each cube with its file entry by time, colour and spot: the loader sorts the cubes)
    by_key = {_key(o.get("b", 0), o.get("c", 0), o.get("x", 0), o.get("y", 0)): o for o in src}
    if len(by_key) == len(src) and all(_key(n.b, n.c, n.x, n.y) in by_key for n in lvl.notes):
        src = [by_key[_key(n.b, n.c, n.x, n.y)] for n in lvl.notes]
    keys = ("vision", "crossovers", "blocked", "doubles", "flow_breaks", "same_way_arcs", "bombs_in_reach", "clashes")
    before = problems(lvl.notes, lvl.difficulty, lvl.njs) + (len(EL.same_way_arcs(lvl.notes, raw.get("sliders", []))),
                                                             len(EL.bombs_in_reach(lvl.notes, lvl.bombs)), len(_clashes(lvl.notes)))
    stats = {"before": dict(zip(keys, before))}
    if not any(before):
        return None, stats
    old = {id(n): (n.x, n.y, n.d) for n in lvl.notes}
    entry_of = {id(n): o for n, o in zip(lvl.notes, src)}
    left = fix_notes(list(lvl.notes), lvl.difficulty, lvl.njs)
    arcs_before = len(raw.get("sliders", []))
    EL.turn_arc_heads(left, raw.get("sliders", []))         # (an arc's first cube turned, or the one before it left out;
    arcs_removed = arcs_before - len(raw.get("sliders", []))  # an arc neither end of which can turn goes)
    kept = {id(n) for n in left}
    # a bomb where a hand reaches for its next cube goes (the cubes, not the bombs, are the level)
    reach = {(round(b.b, 3), b.x, b.y) for b, _ in EL.bombs_in_reach(left, lvl.bombs)}
    raw["bombNotes"] = [o for o in raw.get("bombNotes", []) if (round(float(o.get("b", 0)), 3), o.get("x", 0), o.get("y", 0)) not in reach]
    after = problems(left, lvl.difficulty, lvl.njs) + (len(EL.same_way_arcs(left, raw.get("sliders", []))),
                                                        len(EL.bombs_in_reach(left, [b for b in lvl.bombs if (round(b.b, 3), b.x, b.y) not in reach])),
                                                        len(_clashes(left)))
    # where each cube was -> where it is now (None: taken out)
    moved: dict = {}
    for n in lvl.notes:
        ox, oy, od = old[id(n)]
        moved[_key(n.b, n.c, ox, oy)] = (n.x, n.y, n.d) if id(n) in kept else None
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
        if h != "same" and (h[0], h[1], h[2]) != (s.get("x", 0), s.get("y", 0), s.get("d", 0)):
            s["x"], s["y"], s["d"] = h
            arcs_moved += 1
        if t != "same" and (t[0], t[1], t[2]) != (s.get("tx", 0), s.get("ty", 0), s.get("tc", 0)):
            s["tx"], s["ty"], s["tc"] = t
            arcs_moved += 1
        arcs_out.append(s)
    raw["sliders"] = arcs_out
    chains_out, chains_moved, chains_dropped = [], 0, 0
    for s in raw.get("burstSliders", []):
        h = moved.get(_key(s.get("b", 0), s.get("c", 0), s.get("x", 0), s.get("y", 0)), "same")
        if h is None:
            chains_dropped += 1
            continue
        if h != "same" and (h[0], h[1]) != (s.get("x", 0), s.get("y", 0)):
            dx, dy = h[0] - s.get("x", 0), h[1] - s.get("y", 0)
            s["x"], s["y"], s["d"] = h
            s["tx"] = min(3, max(0, s.get("tx", 0) + dx))
            s["ty"] = min(2, max(0, s.get("ty", 0) + dy))
            chains_moved += 1
        chains_out.append(s)
    raw["burstSliders"] = chains_out
    changed = sum(1 for n in left if (n.x, n.y, n.d) != old[id(n)])
    stats.update({"after": dict(zip(keys, after)),
                  "cubes_changed": changed, "cubes_removed": len(lvl.notes) - len(left),
                  "arc_ends_moved": arcs_moved, "arcs_removed": arcs_dropped + arcs_removed,
                  "chains_moved": chains_moved, "chains_removed": chains_dropped, "bombs_removed": len(reach)})
    return raw, stats


def fix_bomb_paths(song, lvl, data: dict | None, onset=None, duration: float | None = None) -> tuple[dict | None, dict]:
    """Pass 8 on the level as the passes above left it (`data`, None: the file as it is): each bomb the
    sabers swing within sabers.BLADE_CLEAR of moves to the nearest cell at the same moment a new build
    could put it in, or goes. Returns (the new level JSON, or `data` when no bomb changed; stats)."""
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
                                SB.level_blades(song, cur, onset, duration), cur.walls)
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--levels", help="comma list of difficulties (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back the level files as they were before fix_cubes")
    args = ap.parse_args(argv)
    want = set(args.levels.split(",")) if args.levels else None
    for folder in map(Path, args.songs):
        bdir = folder / BACKUP_DIR
        mpath = bdir / "manifest.json"
        man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        if args.undo:
            keep = []
            # (the level's own file: "Expert" must not also undo ExpertPlus)
            files = {l.filename for l in load_song(folder).levels if l.difficulty in want} if want else None
            for e in man.get("edited", []):
                b = bdir / e["backup"]
                if e.get("what") == "fix_cubes" and b.exists() and (files is None or e["file"] in files):
                    shutil.copy2(b, folder / e["file"])
                    b.unlink()
                    print(f"{folder.name}: put back {e['file']} as it was before fix_cubes")
                else:
                    keep.append(e)
            if man:
                man["edited"] = keep
                mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")
            continue
        song = load_song(folder)
        hear = {}                                            # (the song's onset curve, read once when a level has bombs)
        for lvl in song.levels:
            if not lvl.generated or (want and lvl.difficulty not in want):
                continue
            data, stats = fix_level(lvl)
            if lvl.bombs:
                if not hear:
                    import sabers as SB
                    hear.update(onset=SB.song_onset(song), duration=SB.song_duration(song))
                data, bstats = fix_bomb_paths(song, lvl, data, hear["onset"], hear["duration"])
                stats.update(bstats)
            print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {json.dumps(stats)}")
            if data is None or args.dry_run:
                continue
            bdir.mkdir(exist_ok=True)
            backup = bdir / (lvl.filename + SUFFIX)
            if not backup.exists():
                shutil.copy2(folder / lvl.filename, backup)
            (folder / lvl.filename).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {"info_file": song.info_path.name, "generated": []}
            ed = [e for e in man.get("edited", []) if not (e["file"] == lvl.filename and e.get("what") == "fix_cubes")]
            ed.append({"file": lvl.filename, "backup": backup.name, "what": "fix_cubes", "stats": stats,
                       "when": datetime.now().isoformat(timespec="seconds")})
            man["edited"] = ed
            mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
