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
  5. An arc whose two cubes swing the same way (down, arc, down) gets its first cube turned, or
     the single cube before it left out (elements.turn_arc_heads, as a new build does).
  6. A bomb in the middle or top row where a hand reaches up for a cube in that row a lane from
     it, up to 1.2 s later (elements.in_reach), is taken out.
Arcs and chains move with their cubes (an arc's head or tail, a chain's head and its links).
A cube with no free spot left is taken out, together with an arc or chain that starts or ends on
it. Walls are not touched: run fix_walls.py --generated afterwards if check.py reports walls.

Only *.generated.dat levels (human mappers' levels are theirs; there these are warnings).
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
from bsmap import blocked_entry, clear_entry_sides, entry_window, load_song  # noqa: E402
import placement as PL  # noqa: E402
import elements as EL  # noqa: E402

BACKUP_DIR = ".bsmapper"
SUFFIX = ".before-fix_cubes"
EPS = 1e-3


def problems(notes, diff, njs) -> tuple[int, int, int, int]:
    """(vision blocks, quick crossovers, blocked swings, crossed or stacked two-hand hits)."""
    return (len(PL.vision_blocks(notes, PL.VISION_S[diff])), len(PL.crossovers(notes, PL.CROSS_S[diff])),
            len(blocked_entry(notes, entry_window(njs))), len(_bad_doubles(notes)))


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


def fix_notes(notes, diff, njs) -> list:
    """Run the build's passes until the four rules hold (or six rounds). Returns the notes left."""
    notes = sorted(notes, key=lambda n: n.t)
    keep_doubles(notes, diff)
    for _ in range(6):
        PL.clear_vision(notes, diff)
        PL.clear_crossings(notes, diff)
        _fix_doubles(notes)
        clear_entry_sides(notes, entry_window(njs))
        if not any(problems(notes, diff, njs)):
            break
    return notes


def _key(b, c, x, y):
    return (round(b, 3), c, x, y)


def fix_level(lvl) -> tuple[dict | None, dict]:
    """Fix one v3 level; returns (new level JSON or None if nothing changed, stats)."""
    if not lvl.version.startswith("3"):
        return None, {"skipped": f"version {lvl.version} (only v3 files are generated)"}
    raw = json.loads(json.dumps(lvl.raw))
    src = raw.get("colorNotes", [])
    if len(src) != len(lvl.notes):
        return None, {"skipped": "cube count does not match the file"}
    keys = ("vision", "crossovers", "blocked", "doubles", "same_way_arcs", "bombs_in_reach")
    before = problems(lvl.notes, lvl.difficulty, lvl.njs) + (len(EL.same_way_arcs(lvl.notes, raw.get("sliders", []))),
                                                             len(EL.bombs_in_reach(lvl.notes, lvl.bombs)))
    stats = {"before": dict(zip(keys, before))}
    if not any(before):
        return None, stats
    old = {id(n): (n.x, n.y, n.d) for n in lvl.notes}
    entry_of = {id(n): o for n, o in zip(lvl.notes, src)}
    left = fix_notes(list(lvl.notes), lvl.difficulty, lvl.njs)
    EL.turn_arc_heads(left, raw.get("sliders", []))         # (an arc's first cube turned, or the one before it left out)
    kept = {id(n) for n in left}
    # a bomb where a hand reaches for its next cube goes (the cubes, not the bombs, are the level)
    reach = {(round(b.b, 3), b.x, b.y) for b, _ in EL.bombs_in_reach(left, lvl.bombs)}
    raw["bombNotes"] = [o for o in raw.get("bombNotes", []) if (round(float(o.get("b", 0)), 3), o.get("x", 0), o.get("y", 0)) not in reach]
    after = problems(left, lvl.difficulty, lvl.njs) + (len(EL.same_way_arcs(left, raw.get("sliders", []))),
                                                        len(EL.bombs_in_reach(left, [b for b in lvl.bombs if (round(b.b, 3), b.x, b.y) not in reach])))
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
                  "arc_ends_moved": arcs_moved, "arcs_removed": arcs_dropped,
                  "chains_moved": chains_moved, "chains_removed": chains_dropped, "bombs_removed": len(reach)})
    return raw, stats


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
        for lvl in song.levels:
            if not lvl.generated or (want and lvl.difficulty not in want):
                continue
            data, stats = fix_level(lvl)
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
