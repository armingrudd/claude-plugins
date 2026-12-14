"""Fix walls in human-made levels that cover blocks, so the level plays right in the unmodded game.

Usage:
    python fix_walls.py <song folder> [<song folder> ...] [--levels Normal,Hard] [--keep-mod-walls] [--generated]
                        [--only-generated] [--strict] [--dry-run] [--undo [--force]]

What it changes (blocks, arcs, bombs and lights are never touched):
  1. Walls placed by the Noodle Extensions / Mapping Extensions mods ("wall art"). The unmodded game
     ignores where the mod would put them and draws them at their plain lane instead, usually right
     across the lanes the player is cutting in. Those that land in the four lanes are removed
     (skip with --keep-mod-walls); ones that land far outside the lanes are harmless and stay.
  2. A wall that covers a block's cell while the block passes, or until just before it (the block
     would come out from right behind it), is cut: it ends HIDE_S before the
     block arrives (so the block is not hidden behind it) and starts again GAP_S after the block.
     Pieces shorter than MIN_PIECE beats are dropped.
  3. A wall right beside a block on the side its swing comes from (a "->" block with a wall on its
     left: the saber would have to come through the wall) is cut SIDE_S around that block.
  4. A wall that keeps the player from reaching a block (a crouch wall over a block in the middle or top
     row; a one-lane wall in a middle lane with the block in its lane or beyond it) is cut
     WALL_REACH_S around that block (bsmap.wall_keeps_out: what check.py and the preview mark).
  5. A hot start, in a level this plugin made and with --strict in every level: a wall to dodge (over a
     middle lane at head height) that starts before HOT_S (the ranking criteria's 1.5 s; check.py) goes
     when it is over by HOT_KEEP_S (the 2 s the mapping wiki plans), else it starts at HOT_KEEP_S. Blocks
     and bombs that early are only listed: the song needs a lead-in for those (swap_audio.py --lead-in).

Each changed level file is first copied to <song>/.bsmapper/<file>.original; --undo (or restore.py)
puts it back; --undo never over a change made after it (by another tool, or by hand in an editor:
until 1.9.1 a hand edit was put back over without a word), unless --force, which loses that change.
The windows are measured in seconds around each block, on the level's own clock (its tempo changes,
the song's tempo regions).
Levels this tool generated (*.generated.dat) are left alone unless --generated is given;
--only-generated fixes those and leaves every human level as it is. Works on
v2, v3 and v4 level files (a v4 wall keeps its custom data, a piece cut from it too).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import restore  # noqa: E402
from bsmap import WALL_REACH_S, Wall, entry_cells, load_song, mod_positioned, wall_covers, wall_keeps_out

HIDE_S = 1.0      # a wall in a block's cell must be gone this long before the block arrives (check.py: 1 s)
HIDE_PAD_S = 0.03 # ... plus this, so a cut wall never ends exactly HIDE_S before (rounding)
GAP_S = 0.2       # ...and may come back this long after it
MIN_PIECE = 0.5   # beats; shorter leftover pieces of a cut wall are dropped
SIDE_S = 0.2      # a wall beside a block on its swing's side is cut this long before and after it
EDGE_S = 0.005    # a block this close to the edge of those windows is outside them (a wall already cut
                  # there starts or ends exactly on the edge: it must not be cut again on the next run)
REACH_PAD_S = 0.01  # a wall cut for a block out of reach ends this much more than WALL_REACH_S from it
HOT_S = 1.5       # (s) nothing to hit or dodge sooner (the ranking criteria; check.py's hot start)
HOT_KEEP_S = 2.0  # (s) a wall to dodge that starts sooner and lasts past this starts here (the wiki plans 2 s)


def _beat_at(song, lvl, sec: float, near: float) -> float:
    """The level's beat at `sec` seconds on its own clock (its tempo changes, the song's tempo regions),
    found by halving, from `near` (a beat close to it) outwards."""
    to_sec = lambda b: song.beat_to_sec(b, lvl.bpm_changes)  # noqa: E731
    lo = hi = near
    step = 1.0
    for _ in range(64):                                     # (a bracket: lo at or before sec, hi at or after it)
        if to_sec(lo) <= sec:
            break
        lo, step = lo - step, step * 2.0
    step = 1.0
    for _ in range(64):
        if to_sec(hi) >= sec:
            break
        hi, step = hi + step, step * 2.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if to_sec(mid) < sec else (lo, mid)
    return round((lo + hi) / 2.0, 4)


V4_ROW = ("x", "y", "d", "w", "h")        # a v4 wall's shape row (obstaclesData) ...
V4_ROW_REST, V4_MOMENT_REST = "_row_rest", "_moment_rest"   # ... the rest of its row and of its moment (custom data)


def _v4_extras(lvl) -> None:
    """Give each wall of a v4 level (Wall.src: the moment's beat and lane with its shape) the rest of its
    own moment and shape row from the file, so a wall written back, or each piece cut from it, keeps them.
    The walls are paired with the file's by beat, lane and shape, in file order (the loader keeps that
    order among equal ones)."""
    rows = lvl.raw.get("obstaclesData", [])
    free: dict = {}
    for o in lvl.raw.get("obstacles", []):
        i = o.get("i", 0)
        m = rows[i] if isinstance(i, int) and 0 <= i < len(rows) else {}
        key = (float(o.get("b", 0)), o.get("r", 0)) + tuple(m.get(k, 0) for k in V4_ROW)
        free.setdefault(key, []).append(({k: v for k, v in o.items() if k not in ("b", "r", "i")},
                                         {k: v for k, v in m.items() if k not in V4_ROW}))
    for w in lvl.walls:
        src = w.src or {}
        q = free.get((float(w.b), src.get("r", 0)) + tuple(src.get(k, 0) for k in V4_ROW))
        if q:
            o_rest, row_rest = q.pop(0)
            if o_rest or row_rest:
                w.src = {**src, V4_MOMENT_REST: o_rest, V4_ROW_REST: row_rest}


def fix_level(song, lvl, keep_mod: bool) -> tuple[list[dict] | None, dict]:
    import music_walls as MW
    song.timeline(lvl)
    v2 = lvl.version.startswith("2")
    tkey, dkey = ("_time", "_duration") if v2 else ("b", "d")
    stats = {"mod_walls_removed": 0, "walls_cut": 0, "walls_removed_by_cuts": 0, "pieces_added": 0,
             "walls_cut_for_reach": 0, "hot_start_walls_removed": 0, "hot_start_walls_moved": 0}
    out = []
    for w in lvl.walls:
        x0, x1 = sorted((w.x, w.x + w.w))
        in_lanes = x0 < 4 and x1 > 0     # where the unmodded game draws it
        if not keep_mod and mod_positioned(w.src) and in_lanes:
            stats["mod_walls_removed"] += 1
            continue
        if lvl.strict and MW._moving(w) and w.t < HOT_S:     # (a hot start: pass 5)
            if w.t_end <= HOT_KEEP_S + 1e-6:
                stats["hot_start_walls_removed"] += 1
                continue
            b0 = _beat_at(song, lvl, HOT_KEEP_S, w.b + w.d)
            o = copy.deepcopy(w.src)
            o[tkey], o[dkey] = b0, round(w.b + w.d - b0, 4)
            w = Wall(b0, w.x, w.y, w.b + w.d - b0, w.w, w.h, HOT_KEEP_S, w.t_end, o)
            stats["hot_start_walls_moved"] += 1
        # a block in its cells while it passes, or up to HIDE_S after it (hidden right behind it)
        covered = [n for n in lvl.notes if wall_covers(w, n.x, n.y) and w.t - GAP_S + EDGE_S < n.t <= w.t_end + HIDE_S]
        beside = [n for n in lvl.notes if w.t - SIDE_S + EDGE_S < n.t < w.t_end + SIDE_S - EDGE_S
                  and any(wall_covers(w, cx, cy) for cx, cy in entry_cells(n.x, n.y, n.d))]
        # a block the wall keeps the player from reaching (beyond a middle-lane wall, above a crouch wall)
        kept_out = [n for n in lvl.notes if wall_keeps_out(w, n)]
        if not covered and not beside and not kept_out:
            out.append(w.src)      # no block passes through it: leave the mapper's wall as it is (or as pass 5 left it)
            continue
        # windows where this wall must not be: in seconds around the block, as check.py and the preview
        # judge them, turned into beats on the level's own clock (until 1.9.1 by the tempo of the level's
        # own tempo changes only: in a song whose tempo regions change it, the cut missed its window)
        win = [(n, HIDE_S + HIDE_PAD_S, GAP_S) for n in covered] + [(n, SIDE_S, SIDE_S) for n in beside] \
            + [(n, WALL_REACH_S + REACH_PAD_S, WALL_REACH_S + REACH_PAD_S) for n in kept_out]
        blocks = [(_beat_at(song, lvl, n.t - before, n.b), _beat_at(song, lvl, n.t + after, n.b)) for n, before, after in win]
        pieces, start, end = [], w.b, w.b + w.d
        for b0, b1 in sorted(blocks):
            if b0 > start:
                pieces.append((start, min(b0, end)))
            start = max(start, b1)
        if start < end:
            pieces.append((start, end))
        pieces = [(a, b) for a, b in pieces if b - a >= MIN_PIECE]
        if len(pieces) == 1 and abs(pieces[0][0] - w.b) < 1e-3 and abs(pieces[0][1] - (w.b + w.d)) < 1e-3:
            out.append(w.src)      # (the windows fall outside it: nothing to cut)
            continue
        stats["walls_cut"] += 1
        stats["walls_cut_for_reach"] += bool(kept_out)
        if not pieces:
            stats["walls_removed_by_cuts"] += 1
        stats["pieces_added"] += max(len(pieces) - 1, 0)
        for a, b in pieces:
            o = copy.deepcopy(w.src)
            o[tkey], o[dkey] = round(a, 4), round(b - a, 4)
            out.append(o)
    changed = stats["mod_walls_removed"] or stats["walls_cut"] or stats["hot_start_walls_removed"] or stats["hot_start_walls_moved"]
    if lvl.strict:
        early = sum(1 for n in lvl.notes if n.t < HOT_S) + sum(1 for b in lvl.bombs if b.t < HOT_S)
        if early:
            stats["blocks_and_bombs_before_hot_start"] = early   # (listed only: a lead-in, swap_audio.py --lead-in)
    return (out if changed else None), stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--levels", help="comma list of difficulties (default: all)")
    ap.add_argument("--keep-mod-walls", action="store_true", help="do not remove Noodle/Mapping Extensions walls")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--generated", action="store_true", help="also fix levels this plugin generated")
    ap.add_argument("--only-generated", action="store_true",
                    help="fix only the levels this plugin generated (human levels' hidden and side walls are style)")
    # (until 1.9.1 this said "generated levels stay", from when the tool changed none: it puts back every file
    # it changed, as each fixer's --undo does, and the levels stay in the song: restore.py takes out added ones)
    ap.add_argument("--undo", action="store_true",
                    help="put back the level files this tool changed (generated ones too) as they were before it "
                         "(not over a change made after it: see --force)")
    ap.add_argument("--force", action="store_true",
                    help="with --undo: put the files back also over a change made after this tool's (by another "
                         "tool, or by hand in an editor): that change is lost")
    ap.add_argument("--strict", action="store_true",
                    help="also mend a hot start in human levels (a wall to dodge in the first 1.5 s; pass 5), as in the "
                         "levels this plugin made")
    args = ap.parse_args(argv)
    if args.force and not args.undo:
        sys.exit("--force goes with --undo only.")
    import bsmap
    bsmap.STRICT_ALL = bool(args.strict)                # (each run its own: never left on for a later one)
    want = set(args.levels.split(",")) if args.levels else None
    if args.undo:
        for folder in map(Path, args.songs):
            # (the level's own file: "Expert" must not also undo ExpertPlus)
            files = {l.filename for l in load_song(folder).levels if l.difficulty in want} if want else None
            for line in restore.undo_edits(folder, "fix_walls", files, legacy="fix_walls", force=args.force):
                print(line)
        return
    for folder in map(Path, args.songs):
        song = load_song(folder)
        for lvl in song.levels:
            if (lvl.generated and not (args.generated or args.only_generated)) or (args.only_generated and not lvl.generated) \
                    or (want and lvl.difficulty not in want):
                continue
            if lvl.version.startswith("4"):
                _v4_extras(lvl)
            walls, stats = fix_level(song, lvl, args.keep_mod_walls)
            if stats.get("blocks_and_bombs_before_hot_start"):
                print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {stats['blocks_and_bombs_before_hot_start']} "
                      f"blocks or bombs in the first {HOT_S} s (a hot start this tool does not mend: give the song a "
                      f"lead-in, swap_audio.py --lead-in)")
            if walls is None:
                continue
            print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty} ({lvl.filename}): {json.dumps(stats)}")
            if args.dry_run:
                continue
            restore.record_edit(folder, lvl.filename, "fix_walls", ".original", stats, song.info_path.name, legacy="fix_walls")
            data = copy.deepcopy(lvl.raw)
            if lvl.version.startswith("4"):                  # moments + a table of shapes
                # (each wall with the rest of its own moment and shape, custom data too: until 1.9.1 only the
                # fields above were written back, and every wall's custom data was lost)
                table, rows, moments = {}, [], []
                for o in walls:
                    row = {**{k: o.get(k, 0) for k in V4_ROW}, **o.get(V4_ROW_REST, {})}
                    key = json.dumps(row, sort_keys=True)
                    if key not in table:
                        table[key] = len(rows)
                        rows.append(row)
                    moments.append({"b": o.get("b", 0), "r": o.get("r", 0), "i": table[key], **o.get(V4_MOMENT_REST, {})})
                data["obstacles"] = moments
                data["obstaclesData"] = rows
            else:
                data["_obstacles" if lvl.version.startswith("2") else "obstacles"] = walls
            (folder / lvl.filename).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            restore.record_left(folder, lvl.filename, "fix_walls", legacy="fix_walls")   # (the file as left: --undo sees a later hand edit)


if __name__ == "__main__":
    sys.exit(main())
