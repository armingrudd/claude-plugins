"""Fix walls in human-made levels that cover blocks, so the level plays right in the unmodded game.

Usage:
    python fix_walls.py <song folder> [<song folder> ...] [--levels Normal,Hard] [--keep-mod-walls] [--dry-run]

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

Each changed level file is first copied to <song>/.bsmapper/<file>.original; restore.py puts it back.
Levels this tool generated (*.generated.dat) are left alone unless --generated is given;
--only-generated fixes those and leaves every human level as it is. Works on
v2, v3 and v4 level files.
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
from bsmap import WALL_REACH_S, entry_cells, load_song, mod_positioned, wall_covers, wall_keeps_out

HIDE_S = 1.0      # a wall in a block's cell must be gone this long before the block arrives (check.py: 1 s)
HIDE_PAD_S = 0.03 # ... plus this, so a cut wall never ends exactly HIDE_S before (rounding)
GAP_S = 0.2       # ...and may come back this long after it
MIN_PIECE = 0.5   # beats; shorter leftover pieces of a cut wall are dropped
SIDE_S = 0.2      # a wall beside a block on its swing's side is cut this long before and after it
EDGE_S = 0.005    # a block this close to the edge of those windows is outside them (a wall already cut
                  # there starts or ends exactly on the edge: it must not be cut again on the next run)
REACH_PAD_S = 0.01  # a wall cut for a block out of reach ends this much more than WALL_REACH_S from it


def bpm_at(beat: float, song, changes) -> float:
    bpm = song.bpm
    for cb, cbpm in changes or []:
        if cb > beat:
            break
        bpm = cbpm
    return bpm


def fix_level(song, lvl, keep_mod: bool) -> tuple[list[dict] | None, dict]:
    song.timeline(lvl)
    v2 = lvl.version.startswith("2")
    tkey, dkey = ("_time", "_duration") if v2 else ("b", "d")
    stats = {"mod_walls_removed": 0, "walls_cut": 0, "walls_removed_by_cuts": 0, "pieces_added": 0,
             "walls_cut_for_reach": 0}
    out = []
    for w in lvl.walls:
        x0, x1 = sorted((w.x, w.x + w.w))
        in_lanes = x0 < 4 and x1 > 0     # where the unmodded game draws it
        if not keep_mod and mod_positioned(w.src) and in_lanes:
            stats["mod_walls_removed"] += 1
            continue
        # a block in its cells while it passes, or up to HIDE_S after it (hidden right behind it)
        covered = [n for n in lvl.notes if wall_covers(w, n.x, n.y) and w.t - GAP_S + EDGE_S < n.t <= w.t_end + HIDE_S]
        beside = [n for n in lvl.notes if w.t - SIDE_S + EDGE_S < n.t < w.t_end + SIDE_S - EDGE_S
                  and any(wall_covers(w, cx, cy) for cx, cy in entry_cells(n.x, n.y, n.d))]
        # a block the wall keeps the player from reaching (beyond a middle-lane wall, above a crouch wall)
        kept_out = [n for n in lvl.notes if wall_keeps_out(w, n)]
        if not covered and not beside and not kept_out:
            out.append(w.src)      # no block passes through it: leave the mapper's wall as it is
            continue
        # windows (in beats) where this wall must not be
        blocks = []
        for n in covered:
            bps = bpm_at(n.b, song, lvl.bpm_changes) / 60.0
            blocks.append((n.b - (HIDE_S + HIDE_PAD_S) * bps, n.b + GAP_S * bps))
        for n in beside:
            bps = bpm_at(n.b, song, lvl.bpm_changes) / 60.0
            blocks.append((n.b - SIDE_S * bps, n.b + SIDE_S * bps))
        for n in kept_out:
            bps = bpm_at(n.b, song, lvl.bpm_changes) / 60.0
            blocks.append((n.b - (WALL_REACH_S + REACH_PAD_S) * bps, n.b + (WALL_REACH_S + REACH_PAD_S) * bps))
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
    changed = stats["mod_walls_removed"] or stats["walls_cut"]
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
    ap.add_argument("--undo", action="store_true", help="put back the original level files this tool changed (generated levels stay)")
    args = ap.parse_args(argv)
    want = set(args.levels.split(",")) if args.levels else None
    if args.undo:
        for folder in map(Path, args.songs):
            # (the level's own file: "Expert" must not also undo ExpertPlus)
            files = {l.filename for l in load_song(folder).levels if l.difficulty in want} if want else None
            for line in restore.undo_edits(folder, "fix_walls", files, legacy="fix_walls"):
                print(line)
        return
    for folder in map(Path, args.songs):
        song = load_song(folder)
        for lvl in song.levels:
            if (lvl.generated and not (args.generated or args.only_generated)) or (args.only_generated and not lvl.generated) \
                    or (want and lvl.difficulty not in want):
                continue
            walls, stats = fix_level(song, lvl, args.keep_mod_walls)
            if walls is None:
                continue
            print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty} ({lvl.filename}): {json.dumps(stats)}")
            if args.dry_run:
                continue
            restore.record_edit(folder, lvl.filename, "fix_walls", ".original", stats, song.info_path.name, legacy="fix_walls")
            data = copy.deepcopy(lvl.raw)
            if lvl.version.startswith("4"):                  # moments + a table of shapes
                table, moments = {}, []
                for o in walls:
                    key = tuple(o.get(k, 0) for k in ("x", "y", "d", "w", "h"))
                    moments.append({"b": o.get("b", 0), "r": o.get("r", 0), "i": table.setdefault(key, len(table))})
                data["obstacles"] = moments
                data["obstaclesData"] = [dict(zip(("x", "y", "d", "w", "h"), key)) for key in table]
            else:
                data["_obstacles" if lvl.version.startswith("2") else "obstacles"] = walls
            (folder / lvl.filename).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
