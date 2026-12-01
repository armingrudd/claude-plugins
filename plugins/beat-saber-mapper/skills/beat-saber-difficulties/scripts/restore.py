"""Undo generate.py / create_song.py --into / fix_walls.py / fix_arcs.py / fix_cubes.py / fix_timing.py:
remove the generated levels, put the original Info.dat back, and put back the original of any level
file those tools changed in place.

Usage:
    python restore.py <song folder> [<song folder> ...]

The song's own files in .bsmapper (its moves, look and lyrics) stay, and so do the records other
tools undo themselves: a merge (merge.json and the player data backup, for unmerge.py), an evened
ladder (ladder-<time>/, ladder.py --undo) and a swapped recording (audio-swap-pending/,
swap_audio.py --undo or --finish). While a ladder or a swap is still waiting, undo that first.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

BACKUP_DIR = ".bsmapper"
KEEP = {"moves.json", "look.json", "lyrics.lrc", "merge.json"}   # the song's own files, and the merge's record


def restore(folder: Path) -> str:
    bdir = folder / BACKUP_DIR
    man_path = bdir / "manifest.json"
    if not man_path.exists():
        return f"{folder.name}: nothing to restore"
    if any(p.is_dir() for p in bdir.glob("ladder-*")):
        return f"{folder.name}: its ladder was evened (ladder.py) after: run ladder.py --undo first, then restore.py"
    if (bdir / "audio-swap-pending").exists():
        return f"{folder.name}: a swapped recording is waiting (swap_audio.py): --undo or --finish it first"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    removed, put_back = [], []
    # levels changed in place (fix_walls.py, fix_cubes.py, ...): a file changed by several tools
    # has several backups, so the oldest goes back last (the file as it was before any of them)
    for e in sorted(man.get("edited", []), key=lambda e: e.get("when", ""), reverse=True):
        src = bdir / e["backup"]
        if src.exists():
            shutil.copy2(src, folder / e["file"])
            if e["file"] not in put_back:
                put_back.append(e["file"])
    for g in man.get("generated", []):
        p = folder / g["file"]
        if p.exists() and p.parent == folder:
            p.unlink()
            removed.append(g["file"])
    orig = bdir / "Info.dat.original"
    if orig.exists():
        shutil.copy2(orig, folder / man.get("info_file", "Info.dat"))
    # what these tools wrote goes (backups, the manifest); the song's own files and every folder
    # (another tool's record) stay
    for p in list(bdir.iterdir()):
        if p.is_file() and p.name not in KEEP:
            p.unlink()
    if not any(bdir.iterdir()):
        bdir.rmdir()
    back = f", put back the original {', '.join(put_back)}" if put_back else ""
    return f"{folder.name}: restored Info.dat, removed {', '.join(removed) or 'no files'}{back}"


if __name__ == "__main__":
    if len(sys.argv) < 2 or any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        sys.exit(0 if len(sys.argv) >= 2 else 2)
    for a in sys.argv[1:]:
        print(restore(Path(a)))
