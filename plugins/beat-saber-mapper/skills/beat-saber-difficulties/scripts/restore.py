"""Undo generate.py / create_song.py --into / fix_walls.py / fix_arcs.py / fix_cubes.py: remove the generated levels, put the
original Info.dat back, and put back the original of any level file those tools changed in place.

Usage:
    python restore.py <song folder> [<song folder> ...]
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

BACKUP_DIR = ".bsmapper"


def restore(folder: Path) -> str:
    bdir = folder / BACKUP_DIR
    man_path = bdir / "manifest.json"
    if not man_path.exists():
        return f"{folder.name}: nothing to restore"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    removed, put_back = [], []
    # levels changed in place (fix_walls.py, fix_cubes.py): a file changed by both has two
    # backups, so the oldest goes back last (the file as it was before any of them)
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
    moves = bdir / "moves.json"                     # the song's own moves are yours, not a backup: keep them
    kept = moves.read_bytes() if moves.exists() else None
    shutil.rmtree(bdir)
    if kept is not None:
        bdir.mkdir()
        moves.write_bytes(kept)
    back = f", put back the original {', '.join(put_back)}" if put_back else ""
    return f"{folder.name}: restored Info.dat, removed {', '.join(removed) or 'no files'}{back}"


if __name__ == "__main__":
    if len(sys.argv) < 2 or any(a in ("-h", "--help") for a in sys.argv[1:]):
        sys.exit(__doc__ if len(sys.argv) < 2 else print(__doc__))
    for a in sys.argv[1:]:
        print(restore(Path(a)))
