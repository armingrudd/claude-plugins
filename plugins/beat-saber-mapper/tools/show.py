"""Print a level as text, bar by bar, to read it without the game.

    python tools/show.py "<song folder>" Hard [--from 16] [--bars 8]

Each hit moment is one small grid (3 rows x 4 lanes). Red (left hand) blocks are lower-case,
blue (right hand) upper-case: d/D down, u/U up, l/L left, r/R right, and for diagonals
q/Q up-left, e/E up-right, z/Z down-left, c/C down-right; o/O is a dot, * a bomb, and ? a block
with a direction the game does not know.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "skills" / "beat-saber-difficulties" / "scripts"))
from bsmap import load_song  # noqa: E402

GLYPH = "udlrqezco"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("difficulty")
    ap.add_argument("--from", dest="start", type=float, default=None, help="first beat to show (default: the first note)")
    ap.add_argument("--bars", type=int, default=8)
    args = ap.parse_args(argv)
    song = load_song(args.song)
    lv = next((x for x in song.levels if x.characteristic == "Standard" and x.difficulty == args.difficulty), None)
    if lv is None:
        have = ", ".join(x.difficulty for x in song.levels if x.characteristic == "Standard") or "none"
        sys.exit(f"no Standard {args.difficulty} level (it has: {have})")
    if args.start is not None:
        start = args.start
    else:
        start = (min(n.b for n in lv.notes) // 4) * 4 if lv.notes else 0.0
    end = start + 4 * args.bars
    moments: dict = {}
    for n in lv.notes:
        if start <= n.b < end:
            g = GLYPH[n.d] if 0 <= n.d < len(GLYPH) else "?"
            moments.setdefault(round(n.b, 3), {})[(n.x, n.y)] = g if n.c == 0 else g.upper()
    for b in lv.bombs:
        if start <= b.b < end:
            moments.setdefault(round(b.b, 3), {})[(b.x, b.y)] = "*"
    print(f"{song.folder.name} - {lv.difficulty} ({lv.filename}), beats {start:g}-{end:g}")
    keys = sorted(moments)
    if not keys:
        print("no blocks or bombs in these beats" if lv.notes or lv.bombs else "the level has no blocks or bombs")
    for i in range(0, len(keys), 12):
        row = keys[i:i + 12]
        print("  ".join(f"{b:6.2f}" for b in row))
        for y in (2, 1, 0):
            print("  ".join(" " + "".join(moments[b].get((x, y), ".") for x in range(4)) + " " for b in row))
        print()


if __name__ == "__main__":
    main()
