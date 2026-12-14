"""The patterns a human mapper used most in a song's levels, as moves for that song (the
move_defs of references/song-moves.md), so levels made again from the audio keep some of
that mapper's style: their favourite shapes, not their timing.

Usage:
    python mapper_moves.py "<song folder>" [--levels Expert,ExpertPlus] [--count 6]   # prints the moves
    python mapper_moves.py "<song folder>" --add [--from "<folder with the human levels>"]

--add adds the moves to the song's own moves file (.bsmapper/moves.json), next to the moves
already there (those from the song's video, if any), so the generator plays both: in a file with
figures as figures danced hit by hit (where no section of the file is, and mixed into a long part
danced with few figures), else as move_defs. Earlier mapper_* moves are replaced. The file is
backed up first, as it was before its first mapper_* moves (moves.before-mapper.json).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import DIFF_RANK, load_song, swing_parity  # noqa: E402

HANDS = "LR"


def flows(key) -> bool:
    """Each hand swings back and forth through the phrase (forehand, backhand, ...), as
    create_song.move_flow_notes asks of a move: a phrase where a hand swings the same way twice in a
    row (the mapper's reset) is bent by the generator, so it is no move to learn."""
    for c in (0, 1):
        seq = [dict(st)[c][2] for st in key if c in dict(st)]
        if any(swing_parity(c, a) == swing_parity(c, b) for a, b in zip(seq, seq[1:])):
            return False
    return True


def mapper_moves(song, levels: list[str] | None = None, count: int = 6) -> dict:
    """move_defs from the human Standard levels (the hardest two unless `levels` says): the
    4-hit phrases (both hands, evenly spaced, no dots, each hand swinging back and forth: flows)
    that come back most often, each one different from the others."""
    human = [lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and not lv.generated]
    if levels:
        human = [lv for lv in human if lv.difficulty in levels]
    else:
        human = sorted(human, key=lambda lv: DIFF_RANK[lv.difficulty])[-2:]
    seqs: Counter = Counter()
    for lv in human:
        steps: list = []
        for n in sorted(lv.notes, key=lambda n: n.t):
            if steps and abs(n.t - steps[-1][0]) < 0.03:
                steps[-1][1][n.c] = (n.x, n.y, n.d)
            else:
                steps.append([n.t, {n.c: (n.x, n.y, n.d)}])
        for i in range(len(steps) - 3):
            w = steps[i:i + 4]
            gaps = [b[0] - a[0] for a, b in zip(w, w[1:])]
            if max(gaps) > 1.2 or max(gaps) > 2.5 * min(gaps):
                continue
            # (dots, and off the grid: a level of Mapping Extensions puts blocks at lanes and angles of
            # 1000 and more, which no moves file takes; until 1.9.1 they were learnt, and the song's moves
            # file could no longer be read)
            if any(d == 8 or c not in (0, 1) or not (0 <= x <= 3 and 0 <= y <= 2 and 0 <= d <= 7)
                   for _, s in w for c, (x, y, d) in s.items()):
                continue
            seqs[tuple(tuple(sorted(s.items())) for _, s in w)] += 1
    picked, seen = [], []
    for key, n in seqs.most_common():
        if n < 2:
            break
        if {h for st in key for h, _ in st} != {0, 1} or not flows(key):   # both hands, flowing
            continue
        sig = frozenset(key)
        if any(len(sig & s) >= 3 for s in seen):                # too like one already picked
            continue
        picked.append((key, n))
        seen.append(sig)
        if len(picked) == count:
            break
    return {f"mapper_{i + 1}": {"about": f"a phrase the human mapper used {n} times",
                                "steps": [{HANDS[h]: list(v) for h, v in st} for st in key]}
            for i, (key, n) in enumerate(picked)}


def add_to_song(folder: Path, moves: dict, note: str) -> dict:
    """Add `moves` to the song's own moves file, next to its other moves. A file with figures gets
    them as figures danced hit by hit ({"steps": ...}: figures.figure_from_spec), named by no
    section: they are danced where no section of the file is, and mixed into a long part danced with
    few figures (figures.plan_bars). A file without figures gets them as move_defs, picked from with
    its other moves ("moves" keeps a readable order for the user). (Until 1.9.1 a file with figures
    got them as move_defs too, which only a file without figures dances: they were never danced.)
    The file is backed up first as it was before its first mapper_* moves; a later run keeps that
    backup (until 1.9.1 each run copied the file over it, the earlier run's moves and all)."""
    path = folder / ".bsmapper" / "moves.json"
    path.parent.mkdir(exist_ok=True)
    backup = path.with_name("moves.before-mapper.json")
    if path.exists():
        m = json.loads(path.read_text(encoding="utf-8"))
        had = any(k.startswith("mapper_") for key in ("move_defs", "figures") for k in (m.get(key) or {}))
        if not had or not backup.exists():
            shutil.copy2(path, backup)
    else:
        m = {"move_defs": {}}
    defs = {k: v for k, v in (m.get("move_defs") or {}).items() if not k.startswith("mapper_")}
    figs = {k: v for k, v in (m.get("figures") or {}).items() if not k.startswith("mapper_")}
    if m.get("figures"):                                # (a file with figures dances only figures: song_moves)
        m["figures"] = {**figs, **{k: {"about": v.get("about", ""), "steps": v["steps"]} for k, v in moves.items()}}
        own = [x for x in m.get("moves") or [] if x in defs]
        for key, keep in (("move_defs", defs), ("moves", own)):     # (an earlier run's mapper_* move_defs go)
            if keep:
                m[key] = keep
            else:
                m.pop(key, None)
    else:
        m["move_defs"] = {**defs, **moves}
        own = [x for x in (m.get("moves") or list(m["move_defs"])) if not x.startswith("mapper_") and x in m["move_defs"]]
        mine = list(moves)
        seq = []
        for i in range(max(len(own), len(mine))):
            if i < len(own):
                seq.append(own[i])
            if i < len(mine):
                seq.append(mine[i])
        m["moves"] = seq
    m["moves_from_map"] = note
    path.write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--levels", help="human levels to learn from (default: the hardest two)")
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--from", dest="source", help="folder holding the human levels, if not the song itself")
    ap.add_argument("--add", action="store_true", help="mix them into the song's own moves file")
    args = ap.parse_args(argv)
    src = load_song(args.source or args.song)
    moves = mapper_moves(src, args.levels.split(",") if args.levels else None, args.count)
    if not moves:
        print(json.dumps({"moves": {}, "note": "no human level with repeated phrases"}))
        return 0
    if args.add:
        add_to_song(Path(args.song), moves, "mapper_* moves: the phrases the human mapper used most, mixed in with the song's own moves")
    print(json.dumps({"moves": moves, "added": bool(args.add)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
