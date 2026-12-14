"""Undo merge.py: put the original song folders back and move the scores back to them.

Usage:
    python unmerge.py "<merged song folder>"

PlayerData.dat (and its .bak) is first copied to the merged folder's
.bsmapper/playerdata-before-unmerge. Then each score of the merged song is moved back to its
own version, with the plays and records set on it since the merge:
- a Standard level's to the level of the version it was made from (merge.json says which);
- the other modes' (One Saber, No Arrows, ...) to the base version, whose levels those are;
- the favourite to the versions that were favourites before the merge (the base version when
  that is not known).
A score with nowhere to go stays under the merged song's id: one of a level the merged song got
after the merge, or one whose place already holds a score. Nothing is lost: the merged folder is
moved aside to the archive, not deleted, and its scores come back if it is put back.
A merged song made in one of the originals' folders (merge.py until 1.9.0, when its name was that
version's) is moved aside first. A merge made with --out moved no originals: there is nothing to
put back. A merge that stopped half way (its merge.json says "complete": false) is put back as far
as it went. An unmerge that stops half way (a folder held open) puts back what it did before the stop:
PlayerData.dat and every folder as they were.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from merge import game_running, record_problem  # noqa: E402


def move_back(data: dict, man: dict, merged_id: str, base_id: str, favs_before: set) -> tuple[int, int]:
    """Move the merged song's scores in one PlayerData file back to the original versions (see
    above). Returns (moved, stayed)."""
    back = {(m[2], m[3]): (m[0], m[1]) for m in man.get("score_moves", [])}
    moved = stayed = 0
    for player in data.get("localPlayers", []):
        stats = player.get("levelsStatsData", [])
        taken = {(s.get("levelId"), s.get("difficulty"), s.get("beatmapCharacteristicName", "Standard"))
                 for s in stats if s.get("levelId") != merged_id}
        for st in stats:
            if st.get("levelId") != merged_id:
                continue
            mode = st.get("beatmapCharacteristicName", "Standard")
            to = back.get((merged_id, st.get("difficulty"))) if mode == "Standard" else (base_id, st.get("difficulty"))
            if to is None or (to[0], to[1], mode) in taken:
                stayed += 1
                continue
            st["levelId"], st["difficulty"] = to
            taken.add((to[0], to[1], mode))
            moved += 1
        if "favoritesLevelIds" in player:
            favs = []
            for f in player["favoritesLevelIds"]:
                for g in (sorted(favs_before) or [base_id]) if f == merged_id else [f]:
                    if g not in favs:
                        favs.append(g)
            player["favoritesLevelIds"] = favs
    return moved, stayed


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if game_running():
        sys.exit("Close Beat Saber first.")
    folder = Path(sys.argv[1])
    man_path = folder / ".bsmapper" / "merge.json"
    if not man_path.exists():
        sys.exit("This folder was not made by merge.py.")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if not man.get("originals"):
        # (until 1.9.1 an IndexError, after nothing was changed)
        sys.exit("This merge moved no original folders (made with --out, or stopped before it moved any): there is "
                 "nothing to put back. Delete the merged folder if you do not want it.")
    why = record_problem(folder.resolve().parent, man)
    if why:                                             # (until 1.9.3 followed: a crafted record moved folders anywhere)
        sys.exit(f"{folder.name}: {why}; nothing moved.")
    here = str(folder.resolve()).casefold()
    todo = []
    for o in man["originals"]:
        src, dst = Path(o["archived_to"]), Path(o["from"])
        if man.get("complete") is False and dst.exists() and not src.exists():
            continue                                        # (a merge that stopped before it moved this one)
        if dst.exists() and str(dst.resolve()).casefold() != here:
            sys.exit(f"{dst} already exists; not overwriting.")
        if not src.exists():
            sys.exit(f"Archived folder {src} is missing.")
        todo.append(o)
    pd = man.get("playerdata", {})
    moved = stayed = 0
    # all or nothing: a step that stops (a folder held open, a full disk) puts back what the steps before it did,
    # PlayerData.dat as it was and every folder where it was, before the stop goes on (until 1.9.1 a stop half way
    # left some originals back and some archived, the merged folder aside: a state unmerge.py then refused)
    pd_was, copies, parked, back = {}, [], None, []
    saved = folder / ".bsmapper" / "playerdata-before-unmerge"
    made_saved = not saved.exists()
    try:
        if pd.get("path"):
            pd_path = Path(pd["path"])
            merged_id = man["score_moves"][0][2] if man.get("score_moves") else f"custom_level_{folder.name}"
            base_name = man.get("report", {}).get("base") or Path(man["originals"][0]["from"]).name
            old_ids = {f"custom_level_{Path(o['from']).name}" for o in man["originals"]}
            favs_before: set = set()
            before = folder / ".bsmapper" / "playerdata-backup" / pd_path.name     # (merge.py's copy)
            if before.exists():
                for player in json.loads(before.read_text(encoding="utf-8-sig")).get("localPlayers", []):
                    favs_before |= set(player.get("favoritesLevelIds", [])) & old_ids
            files = [p for p in (pd_path, pd_path.with_name(pd_path.name + ".bak")) if p.exists()]
            saved.mkdir(parents=True, exist_ok=True)
            for p in files:
                if not (saved / p.name).exists():  # (a copy from an earlier try is from before any change)
                    shutil.copy2(p, saved / p.name)
                    copies.append(p.name)
            for p in files:
                st = p.stat()
                pd_was[p] = (p.read_bytes(), (st.st_atime_ns, st.st_mtime_ns))
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                m, s = move_back(data, man, merged_id, f"custom_level_{base_name}", favs_before)
                if p == pd_path:
                    moved, stayed = m, s
                p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        # park the merged folder in the archive (outside CustomLevels, so the game won't list it), first: it can sit
        # in an original's folder (until 1.9.1 unmerge.py then refused for good)
        keep = Path(man["originals"][0]["archived_to"]).parent / (folder.name + " (unmerged)")
        if keep.exists():
            keep = keep.with_name(f"{keep.name} {datetime.now():%Y%m%d-%H%M%S}")
        shutil.move(str(folder), str(keep))
        parked = keep
        for o in todo:
            shutil.move(o["archived_to"], o["from"])
            back.append(o)
    except BaseException:
        for o in reversed(back):
            shutil.move(o["from"], o["archived_to"])
        if parked is not None:
            shutil.move(str(parked), str(folder))
        for p, (data, times) in pd_was.items():
            p.write_bytes(data)
            os.utime(p, ns=times)
        for n in copies:
            (saved / n).unlink(missing_ok=True)
        if made_saved and saved.is_dir() and not any(saved.iterdir()):
            saved.rmdir()
        raise
    print(f"Restored {len(todo)} original folders. The merged folder was moved aside to '{keep}' "
          "(delete it when you're happy).")
    if pd.get("path"):
        print(f"Scores: {moved} moved back" + (f", {stayed} stay under the merged song's id" if stayed else "")
              + ". PlayerData.dat as it was before this is in the merged folder's .bsmapper/playerdata-before-unmerge.")
    else:
        print("PlayerData.dat was not changed by the merge, so it is not changed now either.")


if __name__ == "__main__":
    main()
