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
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from merge import game_running  # noqa: E402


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
    for o in man["originals"]:
        src, dst = Path(o["archived_to"]), Path(o["from"])
        if dst.exists():
            sys.exit(f"{dst} already exists; not overwriting.")
        if not src.exists():
            sys.exit(f"Archived folder {src} is missing.")
    pd = man.get("playerdata", {})
    moved = stayed = 0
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
        saved = folder / ".bsmapper" / "playerdata-before-unmerge"
        saved.mkdir(parents=True, exist_ok=True)
        for p in files:
            if not (saved / p.name).exists():      # (a copy from an earlier try is from before any change)
                shutil.copy2(p, saved / p.name)
        for p in files:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            m, s = move_back(data, man, merged_id, f"custom_level_{base_name}", favs_before)
            if p == pd_path:
                moved, stayed = m, s
            p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    for o in man["originals"]:
        shutil.move(o["archived_to"], o["from"])
    # park the merged folder in the archive (outside CustomLevels, so the game won't list it)
    keep = Path(man["originals"][0]["archived_to"]).parent / (folder.name + " (unmerged)")
    if keep.exists():
        keep = keep.with_name(f"{keep.name} {datetime.now():%Y%m%d-%H%M%S}")
    shutil.move(str(folder), str(keep))
    print(f"Restored {len(man['originals'])} original folders. The merged folder was moved aside to '{keep}' "
          "(delete it when you're happy).")
    if pd.get("path"):
        print(f"Scores: {moved} moved back" + (f", {stayed} stay under the merged song's id" if stayed else "")
              + ". PlayerData.dat as it was before this is in the merged folder's .bsmapper/playerdata-before-unmerge.")
    else:
        print("PlayerData.dat was not changed by the merge, so it is not changed now either.")


if __name__ == "__main__":
    main()
