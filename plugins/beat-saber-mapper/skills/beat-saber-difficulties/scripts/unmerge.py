"""Undo merge.py: put the original song folders back and move scores back to them.

Usage:
    python unmerge.py "<merged song folder>"

Scores set on the merged song after the merge are moved back to the original
level they came from (levels that were dropped or generated keep their scores
in the merged folder's backup only).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from merge import game_running  # noqa: E402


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
    if pd.get("path"):
        back = {(m[2], m[3]): (m[0], m[1]) for m in man["score_moves"]}
        new_id = man["score_moves"][0][2] if man["score_moves"] else None
        first_old = man["score_moves"][0][0] if man["score_moves"] else None
        for p in (Path(pd["path"]), Path(pd["path"] + ".bak")):
            if not p.exists():
                continue
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            for player in data.get("localPlayers", []):
                for st in player.get("levelsStatsData", []):
                    key = (st.get("levelId"), st.get("difficulty"))
                    if key in back and st.get("beatmapCharacteristicName", "Standard") == "Standard":
                        st["levelId"], st["difficulty"] = back[key]
                    elif st.get("levelId") == new_id and first_old:
                        st["levelId"] = first_old
                player["favoritesLevelIds"] = [first_old if f == new_id else f for f in player.get("favoritesLevelIds", [])]
            p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    for o in man["originals"]:
        shutil.move(o["archived_to"], o["from"])
    # park the merged folder in the archive (outside CustomLevels, so the game won't list it)
    keep = Path(man["originals"][0]["archived_to"]).parent / (folder.name + " (unmerged)")
    shutil.move(str(folder), str(keep))
    print(f"Restored {len(man['originals'])} original folders and their scores. "
          f"The merged folder was moved aside to '{keep}' (delete it when you're happy).")


if __name__ == "__main__":
    main()
