"""Put a song's note speeds (NJS) in the plugin's ranges (bsmap.NJS_RANGE: Easy 10, Normal 11-12, Hard 12-14,
Expert 14-17, Expert+ 16-19), each level a step (bsmap.NJS_STEP, 1) faster than the level below it, each mode
(Standard, One Saber, ...) on its own. check.py notes a level out of them.

Usage:
    python fix_speed.py <song folder or CustomLevels> [...] [--all-levels] [--dry-run] [--undo [--force]]

A level already in its range and faster than the one below keeps its speed; any other goes to the nearest speed
that is (bsmap.speed_ladder): a Hard as fast as its Normal one step faster, an Expert+ at 21 to 19. Its reaction
time stays as it was where the mapping wiki's jump allows it, by its note offset (bsmap.jump_for_speed: at most
1200 ms and a jump distance of 24-30 m). Only Info.dat changes: each changed level's note speed and offset. The
level files stay as they are (a v4.1 level's NJS events ease relative to its note speed).

Levels this plugin made (*.generated.dat) by default: a mapper's or an official level keeps its speed then, and a
generated level next to it is fitted around it. --all-levels: a mapper's and an official one too (that mapper's
own choice is changed: only when the user asks for it).

Each run first copies Info.dat to <song>/.bsmapper/fix_speed-<time>/; --undo puts back the latest run's, only
while Info.dat is as the run left it (another tool's later change: the song is left as it is and the report says
so; --undo --force puts it back anyway, and that change is lost). Close Beat Saber first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bsmap import (DIFF_RANK, default_njs, jump_distance, jump_for_speed, load_song, reaction_time_ms,  # noqa: E402
                   speed_ladder)

RUN_DIR = "fix_speed-"


def song_folders(paths: list[str]) -> list[Path]:
    from upgrade_song import song_folders as folders
    return folders(paths)


def _entries(info: dict) -> list[tuple[str, str, dict, str, str]]:
    """Info.dat's level entries: (characteristic, difficulty, the entry, its NJS key, its offset key)."""
    if str(info.get("version", "")).startswith("4"):
        return [(e.get("characteristic", ""), e.get("difficulty", ""), e, "noteJumpMovementSpeed",
                 "noteJumpStartBeatOffset") for e in info.get("difficultyBeatmaps") or []]
    return [(s.get("_beatmapCharacteristicName", ""), b.get("_difficulty", ""), b, "_noteJumpMovementSpeed",
             "_noteJumpStartBeatOffset") for s in info.get("_difficultyBeatmapSets") or []
            for b in s.get("_difficultyBeatmaps") or []]


def plan(folder: Path, all_levels: bool) -> tuple[dict, list[dict]]:
    """Info.dat as it would be, and each changed level: {mode, level, file, njs, offset, reaction_ms, jump_m}
    (each [before, after])."""
    song = load_song(folder)
    info = json.loads(json.dumps(song.info))
    entries = _entries(info)
    changes = []
    for mode in dict.fromkeys(c for c, *_ in entries):
        rows = sorted((r for r in entries if r[0] == mode), key=lambda r: DIFF_RANK.get(r[1], 99))
        lvs = []
        for c, d, e, kn, ko in rows:
            fn = e.get("beatmapDataFilename") or e.get("_beatmapFilename") or ""
            lvs.append((d, float(e.get(kn) or 0.0), all_levels or ".generated." in fn, e, kn, ko, fn))
        new = speed_ladder([(d, njs, may) for d, njs, may, *_ in lvs])
        for (d, njs, may, e, kn, ko, fn), n in zip(lvs, new):
            cur = njs if njs > 0.01 else float(default_njs(d))
            if abs(n - cur) < 1e-6:
                continue
            off = float(e.get(ko) or 0.0)
            off2 = jump_for_speed(song.bpm, cur, off, n)
            e[kn] = float(n)
            e[ko] = off2
            changes.append({"mode": mode, "level": d, "file": fn, "njs": [njs, float(n)], "offset": [off, off2],
                            "reaction_ms": [round(reaction_time_ms(song.bpm, cur, off)),
                                            round(reaction_time_ms(song.bpm, n, off2))],
                            "jump_m": [round(jump_distance(song.bpm, cur, off), 1),
                                       round(jump_distance(song.bpm, n, off2), 1)]})
    return info, changes


def fix(folder: Path, all_levels: bool, dry_run: bool) -> dict:
    import restore as R
    song = load_song(folder)
    info, changes = plan(folder, all_levels)
    rep = {"song": folder.name, "changes": changes}
    if not changes:
        return {**rep, "changed": "nothing"}
    if dry_run:
        return {**rep, "dry_run": True}
    ip = song.info_path
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    bdir = folder / ".bsmapper" / f"{RUN_DIR}{stamp}"
    bdir.mkdir(parents=True)
    try:
        shutil.copy2(ip, bdir / ip.name)
        ip.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        (bdir / "fix_speed.json").write_text(json.dumps({"when": stamp, "info": ip.name, "changes": changes,
                                                         "left": {ip.name: R.fingerprint(ip)}}, indent=1,
                                                        ensure_ascii=False), encoding="utf-8")
    except BaseException:
        if (bdir / ip.name).exists():
            shutil.copy2(bdir / ip.name, ip)
        shutil.rmtree(bdir, ignore_errors=True)
        raise
    return {**rep, "kept": f".bsmapper/{bdir.name}"}


def undo(folder: Path, force: bool = False, dry_run: bool = False) -> dict:
    """Put back Info.dat as it was before the latest run, while it is as that run left it (or with force)."""
    import restore as R
    from bsmap import OutsideFolder, check_record_names
    runs = sorted((folder / ".bsmapper").glob(RUN_DIR + "*")) if (folder / ".bsmapper").is_dir() else []
    runs = [r for r in runs if (r / "fix_speed.json").exists()]
    if not runs:
        return {"song": folder.name, "undo": "nothing to undo"}
    last = runs[-1]
    man = json.loads((last / "fix_speed.json").read_text(encoding="utf-8"))
    try:                                                    # (a crafted record names no file outside the song)
        check_record_names(folder, [("info", man["info"])] + [("left", n) for n in man.get("left") or {}],
                           f".bsmapper/{last.name}/fix_speed.json")
    except OutsideFolder as e:
        return {"song": folder.name, "undo": f"left as it is: {e}"}
    since = R.changed_since(folder, man.get("left"), [man["info"]], last / "fix_speed.json")
    if since and not force:
        return {"song": folder.name, "undo": f"left as it is: changed after the run of {man.get('when')}",
                "changed_since": since, "kept": f".bsmapper/{last.name}",
                "next": "undo what changed it first, or --undo --force (that later change is lost)"}
    if dry_run:
        return {"song": folder.name, "dry_run": True, "undo": f"would put back as before {man.get('when')}",
                **({"over_later_changes": since} if since else {})}
    shutil.copy2(last / man["info"], folder / man["info"])
    shutil.rmtree(last)
    return {"song": folder.name, "undo": f"put back as before {man.get('when')}",
            **({"over_later_changes": since} if since else {})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="song folders, or a CustomLevels folder (every song in it)")
    ap.add_argument("--all-levels", action="store_true", help="a mapper's and an official level too")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back Info.dat as before the latest run")
    ap.add_argument("--force", action="store_true", help="with --undo: also over a later change (it is lost)")
    args = ap.parse_args(argv)
    folders = song_folders(args.folders)
    if not folders:
        sys.exit("No song folders found (a song folder holds an Info.dat).")
    import game as G
    if not args.dry_run and G.running():
        sys.exit("Close Beat Saber first.")
    if args.force and not args.undo:
        sys.exit("--force goes with --undo only.")
    for f in folders:
        try:
            rep = undo(f, args.force, args.dry_run) if args.undo else fix(f, args.all_levels, args.dry_run)
        except Exception as e:  # noqa: BLE001  (one song's trouble does not stop the rest)
            rep = {"song": f.name, "error": f"{e.__class__.__name__}: {e}"}
        print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
