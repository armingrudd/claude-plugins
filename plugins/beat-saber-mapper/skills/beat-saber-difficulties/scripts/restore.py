"""Undo generate.py / create_song.py --into / fix_walls.py / fix_arcs.py / fix_cubes.py / fix_timing.py /
idle_walls.py: remove the generated levels, put the original Info.dat back, and put back the original
of any level file those tools changed in place.

Usage:
    python restore.py <song folder> [<song folder> ...]

The song's own records in .bsmapper stay: its moves, look and lyrics, how its audio was prepared
(audio_prep.json) and the sounds heard before a lead-in (sounds.json). So do the records other tools
undo themselves: a merge (merge.json and the player data backup, for unmerge.py), an evened ladder
(ladder-<time>/, ladder.py --undo) and a swapped recording (audio-swap-pending/, swap_audio.py
--undo or --finish). While a ladder or a swap is still waiting, undo that first.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

BACKUP_DIR = ".bsmapper"


# ---------------------------------------------------------------------------
# a run a tool undoes as a whole (ladder.py, upgrade_song.py): its --undo goes only over files still
# as the run left them, else a later change by another tool would be lost without a word

def fingerprint(p: Path) -> str | None:
    """The SHA-256 of a file (None when it is not there). A run keeps one for each file it leaves."""
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def changed_since(folder: Path, left: dict | None, names, record: Path) -> list[str]:
    """The files a run left that were changed after it. By the fingerprints it kept (`left`, file name
    -> fingerprint: each file not as the run left it, or gone); a run made before runs kept them
    (`left` None) by time: each of `names` written after the run's own record file `record` (2 s
    allowed for a coarse clock; a copy put back keeps its old time, as it should: it is the file as
    it was)."""
    folder = Path(folder)
    if left is not None:
        return [n for n, fp in left.items() if fingerprint(folder / n) != fp]
    t = Path(record).stat().st_mtime + 2.0
    return [n for n in dict.fromkeys(names) if (folder / n).is_file() and (folder / n).stat().st_mtime > t]


# ---------------------------------------------------------------------------
# level files changed in place (fix_walls, fix_cubes, fix_timing, fix_arcs, idle_walls)
#
# Before a tool first changes a level file it copies it to .bsmapper/<file><suffix>; later runs of
# the same tool keep that copy (it is the file as it was before the tool). manifest.json records
# each copy under "edited": {"file", "backup", "what" (the tool), "when" (when the copy was made),
# "last" (the tool's latest change to the file), "stats"}. restore() puts each file back from its
# oldest copy; a tool's --undo puts back its own copy, but never over a change another tool made
# after it (that change would be lost without a word): another of these tools, an evened ladder
# still waiting in .bsmapper/ladder-<time> (ladder.py), or a level built again (--replace: its
# records go, see forget_edits).

def _stamp(man: dict) -> str:
    """Now, later than every time already in the song's records (two quick runs keep their order)."""
    now = datetime.now()
    for e in man.get("edited", []):
        for k in ("when", "last"):
            try:
                t = datetime.fromisoformat(str(e.get(k, "")))
            except ValueError:
                continue
            if t.tzinfo is None and now <= t:
                now = t + timedelta(microseconds=1)
    return now.isoformat(timespec="microseconds")


def _ladder_changes(bdir: Path) -> list[tuple[str, set]]:
    """(when, the level files it set aside or made) of each evened ladder ladder.py --undo can still
    put back. Its folder names the second it was made in; it counts as made at that second's end
    (a change in the same second counts as before it: the safe side)."""
    out = []
    for d in sorted(bdir.glob("ladder-*")):
        try:
            when = (datetime.strptime(d.name[len("ladder-"):], "%Y%m%d-%H%M%S")
                    + timedelta(microseconds=999999)).isoformat(timespec="microseconds")
            rec = json.loads((d / "ladder.json").read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        out.append((when, set(rec.get("moved", [])) | set(rec.get("created", []))))
    return out


def load_manifest(folder: Path) -> dict:
    p = Path(folder) / BACKUP_DIR / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_manifest(folder: Path, man: dict) -> None:
    p = Path(folder) / BACKUP_DIR / "manifest.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(man, indent=1), encoding="utf-8")


def _tool(e: dict, legacy: str | None = None) -> str | None:
    """The tool a record belongs to (records from before tools were named belong to `legacy`)."""
    return e.get("what", legacy)


def record_edit(folder: Path, filename: str, what: str, suffix: str, stats=None, info_file: str = "Info.dat",
                legacy: str | None = None) -> Path:
    """Call before `what` writes its change to `filename`. Unless this tool already holds a copy of
    the file (made before its earlier change), copy it to .bsmapper; record the change either way.
    Returns the copy's path."""
    folder = Path(folder)
    bdir = folder / BACKUP_DIR
    bdir.mkdir(exist_ok=True)
    man = load_manifest(folder) or {"info_file": info_file, "generated": []}
    ed = man.setdefault("edited", [])
    mine = [e for e in ed if e.get("file") == filename and _tool(e, legacy) == what]
    rec = next((e for e in reversed(mine) if e.get("backup") and (bdir / e["backup"]).is_file()), None)
    ed[:] = [e for e in ed if e is rec or not any(e is m for m in mine)]       # one record per file and tool
    now = _stamp(man)
    if rec is None:
        backup = bdir / (filename + suffix)
        if any(e.get("backup") == backup.name for e in ed):    # another tool's copy by that name (before 1.4.5)
            backup = bdir / f"{filename}{suffix}-{datetime.now():%Y%m%d-%H%M%S}"
        shutil.copy2(folder / filename, backup)
        ed.append({"file": filename, "backup": backup.name, "what": what, "stats": stats, "when": now, "last": now})
    else:
        backup = bdir / rec["backup"]
        rec.update({"what": what, "stats": stats, "last": now})
        rec.setdefault("when", now)                            # (the copy's own time: restore's order)
    save_manifest(folder, man)
    return backup


def undo_edits(folder: Path, what: str, files: set | None = None, legacy: str | None = None) -> list[str]:
    """Put back the level files `what` changed (all, or those named in `files`), each as it was
    before `what` first changed it. A file another tool changed after that stays as it is, and the
    message says what to undo first. Returns one line per file."""
    folder = Path(folder)
    bdir = folder / BACKUP_DIR
    if (bdir / "audio-swap-pending").exists():
        return [f"{folder.name}: a swapped recording is waiting (swap_audio.py): --undo or --finish it first"]
    man = load_manifest(folder)
    ed = man.get("edited", [])
    ladders = _ladder_changes(bdir)
    out, keep = [], []
    for e in ed:
        if _tool(e, legacy) != what or (files is not None and e.get("file") not in files):
            keep.append(e)
            continue
        later = sorted({_tool(o) or "another tool" for o in ed if o is not e and o.get("file") == e.get("file")
                        and o.get("last", o.get("when", "")) > e.get("when", "")}
                       | {"ladder.py" for when, names in ladders if e.get("file") in names and when > e.get("when", "")})
        b = bdir / str(e.get("backup", ""))
        if later:
            out.append(f"{folder.name}: {e['file']} left as it is: {' and '.join(later)} changed it after {what}. "
                       f"Undo {' and '.join(later)} first, or put back the original with restore.py")
            keep.append(e)
        elif not e.get("backup") or not b.is_file() or b.parent != bdir:
            out.append(f"{folder.name}: {e.get('file')}: its copy {e.get('backup')} is missing, nothing put back")
            keep.append(e)
        else:
            shutil.copy2(b, folder / e["file"])
            if not any(o is not e and o.get("backup") == e["backup"] for o in ed):
                b.unlink()
            out.append(f"{folder.name}: put back {e['file']} as it was before {what}")
    if man:
        man["edited"] = keep
        save_manifest(folder, man)
    return out or [f"{folder.name}: nothing {what} changed to put back"]


def forget_edits(man: dict, bdir: Path, files) -> None:
    """Levels written anew (built again with --replace) are no longer what the fixes changed: their
    copies from before those fixes go (an --undo would put back a level that is gone)."""
    ed = man.get("edited", [])
    gone = [e for e in ed if e.get("file") in files]
    if not gone:
        return
    man["edited"] = [e for e in ed if e.get("file") not in files]
    for e in gone:
        b = bdir / str(e.get("backup", ""))
        shared = any(o.get("backup") == e["backup"] for o in man["edited"]) if e.get("backup") else True
        if not shared and b.is_file() and b.parent == bdir:
            b.unlink()


# ---------------------------------------------------------------------------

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
    # levels changed in place (fix_walls.py, fix_cubes.py, ...): each file is put back from its oldest
    # copy, the file as it was before any of those tools changed it
    first: dict = {}
    for e in man.get("edited", []):
        b = bdir / str(e.get("backup", ""))
        if e.get("backup") and b.is_file() and b.parent == bdir \
                and (e["file"] not in first or e.get("when", "") < first[e["file"]].get("when", "")):
            first[e["file"]] = e
    for f, e in first.items():
        shutil.copy2(bdir / e["backup"], folder / f)
        put_back.append(f)
    for g in man.get("generated", []):
        p = folder / g["file"]
        if p.exists() and p.parent == folder:
            p.unlink()
            removed.append(g["file"])
    orig = bdir / "Info.dat.original"
    if orig.exists():
        shutil.copy2(orig, folder / man.get("info_file", "Info.dat"))
    # what those tools wrote goes (the manifest, Info.dat.original and the copies it names); the
    # song's own records and every folder (another tool's record) stay
    names = {"manifest.json", "Info.dat.original"} | {str(e["backup"]) for e in man.get("edited", []) if e.get("backup")}
    for n in names:
        p = bdir / n
        if p.is_file() and p.parent == bdir:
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
