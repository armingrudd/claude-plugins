"""Undo generate.py / create_song.py --into / fix_walls.py / fix_arcs.py / fix_cubes.py / fix_timing.py /
fix_wiki.py / idle_walls.py / swap_audio.py --retempo and --refill: remove the generated levels, put the original
Info.dat back, and put back the original of any file those tools changed in place.

Usage:
    python restore.py <song folder> [<song folder> ...]

The song's own records in .bsmapper stay: its moves, look and lyrics, how its audio was prepared
(audio_prep.json) and the sounds heard before a lead-in (sounds.json). So do the records other tools
undo themselves: a merge (merge.json and the player data backup, for unmerge.py), an evened ladder
(ladder-<time>/, ladder.py --undo) and a swapped recording (audio-swap-pending/, swap_audio.py
--undo or --finish). While a ladder or a swap is still waiting, undo that first. A restore that stops
half way (a file held open) is finished by running it again.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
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
# a run that changes a song's files in place and stops half way (an error, an exit): what it changed goes back

@contextlib.contextmanager
def all_or_nothing(folder: Path, names, made_go: bool = False):
    """Around the writes of a run that changes a song in place: the files `names` (in the song folder; one the
    run makes is among them too) and the song's records (the files in .bsmapper) as they are now. When the run
    stops in the block (an error, an exit), each goes back as it was, its time too (an older record reads a
    file's time), what the run added to .bsmapper goes (.bsmapper too when the run made it), and the stop goes
    on. (until 1.9.1 a run that stopped half way left what it had changed so far: swap_audio.py --retempo and
    --refill, generate.py, a lead-in's openings). made_go: every file the run made at the song's top level goes
    too, for a run that names its new files only as it makes them (create_song.add_into)."""
    folder = Path(folder)
    bdir = folder / BACKUP_DIR
    had = bdir.is_dir()
    top = {p.name for p in folder.iterdir()} if made_go else None
    files = {n: _kept(folder / n) for n in dict.fromkeys(names)}
    recs = {p.name: _kept(p) for p in bdir.iterdir() if p.is_file()} if had else {}
    there = {p.name for p in bdir.iterdir()} if had else set()
    try:
        yield
    except BaseException:
        for n, k in files.items():
            _put(folder / n, k)
        if top is not None:
            for p in list(folder.iterdir()):
                if p.name not in top and p.name != BACKUP_DIR:
                    _put(p, None)
        if bdir.is_dir():
            for p in list(bdir.iterdir()):
                if p.name not in there:
                    _put(p, None)
            for n, k in recs.items():
                _put(bdir / n, k)
            if not had and not any(bdir.iterdir()):
                bdir.rmdir()
        raise


def song_files(folder: Path) -> list[str]:
    """The files at a song's top level that a run in place may write, for all_or_nothing: all but its audio,
    pictures and video (Info.dat, the levels, the lightshows, BPMInfo.dat...)."""
    media = {".egg", ".ogg", ".mp3", ".wav", ".flac", ".m4a", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4",
             ".webm", ".mkv", ".mov", ".avi"}
    return sorted(p.name for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() not in media)


def _kept(p: Path):
    """A file's bytes and times for _put; None when nothing is there, "other" for a folder (left as it is)."""
    if not p.exists():
        return None
    if not p.is_file():
        return "other"
    st = p.stat()
    return p.read_bytes(), (st.st_atime_ns, st.st_mtime_ns)


def _put(p: Path, k) -> None:
    """The file as _kept found it (none there: whatever is there now goes)."""
    if k == "other":
        return
    if k is None:
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        return
    data, times = k
    if not (p.is_file() and p.read_bytes() == data):
        p.write_bytes(data)
    os.utime(p, ns=times)


# ---------------------------------------------------------------------------
# files changed in place (fix_walls, fix_cubes, fix_timing, fix_arcs, fix_wiki, idle_walls; swap_audio.py
# --retempo and --refill)
#
# Before a tool first changes a file it copies it to .bsmapper/<file><suffix>; later runs of the same
# tool keep that copy (it is the file as it was before the tool) while the file is still as the tool
# left it. manifest.json records each copy under "edited": {"file", "backup", "what" (the tool), "when"
# (when the copy was made), "last" (the tool's latest change to the file), "left" (the file's fingerprint
# as the tool left it, when the tool says so: record_left), "stats"}. When another tool changed the file
# after the tool's copy, or it was changed outside the plugin (in an editor), the tool's next change gets a
# record and a copy of its own: the copies form a stack, so the latest change can always be undone (until
# 1.9.1 the tool's first record took the change over: two fixers run in turns, A, B, A, could then neither
# be undone, each waiting for the other). restore() puts each file back from its oldest copy; a tool's
# --undo puts back its own copies, latest first, but never over a change made after it (that change would
# be lost without a word; with force it is): another of these tools, an evened ladder still waiting in
# .bsmapper/ladder-<time> (ladder.py), a change outside the plugin (until 1.9.1 put back over without a
# word), or a level built again (--replace: its records go, see forget_edits).

LEFT_SLACK_S = 2.0      # (a record without the file's fingerprint: a write this soon after the tool's change is its own)


def _time(e: dict, key: str = "last") -> str:
    """A record's time: its tool's latest change ("last") or when its copy was made ("when")."""
    return str(e.get(key) or e.get("when") or "")


def as_left(folder: Path, e: dict) -> bool:
    """Is the file of record `e` still as e's tool left it? By the fingerprint the tool kept (record_left),
    else by time: not written more than LEFT_SLACK_S after the tool's latest change (a coarse clock; a copy
    put back keeps the time it had, as it should: it is the file as it was then). A file that is gone is
    not as it was left; a record from before 1.4.5 (no time of its tool's latest change) is taken as left."""
    p = Path(folder) / str(e.get("file", ""))
    if e.get("left"):
        return fingerprint(p) == e["left"]
    if not p.is_file():
        return False
    try:
        t = datetime.fromisoformat(str(e["last"])).timestamp()
    except (KeyError, ValueError):
        return True
    return p.stat().st_mtime <= t + LEFT_SLACK_S


def _free_copy(bdir: Path, name: str, ed: list) -> Path:
    """.bsmapper/<name>, or <name>-2, -3 ... when that is taken by a file or another record's copy (a
    copy of before 1.9.1 kept with no record: --refill's, an older tool's) or another record names it."""
    k, cand = 1, name
    while (bdir / cand).exists() or any(e.get("backup") == cand for e in ed):
        k += 1
        cand = f"{name}-{k}"
    return bdir / cand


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


def manifest_names(man) -> list[tuple[str, object]]:
    """(field, name) for each file the song's manifest names: in the song folder or its .bsmapper."""
    if not isinstance(man, dict):
        return []
    out = [("info_file", man["info_file"])] if "info_file" in man else []
    for key, fields in (("edited", ("file", "backup")), ("generated", ("file",))):
        for i, e in enumerate(man.get(key) or []):
            if isinstance(e, dict):
                out += [(f"{key}[{i}].{k}", e[k]) for k in fields if k in e]
    return out


def load_manifest(folder: Path) -> dict:
    """The song's manifest; refused (bsmap.OutsideFolder) when it names a file outside the song's folder (a
    crafted one in a downloaded song: until 1.9.1 restore.py and the tools' --undo wrote where it said)."""
    from bsmap import check_record_names
    p = Path(folder) / BACKUP_DIR / "manifest.json"
    man = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    check_record_names(folder, manifest_names(man), ".bsmapper/manifest.json")
    return man


def save_manifest(folder: Path, man: dict) -> None:
    p = Path(folder) / BACKUP_DIR / "manifest.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(man, indent=1), encoding="utf-8")


def _tool(e: dict, legacy: str | None = None) -> str | None:
    """The tool a record belongs to (records from before tools were named belong to `legacy`)."""
    return e.get("what", legacy)


def _mine(ed: list, filename: str, what: str, legacy: str | None = None) -> list:
    """`what`'s records of `filename`, the oldest copy first."""
    return sorted((e for e in ed if e.get("file") == filename and _tool(e, legacy) == what), key=lambda e: _time(e, "when"))


def _after(ed: list, e: dict) -> list:
    """The other records of e's file with a change later than e's copy (one whose own copy is older and
    that changed the file again after e's: tools run in turns before 1.9.1, each keeping one record)."""
    t = _time(e, "when")
    return [o for o in ed if o is not e and o.get("file") == e.get("file") and _time(o) > t]


def record_edit(folder: Path, filename: str, what: str, suffix: str, stats=None, info_file: str = "Info.dat",
                legacy: str | None = None) -> Path:
    """Call before `what` writes its change to `filename` (and record_left after the write). The tool's
    latest record of the file takes the change when its copy is there, nothing changed the file after
    it (another tool, a waiting ladder, an editor) and the file is as the tool left it; else the file is
    copied to .bsmapper as it is now, under a record of its own. Returns the copy's path."""
    folder = Path(folder)
    bdir = folder / BACKUP_DIR
    bdir.mkdir(exist_ok=True)
    man = load_manifest(folder) or {"info_file": info_file, "generated": []}
    ed = man.setdefault("edited", [])
    # (a record of the tool whose copy is gone puts nothing back: it goes)
    ed[:] = [e for e in ed if not (e.get("file") == filename and _tool(e, legacy) == what)
             or (e.get("backup") and (bdir / e["backup"]).is_file() and (bdir / e["backup"]).parent == bdir)]
    mine = _mine(ed, filename, what, legacy)
    rec = mine[-1] if mine else None
    if rec is not None and (_after(ed, rec) or any(filename in names and when > _time(rec, "when")
                                                   for when, names in _ladder_changes(bdir))
                            or not as_left(folder, rec)):
        rec = None                                             # (changed since: this change gets a copy of its own)
    now = _stamp(man)
    if rec is None:
        backup = _free_copy(bdir, filename + suffix, ed)
        shutil.copy2(folder / filename, backup)
        ed.append({"file": filename, "backup": backup.name, "what": what, "stats": stats, "when": now, "last": now})
    else:
        backup = bdir / rec["backup"]
        rec.update({"what": what, "stats": stats, "last": now})
        rec.pop("left", None)                                  # (record_left keeps the file as this change leaves it)
        rec.setdefault("when", now)                            # (the copy's own time: restore's order)
    save_manifest(folder, man)
    return backup


def record_left(folder: Path, filename: str, what: str, legacy: str | None = None) -> None:
    """Call after `what` wrote its change to `filename` (record_edit before it): the record keeps the
    file's fingerprint, so an --undo knows when the file was changed after it outside these tools (in an
    editor: until 1.9.1 an --undo put its copy back over that change without a word)."""
    folder = Path(folder)
    man = load_manifest(folder)
    mine = _mine(man.get("edited", []), filename, what, legacy)
    if mine:
        mine[-1]["left"] = fingerprint(folder / filename)
        save_manifest(folder, man)


def undo_edits(folder: Path, what: str, files: set | None = None, legacy: str | None = None,
               force: bool = False) -> list[str]:
    """Put back the files `what` changed (all, or those named in `files`), each as it was before `what`
    changed it, its latest change first. A file changed after one of `what`'s changes stays as it is from
    there, and the message says what to undo first: another of these tools (undo it first), an evened
    ladder still waiting (ladder.py --undo first), or a change outside these tools. With `force` the copy
    goes back over another tool's or an outside change (the line names what was lost); never over a
    waiting ladder. Returns one line per file."""
    from bsmap import OutsideFolder
    folder = Path(folder)
    bdir = folder / BACKUP_DIR
    if (bdir / "audio-swap-pending").exists():
        return [f"{folder.name}: a swapped recording is waiting (swap_audio.py): --undo or --finish it first"]
    try:
        man = load_manifest(folder)
    except OutsideFolder as e:
        return [str(e)]
    ed = man.get("edited", [])
    ladders = _ladder_changes(bdir)
    out = []
    names = dict.fromkeys(e.get("file") for e in ed if _tool(e, legacy) == what and (files is None or e.get("file") in files))
    for name in names:
        mine = _mine(ed, name, what, legacy)
        done, lost, why = 0, set(), None
        while mine and why is None:
            e = mine.pop()                                     # (the latest change first)
            later = _after(ed, e)
            tools = " and ".join(sorted({_tool(o) or "another tool" for o in later}))
            b = bdir / str(e.get("backup", ""))
            if any(name in names_ and when > _time(e, "when") for when, names_ in ladders):
                why = (f"ladder.py changed it after {what}. Undo ladder.py first (ladder.py --undo), "
                       "or put back the original with restore.py")
            elif later and not force:
                if any(_time(o, "when") < _time(e, "when") for o in later):
                    # (records from before 1.9.1: each tool kept one copy, and they changed the file in turns)
                    why = (f"{what} and {tools} changed it in turns, and one copy of each is kept. --undo --force puts it "
                           f"back as it was before {what} ({tools}'s change after it goes too), or put back the original "
                           "with restore.py")
                else:
                    why = f"{tools} changed it after {what}. Undo {tools} first, or put back the original with restore.py"
            elif not e.get("backup") or not b.is_file() or b.parent != bdir:
                why = f"its copy {e.get('backup')} is missing, nothing put back"
            elif not later and not as_left(folder, e) and not force:
                why = (f"it was changed after {what} outside these tools (in an editor?), or is gone. --undo --force puts "
                       f"it back as it was before {what} (that change is lost), or put back the original with restore.py")
            else:
                if force and (later or not as_left(folder, e)):
                    lost |= ({f"{_tool(o) or 'another tool'}'s change after it" for o in later}
                             or {"the change after it outside these tools"})
                shutil.copy2(b, folder / name)
                # (the copies made after this one hold a change that is gone now: they go with it)
                gone = [e] + [o for o in later if _time(o, "when") > _time(e, "when")]
                ed[:] = [o for o in ed if not any(o is g for g in gone)]
                for g in gone:
                    gb = bdir / str(g.get("backup", ""))
                    if g.get("backup") and gb.is_file() and gb.parent == bdir and not any(o.get("backup") == g["backup"] for o in ed):
                        gb.unlink()
                done += 1
        gone_too = f" (--force: {' and '.join(sorted(lost))} is lost)" if lost else ""
        if why is None:
            out.append(f"{folder.name}: put back {name} as it was before {what}{gone_too}")
        elif done:
            out.append(f"{folder.name}: put back {name} as it was before {what}'s latest change{gone_too}; "
                       f"its earlier change is left as it is: {why}")
        elif why.startswith("its copy"):
            out.append(f"{folder.name}: {name}: {why}")
        else:
            out.append(f"{folder.name}: {name} left as it is: {why}")
    if man:
        man["edited"] = ed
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
    from bsmap import OutsideFolder
    try:
        man = load_manifest(folder)                     # (until 1.9.1 read here unchecked)
    except OutsideFolder as e:
        return str(e)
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
    # song's own records and every folder (another tool's record) stay. The manifest goes last: a run that
    # stops before the end (a file held open) is finished by running it again (until 1.9.1 they went in a
    # set's order, and a stop after the manifest left the rest for good, an Info.dat.original later tools kept)
    names = {"Info.dat.original"} | {str(e["backup"]) for e in man.get("edited", []) if e.get("backup")}
    for n in [*sorted(names - {"manifest.json"}), "manifest.json"]:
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
