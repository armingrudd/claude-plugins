"""Merge several maps of the same song into one song with one ladder of difficulties.

Usage:
    python merge.py --find <CustomLevels>                       # list likely duplicates
    python merge.py <song folder> <song folder> [...] [--base <folder>] [--dry-run]
                    [--playerdata <PlayerData.dat>] [--archive <folder>] [--no-fill]

What it does:
  1. Lines up the audio of every version with the base version (default: the
     longest recording) piece by piece, so different edits / rips / sample rates
     work. Refuses versions whose audio is not the same recording.
  2. Rates every Standard level of every version with the difficulty model and
     relabels them Easy..Expert+ in that order. With more than 5 levels it keeps
     the best spread, preferring human-made levels over generated ones.
  3. Moves each level onto the base audio's timing. Parts of the base song that
     a level never covered (e.g. a radio edit vs the album version) are filled
     with notes from the audio-only generator at that level's difficulty
     (turn off with --no-fill).
  4. Writes the merged song as a new folder "<Artist> - <Title> (<mappers>)"
     ("..., merged)" when that is one of the versions' own folders), with the
     base version's records that hold for it (its moves, look, lyrics, type of
     music), moves the original folders to an archive folder outside CustomLevels,
     and moves scores/favourites in PlayerData.dat to the new levels (backup first;
     the scores of levels it does not keep stay with their own version). The new
     song is made in the archive folder and moved into place last; when a step
     fails, everything is put back as it was.

Undo: python unmerge.py "<merged song folder>"
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import audio as A  # noqa: E402
from bsmap import (DIFF_RANK, Level, default_njs, lights_v4_to_v3, load_song, offset_for_reaction,  # noqa: E402
                   reaction_time_ms, read_json, swing_parity, v4_to_v3, STACK_S)
from difficulty import score  # noqa: E402
from metrics import level_metrics  # noqa: E402

DIFF_INT = {"Easy": 0, "Normal": 1, "Hard": 2, "Expert": 3, "ExpertPlus": 4}
LABEL_OF = {1: "Easy", 2: "Normal", 3: "Hard", 4: "Expert", 5: "ExpertPlus"}
DEFAULT_PD = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "AppData" / "LocalLow" / "Hyperbolic Magnetism" / "Beat Saber" / "PlayerData.dat"


def game_running() -> bool:
    if os.name != "nt":
        return False
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Beat Saber.exe"], capture_output=True, text=True).stdout
        return "Beat Saber.exe" in out
    except Exception:  # noqa: BLE001
        return False


def mapper_of(folder: Path, info: dict) -> str:
    m = re.search(r"\(([^()]*)\)\s*$", folder.name)
    return (m.group(1) if m else info.get("_levelAuthorName", "")) or "unknown"


def norm_title(s: str) -> str:
    """A title as --find compares it: without case, brackets, "feat." and what is not a letter or digit, in
    any script (until 1.9.1 only a-z and 0-9 were kept: every title in another script came out empty, and
    all of them one group of duplicates)."""
    s = s.casefold()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)
    s = re.sub(r"\b(feat|ft)\b.*", "", s)
    return re.sub(r"[\W_]+", "", s)


def find_groups(levels_dir: Path):
    groups: dict[str, list[Path]] = {}
    for f in sorted(levels_dir.iterdir()):
        if not f.is_dir():
            continue
        try:
            s = load_song(f, with_levels=False)
        except Exception:  # noqa: BLE001
            continue
        key = norm_title(s.title)
        if key:                                             # (a title of signs only says nothing)
            groups.setdefault(key, []).append(f)
    return [g for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------------------
# ranking -> labels
# ---------------------------------------------------------------------------
def assign_labels(items: list[dict]) -> list[dict]:
    """items: {score, generated}. Pick labels 1..5 strictly increasing with score,
    dropping levels when there are too many (dropping a human level costs more)."""
    items = sorted(items, key=lambda it: it["score"])
    n = len(items)
    INF = float("inf")
    # dp[i][l] = best cost after the first i items, last label used l (0 = none yet)
    dp = [[INF] * 6 for _ in range(n + 1)]
    back = [[None] * 6 for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i, it in enumerate(items):
        # dropping costs more for human levels, and much more for ones the player has a score on
        drop = 4.0 if it.get("played") else 0.4 if it["generated"] else 1.5
        for l in range(6):
            if dp[i][l] == INF:
                continue
            if dp[i][l] + drop < dp[i + 1][l]:
                dp[i + 1][l], back[i + 1][l] = dp[i][l] + drop, (l, None)
            for nl in range(l + 1, 6):
                c = dp[i][l] + abs(it["score"] - nl)
                if c < dp[i + 1][nl]:
                    dp[i + 1][nl], back[i + 1][nl] = c, (l, nl)
    l = min(range(6), key=lambda k: dp[n][k])
    for i in range(n, 0, -1):
        prev, lab = back[i][l]
        items[i - 1]["label"] = LABEL_OF[lab] if lab else None
        l = prev
    return items


# ---------------------------------------------------------------------------
# v4 songs: read as every song is (Info.dat v2 entries, v3 level data)
# ---------------------------------------------------------------------------
def v2_view(s) -> dict | None:
    """A song with Info.dat v4, made into what merge reads every song as, in memory: its Info entries in
    the v2 form (each keeps its own v4 entry in "_v4"), its v4 levels as v3 data with their lights (the
    basic lights of their lightshow file; timed as before, by the song's tempo). Returns its own v4
    Info.dat data (None for a song that is not v4)."""
    if not s.info_version.startswith("4"):
        return None
    v4 = s.info
    sets: dict = {}
    for e in v4.get("difficultyBeatmaps", []):
        sets.setdefault(e.get("characteristic", "Standard"), []).append({
            "_difficulty": e.get("difficulty"), "_difficultyRank": DIFF_RANK.get(e.get("difficulty"), 0),
            "_beatmapFilename": e.get("beatmapDataFilename"), "_noteJumpMovementSpeed": e.get("noteJumpMovementSpeed", 0),
            "_noteJumpStartBeatOffset": e.get("noteJumpStartBeatOffset", 0),
            "_customData": dict(e.get("customData") or {}), "_v4": e})
    first = (v4.get("difficultyBeatmaps") or [{}])[0]
    s.info = {"_version": "2.0.0", "_songName": s.title, "_songSubName": v4.get("song", {}).get("subTitle", ""),
              "_songAuthorName": s.artist, "_levelAuthorName": ", ".join((first.get("beatmapAuthors") or {}).get("mappers") or []),
              "_beatsPerMinute": s.bpm, "_songFilename": s.song_file,
              "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": ch, "_difficultyBeatmaps": lst} for ch, lst in sets.items()]}
    for lv in s.levels:
        if not lv.version.startswith("4"):
            continue
        raw3 = v4_to_v3(lv.raw)
        e = next((x for x in v4.get("difficultyBeatmaps", []) if x.get("beatmapDataFilename") == lv.filename), {})
        ls = e.get("lightshowDataFilename")
        if ls and (s.folder / ls).is_file():
            raw3["basicBeatmapEvents"], raw3["colorBoostBeatmapEvents"] = lights_v4_to_v3(read_json(s.folder / ls))
        lv.raw, lv.version = raw3, "3.3.0"
    return v4


def v4_info(base_v4: dict, folder: Path, entries: list[dict]) -> dict:
    """The merged song's Info.dat v4: the base song's, its Standard levels now `entries` (v2 form). A
    level kept from the base as it is keeps its own entry (and lightshow file); the others are v3 files
    (their own lights) under the base's first lightshow file, which the game reads for v4 files only."""
    info = copy.deepcopy(base_v4)
    old = info.get("difficultyBeatmaps", [])
    template = next((e for e in old if e.get("characteristic") == "Standard"), old[0] if old else {})
    lightshow = next((e.get("lightshowDataFilename") for e in old
                      if e.get("lightshowDataFilename") and (folder / e["lightshowDataFilename"]).is_file()), None)
    if lightshow is None:
        import elements as E
        lightshow = "Lightshow.dat"
        (folder / lightshow).write_text(json.dumps(E.lightshow_v4([]), separators=(",", ":")), encoding="utf-8")
    std = []
    for e in entries:
        own = e.get("_v4")
        x = copy.deepcopy(own if own is not None and own.get("beatmapDataFilename") == e["_beatmapFilename"] else template)
        label = (e.get("_customData") or {}).get("_difficultyLabel", "")
        who = label[label.find("(") + 1:label.rfind(")")] if "(" in label else ""
        x.update({"characteristic": "Standard", "difficulty": e["_difficulty"], "beatmapDataFilename": e["_beatmapFilename"],
                  "noteJumpMovementSpeed": e.get("_noteJumpMovementSpeed", 0),
                  "noteJumpStartBeatOffset": e.get("_noteJumpStartBeatOffset", 0)})
        if own is None or own.get("beatmapDataFilename") != e["_beatmapFilename"]:
            x["lightshowDataFilename"] = lightshow
            if who:
                x["beatmapAuthors"] = {"mappers": [who], "lighters": [who]}
        if e.get("_customData"):
            # (the label under its v4 name, as the plugin writes it in Info.dat v4: until 1.9.1 it went in under
            # v2's "_difficultyLabel", next to the level's old v4 label, which then stayed what mods show)
            x["customData"] = {k: v for k, v in e["_customData"].items() if k not in ("_difficultyLabel", "difficultyLabel")}
            if label:
                x["customData"]["difficultyLabel"] = label
        std.append(x)
    info["difficultyBeatmaps"] = std + [e for e in old if e.get("characteristic") != "Standard"]
    return info


# ---------------------------------------------------------------------------
# moving a level onto the base timing
# ---------------------------------------------------------------------------
V3_TIMED = ["colorNotes", "bombNotes", "waypoints", "basicBeatmapEvents", "colorBoostBeatmapEvents", "rotationEvents",
            "lightColorEventBoxGroups", "lightRotationEventBoxGroups", "lightTranslationEventBoxGroups", "vfxEventBoxGroups"]
V2_TIMED = ["_notes", "_events", "_waypoints"]
CUSTOM_TIMED = ("_bookmarks", "_customEvents", "bookmarks", "customEvents")   # (editor bookmarks, mod events: in customData)
FAKE_TIMED = ("fakeColorNotes", "fakeBombNotes", "fakeObstacles", "fakeBurstSliders")   # (a v3 level's fake objects)


def convert_raw(lvl: Level, own, tmap, base_bpm: float, base_offset: float) -> tuple[dict, int, int]:
    """Copy of the level JSON with every time moved to the base song. Objects in
    parts of the song the base audio doesn't have are dropped."""
    raw = copy.deepcopy(lvl.raw)
    kept = dropped = 0

    ch = lvl.bpm_changes

    def to_base(beat: float):
        t = own.beat_to_sec(beat, ch) + own.song_offset
        tb = tmap(t) if tmap else t
        if tb is None:
            return None
        return round((tb - base_offset) * base_bpm / 60.0, 4)

    def length(beat: float, dur: float) -> float:
        """A duration keeps its length in seconds (never stretched across an edit point)."""
        return round((own.beat_to_sec(beat + dur, ch) - own.beat_to_sec(beat, ch)) * base_bpm / 60.0, 4)

    major = lvl.version.split(".")[0]
    if major == "2":
        for key in V2_TIMED:
            out = []
            for o in raw.get(key, []):
                nb = to_base(o.get("_time", 0))
                if nb is None or nb < 0:
                    dropped += key == "_notes"
                    continue
                o["_time"] = nb
                kept += key == "_notes"
                out.append(o)
            if key == "_events":
                # (its tempo changes go: every time is on the base song's single tempo now, as v3's bpmEvents
                # and _BPMChanges; until 1.9.1 they stayed, and the game timed the level by them again)
                out = [o for o in out if o.get("_type") != 100]
            if key in raw:
                raw[key] = out
        walls = []
        for o in raw.get("_obstacles", []):
            b0 = to_base(o.get("_time", 0))
            if b0 is None or b0 < 0:
                continue
            o["_duration"] = max(length(o.get("_time", 0), o.get("_duration", 0)), 0)
            o["_time"] = b0
            walls.append(o)
        raw["_obstacles"] = walls
        sl = []
        for o in raw.get("_sliders", []):
            h = to_base(o.get("_headTime", 0))
            if h is None or h < 0:                          # (until 1.9.1 an arc whose head fell before 0 stayed)
                continue
            o["_tailTime"] = round(h + length(o.get("_headTime", 0), o.get("_tailTime", 0) - o.get("_headTime", 0)), 4)
            o["_headTime"] = h
            sl.append(o)
        if "_sliders" in raw:
            raw["_sliders"] = sl
        raw.pop("_BPMChanges", None)
        if isinstance(raw.get("_customData"), dict):
            raw["_customData"].pop("_BPMChanges", None)
            raw["_customData"].pop("_bpmChanges", None)
    elif major == "3":
        for key in V3_TIMED:
            out = []
            for o in raw.get(key, []):
                nb = to_base(o.get("b", 0))
                if nb is None or nb < 0:
                    dropped += key == "colorNotes"
                    continue
                o["b"] = nb
                kept += key == "colorNotes"
                out.append(o)
            if key in raw:
                raw[key] = out
        walls = []
        for o in raw.get("obstacles", []):
            b0 = to_base(o.get("b", 0))
            if b0 is None or b0 < 0:
                continue
            o["d"] = max(length(o.get("b", 0), o.get("d", 0)), 0)
            o["b"] = b0
            walls.append(o)
        raw["obstacles"] = walls
        for key in ("sliders", "burstSliders"):
            out = []
            for o in raw.get(key, []):
                h = to_base(o.get("b", 0))
                if h is None or h < 0:                      # (until 1.9.1 one whose head fell before 0 stayed)
                    continue
                o["tb"] = round(h + length(o.get("b", 0), o.get("tb", 0) - o.get("b", 0)), 4)
                o["b"] = h
                out.append(o)
            if key in raw:
                raw[key] = out
        raw["bpmEvents"] = []   # times are now on the base song's single tempo
    else:
        raise ValueError(f"Level format v{lvl.version} can't be merged")
    cd = raw.get("_customData" if major == "2" else "customData")
    for key in FAKE_TIMED if isinstance(cd, dict) and major == "3" else ():
        # (a v3 level's fake objects, in its customData: until 1.9.1 left at their old times)
        if isinstance(cd.get(key), list):
            out = []
            for o in cd[key]:
                nb = to_base(o.get("b", 0)) if isinstance(o, dict) else None
                if nb is None or nb < 0:
                    continue
                if key == "fakeObstacles":
                    o["d"] = max(length(o.get("b", 0), o.get("d", 0)), 0)
                elif "tb" in o:
                    o["tb"] = round(nb + length(o.get("b", 0), o.get("tb", 0) - o.get("b", 0)), 4)
                o["b"] = nb
                out.append(o)
            cd[key] = out
    for key in CUSTOM_TIMED if isinstance(cd, dict) else ():
        if isinstance(cd.get(key), list):
            tk = "_time" if key.startswith("_") else "b"
            out = []
            for o in cd[key]:
                nb = to_base(o.get(tk, 0)) if isinstance(o, dict) else None
                if nb is not None and nb >= 0:
                    o[tk] = nb
                    out.append(o)
            cd[key] = out
    return raw, kept, dropped


def covered_intervals(tmap, own_duration: float, step: float = 0.25):
    """Base-time intervals that the other recording covers."""
    out = []
    t = 0.0
    cur = None
    while t <= own_duration:
        tb = tmap(t)
        if tb is not None:
            if cur and abs(tb - cur[1] - step) < 0.2:
                cur[1] = tb
            else:
                if cur:
                    out.append(tuple(cur))
                cur = [tb, tb]
        t += step
    if cur:
        out.append(tuple(cur))
    return out


JOIN_S = 2.0     # (s) a hand's swing this soon after its last one keeps the flow (alternates); after a longer pause
                 # it may start again either way


def fill_notes(raw: dict, version: str, gen_level: Level, gaps: list[tuple[float, float]], base_bpm: float, min_gap: float,
               base_offset: float = 0.0) -> int:
    """Add generated notes (same difficulty) inside base-time gaps the level never covered: none closer than
    `min_gap` to a block of the level's own of the same hand, none inside a wall, and each hand's swing flow kept
    across the joins without turning a block over (fill_joins). gen_level and gaps are timed on the base audio;
    the level's beats count from the base song's time offset (base_offset, s: v2 _songTimeOffset; until 1.9.1
    left out, and the fills landed that much late)."""
    if not gaps:
        return 0
    import dataclasses
    gaps = [(g0 - base_offset, g1 - base_offset) for g0, g1 in gaps]
    gen_notes = [dataclasses.replace(n, t=n.t - base_offset) for n in gen_level.notes]
    major = version.split(".")[0]
    notes_key = "_notes" if major == "2" else "colorNotes"
    existing = raw.get(notes_key, [])

    def t_of(o):
        return (o.get("_time", 0) if major == "2" else o.get("b", 0)) * 60.0 / base_bpm

    def c_of(o):
        return o.get("_type", 0) if major == "2" else o.get("c", 0)   # (v3 files leave out zeros)

    ex = [(t_of(o), c_of(o)) for o in existing if (major != "2" or o.get("_type", 0) in (0, 1))]
    # wall spans (seconds, lanes) so filled notes never sit inside one
    wall_spans = []
    for o in raw.get("_obstacles" if major == "2" else "obstacles", []):
        if major == "2":
            t0, d, x, w = o.get("_time", 0), o.get("_duration", 0), o.get("_lineIndex", 0), o.get("_width", 1)
        else:
            # (a v3 wall with no "w" is 0 wide, as bsmap reads it: the game's files leave out what is 0; until
            # 1.9.1 it was taken as one lane wide, and no block was filled in that lane next to it)
            t0, d, x, w = o.get("b", 0), o.get("d", 0), o.get("x", 0), o.get("w", 0)
        wall_spans.append((t0 * 60 / base_bpm - 0.3, (t0 + d) * 60 / base_bpm + 0.3, x, x + w))
    added = []
    for n in gen_notes:
        if not any(g0 + 0.5 <= n.t <= g1 - 0.5 for g0, g1 in gaps):
            continue
        if any(c == n.c and abs(t - n.t) < min_gap for t, c in ex):
            continue
        if any(a0 <= n.t <= a1 and x0 <= n.x < x1 for a0, a1, x0, x1 in wall_spans):
            continue
        added.append(n)
    dirs = {(round(t_of(o), 3), c_of(o)): (o.get("_cutDirection", 0) if major == "2" else o.get("d", 0))
            for o in existing if (major != "2" or o.get("_type", 0) in (0, 1))}
    out = fill_joins(ex, added, dirs)
    added = [n for n in added if id(n) not in out]
    for n in added:
        b = round(n.t * base_bpm / 60.0, 4)
        if major == "2":
            existing.append({"_time": b, "_lineIndex": n.x, "_lineLayer": n.y, "_type": n.c, "_cutDirection": n.d})
        else:
            existing.append({"b": b, "x": n.x, "y": n.y, "c": n.c, "d": n.d, "a": 0})
    existing.sort(key=lambda o: o.get("_time", 0) if major == "2" else o.get("b", 0))
    raw[notes_key] = existing
    return len(added)


def fill_joins(own: list[tuple[float, int]], added: list, dirs: dict) -> set[int]:
    """The generated blocks (`added`) to leave out so each hand's swings alternate across the joins with the
    level's own (`own`: (time, hand); `dirs`: their cut directions by (round(time, 3), hand)), as ids. Where
    the fill's first swing of a hand would cut the way the hand's last swing of the level's own did (within
    JOIN_S), it is left out: the generated level's swings alternate, so its next one does; turning it over
    instead would turn every swing after it over too (its whole stretch cut the other way, its two-hand shapes
    swinging into each other, its bombs on the blades' paths). The same for the fill's last swing before the
    level's own next one. A swing is one hand's blocks within STACK_S (a stack); dots set no way."""
    out: set[int] = set()
    for hand in (0, 1):
        items = sorted([(t, None) for t, c in own if c == hand] + [(n.t, n) for n in added if n.c == hand],
                       key=lambda x: x[0])
        groups, i = [], 0
        while i < len(items):
            j = i + 1
            while j < len(items) and items[j][0] - items[i][0] <= STACK_S:
                j += 1
            grp = items[i:j]
            mine = [n for _, n in grp if n is not None]
            ds = [n.d if n is not None else dirs.get((round(t, 3), hand), 8) for t, n in grp]
            p = next((swing_parity(hand, d) for d in ds if swing_parity(hand, d) is not None), None)
            groups.append((grp[0][0], grp[-1][0], len(mine) == len(grp), mine, p))
            i = j
        k = 0
        while k < len(groups):
            if not groups[k][2]:
                k += 1
                continue
            r0 = k
            while k < len(groups) and groups[k][2]:
                k += 1
            run = [g for g in groups[r0:k] if g[4] is not None]           # (the fill's swings that cut a way)
            before = next((g for g in reversed(groups[:r0]) if g[4] is not None), None)
            after = next((g for g in groups[k:] if g[4] is not None), None)
            if run and before is not None and run[0][4] == before[4] and run[0][0] - before[1] < JOIN_S:
                out.update(id(n) for n in run[0][3])
                run = run[1:]
            if run and after is not None and run[-1][4] == after[4] and after[0] - run[-1][1] < JOIN_S:
                out.update(id(n) for n in run[-1][3])
    return out


# ---------------------------------------------------------------------------
# writing the merged song
# ---------------------------------------------------------------------------
# the base song's records that hold for the merged song too (the same audio: its moves, look, lyrics and where
# they are sung, type of music, the lead-in its audio was made with, the sounds heard in it, its levels' build
# records): a later --into or ladder on the merged song builds with them (until 1.9.1 they stayed with the
# archived original). Not its restore point or the copies of its levels.
CARRIED = ("moves.json", "look.json", "lyrics.lrc", "lyrics_on_voice.json", "music_type.txt", "instrumental",
           "audio_prep.json", "sounds.json", "voice_record.json")


def merged_folder(parent: Path, name: str, versions: list[Path]) -> Path:
    """The merged song's folder: parent / name, or, when that is one of the versions' own folders (a base named
    "<Artist> - <Title> (<mapper>)" whose other versions bring no other mapper, a "(merged)" song merged again),
    "<Artist> - <Title> (<mappers>, merged)", numbered when that is taken too (until 1.9.1 the merged song took
    that version's place: its id, and so its scores; unmerge.py then refused, the original's path taken)."""
    own = {str(v.resolve()).casefold() for v in versions}
    folder = parent / name
    if str(folder.resolve()).casefold() not in own:
        return folder
    m = re.match(r"^(.*?)\s*\(([^()]*)\)$", name)
    head, who = (m.group(1), m.group(2)) if m else (name, "")
    who = "" if who == "merged" else who
    k = 1
    while True:
        cand = parent / f"{head} ({who + ', ' if who else ''}merged{'' if k == 1 else f' {k}'})"
        if str(cand.resolve()).casefold() not in own and not cand.exists():
            return cand
        k += 1


def _write_merged(tmp: Path, base, kept_items: list, base_entries: dict, files: dict, entries: list, own_v4: dict) -> None:
    """The merged song's folder `tmp`: the base song's files without its levels that go, the levels moved
    from the other versions, its Info.dat, and the base's records that hold for it (CARRIED)."""
    shutil.copytree(base.folder, tmp, ignore=shutil.ignore_patterns(".bsmapper"))
    keep_base_files = {it["level"].filename for it in kept_items if it["song"] is base}
    for fn in base_entries:
        if fn not in keep_base_files and (tmp / fn).exists():
            (tmp / fn).unlink()
    for fn, raw in files.items():
        (tmp / fn).write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
    if own_v4[base.folder] is not None:                     # (a v4 base: the merged song stays v4)
        info = v4_info(own_v4[base.folder], tmp, entries)
    else:
        info = copy.deepcopy(base.info)
        for e in entries:
            e.pop("_v4", None)
            (e.get("_customData") or {}).pop("difficultyLabel", None)     # (a v4 version's old label: v2's is set)
        for st in info["_difficultyBeatmapSets"]:
            if st.get("_beatmapCharacteristicName") == "Standard":
                st["_difficultyBeatmaps"] = entries
    (tmp / base.info_path.name).write_text(json.dumps(info, indent=2), encoding="utf-8")
    bdir = tmp / ".bsmapper"
    bdir.mkdir(exist_ok=True)
    for n in CARRIED:
        if (base.folder / ".bsmapper" / n).is_file():
            shutil.copy2(base.folder / ".bsmapper" / n, bdir / n)


def _same(a, b) -> bool:
    return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(Path(b).resolve()))


def record_problem(songs_dir, man) -> str | None:
    """Why a merge record (merge.json) of a merged song in `songs_dir` cannot be followed, naming the field; None
    when it is as merge.py writes it: each original "from" a song folder beside the merged one (in `songs_dir`),
    each "archived_to" in one archive folder (not `songs_dir`) under the original's name (or that name and the
    merge's time), a song folder there, the archive a folder next to `songs_dir` (as merge.py's default and
    --archive are), and the player data a PlayerData.dat. unmerge.py moves folders and
    writes the player data where its record says: until 1.9.3 a crafted record moved folders anywhere."""
    from bsmap import OutsideFolder, folder_file
    origs = man.get("originals") if isinstance(man, dict) else None
    if not isinstance(origs, list):
        return "merge.json's originals are not a list"
    archive = None
    for i, o in enumerate(origs):
        if not isinstance(o, dict) or not all(isinstance(o.get(k), str) and o[k].strip() for k in ("from", "archived_to")):
            return f"merge.json's originals[{i}] names no folders"
        f, a = Path(o["from"]), Path(o["archived_to"])
        try:
            folder_file(songs_dir, f.name, f"originals[{i}].from", "merge.json")
        except OutsideFolder as e:
            return str(e)
        if not _same(f.parent, songs_dir):
            return f"merge.json's originals[{i}].from {o['from']!r} is not beside the merged song (in {songs_dir})"
        if a.name not in (f.name, f"{f.name} {man.get('merged')}"):
            return f"merge.json's originals[{i}].archived_to {o['archived_to']!r} is not the original's own name"
        if archive is None:
            archive = a.parent
        if not _same(a.parent, archive) or _same(a.parent, songs_dir) \
                or not _same(Path(a.parent).resolve().parent, Path(songs_dir).resolve().parent):
            return f"merge.json's originals[{i}].archived_to {o['archived_to']!r} is not in the merge's archive folder"
        if a.is_dir() and not any(p.name.lower() == "info.dat" for p in a.iterdir()):
            return f"merge.json's originals[{i}].archived_to {o['archived_to']!r} is no song folder"
    pd = man.get("playerdata")
    if isinstance(pd, dict) and pd.get("path") and Path(str(pd["path"])).name.lower() != "playerdata.dat":
        return f"merge.json's playerdata.path {pd['path']!r} is no PlayerData.dat"
    return None


def _save_merge(bdir: Path, manifest: dict) -> None:
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "merge.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def _roll_back(tmp: Path, new_folder: Path, manifest: dict) -> None:
    """A merge that failed half way undone: PlayerData.dat (and its .bak) as they were, the originals moved
    back, the half-made merged song gone (it did not exist before the run)."""
    pd = manifest.get("playerdata") or {}
    saved = next((d / ".bsmapper" / "playerdata-backup" for d in (tmp, new_folder)
                  if (d / ".bsmapper" / "playerdata-backup").is_dir()), None)
    if pd.get("path") and saved is not None:
        for p_ in saved.iterdir():
            shutil.copy2(p_, Path(pd["path"]).with_name(p_.name))
    for o in reversed(manifest.get("originals", [])):
        src, dst = Path(o["archived_to"]), Path(o["from"])
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
    for d in (tmp, new_folder):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# PlayerData
# ---------------------------------------------------------------------------
def migrate_playerdata(pd_path: Path, mapping: dict, id_map: dict, backup_dir: Path, modes_from: str | None = None) -> dict:
    """mapping: (old_level_id, old_diff_int) -> (new_level_id, new_diff_int), Standard only.
    id_map: old_level_id -> new_level_id (favourites). modes_from: the base version's level id; the
    merged song's other modes (One Saber, ...) are its levels, so only its scores in them move (the
    other versions' stay with them, as the scores of dropped levels do)."""
    res = {"updated_scores": 0, "updated_favourites": 0, "files": []}
    for name in (pd_path.name, pd_path.name + ".bak"):
        p = pd_path.with_name(name)
        if not p.exists():
            continue
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, backup_dir / name)
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        for player in data.get("localPlayers", []):
            for st in player.get("levelsStatsData", []):
                lid = st.get("levelId")
                if lid not in id_map:
                    continue
                if st.get("beatmapCharacteristicName", "Standard") == "Standard":
                    key = (lid, st.get("difficulty"))
                    if key in mapping:
                        st["levelId"], st["difficulty"] = mapping[key]
                        res["updated_scores"] += 1
                elif lid == modes_from:
                    st["levelId"] = id_map[lid]
            favs = player.get("favoritesLevelIds", [])
            if any(f in id_map for f in favs):
                newf = []
                for f in favs:
                    nf = id_map.get(f, f)
                    if nf not in newf:
                        newf.append(nf)
                res["updated_favourites"] += sum(f in id_map for f in favs)
                player["favoritesLevelIds"] = newf
        p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        res["files"].append(str(p))
    return res


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--find", help="CustomLevels folder: list songs that look like duplicates")
    ap.add_argument("--base", help="the version whose audio to keep (default: longest recording)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-fill", action="store_true")
    ap.add_argument("--playerdata", default=str(DEFAULT_PD))
    ap.add_argument("--archive", help="where to move the original folders, a folder next to CustomLevels (default: "
                    "'<CustomLevels> (merged originals)'; until 1.9.3 anywhere)")
    ap.add_argument("--out", help="create the merged song in this folder instead of next to the originals (originals stay, no PlayerData changes)")
    args = ap.parse_args(argv)

    if args.find:
        for g in find_groups(Path(args.find)):
            print(" + ".join(f'"{p.name}"' for p in g))
        return 0
    if len(args.folders) < 2:
        sys.exit("Give at least two song folders (or --find <CustomLevels>).")
    if not args.dry_run and not args.out and game_running():
        sys.exit("Close Beat Saber first.")

    songs = [load_song(f) for f in args.folders]
    own_v4 = {s.folder: v2_view(s) for s in songs}            # (v4 songs read as every song is)
    auds = {s.folder: A.analyze(s.folder / s.song_file) for s in songs}
    if args.base:
        base = next((s for s in songs if s.folder.name == Path(args.base).name), None)
        if base is None:
            sys.exit("--base must be one of the folders")
    else:
        base = max(songs, key=lambda s: (auds[s.folder].duration, auds[s.folder].sr))
    ba = auds[base.folder]
    report = {"base": base.folder.name, "base_duration_s": round(ba.duration, 1), "versions": {}, "levels": []}

    # 1. align
    tmaps = {base.folder: None}
    gaps_of = {base.folder: []}
    for s in songs:
        if s is base:
            continue
        pieces = A.align_pieces(ba, auds[s.folder])
        f, good = A.piecewise_map(pieces)
        share = len(good) / max(len(pieces), 1)
        if share < 0.5:
            sys.exit(f"{s.folder.name}: its audio doesn't match {base.folder.name} (only {share:.0%} lines up). Not merged.")
        tmaps[s.folder] = f
        cov = covered_intervals(f, auds[s.folder].duration)
        # base-time gaps the version never covers (ignoring silence at the very start/end)
        gaps, last = [], 0.0
        for a0, a1 in sorted(cov):
            if a0 - last > 2.0:
                gaps.append((last, a0))
            last = max(last, a1)
        if ba.duration - last > 2.0:
            gaps.append((last, ba.duration))
        gaps = [(g0, g1) for g0, g1 in gaps if ba.loudness(g0, g1) > 0.05]
        gaps_of[s.folder] = gaps
        report["versions"][s.folder.name] = {"lines_up": round(share, 2),
                                             "covers_base_s": [[round(a, 1), round(b, 1)] for a, b in cov],
                                             "not_covered_s": [[round(a, 1), round(b, 1)] for a, b in gaps]}

    # levels the player has a score on (never drop those if it can be helped)
    played = set()
    pdp = Path(args.playerdata)
    if pdp.exists():
        try:
            pdj = json.loads(pdp.read_text(encoding="utf-8-sig"))
            for player in pdj.get("localPlayers", []):
                for st in player.get("levelsStatsData", []):
                    if st.get("highScore", 0) > 0 and st.get("beatmapCharacteristicName", "Standard") == "Standard":
                        played.add((st.get("levelId"), st.get("difficulty")))
        except Exception:  # noqa: BLE001
            pass

    # 2. rate + label
    items = []
    for s in songs:
        for lv in s.levels:
            if lv.characteristic != "Standard" or not lv.notes:
                continue
            m = level_metrics(s, lv)
            sc = score(m)
            items.append({"song": s, "level": lv, "score": sc if sc is not None else DIFF_RANK[lv.difficulty] / 2 + 0.5,
                          "generated": lv.generated, "mapper": mapper_of(s.folder, s.info),
                          "played": (f"custom_level_{s.folder.name}", DIFF_INT[lv.difficulty]) in played})
    items = assign_labels(items)
    for it in items:
        report["levels"].append({"from": it["song"].folder.name, "was": it["level"].difficulty,
                                 "rated": round(it["score"], 2), "now": it["label"] or "(dropped)",
                                 "generated": it["generated"]})

    # 3. build merged level files
    kept_items = [it for it in items if it["label"]]
    mappers = []
    for it in kept_items:
        if not it["generated"] and it["mapper"] not in mappers:
            mappers.append(it["mapper"])
    title, artist = base.title, base.artist
    m = re.match(r"^(.*?) - ", base.folder.name)
    if m:
        artist = m.group(1)             # keep the folder's main-singer naming
    new_name = re.sub(r'[\\/:*?"<>|]', "", f"{artist} - {title} ({', '.join(mappers) or 'merged'})")
    parent = Path(args.out) if args.out else base.folder.parent
    new_folder = merged_folder(parent, new_name, [s.folder for s in songs])
    if not args.out:                                    # (the record unmerge.py follows: as record_problem wants it)
        away = [s.folder.name for s in songs if not _same(s.folder.parent, parent)]
        if away:
            sys.exit(f"Merge versions from one songs folder ({parent}): {', '.join(away)} is elsewhere (or use --out).")
        if args.archive and (_same(args.archive, parent) or not _same(Path(args.archive).resolve().parent, Path(parent).resolve().parent)):
            sys.exit(f"--archive must be a folder next to the songs folder ({parent}), as unmerge.py follows only such.")
        if Path(args.playerdata).name.lower() != "playerdata.dat":
            sys.exit("--playerdata must name a PlayerData.dat.")
    fills = {}
    if not args.no_fill and any(gaps_of[it["song"].folder] for it in kept_items):
        from create_song import build_levels
        need = sorted({it["label"] for it in kept_items if gaps_of[it["song"].folder]}, key=lambda d: DIFF_RANK[d])
        _, _, _, _, gen = build_levels(base.folder / base.song_file, need, bpm=base.bpm, a=ba)
        fills = gen
    files, entries = {}, []
    base_entries = {}
    for st in base.info.get("_difficultyBeatmapSets", []):
        if st.get("_beatmapCharacteristicName") == "Standard":
            for e in st["_difficultyBeatmaps"]:
                base_entries[e["_beatmapFilename"]] = e
    for it in sorted(kept_items, key=lambda it: DIFF_RANK[it["label"]]):
        s, lv, lab = it["song"], it["level"], it["label"]
        own_entry = next(e for st in s.info.get("_difficultyBeatmapSets", []) if st.get("_beatmapCharacteristicName") == "Standard"
                         for e in st["_difficultyBeatmaps"] if e["_beatmapFilename"] == lv.filename)
        e = copy.deepcopy(own_entry)
        note = ""
        if s is base:
            fname, raw, nfill = lv.filename, None, 0
        else:
            raw, kept, dropped = convert_raw(lv, s, tmaps[s.folder], base.bpm, base.song_offset)
            nfill = 0
            if fills.get(lab) and gaps_of[s.folder]:
                from generate import load_stats, q
                nfill = fill_notes(raw, lv.version, fills[lab], gaps_of[s.folder], base.bpm,
                                   q(load_stats(), lab, "hand_gap_p5_s"), base.song_offset)
            slug = re.sub(r"[^A-Za-z0-9]+", "", it["mapper"]) or "map"
            fname = f"{lab}Standard.{slug}{'.generated' if lv.generated else ''}.dat"
            # keep the reaction time the mapper chose (a note speed of 0 is the game's default for the level's
            # own difficulty: until 1.9.1 taken as 10)
            njs = lv.njs if lv.njs > 0.01 else default_njs(lv.difficulty)
            rms = reaction_time_ms(s.bpm, njs, lv.offset)
            e["_noteJumpStartBeatOffset"] = offset_for_reaction(base.bpm, njs, rms)
            for k in ("_beatmapColorSchemeIdx", "_environmentNameIdx"):
                e.pop(k, None)
            files[fname] = raw
            note = f"{kept} notes moved, {dropped} outside the base audio" + (f", {nfill} generated notes fill the parts it never covered" if nfill else "")
        if lab != lv.difficulty and not float(e.get("_noteJumpMovementSpeed", 0) or 0) > 0.01:
            # (a note speed of 0 under its new label would be the new difficulty's default: until 1.9.1 a
            # Hard made the Expert+ then flew at 16) the speed it played at, written out
            e["_noteJumpMovementSpeed"] = default_njs(lv.difficulty)
        e["_difficulty"], e["_difficultyRank"], e["_beatmapFilename"] = lab, DIFF_RANK[lab], fname
        cd = e.setdefault("_customData", {})
        who = "generated" if it["generated"] else it["mapper"]
        cd["_difficultyLabel"] = f"{lab} ({who}{' + generated' if nfill else ''})"
        entries.append(e)
        for r in report["levels"]:
            if r["from"] == s.folder.name and r["was"] == lv.difficulty:
                r["file"] = fname
                if note:
                    r["note"] = note
    report["merged_folder"] = str(new_folder)

    if args.dry_run:
        print(json.dumps(report, indent=1))
        return 0
    if new_folder.exists():
        sys.exit(f"{new_folder} already exists.")

    # 4. write: copy base folder (minus its Standard level files we don't keep), add converted levels. Built
    # outside CustomLevels (in the archive folder; with --out in that folder), its record (merge.json) written
    # before any original is moved and after each step, all put back when a step fails (until 1.9.1 a failure
    # half way left some originals archived, a whole "<name>.tmp-merge" song in CustomLevels that the game
    # listed, and no record: unmerge.py could not help)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = None
    made_archive = False
    if not args.out:
        archive = Path(args.archive) if args.archive else base.folder.parent.with_name(base.folder.parent.name + " (merged originals)")
        made_archive = not archive.exists()
        archive.mkdir(parents=True, exist_ok=True)
    tmp = (archive or parent) / (new_folder.name + ".tmp-merge")
    if tmp.exists():
        shutil.rmtree(tmp)
    manifest = {"merged": stamp, "originals": [], "report": report, "score_moves": [], "complete": False}
    bdir = tmp / ".bsmapper"
    try:
        _write_merged(tmp, base, kept_items, base_entries, files, entries, own_v4)
        _save_merge(bdir, manifest)
        if archive is not None:
            mapping, id_map = {}, {}
            new_id = f"custom_level_{new_folder.name}"
            for s in songs:
                id_map[f"custom_level_{s.folder.name}"] = new_id
            for it in kept_items:
                old = (f"custom_level_{it['song'].folder.name}", DIFF_INT[it["level"].difficulty])
                mapping[old] = (new_id, DIFF_INT[it["label"]])
                manifest["score_moves"].append([old[0], old[1], new_id, DIFF_INT[it["label"]]])
            for s in songs:
                dst = archive / s.folder.name
                if dst.exists():
                    dst = archive / f"{s.folder.name} {stamp}"
                manifest["originals"].append({"from": str(s.folder), "archived_to": str(dst)})
                why = record_problem(parent, manifest)
                if why:                                     # (never a record unmerge.py would refuse)
                    raise SystemExit(f"{s.folder.name}: {why}")
                _save_merge(bdir, manifest)
                shutil.move(str(s.folder), str(dst))
            pd = Path(args.playerdata)
            if pd.exists():
                manifest["playerdata"] = {"path": str(pd), "started": True}
                _save_merge(bdir, manifest)
                manifest["playerdata"] = migrate_playerdata(pd, mapping, id_map, bdir / "playerdata-backup",
                                                            modes_from=f"custom_level_{base.folder.name}")
                manifest["playerdata"]["path"] = str(pd)
            else:
                manifest["playerdata"] = {"skipped": f"{pd} not found"}
        manifest.pop("complete")
        _save_merge(bdir, manifest)
        shutil.move(str(tmp), str(new_folder))
    except BaseException:
        _roll_back(tmp, new_folder, manifest)
        if made_archive and archive.is_dir() and not any(archive.iterdir()):
            archive.rmdir()                                 # (this run made it: until 1.9.1 it stayed, empty)
        raise
    print(json.dumps({**report, "playerdata": manifest.get("playerdata"), "originals": manifest["originals"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
