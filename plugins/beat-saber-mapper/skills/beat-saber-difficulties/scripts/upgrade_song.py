"""Bring custom songs up to what the game does for its own songs. Each part on its own, or together:

  --loudness  the song's audio at the loudness the game plays its own songs at (loudness.py: -6 LUFS in
              the file, which the game plays 5 dB quieter: at its own songs' -11 LUFS). Inside the
              song nothing changes (its quiet and loud parts keep their difference). The audio is
              encoded again as Ogg Vorbis (quality ~0.9); audio in another format (.wav, .mp3) goes
              into a new .egg file that Info.dat names. A build record (audit.py's) made on the old
              audio follows the new file, as nothing moved in time.
  --length    Info.dat v4, so the song list shows the song's length, as it does for the game's own
              songs (the game shows it only for a v4 Info.dat). The level files stay as they are:
              under a v4 Info.dat the game reads v2 and v3 level files as before (their own lights,
              the song's BPM, their own tempo changes); the mods' data in Info.dat (labels, needed
              mods, contributors) under v4's names, without v2's "_". Needs a game that reads v4 (1.34.5 and later,
              game.py): when the game's version cannot be found the script stops with exit code 3
              (ask the user).
  --tail      the song's end cut 1.5 s after its music is last heard (30 dB under its usual level: a
              fade-out past hearing, a long ring or a noise after the last note), faded out over those
              1.5 s, as the game's own songs end (create_song.prepare_audio does the same for a new
              song); never closer than 2 s after the last object of any of its levels, and only when
              that takes 1 s or more off. Its length (v4 Info.dat), tempo map and preview follow. The
              audio is encoded again (with --loudness too: once).
  --mark-custom / --unmark-custom
              "[Custom]" at the end of the song's subtitle (the small text after its title in the
              song list), for a custom song that is also one of the game's own songs: the two are told
              apart in the list and in a search. The game marks custom songs in no way of its own.
  --cover     the song's cover made as the mapping wiki wants it: square (the middle of a wider or
              taller picture) and 256-512 px, in its own format and file (cover_art.fit_cover). Needs
              Pillow (pip install pillow); without it the cover stays and the report says so.
With none of these: --loudness, --length and --tail.

    python upgrade_song.py "<song folder or CustomLevels>" [...] [--loudness] [--length] [--tail]
                           [--mark-custom | --unmark-custom] [--cover] [--dry-run] [--undo [--force]]
    (--undo --dry-run: what an --undo would put back, nothing changed)

Each run keeps what it changes in the song's .bsmapper/upgrade-<time>/ (Info.dat, the audio file, a
tempo file it shortens, the cover) and
--undo puts back the latest run's, taking away the files it added; Info.dat only when that run changed
it. It does so only while every file the run changed is still as the run left it: when another tool
changed one since, the song is left as it is and the report names the files (undo that change first,
or --undo --force, which loses it). Nothing is upgraded or undone while an audio swap or lead-in waits
(swap_audio.py). A custom song's ID is its folder
name, so its scores, play counts and favourite stay. restore.py puts back the Info.dat a song had
before its first generated levels: run this again after it. Close Beat Saber first.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

CUSTOM_MARK = "[Custom]"
TAIL_MIN_CUT_S = 1.0     # --tail cuts a song's end only when that takes this much off (the audio is encoded again)
UPGRADE_DIR = "upgrade-"
SWAP_WAITING = ("an audio swap or lead-in is waiting (swap_audio.py): check it, then --finish it "
                "(or --undo it) first")
GENERATED_MAPPER = "beat-saber-mapper (generated)"


def song_folders(paths: list[str]) -> list[Path]:
    """Song folders: each path that holds an Info.dat, and every song folder inside one that does not
    (a CustomLevels folder)."""
    out = []
    for a in paths:
        p = Path(a)
        if _info_path(p):
            out.append(p)
        elif p.is_dir():
            out += sorted(q for q in p.iterdir() if q.is_dir() and _info_path(q))
    return out


def _info_path(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    return next((p for p in folder.iterdir() if p.name.lower() == "info.dat" and p.is_file()), None)


def _read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8-sig"))


def _free_name(folder: Path, name: str) -> str:
    stem, ext = name.rsplit(".", 1)
    k = 1
    while (folder / name).exists():
        k += 1
        name = f"{stem}{k}.{ext}"
    return name


# ---------------------------------------------------------------------------
# subtitle mark
# ---------------------------------------------------------------------------
def marked(sub: str) -> str:
    sub = (sub or "").strip()
    return sub if CUSTOM_MARK in sub else (f"{sub} {CUSTOM_MARK}" if sub else CUSTOM_MARK)


def unmarked(sub: str) -> str:
    return re.sub(r"\s*" + re.escape(CUSTOM_MARK), "", sub or "").strip()


def set_subtitle(info: dict, fn) -> tuple[str, str]:
    if str(info.get("version", "")).startswith("4"):
        song = info.setdefault("song", {})
        old = song.get("subTitle", "")
        song["subTitle"] = fn(old)
        return old, song["subTitle"]
    old = info.get("_songSubName", "")
    info["_songSubName"] = fn(old)
    return old, info["_songSubName"]


# ---------------------------------------------------------------------------
# Info.dat v2 -> v4 (the level files stay)
# ---------------------------------------------------------------------------
def _hex(c) -> str:
    """A v2 colour ({r, g, b[, a]}, 0-1) as v4 writes it (RRGGBBAA)."""
    def ch(v):
        return max(0, min(255, int(round(float(v) * 255))))
    return "".join(f"{ch(c.get(k, 1.0 if k == 'a' else 0.0)):02X}" for k in "rgba")


def _scheme_v4(s: dict) -> dict:
    """A v2 colour scheme as Info.dat 4.0.1 writes it. The game uses a 4.0.1 scheme's block and wall
    colours only with overrideNotes and its light colours only with overrideLights; a v2 scheme is
    used whole when its useOverride is on (and not at all when it is off), so both follow that."""
    cs = s.get("colorScheme", {}) or {}
    use = bool(s.get("useOverride", True))
    out = {"useOverride": use, "colorSchemeName": cs.get("colorSchemeId", "custom"), "overrideNotes": use, "overrideLights": use}
    for k in ("saberAColor", "saberBColor", "obstaclesColor", "environmentColor0", "environmentColor1",
              "environmentColorW", "environmentColor0Boost", "environmentColor1Boost", "environmentColorWBoost"):
        if isinstance(cs.get(k), dict):
            out[k] = _hex(cs[k])
    return out


def tempo_data(folder: Path, info: dict, frames: int, sr: int) -> dict:
    """AudioData.dat for a v2 song: its BPMInfo.dat tempo map when it has one, else its BPM from the
    start (the game reads older level files by the BPM and their own tempo changes either way)."""
    from bsmap import read_bpminfo
    bpm = float(info.get("_beatsPerMinute", 120) or 120)
    regions = _regions_within(read_bpminfo(folder), frames / sr)
    bpm_data = [{"si": int(round(s0 * sr)), "ei": int(round(s1 * sr)), "sb": round(b0, 6), "eb": round(b1, 6)}
                for s0, s1, b0, b1 in regions] if regions else \
        [{"si": 0, "ei": int(frames), "sb": 0, "eb": round(frames / sr * bpm / 60.0, 6)}]
    return {"version": "4.0.0", "songChecksum": "", "songSampleCount": int(frames), "songFrequency": int(sr),
            "bpmData": bpm_data, "lufsData": []}


def _regions_within(regions: list, end_s: float) -> list:
    """Tempo regions (sec0, sec1, beat0, beat1) that end by end_s: a region past it shortened at its
    own tempo (so every beat keeps its time), those starting after it left out."""
    out = []
    for s0, s1, b0, b1 in regions:
        if s0 >= end_s - 1e-6:
            continue
        if s1 > end_s and s1 > s0:
            b1 = b0 + (b1 - b0) * (end_s - s0) / (s1 - s0)
            s1 = end_s
        out.append((s0, s1, b0, b1))
    return out


def _tempo_files_within(folder: Path, info: dict, frames: int, sr: int) -> dict:
    """The song's tempo files (v4 AudioData.dat, v2 BPMInfo.dat) for its audio shortened to `frames`
    samples: their sample counts and the regions past the end shortened (_regions_within).
    {file name: new content}, only the files that change."""
    from bsmap import folder_file, read_json
    out = {}
    end_s = frames / sr
    name = (info.get("audio") or {}).get("audioDataFilename")
    p = folder_file(folder, name, "audio.audioDataFilename")    # (until 1.9.1 a name leading out of the folder too)
    if p is not None and p.exists():
        ad = read_json(p)
        freq = float(ad.get("songFrequency", sr)) or float(sr)
        rows = [(float(r.get("si", 0)) / freq, float(r.get("ei", 0)) / freq, float(r.get("sb", 0)), float(r.get("eb", 0)))
                for r in ad.get("bpmData", [])]
        cut = _regions_within(rows, end_s)
        new = dict(ad, songSampleCount=int(round(end_s * freq)),
                   bpmData=[{"si": int(round(s0 * freq)), "ei": int(round(s1 * freq)), "sb": round(b0, 6), "eb": round(b1, 6)}
                            for s0, s1, b0, b1 in cut],
                   lufsData=[dict(r, ei=min(int(r.get("ei", 0)), int(round(end_s * freq)))) for r in ad.get("lufsData", [])
                             if int(r.get("si", 0)) < int(round(end_s * freq))])
        if new != ad:
            out[name] = new
    bp = next((q for q in folder.iterdir() if q.name.lower() == "bpminfo.dat"), None)
    if bp is not None:
        try:
            d = read_json(bp)
        except (ValueError, OSError):
            d = None
        if isinstance(d, dict):
            freq = float(d.get("_songFrequency", sr)) or float(sr)
            rows = [(float(r.get("_startSampleIndex", 0)) / freq, float(r.get("_endSampleIndex", 0)) / freq,
                     float(r.get("_startBeat", 0)), float(r.get("_endBeat", 0))) for r in d.get("_regions", [])]
            cut = _regions_within(rows, end_s)
            new = dict(d, _songSampleCount=int(round(end_s * freq)),
                       _regions=[{"_startSampleIndex": int(round(s0 * freq)), "_endSampleIndex": int(round(s1 * freq)),
                                  "_startBeat": round(b0, 6), "_endBeat": round(b1, 6)} for s0, s1, b0, b1 in cut])
            if new != d:
                out[bp.name] = new
    return out


def tail_cut(folder: Path, y, sr: int) -> tuple[object, dict]:
    """--tail: the song's audio (samples x channels) ending TAIL_KEEP_S after its music is last heard
    (create_song.heard_end), faded out over them, but never closer than TAIL_AFTER_LAST_S after the
    last object of its levels. (the shortened audio, what was done), or (None, why not) when it ends
    there already or the cut would take off less than TAIL_MIN_CUT_S."""
    import numpy as np
    from bsmap import load_song, object_end
    from create_song import TAIL_AFTER_LAST_S, TAIL_KEEP_S, heard_end
    total = len(y) / sr
    heard = heard_end(y, sr)
    if heard is None:
        return None, {"tail": "left: the audio is silent or too short to tell"}
    song = load_song(folder)
    if song.song_offset:                                    # (the note names what works it in: until 1.9.1 nothing)
        from swap_audio import offset_fix
        return None, {"tail": f"left: the song has a time offset (_songTimeOffset): {offset_fix(folder, song.song_file)}, "
                              "then --tail"}
    last = object_end(song)
    end = heard + TAIL_KEEP_S if last is None else max(heard + TAIL_KEEP_S, last + TAIL_AFTER_LAST_S)
    done = {"heard_until_s": round(heard, 2), "last_object_s": None if last is None else round(last, 2)}
    after = f"{total - heard:.1f} s after its music is last heard" + ("" if last is None else f", {total - last:.1f} s after its last object")
    if end > total - TAIL_MIN_CUT_S:
        return None, {**done, "tail": f"as it was: it ends {after}"}
    n = int(round(end * sr))
    out = np.array(y[:n], dtype=np.float32, copy=True)
    k = min(n, int(round(TAIL_KEEP_S * sr)))
    out[n - k:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, k))).astype(np.float32)[:, None]
    now = f"{end - heard:.1f} s after its music is last heard" + ("" if last is None else f", {end - last:.1f} s after its last object")
    return out, {**done, "tail": f"{total - end:.1f} s of quiet tail cut: it ended {after}, now {now} (faded out over the last {TAIL_KEEP_S:.1f} s)"}


def _fit_preview(info: dict, end_s: float) -> bool:
    """The song list's preview kept inside audio that now ends at end_s (Info.dat v2 or v4). True
    when it moved."""
    au = info.get("audio") if isinstance(info.get("audio"), dict) else None
    start_k, len_k, d = ("previewStartTime", "previewDuration", au) if au is not None else ("_previewStartTime", "_previewDuration", info)
    start, dur = float(d.get(start_k, 0) or 0), float(d.get(len_k, 10) or 10)
    if start + dur <= end_s:
        return False
    d[start_k] = round(max(0.0, end_s - dur - 1.0), 3)
    return True


def v4_custom(cd):
    """A v2 Info.dat's customData (mods' data) under the names an Info.dat v4 has for it: every key without
    v2's leading underscore ("_difficultyLabel" -> "difficultyLabel", "_requirements", "_colorLeft", the
    contributors' "_name" ...), inside lists and nested data too; a key in both forms keeps the one without.
    (Until 1.9.1 Info.dat v4 kept v2's names, which readers of v4 and the plugin's own tools do not know: a
    level added later beside such a level took over its mapper's label and the mods it asks for.)"""
    if isinstance(cd, list):
        return [v4_custom(x) for x in cd]
    if not isinstance(cd, dict):
        return cd
    out = {}
    for k, v in cd.items():
        n = k[1:] if isinstance(k, str) and len(k) > 1 and k.startswith("_") else k
        if n != k and n in cd:
            continue
        out[n] = v4_custom(v)
    return out


def info_v4(folder: Path, info: dict, frames: int, sr: int, info_version: str, lufs: float,
            lightshow: str, audio_data: str) -> dict:
    """The v4 Info.dat of a song with Info.dat v2 (2.0.0 or 2.1.0), its level files as they are."""
    names = [n for n in info.get("_environmentNames", []) if n] or [info.get("_environmentName") or "DefaultEnvironment"]
    all_dir = info.get("_allDirectionsEnvironmentName") or "GlassDesertEnvironment"
    schemes = [_scheme_v4(s) for s in info.get("_colorSchemes", []) if isinstance(s, dict)]
    level_author = info.get("_levelAuthorName", "")
    entries = []
    for st in info.get("_difficultyBeatmapSets", []):
        ch = st.get("_beatmapCharacteristicName", "Standard")
        for b in st.get("_difficultyBeatmaps", []):
            fn = b.get("_beatmapFilename", "")
            if "_environmentNameIdx" in b and 0 <= int(b["_environmentNameIdx"]) < len(names):
                ei = int(b["_environmentNameIdx"])
            elif ch in ("360Degree", "90Degree"):          # (2.0.0: one environment for the rotating modes)
                if all_dir not in names:
                    names.append(all_dir)
                ei = names.index(all_dir)
            else:
                ei = 0
            mapper = GENERATED_MAPPER if fn.endswith(".generated.dat") else level_author
            e = {"characteristic": ch, "difficulty": b.get("_difficulty"),
                 "beatmapAuthors": {"mappers": [mapper] if mapper else [], "lighters": [mapper] if mapper else []},
                 "environmentNameIdx": ei, "beatmapColorSchemeIdx": int(b.get("_beatmapColorSchemeIdx", 0) or 0),
                 "noteJumpMovementSpeed": b.get("_noteJumpMovementSpeed", 0),
                 "noteJumpStartBeatOffset": b.get("_noteJumpStartBeatOffset", 0),
                 "beatmapDataFilename": fn, "lightshowDataFilename": lightshow}
            if b.get("_customData"):
                e["customData"] = v4_custom(b["_customData"])   # (mods' data: labels, colours; the game skips it)
            entries.append(e)
    out = {"version": info_version,
           "song": {"title": info.get("_songName", ""), "subTitle": info.get("_songSubName", ""),
                    "author": info.get("_songAuthorName", "")},
           "audio": {"songFilename": info.get("_songFilename", "song.egg"), "songDuration": round(frames / sr, 3),
                     "audioDataFilename": audio_data, "bpm": float(info.get("_beatsPerMinute", 120) or 120),
                     "lufs": round(float(lufs), 2), "previewStartTime": info.get("_previewStartTime", 12),
                     "previewDuration": info.get("_previewDuration", 10)},
           "songPreviewFilename": info.get("_songFilename", "song.egg"),
           "coverImageFilename": info.get("_coverImageFilename", ""),
           "environmentNames": names, "colorSchemes": schemes, "difficultyBeatmaps": entries}
    if info.get("_customData"):
        out["customData"] = v4_custom(info["_customData"])
    return out


# ---------------------------------------------------------------------------
# one song
# ---------------------------------------------------------------------------
def fitted_cover(folder: Path, info: dict) -> tuple[str | None, bytes | None, str]:
    """(file name, new bytes, what was found) for the song's cover made square and 256-512 px
    (cover_art.fit_cover); the bytes are None when it fits already or cannot be fitted here."""
    import cover_art as CA
    name = info.get("coverImageFilename") or info.get("_coverImageFilename") or ""
    from bsmap import folder_file
    path = folder_file(folder, name, "the cover's file name")
    if path is None or not path.is_file():
        return None, None, "no cover file" + (f" ({name})" if name else "")
    data = path.read_bytes()
    kind = CA._kind(data)
    size = CA.image_size(data)
    if not kind or not size:
        return name, None, "left as it is: not a PNG or JPEG"
    lacks = CA.cover_notes(size)
    if not lacks:
        return name, None, f"fits already ({size[0]}×{size[1]})"
    new, _ = CA.fit_cover(data, kind)
    got = CA.image_size(new)
    if new == data or not got or CA.cover_notes(got):
        return name, None, f"left as it is ({' and '.join(lacks)}): fitting it needs Pillow (pip install pillow)"
    return name, new, f"{size[0]}×{size[1]} → {got[0]}×{got[1]}"


def upgrade(folder: Path, loud: bool, length: bool, mark: str | None, game_fmt: dict | None, dry_run: bool,
            tail: bool = False, cover: bool = False) -> dict:
    import soundfile as sf
    from bsmap import OutsideFolder, check_info_names, folder_file
    ip = _info_path(folder)
    info = _read(ip)
    try:                                    # (a song naming a file outside its folder is left alone: until 1.9.1
        check_info_names(folder, info)      # the run read and wrote the audio, cover and audio data it named)
    except OutsideFolder as e:
        return {"song": folder.name, "skipped": str(e)}
    v4 = str(info.get("version", "")).startswith("4")
    audio_name = (info.get("audio", {}).get("songFilename") if v4 else info.get("_songFilename")) or "song.egg"
    audio = folder_file(folder, audio_name)
    rep: dict = {"song": folder.name}
    if (folder / ".bsmapper" / "audio-swap-pending").exists():     # (its --undo would take this run away)
        return {**rep, "skipped": SWAP_WAITING}
    if not audio.is_file():
        return {**rep, "skipped": f"no audio file ({audio_name})"}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")     # (to the microsecond: two runs never share a folder)
    bdir = folder / ".bsmapper" / f"{UPGRADE_DIR}{stamp}"
    changed_info, added, audio_new = False, [], None
    rewritten: dict[str, dict] = {}                         # other files it changes (their new content)
    new_info = json.loads(json.dumps(info))
    work = None
    lufs_now = None
    y = sr = None
    cut = False
    if loud or tail:
        y, sr = sf.read(str(audio), dtype="float32", always_2d=True)
    if tail:
        short, done_tail = tail_cut(folder, y, sr)
        rep["tail"] = done_tail
        if short is not None:
            y, cut = short, True
    if loud:
        import loudness as LD
        out, done = LD.to_game_level(y, sr)
        rep["loudness"] = done
        lufs_now = done.get("lufs", done.get("lufs_before"))
        if "left" not in done or cut:
            audio_new = (out, sr, done)
    elif cut:
        audio_new = (y, sr, {"gain_db": 0.0})
    if audio_new is not None:
        frames, rate = len(audio_new[0]), int(audio_new[1])
    else:
        si = sf.info(str(audio))
        frames, rate = si.frames, si.samplerate
    if length:
        if v4:
            au = new_info.setdefault("audio", {})
            if not au.get("songDuration"):
                au["songDuration"] = round(frames / rate, 3)
                changed_info = True
                rep["length"] = "added to its Info.dat v4"
            else:
                rep["length"] = "shown already (Info.dat v4)"
        elif float(info.get("_songTimeOffset", 0) or 0):        # (the note names what works it in: until 1.9.1 nothing)
            from swap_audio import offset_fix
            rep["length"] = ("left: the song has a time offset (_songTimeOffset), which Info.dat v4 has no place for: "
                             f"{offset_fix(folder, audio_name)}, then --length")
        elif game_fmt and game_fmt.get("format") != "v4":
            rep["length"] = f"left: Beat Saber {game_fmt.get('version')} shows no length for custom songs (1.34.5 and later do)"
        else:
            ad = _free_name(folder, "AudioData.dat")
            ls = _free_name(folder, "Lightshow.dat")
            new_info = info_v4(folder, info, frames, rate, (game_fmt or {}).get("info_version", "4.0.1"),
                               lufs_now if lufs_now is not None else 0.0, ls, ad)
            files = {ad: tempo_data(folder, info, frames, rate)}
            import elements as E
            files[ls] = E.lightshow_v4([])                  # (read only for v4 level files; this song has none)
            added = list(files)
            changed_info = True
            rep["length"] = f"Info.dat v4: the song list shows {int(frames / rate // 60)}:{int(frames / rate % 60):02d}"
    if loud and lufs_now is not None and str(new_info.get("version", "")).startswith("4"):
        val = round(float(lufs_now), 2)                     # (the file's loudness, as the game's own songs carry it)
        if new_info.setdefault("audio", {}).get("lufs") != val:
            new_info["audio"]["lufs"] = val
            changed_info = True
    if cut:                                                 # (the shorter audio: its length, tempo map and preview)
        if str(new_info.get("version", "")).startswith("4"):
            au = new_info.setdefault("audio", {})
            if au.get("songDuration") != round(frames / rate, 3):
                au["songDuration"] = round(frames / rate, 3)
                changed_info = True
        rewritten = {k: v for k, v in _tempo_files_within(folder, new_info, frames, rate).items() if k not in added}
        if _fit_preview(new_info, frames / rate):
            changed_info = True
            rep["preview"] = "moved inside the shorter audio"
    if mark:
        old, new = set_subtitle(new_info, marked if mark == "mark" else unmarked)
        if old != new:
            changed_info = True
            rep["subtitle"] = [old, new]
        else:
            rep["subtitle"] = "as it was"
    egg = None
    if audio_new is not None and audio.suffix.lower() not in (".ogg", ".egg"):
        # the audio is encoded again as Ogg Vorbis: a .wav/.mp3/.flac song gets a new .egg, Info.dat naming
        # it, the old file kept in the run's folder (until 1.9.1 the Vorbis went into the old file's name,
        # which then no longer said what it holds)
        egg = _free_name(folder, audio.stem + ".egg")
        _rename_audio(new_info, audio.name, egg, rep)
        changed_info = True
    cover_new = None                                        # (the cover's file name and its new bytes)
    if cover:
        cname, cbytes, rep["cover"] = fitted_cover(folder, new_info)
        if cbytes is not None:
            cover_new = (cname, cbytes)
    if not changed_info and audio_new is None and not rewritten and cover_new is None:
        rep["changed"] = "nothing"
        return rep
    if dry_run:
        rep["dry_run"] = True
        return rep
    import restore as R
    no_folder = not bdir.parent.exists()
    manifest = {"when": stamp, "info": ip.name, "added": [], "audio": None, "sounds": False, "changed": []}
    # (all or nothing, the run's record too: a stop half way puts the song back as it was, its folder in .bsmapper
    # gone; until 1.9.1 that folder stayed, and a stop after the writes left the song changed with no record)
    try:
        bdir.mkdir(parents=True)
        shutil.copy2(ip, bdir / ip.name)
        if audio_new is not None:
            import tempfile
            import timing as TM
            from create_song import OGG_COMPRESSION_AGAIN, encode_ogg
            shutil.copy2(audio, bdir / audio.name)
            manifest["audio"] = audio.name
            sj = folder / ".bsmapper" / TM.SOUNDS_FILE
            if sj.exists():
                shutil.copy2(sj, bdir / TM.SOUNDS_FILE)
                manifest["sounds"] = True
            out, sr, done = audio_new
            work = tempfile.mkdtemp(prefix="bsmapper-upgrade-")
            tmp_egg = Path(work) / audio.name
            encode_ogg(out, sr, tmp_egg, OGG_COMPRESSION_AGAIN)     # (already lossy: encoded again at a high quality)
            dst = folder / egg if egg else audio
            if egg:
                manifest["added"].append(egg)
            shutil.copy2(tmp_egg, dst)
            if dst != audio:
                audio.unlink()
            vr = keep_voice_record(folder, (bdir / audio.name).stat().st_size, dst.stat().st_size, bdir)
            if vr:
                manifest["voice_record"] = vr
            _carry_caches(bdir / audio.name, dst, float(done.get("gain_db", 0.0)), sr, len(out))
        for name, content in rewritten.items():
            shutil.copy2(folder / name, bdir / name)
            manifest["changed"].append(name)
            (folder / name).write_text(json.dumps(content, separators=(",", ":")), encoding="utf-8")
        if cover_new is not None:
            name, content = cover_new
            shutil.copy2(folder / name, bdir / name)
            manifest["changed"].append(name)
            (folder / name).write_bytes(content)
        if added:
            for name in added:
                (folder / name).write_text(json.dumps(files[name], separators=(",", ":")), encoding="utf-8")
                manifest["added"].append(name)
        if changed_info:
            ip.write_text(json.dumps(new_info, indent=2, ensure_ascii=False), encoding="utf-8")
        left = [ip.name] if changed_info else []            # (each file as the run left it: --undo checks them)
        left += ([audio.name] if audio_new is not None else []) + manifest["changed"] + manifest["added"]
        left = list(dict.fromkeys(left))
        record = {**manifest, "info_changed": changed_info, "left": {n: R.fingerprint(folder / n) for n in left}}
        (bdir / "upgrade.json").write_text(json.dumps({**record, "report": rep}, indent=1, ensure_ascii=False), encoding="utf-8")
    except BaseException:
        _put_back(folder, bdir, manifest)
        shutil.rmtree(bdir, ignore_errors=True)
        if no_folder and bdir.parent.is_dir() and not any(bdir.parent.iterdir()):
            bdir.parent.rmdir()
        raise
    finally:
        if work:
            shutil.rmtree(work, ignore_errors=True)
    return rep


def _rename_audio(info: dict, old: str, new: str, rep: dict) -> None:
    """The song's audio file named `new` in Info.dat data (v2 or v4; v4's preview file too when it was the
    same file)."""
    if str(info.get("version", "")).startswith("4"):
        au = info.setdefault("audio", {})
        au["songFilename"] = new
        if info.get("songPreviewFilename") in (None, "", old):
            info["songPreviewFilename"] = new
    else:
        info["_songFilename"] = new
    rep["audio_file"] = [old, new]


def keep_voice_record(folder: Path, old_size: int, new_size: int, bdir: Path) -> dict | None:
    """The song's build record (audit.py's voice_record.json) kept for audio encoded again with nothing
    moved in time (its loudness, a shorter end): the size of the audio it was built on is the new file's,
    so the audit keeps using it (until 1.9.1 it was dropped: every by-design note came back as an item).
    Only when the record was built on the old audio; the record as it was is kept in the run's folder
    `bdir`. Returns {"from", "to", "left": its fingerprint now} for --undo, else None."""
    import audit
    import restore as R
    p = folder / ".bsmapper" / audit.RECORD_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("audio_size") != old_size or old_size == new_size:
        return None
    shutil.copy2(p, bdir / audit.RECORD_FILE)
    d["audio_size"] = new_size
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return {"from": old_size, "to": new_size, "left": R.fingerprint(p)}


def _voice_record_back(folder: Path, bdir: Path, vr: dict | None) -> None:
    """keep_voice_record undone: the record as it was, while it is as the run left it; one another tool
    changed since keeps its contents, with the audio size as it was while it is still the one the run set."""
    if not vr:
        return
    import audit
    import restore as R
    p = folder / ".bsmapper" / audit.RECORD_FILE
    if R.fingerprint(p) == vr.get("left") and (bdir / audit.RECORD_FILE).is_file():
        shutil.copy2(bdir / audit.RECORD_FILE, p)
        return
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(d, dict) and d.get("audio_size") == vr.get("to"):
        d["audio_size"] = vr.get("from")
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")


def _carry_caches(old: Path, new: Path, gain_db: float, sr: int, frames: int) -> None:
    """The voice separated from the old audio, and the sounds the checks heard in it, kept for the new
    file (the same music, louder, or ending sooner: `frames` samples): nothing is separated again, and
    check.py judges every block against the sounds it judged before."""
    try:
        import vocals
        vocals.carry_over(old, new, 0.0, frames / sr, gain_db)
    except Exception:  # noqa: BLE001  (a cache only: separated again when needed)
        pass
    try:
        import timing as TM
        sj = new.parent / ".bsmapper" / TM.SOUNDS_FILE
        d = None
        if sj.exists():
            d = json.loads(sj.read_text(encoding="utf-8"))
            if not (d.get("audio") == new.name and d.get("crc") == TM.file_crc(old)):
                d = None
        if d is None:
            m = TM.music_of(old)
            if m is None:
                return
            d = {"from": old.name, "lead_in_s": 0.0, "mix": [round(float(t), 4) for t in m.mix_onsets],
                 "voice": [round(float(t), 4) for t in m.voice_onsets] if m.voice is not None else None}
        end_s = frames / sr                                 # (--tail: the sounds after the new end go)
        for k in ("mix", "voice"):
            if isinstance(d.get(k), list):
                d[k] = [t for t in d[k] if t <= end_s]
        d.update({"audio": new.name, "size": new.stat().st_size, "crc": TM.file_crc(new)})
        sj.parent.mkdir(exist_ok=True)
        sj.write_text(json.dumps(d), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _put_back(folder: Path, bdir: Path, manifest: dict, info: bool = True) -> None:
    """The files a run changed, as they were before it; its Info.dat with `info` (a run that failed
    half way: always)."""
    import timing as TM
    for name in manifest.get("added", []):
        (folder / name).unlink(missing_ok=True)
    if manifest.get("audio") and (bdir / manifest["audio"]).exists():
        shutil.copy2(bdir / manifest["audio"], folder / manifest["audio"])
        sj = folder / ".bsmapper" / TM.SOUNDS_FILE
        if manifest.get("sounds") and (bdir / TM.SOUNDS_FILE).exists():
            shutil.copy2(bdir / TM.SOUNDS_FILE, sj)         # (the record the song had)
        else:
            sj.unlink(missing_ok=True)                      # (made for the new file)
    for name in manifest.get("changed", []):
        if (bdir / name).exists():
            shutil.copy2(bdir / name, folder / name)
    _voice_record_back(folder, bdir, manifest.get("voice_record"))
    if info and (bdir / manifest["info"]).exists():
        shutil.copy2(bdir / manifest["info"], folder / manifest["info"])


def run_changed_info(man: dict, bdir: Path) -> bool:
    """Whether a run changed the song's Info.dat (its --undo puts Info.dat back only then). A run's
    record says so; one made before records did (1.6.3 and older) is read from its report: a new
    subtitle, length or preview, or the loudness or end of a song with an Info.dat v4 (a run that only
    fitted the cover never changed it)."""
    if "info_changed" in man:
        return bool(man["info_changed"])
    rep = man.get("report") or {}
    if isinstance(rep.get("subtitle"), list) or "preview" in rep \
            or str(rep.get("length", "")).startswith(("Info.dat v4", "added to its Info.dat v4")):
        return True
    if "loudness" not in rep and "tail" not in rep:
        return False
    try:
        return str(_read(bdir / man["info"]).get("version", "")).startswith("4")
    except (OSError, ValueError):
        return True                                         # (not known: put back, as such runs always were)


def undo(folder: Path, force: bool = False, dry_run: bool = False) -> dict:
    """Put back what the latest run changed, when every file it changed is still as it left it; with
    `force` also over another tool's later change (which is then lost). With dry_run: what it would put
    back, changing nothing (until 1.9.1 --undo --dry-run undid)."""
    import restore as R
    if (folder / ".bsmapper" / "audio-swap-pending").exists():
        return {"song": folder.name, "undo": f"left as it is: {SWAP_WAITING}"}
    runs = sorted((folder / ".bsmapper").glob(UPGRADE_DIR + "*")) if (folder / ".bsmapper").is_dir() else []
    runs = [r for r in runs if (r / "upgrade.json").exists()]
    if not runs:
        return {"song": folder.name, "undo": "nothing to undo"}
    last = runs[-1]
    man = json.loads((last / "upgrade.json").read_text(encoding="utf-8"))
    from bsmap import OutsideFolder, check_record_names
    names_ = [(k, man[k]) for k in ("info", "audio") if k in man] + [(k, n) for k in ("changed", "added") for n in man.get(k) or []] \
        + [("left", n) for n in (man.get("left") or {})]
    try:                                                # (a crafted record: until 1.9.1 followed anywhere)
        check_record_names(folder, names_, f".bsmapper/{last.name}/upgrade.json")
    except OutsideFolder as e:
        return {"song": folder.name, "undo": f"left as it is: {e}"}
    info = run_changed_info(man, last)
    names = ([man["info"]] if info else []) + ([man["audio"]] if man.get("audio") else []) \
        + list(man.get("changed", [])) + list(man.get("added", []))
    since = R.changed_since(folder, man.get("left"), names, last / "upgrade.json")
    if since and not force:
        return {"song": folder.name, "undo": f"left as it is: changed after the run of {man.get('when')}",
                "changed_since": since, "kept": f".bsmapper/{last.name}",
                "next": "undo what changed them first, or --undo --force (that later change is lost)"}
    if dry_run:
        return {"song": folder.name, "dry_run": True, "undo": f"would put back as before {man.get('when')}",
                "would_remove": man.get("added", []), "audio": "would be put back" if man.get("audio") else "unchanged",
                "info": "would be put back" if info else "unchanged (the run did not change it)",
                **({"files_put_back": man["changed"]} if man.get("changed") else {}),
                **({"over_later_changes": since} if since else {})}
    _put_back(folder, last, man, info)
    shutil.rmtree(last)
    return {"song": folder.name, "undo": f"put back as before {man.get('when')}",
            "removed": man.get("added", []), "audio": "put back" if man.get("audio") else "unchanged",
            "info": "put back" if info else "unchanged (the run did not change it)",
            **({"files_put_back": man["changed"]} if man.get("changed") else {}),
            **({"over_later_changes": since} if since else {})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="song folders, or a CustomLevels folder (every song in it)")
    ap.add_argument("--loudness", action="store_true", help="the audio at the game's loudness")
    ap.add_argument("--length", action="store_true", help="Info.dat v4: the song list shows its length")
    ap.add_argument("--tail", action="store_true", help="the quiet tail after the music cut, as the game's own songs end")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--mark-custom", action="store_true", help=f"add {CUSTOM_MARK} to the subtitle")
    g.add_argument("--unmark-custom", action="store_true", help=f"take {CUSTOM_MARK} off the subtitle")
    ap.add_argument("--cover", action="store_true", help="the cover square and 256-512 px, as the mapping wiki wants (Pillow)")
    ap.add_argument("--game", help="the Beat Saber folder, when it is not found by itself")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back what the latest run changed")
    ap.add_argument("--force", action="store_true",
                    help="with --undo: also over files another tool changed since (that change is lost)")
    args = ap.parse_args(argv)
    folders = song_folders(args.folders)
    if not folders:
        sys.exit("No song folders found (a song folder holds an Info.dat).")
    import game as G
    if not args.dry_run and G.running():
        sys.exit("Close Beat Saber first.")
    if args.undo:
        for f in folders:
            print(json.dumps(undo(f, args.force, args.dry_run), ensure_ascii=False))
        return 0
    if args.force:
        sys.exit("--force goes with --undo only.")
    mark = "mark" if args.mark_custom else ("unmark" if args.unmark_custom else None)
    loud, length, tail = args.loudness, args.length, args.tail
    if not (loud or length or mark or tail or args.cover):
        loud = length = tail = True
    game_fmt = G.choose_format(None, near=folders[0], given=args.game) if length else None   # (stops: ask the user)
    for f in folders:
        try:
            rep = upgrade(f, loud, length, mark, game_fmt, args.dry_run, tail, args.cover)
        except Exception as e:  # noqa: BLE001  (one song's trouble does not stop the rest)
            rep = {"song": f.name, "error": f"{e.__class__.__name__}: {e}"}
        print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
