"""Make a complete Beat Saber custom song from an audio file alone, or add audio-based
levels to a song that already exists.

Usage:
    python create_song.py <audio file> --out <CustomLevels folder>
        [--difficulties Easy,Normal,Hard,Expert,ExpertPlus] [--title T] [--artist A]
        [--bpm 120] [--seed 1] [--dry-run]
    python create_song.py --into "<existing song folder>" [--difficulties Easy,Normal] [--dry-run]

Steps:
  1. Read the audio (ogg/egg, mp3, wav, flac). Find the tempo, every beat and where the
     bars start (with --into: the beat grid the human mapper already set is used).
  2. Build every requested level on its own from the audio (placement.py): a steady rhythm
     that follows the bars and the loud/quiet parts, the song's own moves (a moves file kept
     with the song, see --moves; else general moves for its type of music) mixed with
     idioms from human maps, two-hand hits on the strongest beats.
  3. Add arcs, chains, bombs and walls where they fit (elements.py), a simple light show,
     a cover image, and write Info.dat + song.egg.

Output folder: "<Artist> - <Title> (generated)"; with --into the new levels are added to
the song (restore.py undoes it). Nothing else is touched.

File format (--format): v3 by default (Info.dat v2 + v3 level files: every game version since
1.20 and every tool reads it). v2 for old tools and old game versions (no arcs or chains: the
format has none). v4 for the newest layout (Info.dat v4, AudioData.dat, one shared lightshow
file). Levels added with --into follow the song: a v4 song takes v4 levels, an older song
v3 (or v2 if asked).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import audio as A  # noqa: E402
from bsmap import DIFF_RANK, DIFFS, Level, Note, Song, offset_for_reaction  # noqa: E402
from generate import choose_swings, load_stats, plan_notes, q, targets_for  # noqa: E402
from metrics import level_metrics  # noqa: E402
from placement import bar_phase, build_level, load_library  # noqa: E402


MOVES_FILE = "moves.json"      # a song's own moves live with the song: <song folder>/.bsmapper/moves.json


def song_moves(folder: Path | None, path: str | None = None) -> dict | None:
    """The song's own moves: the file given with --moves, else the one saved with the song.
    Moves belong to one song, so they are kept in that song's folder; the skill itself ships
    none (see references/song-moves.md for how to write them). None = use general moves."""
    p = Path(path) if path else (Path(folder) / ".bsmapper" / MOVES_FILE if folder else None)
    if p is None or not p.exists():
        if path:
            sys.exit(f"No moves file at {path}")
        return None
    try:
        c = json.loads(p.read_text(encoding="utf-8"))
        defs = c["move_defs"]
        assert isinstance(defs, dict) and defs, "move_defs is empty"
        for name, mv in defs.items():
            assert mv.get("steps"), f"move {name!r} has no steps"
            for step in mv["steps"]:
                assert step and set(step) <= {"L", "R"}, f"move {name!r}: a step needs L and/or R"
                for x, y, d in step.values():
                    assert 0 <= x <= 3 and 0 <= y <= 2 and 0 <= d <= 7, f"move {name!r}: lane 0-3, row 0-2, direction 0-7"
    except (KeyError, ValueError, TypeError, AssertionError) as e:
        sys.exit(f"{p} is not a usable moves file ({e}). See references/song-moves.md for the format.")
    c["file"] = "this song's own moves"
    return c


def save_song_moves(folder: Path, path: str) -> None:
    """Keep the moves given with --moves in the song's folder, so later rebuilds find them."""
    dst = Path(folder) / ".bsmapper" / MOVES_FILE
    if Path(path).resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


# ---------------------------------------------------------------------------
# lights
# ---------------------------------------------------------------------------
def make_lights(notes: list[Note], beats, a: A.Audio, bpm: float) -> list[dict]:
    ev = []

    def add(t, typ, val):
        if t >= 0:
            ev.append({"_time": round(t * bpm / 60.0, 4), "_type": typ, "_value": val, "_floatValue": 1})
    for i, bt in enumerate(beats):
        if bt < 0 or bt > a.duration:
            continue
        loud = a.loudness(bt, bt + 60.0 / bpm)
        add(bt, 0, 1 if i % 2 else 5)                      # back lasers alternate blue/red every beat
        if i % 4 == 0:
            add(bt, 1, 3 if (i // 4) % 2 else 7)           # ring lights fade
            add(bt, 12, int(min(8, 1 + loud * 7)))         # laser speed follows loudness
            add(bt, 13, int(min(8, 1 + loud * 7)))
        if i % 8 == 0:
            add(bt, 8, 0)                                   # ring spin
        if i % 16 == 0:
            add(bt, 9, 0)                                   # ring zoom
    for n in notes:                                        # side lasers flash with each hand
        add(n.t, 2 if n.c == 0 else 3, 6 if n.c == 0 else 2)
    strong = np.quantile([a.percentile(n.t) for n in notes], 0.9) if notes else 1
    for n in notes:
        if a.percentile(n.t) >= strong:
            add(n.t, 4, 6 if n.c == 0 else 2)                # centre light on the big hits
    ev.sort(key=lambda e: (e["_time"], e["_type"]))
    return ev


FORMATS = ("v2", "v3", "v4")
LADDER_STEP = 0.2        # a new level should rate at least this far from its neighbours (1 = one whole difficulty)


def drop_v2_extras(levels: dict) -> None:
    """The v2 format has no chains and (before its last revision) no arcs: leave both out."""
    for lv in levels.values():
        lv.raw = {"sliders": [], "burstSliders": []}
        lv.arcs = lv.chains = 0


def level_data(lv: Level, fmt: str, beats, a, bpm: float, v4_version: str = "4.0.0") -> dict:
    """The level file's content in the asked format. v4 keeps its lights in the song's lightshow file."""
    import elements as E
    if fmt == "v2":
        return E.beatmap_v2(lv.notes, lv.walls, lv.bombs, make_lights(lv.notes, beats, a, bpm))
    if fmt == "v4":
        return E.beatmap_v4(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []), v4_version)
    return level_json(lv, beats, a, bpm)


def write_song_v4(folder: Path, title: str, artist: str, bpm: float, a, beats, levels: dict) -> None:
    """Info.dat v4, AudioData.dat (tempo), one lightshow file and the v4 level files of a new song.
    song.egg and the cover must already be in the folder."""
    import elements as E
    info_a = sf.info(str(folder / "song.egg"))
    seconds = info_a.frames / info_a.samplerate
    audio_data = {"version": "4.0.0", "songChecksum": "", "songSampleCount": info_a.frames, "songFrequency": info_a.samplerate,
                  "bpmData": [{"si": 0, "ei": info_a.frames, "sb": 0, "eb": round(seconds * bpm / 60.0, 6)}], "lufsData": []}
    (folder / "AudioData.dat").write_text(json.dumps(audio_data), encoding="utf-8")
    hardest = levels[max(levels, key=lambda d: DIFF_RANK[d])]
    (folder / "Lightshow.dat").write_text(
        json.dumps(E.lightshow_v4(make_lights(hardest.notes, beats, a, bpm)), separators=(",", ":")), encoding="utf-8")
    entries = []
    for d, lv in sorted(levels.items(), key=lambda kv: DIFF_RANK[kv[0]]):
        (folder / lv.filename).write_text(json.dumps(level_data(lv, "v4", beats, a, bpm), separators=(",", ":")), encoding="utf-8")
        entries.append({"characteristic": "Standard", "difficulty": d,
                        "beatmapAuthors": {"mappers": ["beat-saber-mapper (generated)"], "lighters": ["beat-saber-mapper (generated)"]},
                        "environmentNameIdx": 0, "beatmapColorSchemeIdx": 0,
                        "noteJumpMovementSpeed": lv.njs, "noteJumpStartBeatOffset": lv.offset,
                        "beatmapDataFilename": lv.filename, "lightshowDataFilename": "Lightshow.dat"})
    info = {"version": "4.0.1",
            "song": {"title": title, "subTitle": "", "author": artist},
            "audio": {"songFilename": "song.egg", "songDuration": round(seconds, 3), "audioDataFilename": "AudioData.dat",
                      "bpm": bpm, "lufs": 0.0, "previewStartTime": preview_start(a), "previewDuration": 10.0},
            "songPreviewFilename": "song.egg", "coverImageFilename": "cover.png",
            "environmentNames": ["DefaultEnvironment"], "colorSchemes": [], "difficultyBeatmaps": entries}
    (folder / "Info.dat").write_text(json.dumps(info, indent=2), encoding="utf-8")


def level_json(lv: Level, beats, a, bpm: float) -> dict:
    """v3 beatmap (arcs and chains need v3; every game version since 1.20 reads it)."""
    import elements as E
    return E.beatmap_v3(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []),
                        make_lights(lv.notes, beats, a, bpm))


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def write_cover(path: Path, title: str):
    """A simple 256x256 gradient PNG, coloured from the title (no external libraries)."""
    h = zlib.crc32(title.encode("utf-8"))
    c1 = ((h >> 16) & 255, (h >> 8) & 255, h & 255)
    c2 = (255 - c1[1] // 2, c1[2] // 2, 255 - c1[0] // 3)
    rows = []
    for y in range(256):
        row = bytearray([0])
        for x in range(256):
            f = (x + y) / 510.0
            row += bytes(int(c1[i] * (1 - f) + c2[i] * f) for i in range(3))
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows), 9)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    path.write_bytes(png)


def write_audio(src: Path, dst: Path):
    info = sf.info(str(src))
    if src.suffix.lower() in (".ogg", ".egg") and info.subtype == "VORBIS":
        shutil.copy2(src, dst)            # already what Beat Saber wants
        return "copied"
    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    # in small blocks: libsndfile overflows the stack when a whole song is encoded in one call
    with sf.SoundFile(str(dst), "w", samplerate=sr, channels=data.shape[1], format="OGG", subtype="VORBIS") as f:
        for i in range(0, len(data), 4096):
            f.write(data[i:i + 4096])
    return f"converted from {info.format}/{info.subtype}"


def tags(src: Path) -> tuple[str, str]:
    title = artist = ""
    try:
        with sf.SoundFile(str(src)) as f:
            md = f.copy_metadata()
            title, artist = md.get("title", ""), md.get("artist", "")
    except Exception:  # noqa: BLE001
        pass
    if not title:
        stem = src.stem
        if " - " in stem:
            artist2, title = stem.split(" - ", 1)
            artist = artist or artist2
        else:
            title = stem
    return title.strip(), (artist or "Unknown").strip()


def preview_start(a: A.Audio) -> float:
    w = int(10 / a.hop_s)
    if len(a.rms) <= w:
        return 0.0
    c = np.convolve(a.rms, np.ones(w), mode="valid")
    return round(float(np.argmax(c) * a.hop_s), 2)


def safe_name(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "", s).strip()


def add_elements(lv: Level, a: A.Audio, beats, bpm: float, stats: dict, seed: int, with_elements: bool = True):
    """Arcs, chains, bombs and walls for a finished level (see elements.py)."""
    import elements as E
    rng = random.Random(seed * 31 + DIFF_RANK[lv.difficulty])
    d = lv.difficulty
    lv.bombs = E.make_bombs(lv.notes, a, bpm, d, rng, beats) if with_elements else []
    lv.walls = E.make_walls(lv.notes, lv.bombs, a, bpm, d, q(stats, d, "wall_seconds_per_min"), rng)
    arcs = E.make_arcs(lv.notes, a, bpm, d, rng) if with_elements else []
    heads = {(s["b"], s["c"]) for s in arcs}
    chains = [ch for ch in (E.make_chains(lv.notes, a, bpm, d, rng) if with_elements else [])
              if (ch["b"], ch["c"]) not in heads]
    lv.raw = {"sliders": arcs, "burstSliders": chains}
    lv.arcs, lv.chains = len(arcs), len(chains)
    lv.version = "3.3.0"


def build_levels(src: Path, wanted: list[str], bpm: float | None = None, seed: int = 1, title: str = "", artist: str = "",
                 stats: dict | None = None, a: A.Audio | None = None, independent: bool = True,
                 with_elements: bool = True, style: str = "dance", choreo: dict | None = None,
                 beats_override=None, info: dict | None = None, neighbours: dict | None = None):
    """Audio file -> (audio, bpm, beats, song, {difficulty: Level}). Writes nothing.

    independent=True (default): every level is built directly from the audio with that
    difficulty's own targets, moves and random seed. independent=False: build Expert+ from
    the audio and derive the easier levels from it (like generate.py does for human maps).
    style "dance": the song's own moves or its music type's; "standard": idioms from human maps only.
    beats_override: beat times to use instead of tracking them (e.g. the beat grid a human
    mapper already set for this song). info: filled with what was decided.
    neighbours: {difficulty: rating} of the levels the song already has and keeps. Each new
    level is then tuned (denser and faster, or sparser and slower) until the rating model
    puts it above every easier level and below every harder one, so the song's ladder stays
    in order whatever the human mapper's idea of "Hard" or "Expert" was."""
    stats = stats or load_stats()
    a = a or A.analyze(src)
    if beats_override is not None:
        beats = np.asarray(beats_override, dtype=float)
    elif bpm:
        beats = A.track_beats(a, bpm)
    else:
        bpm, beats = A.find_beats(a)
    bpm = round(float(bpm), 3)
    profile = A.music_profile(a, beats, bpm)
    family = profile["family"]
    own = None
    if style == "dance":
        lib = load_library()
        own = choreo["move_defs"] if choreo and choreo.get("move_defs") else lib.get(family, lib["pop"])["moves"]
    bar = bar_phase(a, beats, mapper_grid=beats_override is not None)
    if info is not None:
        info.update({"music_type": family, "music_profile": profile,
                     "moves": ((choreo or {}).get("file") if choreo and choreo.get("move_defs") else f"general {family} moves")
                     if style == "dance" else "idioms from human maps only",
                     "beat_grid": "from the existing map" if beats_override is not None else "tracked from the audio",
                     "bar_starts_on_beat": bar})
    song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", title, artist, bpm, "song.egg", 0.0)

    def build(d: str, push: float = 0.0):
        """push > 0: harder than this difficulty's usual targets (denser, faster); < 0: easier."""
        tg = targets_for(stats, d, q(stats, d, "sps"), d)
        if push:
            f = 1.1 ** push
            tg["sps"] *= f
            tg["min_any_gap"] = max(0.09, tg["min_any_gap"] / f)
            tg["min_hand_gap"] = max(0.14, tg["min_hand_gap"] / f)
            tg["njs"] = float(min(22, max(8, round(tg["njs"] + 0.6 * push))))
            tg["reaction_ms"] = min(1500.0, max(450.0, tg["reaction_ms"] * 0.97 ** push))
        return build_level(a, beats, stats, d, random.Random(seed * 100 + DIFF_RANK[d]), bpm, tg, own, bar,
                           whole_share=q(stats, d, "sub_1_frac", default=0.6))

    levels = {}
    if independent:
        import difficulty
        rated = {DIFF_RANK[k]: v for k, v in (neighbours or {}).items()}
        fitted = {}
        built_sps = 0.0                                     # density of the densest easier level built in this run
        for d in sorted(wanted, key=lambda x: DIFF_RANK[x]):
            lv, _ = build(d)
            song.timeline(lv)
            if neighbours is not None:
                rank = DIFF_RANK[d]
                lo = max((r for k, r in rated.items() if k < rank), default=None)
                hi = min((r for k, r in rated.items() if k > rank), default=None)
                want_lo = lo + LADDER_STEP if lo is not None else -9.0
                want_hi = hi - LADDER_STEP if hi is not None else 9.0
                tol = 0.02
                if want_lo > want_hi:                       # the neighbours are close: aim between them
                    want_lo = want_hi = (lo + hi) / 2.0
                    tol = max(0.05, (hi - lo) / 4.0)
                push, best = 0.0, None
                for _ in range(10):
                    m = level_metrics(song, lv)
                    r = difficulty.score(m) or 0.0
                    miss = max(want_lo - r, r - want_hi, 0.0)
                    if miss <= tol and m.get("sps", 0) < built_sps * 1.05 and r + 0.1 < want_hi:
                        miss, r_low = tol + 0.1, True       # in order by rating, but sparser than the level below
                    else:
                        r_low = r < want_lo
                    if best is None or miss < best[0]:
                        best = (miss, lv, push, r)
                    if miss <= tol:
                        break
                    push += (1.0 if r_low else -1.0) * (2.0 if miss > 0.6 else 1.0)
                    if not -8.0 <= push <= 10.0:
                        break
                    lv, _ = build(d, push)
                    song.timeline(lv)
                _, lv, push, r = best
                rated[rank] = r
                built_sps = max(built_sps, level_metrics(song, lv).get("sps", 0.0))
                fitted[d] = {"rated": round(r, 2), "tuned": push,
                             "in_order": (lo is None or r > lo) and (hi is None or r < hi)}
            levels[d] = lv
        if info is not None and fitted:
            info["ladder"] = fitted
    else:
        top_diff = "ExpertPlus"
        top, pos_of = build(top_diff)
        song.timeline(top)

        # beat strength for deriving easier levels comes from the beat grid, not the map
        def metric(s):
            p = pos_of.get(id(s[0]), 0.0)
            return 1.0 if abs(p - round(p)) < 1e-6 else 0.55 if abs(p * 2 - round(p * 2)) < 1e-6 else 0.25

        top_sps = level_metrics(song, top)["sps"]
        for d in sorted(wanted, key=lambda x: DIFF_RANK[x]):
            if d == top_diff:
                lv = top
            else:
                tg = targets_for(stats, d, top_sps, top_diff)
                notes = plan_notes(choose_swings(song, top, tg, a, metric=metric), d, tg)
                lv = Level(d, "Standard", f"{d}Standard.generated.dat", "2.6.0", tg["njs"],
                           offset_for_reaction(bpm, tg["njs"], tg["reaction_ms"]), notes, [], [])
                song.timeline(lv)
            levels[d] = lv
    for lv in levels.values():   # after deriving, so the easier levels are built from the plain Expert+
        add_elements(lv, a, beats, bpm, stats, seed, with_elements)
        song.timeline(lv)
    return a, bpm, beats, song, levels


def human_grid(song, a: A.Audio):
    """The beat grid a human mapper already set for this song by hand (BPM + where the beats
    fall), as beat times; None when the song has tempo changes or no human level. It is more
    exact than tracking the beat again, so hits land squarely on the beat. Only the grid is
    used, none of the mapper's notes. Levels of any mode count (e.g. One Saber)."""
    human = sorted((lv for lv in song.levels if lv.notes and not lv.generated),
                   key=lambda lv: (lv.characteristic == "Standard", DIFF_RANK.get(lv.difficulty, 0)))
    if not human or human[-1].bpm_changes or abs(song.song_offset) > 1e-6:
        return None
    from metrics import grid_phase
    phase = grid_phase(human[-1].notes)
    if song.regions:                                        # v4: the tempo regions of AudioData.dat (also follow tempo changes)
        n = int(song.sec_to_beat(a.duration)) + 2
        return np.array([song.beat_to_sec(k + phase) for k in range(n)])
    n = int(a.duration * song.bpm / 60.0) + 2
    return (np.arange(n) + phase) * 60.0 / song.bpm


def remap_beats(lv: Level, song, bpm: float) -> None:
    """Levels are built on a plain grid (beat = seconds * bpm / 60). A v4 song counts beats by
    the tempo regions in its AudioData.dat instead: move every object to those beat numbers."""
    def f(b):
        return round(song.sec_to_beat(b * 60.0 / bpm), 4)
    for n in lv.notes:
        n.b = f(n.b)
    for o in lv.bombs:
        o.b = f(o.b)
    for w in lv.walls:
        b0, b1 = f(w.b), f(w.b + w.d)
        w.b, w.d = b0, round(b1 - b0, 4)
    for s in lv.raw.get("sliders", []) + lv.raw.get("burstSliders", []):
        s["b"], s["tb"] = f(s["b"]), f(s["tb"])


def remap_lights(events: list[dict], song, bpm: float) -> list[dict]:
    return [{**e, "_time": round(song.sec_to_beat(e["_time"] * 60.0 / bpm), 4)} for e in events]


def add_into(folder: Path, args, wanted: list[str] | None) -> int:
    """Add audio-based levels to an existing song (its own audio and BPM), with the
    same backup/manifest as generate.py, so restore.py undoes it."""
    from bsmap import load_song
    from generate import backup, write_manifest
    song = load_song(folder)
    ours = {lv.difficulty for lv in song.levels if lv.characteristic == "Standard" and lv.filename.endswith(".audio.generated.dat")}
    have = {lv.difficulty for lv in song.levels if lv.characteristic == "Standard"}
    if args.replace:
        have -= ours                    # levels this tool made from the audio earlier are built again
    if wanted is None:
        wanted = [d for d in DIFFS if d not in have]       # every missing level, easier and harder ones
    clash = [d for d in wanted if d in have]
    if clash:
        sys.exit(f"{', '.join(clash)} already exist in this song; leave them or remove them first.")
    if not wanted:
        print("Nothing to do: every difficulty exists.")
        return 0
    v4 = song.info_version.startswith("4")
    fmt = args.format or ("v4" if v4 else "v3")
    if v4 != (fmt == "v4"):
        sys.exit("This song is in the v4 format, so its levels must be v4 too." if v4 else
                 "This song is in the older format (Info.dat v2); it can take v2 or v3 levels, not v4.")
    a = A.analyze(folder / song.song_file)
    grid = human_grid(song, a)
    human = sorted((lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and not lv.generated),
                   key=lambda lv: DIFF_RANK[lv.difficulty])
    info: dict = {}
    # the levels that stay, rated on one scale: the new ones are tuned to fit between them
    import difficulty
    stay = {lv.difficulty: difficulty.score(level_metrics(song, lv)) or 0.0 for lv in song.levels
            if lv.characteristic == "Standard" and lv.notes and lv.difficulty not in wanted}
    _, bpm, beats, gsong, levels = build_levels(folder / song.song_file, wanted, bpm=song.bpm, seed=args.seed,
                                                title=song.title, artist=song.artist,
                                                a=a, independent=not args.derived, with_elements=not args.no_elements,
                                                style=args.style, choreo=song_moves(folder, args.moves),
                                                beats_override=grid, info=info,
                                                neighbours=None if args.derived else stay)
    if fmt == "v2":
        drop_v2_extras(levels)
    report = {"song": folder.name, "method": "audio, Expert+ then derived" if args.derived else "audio, each level on its own",
              "format": fmt, "bpm": bpm, **{k: v for k, v in info.items() if k not in ("music_profile", "ladder")}, "levels": {}}
    for d, lv in levels.items():
        m = level_metrics(gsong, lv, a)
        report["levels"][d] = {**info.get("ladder", {}).get(d, {}),
                               "notes": len(lv.notes), "swings_per_s": round(m.get("sps", 0), 2), "njs": lv.njs,
                               "reaction_ms": round(m.get("reaction_ms", 0)), "arcs": lv.arcs, "chains": lv.chains,
                               "bombs": len(lv.bombs), "walls": len(lv.walls), "on_sounds": round(m.get("onset_hit_frac", 0), 2)}
    if args.dry_run:
        print(json.dumps(report, indent=1))
        return 0
    import elements as E
    from bsmap import set_level_entry
    bdir = backup(song)
    new_files = []
    like = human[-1].difficulty if human else None          # colours, environment and lightshow come from here
    if v4 and not any(e.get("lightshowDataFilename") for e in song.info.get("difficultyBeatmaps", [])):
        # a v4 level needs a lightshow file; the song has none, so make a simple one
        first = levels[min(levels, key=lambda d: DIFF_RANK[d])]
        (folder / "Lightshow.generated.dat").write_text(
            json.dumps(E.lightshow_v4(remap_lights(make_lights(first.notes, beats, a, bpm), song, bpm)), separators=(",", ":")), encoding="utf-8")
        new_files.append("Lightshow.generated.dat")
    for d, lv in sorted(levels.items(), key=lambda kv: DIFF_RANK[kv[0]]):
        fn = f"{d}Standard.audio.generated.dat"
        if v4:
            # v4 keeps tempo in AudioData.dat and lights in the song's lightshow file
            remap_beats(lv, song, bpm)
            ver = human[-1].version if human and human[-1].version.startswith("4") else "4.0.0"
            data = E.beatmap_v4(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []), ver)
            label = "beat-saber-mapper (generated from the audio)"
        else:
            data = level_data(lv, fmt, beats, a, bpm)
            label = f"{d} (from audio)"
        (folder / fn).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        set_level_entry(song, d, fn, lv.njs, lv.offset, label, like)
        if v4 and not next(e for e in song.info["difficultyBeatmaps"] if e.get("beatmapDataFilename") == fn).get("lightshowDataFilename"):
            next(e for e in song.info["difficultyBeatmaps"] if e.get("beatmapDataFilename") == fn)["lightshowDataFilename"] = "Lightshow.generated.dat"
        new_files.append(fn)
    song.info_path.write_text(json.dumps(song.info, indent=2), encoding="utf-8")
    if args.moves:
        save_song_moves(folder, args.moves)
    write_manifest(bdir, song, new_files, report)
    print(json.dumps(report, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="?", help="audio file (not needed with --into)")
    ap.add_argument("--out", help="folder to create the song folder in (e.g. CustomLevels)")
    ap.add_argument("--into", help="add audio-based levels to this existing song folder instead (uses its audio and BPM)")
    ap.add_argument("--derived", action="store_true",
                    help="build Expert+ and derive the easier levels from it (default: every level built on its own, so each is unique)")
    ap.add_argument("--no-elements", action="store_true", help="notes and walls only: no arcs, chains or bombs")
    ap.add_argument("--replace", action="store_true",
                    help="with --into: build the levels this tool made from the audio earlier again (human-made levels are never touched)")
    ap.add_argument("--style", choices=["dance", "standard"], default="dance",
                    help="dance: the song's own moves or its music type's, mixed with idioms from human maps (default); "
                         "standard: idioms only")
    ap.add_argument("--moves", "--choreo", dest="moves",
                    help="a moves file written for this song (format: references/song-moves.md). It is saved with the "
                         "song, so later runs find it by themselves. Without one, general moves for the song's type of music are used")
    ap.add_argument("--difficulties", help="comma list (default: all five; with --into: every missing one, easier and "
                                           "harder, each tuned to rate between the levels the song already has)")
    ap.add_argument("--format", choices=FORMATS,
                    help="file format to write: v3 (default for a new song), v2 (oldest; no arcs or chains) or v4 (newest: "
                         "Info.dat v4, AudioData.dat, shared lightshow). With --into the default follows the song")
    ap.add_argument("--title")
    ap.add_argument("--artist")
    ap.add_argument("--bpm", type=float, help="override the detected tempo")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an existing generated folder of the same name")
    args = ap.parse_args(argv)

    wanted = [d.strip() for d in args.difficulties.split(",") if d.strip()] if args.difficulties else None
    for d in wanted or []:
        if d not in DIFFS:
            sys.exit(f"Unknown difficulty {d}; use {', '.join(DIFFS)}")
    if args.into:
        return add_into(Path(args.into), args, wanted)
    wanted = wanted or list(DIFFS)
    if not args.audio or not args.out:
        sys.exit("Give an audio file and --out <folder> (or --into <song folder>).")
    src = Path(args.audio)
    title, artist = tags(src)
    title, artist = args.title or title, args.artist or artist
    binfo: dict = {}
    a, bpm, beats, song, levels = build_levels(src, wanted, bpm=args.bpm, seed=args.seed, title=title, artist=artist,
                                               independent=not args.derived, with_elements=not args.no_elements,
                                               style=args.style, choreo=song_moves(None, args.moves), info=binfo)

    fmt = args.format or "v3"
    if fmt == "v2":
        drop_v2_extras(levels)
    report = {"title": title, "artist": artist, "format": fmt, "bpm": bpm, "duration_s": round(a.duration, 1),
              "style": args.style, "music_type": binfo.get("music_type"), "moves": binfo.get("moves"), "levels": {}}
    for d, lv in levels.items():
        m = level_metrics(song, lv, a)
        report["levels"][d] = {"notes": len(lv.notes), "swings_per_s": round(m.get("sps", 0), 2),
                               "njs": lv.njs, "reaction_ms": round(m.get("reaction_ms", 0)),
                               "arcs": lv.arcs, "chains": lv.chains, "bombs": len(lv.bombs),
                               "walls": len(lv.walls), "on_sounds": round(m.get("onset_hit_frac", 0), 2)}
    folder = Path(args.out) / safe_name(f"{artist} - {title} (generated)")
    report["folder"] = str(folder)
    if args.dry_run:
        print(json.dumps(report, indent=1))
        return 0
    if folder.exists():
        if not args.force or not (folder / ".bsmapper-created").exists():
            sys.exit(f"{folder} already exists" + ("" if (folder / ".bsmapper-created").exists() else " and was not made by this tool")
                     + ". Use --force to replace a folder this tool made.")
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    report["audio"] = write_audio(src, folder / "song.egg")
    write_cover(folder / "cover.png", f"{artist}{title}")
    if fmt == "v4":
        write_song_v4(folder, title, artist, bpm, a, beats, levels)
    entries = []
    for d, lv in levels.items() if fmt != "v4" else ():
        (folder / lv.filename).write_text(json.dumps(level_data(lv, fmt, beats, a, bpm), separators=(",", ":")), encoding="utf-8")
        entries.append({"_difficulty": d, "_difficultyRank": DIFF_RANK[d], "_beatmapFilename": lv.filename,
                        "_noteJumpMovementSpeed": lv.njs, "_noteJumpStartBeatOffset": lv.offset,
                        "_customData": {"_difficultyLabel": f"{d} (generated)"}})
    info = {"_version": "2.0.0", "_songName": title, "_songSubName": "", "_songAuthorName": artist,
            "_levelAuthorName": "beat-saber-mapper", "_beatsPerMinute": bpm, "_songTimeOffset": 0, "_shuffle": 0,
            "_shufflePeriod": 0.5, "_previewStartTime": preview_start(a), "_previewDuration": 10,
            "_songFilename": "song.egg", "_coverImageFilename": "cover.png", "_environmentName": "DefaultEnvironment",
            "_allDirectionsEnvironmentName": "GlassDesertEnvironment",
            "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": entries}]}
    if fmt != "v4":
        (folder / "Info.dat").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (folder / ".bsmapper-created").write_text("made by beat-saber-mapper create_song.py\n", encoding="utf-8")
    if args.moves:
        save_song_moves(folder, args.moves)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
