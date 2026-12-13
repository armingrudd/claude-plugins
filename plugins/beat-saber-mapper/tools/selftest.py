"""Quick self-test: build a whole song from a synthetic drum track and check every level.

    python tools/selftest.py

Makes 70 seconds of a simple beat (bass drum, snare, hi-hat and a held tone) in a temporary
folder, runs create_song.py on it, and checks the result the way check.py does, plus the rules
this tool promises: no problems, hits on the beat, down cuts in the bottom row, no top row on
Easy/Normal, levels in order of difficulty, and the preview page (every level and object in it,
no problem marked, flow breaks included) and its server; then the tempo map (BPMInfo.dat), walls for
an idle stretch, evening out a ladder, putting a longer recording under the song (swap_audio.py:
lined up, filled on the beat, --undo and --finish), the voice cache (separated again by model, moved
with a lead-in), badly timed lyrics, fix_timing's second look and bombs, a lead-in for a song that
starts at once (swap_audio.py --lead-in), the plugin's version check and update (no network),
restore.py and the fixers' --undo keeping the order of the changes (and the song's own records),
the scores merge.py and unmerge.py move (made-up player data), and the footprint check refusing a
folder with no songs, and mapper_moves.py on a made-up human level; a song's own figures (a
made-up moves file: poses, sections, the bars' plan, the blocks placed as its poses) and One Saber
levels (every kind of cut on a dance of down and up cuts), the sung lines' rules (chorus, verse, line ends and starts, made-up syllables), the triplet
feel, saved lyrics and moves moved by the audio's lead-in, the busiest 4 s eased, check.py's sharp
turns after a rest, the beat grid --into builds on and judges by, levels thinned from a harder one
tidied, and a song's missing levels filled in order of rating and density; the rules check.py, the
preview and the fixers share, on made-up blocks and walls (a block drawn twice, stacks, the same colour in
front of the eyes, flicks, two hands cutting inwards, arc ends, walls one row high, crouch walls, a wall
just gone, One Saber blocks hidden on screen), the type of music set by hand, lyrics in presentation
forms, the levels' labels, cover_art.py under python -I, bombs on an arc's path, copies in a mapper's
level, two hands cutting opposite ways in the top row turned back (fix_cubes.py, its arc with them),
and One Saber levels' own ladder (built calmer under a level too close, check.py's note,
ladder.py making one again and --undo); the format each game version gets (and a stop to ask when
no game is found), the game's loudness, upgrade_song.py (length, [Custom], loudness, --undo; its
--undo and ladder.py's never over another tool's later change, Info.dat only when the run changed
it, --force, a run of 1.6.3 or older by its report and time, nothing while a swap waits), a lead
instrument's line on made-up parts, the top row's caps, crossed arms (a dance's crossed wrists
too), no blocks after a fade-out, walls to lean away from or crouch under, and the lights by the
BSMG wiki's lighting guides (the music, not the cuts; the kick and the snare; a drop's wind-up and dark
beat, dim with bombs; laser speeds by the notes; each environment's care), and the wiki's jump settings
(reaction time at most 1200 ms, jump distance 24-30 m), environment (never Glass Desert outside 360° and
90° levels) and cover (square, 256-512 px; upgrade_song.py --cover); and what a library's rebuild showed was
missing: an arc's own direction turned with its block, no torn pose from the generator's windows, a One
Saber block moved to another row where it shows, the hands' colours held to the game's own, bombs never
laid on one another, stacks turned along their line, a crossed block's own lane, a block moved to its own
hand's side, the kick's beat under a riff 3:2 from it, no ballad at 158 BPM, the tempo note over 180 BPM;
fix_wiki.py, the hot start, crowded arcs and --strict, v4 entries, merge's stacks, the human top level lifted
(ladder.py) and the lyrics' grid of shifts (align.py); and what the same rebuild taught besides: a new song's
finished ladder parted, its type of music kept with it, a song built again named as its folder built
before, check.py's range notes as one note where the rating reads the level as another difficulty, and the
One Saber view marks with no tempo passed; and 1.8.0's lessons: plain lyrics read, timed from the voice (a
stand-in aligner), kept and saved, the separated parts' buried hits heard as sounds (check.py, the audit and
the places for blocks), and an arc's first block turned from a dot or added on the voice's attack. Not
covered: merging itself
(it needs two recordings of one song). Uses no real music. Exit code 1 on any failure.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parent.parent / "skills" / "beat-saber-difficulties" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import check  # noqa: E402
import create_song  # noqa: E402
from bsmap import DIFFS, load_song, read_tempo_regions  # noqa: E402

BPM, SECONDS, SR = 120.0, 70, 44100


def drum_track() -> np.ndarray:
    rng = np.random.default_rng(3)
    y = np.zeros(SECONDS * SR, dtype=np.float32)
    beat = 60.0 / BPM

    def add(t, sound):
        i = int(t * SR)
        seg = sound[:max(0, len(y) - i)]
        y[i:i + len(seg)] += seg
    tt = np.arange(int(0.25 * SR)) / SR
    kick = (np.sin(2 * np.pi * (110 * np.exp(-tt * 18) + 45) * tt) * np.exp(-tt * 14)).astype(np.float32)
    snare = (rng.standard_normal(len(tt)) * np.exp(-tt * 22) * 0.5).astype(np.float32)
    hat = (rng.standard_normal(int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / SR * 90) * 0.2).astype(np.float32)
    n_beats = int(SECONDS / beat) - 4
    for b in range(4, n_beats):
        section = (b // 16) % 4                              # quiet, normal, busy, normal
        t = b * beat
        if b % 2 == 0:
            add(t, kick)
        elif section != 0:
            add(t, snare)
        if section == 2:
            add(t + beat / 2, hat)
            if b % 4 == 3:
                add(t + beat / 4, hat)
        if b % 8 == 0:                                       # a tone held for two beats
            n = int(2 * beat * SR)
            env = np.minimum(1.0, np.arange(n) / 500.0) * 0.25
            add(t, (np.sin(2 * np.pi * 440 * np.arange(n) / SR) * env).astype(np.float32))
    return y / max(1.0, float(np.abs(y).max()))


def preview_checks(song, fmt: str) -> list[str]:
    """The preview page of a generated song: every level and object is in it, the audio is
    packed in, no placeholder is left, and the review finds none of the problems the
    generator promises to avoid."""
    import re
    import preview
    fails = []
    html, report = preview.build_page(song.folder)
    m = re.search(r"const SONG = (\{.*?\});\n", html)
    if not m or any(k in html for k in ("__AUDIO__", "__TITLE__", "/*__DATA__*/", "__IMPORTMAP__", "/*__GL__*/")):
        return [f"preview ({fmt}): the page was not filled in"]
    imap = json.loads(re.search(r'<script type="importmap">(.*?)</script>', html, re.S).group(1))["imports"]
    packed = all(k in imap and imap[k].startswith("data:text/javascript;base64,") for k in ("three", "three/core"))
    if not packed or "window.GL3D" not in html:
        fails.append(f"preview ({fmt}): the 3D view (three.js) is not packed into the page")
    data = json.loads(m.group(1))
    # it opens on Hard (a generated song has every level), and it knows its song: a page that
    # another song's server takes over starts afresh instead of keeping the old level and place
    if data["start"] != "Hard":
        fails.append(f"preview ({fmt}): the page opens on {data['start']}, not on Hard")
    if not re.fullmatch(r"[0-9a-f]{8}", str(data.get("song"))) or 'p.get("song") !== SONG.song' not in html:
        fails.append(f"preview ({fmt}): the page does not know which song it shows")
    if not data["audio"] or len(re.search(r'<script id="audio" type="text/plain">([^<]*)<', html).group(1)) < 1000:
        fails.append(f"preview ({fmt}): the audio is not in the page")
    for lv in song.levels:
        pl = next((x for x in data["levels"] if x["id"] == lv.difficulty), None)
        if pl is None:
            fails.append(f"preview ({fmt}): {lv.difficulty} is missing")
            continue
        if (len(pl["notes"]), len(pl["bombs"]), len(pl["arcs"]), len(pl["chains"])) != (len(lv.notes), len(lv.bombs), lv.arcs, lv.chains):
            fails.append(f"preview ({fmt}) {lv.difficulty}: blocks, bombs, arcs or chains missing from the page")
        if pl["rated"] is None:
            fails.append(f"preview ({fmt}) {lv.difficulty}: no rating")
        # the page lights the scene with the level's own lightshow (a generated song has one,
        # in every format) and draws it in the level's colours
        if not any(e[1] in (0, 1, 2, 3, 4) for e in pl["lights"]):
            fails.append(f"preview ({fmt}) {lv.difficulty}: the level's lightshow was not read")
        if sorted(pl["colors"]) != ["envLeft", "envRight", "left", "right", "walls"] or \
                any(len(v) != 3 or not all(0 <= x <= 255 for x in v) for v in pl["colors"].values()):
            fails.append(f"preview ({fmt}) {lv.difficulty}: colours missing or out of range: {pl['colors']}")
        # a generated level follows the strict rules: anything marked is an error, and nothing
        # should be marked (flow breaks included: placement.smooth_turns removes them)
        if any(p["sev"] != "error" for p in pl["problems"]):
            fails.append(f"preview ({fmt}) {lv.difficulty}: a generated level got style notes instead of errors")
        if pl["problems"]:
            p = pl["problems"][0]
            fails.append(f"preview ({fmt}) {lv.difficulty}: {len(pl['problems'])} problems marked, e.g. {p['text']} at {p['t']:.2f} s")
    print(f"preview ({fmt}): {len(data['levels'])} levels, problems marked: "
          + ", ".join(f"{k} {v['problems']}" for k, v in report["levels"].items()))
    return fails


def serve_checks(song) -> list[str]:
    """preview.py --serve: the page, the change stamp and the audio (whole and in ranges)."""
    import threading
    import urllib.error
    import urllib.request
    import preview
    httpd, url = preview.make_server(song.folder)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    fails = []
    try:
        get = lambda path, hdr=None: urllib.request.urlopen(urllib.request.Request(url + path, headers=hdr or {}), timeout=30)  # noqa: E731
        page = get("").read().decode("utf-8")
        if '"audioUrl":"/audio"' not in page or '"live":true' not in page:
            fails.append("serve: the page does not stream its audio or reload itself")
        if '"three": "/vendor/three/build/three.module.js"' not in page or "from 'three/core'" not in get("vendor/three/build/three.module.js").read().decode("utf-8"):
            fails.append("serve: three.js is not served for the 3D view")
        try:
            get("vendor/three/../preview.py")
            fails.append("serve: a path outside the vendor folder was served")
        except urllib.error.HTTPError:
            pass
        # the page is built once for each state of the song's files (loads after the first are
        # quick), and again when a file changes
        first = httpd.page()[0]
        if httpd.page()[0] is not first:
            fails.append("serve: the page is built again on every load")
        stamp = get("stamp").read()
        lv = song.levels[0]
        (song.folder / lv.filename).write_bytes((song.folder / lv.filename).read_bytes() + b" ")
        if get("stamp").read() == stamp:
            fails.append("serve: changing a level file does not change the stamp")
        if httpd.page()[0] is first:
            fails.append("serve: the page is not built again after a level file changed")
        size = (song.folder / song.song_file).stat().st_size
        if len(get("audio").read()) != size:
            fails.append("serve: the audio is not served whole")
        r = get("audio", {"Range": "bytes=100-199"})
        if r.status != 206 or len(r.read()) != 100 or not r.headers.get("Content-Range", "").endswith(f"/{size}"):
            fails.append("serve: audio ranges (needed for jumping in the song) do not work")
        try:
            get("audio", {"Range": f"bytes={size + 10}-"})
            fails.append("serve: a range past the end of the audio was not refused (416)")
        except urllib.error.HTTPError as e:
            if e.code != 416:
                fails.append(f"serve: a range past the end of the audio got {e.code}, not 416")
        # a page of another site pointing its own name at 127.0.0.1 (DNS rebinding) is refused
        try:
            get("", {"Host": "rebind.example"})
            fails.append("serve: a request for another host name was served")
        except urllib.error.HTTPError as e:
            if e.code != 403:
                fails.append(f"serve: a request for another host name got {e.code}, not 403")
        if "default-src 'none'" not in (get("").headers.get("Content-Security-Policy") or ""):
            fails.append("serve: the page is served without its content security policy")
        print(f"serve: page, stamp and audio ok at {url}")
    except Exception as e:
        fails.append(f"serve: {e}")
    finally:
        httpd.shutdown()
        httpd.server_close()
    return fails


def look_checks(song, wav: Path, tmp: Path) -> list[str]:
    """A new song gets a look (environment and colours) the game and the preview read: picked from
    the audio's mood without a look file, exactly the file's with one (v2 and v4 Info.dat)."""
    import look as LK
    import preview
    fails = []
    lv = song.levels[0]
    env, cols = preview.environment_of(song, lv), preview.level_colors(song, lv)
    auto_env = env
    if env not in LK.environments():
        fails.append(f"look: the new song's environment {env!r} is not one of the game's")
    schemes = song.info.get("_colorSchemes") or []
    if not schemes or LK.to_rgb(schemes[0]["colorScheme"]["saberAColor"]) != tuple(cols["left"]):
        fails.append("look: the new song has no colour scheme, or the preview does not read it")
    lf = tmp / "look.json"
    lf.write_text(json.dumps({"environment": "TheWeekndEnvironment",
                              "colors": {"left": "#e8293b", "right": "#2f7bff", "walls": "#a0182a"}}), encoding="utf-8")
    for fmt in ("v3", "v4"):
        out = tmp / f"look-{fmt}"
        out.mkdir()
        create_song.main([str(wav), "--out", str(out), "--seed", "1", "--format", fmt, "--look", str(lf),
                          "--difficulties", "Normal"])
        s = load_song(next(out.iterdir()))
        lv = s.levels[0]
        env, cols = preview.environment_of(s, lv), preview.level_colors(s, lv)
        if env != "TheWeekndEnvironment" or tuple(cols["left"]) != LK.to_rgb("#e8293b") or tuple(cols["walls"]) != LK.to_rgb("#a0182a"):
            fails.append(f"look ({fmt}): the look file was not used ({env}, {cols['left']}, {cols['walls']})")
        if not (s.folder / ".bsmapper" / "look.json").exists():
            fails.append(f"look ({fmt}): the look file was not saved with the song")
        if create_song.song_music_type(s.folder) not in create_song.MUSIC_TYPES:     # (measured: kept all the same)
            fails.append(f"music type ({fmt}): the type the new song was built as not kept with it")
    print(f"look: picked from the audio: {auto_env}; a look file is applied in v3 and v4" if not fails else "look: FAILED")
    return fails


def swap_checks(song, tmp: Path) -> list[str]:
    """swap_audio.py: the same song as a longer recording that starts 1.5 s later (an album
    version of a radio edit): every level moves 1.5 s, the new end is filled on the beat, no
    problems; --undo puts every file back byte for byte, --finish deletes the old audio."""
    import shutil
    import swap_audio
    fails = []
    y, _ = sf.read(str(song.folder / song.song_file), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    beat = int(60.0 / BPM * SR)
    busy = y[int(32 * 60.0 / BPM * SR):int(48 * 60.0 / BPM * SR)]           # the busy section, again
    longer = np.concatenate([np.zeros(int(1.5 * SR), np.float32), y[:len(y) - 4 * beat], busy, busy[:8 * beat]])
    wav2 = tmp / "longer.wav"
    sf.write(str(wav2), longer, SR)
    for mode in ("finish", "undo"):
        f = tmp / f"swap-{mode}" / song.folder.name
        shutil.copytree(song.folder, f)
        before = {x.name: x.read_bytes() for x in f.iterdir() if x.is_file()}
        old = load_song(f)
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            r = swap_audio.swap(f, wav2)
        if r.get("refused"):
            return [f"swap: refused ({r['refused']})"]
        new = load_song(f)
        if mode == "finish":
            shift = [p["shift_ms"] for p in r["pieces"]]
            if not shift or abs(shift[0] - 1500) > 30:
                fails.append(f"swap: lined up at {shift} ms (the new recording starts 1500 ms later)")
            for lv in new.levels:
                ol = next(x for x in old.levels if x.difficulty == lv.difficulty)
                moved = [n.t for n in lv.notes if n.t < old.levels[0].notes[-1].t]
                if ol.notes and abs(min(moved) - min(n.t for n in ol.notes) - 1.5) > 0.03:
                    fails.append(f"swap {lv.difficulty}: the first block did not move by 1.5 s")
                if r["levels"][lv.difficulty]["problems"]:
                    fails.append(f"swap {lv.difficulty}: {r['levels'][lv.difficulty]['problems']} problems")
            if not r["filled_s"] or not any(v["notes_filled"] for v in r["levels"].values()):
                fails.append("swap: the longer end of the new recording was not filled")
            for d, t in (r.get("timing") or {}).items():
                if t.get("warning"):
                    fails.append(f"swap {d}: {t['warning']} (moved {t['moved_ms']} ms, filled {t['filled_ms']} ms)")
            swap_audio.finish(f)
            left = [x.name for x in f.iterdir() if x.suffix.lower() in (".egg", ".ogg", ".wav")]
            if left != ["song.egg"] or (f / ".bsmapper" / swap_audio.PENDING).exists():
                fails.append(f"swap --finish: left {left} and the pending folder")
        else:
            swap_audio.undo(f)
            after = {x.name: x.read_bytes() for x in f.iterdir() if x.is_file()}
            if after != before:
                fails.append("swap --undo: the song's files are not back as they were")
    # --remake: the Standard levels made again from the new recording, undone byte for byte
    f = tmp / "remake" / song.folder.name
    shutil.copytree(song.folder, f)
    before = {x.name: x.read_bytes() for x in f.iterdir() if x.is_file()}
    with contextlib.redirect_stdout(io.StringIO()):
        r = swap_audio.remake(f, wav2)
    lv = r.get("levels", {})
    if sorted(lv) != sorted(DIFFS) or any(v["problems"] for v in lv.values()) or any(
            b["rated"] <= a["rated"] for a, b in zip([lv[d] for d in DIFFS], [lv[d] for d in DIFFS][1:])):
        fails.append(f"swap --remake: levels missing, out of order or with problems: {lv}")
    swap_audio.undo(f)
    if {x.name: x.read_bytes() for x in f.iterdir() if x.is_file()} != before:
        fails.append("swap --remake --undo: the song's files are not back as they were")
    print("swap: lined up, moved, filled, finished, undone and remade" if not fails else "swap: FAILED")
    return fails


def tempo_map_checks(song, tmp: Path) -> list[str]:
    """A v2 song's BPMInfo.dat tempo map (the game times the levels by it) is read."""
    import shutil
    fails = []
    f = tmp / "tempo-map" / song.folder.name
    shutil.copytree(song.folder, f)
    sr, n = 44100, int(70 * 44100)
    fast = int(4 * 60.0 / 130.0 * sr)                    # the first 4 beats at 130 BPM, then the song's BPM
    (f / "BPMInfo.dat").write_text(json.dumps({"_version": "2.0.0", "_songSampleCount": n, "_songFrequency": sr, "_regions": [
        {"_startSampleIndex": 0, "_endSampleIndex": fast, "_startBeat": 0.0, "_endBeat": 4.0},
        {"_startSampleIndex": fast, "_endSampleIndex": n, "_startBeat": 4.0, "_endBeat": 4.0 + (n - fast) / sr * song.bpm / 60.0}]}),
        encoding="utf-8")
    s2 = load_song(f)
    want = 4 * 60.0 / 130.0 + 4 * 60.0 / song.bpm
    if len(s2.regions) != 2 or abs(s2.beat_to_sec(8.0) - want) > 1e-3:
        fails.append(f"tempo map: BPMInfo.dat not read (beat 8 at {s2.beat_to_sec(8.0):.3f} s, want {want:.3f} s)")
    # --retempo: another BPM written, every object stays at its moment
    import swap_audio
    g = tmp / "retempo" / song.folder.name
    shutil.copytree(song.folder, g)
    r = swap_audio.retempo(g, song.bpm * 1.01)
    if load_song(g).bpm != round(song.bpm * 1.01, 3) or r.get("largest_move_ms", 99) > 0.5:
        fails.append(f"retempo: BPM not written or objects moved ({r})")
    print("tempo map: BPMInfo.dat read; retempo moves nothing" if not fails else "tempo map: FAILED")
    return fails


def idle_wall_checks(song, tmp: Path) -> list[str]:
    """idle_walls.py: a level with 16 s of nothing gets walls there, clear of every block."""
    import shutil
    import idle_walls
    import preview
    fails = []
    f = tmp / "idle" / song.folder.name
    shutil.copytree(song.folder, f)
    lv = next(x for x in load_song(f).levels if x.difficulty == "Hard")
    raw = json.loads((f / lv.filename).read_text(encoding="utf-8"))
    k = 60.0 / song.bpm
    for key in ("colorNotes", "bombNotes", "obstacles", "sliders", "burstSliders"):
        raw[key] = [o for o in raw.get(key, []) if not 20 <= o.get("b", 0) * k <= 36 and not 20 <= o.get("tb", 0) * k <= 36]
    (f / lv.filename).write_text(json.dumps(raw), encoding="utf-8")
    import io
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        idle_walls.main([str(f), "--levels", "Hard"])
    lv = next(x for x in load_song(f).levels if x.difficulty == "Hard")
    inside = [w for w in lv.walls if 20 <= w.t <= 36]
    if len(inside) < 4:
        fails.append(f"idle walls: only {len(inside)} walls in a 16 s stretch with no blocks")
    probs = [p for p in preview.find_problems(lv) if p["sev"] == "error"]
    if probs:
        fails.append(f"idle walls: {len(probs)} problems after adding walls, e.g. {probs[0]['text']}")
    # a made-up Expert level with 40 s of nothing: the walls the player moves for come a little after
    # their beat (the mapping wiki), crouches are short and DUCK_GAP_S apart
    import music_walls as MW
    from bsmap import Level
    for bpm in (120.0, 170.0):
        ns = [_cube(t, 1 + i % 2, 0, i % 2, 1, bpm) for i, t in enumerate([2.0 + 0.5 * k for k in range(16)] + [60.0 + 0.5 * k for k in range(16)])]
        ex = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16.0, 0.0, ns)
        ws = idle_walls.level_walls(ex, bpm, None)
        ducks = sorted((w for w in ws if MW._crouch(w)), key=lambda w: w.t)
        leans = [w for w in ws if MW._moving(w) and not MW._crouch(w)]
        if not ducks or not leans:
            fails.append(f"idle walls at {bpm:g} BPM: no crouch or lean walls in 40 s of nothing ({len(ws)} walls)")
        for w, lag in [(w, MW.lag_beats(bpm, MW.DUCK_LAG)) for w in ducks] + [(w, MW.lag_beats(bpm, MW.LEAN_LAG)) for w in leans]:
            if abs((w.b - lag) - round(w.b - lag)) > 1e-3:
                fails.append(f"idle walls at {bpm:g} BPM: a wall at beat {w.b:g} is not {lag:.3f} beats after a beat")
                break
        if any(w.t_end - w.t > MW.DUCK_MAX_S + 1e-6 for w in ducks) or                 any(y.t - x.t < MW.DUCK_GAP_S for x, y in zip(ducks, ducks[1:])):
            fails.append(f"idle walls at {bpm:g} BPM: crouch walls longer than {MW.DUCK_MAX_S} s or closer than {MW.DUCK_GAP_S} s: "
                         f"{[(round(w.t, 2), round(w.t_end - w.t, 2)) for w in ducks]}")
    print(f"idle walls: {len(inside)} walls in the empty stretch" if not fails else "idle walls: FAILED")
    return fails


def ladder_checks(song, tmp: Path) -> list[str]:
    """ladder.py: a song whose (human) Normal is a copy of its Expert+ (it plays far harder than
    a Normal) gets an even ladder again, and --undo puts it back."""
    import shutil
    import ladder
    fails = []
    f = tmp / "ladder" / song.folder.name
    shutil.copytree(song.folder, f)
    s = load_song(f)
    ex = next(x for x in s.levels if x.difficulty == "ExpertPlus")
    no = next(x for x in s.levels if x.difficulty == "Normal")
    info = json.loads(s.info_path.read_text(encoding="utf-8"))
    shutil.copy2(f / ex.filename, f / "NormalStandard.dat")           # a "human" Normal that plays like Expert+
    (f / no.filename).unlink()
    for st in info["_difficultyBeatmapSets"]:
        for e in st["_difficultyBeatmaps"]:
            if e["_difficulty"] == "Normal":                           # (the copy keeps its note speed, as a mapper's copy would)
                e["_beatmapFilename"] = "NormalStandard.dat"
                e["_noteJumpMovementSpeed"], e["_noteJumpStartBeatOffset"] = ex.njs, ex.offset
    s.info_path.write_text(json.dumps(info), encoding="utf-8")
    before = {x.name: x.read_bytes() for x in f.iterdir() if x.is_file()}
    p = ladder.plan(load_song(f))
    if "Normal" not in p["set_aside"] and "Normal" not in p["relabel"]:
        fails.append(f"ladder: a Normal that plays like Expert+ was not caught ({p})")
    import io
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        r = ladder.apply(f, p)
    now = [r["now"][d] for d in DIFFS if d in r["now"]]
    if len(now) != 5 or any(b - a < 0.25 for a, b in zip(now, now[1:])):
        fails.append(f"ladder: not an even ladder after --apply: {r['now']}")
    if any(r["problems"].values()):
        fails.append(f"ladder: problems after --apply: {r['problems']}")
    # --undo only over files as the ladder left them: another tool's later change of Info.dat is named
    # and kept (by the fingerprints the ladder kept; one evened by 1.6.3 or older, by the files' times)
    import os
    ip = s.info_path
    led = sorted((f / ".bsmapper").glob("ladder-*"))[-1]
    rec = json.loads((led / "ladder.json").read_text(encoding="utf-8"))
    as_left, t = ip.read_bytes(), (led / "ladder.json").stat().st_mtime
    inf = json.loads(as_left.decode("utf-8-sig"))
    inf["_songAuthorName"] = "another tool"
    ip.write_text(json.dumps(inf, indent=2), encoding="utf-8")
    later = ip.read_bytes()
    u = ladder.undo(f)
    if u.get("changed_since") != [ip.name] or ip.read_bytes() != later or not led.is_dir():
        fails.append(f"ladder --undo over a later change of Info.dat: {u}")
    old = {k: v for k, v in rec.items() if k != "left"}
    os.utime(ip, (t + 10, t + 10))
    if ladder.changed_since(f, led, old) != [ip.name]:
        fails.append(f"ladder --undo of an older ladder: a later change of Info.dat not seen: {ladder.changed_since(f, led, old)}")
    ip.write_bytes(as_left)
    os.utime(ip, (t - 1, t - 1))
    if ladder.changed_since(f, led, old):
        fails.append(f"ladder --undo of an older ladder: files as it left them seen as changed: {ladder.changed_since(f, led, old)}")
    pend = f / ".bsmapper" / "audio-swap-pending"
    pend.mkdir()
    try:
        ladder.main([str(f), "--undo"])
        fails.append("ladder --undo ran while an audio swap was waiting")
    except SystemExit:
        pass
    pend.rmdir()
    with contextlib.redirect_stdout(io.StringIO()):
        ladder.main([str(f), "--undo"])
    if {x.name: x.read_bytes() for x in f.iterdir() if x.is_file()} != before:
        fails.append("ladder --undo: the song is not back as it was")
    print("ladder: " + ", ".join(f"{d} {v:.2f}" for d, v in r["now"].items()) if not fails else "ladder: FAILED")
    return fails


def _copy_song(song, tmp: Path, name: str) -> Path:
    import shutil
    dst = tmp / name / song.folder.name
    shutil.copytree(song.folder, dst, ignore=shutil.ignore_patterns(".bsmapper"))
    return dst


def timing_checks(song, tmp: Path) -> list[str]:
    """timing.py through check.py and fix_timing.py: blocks put where nothing sounds are found and
    put right, a stretch of a human-made level moved 50 ms late is found and re-timed, and --undo
    puts each file back byte for byte."""
    import fix_timing
    fails = []
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    # 1. two blocks off the grid where nothing sounds (the quiet stretch: kicks on every other beat only)
    f = _copy_song(song, tmp, "offtime")
    fn = next(lv.filename for lv in song.levels if lv.difficulty == "Hard")
    raw = json.loads((f / fn).read_text(encoding="utf-8"))
    added = 0
    for b in (65.26, 69.26):
        if not any(abs(float(o.get("b", 0)) - b) < 1.0 and o.get("c", 0) == 0 for o in raw["colorNotes"]):
            raw["colorNotes"].append({"b": b, "x": 1, "y": 0, "c": 0, "d": 1 if added == 0 else 0, "a": 0})
            added += 1
    raw["colorNotes"].sort(key=lambda o: o.get("b", 0))
    (f / fn).write_text(json.dumps(raw), encoding="utf-8")
    before_bytes = (f / fn).read_bytes()
    p0 = [p for p in _check(load_song(f), "Hard", stats) if "no sound under them" in p]
    if added and not p0:
        fails.append("timing: blocks put where nothing sounds are not found by check.py")
    fix_timing.main([str(f)])
    p1 = [p for p in _check(load_song(f), "Hard", stats) if "no sound under them" in p or "off the beat" in p]
    if p1:
        fails.append(f"fix_timing: blocks with no sound left after it: {p1}")
    fix_timing.main([str(f), "--undo"])
    if (f / fn).read_bytes() != before_bytes:
        fails.append("fix_timing --undo: the level file is not back as it was")
    # 2. a human-made level whose blocks from 20 to 45 s come 50 ms late (0.1 beat at 120 BPM)
    f = _copy_song(song, tmp, "drift")
    src = next(lv for lv in song.levels if lv.difficulty == "Expert")
    raw = json.loads((f / src.filename).read_text(encoding="utf-8"))
    for key in ("colorNotes", "bombNotes", "sliders", "burstSliders", "obstacles"):
        for o in raw.get(key, []):
            for k in ("b", "tb"):
                if k in o and 40.0 <= float(o[k]) <= 90.0:
                    o[k] = round(float(o[k]) + 0.1, 4)
    human = "ExpertStandard.dat"
    (f / human).write_text(json.dumps(raw), encoding="utf-8")
    (f / src.filename).unlink()
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    for st in info["_difficultyBeatmapSets"]:
        for e in st["_difficultyBeatmaps"]:
            if e["_beatmapFilename"] == src.filename:
                e["_beatmapFilename"] = human
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    p0 = [p for p in _check(load_song(f), "Expert", stats) if "late from" in p]
    if not p0:
        fails.append("timing: a stretch of a level 50 ms late is not found by check.py")
    fix_timing.main([str(f)])
    p1 = [p for p in _check(load_song(f), "Expert", stats) if " late " in p or " early " in p]
    if p1:
        fails.append(f"fix_timing: the late stretch is still there after it: {p1}")
    print(f"timing: off-time blocks found {len(p0) > 0 and added}, drift found {p0[:1]}, fixed: {not p1}")
    return fails


def shout_checks() -> list[str]:
    """A line that is one shouted word ("Vela!") is hit where the voice starts it, however its hit was
    found: with the voice an eighth ahead of the beat, 0.1 s behind it, or 0.3 s before where the word
    aligner put it, the hit moves onto the voice's attack; one the voice starts within 0.06 s of stays;
    and --hook-offset moves a shouted hook from where the voice starts it (an eighth later: back on the
    beat). A shout's consonant, heard just before its pitched note, is where it is hit; a shouted hook
    word the aligner puts half a second early (on a beat) gets its hook where the voice starts it, not
    there. Another word shouted right after the hook word ("...tolu dena | Hoka!") is a shout of its own,
    hit on the voice's attack where no hit is near where the voice starts it (none heard: no shout
    placed). The voice is stood in for."""
    import types
    import placement as P
    fails = []
    beat = 60.0 / 128
    moms = [{"t": k * beat, "pos": float(k)} for k in range(40)]
    # (where the voice starts the shout, the hit it was found on)
    cases = [(8 * beat - beat / 2, 8 * beat), (12 * beat + 0.1, 12 * beat), (20 * beat - 0.3, 20 * beat), (28 * beat + 0.02, 28 * beat)]
    lyr = [(vs - 0.2, w, vs + 1.0) for (vs, _), w in zip(cases, ("Vela", "Suni", "Ko", "Mira"))]
    a = types.SimpleNamespace(voice=types.SimpleNamespace(rough=[{"t": vs, "strength": 1.0, "joined": False} for vs, _ in cases], notes=[]),
                              voice_attacks=np.array([vs for vs, _ in cases]), hook_offset=0.0)
    hits = [next(m for m in moms if abs(m["t"] - t) < 1e-9) for _, t in cases]
    got = P.shouts_on_voice(moms, a, hits, lyr)
    want = [vs for vs, _ in cases[:3]] + [cases[3][1]]
    if any(abs(g["t"] - w) > 0.03 for g, w in zip(got, want)):
        fails.append(f"shouts: hit at {[round(g['t'], 3) for g in got]} s, not where the voice starts them ({[round(w, 3) for w in want]})")
    a.hook_offset = beat / 2
    back = P.shouts_on_voice(moms, a, hits[:1], lyr)
    if abs(back[0]["t"] - cases[0][1]) > 0.03:
        fails.append(f"shouts: --hook-offset does not move a shouted hook from where the voice starts it ({back[0]['t']:.3f} s)")
    # the consonant: the voice's attack 0.07 s before its pitched note starts, the beat 0.15 s before that
    vs = 32 * beat + 0.22
    a2 = types.SimpleNamespace(voice=types.SimpleNamespace(rough=[{"t": vs, "strength": 1.0, "joined": False}], notes=[]),
                               voice_attacks=np.array([vs - 0.07]), hook_offset=0.0)
    m32 = next(m for m in moms if abs(m["t"] - 32 * beat) < 1e-9)
    got = P.shouts_on_voice(moms, a2, [m32], [(vs - 0.1, "Vela", vs + 1.0)])
    if abs(got[0]["t"] - (vs - 0.07)) > 0.01:
        fails.append(f"shouts: a shout's consonant {vs - 0.07:.3f} s is not where it is hit ({got[0]['t']:.3f} s)")
    # a shouted hook word ("Vela!", the title) the aligner is sure of but puts on the beat before the voice
    vs = 36 * beat + 0.02
    a3 = types.SimpleNamespace(voice=types.SimpleNamespace(rough=[{"t": vs, "strength": 1.0, "joined": False}], notes=[]),
                               voice_attacks=np.array([vs]), hook_offset=0.0,
                               words=[{"t": 35 * beat, "end": 35 * beat + 0.4, "word": "Vela", "line": 1, "k": 0, "score": 0.9}])
    lyr3 = [(30 * beat, "Mira tolu sen ko", 35 * beat), (vs + 0.1, "Vela", vs + 1.0)]
    got = P.hooks_from_words(moms, a3, [], lyr3, {"vela"})
    if [round(m["t"], 3) for m in got] != [round(36 * beat, 3)]:
        fails.append(f"shouts: a shouted hook word the aligner puts early gets its hook at {[round(m['t'], 3) for m in got]} s, "
                     f"not where the voice starts it ({vs:.3f} s)")
    a3.hook_offset = beat
    got = P.hooks_from_words(moms, a3, [], lyr3, {"vela"})
    if [round(m["t"], 3) for m in got] != [round(37 * beat, 3)]:
        fails.append(f"shouts: --hook-offset does not move a hook placed by the aligner ({[round(m['t'], 3) for m in got]} s)")
    # a word shouted 0.3 s after the hook word's hit ("...tolu dena | Hoka!"), the voice starting it 0.2 s
    # after a beat (no hit within 0.12 s), its attack 0.07 s before the pitched note: a shout of its own,
    # on that attack (a moment made there); with the voice's attack far from there, or just out of reach
    # after it, no shout and no moment left behind
    vs = 20 * beat + 0.2
    for atk, want, n_want in ((vs - 0.07, [round(vs - 0.07, 3)], 61), (vs - 0.3, [], 60), (vs + 0.058, [], 60)):
        ms = [{"t": k * beat, "grid_t": k * beat, "pos": float(k), "sub": 1.0, "metric": 1.0, "pct": 0.8, "low": 0.5,
               "high": 0.5, "sing": 0.5, "sing_lead": 0.5, "groove": 0.0, "in_groove": False, "sing_mix": 0.5} for k in range(60)]
        min(ms, key=lambda m: abs(m["t"] - (vs - 0.3)))["lyric"] = "hook"
        a4 = types.SimpleNamespace(voice=types.SimpleNamespace(rough=[{"t": 15 * beat, "strength": 1.0, "joined": False},
                                                                      {"t": vs, "strength": 1.0, "joined": False}], notes=[]),
                                   voice_attacks=np.array([15 * beat, atk]), hook_offset=0.0, hook_words=set(), words=[],
                                   lyrics=[(15 * beat, "Mira tolu dena", vs - 0.3), (vs - 0.1, "Hoka!", vs + 1.0)])
        P.mark_lyric_lines(ms, a4)
        got = [round(m["t"], 3) for m in ms if m.get("shout")]
        if got != want:
            fails.append(f"shouts: a word shouted after the hook word hit at {got} s, not on its attack ({want}; "
                         f"attack {atk:.3f} s, the voice starting it at {vs:.3f} s)")
        if len(ms) != n_want:
            fails.append(f"shouts: {len(ms)} moments after placing a word shouted after the hook word, not {n_want} "
                         f"(attack {atk:.3f} s, the voice starting it at {vs:.3f} s: a moment made for no shout left behind)")
    print("shouts: on the voice an eighth early, late, after the aligner's time and on its consonant; a shouted hook "
          "word goes where the voice starts it; --hook-offset reaches them; a word shouted after the hook word on "
          "its own attack" if not fails else "shouts: FAILED")
    return fails


def audit_timing_checks(song) -> list[str]:
    """audit.py judges timing as check.py does: a steady run through a quiet beat and an arc's
    landing block need no sound of their own, a lone block with none is listed; an arc lands only on a
    sound in time; a shout sung straight on from the note before is found where it starts; and
    fix_timing.py cuts a wall a block is left beside."""
    import copy
    import types
    import audio
    import audit
    import elements as E
    import fix_timing as FT
    import placement as P
    import timing as TM
    from bsmap import Note, entry_cells
    fails = []
    a = audio.analyze(song.folder / song.song_file)
    a.hook_words = set()
    music = TM.Music(a)
    grid = TM.Grid(music, BPM)
    ctx = audit.Context(a, None, [], music, grid, 60.0 / BPM)
    beat = 60.0 / BPM
    # the quiet stretch (beats 64-79): kicks on the even beats only, a held tone from beats 64 and 72
    notes = [Note(0.0, 1 if k % 2 == 0 else 2, 0, k % 2, 1, 0, k * beat) for k in (64, 65, 66, 67, 68)]
    notes += [Note(0.0, 1, 0, 0, 1, 0, 70.26 * beat), Note(0.0, 2, 0, 1, 1, 0, 73.0 * beat)]
    issues, _ = audit.level_items(ctx, notes, [(72.0 * beat, 1, 73.0 * beat)], "Hard")
    off = sorted(round(it["t0"], 2) for it in issues["blocks off any sound"] + issues["doubles off any sound"])
    if off != [round(70.26 * beat, 2)]:
        fails.append(f"audit: blocks off any sound {off} (want only the lone block at {70.26 * beat:.2f} s)")
    real = TM.clear_sound
    TM.clear_sound = lambda *a_, **k_: False
    try:
        if ctx.landable(64 * beat):
            fails.append("audit: an arc may land where no sound is in time")
    finally:
        TM.clear_sound = real
    if not ctx.landable(64 * beat):
        fails.append("audit: an arc may not land on a kick on the beat")
    v = types.SimpleNamespace(rough=[{"t": 1.0, "strength": 0.5, "joined": False}, {"t": 1.2, "strength": 0.95, "joined": True},
                                     {"t": 1.6, "strength": 1.0, "joined": False}], notes=[])
    if P._voice_start(types.SimpleNamespace(voice=v), 1.0) != 1.2:
        fails.append("voice start: a shout sung straight on from the note before is not found where it starts")
    v.rough[1]["strength"] = 0.6                       # (sung on, no accent: not a new start)
    if P._voice_start(types.SimpleNamespace(voice=v), 1.0) != 1.6:
        fails.append("voice start: a note sung on with no accent was taken for a start")
    lv = next(x for x in song.levels if x.difficulty == "Hard")
    n = next((n for n in lv.notes if n.d in (2, 3) and entry_cells(n.x, n.y, n.d)), None)
    if n is None:
        fails.append("fix_timing walls: no sideways block to test with")
        return fails
    cx, _cy = sorted(entry_cells(n.x, n.y, n.d))[0]
    raw = copy.deepcopy(lv.raw)
    raw.setdefault("obstacles", []).append({"b": round(n.b - 1.0, 4), "x": cx, "y": 0, "d": 2.0, "w": 1, "h": 5})
    lv2 = FT.level_from(song, lv, raw)
    if not E.wall_entry_blocks(lv2.notes, lv2.walls):
        fails.append("fix_timing walls: the test wall is not beside the swing")
    else:
        lv3 = FT.smooth(song, lv2)
        if E.wall_entry_blocks(lv3.notes, lv3.walls):
            fails.append("fix_timing: a wall beside a block's swing is left after it")
    print(f"audit timing: off-sound {off}, voice start ok, wall cut ok: {not fails}")
    return fails


def audit_lyrics_checks(song, tmp: Path) -> list[str]:
    """audit.py reads a song's lyrics as the generator does: a section label ("Bridge:") is no
    line (the audit took it for a one-word shout)."""
    import audit
    f = _copy_song(song, tmp, "audit-lyrics")
    (f / ".bsmapper").mkdir(exist_ok=True)
    (f / ".bsmapper" / "lyrics.lrc").write_text("[00:04.00]Bridge:\n[00:05.00]Mira tolu sen ana\n[00:09.00]Hey!\n"
                                                "[00:10.00]\n", encoding="utf-8")
    ctx = audit.song_context(f)
    fails = []
    if [text for _, text, _ in ctx.lyr] != ["Mira tolu sen ana", "Hey!"]:
        fails.append(f"audit lyrics: not read as the generator reads them: {[text for _, text, _ in ctx.lyr]}")
    print("audit lyrics: section labels are no lines" if not fails else "audit lyrics: FAILED")
    return fails


def saber_checks(song) -> list[str]:
    """sabers.py, the preview's saber motion in Python: a bomb at the top of the lane where a hand cuts
    up and then down (its blade waits right there) is on that blade's path and the dodge clears it; one
    far from both hands is not; clear_bomb_paths moves it to a free cell; the song's generated bombs all
    keep BLADE_CLEAR from the blades; fix_cubes moves a bomb put on a blade's path off it; and the page's
    saber and bomb numbers are sabers.py's."""
    import copy
    import re
    import elements as E
    import fix_cubes as FC
    import preview
    import sabers as SB
    from bsmap import Bomb, Level, Note, parse_beatmap
    fails = []
    made = [(10.0, 0, 0, 0, 1), (10.0, 2, 0, 1, 0), (11.0, 0, 0, 0, 0), (11.0, 2, 0, 1, 1), (12.0, 0, 0, 0, 1), (12.0, 2, 0, 1, 0)]
    bl = SB.Blades(made, bpm=120.0, njs=16.0, bombs=[(10.5, 2, 2)])
    d, c, _ = bl.clearance(10.5, 2, 2)
    if not (d < 0.1 and c == 1):
        fails.append(f"sabers: a bomb where the right blade waits between its up and down cut is {d:.2f} m from it (hand {c})")
    if bl.dodged_clearance(10.5, 2, 2)[0] < SB.BLADE_CLEAR - 0.01:
        fails.append(f"sabers: dodging keeps only {bl.dodged_clearance(10.5, 2, 2)[0]:.2f} m from that bomb")
    if bl.clearance(10.5, 0, 2)[0] < SB.BLADE_CLEAR:
        fails.append("sabers: a bomb far from both hands counts as on a blade's path")
    notes = []
    for t, x, y, c_, d_ in made:
        n = Note(t * 2, x, y, c_, d_)
        n.t = t
        notes.append(n)
    (_, new), = E.clear_bomb_paths(notes, [Bomb(21.0, 2, 2, 10.5)], 120.0, "Hard", [], SB.Blades(made, bpm=120.0, njs=16.0))
    if new is None or (new.x, new.y) == (2, 2) or SB.Blades(made, bpm=120.0, njs=16.0).clearance(10.5, new.x, new.y)[0] < SB.BLADE_CLEAR:
        fails.append(f"bombs: clear_bomb_paths left a bomb on a blade's path ({new})")
    # the song's own generated bombs, and fix_cubes on one put where a blade swings
    onset = SB.song_onset(song)
    for lv in song.levels:
        if lv.bombs:
            bad = SB.bomb_findings(SB.level_blades(song, lv, onset), lv.bombs, True)
            if bad:
                fails.append(f"{lv.difficulty}: {len(bad)} generated bombs on a saber's path (e.g. {bad[0][1]:.2f} m at {bad[0][0].t:.2f} s)")
    lv = next((x for x in song.levels if x.difficulty == "Expert"), None)
    spot = None
    if lv is not None:
        bl = SB.level_blades(song, lv, onset)
        hand = [n for n in lv.notes if n.c == 1]
        for a_, b_ in zip(hand, hand[1:]):
            t = (a_.t + b_.t) / 2
            if 0.4 < b_.t - a_.t < 1.2 and not any(abs(o.t - t) < 0.6 for o in lv.bombs):
                spot = next(((t, x, y) for x, y in E.BOMB_CELLS if bl.clearance(t, x, y)[0] < 0.15
                             and not any(abs(n.t - t) < 0.1 and (n.x, n.y) == (x, y) for n in lv.notes)), None)
                if spot:
                    break
    if spot is None:
        fails.append("fix_cubes bombs: no spot on a blade's path to test with")
    else:
        raw = copy.deepcopy(lv.raw)
        raw.setdefault("bombNotes", []).append({"b": round(song.sec_to_beat(spot[0]), 4), "x": spot[1], "y": spot[2]})
        raw["bombNotes"].sort(key=lambda o: o.get("b", 0))
        ver, n_, b_, w_, a2, c2, _ = parse_beatmap(raw)
        lv2 = song.timeline(Level(lv.difficulty, lv.characteristic, lv.filename, ver, lv.njs, lv.offset, n_, b_, w_, a2, c2, raw, lv.bpm_changes))
        data, st = FC.fix_bomb_paths(song, lv2, None, onset)
        if not st.get("bombs_on_blades") or data is None:
            fails.append(f"fix_cubes: a bomb {spot} on a blade's path was not found ({st})")
        else:
            ver, n_, b_, w_, a2, c2, _ = parse_beatmap(data)
            lv3 = song.timeline(Level(lv.difficulty, lv.characteristic, lv.filename, ver, lv.njs, lv.offset, n_, b_, w_, a2, c2, data, lv.bpm_changes))
            if SB.bomb_findings(SB.level_blades(song, lv3, onset), lv3.bombs, True):
                fails.append("fix_cubes: a bomb is still on a blade's path after it")
    # the page moves the sabers and dodges bombs with the same numbers
    page = preview.TEMPLATE.read_text(encoding="utf-8")
    same = {"BOMB_CLEAR": SB.BLADE_CLEAR, "BOMB_WIN": SB.BOMB_WIN, "PUSH_STEP": SB.PUSH_STEP, "PUSH_MAX": SB.PUSH_MAX,
            "PUSH_DIRS": SB.PUSH_DIRS, "BOMB_SAMPLES": SB.WINDOW, "TIP_Z": SB.TIP_Z, "HAND_Z": SB.HAND_Z, "BLADE": SB.BLADE,
            "LANE_W": SB.LANE_W, "ROW_H": SB.ROW_H, "ROW0": SB.ROW0, "HEAD_Z": SB.HEAD_Z, "HEAD_Y": SB.HEAD_Y, "HEAD_R": SB.HEAD_R,
            "LEAN_MAX": SB.LEAN_MAX, "DODGE_DT": SB.DODGE_DT, "DODGE_EASE": SB.DODGE_EASE, "ARC_OUT": SB.ARC_OUT, "TURN": 9}
    for name, want in same.items():
        m = re.search(rf"\b{name} = (-?[\d.]+)", page)
        if not m or abs(float(m.group(1)) - want) > 1e-9:
            fails.append(f"preview page: {name} is {m.group(1) if m else 'missing'}, sabers.py has {want}")
    m = re.search(r"const CAM = \{ y: [\d.]+, z: (-?[\d.]+)", page)
    if not m or abs(float(m.group(1)) - SB.CAM_Z) > 1e-9 or page.count("need - 1e-9") != 2:
        fails.append("preview page: its camera or swing-turn check is not the one sabers.py has")
    print(f"sabers: bomb between an up and a down cut {d:.3f} m, moved to {(new.x, new.y) if new else None}, "
          f"fix_cubes test {spot is not None}: {not fails}")
    return fails


def _check(song, diff: str, stats: dict) -> list[str]:
    """check.py's problems for one level, with the song's audio (as check.py runs)."""
    import audio
    import timing as TM
    a = audio.analyze(song.folder / song.song_file)
    music = TM.music_of(song.folder / song.song_file, mix=a)
    grid = TM.grid_of(music, song.bpm)
    ht = TM.human_timed(song.levels)
    lv = next(x for x in song.levels if x.difficulty == diff)
    return check.check_level(song, lv, stats, a, music, grid, audio_timed=lv.generated and id(lv) not in ht)["problems"]


def wall_cut_checks(song, tmp: Path) -> list[str]:
    """fix_walls.py cuts a wall that covers blocks, and a second run finds no wall left to cut."""
    import contextlib
    import io
    import fix_walls
    f = _copy_song(song, tmp, "walls")
    fn = next(lv.filename for lv in song.levels if lv.difficulty == "Expert")
    raw = json.loads((f / fn).read_text(encoding="utf-8"))
    raw.setdefault("obstacles", []).append({"b": 20.0, "x": 1, "y": 0, "d": 60.0, "w": 1, "h": 5})
    (f / fn).write_text(json.dumps(raw), encoding="utf-8")
    first, second = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(first):
        fix_walls.main([str(f), "--generated"])
    with contextlib.redirect_stdout(second):
        fix_walls.main([str(f), "--generated", "--dry-run"])
    fails = []
    if "walls_cut" not in first.getvalue():
        fails.append("fix_walls: a wall across a lane of blocks was not cut")
    if second.getvalue().strip():
        fails.append(f"fix_walls: a second run still finds cuts: {second.getvalue().strip()[:200]}")
    return fails


def page_code_checks() -> list[str]:
    """The preview page's code: its drawing loop survives a frame that fails, and every kind of mark
    the review finds has a name on the page."""
    import re
    import preview
    page = preview.TEMPLATE.read_text(encoding="utf-8")
    src = Path(preview.__file__).read_text(encoding="utf-8")
    fails = []
    if not re.search(r"function frame\(\) \{\s*requestAnimationFrame\(frame\);", page):
        fails.append("preview page: the drawing loop does not schedule its next frame first")
    kinds = set(re.findall(r'add\("(\w+)"', src)) | set(preview.ALWAYS_ERRORS)
    named = set(re.findall(r"(\w+): \"", re.search(r"const KIND = \{(.*?)\};", page, re.S).group(1)))
    if kinds - named:
        fails.append(f"preview page: marks with no name: {sorted(kinds - named)}")
    return fails


def blade_time_checks(wav: Path) -> list[str]:
    """The song builder judges its bombs on the sabers as check.py and the page move them, from the times
    the level file holds (a block's beat is written to 4 decimals): how hard each cut is swung is ranked
    against all the level's cuts, and a ten-thousandth of a second can change that rank."""
    import contextlib
    import io
    import create_song
    import sabers as SB
    from bsmap import Level, parse_beatmap
    fails = []
    with contextlib.redirect_stdout(io.StringIO()):
        a, bpm, beats, s_, levels = create_song.build_levels(wav, ["Expert"], seed=1)
    lv = levels["Expert"]
    data = json.loads(json.dumps(create_song.level_json(lv, beats, a, bpm)))
    ver, n_, b_, w_, a2, c2, _ = parse_beatmap(data)
    back = s_.timeline(Level(lv.difficulty, "Standard", lv.filename, ver, lv.njs, lv.offset, n_, b_, w_, a2, c2, data, []))
    mine = create_song.level_blades(lv, a, beats, bpm, lv.raw.get("sliders", []), lv.walls)
    theirs = SB.level_blades(s_, back, mine.onset, mine.duration)
    off = sum(1 for n in lv.notes if round(n.t, 4) != round(round(n.b, 4) * 60.0 / bpm, 4))
    if mine.notes != theirs.notes or sorted(mine.walls) != sorted(theirs.walls) \
            or [(s["t"], s["tt"]) for s in mine.arcs] != [(s["t"], s["tt"]) for s in theirs.arcs]:
        fails.append("bombs: the build's sabers do not move as check.py's (block, wall or arc times differ)")
    if [k["s"] for c in (0, 1) for k in mine.cuts[c]] != [k["s"] for c in (0, 1) for k in theirs.cuts[c]]:
        fails.append("bombs: the build ranks how hard its cuts are swung differently from check.py")
    print(f"bombs: the build's sabers are check.py's ({off} of {len(lv.notes)} blocks a hair off their written time)"
          if not fails else "bombs: FAILED")
    return fails


def voice_arc_more_checks(song) -> list[str]:
    """voice_arcs.try_span takes the arcs audit.py takes, on a level of a few blocks over the test song's
    beats: a held note with no block where it starts gets its arc from the hand's block 0.4 s before
    while the voice sings on into it (not over silence); a sung ending's arc never starts where the
    audit would not count it (0.12 s before it, or so late it cannot cover three quarters of it); an arc the
    caller refuses is taken back and another landing tried; a next block that leaves no landing cut
    a turn from both gives way; a dot where the stretch starts is turned into the hand's cut, and with
    no block there one is added on the voice's attack (never sooner after the hand's block before it
    than the level swings), both undone when the arc is refused."""
    import audio
    import timing as TM
    import voice_arcs as VA
    from bsmap import Level, Note
    fails = []
    a = audio.analyze(song.folder / song.song_file)
    music = TM.music_for(a)
    grid = TM.Grid(music, song.bpm)
    bpb = song.bpm / 60.0
    beat_of = lambda t: t * bpb  # noqa: E731

    def level(red):
        # (the right hand keeps the beat on its own side; the left hand's blocks as given)
        blue = [Note(round(t * bpb, 4), 3, 0, 1, 1 if k % 2 == 0 else 0, 0, t) for k, t in enumerate((39.5, 41.0, 41.5, 42.5, 43.0))]
        red_ = [Note(round(t * bpb, 4), 1, 0, 0, d, 0, t) for t, d in red]
        return Level("Hard", "Standard", "HardStandard.dat", "3.3.0", 14.0, 0.0, sorted(blue + red_, key=lambda n: n.t), [], [])

    def span(lv, kind, t0, t1, **kw):
        return VA.try_span(lv, [], [], kind, t0, t1, music, grid, beat_of, [], **kw)
    # a held note 40.4-42.0 s, the left hand's block 0.4 s before it (down), its next at 44.0 s
    red = [(40.0, 1), (44.0, 1)]
    e = span(level(red), "held", 40.4, 42.0, sung=lambda x, y: 1.0)
    if e is None or abs(e["head"] - 40.0) > 1e-3:
        fails.append(f"voice arcs: a held note with the voice sung on into it got no arc from the block 0.4 s before ({e})")
    e = span(level(red), "held", 40.4, 42.0, sung=lambda x, y: 0.0)
    if e is not None and abs(e["head"] - 40.0) < 1e-3:
        fails.append("voice arcs: a held note's arc starts 0.4 s early over silence")
    # a block 0.12 s before a sung ending (the audit counts from 0.1 s), or 0.22 s into one 0.8 s long
    # (so late it cannot cover three quarters of it), starts no arc (the right hand's block may start one)
    for t_head, t0, t1 in ((40.0, 40.12, 41.72), (39.8, 39.58, 40.38)):
        e = span(level([(t_head, 1), (44.0, 1)]), "ending", t0, t1)
        if e is not None and (e["head"] < t0 - 0.1 or min(t1, e["land"]) - max(t0, e["head"]) < 0.75 * (t1 - t0)):
            fails.append(f"voice arcs: a sung ending's arc starts where the audit would not count it ({e['head'] - t0:+.2f} s)")
    # the caller refuses the first landing: the next one is tried
    calls = []
    e = span(level(red), "held", 40.0, 42.0, accept=lambda: calls.append(1) or len(calls) > 1)
    if e is None or len(calls) < 2:
        fails.append(f"voice arcs: a refused arc was not followed by another try ({len(calls)} tries)")
    # the left hand's next block 0.5 s after the landing cuts up: no landing cut turns from both the
    # first block (down) and it, so it gives way
    e = span(level([(40.0, 1), (42.5, 0), (44.5, 1)]), "held", 40.0, 42.0)
    if e is None or not any(abs(n.t - 42.5) < 1e-3 for n in e["gone"]):
        fails.append("voice arcs: a next block that leaves no landing cut did not give way")
    # a landing cut 135 degrees from the first block's can be the same swing (the right hand's up-left
    # cut, then a right cut: both backhands): never offered; with the hand's next block (down) 0.31 s
    # on, no cut is left, so that block gives way
    if VA.cuts_for(4, 1, 0.31) != [3] or VA.cuts_for(4, 1, 0.31, 1, 2.0) != []:
        fails.append(f"voice arcs: a landing cut on the first block's swing offered: {VA.cuts_for(4, 1, 0.31, 1, 2.0)}")
    # no arc: each hand's reason, in words (the left hand's block 0.15 s after the note starts, the
    # right hand's 0.5 s before it; no first block can be added)
    why: list = []
    real_add = VA.added_head
    VA.added_head = lambda *a_, **k_: None
    try:
        e = span(level([(40.15, 1), (44.0, 1)]), "held", 40.0, 42.0, why=why)
    finally:
        VA.added_head = real_add
    if e is not None or len(why) != 2 or not any(w.startswith("left hand") and "too late" in w for w in why) \
            or not any(w.startswith("right hand") and "too early" in w for w in why):
        fails.append(f"voice arcs: no arc and no reason for each hand: {why}")
    # a dot where a sung ending starts: turned into the cut the hand's flow brings it to (its block
    # before cut down 1 s earlier: it comes up) and the arc starts on it; refused, it stays a dot
    lv = level([(39.0, 1), (40.0, 8), (44.0, 1)])
    e = span(lv, "ending", 40.0, 41.6)
    if e is None or e.get("head_fix") != "turned" or e["first"].d != 0 or abs(e["head"] - 40.0) > 1e-3:
        fails.append(f"voice arcs: a dot where a sung ending starts was not turned into the hand's cut and arced "
                     f"({e and (e.get('head_fix'), e['first'].d, e['head'])})")
    lv = level([(39.0, 1), (40.0, 8), (44.0, 1)])
    e = span(lv, "ending", 40.0, 41.6, accept=lambda: False)
    if e is not None or not any(n.c == 0 and abs(n.t - 40.0) < 1e-3 and n.d == 8 for n in lv.notes):
        fails.append("voice arcs: a dot turned for an arc that was refused did not turn back")
    # no block of either hand where a held note starts (the left hand's last 1 s before, cut down): one
    # is added on the voice's attack, cut up (the hand's flow); refused, it is taken out again
    lv = level([(39.0, 1), (44.0, 1)])
    n0 = len(lv.notes)
    e = VA.try_span(lv, [], [], "held", 40.0, 42.0, music, grid, beat_of, [40.02])
    if e is None or e.get("head_fix") != "added" or abs(e["head"] - 40.02) > 1e-3 or e["first"] not in lv.notes \
            or e["first"].d != 0 or e["first"].y != 0:
        fails.append(f"voice arcs: no first block added on the voice's attack, cut the hand's way "
                     f"({e and (e.get('head_fix'), e['head'], e['first'].c, e['first'].d)})")
    lv = level([(39.0, 1), (44.0, 1)])
    e = VA.try_span(lv, [], [], "held", 40.0, 42.0, music, grid, beat_of, [40.02], accept=lambda: False)
    if e is not None or len(lv.notes) != n0:
        fails.append("voice arcs: a first block added for an arc that was refused was left in the level")
    # nor sooner after the hand's block before it than the level swings that hand (its block 0.1 s before)
    lv = level([(39.92, 1), (44.0, 1)])
    hand = sorted((n for n in lv.notes if n.c == 0), key=lambda n: n.t)
    if VA.added_head(lv, hand, 0, 40.0, 39.88, 40.12, music, grid, beat_of, [40.02], 1.2) is not None:
        fails.append("voice arcs: a first block added 0.1 s after the hand's block before it")
    import fix_arcs as FA
    line = FA.miss_line({"kind": "held", "t0": 94.6, "t1": 95.21, "why": ["right hand: b", "left hand: a"]})
    if line != "no arc over the held note at 1:34.60-1:35.21: left hand: a; right hand: b":
        fails.append(f"voice arcs: fix_arcs' line for an item left as it was: {line}")
    print("voice arcs: a held note's arc from 0.4 s before over singing; a sung ending's arc only where the audit "
          "counts it; another landing after a refused one; a next block in the way gives way; no landing on the "
          "first block's swing; each hand's reason for no arc; a dot turned into the hand's cut, or a first block "
          "added on the voice's attack, both undone with a refused arc" if not fails
          else "voice arcs (more): FAILED")
    return fails


def voice_arc_checks(song) -> list[str]:
    """voice_arcs.complete on a held note the audit lists (a stand-in audit): one hand's blocks over it
    give way to an arc from its first block to a landing block on a sound near where the note ends."""
    import audio
    import timing as TM
    import voice_arcs as VA
    from bsmap import Level, Note
    fails = []
    src = next(x for x in song.levels if x.difficulty == "Hard")
    a = audio.analyze(song.folder / song.song_file)
    music = TM.music_for(a)
    grid = TM.Grid(music, song.bpm)
    used = VA.taken(src.raw.get("sliders", []), src.raw.get("burstSliders", []))
    heads = [n for n in src.notes if n.c == 0 and n.t > 40 and n.d != 8 and (round(n.b, 3), 0) not in used
             and not any(s["c"] == 0 and s["b"] <= n.b + 4 and s["tb"] >= n.b for s in src.raw.get("sliders", []))]

    class Ctx:
        voice = None
    real = VA.level_audit
    kept, lv, t0, t1 = [], None, 0.0, 0.0
    try:
        for head in heads[:8]:                              # (where no spot or cut fits, a stretch is left alone: try a few)
            lv = Level(src.difficulty, src.characteristic, src.filename, src.version, src.njs, src.offset, list(src.notes),
                       list(src.bombs), list(src.walls), raw=src.raw)
            arcs = [dict(s) for s in src.raw.get("sliders", [])]
            chains = [dict(s) for s in src.raw.get("burstSliders", [])]
            t0, t1 = head.t, head.t + 2.0
            VA.level_audit = lambda ctx, lv_, arcs_, sec_of, t0=t0, t1=t1: (
                {} if any(abs(sec_of(s["b"]) - t0) < 0.01 for s in arcs_) else {"held notes with no arc": [{"t0": t0, "t1": t1}]})
            kept = VA.complete(lv, arcs, chains, Ctx(), music, grid, lambda t: t * song.bpm / 60.0, lambda b: b * 60.0 / song.bpm)
            if kept:
                break
    finally:
        VA.level_audit = real
    if len(kept) != 1:
        return [f"voice arcs: {len(kept)} arcs made over a held note (want 1)"]
    e = kept[0]
    head = next(n for n in lv.notes if abs(n.t - t0) < 1e-6 and n.c == 0)
    land = e["added"]
    if not (t1 - 0.32 <= land.t <= t1 + 0.65) or abs(float(music.nearest(land.t)[0]) - land.t) > TM.SILENT_S:
        fails.append(f"voice arcs: the landing block at {land.t:.2f} s is not on a sound near the note's end ({t1:.2f} s)")
    if e["removed"] > VA.MAX_REMOVE or any(n.c == 0 and t0 < n.t < land.t for n in lv.notes):
        fails.append("voice arcs: the hand still has blocks under its arc, or more than allowed were taken out")
    if VA.angle(head.d, land.d) < 135:
        fails.append("voice arcs: the landing block does not turn far enough from the arc's first block")
    # a landing spot crossing the other hand's block there in another row is not used (the preview marks
    # a crossing in one row only, check.py any in a generated level): with a right-hand block in the top
    # row of the lane left of the first spot tried, the arc lands on another spot
    import copy
    real_spots = VA.spots
    notes2 = [copy.copy(n) for n in src.notes]
    blue = next((n for n in notes2 if n.c == 1 and abs(n.t - land.t) <= 0.02), None)
    if blue is None:
        blue = Note(round(land.t * song.bpm / 60.0, 4), 2, 2, 1, 1, 0, land.t)
        notes2 = sorted(notes2 + [blue], key=lambda n: n.t)
    blue.x, blue.y, blue.d = 0, 2, 1
    VA.spots = lambda c, head_, d, diff=None: [(1, 0), (0, 0), (0, 1)]
    VA.level_audit = lambda ctx, lv_, arcs_, sec_of: (
        {} if any(abs(sec_of(s["b"]) - t0) < 0.01 for s in arcs_) else {"held notes with no arc": [{"t0": t0, "t1": t1}]})
    try:
        lv2 = Level(src.difficulty, src.characteristic, src.filename, src.version, src.njs, src.offset, notes2,
                    list(src.bombs), list(src.walls), raw=src.raw)
        k2 = VA.complete(lv2, [dict(s) for s in src.raw.get("sliders", [])], [dict(s) for s in src.raw.get("burstSliders", [])],
                         Ctx(), music, grid, lambda t: t * song.bpm / 60.0, lambda b: b * 60.0 / song.bpm)
    finally:
        VA.spots, VA.level_audit = real_spots, real
    land2 = k2[0]["added"] if k2 else None
    if land2 is None:
        fails.append("voice arcs: no arc made where one landing spot crosses the other hand")
    elif any(abs(o.t - land2.t) <= 0.02 and o.c != land2.c and (land2.x > o.x if land2.c == 0 else land2.x < o.x) for o in lv2.notes):
        fails.append(f"voice arcs: the landing block ({land2.x}, {land2.y}) crosses the other hand's block there")
    print(f"voice arcs: one arc {t0:.2f}-{land.t:.2f} s, {e['removed']} blocks of that hand taken out; with the other "
          f"hand's block in the way it lands on {(land2.x, land2.y) if land2 else None}")
    return fails


def voice_cache_checks(tmp: Path) -> list[str]:
    """vocals.py's cache knows which model separated a voice: an older model's voice is separated
    again once RoFormer is installed (and kept when that fails), a RoFormer voice is reused; word
    times are kept per voice content; a lead-in's voice is the old one moved (carry_over). The
    separators are stood in for: no model runs, and the cache is a temporary one."""
    import contextlib
    import io
    import os
    import align
    import vocals
    fails = []
    env = os.environ.get("LOCALAPPDATA")
    saved = {k: getattr(vocals, k) for k in ("roformer_available", "demucs_available", "available", "_roformer_voice")}
    os.environ["LOCALAPPDATA"] = str(tmp / "appdata")
    try:
        src = tmp / "voice-test.wav"
        sf.write(str(src), (np.random.default_rng(5).standard_normal(3 * SR) * 0.1).astype(np.float32), SR)
        key = vocals._crc(src)
        cache = vocals.cache_dir()
        cache.mkdir(parents=True)
        vocals._write_flac(cache / f"{key}.flac", np.full(3 * SR, 0.02, np.float32))
        (cache / f"{key}.json").write_text(json.dumps({"audio_crc": key, "model": "htdemucs"}), encoding="utf-8")
        runs = []

        def roformer(y, sr):
            runs.append(len(y))
            return np.full(len(y), 0.05, np.float32)

        def broken(y, sr):
            raise RuntimeError("no model")
        vocals.roformer_available = vocals.available = lambda: True
        vocals.demucs_available = lambda: False
        vocals._roformer_voice = roformer
        stem = vocals.stem_path(src)
        if len(runs) != 1 or vocals.stem_model(stem) != vocals.ROFORMER_NAME:
            fails.append(f"voice cache: an older model's voice was not separated again ({len(runs)} runs, "
                         f"model {vocals.stem_model(stem)})")
        vocals.stem_path(src)
        if len(runs) != 1:
            fails.append("voice cache: a voice RoFormer separated was separated again")
        lyr = [(1.0, "la la", 2.0)]
        words = align._cache_file(stem, lyr)
        x, _ = sf.read(str(stem), dtype="float32")
        vocals._write_flac(stem, x * 0.5)                   # (separated again: same file name, another voice)
        if align._cache_file(stem, lyr) == words:
            fails.append("voice cache: word times are kept by the voice's file name, not by the voice")
        (cache / f"{key}.json").write_text(json.dumps({"audio_crc": key, "model": "htdemucs"}), encoding="utf-8")
        vocals._roformer_voice = broken
        with contextlib.redirect_stderr(io.StringIO()):
            kept = vocals.stem_path(src)
        if kept is None or not kept.exists():
            fails.append("voice cache: a failed RoFormer run lost the voice separated earlier")
        new = tmp / "voice-test-lead-in.wav"
        sf.write(str(new), np.concatenate([np.zeros(SR // 2, np.float32), sf.read(str(src), dtype="float32")[0]]), SR)
        if not vocals.carry_over(src, new, 0.5, 3.5):
            fails.append("voice cache: a lead-in found no voice to move")
        else:
            v_new, _ = sf.read(str(vocals.cached_stem(new)), dtype="float32")
            v_old, _ = sf.read(str(vocals.cached_stem(src)), dtype="float32")
            if (len(v_new) != int(3.5 * SR) or np.abs(v_new[:SR // 2]).max() > 1e-6
                    or not np.allclose(v_new[SR // 2:], v_old, atol=1e-4)):
                fails.append("voice cache: the voice moved by a lead-in is not the old one 0.5 s later")
            if vocals.stem_model(vocals.cached_stem(new)) != vocals.stem_model(vocals.cached_stem(src)):
                fails.append("voice cache: the moved voice lost the note of its model")
        # the same audio written again as a float WAV (create_song's prepared audio, on every
        # build) keeps its key: libsndfile's PEAK chunk holds the time of writing and is left out;
        # a file without one keeps the key it always had (the whole file's checksum)
        import zlib
        if vocals._crc(src) != f"{zlib.crc32(src.read_bytes()):08x}":
            fails.append("voice cache: a WAV without a PEAK chunk got a new key (its kept voice is lost)")
        once, again = tmp / "voice-test-float.wav", tmp / "voice-test-float-again.wav"
        for p in (once, again):
            with sf.SoundFile(str(p), "w", samplerate=SR, channels=1, format="WAV", subtype="FLOAT") as f:
                f.write(sf.read(str(src), dtype="float32")[0])
        raw = bytearray(again.read_bytes())
        at = raw.find(b"PEAK")
        if at >= 0:                                         # (written a minute later)
            raw[at + 12:at + 16] = (int.from_bytes(raw[at + 12:at + 16], "little") + 60).to_bytes(4, "little")
            again.write_bytes(bytes(raw))
            if vocals._crc(once) != vocals._crc(again):
                fails.append("voice cache: the same audio written again gets another key (the time in its PEAK chunk)")
    finally:
        for k, v in saved.items():
            setattr(vocals, k, v)
        if env is None:
            os.environ.pop("LOCALAPPDATA", None)
        else:
            os.environ["LOCALAPPDATA"] = env
    print("voice cache: separated again by model, word times per voice, moved with a lead-in" if not fails
          else "voice cache: FAILED")
    return fails


def audio_edge_checks(tmp: Path) -> list[str]:
    """create_song's audio prep: a recording that starts and stops mid-sound gets its lead-in, a
    fade-in (no click after the silence), a fade-out where it was cut off and silence after it; one
    that is silent at both ends is not faded."""
    fails = []
    n = 12 * SR
    y = (0.5 * np.cos(2 * np.pi * 220 * np.arange(n) / SR)).astype(np.float32)
    y[0] = y[-1] = 0.5                                      # (heard at once, and to the last sample)
    src = tmp / "edges.wav"
    sf.write(str(src), y, SR, subtype="FLOAT")
    dst, info = create_song.prepare_audio(src, tmp)
    out, _ = sf.read(str(dst), dtype="float32")
    pad, tail = int(round(info.get("pad_s", 0) * SR)), int(round(info.get("tail_added_s", 0) * SR))
    music = out[pad:len(out) - tail]
    if (info.get("fade_in_s") != create_song.FADE_IN_S or info.get("fade_out_s") != create_song.FADE_OUT_S[0]
            or abs(info.get("tail_added_s", 0) - create_song.TAIL_KEEP_S) > 0.05 or len(music) != n):
        fails.append(f"audio edges: a recording cut off at both ends was not faded and given a tail: {info}")
    elif (np.abs(out[:pad]).max() > 0 or abs(music[0]) > 0.01 or np.abs(out[len(out) - tail:]).max() > 0
          or np.abs(music[-200:]).max() > 0.01 or np.abs(music[-3 * SR:-2 * SR]).max() < 0.45):
        fails.append("audio edges: the fades or the silence around the music are not where they belong")
    quiet = np.concatenate([np.zeros(SR, np.float32), y[:5 * SR] * np.hanning(5 * SR).astype(np.float32),
                            np.zeros(2 * SR, np.float32)])
    sf.write(str(tmp / "quiet-edges.wav"), quiet, SR, subtype="FLOAT")
    _, info2 = create_song.prepare_audio(tmp / "quiet-edges.wav", tmp)
    if any(k in info2 for k in ("fade_in_s", "fade_out_s", "tail_added_s")):
        fails.append(f"audio edges: a recording with silence at both ends was faded: {info2}")
    print("audio edges: a cut-off recording faded, with silence after it" if not fails else "audio edges: FAILED")
    return fails


def lyrics_compare_checks(tmp: Path) -> list[str]:
    """align.compare (align.py --lyrics a b --find-shift): the constant shift the voice's loudness
    points to is kept only when the aligner is clearly surer of the words with it. Where every line's
    voice comes in 2 s after its time tag, the loudness says +2 s for both candidates; the aligner
    (stood in for) is sure of one as written (its shift is not kept: on rap the loudness misleads)
    and of the other only 2 s later (kept); the one with the most sure words comes first."""
    import align
    fails = []
    tags = [3.0, 7.5, 11.0, 16.0, 19.5, 24.0, 28.5, 33.0]
    y = np.zeros(40 * SR, np.float32)
    rng = np.random.default_rng(9)
    for t in tags:                                          # (the voice: 2.5 s from 2 s after each tag)
        y[int((t + 2.0) * SR):int((t + 4.5) * SR)] = rng.standard_normal(int(2.5 * SR)).astype(np.float32) * 0.3
    vp = tmp / "compare-voice.wav"
    sf.write(str(vp), y, SR)
    nxt = tags[1:] + [37.0]
    as_written = [(t, "Mira tolu sen", e) for t, e in zip(tags, nxt)]
    late = [(t, "Vela suni ko ra", e) for t, e in zip(tags, nxt)]
    truth = {"Mira": tags, "Vela": [t + 2.0 for t in tags]}

    def aligner(_vp, lines):
        true = truth[lines[0][1].split()[0]]
        return [{"t": t0, "word": w, "line": i, "k": k, "score": 0.9 if abs(t0 - true[i]) < 0.3 else 0.1}
                for i, (t0, text, _) in enumerate(lines) for k, w in enumerate(text.split())]
    rows = align.compare(vp, [("as written", as_written), ("late", late)], find=True, align=aligner)
    by = {r["name"]: r for r in rows or []}
    if not rows or abs(by["as written"].get("found", 0.0) - 2.0) > 0.3:     # (it looks a quarter second ahead)
        fails.append(f"lyrics compare: the voice's loudness did not point 2 s late ({by.get('as written', {}).get('found')})")
    elif by["as written"]["shift"] != 0.0 or by["as written"]["sure"] != 24:
        fails.append(f"lyrics compare: a shift the aligner does not agree with was kept ({by['as written']['shift']:+.2f} s, "
                     f"{by['as written']['sure']} words sure)")
    elif abs(by["late"]["shift"] - 2.0) > 0.3 or by["late"]["sure"] != 32:
        fails.append(f"lyrics compare: a shift the aligner agrees with was not kept ({by['late']['shift']:+.2f} s)")
    elif rows[0]["name"] != "late":
        fails.append("lyrics compare: the candidate with the most sure words does not come first")
    print("lyrics compare: a loudness shift kept only when the aligner agrees; the surest candidate first"
          if not fails else "lyrics compare: FAILED")
    return fails


def lyrics_shift_peaks_checks(tmp: Path) -> list[str]:
    """align.compare with --find-shift on a voice that never pauses: the loudness scores a shift a bar
    off best (an extra phrase before the first line, the last line's onset missing), and the right
    one (the lyrics are 1.4 s late) only a little lower, a few tenths off where the words are sung
    (the loudness finds the bar, not the words); the aligner (stood in for: sure of a line's words
    the closer the line is to where it is sung, none a second off, as the real one searches a
    second either way) tries both, keeps the right one and moves it in small steps to where the
    words are surest. The loudness's best alone would have kept nothing."""
    import align
    fails = []
    tags = [6.0 + 3.0 * i for i in range(12)]
    true = [t - 1.4 for t in tags]                            # (the lyrics are 1.4 s late)
    rng = np.random.default_rng(5)
    y = (rng.standard_normal(46 * SR) * 0.05).astype(np.float32)      # (a voice that sings on all the time)
    for s in [true[0] - 3.0 + 0.3] + [t + 0.3 for t in true[:-1]]:   # (each line's loud syllable 0.3 s in)
        y[int(s * SR):int((s + 1.0) * SR)] *= 8.0
    vp = tmp / "shift-peaks-voice.wav"
    sf.write(str(vp), y, SR)
    ends = "ba da fa ga ka la ma na pa ra sa ta".split()
    lines = [(t, f"Mira tolu sen {ends[i]}", t + 2.5) for i, t in enumerate(tags)]

    def aligner(_vp, lines_):
        out = []
        for t0, text, _ in lines_:
            i = ends.index(text.split()[-1])
            sure = max(0, 4 - round(abs(t0 - true[i]) * 4))       # (all 4 words where it is sung, none 0.9 s off)
            out += [{"t": t0, "word": w, "line": i, "k": k, "score": 0.9 if k < sure else 0.1}
                    for k, w in enumerate(text.split())]
        return out
    rows = align.compare(vp, [("late", lines)], find=True, align=aligner)
    r = rows[0] if rows else {}
    if abs(r.get("found", 0.0) + 4.1) > 0.3:
        fails.append(f"lyrics shift peaks: the voice's loudness did not score the shift a bar off best ({r.get('found')})")
    elif len(r.get("peaks", [])) < 2 or not any(abs(s + 1.1) < 0.3 for s, _ in r["peaks"]):
        fails.append(f"lyrics shift peaks: the right shift was not among the ones the aligner tries ({r.get('peaks')})")
    elif abs(r.get("shift", 0.0) + 1.4) > 0.15 or r.get("sure") != 48:
        fails.append(f"lyrics shift peaks: kept {r.get('shift', 0.0):+.2f} s with {r.get('sure')} words sure "
                     f"(the words are surest at -1.40 s, all 48; tried {r.get('tried')})")
    print("lyrics shift peaks: the aligner judges the loudness's few best shifts and moves the surest onto the words"
          if not fails else "lyrics shift peaks: FAILED")
    return fails


def lyrics_checks(tmp: Path) -> list[str]:
    """Badly timed lyrics are flagged (lines crammed faster than anyone sings; a squeezed file that
    ends early) and well timed ones are not; lyrics given with --lyrics move by the song's audio prep
    shift (not the song's own saved ones), and moving LRC times keeps the tags whole."""
    fails = []
    syl = "la na da ba ta ka pa ma sa ra"                    # (made-up syllables)
    good = [(4.0 * i, syl, 4.0 * i + 3.5) for i in range(1, 20)]
    if create_song.lyrics_timing_notes(good, 90.0):
        fails.append(f"lyrics timing: well timed lines flagged: {create_song.lyrics_timing_notes(good, 90.0)}")
    crammed = good[:10] + [(44.0 + 0.4 * k, syl, 44.4 + 0.4 * k) for k in range(6)]
    if not any("faster than anyone sings" in n for n in create_song.lyrics_timing_notes(crammed, 90.0)):
        fails.append("lyrics timing: 60 words in 2.4 s not flagged")
    squeezed = [(1.0 + 0.8 * i, "la na da ba", 1.7 + 0.8 * i) for i in range(30)]
    if not any("squeezed" in n and "last line" in n for n in create_song.lyrics_timing_notes(squeezed, 90.0)):
        fails.append(f"lyrics timing: a squeezed file ending at 0:24 of 1:30 not flagged: "
                     f"{create_song.lyrics_timing_notes(squeezed, 90.0)}")
    moved = create_song.move_lrc("[ar:x]\n[00:59.996]la la\n[00:00.50]na\n", lambda t: None if t < 1.0 else t + 2.0)
    if moved != "[ar:x]\n[01:02.00]la la\n":
        fails.append(f"lyrics: LRC times not moved whole: {moved!r}")
    f = tmp / "lyrics-shift"
    (f / ".bsmapper").mkdir(parents=True)
    (f / ".bsmapper" / "audio_prep.json").write_text(json.dumps({"shift_s": 1.5}), encoding="utf-8")
    if (create_song.lyrics_shift(f, str(tmp / "found.lrc")) != 1.5
            or create_song.lyrics_shift(f, str(f / ".bsmapper" / "lyrics.lrc")) != 0.0
            or create_song.lyrics_shift(tmp, str(tmp / "found.lrc")) != 0.0):
        fails.append("lyrics: --lyrics not moved by the song's audio prep shift (or its own lyrics moved again)")
    # a section label that stands for singing the lyrics leave out ("Chorus x2"): it is kept with
    # the lines (moved with them), and the voice's singing after it becomes a sung line with no
    # words; after an "Instrumental" label, or with no label, that singing stays unlyriced
    import types
    lrc = tmp / "labels.lrc"
    lrc.write_text("[00:02.00]Mira tolu sen\n[00:08.00]\n[00:18.50]Chorus x2\n[00:19.00]\n", encoding="utf-8")
    read = create_song.shift_lyrics(create_song.song_lyrics(None, str(lrc)), 1.5)
    if list(read or []) != [(3.5, "Mira tolu sen", 9.5)] or getattr(read, "labels", None) != [(20.0, "Chorus x2")]:
        fails.append(f"lyrics: a section label not kept (and moved) with the lines: {read} {getattr(read, 'labels', None)}")
    hop = 0.02
    rms = np.zeros(int(60 / hop), np.float32)
    rms[int(3.5 / hop):int(9 / hop)] = 1.0                  # (the written line)
    rms[int(21 / hop):int(33 / hop)] = 1.0                  # (sung with no line over it)
    voice = types.SimpleNamespace(a=types.SimpleNamespace(rms=rms, hop_s=hop))
    for label, want in (("Chorus x2", True), ("Instrumental", False), (None, False)):
        lyr = create_song.Lyrics(list(read or []), [(20.0, label)] if label else [])
        a_ = types.SimpleNamespace(voice=voice, lyrics=lyr)
        got = create_song.unwritten_singing(a_)
        wordless = [(round(t0), round(t1)) for t0, text, t1 in a_.lyrics if text == create_song.UNWRITTEN]
        if want and (len(got) != 1 or wordless != [(21, 33)] or [x[1] for x in a_.lyrics][0] != "Mira tolu sen"):
            fails.append(f"lyrics: the singing after a {label!r} label is no sung line with no words: {got} {wordless}")
        if not want and (got or wordless):
            fails.append(f"lyrics: the singing after {label!r} became a sung line: {got}")
    print("lyrics: badly timed ones flagged, moved with the audio, labels kept" if not fails else "lyrics: FAILED")
    return fails


def _blade_spot(song, lv):
    """(moment, x, y) right where a blade swings in lv, so a bomb there is on its path; None if none."""
    import elements as E
    import sabers as SB
    bl = SB.level_blades(song, lv, SB.song_onset(song))
    hand = [n for n in lv.notes if n.c == 1]
    for a_, b_ in zip(hand, hand[1:]):
        t = (a_.t + b_.t) / 2
        if 0.4 < b_.t - a_.t < 1.2 and not any(abs(o.t - t) < 0.6 for o in lv.bombs):
            spot = next(((t, x, y) for x, y in E.BOMB_CELLS if bl.clearance(t, x, y)[0] < 0.15
                         and not any(abs(n.t - t) < 0.1 and (n.x, n.y) == (x, y) for n in lv.notes)), None)
            if spot:
                return spot
    return None


def fix_timing_more_checks(song, tmp: Path) -> list[str]:
    """fix_timing.py's second look and its bombs: a planned moment a hair off its block's own (numpy
    rounds the 4th decimal its own way) still finds the block; fix_options lists its ways nearest first,
    taking out last and never for an arc's first block; a bomb on a saber's path in a level it changes
    moves off it."""
    import contextlib
    import io
    import fix_timing as FT
    import sabers as SB
    import timing as TM
    fails = []
    lv = next(x for x in song.levels if x.difficulty == "Hard")
    n0 = lv.notes[len(lv.notes) // 2]
    m = FT._apply_plan(song, lv, {round(n0.t, 4) + 0.0004: n0.t + 0.05}, set())[1]
    m2 = FT._apply_plan(song, lv, {round(n0.t, 4) + 0.01: n0.t + 0.05}, set())[1]
    if m != 1 or m2 != 0:
        fails.append(f"fix_timing: a planned moment 0.4 ms off its block moved {m} blocks (want 1), one 10 ms off {m2} (want 0)")
    music = TM.music_of(song.folder / song.song_file)
    grid = TM.grid_of(music, song.bpm)
    ts = [n.t for n in lv.notes]
    for t in ts[10:40]:
        opts = TM.fix_options(t, ts, music, grid)
        near = [abs(o - t) for o in opts[:-1]]
        if not opts or opts[-1] is not None or near != sorted(near) or any(d > TM.REACH_S + 1e-9 for d in near):
            fails.append(f"fix_options at {t:.3f}: not nearest first within reach, taking out last: {opts}")
            break
        if None in TM.fix_options(t, ts, music, grid, heads=(t,)):
            fails.append("fix_options: an arc's first block may be taken out")
            break
    # a level fix_timing changes, with a bomb where a blade swings
    f = _copy_song(song, tmp, "fix-timing-bombs")
    raw = json.loads((f / lv.filename).read_text(encoding="utf-8"))
    for b in (65.26, 69.26):                                 # (blocks where nothing sounds, as in timing_checks)
        if not any(abs(float(o.get("b", 0)) - b) < 1.0 and o.get("c", 0) == 0 for o in raw["colorNotes"]):
            raw["colorNotes"].append({"b": b, "x": 1, "y": 0, "c": 0, "d": 1, "a": 0})
    spot = _blade_spot(song, lv)
    if spot is None:
        fails.append("fix_timing bombs: no spot on a blade's path to test with")
    else:
        raw.setdefault("bombNotes", []).append({"b": round(song.sec_to_beat(spot[0]), 4), "x": spot[1], "y": spot[2]})
        raw["bombNotes"].sort(key=lambda o: o.get("b", 0))
        raw["colorNotes"].sort(key=lambda o: o.get("b", 0))
        (f / lv.filename).write_text(json.dumps(raw), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            FT.main([str(f), "--levels", "Hard"])
        after = load_song(f)
        lv2 = next(x for x in after.levels if x.difficulty == "Hard")
        bad = SB.bomb_findings(SB.level_blades(after, lv2, SB.song_onset(after)), lv2.bombs, True)
        if bad or "bombs moved off a saber's path" not in out.getvalue():
            fails.append(f"fix_timing: a bomb left on a saber's path ({len(bad)} on one after it)")
    print("fix_timing: rounding-proof plan, second look nearest first, bombs kept off the sabers" if not fails
          else "fix_timing (1.4.2): FAILED")
    return fails


def lead_in_checks(song, tmp: Path) -> list[str]:
    """swap_audio.py --lead-in on a song whose music starts at once (the test song with its first
    1.5 s cut off and every object 1.5 s earlier, as a downloaded map can be): create_song.py --into
    says it has no lead-in; silence is added in whole beats so the music starts about 2 s in; every
    block moves by exactly that, the lyrics, the preview start and a Cinema video's offset with it; no
    level gets a problem; a write that fails half way and --undo leave every file as it was; --into
    waits while it is pending; made from another copy of the recording instead, it is the same lead-in
    with the copy's audio, and another edit of it is refused; the generated levels (with no block in the music's first 2 s, as made
    without a lead-in) get their opening from the audio and keep the rest as it was, a mapper's level
    only moves; once finished, a second run finds nothing to change. The voices the lead-ins carry
    over into the voice cache (vocals.carry_over: voice, parts, note) and the word times aligned on
    them are taken out of it again."""
    import vocals
    cache = vocals.cache_dir()
    had = set(cache.glob("*.json")) if cache.exists() else set()
    try:
        return _lead_in_run(song, tmp)
    finally:
        for j in (set(cache.glob("*.json")) - had) if cache.exists() else ():
            try:
                if j.name.startswith("words-"):
                    j.unlink(missing_ok=True)
                elif "moved_from" in json.loads(j.read_text(encoding="utf-8")):
                    for p in cache.glob(j.stem + ".*"):
                        p.unlink(missing_ok=True)
            except (OSError, ValueError, TypeError):
                pass


def _lead_in_run(song, tmp: Path) -> list[str]:
    import contextlib
    import io
    import swap_audio as SA
    fails = []
    f = _copy_song(song, tmp, "lead-in")
    cut = 1.5
    y, sr = sf.read(str(f / "song.egg"), dtype="float32", always_2d=True)
    sf.write(str(tmp / "lead-in-cut.wav"), y[int(cut * sr):], sr)
    (f / "song.egg").unlink()
    create_song.write_audio(tmp / "lead-in-cut.wav", f / "song.egg")
    from placement import FIRST_CUBE_S
    files, _ = SA.move_levels(load_song(f), f, lambda t: t - cut if t >= cut else None, {})
    for name, raw in files.items():
        if not name.startswith("Hard"):          # (generated on this audio: nothing before FIRST_CUBE_S)
            for k in ("colorNotes", "bombNotes", "obstacles", "sliders", "burstSliders"):
                if k in raw:
                    raw[k] = [o for o in raw[k] if o.get("b", 0) * 60.0 / song.bpm >= FIRST_CUBE_S]
        (f / name).write_text(json.dumps(raw), encoding="utf-8")
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    for st in info["_difficultyBeatmapSets"]:                 # (Hard is the mapper's: it starts at once)
        for e in st["_difficultyBeatmaps"]:
            if e["_difficulty"] == "Hard" and e["_beatmapFilename"].endswith(".generated.dat"):
                (f / e["_beatmapFilename"]).rename(f / "HardStandard.dat")
                e["_beatmapFilename"] = "HardStandard.dat"
    info["_previewStartTime"] = max(0.0, float(info.get("_previewStartTime", 0)) - cut)
    easy = [e for st in info["_difficultyBeatmapSets"] for e in st["_difficultyBeatmaps"] if e["_difficulty"] == "Easy"]
    for st in info["_difficultyBeatmapSets"]:                 # (no Easy: --into has a level to plan)
        st["_difficultyBeatmaps"] = [e for e in st["_difficultyBeatmaps"] if e["_difficulty"] != "Easy"]
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    for e in easy:
        (f / e["_beatmapFilename"]).unlink()
    (f / ".bsmapper").mkdir(exist_ok=True)
    lrc = "[00:01.00]la la la\n[00:08.50]na na\n"
    (f / ".bsmapper" / "lyrics.lrc").write_text(lrc, encoding="utf-8")
    (f / "cinema-video.json").write_text(json.dumps({"videoID": "x", "offset": 100}), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()) as out:
        create_song.main(["--into", str(f), "--difficulties", "Easy", "--dry-run"])
    if '"lead_in"' not in out.getvalue():
        fails.append("create_song --into: a song with no lead-in is not reported (lead_in)")
    start = load_song(f)
    t0 = {lv.filename: sorted(n.t for n in lv.notes) for lv in start.levels}
    b0 = {lv.filename: sorted(n.b for n in lv.notes) for lv in start.levels}

    def files_now():
        return {p.relative_to(f).as_posix(): p.read_bytes() for p in f.rglob("*") if p.is_file()}
    before = files_now()
    real = create_song.write_audio

    def broken(src_, dst_):
        Path(dst_).write_bytes(b"half")
        raise OSError("in use")
    create_song.write_audio = broken
    try:
        SA.lead_in(f)
        fails.append("lead-in: a write that failed did not stop it")
    except OSError:
        if files_now() != before:
            fails.append("lead-in: a write that failed half way left the song changed")
    finally:
        create_song.write_audio = real
    import timing as TM
    silent0 = _silent_cubes(start, TM.music_of(f / "song.egg"))
    r = SA.lead_in(f, fill=False)
    shift, beats, beat = r.get("lead_in_s"), r.get("lead_in_beats"), 60.0 / song.bpm
    if not shift or beats is None or abs(shift - beats * beat) > 1e-3 or not 1.9 <= r.get("music_starts_s", 0) <= 2.05 + beat:
        fails.append(f"lead-in: {shift} s ({beats} beats); the music now starts at {r.get('music_starts_s')} s")
        return fails
    new = load_song(f)
    for lv in new.levels:
        t1, b1 = sorted(n.t for n in lv.notes), sorted(n.b for n in lv.notes)
        if len(t1) != len(t0[lv.filename]) or any(abs(a + shift - b) > 5e-4 for a, b in zip(t0[lv.filename], t1)):
            fails.append(f"lead-in {lv.difficulty}: the blocks did not move by {shift} s")
        if any(abs(b - a - beats) > 1e-3 for a, b in zip(b0[lv.filename], b1)):
            fails.append(f"lead-in {lv.difficulty}: the blocks did not move by whole beats")
        if r["levels"][lv.difficulty]["problems"]:
            fails.append(f"lead-in {lv.difficulty}: {r['levels'][lv.difficulty]['problems']} problems")
    if (f / ".bsmapper" / "lyrics.lrc").read_text(encoding="utf-8") != create_song.move_lrc(lrc, lambda t: t + shift):
        fails.append("lead-in: the lyrics did not move with the audio")
    if json.loads((f / "cinema-video.json").read_text(encoding="utf-8"))["offset"] != round(100 - shift * 1000):
        fails.append("lead-in: the Cinema video's offset did not move with the audio")
    new_prev = json.loads((f / "Info.dat").read_text(encoding="utf-8"))["_previewStartTime"]
    if abs(new_prev - info["_previewStartTime"] - shift) > 0.011:
        fails.append("lead-in: the preview start did not move with the audio")
    if abs(json.loads((f / ".bsmapper" / "audio_prep.json").read_text(encoding="utf-8"))["shift_s"] - shift) > 1e-3:
        fails.append("lead-in: audio_prep.json does not say how far the song moved")
    if TM.carried_sounds(f / "song.egg") is None:
        fails.append("lead-in: the sounds heard in the old recording did not move with it (.bsmapper/sounds.json)")
    else:                                        # (the same music: no block on no sound that was on one)
        silent1 = {k: [round(t - shift, 3) for t in v] for k, v in _silent_cubes(new, TM.music_of(f / "song.egg")).items()}
        more = {k: [t for t in v if all(abs(t - b) > 0.002 for b in silent0.get(k, []))] for k, v in silent1.items()}
        if any(more.values()):
            fails.append(f"lead-in: blocks on a sound before it now on none: {more}")
    try:
        create_song.main(["--into", str(f), "--difficulties", "Easy", "--dry-run"])
        fails.append("create_song --into: built on a song whose lead-in waits")
    except SystemExit as e:
        if "waiting" not in str(e.code):
            fails.append(f"create_song --into while a lead-in waits: {e.code}")
    SA.undo(f)
    if files_now() != before:
        fails.append("lead-in --undo: the song's files are not back as they were")
    fails += _lead_in_copy_checks(f, tmp, y[int(cut * sr):], sr, shift, t0, files_now, before)
    with contextlib.redirect_stdout(io.StringIO()):
        r2 = SA.lead_in(f)                                    # (now with the generated levels' openings)
    filled = _opening_checks(f, r2, t0, shift, beat, fails)
    SA.finish(f)
    if TM.carried_sounds(f / "song.egg") is None:
        fails.append("lead-in --finish: .bsmapper/sounds.json is gone or no longer names song.egg")
    again = SA.lead_in(f, dry_run=True)
    if "nothing to change" not in str(again.get("lead_in")) or SA.pending_dir(f).exists():
        fails.append(f"lead-in: after --finish, a second run: {again.get('lead_in', again.get('lead_in_s'))}")
    print(f"lead-in: {shift:.3f} s ({beats} beats), every block moved by it, lyrics/preview/video too, undone, "
          f"the same made from another copy of the recording (another edit refused), "
          f"generated openings filled ({filled} blocks, the mapper's level only moved), finished"
          if not fails else "lead-in: FAILED")
    return fails


def _lead_in_copy_checks(f: Path, tmp: Path, y, sr: int, shift: float, t0: dict, files_now, before: dict) -> list[str]:
    """--lead-in from another copy of the song's recording (y: the file its audio was made from),
    here 0.3 s later, quieter and with half a second muted (the new audio is set to the game's
    loudness, so the mute, not the level, shows its source): it lines up to the sample, the lead-in
    and every block's move are the ones made from the song's own audio, the new audio is the copy's
    (silent where the copy is muted), audio_prep.json names the copy and how far the song moved from it, and
    --undo puts every file back. Another edit of it (3.3 s cut out of its middle) is refused and
    changes nothing."""
    import swap_audio as SA
    fails = []
    off, gain = 0.3, 0.8
    cp = tmp / "lead-in-copy.wav"
    mark = y * gain
    m0 = int(0.33 * len(y))                              # (clear of the stretches copy_offset compares)
    m1 = m0 + int(0.5 * sr)
    mark[m0:m1] = 0.0
    sf.write(str(cp), np.concatenate([np.zeros((int(off * sr), y.shape[1]), np.float32), mark]), sr)
    r = SA.lead_in(f, fill=False, src=cp)
    got = r.get("source") or {}
    if abs(got.get("offset_ms", 0) - off * 1000) > 0.05 or got.get("match", 0) < 0.95:
        fails.append(f"lead-in from a copy: lined up at {got.get('offset_ms')} ms (match {got.get('match')}), not {off * 1000:.0f} ms")
    if abs(r.get("lead_in_s", 0) - shift) > 1e-3:
        fails.append(f"lead-in from a copy: {r.get('lead_in_s')} s, from the song's own audio {shift:.3f} s")
    for lv in load_song(f).levels:
        t1 = sorted(n.t for n in lv.notes)
        if len(t1) != len(t0[lv.filename]) or any(abs(a + shift - b) > 5e-4 for a, b in zip(t0[lv.filename], t1)):
            fails.append(f"lead-in from a copy {lv.difficulty}: the blocks did not move by {shift} s")
    new, _ = sf.read(str(f / "song.egg"), dtype="float32", always_2d=True)
    i, g = int(round(shift * sr)), int(0.05 * sr)
    rms = lambda z: float(np.sqrt(np.mean(z ** 2))) if len(z) else 0.0     # noqa: E731
    muted = rms(new[i + m0 + g:i + m1 - g]) / max(rms(new[i:i + len(y)]), 1e-9)
    if rms(y[m0 + g:m1 - g]) < 0.2 * rms(y) or muted > 0.05:
        fails.append(f"lead-in from a copy: the new audio is not made from the copy (where the copy is muted it "
                     f"plays at {muted:.2f} of its level, the song's own audio at {rms(y[m0 + g:m1 - g]) / rms(y):.2f})")
    ap = json.loads((f / ".bsmapper" / "audio_prep.json").read_text(encoding="utf-8"))
    if ap.get("source") != cp.name or abs(ap.get("shift_s", 0) - (shift - off)) > 1e-3:
        fails.append(f"lead-in from a copy: audio_prep.json says {ap.get('source')}, {ap.get('shift_s')} s")
    SA.undo(f)
    if files_now() != before:
        fails.append("lead-in from a copy --undo: the song's files are not back as they were")
    other = tmp / "lead-in-other-edit.wav"
    k = len(y) // 2
    sf.write(str(other), np.concatenate([y[:k], y[k + int(3.3 * sr):]]), sr)
    try:
        SA.lead_in(f, fill=False, src=other)
        fails.append("lead-in from another edit (3.3 s cut out of it) was not refused")
    except SystemExit as e:
        if "not a copy" not in str(e.code):
            fails.append(f"lead-in from another edit: {e.code}")
    if files_now() != before or SA.pending_dir(f).exists():
        fails.append("lead-in from another edit: the song changed although it was refused")
    return fails


def _silent_cubes(song, music) -> dict:
    """{generated level file: times of its blocks with no sound under them (timing.off_time)}."""
    import timing as TM
    if music is None:
        return {}
    grid = TM.grid_of(music, song.bpm)
    return {lv.filename: sorted(round(o["t"], 3) for o in TM.off_time([n.t for n in lv.notes], music, grid, TM.spb_of(song),
                                                                      TM.arc_tail_times(lv)) if o["kind"] == "silent")
            for lv in song.levels if lv.generated and lv.notes}


def _opening_checks(f: Path, r: dict, t0: dict, shift: float, beat: float, fails: list) -> int:
    """After a lead-in with fill: each generated level has new blocks only in its opening (from about
    2 s to a beat before its own first object), its own blocks moved as they were, and no problem; the
    mapper's level only moved. Returns the blocks added."""
    import swap_audio as SA
    op = r.get("opening")
    if not isinstance(op, dict):
        fails.append(f"lead-in opening: {op}")
        return 0
    total = 0
    for lv in load_song(f).levels:
        if lv.characteristic != "Standard":
            continue
        ts, old = sorted(n.t for n in lv.notes), [x + shift for x in t0[lv.filename]]
        if not lv.generated:
            if lv.difficulty in op or len(ts) != len(old) or any(abs(a - b) > 5e-4 for a, b in zip(old, ts)):
                fails.append(f"lead-in opening: the mapper's {lv.difficulty} changed")
            continue
        e = op.get(lv.difficulty)
        if not isinstance(e, dict):
            fails.append(f"lead-in opening {lv.difficulty}: {e}")
            continue
        own = e["own_first_s"] - 0.006
        added, kept = [x for x in ts if x < own], [x for x in ts if x >= own]
        total += len(added)
        if len(added) != e.get("cubes") or len(kept) != len(old) or any(abs(a - b) > 5e-4 for a, b in zip(old, kept)):
            fails.append(f"lead-in opening {lv.difficulty}: {len(added)} blocks added ({e.get('cubes')} said), "
                         f"own blocks {len(old)} -> {len(kept)}")
        if added and (added[0] < 1.85 or added[-1] > e["own_first_s"] - beat + 0.01):
            fails.append(f"lead-in opening {lv.difficulty}: blocks at {added[0]:.2f}-{added[-1]:.2f} s, outside the opening")
        if added and not SA._join_flows(lv, own, lv.difficulty):
            fails.append(f"lead-in opening {lv.difficulty}: a hand cuts the same way again into the level's own blocks")
        if r["levels"][lv.difficulty]["problems"]:
            fails.append(f"lead-in opening {lv.difficulty}: {r['levels'][lv.difficulty]['problems']} problems")
    if not total:
        fails.append(f"lead-in opening: no generated level got blocks in its opening: {op}")
    return total


def version_checks(tmp: Path) -> list[str]:
    """plugin_version.py, with no network: versions compare as numbers; an installed copy finds its
    marketplace and the newest version there (on GitHub, else the marketplace's copy on this
    computer); a copy loaded before an update points to the new one; --update runs Claude Code's
    two commands, never with --yes, and names the new copy. And plugin.json and SKILL.md give the
    same version, the one the check reads."""
    import plugin_version as PV
    fails = []
    for a, b in (("1.4.10", "1.4.9"), ("2.0.0", "1.99.99"), ("1.5.0", "1.5.0-beta"), ("1.4.1", "1.4")):
        if not PV.newer(a, b) or PV.newer(b, a):
            fails.append(f"plugin_version: {a} is not newer than {b}")
    if PV.newer("1.4", "1.4.0") or PV.newer("1.4.0", "1.4"):
        fails.append("plugin_version: 1.4 and 1.4.0 are not the same version")
    plugins = tmp / "claude-config" / "plugins"

    def copy(ver: str) -> Path:
        root = plugins / "cache" / "mkt" / "bsm" / ver
        (root / ".claude-plugin").mkdir(parents=True, exist_ok=True)
        (root / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "bsm", "version": ver}), encoding="utf-8")
        return root

    def registry(ver: str, root: Path) -> None:
        (plugins / "installed_plugins.json").write_text(json.dumps({"version": 2, "plugins": {"bsm@mkt": [
            {"scope": "user", "installPath": str(root), "version": ver}]}}), encoding="utf-8")

    old, new = copy("1.0.2"), copy("1.0.10")
    registry("1.0.2", old)
    clone = plugins / "marketplaces" / "mkt"
    (plugins / "known_marketplaces.json").write_text(json.dumps({"mkt": {
        "source": {"source": "git", "url": "https://github.com/someone/market.git"},
        "installLocation": str(clone), "lastUpdated": "2026-01-01T00:00:00.000Z"}}), encoding="utf-8")
    cat = json.dumps({"name": "mkt", "plugins": [{"name": "bsm", "source": "./plugins/bsm"}]})
    newest, asked = ["1.0.10"], []

    def fetch(url: str) -> bytes:
        asked.append(url)
        if url.endswith("/.claude-plugin/marketplace.json"):
            return cat.encode()
        if url.endswith("/plugins/bsm/.claude-plugin/plugin.json"):
            return json.dumps({"name": "bsm", "version": newest[0]}).encode()
        raise OSError("no such file: " + url)

    def offline(url: str) -> bytes:
        raise OSError("offline")

    info = PV.check(old, fetch)
    if (info["status"], info["installed"], info["latest"]) != ("behind", "1.0.2", "1.0.10"):
        fails.append(f"plugin_version: 1.0.2 installed and 1.0.10 the newest gave {info['status']} ({info.get('reason')})")
    if not asked or any(not u.startswith("https://raw.githubusercontent.com/someone/market/HEAD/") for u in asked):
        fails.append(f"plugin_version: read {asked}")
    newest[0] = "1.0.2"
    if PV.check(old, fetch)["status"] != "up-to-date":
        fails.append("plugin_version: the newest version, installed, is not up-to-date")
    if PV.check(old, offline)["status"] != "unknown":
        fails.append("plugin_version: offline with no copy of the marketplace on the computer is not unknown")
    (clone / ".claude-plugin").mkdir(parents=True)
    (clone / ".claude-plugin" / "marketplace.json").write_text(cat, encoding="utf-8")
    (clone / "plugins" / "bsm" / ".claude-plugin").mkdir(parents=True)
    (clone / "plugins" / "bsm" / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": "bsm", "version": "1.1.0"}), encoding="utf-8")
    info = PV.check(old, offline)
    if (info["status"], info["latest"], info["latest_from"]) != ("behind", "1.1.0", "local"):
        fails.append(f"plugin_version: offline, the marketplace's copy on the computer gave "
                     f"{info['status']} {info['latest']} {info['latest_from']}")
    dev = tmp / "dev-copy"
    (dev / ".claude-plugin").mkdir(parents=True)
    (dev / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "bsm", "version": "0.9.0"}), encoding="utf-8")
    asked.clear()
    if PV.check(dev, fetch)["status"] != "unknown" or asked:
        fails.append("plugin_version: a development copy was checked against a marketplace")
    # updated after this conversation loaded 1.0.2: the task goes on with the new copy
    newest[0] = "1.0.10"
    registry("1.0.10", new)
    info = PV.check(old, fetch)
    if info["status"] != "updated" or Path(info["scripts"]) != new / "skills" / PV.SKILL / "scripts":
        fails.append(f"plugin_version: a copy loaded before an update gave {info['status']}, {info.get('scripts')}")
    # --update: Claude Code's two commands (never --yes), then the new copy named
    registry("1.0.2", old)
    ran = []

    def cli_run(cmd, cwd=None):
        ran.append(cmd[1:])
        if cmd[1:3] == ["plugin", "update"]:
            registry("1.0.10", new)
        return 0, "done"

    ok, _, got = PV.update(PV.check(old, fetch), run=cli_run, cli="claude")
    want = [["plugin", "marketplace", "update", "mkt"], ["plugin", "update", "bsm@mkt", "--scope", "user"]]
    if not ok or ran != want or got.get("skill_md") != str(new / "skills" / PV.SKILL / "SKILL.md"):
        fails.append(f"plugin_version --update: ran {ran}, gave {ok} {got}")
    # an update that does not take, and no command line: not updated, the commands named for the user
    registry("1.0.2", old)
    failed = PV.update(PV.check(old, fetch), run=lambda cmd, cwd=None: (1, "failed"), cli="claude")
    no_cli = PV.update(PV.check(old, fetch), run=cli_run, cli="")
    if failed[0] or no_cli[0] or len(ran) != 2 or not all(
            "claude plugin update bsm@mkt" in "\n".join(r[1]) for r in (failed, no_cli)):
        fails.append("plugin_version --update: a failed update, or no command line, was not reported "
                     "with the commands to run")
    plug = json.loads((Path(__file__).resolve().parent.parent / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    front = (SCRIPTS.parent / "SKILL.md").read_text(encoding="utf-8").split("---")[1]
    skill_v = next((ln.split(":", 1)[1].strip().strip('"') for ln in front.splitlines()
                    if ln.strip().startswith("version:")), None)
    if skill_v != plug.get("version"):
        fails.append(f"versions: plugin.json says {plug.get('version')}, SKILL.md {skill_v}")
    return fails


def restore_checks(tmp: Path) -> list[str]:
    """restore.py and the fixers' --undo keep the order of the changes. Fixers run in turns
    (fix_cubes, fix_arcs, fix_cubes again) are put back to the original by restore.py, which keeps
    the song's own records (moves, look, lyrics, audio prep, sounds, a merge record); a tool's --undo
    leaves a file as it is when another tool changed it later (another fixer, an evened ladder still
    waiting) or while a swapped recording waits; a level built again with --replace loses its fix
    records; a fix_walls record from before 1.4.5 still undoes. Made-up files: no level is built."""
    import shutil
    from datetime import datetime, timedelta
    from types import SimpleNamespace
    import generate
    import restore as R
    base = tmp / "restore"
    fails = []

    def song(name):
        f = base / name
        (f / ".bsmapper").mkdir(parents=True)
        (f / "Info.dat").write_text("{}", encoding="utf-8")
        (f / "Hard.dat").write_text("A", encoding="utf-8")
        return f

    def change(f, tool, new, name="Hard.dat", suffix=None):
        R.record_edit(f, name, tool, suffix or f".before-{tool}", {"n": 1})
        (f / name).write_text(new, encoding="utf-8")

    def cur(f, name="Hard.dat"):
        return (f / name).read_text(encoding="utf-8")

    # fixers in turns: neither --undo goes over the other's later change; restore.py puts back the original
    f = song("turns")
    change(f, "fix_cubes", "B")
    change(f, "fix_arcs", "C")
    change(f, "fix_cubes", "D")
    if len(R.load_manifest(f)["edited"]) != 2:
        fails.append("restore: a fixer run twice on a file left two records of it")
    for tool in ("fix_cubes", "fix_arcs"):
        out = R.undo_edits(f, tool)
        if cur(f) != "D" or "left as it is" not in out[0]:
            fails.append(f"restore: {tool} --undo over another tool's later change: {out}")
    own = ["audio_prep.json", "look.json", "lyrics.lrc", "merge.json", "moves.json", "sounds.json"]
    for name in own:
        (f / ".bsmapper" / name).write_text("{}", encoding="utf-8")
    R.restore(f)
    if cur(f) != "A":
        fails.append(f"restore: after fixers in turns it put back {cur(f)!r}, not the original")
    left = sorted(p.name for p in (f / ".bsmapper").iterdir())
    if left != own:
        fails.append(f"restore: the song's own records after restore.py: {left}")
    # the right order (the later tool first) puts back the original and clears the copies
    f = song("order")
    change(f, "fix_cubes", "B")
    change(f, "fix_arcs", "C")
    R.undo_edits(f, "fix_arcs")
    R.undo_edits(f, "fix_cubes")
    if cur(f) != "A" or R.load_manifest(f).get("edited") or len(list((f / ".bsmapper").iterdir())) != 1:
        fails.append("restore: fix_arcs --undo, then fix_cubes --undo did not put back the original and clear the copies")
    if "nothing" not in R.undo_edits(f, "fix_cubes")[0]:
        fails.append("restore: --undo with nothing to undo does not say so")
    # an evened ladder still waiting that set the file aside after the fix: undo the ladder first
    f = song("ladder")
    change(f, "fix_cubes", "B")
    lad = f / ".bsmapper" / f"ladder-{datetime.now() + timedelta(seconds=2):%Y%m%d-%H%M%S}"
    lad.mkdir()
    (lad / "ladder.json").write_text(json.dumps({"moved": ["Hard.dat"], "created": []}), encoding="utf-8")
    out = R.undo_edits(f, "fix_cubes")
    if cur(f) != "B" or "ladder.py" not in out[0]:
        fails.append(f"restore: fix_cubes --undo while an evened ladder waits: {out}")
    shutil.rmtree(lad)
    R.undo_edits(f, "fix_cubes")
    if cur(f) != "A":
        fails.append("restore: fix_cubes --undo once the ladder was undone did not put back the original")
    # a swapped recording waiting: --undo or --finish it first
    f = song("swap")
    change(f, "fix_arcs", "B")
    (f / ".bsmapper" / "audio-swap-pending").mkdir()
    out = R.undo_edits(f, "fix_arcs")
    if cur(f) != "B" or "swap" not in out[0]:
        fails.append(f"restore: fix_arcs --undo while a swapped recording waits: {out}")
    # a level built again with --replace: its fix records and copies go
    f = song("replace")
    (f / "Easy.generated.dat").write_text("G1", encoding="utf-8")
    change(f, "fix_cubes", "G2", "Easy.generated.dat")
    (f / "Easy.generated.dat").write_text("G3", encoding="utf-8")
    generate.write_manifest(f / ".bsmapper", SimpleNamespace(info_path=f / "Info.dat"), ["Easy.generated.dat"], {},
                            replaced=True)
    R.undo_edits(f, "fix_cubes")
    if cur(f, "Easy.generated.dat") != "G3" or R.load_manifest(f).get("edited") \
            or any(p.name.startswith("Easy.generated.dat.") for p in (f / ".bsmapper").iterdir()):
        fails.append("restore: a level built again with --replace kept its old fix records")
    # a fix_walls record from before 1.4.5 (no tool named), then idle_walls with the old shared name
    f = song("legacy")
    shutil.copy2(f / "Hard.dat", f / ".bsmapper" / "Hard.dat.original")
    (f / "Hard.dat").write_text("B", encoding="utf-8")
    R.save_manifest(f, {"info_file": "Info.dat", "generated": [],
                        "edited": [{"file": "Hard.dat", "backup": "Hard.dat.original", "when": "2026-11-29T10:00:00"}]})
    change(f, "idle_walls", "C", suffix=".original")
    R.undo_edits(f, "idle_walls")
    first = cur(f)
    R.undo_edits(f, "fix_walls", legacy="fix_walls")
    if (first, cur(f)) != ("B", "A"):
        fails.append(f"restore: an old fix_walls record and idle_walls after it undid to {first!r}, {cur(f)!r}")
    print("restore and --undo: order kept, the song's records kept" if not fails else "restore and --undo: FAILED")
    return fails


def merge_score_checks(tmp: Path) -> list[str]:
    """merge.py moves the scores of the levels it keeps (and of the base version's other modes) to
    the merged song; unmerge.py moves each back to its own version, and a score with nowhere to go
    stays under the merged song's id. Made-up player data: the game's own is not read."""
    import merge
    import unmerge

    def st(lid, d, mode="Standard", hs=1):
        return {"levelId": lid, "difficulty": d, "beatmapCharacteristicName": mode, "highScore": hs}

    def keys(stats):
        return {(s["levelId"], s["difficulty"], s["beatmapCharacteristicName"]): s["highScore"] for s in stats}
    a, b, m = "custom_level_A", "custom_level_B", "custom_level_M"
    start = [st(a, 3, hs=10), st(a, 1, hs=11), st(a, 2, "OneSaber", 12), st(b, 2, "OneSaber", 13), st(b, 4, hs=14)]
    pd = tmp / "merge-scores" / "PlayerData.dat"
    pd.parent.mkdir(parents=True)
    pd.write_text(json.dumps({"localPlayers": [{"favoritesLevelIds": [b, "x"], "levelsStatsData": start}]}),
                  encoding="utf-8")
    merge.migrate_playerdata(pd, {(a, 3): (m, 2), (b, 4): (m, 4)}, {a: m, b: m}, pd.parent / "backup", modes_from=a)
    data = json.loads(pd.read_text(encoding="utf-8"))
    player = data["localPlayers"][0]
    fails = []
    want = {(m, 2, "Standard"): 10, (a, 1, "Standard"): 11, (m, 2, "OneSaber"): 12, (b, 2, "OneSaber"): 13,
            (m, 4, "Standard"): 14}
    if keys(player["levelsStatsData"]) != want or player["favoritesLevelIds"] != [m, "x"]:
        fails.append(f"merge: scores moved to {sorted(keys(player['levelsStatsData']))}, favourites {player['favoritesLevelIds']}")
    player["levelsStatsData"].append(st(m, 0, hs=20))         # a level the merged song got after the merge
    moved, stayed = unmerge.move_back(data, {"score_moves": [[a, 3, m, 2], [b, 4, m, 4]]}, m, a, {b})
    if keys(player["levelsStatsData"]) != {**keys(start), (m, 0, "Standard"): 20} or (moved, stayed) != (3, 1) \
            or player["favoritesLevelIds"] != [b, "x"]:
        fails.append(f"unmerge: scores back to {sorted(keys(player['levelsStatsData']))} ({moved} moved, {stayed} stayed), "
                     f"favourites {player['favoritesLevelIds']}")
    print("merge and unmerge: scores moved and back" if not fails else "merge and unmerge: FAILED")
    return fails


def footprint_checks(tmp: Path) -> list[str]:
    """tools/footprint_check.py refuses a folder with no songs (a wrong path must not pass), finds a
    song whose title the repository holds, and passes a song it does not hold, also one subtitled "Beat
    Saber Remix" (the game's name is no one's, while a remixer a subtitle names is a name). A piece of a
    lyric line is found in a Python string (test data), in a quote inside a docstring or a comment and in a
    page's quote, also with one rare word in it; not in a docstring's own prose, nor when its words are all
    everyday ones or the repository's own (its prose's, in two files). A title that ends in "!" is found in
    a sentence. The game's own light names in environment-lights.json are no one's, while its note is
    still searched. Made-up words only."""
    import contextlib
    import io
    import uuid
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import footprint_check
    lib = tmp / "footprint"
    lib.mkdir()

    def run():
        with contextlib.redirect_stdout(io.StringIO()):
            return footprint_check.main([str(lib)])
    fails = []
    if run() != 2:
        fails.append("footprint check: a folder with no songs was not refused")
    (lib / "one").mkdir()
    info = lib / "one" / "Info.dat"
    info.write_text(json.dumps({"_songName": "Example Song", "_songAuthorName": "Example Artist"}), encoding="utf-8")
    if run() != 1:
        fails.append("footprint check: a song title the repository holds was not found")
    info.write_text(json.dumps({"_songName": f"T{uuid.uuid4().hex[:12]}", "_songAuthorName": f"A{uuid.uuid4().hex[:12]}"}),
                    encoding="utf-8")
    if run() != 0:
        fails.append("footprint check: a song the repository does not hold was found")
    made_up = {"_songName": f"T{uuid.uuid4().hex[:12]}", "_songAuthorName": f"A{uuid.uuid4().hex[:12]}"}
    info.write_text(json.dumps({**made_up, "_songSubName": "Beat Saber Remix"}), encoding="utf-8")
    if run() != 0:
        fails.append("footprint check: the subtitle \"Beat Saber Remix\" made the game's name a footprint")
    info.write_text(json.dumps({**made_up, "_songSubName": "Vexil Quarn Remix"}), encoding="utf-8")
    if ("Vexil Quarn", "artist", True) not in footprint_check.library_terms(lib)[0]:
        fails.append("footprint check: the remixer a subtitle names was not taken as a name")
    frags = {"morrow vexil quinth", "tell me what", "feel the thrum", "me a zorvex"}
    own = footprint_check.own_words([(Path("a.py"), 'def f():\n    """We feel the thrum."""\n'),
                                     (Path("b.md"), 'We feel the thrum, and "me a zorvex" quoted.\n')])
    if not {"feel", "thrum"} <= own or "zorvex" in own:
        fails.append("footprint check: the repository's own words (its prose in two files, not quotes) came out wrong")
    for name, text, want, what in [
            ("a.py", 'def f():\n    """Hums morrow vexil quinth all day."""\n', 0, "a docstring's own prose"),
            ("b.py", 'def f():\n    """A line such as "morrow vexil quinth" quoted."""\n', 1, "a quote in a docstring"),
            ("c.py", 'LRC = "[00:01.00] morrow vexil quinth again"\n', 1, "test data in a string"),
            ("d.py", 'x = 1  # a hook like "morrow vexil quinth"\n', 1, "a quote in a comment"),
            ("e.md", 'A hook such as "morrow\n  vexil quinth", quoted.\n', 1, "a page's quote over a line break"),
            ("f.py", 'MSG = "tell me what you see"\n', 0, "everyday speech"),
            ("g.py", 'MSG = "we feel the thrum of it"\n', 0, "the repository's own words"),
            ("h.py", 'HOOK = "you made me a zorvex"\n', 1, "one rare word")]:
        got = len(footprint_check.find_in(text, Path(name), [], frags, own))
        if got != want:
            fails.append(f"footprint check: {what}: {got} found, {want} expected")
    title = [("Vexil Quarn!", "title", True)]           # (no word boundary after a "!")
    if len(footprint_check.find_in("We hum Vexil Quarn! all day.\n", Path("g.md"), title, set())) != 1 \
            or footprint_check.find_in("We hum Vexil Quarn!s all day.\n", Path("g.md"), title, set()):
        fails.append("footprint check: a title that ends in \"!\" was not found in a sentence, or found inside a word")
    fake = json.dumps({"about": "A note on Qorvane Dusk.", "environments": {"XEnvironment": {
        "name": "Xeno", "basic": [[0, "light", "Zarn Lights"]], "groups": [{"id": 0, "name": "Pillars: Qorvane Dusk"}]}}}, indent=1)
    got = footprint_check.find_in(footprint_check.without_game_names(fake), Path("environment-lights.json"),
                                  [("Qorvane Dusk", "title", True), ("Zarn Lights", "title", True)], set())
    if len(got) != 1:
        fails.append(f"footprint check: the game's light names were taken for songs, or its note was not searched ({got})")
    print("footprint check: refuses an empty folder, finds names and quoted lyrics, passes the game's names and "
          "everyday speech" if not fails else "footprint check: FAILED")
    return fails


SELFTEST_MOVES = {
    "version": 2, "song": "Self Test - Drum Loop", "source": "made up for the self-test",
    "figures": {
        "stretch": {"about": "a diagonal stretch, one arm after the other",
                    "poses": ["...E|....|....", "....|....|z...", "....|q...|....", "....|....|...C"]},
        "drop_and_rise": {"about": "both arms dropped, then thrown up", "count": 2,
                          "poses": ["....|....|.dD.", ".uU.|....|...."]},
        "off_step": {"about": "one step each beat, a shoulder drop just before beat 3",
                     "poses": [[0, "....|....|.d.."], [1.5, "....|....|..D."], [2, "....|.u..|...."], [3, "....|..U.|...."]]},
    },
    "sections": [{"from": "0:00", "to": "0:30", "figures": ["stretch", "off_step"], "about": "first part"},
                 {"from": "0:30", "to": "1:10", "figures": ["drop_and_rise", "stretch"], "about": "second part"}],
}


def figure_checks() -> list[str]:
    """figures.py: poses read and written back, two hands cutting the same way lined up like one
    blade (sideways: stacked in the outer lane, a hand playing that alone on its own side), a moves
    file's mistakes found and its straight cuts noted, counts and lengths, an old moves file's steps
    (played hit by hit), and the bars planned: a section's figures in turn (a one-bar figure twice),
    a bar that plays an earlier one again taking its figure; how many of a pose's diagonals each
    level keeps."""
    import random
    import figures as FG
    import placement as P
    fails = []
    p = FG.parse_pose("...E|....|z...")
    if p != {1: (3, 2, 5), 0: (0, 0, 6)} or FG.pose_str(p) != "...E|....|z...":
        fails.append(f"figures: a pose not read or written back as it is: {p}")
    if FG.lined_up({0: (0, 1, 1), 1: (3, 0, 1)}) != {0: (1, 0, 1), 1: (2, 0, 1)}:
        fails.append(f"figures: two hands cutting down not lined up side by side: {FG.lined_up({0: (0, 1, 1), 1: (3, 0, 1)})}")
    # both hands cutting the same sideways way: one above the other in the outer lane the swing goes
    # to, the hand of that side on top (as human maps stack them)
    side = (FG.lined_up({0: (1, 0, 2), 1: (2, 1, 2)}), FG.lined_up({0: (0, 1, 3), 1: (2, 0, 3)}))
    if side != ({0: (0, 1, 2), 1: (0, 0, 2)}, {0: (3, 0, 3), 1: (3, 1, 3)}):
        fails.append(f"figures: a same-way sideways pair not stacked in the outer lane, that side's hand on top: {side}")
    # one hand playing such a stack alone: the hand from the far side cuts in its own inner lane (no
    # higher than the middle row), the hand of that side where it is; other poses as they are
    lone = (P.lone_spot(side[1], 0, 3, 0), P.lone_spot(side[1], 1, 3, 1), P.lone_spot({0: (0, 2, 2), 1: (0, 1, 2)}, 1, 0, 2),
            P.lone_spot(side[0], 0, 0, 1), P.lone_spot({0: (1, 0, 1), 1: (2, 0, 1)}, 0, 2, 0))
    if lone != ((1, 0), (3, 1), (2, 1), (0, 1), (2, 0)):
        fails.append(f"figures: a hand playing a stacked sideways pair alone not on its own side: {lone}")
    for bad in ("...E|....", "..EE|....|....", "....|.dD.|...."[:-1]):
        try:
            FG.parse_pose(bad)
            fails.append(f"figures: a broken pose was read: {bad!r}")
        except ValueError:
            pass
    errs = FG.check_moves({"figures": {"twice": {"poses": ["....|....|.d..", "....|....|.d.."]}},
                           "sections": [{"from": "0:10", "to": "0:20", "figures": ["nowhere"]}]})
    if not any("same way twice" in e for e in errs) or not any("no figure named nowhere" in e for e in errs):
        fails.append(f"figures: a moves file's mistakes not found: {errs}")
    mistakes = [e for e in FG.check_moves(SELFTEST_MOVES) if not FG.is_note(e)]
    if mistakes:
        fails.append(f"figures: the self-test's moves have mistakes: {mistakes}")
    # a dance cutting straight up or down more than a third of the time it is danced gets a note (human
    # dance maps: a tenth to a third), and its file is still played; arms thrown out and across get none
    pump = {"figures": {"pump": {"poses": ["....|....|.d..", "....|....|..D.", "....|.u..|....", "....|..U.|...."] * 3}}}
    sway = {"figures": {"sway": {"poses": ["....|q...|....", "....|...E|....", "....|....|z...", "....|....|...C"] * 3}}}
    said = [e for e in FG.check_moves(pump) if "straight up or down" in e]
    if not said or not all(FG.is_note(e) for e in FG.check_moves(pump)) \
            or any("straight up or down" in e for e in FG.check_moves(sway)):
        fails.append(f"figures: straight cuts not noted as a note: {FG.check_moves(pump)} / {FG.check_moves(sway)}")
    f = FG.figure_from_spec("slow", {"poses": ["....|....|.dD.", "-", ".uU.|....|...."], "count": 2})
    if f.length != 8.0 or [at for at, _ in f.poses] != [0.0, 2.0, 4.0] or f.doubles() != 1.0:
        fails.append(f"figures: counts or length wrong: {f.length} {[at for at, _ in f.poses]}")
    old, _ = FG.song_figures({"move_defs": {"m": {"steps": [{"L": [0, 0, 1]}, {"R": [3, 0, 1]}]}}})
    if not old.get("m") or not old["m"].by_hit:
        fails.append("figures: an old moves file's steps are not played hit by hit")
    figs = {"one": FG.figure_from_spec("one", {"poses": ["....|....|.d..", "....|....|..D.", "....|.u..|....", "....|..U.|...."]}),
            "two": FG.figure_from_spec("two", {"poses": ["....|....|.dD."] + ["-"] * 7})}
    secs = [{"t0": 0.0, "t1": 16.0, "figures": ["one", "two"]}]
    plan = FG.plan_bars({k: 2.0 * k for k in range(8)}, {6: (0, "same")}, figs, secs, random.Random(1))
    got = [(plan[k]["fig"], plan[k]["phase"]) for k in range(6)]
    if got != [("one", 0.0), ("one", 0.0), ("two", 0.0), ("two", 4.0), ("one", 0.0), ("one", 0.0)]:
        fails.append(f"figures: a section's figures not danced in turn: {got}")
    if plan[6].get("copy_of") != 0 or plan[6]["fig"] != "one":
        fails.append(f"figures: a bar playing an earlier bar again did not take its figure: {plan[6]}")
    # a pose's diagonals: none on Easy, about a third on Normal, most on Hard, all above (as custom maps
    # that dance a song have them), the same pose always the same way, one kept kept on harder levels too
    import placement as P
    keys = [(s, f"{c}:{x}:{y}:{d}") for s in range(12) for c in (0, 1) for x in range(4) for y in range(3) for d in (4, 5, 6, 7)]
    kept = {d_: [P.pose_diag_kept(s, k, d_) for s, k in keys] for d_ in ("Easy", "Normal", "Hard", "Expert", "ExpertPlus")}
    share = {d_: sum(v) / len(v) for d_, v in kept.items()}
    if (share["Easy"] != 0.0 or not 0.2 < share["Normal"] < 0.4 or not 0.75 < share["Hard"] < 0.95
            or share["Expert"] != 1.0 or share["ExpertPlus"] != 1.0):
        fails.append(f"figures: poses' diagonals kept {', '.join(f'{d_} {v:.0%}' for d_, v in share.items())}")
    if any(a_ and not b_ for lo, hi in (("Normal", "Hard"), ("Hard", "Expert")) for a_, b_ in zip(kept[lo], kept[hi])):
        fails.append("figures: a pose's diagonal kept on an easier level but straightened on a harder one")
    print("figures: poses, blades, sideways stacks, mistakes and notes, counts, the bars' plan and the poses' "
          "diagonals" if not fails else "figures: FAILED")
    return fails


def hole_checks() -> list[str]:
    """No empty stretches: a stretch of 2 s with no hit gets its strongest sound near the middle,
    kept clear of a hook by as much as asked, in every bar or in the bars asked (a quiet stretch,
    with no strong sound, stays as it is); a bar played again whose copy would leave 2 s without
    blocks stays as it was."""
    import random
    import choreo
    import placement as P
    from bsmap import Note
    fails = []

    def mom(t, pct=0.9):
        return {"t": t, "pos": 2.0 * t, "pct": pct, "metric": 0.5}
    chosen = [mom(0.0), mom(2.0)]
    moms = chosen + [mom(0.5), mom(1.0, 0.99), mom(1.5)]
    got = [m["t"] for m in P.fill_holes(chosen, moms, 0.3, 0, {0}, ([], [], [], None))]
    hook = [m["t"] for m in P.fill_holes(chosen, moms, 0.3, 0, {0}, ([1.2], [], [], None), 0.5)]
    still = [m["t"] for m in P.fill_holes(chosen, moms, 0.3, 0, {5}, ([], [], [], None))]
    every = [m["t"] for m in P.fill_holes(chosen, moms, 0.3, 0, None, ([], [], [], None))]
    quiet = [m["t"] for m in P.fill_holes(chosen, chosen + [mom(1.0, 0.5)], 0.3, 0, None, ([], [], [], None))]
    if (got != [0.0, 1.0, 2.0] or hook != [0.0, 0.5, 2.0] or still != [0.0, 2.0] or every != [0.0, 1.0, 2.0]
            or quiet != [0.0, 2.0]):
        fails.append(f"holes: a stretch not filled on its strongest sound, clear of a hook: {got} {hook} {still} {every} {quiet}")
    # 120 BPM, bars of 2 s: bar 3 plays bar 1 again, but bar 1 has a single block where bar 3 has four;
    # the copy would leave 2.5 s empty before bar 4
    def level():
        spec = [(2.0, 0, 1), (5.0, 0, 0), (5.5, 1, 0), (6.0, 0, 1), (6.5, 1, 1), (7.0, 0, 0), (7.5, 1, 0), (8.5, 0, 1)]
        return [Note(t * 2.0, 1 if c == 0 else 2, 0, c, d, 0, t) for t, c, d in spec]
    beats = [0.5 * i for i in range(40)]
    runs = []
    for hole_s in (None, 2.0):
        ns = level()
        done = choreo.replay_bars(ns, beats, 0, {3: (1, 0.9)}, ("same",), 0.2, random.Random(1), 120.0, {}, hole_s=hole_s)
        runs.append((done, sorted(n.t for n in ns if 5.9 < n.t < 8.0)))
    if runs != [(1, [6.0]), (0, [6.0, 6.5, 7.0, 7.5])]:
        fails.append(f"holes: a bar's copy leaving 2 s without blocks not kept as it was: {runs}")
    print("holes: empty stretches filled, quiet ones left, a copy that would empty one kept as it was" if not fails
          else "holes: FAILED")
    return fails


def music_wall_checks() -> list[str]:
    """music_walls.py: a stretch with no beat (soft knocks at no steady beat before the drums come
    in) found, and nothing in the drums; its walls on its sounds, in the lanes and clear of the
    blocks, a wall to lean away from or crouch under on Expert and none on Easy; the beat beside the
    track outside the grid, eight bars once; a v2 file leaves those out."""
    import audio as A
    import elements as E
    import music_walls as MW
    import placement as P
    from bsmap import Note
    fails = []
    rng = np.random.default_rng(5)
    intro_s = 12.0
    drums = drum_track()[:int(40 * SR)]
    y = np.zeros(int(intro_s * SR) + len(drums), dtype=np.float32)
    tt = np.arange(int(0.08 * SR)) / SR
    knock = (rng.standard_normal(len(tt)) * np.exp(-tt * 60) * 0.03).astype(np.float32)
    for t in (1.3, 2.9, 3.4, 5.8, 7.1, 7.4, 9.6, 10.5):
        y[int(t * SR):int(t * SR) + len(knock)] += knock
    y[int(intro_s * SR):] += drums
    a = A.analyze_array(y, SR)
    beats = A.track_beats(a, BPM)
    bar = P.bar_phase(a, beats)
    spans = MW.beatless_spans(a, beats, bar)
    if not spans or spans[0][0] > 3.0 or not 9.0 <= spans[0][1] <= 16.0 or any(s1 > 16.5 for _, s1 in spans):
        fails.append(f"music walls: the stretch with no beat not found as it is (0-14 s): {spans}")
    spans = spans[:1] or [(1.0, 13.0)]
    beat = 60.0 / BPM
    notes = []
    for i, b in enumerate(np.arange(16.0 / beat, 50.0 / beat)):
        n = Note(float(b), 1 + i % 2, 0, i % 2, 1)
        n.t = float(b) * beat
        notes.append(n)
    first = notes[0].t
    for diff in ("Easy", "Expert"):
        ws = MW.span_walls(notes, a, BPM, diff, spans, 1)
        dodge = [w for w in ws if w.x in (1, 2) or w.w == 4]
        if not ws or any(not 0 <= w.x <= 3 or w.x + w.w > 4 for w in ws)                 or any(w.t < spans[0][0] or w.t_end > min(spans[0][1], first - MW.CLEAR_S) + 1e-6 for w in ws):
            fails.append(f"music walls: {diff}'s walls of the stretch outside it, the lanes or the blocks' room: "
                         f"{[(round(w.t, 2), w.x, w.w) for w in ws]}")
        if (diff == "Easy") == bool(dodge):
            fails.append(f"music walls: {diff} has {len(dodge)} walls to lean away from or crouch under")
    show = MW.show_walls(notes, a, BPM, beats, bar, spans)
    if len(show) != MW.SHOW_BARS * 4 * 2 or any(w.x not in (-1, 4) for w in show) or any(not first <= w.t <= notes[-1].t for w in show):
        fails.append(f"music walls: the beat beside the track not on {MW.SHOW_BARS} bars outside the grid: {len(show)} walls")
    v2 = E.beatmap_v2(notes, show + MW.span_walls(notes, a, BPM, "Expert", spans, 1), [], [])
    if any(o["_lineIndex"] < 0 or o["_lineIndex"] > 3 for o in v2["_obstacles"]) or not v2["_obstacles"]:
        fails.append("music walls: a v2 level kept walls outside the grid (or lost the others)")
    print("music walls: the stretch with no beat, its walls, the beat beside the track, v2" if not fails
          else "music walls: FAILED")
    return fails


def sung_line_checks(tmp: Path) -> list[str]:
    """The sung lines (made-up syllables): a line sung again is the chorus, a line's last hit before
    a breath is a line end (not one running on into more hits), a line's first hit its start; a
    triplet feel is found by its sounds on the thirds of the beat; saved lyrics left in the
    recording's timing are moved by the voice; a moves file's sections move with the audio's
    lead-in."""
    import types
    import figures as FG
    import placement as P
    fails = []
    a = types.SimpleNamespace(lyrics=[(10.0, "Mira tolu sen vela", 14.0), (20.0, "Kavi doro pelu", 24.0),
                                      (30.0, "Mira tolu sen vela", 34.0)])
    ts = [10.0, 10.5, 11.0, 12.0, 14.2, 20.0, 20.5, 21.0, 23.8, 24.0, 30.0, 30.5, 31.0, 33.0, 36.0]
    chosen = [{"t": t, "pct": 0.5, "metric": 0.5, "sing": 0.5} for t in ts]
    if [again for _, _, again in P.sung_lines(a)] != [True, False, True]:
        fails.append(f"sung lines: the chorus not told from the verse: {P.sung_lines(a)}")
    kinds = P.line_kind_at([10.0, 12.0, 15.0, 20.5, 31.0], a)
    if kinds != ["chorus", "chorus", None, "verse", "chorus"]:
        fails.append(f"sung lines: parts wrong: {kinds}")
    ends = sorted(k for _, k in P.line_end_moments(chosen, a))
    if ends != [3, 13]:
        fails.append(f"sung lines: line ends on a breath are {[ts[k] for k in ends]}, not 12.0 and 33.0")
    starts = P.line_start_moments(chosen, a)
    if starts != {0: "chorus", 5: "verse", 10: "chorus"}:
        fails.append(f"sung lines: line starts wrong: {starts}")
    beats = [0.5 * i for i in range(40)]
    thirds = types.SimpleNamespace(onsets=[b + k * 0.5 / 3 for b in beats[:-1] for k in range(3)])
    quarters = types.SimpleNamespace(onsets=[b + k * 0.5 / 4 for b in beats[:-1] for k in range(4)])
    if P.beat_division(thirds, beats) != 3 or P.beat_division(quarters, beats) != 4:
        fails.append("feel: a triplet feel (or a straight one) not found by its sounds between the beats")
    lines = [(10.0, "Mira tolu sen", 14.0), (20.0, "Kavi doro", 24.0), (30.0, "Vela suni ko", 34.0)]
    if create_song.lyrics_fit(lines, [12.0, 22.0, 32.0]) != 0.0 or create_song.lyrics_fit(lines, [12.0, 22.0, 32.0], 2.0) != 1.0:
        fails.append("lyrics timing: lines starting on the singing not counted")
    real = sys.modules.get("vocals")
    try:
        for onsets, want in (([12.0, 22.0, 32.0], 12.0), ([10.0, 20.0, 30.0], 10.0)):
            sys.modules["vocals"] = types.SimpleNamespace(available=lambda: True, voice=lambda p, on=onsets: types.SimpleNamespace(
                notes=[{"t": t} for t in on]))
            a2, info = types.SimpleNamespace(lyrics=list(lines)), {}
            create_song.fix_saved_lyrics_timing(a2, tmp / "song.egg", 2.0, info)
            if a2.lyrics[0][0] != want or (want == 12.0) != ("lyrics_moved" in info):
                fails.append(f"lyrics timing: saved lyrics {'not ' if want == 12.0 else ''}moved by the lead-in: "
                             f"{a2.lyrics[0][0]} {info}")
    finally:
        if real is not None:
            sys.modules["vocals"] = real
        else:
            sys.modules.pop("vocals", None)
    moved = create_song.shift_moves({"figures": {}, "sections": [{"from": "0:10", "to": "1:05.5", "figures": []}]}, 1.5)
    if [FG.parse_time(moved["sections"][0][k]) for k in ("from", "to")] != [11.5, 67.0]:
        fails.append(f"moves: sections not moved by the audio's lead-in: {moved['sections']}")
    f = tmp / "moves-shift"
    (f / ".bsmapper").mkdir(parents=True)
    (f / ".bsmapper" / "audio_prep.json").write_text(json.dumps({"shift_s": 1.5}), encoding="utf-8")
    if (create_song.moves_shift(f, str(tmp / "moves.json")) != 1.5
            or create_song.moves_shift(f, str(f / ".bsmapper" / "moves.json")) != 0.0):
        fails.append("moves: --moves not moved by the song's audio prep shift (or its own moves moved again)")
    print("sung lines: chorus, verse, line ends and starts; feel; lyrics timing; moves moved"
          if not fails else "sung lines: FAILED")
    return fails


def moves_one_saber_checks(wav: Path, song, tmp: Path) -> list[str]:
    """A new song with its own figures (a moves file) and One Saber levels: the figures are danced
    (blocks placed as their poses, none left at eye height in the middle lanes), the One Saber levels
    are one saber's, the saved moves file's sections moved by the audio's lead-in, and check.py finds
    nothing wrong in either mode."""
    import contextlib
    import io
    import audio
    import figures as FG
    fails = []
    mf = tmp / "selftest-moves.json"
    mf.write_text(json.dumps(SELFTEST_MOVES), encoding="utf-8")
    out = tmp / "moves-one-saber"
    out.mkdir()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        create_song.main([str(wav), "--out", str(out), "--seed", "1", "--difficulties", "Normal,Expert",
                          "--one-saber", "--moves", str(mf)])
    txt = buf.getvalue()
    rep = json.loads(txt[txt.index("{\n"):])
    folder = next(out.iterdir())
    if rep.get("moves") != "this song's own moves":
        fails.append(f"moves: the song's own figures not used ({rep.get('moves')})")
    if (rep.get("one_saber") or {}).get("moves") != "the song's own figures":
        fails.append(f"one saber: the song's own figures not used ({(rep.get('one_saber') or {}).get('moves')})")
    s2 = load_song(folder)
    one = {lv.difficulty: lv for lv in s2.levels if lv.characteristic == "OneSaber"}
    if sorted(one) != ["Expert", "Normal"]:
        fails.append(f"one saber: levels {sorted(one)}, not Normal and Expert")
    if any(n.c != 1 for lv in one.values() for n in lv.notes) or not all(lv.notes for lv in one.values()):
        fails.append("one saber: a block that is not the one saber's (or a level with none)")
    # (the preview and fix_cubes judge them as check.py does: nothing marked, nothing to change)
    import fix_cubes as FC
    import preview as PV
    for d_, lv in sorted(one.items()):
        kinds = sorted({p["kind"] for p in PV.find_problems(lv, bpm=s2.bpm)})
        if kinds:
            fails.append(f"one saber: the preview marks {d_} ({', '.join(kinds)})")
        if FC.fix_level(lv, s2.bpm)[0] is not None:
            fails.append(f"one saber: fix_cubes would change {d_}")
    shift = float((rep.get("audio_prep") or {}).get("shift_s", 0.0) or 0.0)
    saved = json.loads((folder / ".bsmapper" / "moves.json").read_text(encoding="utf-8"))
    if abs(FG.parse_time(saved["sections"][1]["from"]) - (30.0 + shift)) > 0.011:
        fails.append(f"moves: the saved sections were not moved by the lead-in ({shift} s): {saved['sections'][1]}")
    with contextlib.redirect_stdout(io.StringIO()):
        bad = check.main([str(folder), "--json"])
    if bad != 0:
        fails.append("moves / one saber: check.py reports problems")
    _, _, _, _, lv_ = create_song.build_levels(song.folder / song.song_file, ["Expert"], bpm=song.bpm, seed=1, title="Self Test",
                                               artist="Self Test", a=audio.analyze(song.folder / song.song_file),
                                               choreo=dict(SELFTEST_MOVES), info={})
    st = getattr(lv_["Expert"], "stats_note", {}) or {}
    if st.get("figure_cubes", 0) < 0.3 * len(lv_["Expert"].notes):
        fails.append(f"moves: only {st.get('figure_cubes', 0)} of {len(lv_['Expert'].notes)} blocks placed as the figures' poses")
    # (two of the made-up poses hold an arm at eye height in a middle lane: out of the view's middle,
    # human maps keep 2-4% of their blocks there)
    eye = sum(1 for n in lv_["Expert"].notes if n.x in (1, 2) and n.y == 1) / max(len(lv_["Expert"].notes), 1)
    if eye > 0.05:
        fails.append(f"moves: {eye:.0%} of the Expert blocks at eye height in the middle lanes (poses there kept as written)")
    print(f"moves and one saber: {st.get('figure_cubes', 0)} of {len(lv_['Expert'].notes)} Expert blocks from the figures, "
          f"One Saber {', '.join(f'{d} {len(lv.notes)}' for d, lv in sorted(one.items()))}" if not fails else "moves and one saber: FAILED")
    return fails


def figure_in_step_checks(wav: Path) -> list[str]:
    """A figure whose two-hand poses have both arms move together (thrown up, dropped, out to the
    sides and down) never has the hands cut it opposite ways: a hand that arrives on the other swing
    (after a hit between the counts, or a rest) lets the hand set up play the pose alone and comes
    back in step for the next one, instead of playing the rest of the figure turned over (both arms
    down becoming one up and one down), on Normal too (where most poses are one hand's). The poses
    stay two-handed otherwise. torn_hand and in_step_pose tell such a pose from a stretch (one arm up
    while the other comes down)."""
    import contextlib
    import io
    import audio
    import placement as P
    fails = []
    moves = {"version": 2, "song": "Self Test - Drum Loop", "source": "made up for the self-test",
             "figures": {"throw_up": {"about": "both arms thrown up and dropped, then out to the sides and down",
                                      "poses": [".uU.|....|....", "....|....|.dD.", "q..E|....|....", "....|....|z..C"]}},
             "sections": [{"from": "0:00", "to": "1:10", "figures": ["throw_up"], "about": "all of it"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        lv_ = create_song.build_levels(wav, ["Normal", "Hard", "Expert", "ExpertPlus"], bpm=BPM, seed=1, title="Self Test",
                                       artist="Self Test", a=audio.analyze(wav), choreo=moves, info={})[4]
    up, down = {0, 4, 5}, {1, 6, 7}
    for d, lv in sorted(lv_.items()):
        by: dict = {}
        for n in lv.notes:
            by.setdefault(round(n.b, 3), []).append(n)
        torn, high = [], [0, 0]
        for g in by.values():
            r = [n for n in g if n.c == 0 and n.d != 8]
            b = [n for n in g if n.c == 1 and n.d != 8]
            if len(r) == 1 and len(b) == 1 and r[0].y == b[0].y \
                    and ((r[0].d in up and b[0].d in down) or (r[0].d in down and b[0].d in up)):
                torn.append(f"{r[0].t:.2f} s")
            if any(n.y == 2 for n in g):
                high[len(g) >= 2] += 1
        if torn:
            fails.append(f"figure in step: {d} has the hands cut a pose of theirs opposite ways at {', '.join(torn[:4])}")
        if high[1] < 0.85 * sum(high):
            fails.append(f"figure in step: {d} plays {high[0]} of its {sum(high)} thrown-up poses with one hand")
    # (the rule itself: both arms down with the left one turned over is torn; a stretch, one arm up
    # while the other comes down, turned over is still a stretch; a pose turned over whole is whole)
    w = [(0, 1, 0, 6), (1, 2, 0, 7)]
    if (P.torn_hand(w, [[0, 4, (1, 0)], [1, 7, (2, 0)]]) != 0 or P.torn_hand(w, [[0, 4, (1, 0)], [1, 5, (2, 0)]]) is not None
            or P.torn_hand([(0, 0, 0, 6), (1, 3, 2, 5)], [[0, 4, (0, 0)], [1, 5, (3, 2)]]) is not None
            or not P.in_step_pose({0: (1, 0, 2), 1: (2, 0, 2)}) or P.in_step_pose({0: (0, 0, 6), 1: (3, 2, 5)})):
        fails.append("figure in step: torn_hand / in_step_pose do not tell a torn pose from a whole one or a stretch")
    print("figure in step: no pose cut opposite ways by its hands, the poses two-handed" if not fails
          else "figure in step: FAILED")
    return fails


def replay_pose_checks() -> list[str]:
    """The passes that mend the flow after the figures never have the hands cut a pose opposite ways
    either: where a hand's block on the same swing as its block before is half of a two-hand pose the
    hands cut together, mend_flow does not turn it (and the hand's blocks after it) over, the block
    goes and the hand comes in on the swing it has; a bar played again that leaves a hand on the
    other swing for the pose right after it does the same; a stack turns over whole."""
    import random
    import choreo
    from bsmap import Note
    fails = []
    let = "udlrqezco"

    def cube(t, c, d, y=0):
        return Note(t * 2.0, 1 if c == 0 else 2, y, c, d, 0, t)

    def shown(ns):
        return " ".join(f"{n.t:.1f}{'rb'[n.c]}{let[n.d]}" for n in sorted(ns, key=lambda n: (n.t, n.c, n.y)))
    # red cuts down at 0.0 and down again at 0.5, with blue in a pose both hands cut down (top row)
    ns = [cube(0.0, 0, 1), cube(0.5, 0, 1, 2), cube(1.0, 0, 0), cube(1.5, 0, 1),
          cube(0.0, 1, 0), cube(0.5, 1, 1, 2), cube(1.0, 1, 0)]
    choreo.mend_flow(ns, 0.9)
    if shown(ns) != "0.0rd 0.0bu 0.5bd 1.0ru 1.0bu 1.5rd":
        fails.append(f"replay poses: mend_flow cut a pose the hands move together opposite ways: {shown(ns)}")
    ns = [cube(0.0, 0, 1), cube(0.5, 0, 1, 0), cube(0.5, 0, 1, 1), cube(1.0, 0, 0)]
    choreo.mend_flow(ns, 0.9)
    if shown(ns) != "0.0rd 0.5ru 0.5ru 1.0rd":
        fails.append(f"replay poses: mend_flow split a stack: {shown(ns)}")
    # 120 BPM, bars of 2 s: bar 3 plays bar 1 again (red down, up, down), where bar 3 had red end on
    # an up; bar 4 opens with a pose both hands cut down
    spec = [(2.0, 0, 1), (2.5, 0, 0), (3.0, 0, 1), (2.0, 1, 1), (2.5, 1, 0),
            (6.0, 0, 1), (6.5, 0, 0), (6.0, 1, 1), (6.5, 1, 0), (7.0, 1, 1),
            (8.0, 0, 1), (8.0, 1, 1), (8.5, 0, 0), (8.5, 1, 0), (9.0, 0, 1)]
    ns = [cube(t, c, d, 2 if t == 8.0 else 0) for t, c, d in spec]
    done = choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.2,
                              random.Random(1), 120.0, {3: {2.0: 7.0}}, rest_s=1.2)
    after = shown([n for n in ns if n.t > 7.9])
    if done != 1 or after != "8.0bd 8.5ru 8.5bu 9.0rd":
        fails.append(f"replay poses: the blocks after a bar played again cut a pose opposite ways ({done} bars): {after}")
    print("replay poses: the flow mended after a bar played again without cutting a pose opposite ways"
          if not fails else "replay poses: FAILED")
    return fails


def flow_dot_reset_checks() -> list[str]:
    """The hand flow as check.py counts it: a dot is a swing, the one the flow needs (mend_flow
    leaves down, dot, down as it is, and turns down, dot, up); a pose the hands cut together on a
    hook (a keep) is never torn, the hand's swing before it goes instead (mend_flow, and the blocks
    after a bar played again, replay_bars); a hook's or a shout's down cut is never turned up by a run
    of turns: the run's first swing goes instead, or the hand's swing before the hook where the hook
    starts the run (mend_flow, and the blocks after a bar played again); a level whose resets break the flow too often has some
    lone blocks turned back, under the cap, a keep's block never (limit_resets); a figure whose cut
    after a dot swings the same way as the dot gets a note (figures.check_moves), one cut the
    other way none."""
    import random
    import choreo
    import figures as FG
    from bsmap import Note
    from metrics import parity_breaks, swings
    fails = []
    let = "udlrqezco"

    def cube(t, c, d, y=0):
        return Note(t * 2.0, 1 if c == 0 else 2, y, c, d, 0, t)

    def shown(ns):
        return " ".join(f"{n.t:.1f}{'rb'[n.c]}{let[n.d]}" for n in sorted(ns, key=lambda n: (n.t, n.c, n.y)))
    for spec, want in (([(0.0, 1), (0.3, 8), (0.6, 1)], "0.0rd 0.3ro 0.6rd"),
                       ([(0.0, 1), (0.3, 8), (0.6, 0), (0.9, 1)], "0.0rd 0.3ro 0.6rd 0.9ru")):
        ns = [cube(t, 0, d) for t, d in spec]
        choreo.mend_flow(ns, 0.9)
        if shown(ns) != want:
            fails.append(f"flow: a dot not taken as the swing the flow needs: {shown(ns)} (want {want})")
    # red down at 0.0, then down again at 0.5 in a top-row pose with blue down, a hook's: red's 0.0 goes
    ns = [cube(0.0, 0, 1), cube(0.5, 0, 1, 2), cube(0.5, 1, 1, 2), cube(1.0, 0, 0), cube(1.0, 1, 0)]
    choreo.mend_flow(ns, 0.9, keep_times=[0.5])
    if shown(ns) != "0.5rd 0.5bd 1.0ru 1.0bu":
        fails.append(f"flow: mend_flow tore a hook's pose (or turned a keep): {shown(ns)}")
    # bar 3 plays bar 1 again and leaves red on a down cut (7.0) before bar 4's pose, a hook's: the
    # copy's last red block goes and the pose stays as both hands cut it
    spec = [(2.0, 0, 1), (2.5, 0, 0), (3.0, 0, 1), (2.0, 1, 1), (2.5, 1, 0),
            (6.0, 0, 1), (6.5, 0, 0), (6.0, 1, 1), (6.5, 1, 0), (7.0, 1, 1),
            (8.0, 0, 1), (8.0, 1, 1), (8.5, 0, 0), (8.5, 1, 0), (9.0, 0, 1)]
    ns = [cube(t, c, d, 2 if t == 8.0 else 0) for t, c, d in spec]
    done = choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.2,
                              random.Random(1), 120.0, {3: {2.0: 7.0}}, keep_times=(8.0,), rest_s=1.2)
    after = shown([n for n in ns if n.t > 5.9])
    if done != 1 or after != "6.0rd 6.0bd 6.5ru 6.5bu 8.0rd 8.0bd 8.5ru 8.5bu 9.0rd":
        fails.append(f"flow: a bar played again before a hook's pose tore it ({done} bars): {after}")
    # red down, down again 0.3 s later (a break), up, then a hook's down cut at 0.9: turning the run from
    # 0.3 on would turn the hook up, so red's 0.3 goes; the hook starting the run: red's swing before it goes
    for spec, keep, want, what in (([(0.0, 0, 1), (0.3, 0, 1), (0.6, 0, 0), (0.9, 0, 1)], [0.9], "0.0rd 0.6ru 0.9rd",
                                    "a run turned a hook's down cut up"),
                                   ([(0.0, 0, 1), (0.3, 0, 1), (0.6, 0, 0), (0.9, 0, 1)], [], "0.0rd 0.3ru 0.6rd 0.9ru",
                                    "a run with no hook not turned"),
                                   ([(0.0, 0, 0), (0.3, 0, 1), (0.6, 0, 1), (0.6, 1, 1)], [0.6], "0.0ru 0.6rd 0.6bd",
                                    "a hook starting a run turned up")):
        ns = [cube(t, c, d) for t, c, d in spec]
        choreo.mend_flow(ns, 0.9, keep_times=keep)
        if shown(ns) != want:
            fails.append(f"flow: mend_flow: {what}: {shown(ns)} (want {want})")
    # bar 3 plays bar 1 again and leaves both hands on a down cut (7.0); bar 4 comes in on down cuts, then
    # up, then a shout's down double (9.0): the blocks after the copy are not turned (the shout would come
    # up), both hands' 8.0 go; with no shout there they turn as before
    spec = [(2.0, 0, 1), (2.5, 0, 0), (3.0, 0, 1), (2.0, 1, 1), (2.5, 1, 0), (3.0, 1, 1),
            (6.0, 0, 1), (6.5, 0, 0), (6.0, 1, 1), (6.5, 1, 0),
            (8.0, 0, 1), (8.0, 1, 1), (8.5, 0, 0), (8.5, 1, 0), (9.0, 0, 1), (9.0, 1, 1)]
    for keep, want in (((9.0,), "6.0rd 6.0bd 6.5ru 6.5bu 7.0rd 7.0bd 8.5ru 8.5bu 9.0rd 9.0bd"),
                       ((), "6.0rd 6.0bd 6.5ru 6.5bu 7.0rd 7.0bd 8.0ru 8.0bu 8.5rd 8.5bd 9.0ru 9.0bu")):
        ns = [cube(t, c, d) for t, c, d in spec]
        done = choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.2,
                                  random.Random(1), 120.0, {3: {2.0: 7.0}}, keep_times=keep, rest_s=1.2)
        after = shown([n for n in ns if n.t > 5.9])
        if done != 1 or after != want:
            fails.append(f"flow: the blocks after a bar played again {'turned a shout up' if keep else 'not turned'} "
                         f"({done} bars): {after} (want {want})")
    # red chops down every second (each a reset after a rest), blue alternates: 47.5 breaks per 100
    # swings; capped at 10, lone red blocks turn back, red's block at 5.0 (a keep) stays down
    ns = [cube(float(k), 0, 1) for k in range(20)] + [cube(k + 0.5, 1, 1 if k % 2 == 0 else 0) for k in range(20)]
    turned = choreo.limit_resets(ns, 0.8, 10.0, keep_times=[5.0])
    sws = swings(ns)
    rate = 100.0 * parity_breaks(sws) / len(sws)
    if not turned or rate > 10.0 or next(n for n in ns if n.c == 0 and n.t == 5.0).d != 1 \
            or any(n.c == 1 and n.d != (1 if int(n.t) % 2 == 0 else 0) for n in ns):
        fails.append(f"flow: limit_resets left {rate:.1f} breaks per 100 swings (cap 10), turned {turned}, or turned a keep "
                     f"or the other hand: {shown(ns)}")
    errs = FG.check_moves({"figures": {"dot_then_up": {"poses": ["....|....|.d..", "....|....|.o..", "....|....|.u.."]},
                                       "dot_then_down": {"poses": ["....|....|.d..", "....|....|.o..", "....|....|.d.."]}}})
    if len(errs) != 1 or "dot_then_up" not in errs[0] or "dot" not in errs[0] or not FG.is_note(errs[0]):
        fails.append(f"flow: a figure's cut after a dot not checked as the dot's swing: {errs}")
    print("flow: a dot is a swing, hooks' poses kept whole and their down cuts never turned up, Easy's resets capped, "
          "a figure's dot noted" if not fails
          else "flow: FAILED")
    return fails


def hook_attack_checks() -> list[str]:
    """Where a hook word starts (placement.word_attack) and its arc (hook_word_spans), on a made-up
    voice: an instrument's run high above the singer, outside the lines, straight on into the first
    word, is no word (the word starts after it; without the singer's range, the run counts); a hit
    with the voice silent more than VOICE_WORD_LEAD_S after it gets no arc over that silence; an
    arc is sung, not waited for (a word sung briefly, or late, after a silent wait: none; syllables
    sung softer before the word count); the singer's range is measured from the sung lines
    (vocals.Voice.top_pitch)."""
    import placement as P
    import vocals
    fails = []

    class _Ana:
        hop_s = 0.01

        def __init__(self, rms, onsets):
            self.rms, self.onsets = rms, np.asarray(onsets)

        def frame(self, t):
            return int(round(t / self.hop_s))

    class _Voice:
        def __init__(self, top):
            rms = np.zeros(600)
            for t0, t1 in ((1.0, 2.6), (3.5, 4.3)):
                rms[int(t0 / 0.01):int(t1 / 0.01)] = 1.0
            self.a = _Ana(rms, [1.0, 3.5])
            self.notes = [{"t": t0, "end": t1, "pitch": p}
                          for t0, t1, p in ((1.0, 1.3, 80.0), (1.3, 1.6, 80.0), (1.6, 1.9, 80.0), (1.9, 2.6, 60.0), (3.5, 4.3, 61.0))]
            self.top = top

        def top_pitch(self, lines):
            return self.top

    class _Song:
        pass

    def song(top):
        a = _Song()
        a.voice = _Voice(top)
        a.lyrics = [(1.85, "made up words", 3.0), (3.4, "more made up words", 5.0)]
        return a
    got = (P.word_attack(song(73.0), 1.5), P.word_attack(song(None), 1.5))
    if got[0] is None or abs(got[0] - 1.9) > 0.02 or got[1] is None or abs(got[1] - 1.5) > 0.02:
        fails.append(f"hook words: the word's start not found after an instrument's run above the singer (or the run "
                     f"skipped with no singer's range): {got}")
    spans = (P.hook_word_spans(song(73.0), [1.5]), P.hook_word_spans(song(73.0), [1.0]), P.hook_word_spans(song(73.0), [2.7]))
    if len(spans[0]) != 1 or spans[1] or spans[2]:
        fails.append(f"hook words: an arc from a hit the voice sings on from only after {P.VOICE_WORD_LEAD_S} s or more: {spans}")

    # (sung, not waited for: a hit at 1.0 s, the voice silent until its word, or singing softer
    # before it)
    def lead(word, soft=None):
        rms = np.zeros(800)
        rms[500:700] = 1.0                                  # (another line: the voice's loud level)
        rms[int(round(word[0] / 0.01)):int(round(word[1] / 0.01))] = 1.0
        notes = [{"t": word[0], "end": word[1], "pitch": 62.0}, {"t": 5.0, "end": 7.0, "pitch": 60.0}]
        rough = list(notes)
        if soft:
            rms[int(round(soft[0] / 0.01)):int(round(soft[1] / 0.01))] = 0.1
            rough.append({"t": soft[0], "end": soft[1], "pitch": 60.0})
        v = _Voice(None)
        v.a = _Ana(rms, [word[0]] + ([soft[0]] if soft else []))
        v.notes, v.rough = notes, sorted(rough, key=lambda n: n["t"])
        a = _Song()
        a.voice = v
        a.lyrics = [(0.9, "made up words", 2.5), (4.9, "more made up words", 7.1)]
        return a
    cases = {"a word sung briefly after a wait": (((1.5, 1.57),), False),
             "a short word after a wait": (((1.5, 1.8),), False),
             "a word after a long wait": (((1.5, 2.1),), False),
             "a word after a short wait": (((1.3, 1.9),), True),
             "syllables sung softer, then the word": (((1.5, 1.8), (1.0, 1.5)), True)}
    got = {k: bool(P.hook_word_spans(lead(*w), [1.0])) for k, (w, _) in cases.items()}
    if got != {k: want for k, (_, want) in cases.items()}:
        fails.append(f"hook words: an arc that waits over silence for its word, or none where the voice sings on: {got}")
    # (the range: the sung lines' clearly sung frames, their 99th percentile at least 9 semitones over
    # their median, a semitone more; too little singing: none)
    v = vocals.Voice.__new__(vocals.Voice)
    v.hop_s = 0.01
    v.midi = np.full(3000, np.nan)
    v.midi[:2000] = 60.0 + (np.arange(2000) % 5)
    top = v.top_pitch([(0.0, 20.0)])
    want = max(64.0, 62.0 + vocals.SINGER_TOP_ABOVE) + vocals.SINGER_TOP_SLACK
    if top is None or abs(top - want) > 0.01:
        fails.append(f"hook words: the singer's range not measured from the sung lines: {top} (want {want})")
    if v.top_pitch([(0.0, 5.0)]) is not None:
        fails.append("hook words: a singer's range measured from too little singing")
    print("hook words: an instrument's run before the word and silence after the hit carry no hook arc; the arc is sung"
          if not fails else "hook words: FAILED")
    return fails


def one_saber_dance_checks() -> list[str]:
    """One Saber on a dance of only down and up cuts, its arms at the far left and right: the saber
    still mixes in sideways and diagonal cuts and seldom crosses the grid from hit to hit, yet goes
    to both arms' sides."""
    import random
    from collections import Counter
    import one_saber as OS
    fails = []
    for diff, gap in (("Easy", 0.6), ("Expert", 0.25)):
        n = 160
        chosen = [{"t": 1.0 + gap * i, "pos": (1.0 + gap * i) * 2.0, "pct": 0.5} for i in range(n)]
        poses = [[(0, 0, 1, 1 if i % 2 == 0 else 0), (1, 3, 1, 1 if i % 2 == 0 else 0)] for i in range(n)]
        notes = OS.walk(chosen, [1.5] * n, poses, {}, 0, diff, random.Random(1), 120.0)
        kinds = Counter(OS.KIND[q.d] for q in notes if q.d != 8)
        jumps = sum(abs(b.x - a.x) >= 2 for a, b in zip(notes, notes[1:])) / max(1, len(notes) - 1)
        lanes = Counter(q.x for q in notes)
        if kinds["h"] < 0.1 * len(notes) or kinds["g"] < 0.1 * len(notes):
            fails.append(f"one saber: a dance of down and up cuts left {diff} with only its cuts {dict(kinds)}")
        if jumps > 0.7:
            fails.append(f"one saber: {diff} crosses the grid on {jumps:.0%} of its hits (hopping between the arms' places)")
        if min(lanes[0], lanes[3]) < 0.1 * len(notes):
            fails.append(f"one saber: {diff} no longer goes to both arms' sides {dict(lanes)}")
    print("one saber dance: every kind of cut, the arms' sides without hopping across" if not fails else "one saber dance: FAILED")
    return fails


def one_saber_blocked_rule_checks() -> list[str]:
    """One Saber levels have their own rule for blocked swings, the same in check.py, the preview and
    fix_cubes: the saber's next block right above it, 1/8 beat later, is where its swing flows on to
    (as human One Saber levels play it), while a block arriving with it, cut another way, still blocks
    it (a stack, cut the same way, is one swing: cube_rule_checks). A Standard
    level keeps the two-hand rule. The saber resets (cuts the same way twice) only after the rest the
    preview's flow rule allows."""
    import fix_cubes as FC
    import one_saber as OS
    import preview as PV
    from bsmap import Level, Note

    def cubes(stack: bool):
        out = [Note(0, 2, 1, 1, 0, t=9.6), Note(0, 3, 0, 1, 1, t=10.0),       # up, then down in the right lane
               Note(0, 3, 1, 1, 0, t=10.139), Note(0, 2, 0, 1, 1, t=10.5)]    # up right above it 1/8 beat later
        if stack:   # (a down and, right above it, a left cut arriving with it: no stack, one swing cannot cut both)
            out += [Note(0, 1, 0, 1, 1, t=12.0), Note(0, 1, 1, 1, 2, t=12.0)]
        return out

    fails = []
    for mode, stack, want in (("OneSaber", False, 0), ("OneSaber", True, 1), ("Standard", False, 1)):
        notes = cubes(stack)
        lv = Level("Expert", mode, f"Expert{mode}.generated.dat", "3.3.0", 17.0, 0.0, notes)
        marked = sum(p["kind"] == "blocked" for p in PV.find_problems(lv))
        counted = FC.problems(notes, "Expert", 17.0, mode)[2]
        if marked != want or counted != want:
            fails.append(f"blocked swings in a {mode} level{' with a stack' if stack else ''}: the preview marks {marked}, "
                         f"fix_cubes counts {counted}, not {want}")
    if any(s < PV.FLOW_RESET_S for s in OS.REPLAY_RESET_S.values()):
        fails.append(f"one saber: the saber resets after {min(OS.REPLAY_RESET_S.values())} s, sooner than the preview's "
                     f"flow rule allows ({PV.FLOW_RESET_S} s)")
    print("one saber rules: the saber's next block is no block, a block arriving with it is (Standard unchanged); "
          "resets as the preview allows" if not fails else "one saber rules: FAILED")
    return fails


def level_rule_checks(wav: Path) -> list[str]:
    """The busiest 4 s eased (placement.ease_peaks): a run of two-hand hits busier than the cap
    loses two blocks in a row of one hand at a time, the hands taking turns, so each hand's cuts
    still alternate, never a kept hit, nothing in a followed span and nothing under the cap.
    check.py's sharp turns: on Easy a hand that rested 0.85 s may cut the same way again, on Hard
    not. --into builds on the tracked beat unless the mapper's grid fits the song clearly better
    (create_song.keep_mapper_grid), and the builder judges every block's timing on check.py's grid
    whatever grid it builds on (timing.for_build). A level thinned from a harder one keeps the rules
    of a generated level (generate.tidy_notes: no quick crossover, no block hidden behind another).
    A level added to a song with a tempo map (BPMInfo.dat) plays where it was built, read by the map
    or by its own BPM events (create_song.on_tempo_map)."""
    import copy
    import audio
    import placement as P
    from bsmap import Level, Note, Song
    from generate import tidy_notes
    from metrics import swings
    fails = []

    def doubles(n, gap=0.25):
        out = []
        for i in range(n):
            t = 1.0 + gap * i
            out += [Note(2 * t, 1, 0, 0, 1 - i % 2, 0, t), Note(2 * t, 2, 0, 1, 1 - i % 2, 0, t)]
        return out

    def busiest(ns):
        ts = [s[0].t for s in swings(sorted(ns, key=lambda n: (n.t, n.c)))]
        best = lo = 0
        for hi in range(len(ts)):
            while ts[hi] - ts[lo] > P.PEAK_S:
                lo += 1
            best = max(best, hi - lo + 1)
        return best
    ns = doubles(16)                                         # 32 swings in 3.75 s; the cap allows 20
    gone = P.ease_peaks(ns, 5.0, [], [])
    hands = [[n for n in sorted(ns, key=lambda n: n.t) if n.c == c] for c in (0, 1)]
    alternate = all(p.d != q.d for h in hands for p, q in zip(h, h[1:]))
    per_hand = [sum(n.c == c for n in gone) for c in (0, 1)]
    untouched = [len(P.ease_peaks(x, 5.0, k, s)) for x, k, s in
                 ((doubles(16), [1.0 + 0.25 * i for i in range(16)], []), (doubles(16), [], [{"t0": 0.0, "t1": 9.0}]),
                  (doubles(8, 0.5), [], []))] + [len(P.ease_peaks(doubles(16), None, [], []))]
    if busiest(ns) > 20 or len(gone) != 12 or not alternate or per_hand != [6, 6] or untouched != [0, 0, 0, 0]:
        fails.append(f"busiest 4 s: not eased as promised: {busiest(ns)} swings left, {len(gone)} blocks out "
                     f"({per_hand} per hand), cuts alternate {alternate}, kept/spans/under the cap/no cap lost {untouched}")
    # sharp turns: one hand cutting down again 0.85 s after its last down cut
    song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", BPM, "song.egg", 0.0)
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    notes = []
    for i in range(20):
        t = 1.0 + 0.85 * i
        notes += [Note(t * BPM / 60, 1, 0, 0, 1, 0, t), Note((t + 0.4) * BPM / 60, 2, 0, 1, 1, 0, t + 0.4)]
    warned = {}
    for d in ("Easy", "Hard"):
        lv = Level(d, "Standard", f"{d}Standard.dat", "3.3.0", 10.0, 0.0, [copy.copy(n) for n in notes], [], [])
        song.timeline(lv)
        warned[d] = any("sharp turns" in w for w in check.check_level(song, lv, stats, None)["warnings"])
    if warned != {"Easy": False, "Hard": True}:
        fails.append(f"sharp turns: a same-way cut after a rest of 0.85 s judged wrong (warned: {warned})")
    # a mapper's grid on the beat (no better than the tracked beat), and one an eighth of a beat off
    # it: both songs are built on the tracked beat; built on a grid 20 ms late, the blocks are still
    # judged on check.py's grid
    import timing as TM
    a = audio.analyze(wav)
    beat = 60.0 / BPM
    on = np.arange(int(SECONDS / beat)) * beat
    kept = (create_song.keep_mapper_grid(on, BPM, a), create_song.keep_mapper_grid(on + beat / 8, BPM, a))
    if kept != (False, False):
        fails.append(f"--into grid: a mapper's grid no better than the tracked beat built on (on the beat, an eighth off: {kept})")
    probe = np.arange(4.0, 60.0, 0.0625)
    judged = TM.for_build(audio.analyze(wav), on + 0.02)[1].dev(probe)
    checked = TM.grid_of(TM.music_of(wav), BPM).dev(probe)
    if np.abs(judged - checked).max() > 0.012:
        fails.append(f"--into grid: the builder judges timing off check.py's grid (up to {1000 * np.abs(judged - checked).max():.0f} ms apart)")
    # thinned from a harder level: the right hand's block on the left 0.1 s after the left hand's,
    # and a blue block right behind a red one on the same spot
    thin = [Note(2.0, 1, 0, 0, 1, 0, 1.0), Note(2.2, 0, 1, 1, 1, 0, 1.1),
            Note(4.0, 1, 0, 0, 0, 0, 2.0), Note(4.2, 1, 0, 1, 0, 0, 2.1), Note(6.0, 1, 0, 0, 1, 0, 3.0)]
    before = (len(P.crossovers(thin, P.CROSS_S["Hard"])), len(P.vision_blocks(thin, P.VISION_S["Hard"])))
    after_ = tidy_notes(thin, "Hard", 12.0)
    after = (len(P.crossovers(after_, P.CROSS_S["Hard"])), len(P.vision_blocks(after_, P.VISION_S["Hard"])))
    if not all(before) or any(after) or len(after_) != 5:
        fails.append(f"thinned level: a quick crossover or a hidden block left (before {before}, after {after}, "
                     f"{len(after_)} blocks of 5)")
    # a song with a tempo map (BPMInfo.dat): new levels move onto its beat numbers and carry its
    # tempos as their own BPM events, so both readings give the times they were built on
    from bsmap import parse_beatmap
    tm = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", 120.0, "song.egg", 0.0)
    tm.regions = [(0.0, 10.0, 0.0, 20.0), (10.0, 20.0, 20.0, 35.0), (20.0, 40.0, 35.0, 75.0)]   # 120, 90, 120 BPM
    plain = [1.0, 9.5, 12.25, 19.0, 26.5]                    # seconds
    lv3 = Level("Hard", "Standard", "x.dat", "3.3.0", 12.0, 0.0, [Note(t * 2.0, 1, 0, 0, 1, 0, t) for t in plain], [], [])
    lv3.raw = {"sliders": [{"b": 2.0, "tb": 19.0, "c": 0}], "burstSliders": []}
    lv3.walls = []
    aw = audio.analyze(wav)
    got3 = create_song.on_tempo_map(create_song.level_data(lv3, "v3", np.arange(0.0, 40.0, 0.5), aw, 120.0), tm, 120.0)
    _, n3, _, _, _, _, ev = parse_beatmap(got3)
    changes = sorted(ev)
    by_events = [tm.beat_to_sec(n.b, changes) for n in n3]
    by_map = [tm.beat_to_sec(n.b) for n in n3]
    if max(abs(x - y) for x, y in zip(by_events, plain)) > 0.002 or max(abs(x - y) for x, y in zip(by_map, plain)) > 0.002             or lv3.raw["sliders"][0]["b"] != 2.0:
        fails.append(f"tempo map: new blocks not where they were built ({plain} s; by the level's events {by_events}, "
                     f"by the map {by_map})")
    got2 = create_song.on_tempo_map(create_song.level_data(lv3, "v2", np.arange(0.0, 40.0, 0.5), aw, 120.0), tm, 120.0)
    by_map2 = [tm.beat_to_sec(n.b) for n in parse_beatmap(got2)[1]]
    if max(abs(x - y) for x, y in zip(by_map2, plain)) > 0.002:
        fails.append(f"tempo map: a v2 level's blocks not where they were built ({plain} s; by the map {by_map2})")
    print("level rules: busiest 4 s eased, sharp turns after a rest, the beat grid, thinned levels tidied, the tempo map"
          if not fails else "level rules: FAILED")
    return fails


def _cube(t: float, x: int, y: int, c: int, d: int, bpm: float = 120.0):
    """A block at t seconds (its beat at `bpm`), for the rule checks below."""
    from bsmap import Note
    n = Note(t * bpm / 60.0, x, y, c, d)
    n.t = t
    return n


def _wall(t0: float, t1: float, x: int, y: int, w: int, h: int, bpm: float = 120.0):
    from bsmap import Wall
    b0, b1 = t0 * bpm / 60.0, t1 * bpm / 60.0
    wl = Wall(b0, x, y, b1 - b0, w, h, src={"b": b0, "x": x, "y": y, "d": b1 - b0, "w": w, "h": h})
    wl.t, wl.t_end = t0, t1
    return wl


def cube_rule_checks() -> list[str]:
    """The rules fix_cubes, check.py and the preview share, on made-up blocks: a block drawn twice is a
    copy (taken out of any level, a mapper's too); a stack (one hand, one moment, one swing) is not in
    its own swing's way and moves whole when hands cross; a block right behind one of its own colour on
    the spot in front of the eyes is a vision block (not one swing cutting both, nor lower down); a
    flick is followed on from the way it leaves; two hands cutting inwards are parted on Easy (a block
    turned: two rows only) and on the middle row (one up, one down); an arc's end is the block on its
    spot; ratings of One Saber levels leave out the crossover share."""
    import difficulty
    import elements as EL
    import fix_cubes as FC
    import placement as PL
    from bsmap import arc_end_spots, blocked_entry
    fails = []
    # a block drawn twice: the copy goes, in v3 and v2 files (bombs are not blocks)
    raw3 = {"version": "3.3.0", "colorNotes": [{"b": 4.0, "x": 1, "y": 0, "c": 0, "d": 1}] * 2 + [{"b": 5.0, "x": 2, "y": 0, "c": 1, "d": 1}]}
    raw2 = {"_version": "2.6.0", "_notes": [{"_time": 4.0, "_lineIndex": 1, "_lineLayer": 0, "_type": 0, "_cutDirection": 1}] * 2
            + [{"_time": 6.0, "_lineIndex": 0, "_lineLayer": 2, "_type": 3, "_cutDirection": 0}] * 2}
    (o3, n3), (o2, n2) = FC.drop_copies(raw3), FC.drop_copies(raw2)
    if n3 != 1 or len(o3["colorNotes"]) != 2 or n2 != 1 or len(o2["_notes"]) != 3 or FC.drop_copies(o3) != (None, 0):
        fails.append(f"copies: drop_copies took out {n3} (v3) and {n2} (v2), not one copy each")
    # a stack is not in its own swing's way; a block of the other hand there is
    stack = [_cube(10.0, 1, 0, 0, 1), _cube(10.0, 1, 1, 0, 1)]
    if blocked_entry(stack) or not blocked_entry([_cube(10.0, 1, 0, 0, 1), _cube(10.0, 1, 1, 1, 1)]):
        fails.append("stacks: a stack counted as blocking its own swing, or a block of the other hand above a down cut not")
    # a stack crossed with the other hand moves whole: no two blocks on one spot afterwards (moving
    # each crossed pair on its own put the red (1, 0) on the red (0, 0): a copy)
    crossed = [_cube(12.0, 0, 0, 0, 1), _cube(12.0, 1, 0, 0, 1), _cube(12.0, 0, 1, 1, 1)]
    FC._fix_doubles(crossed)
    spots = [(n.x, n.y) for n in crossed]
    if len(set(spots)) != 3 or FC._bad_doubles(crossed):
        fails.append(f"stacks: a crossed stack fixed into {spots} (two blocks on one spot, or still crossed)")
    # vision: the same colour on the spot in front of the eyes (not one swing, not lower down)
    win = PL.VISION_S["Expert"]
    if len(PL.vision_blocks([_cube(10.0, 1, 1, 0, 1), _cube(10.25, 1, 1, 0, 0)], win)) != 1 \
            or PL.vision_blocks([_cube(10.0, 1, 0, 0, 1), _cube(10.25, 1, 0, 0, 0)], win) \
            or PL.vision_blocks([_cube(10.0, 1, 1, 0, 1), _cube(10.05, 1, 1, 0, 1)], win):
        fails.append("vision: a block behind one of its own colour in front of the eyes not caught (or caught lower down, "
                     "or within one swing)")
    # a flick (up, then down-left 1/8 beat later: one swing) is followed on from the way it leaves
    flick = [_cube(10.0, 1, 0, 0, 0), _cube(10.0625, 0, 1, 0, 6), _cube(10.5, 1, 0, 0, 5)]
    if FC._flow_breaks(flick, 0.0, 99.0):
        fails.append("flicks: an up-right cut after a flick that leaves down-left counted as a flow break")
    # two hands cutting inwards: parted on Easy (one turned) and on the middle row (one up, one down)
    for diff, red, blue in (("Easy", (0, 0), (3, 0)), ("Normal", (1, 0), (2, 0)), ("Expert", (1, 1), (2, 1))):
        pair = [_cube(20.0, *red, 0, 3), _cube(20.0, *blue, 1, 2)]
        FC.part_clashes(pair, diff, 14.0)
        if FC._clashes(pair):
            fails.append(f"clashes: two inward blocks at {red} and {blue} on {diff} still swing into each other")
        if diff == "Expert" and [n.d for n in pair] != [3, 2]:
            fails.append("clashes: on the middle row the blocks were turned instead of moved apart")
    # an arc's end is the block on its spot when the moment has two of its colour
    two = [_cube(5.0, 1, 0, 0, 1), _cube(5.0, 1, 1, 0, 1)]
    if EL.cube_at(two, 10.0, 0, spot=(1, 1)) is not two[1] or \
            arc_end_spots({"version": "3.3.0", "sliders": [{"b": 10, "c": 0, "x": 1, "y": 1, "tb": 12, "tx": 2, "ty": 0}]}) \
            != [(10.0, 0, 12.0, (1, 1), (2, 0))]:
        fails.append("arcs: an arc's end not matched to the block on its spot")
    # One Saber ratings leave out the crossover share (every block blue: the left lanes are no crossing)
    m = {"sps": 2.0, "peak_sps_4s": 3.0, "hand_gap_p5_s": 0.3, "reaction_ms": 700, "njs": 14.0, "lane_cross_frac": 0.0}
    one = [difficulty.score({**m, "lane_cross_frac": f, "characteristic": "OneSaber"}) for f in (0.0, 0.45)]
    std = [difficulty.score({**m, "lane_cross_frac": f}) for f in (0.0, 0.45)]
    if abs(one[0] - one[1]) > 1e-9 or abs(std[0] - std[1]) < 1e-3:
        fails.append(f"ratings: the crossover share moves a One Saber rating ({one}) or no longer a Standard one ({std})")
    print("block rules: copies, stacks, own-colour vision, flicks, inward hands, arc ends, One Saber ratings"
          if not fails else "block rules: FAILED")
    return fails


class _HitAudio:
    """A made-up song's loudness for multihits: hard hits at `strong` (s), soft ones elsewhere."""

    def __init__(self, strong):
        self.strong = list(strong)

    def strength(self, t: float, win: float = 0.035) -> float:
        return 1.0 if any(abs(t - x) <= win for x in self.strong) else 0.3

    def percentile(self, t: float, win: float = 0.035) -> float:
        return 0.999 if self.strength(t, win) >= 1.0 else 0.5

    def loudness(self, t0: float, t1: float) -> float:
        return 0.5


def multi_hit_checks() -> list[str]:
    """Multi-note hits (multihits.py) on made-up blocks: the shapes (stack, window and tower along the
    cut; side by side across it; arrows pointing different ways), the ranking criteria's slider rules,
    the generator's stacks and windows (none on Easy, two blocks in the low rows on Normal and Hard,
    only on the hardest hits, nothing check.py counts added), chains written as sliders in v2, and
    timing judged by each swing's first block (a slider's dots trail it)."""
    import multihits as MH
    import placement as PL
    import timing as TM
    from bsmap import STACK_S, Level, blocked_entry
    fails = []
    shapes = {"stack": [_cube(1, 1, 1, 0, 1), _cube(1, 1, 0, 0, 1)], "stack ": [_cube(1, 0, 0, 0, 2), _cube(1, 1, 0, 0, 2)],
              "stack  ": [_cube(1, 1, 1, 0, 6), _cube(1, 0, 0, 0, 6)], "window": [_cube(1, 1, 2, 0, 1), _cube(1, 1, 0, 0, 1)],
              "tower": [_cube(1, 1, 0, 0, 0), _cube(1, 1, 1, 0, 0), _cube(1, 1, 2, 0, 0)],
              "across": [_cube(1, 1, 0, 0, 1), _cube(1, 2, 0, 0, 1)], "awkward": [_cube(1, 1, 1, 0, 1), _cube(1, 1, 0, 0, 6)]}
    for want, g in shapes.items():
        if MH.shape(g) != want.strip():
            fails.append(f"multi-note hits: {[(n.x, n.y, n.d) for n in g]} read as {MH.shape(g)}, not {want.strip()}")
    if not MH.clutter([_cube(1, 1, 1, 0, 1), _cube(1, 1, 0, 0, 8)]) or MH.clutter(shapes["stack"])             or MH.clutter([_cube(1, 1, 1, 0, 1), _cube(1.016, 1, 0, 0, 8)]):
        fails.append("multi-note hits: a dot beside an arrow not taken for visual clutter (or a stack, or a slider's "
                     "first dot 16 ms after its arrow, taken for it)")
    # sliders: an arrow, then dots a hair apart along one line; bends and mixed spacing break the rules
    k = 1 / 16 * 0.5                                         # (1/16 beat at 120 BPM, in seconds)

    def slider(cells, gaps=None, dirs=None):
        ts = [10.0]
        for g in gaps or [k] * (len(cells) - 1):
            ts.append(ts[-1] + g)
        return [_cube(t, x, y, 0, d) for t, (x, y), d in zip(ts, cells, dirs or [1] + [8] * (len(cells) - 1))]
    cases = {"clean": (slider([(1, 2), (1, 1), (1, 0)]), set()),
             "bend": (slider([(0, 2), (0, 1), (1, 1)]), {"a bend over 45 degrees"}),
             "spacing": (slider([(1, 2), (1, 1), (1, 0)], gaps=[k, 2 * k]), {"mixed spacing"}),
             "arrow": (slider([(1, 2), (1, 1), (1, 0)], dirs=[8, 8, 1]), {"an arrow after a dot"})}
    for name, (ns, want) in cases.items():
        runs = MH.sliders(ns, 120.0)
        got = set(MH.slider_faults(runs[0], 120.0)) if runs else {"not found"}
        if got != want:
            fails.append(f"sliders ({name}): faults {sorted(got)}, not {sorted(want)}")
    # the generator: hard hits on every eighth block of a two-minute level, each hand every other beat
    beat = 0.5
    strong, notes = [], []
    for i, b in enumerate(range(8, 248)):
        c = b % 2
        n = _cube(b * beat, 0 if c == 0 else 3, 0, c, 1 if (b // 2) % 2 == 0 else 0)
        notes.append(n)
        if i % 8 == 0:
            strong.append(n.t)
    a = _HitAudio(strong)
    beats = np.arange(0.0, 130.0, beat)
    made = {}
    for diff in ("Easy", "Normal", "Hard", "Expert", "ExpertPlus"):
        lv = Level(diff, "Standard", f"{diff}Standard.generated.dat", "3.3.0", 14.0, 0.0,
                   [_cube(n.t, n.x, n.y, n.c, n.d) for n in notes])
        before = (len(PL.vision_blocks(lv.notes, PL.VISION_S[diff])), len(PL.crossovers(lv.notes, PL.CROSS_S[diff])),
                  len(blocked_entry(lv.notes)))
        got = MH.add_multi_hits(lv, a, beats, 120.0, [], [])
        made[diff] = got
        hits = MH.groups(lv.notes)
        kinds = {MH.shape(g) for g in hits}
        after = (len(PL.vision_blocks(lv.notes, PL.VISION_S[diff])), len(PL.crossovers(lv.notes, PL.CROSS_S[diff])),
                 len(blocked_entry(lv.notes)))
        if diff == "Easy" and hits:
            fails.append(f"multi-note hits on Easy: {got}")
        if diff in ("Normal", "Hard") and (kinds - {"stack"} or any(n.y == 2 or (n.x, n.y) in MH.EYE_SPOTS for g in hits for n in g)):
            fails.append(f"multi-note hits on {diff}: {sorted(kinds)}, or a block in the top row or in front of the eyes")
        if kinds - {"stack", "window", "tower"}:
            fails.append(f"multi-note hits on {diff}: shapes {sorted(kinds)}")
        if any(min(abs(g[0].t - x) for x in strong) > 0.01 for g in hits):
            fails.append(f"multi-note hits on {diff}: one on a soft hit")
        if after != before:
            fails.append(f"multi-note hits on {diff}: vision blocks, crossovers or blocked swings {before} -> {after}")
        if sum(got.values()) > round(MH.STACKS_PER_MIN.get(diff, 0) * 2) + round(MH.WINDOWS_PER_MIN.get(diff, 0) * 2) + 1:
            fails.append(f"multi-note hits on {diff}: {got}, more than it takes a minute")
    if not made["Hard"] or not made["ExpertPlus"]:
        fails.append(f"multi-note hits: none made on Hard or Expert+ ({made})")
    # v2: a chain becomes a slider (its head, then dots a hair apart along its cut; two blocks on Hard)
    for diff, want in (("Hard", 1), ("Expert", 2)):
        head = _cube(20.0, 0, 2, 0, 1)
        lv = Level(diff, "Standard", f"{diff}Standard.generated.dat", "2.6.0", 14.0, 0.0, [head, _cube(21.0, 0, 0, 0, 0)])
        lv.raw = {"burstSliders": [{"b": head.b, "x": 0, "y": 2, "c": 0, "d": 1, "tb": head.b + 1 / 24, "tx": 0, "ty": 0,
                                    "sc": 5, "s": 1.0}]}
        n = MH.chains_as_sliders(lv, 120.0)
        dots = [m for m in lv.notes if m.d == 8]
        runs = MH.sliders(lv.notes, 120.0)
        if n != 1 or len(dots) != want or not runs or MH.slider_faults(runs[0], 120.0) \
                or [(m.x, m.y) for m in dots] != [(0, 1), (0, 0)][:want]:
            fails.append(f"v2 sliders on {diff}: {n} made, dots {[(m.x, m.y, round(m.b - head.b, 4)) for m in dots]}")
        if sorted(TM.cut_times(lv.notes)) != [20.0, 21.0]:
            fails.append(f"v2 sliders: the timing judges a slider's dots too ({TM.cut_times(lv.notes)})")
    for bpm in (200.0, 260.0):                              # (fast: the dots still further apart than one moment)
        head = _cube(20.0, 0, 2, 0, 1, bpm)
        lv = Level("Expert", "Standard", "ExpertStandard.generated.dat", "2.6.0", 18.0, 0.0, [head, _cube(21.0, 0, 0, 0, 0, bpm)])
        lv.raw = {"burstSliders": [{"b": head.b, "x": 0, "y": 2, "c": 0, "d": 1, "tb": head.b + 1 / 8, "tx": 0, "ty": 0,
                                    "sc": 5, "s": 1.0}]}
        MH.chains_as_sliders(lv, bpm)
        ts = sorted(m.t for m in lv.notes if m.c == 0 and m.t < 20.5)
        runs = MH.sliders(lv.notes, bpm)
        if len(ts) < 2 or min(y - x for x, y in zip(ts, ts[1:])) <= STACK_S or not runs                 or any(MH.clutter(g) for g in MH.groups(lv.notes)):
            fails.append(f"v2 sliders at {bpm:g} BPM: dots {[round((t - 20.0) * 1000, 1) for t in ts]} ms after the head")
    print("multi-note hits: shapes, slider rules, stacks and windows on the hard hits, chains as sliders in v2"
          if not fails else "multi-note hits: FAILED")
    return fails


def generate_wall_checks() -> list[str]:
    """generate.py keeps a human level's walls only where none covers a block or stands beside one on
    the side its swing comes from (check.py's rule)."""
    import elements as E
    import generate
    from bsmap import Level, Wall
    fails = []
    right = _cube(10.0, 1, 0, 0, 3)                        # (a right cut in lane 1: its swing comes from lane 0)
    src = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16.0, 0.0, [_cube(0.0, 3, 0, 1, 1), right, _cube(70.0, 3, 0, 1, 1)])
    beside = Wall(19.6, 0, 0, 0.8, 1, 5, 9.8, 10.2)        # (lane 0, beside the cut's start)
    apart = Wall(60.0, 0, 0, 2.0, 1, 5, 30.0, 31.0)
    src.walls = [beside, apart]
    kept = generate.choose_walls(src, [right], "Hard", {"wall_sec_per_min": 60.0})
    if beside in kept or apart not in kept or E.wall_entry_blocks([right], kept):
        fails.append(f"generate walls: kept {[(w.t, w.x) for w in kept]} (a wall beside a swing's start must go, one apart stay)")
    print("generate walls: none beside a swing's start" if not fails else "generate walls: FAILED")
    return fails


def njs_event_checks(song4=None) -> list[str]:
    """NJS events (njs_events.py) on made-up blocks: a calm passage of an Expert level gets one gentle
    dip (within the wiki's 25% of the base NJS, eased, back up after it), Normal levels and a level
    with no calm passage get none; the events are written into v4.1 files only and read back; the
    check finds a sudden change, a quick rise and a dip too deep; and check.py reports them in a v4
    song (song4), and none for a gentle dip."""
    import elements as E
    import njs_events as NE
    import timing as TM
    from bsmap import Level, half_jump_beats
    fails = []

    class Calm:
        """quiet from 40 to 60 s"""
        def loudness(self, t0: float, t1: float) -> float:
            return 0.3 if 40.0 <= (t0 + t1) / 2 < 60.0 else 1.0
    notes, t, i = [], 2.0, 0
    while t < 100.0:
        notes.append(_cube(t, 1 if i % 2 == 0 else 2, 0, i % 2, 1 if (i // 2) % 2 == 0 else 0))
        t += 1.5 if 40.0 <= t < 60.0 else 0.5
        i += 1
    times = TM.cut_times(notes)
    hj = half_jump_beats(120.0, 16.0, 0.0) * 0.5
    lv = Level("Expert", "Standard", "ExpertStandard.generated.dat", "4.1.0", 16.0, 0.0, notes)
    ev = NE.plan(lv, Calm(), 120.0, hj, times)
    rows = [(x["t"], x["p"], x["e"], x["d"]) for x in ev]
    pieces = NE.curve(rows)
    low = min((x["d"] for x in ev), default=0.0)
    if not ev or not -0.25 * 16 <= low < 0 or abs(NE.offset_at(pieces, 50.0) - low) > 1e-9             or NE.offset_at(pieces, 20.0) or NE.offset_at(pieces, 80.0):
        fails.append(f"NJS events: the calm passage's dip is {rows}")
    if NE.faults(rows, 16.0, hj, times):
        fails.append(f"NJS events: the planned dip breaks the wiki's rules: {NE.faults(rows, 16.0, hj, times)}")
    flat = type("Flat", (), {"loudness": lambda self, t0, t1: 1.0})()
    if NE.plan(Level("Normal", "Standard", "NormalStandard.generated.dat", "4.1.0", 10.0, 0.0, notes), Calm(), 120.0, hj, times)             or NE.plan(lv, flat, 120.0, hj, [n.t for n in notes if not 40.0 <= n.t < 60.0] + [41.0 + k * 0.5 for k in range(38)]):
        fails.append("NJS events: a dip on Normal, or in a level with no calm passage")
    # written into v4.1 files only, read back the same
    data = json.loads(json.dumps(E.beatmap_v4(notes, [], [], [], [], "4.1.0", NE.as_beats(ev, lambda s_: s_ * 2.0))))
    back = [(b / 2.0, p_, e_, d_) for b, p_, e_, d_ in NE.read(data)]
    if [(round(a_, 3),) + tuple(r) for a_, *r in back] != [(round(a_, 3),) + tuple(r) for a_, *r in rows]             or "njsEvents" in E.beatmap_v4(notes, [], [], [], [], "4.0.0", NE.as_beats(ev, lambda s_: s_ * 2.0)):
        fails.append("NJS events: not written into a v4.1 file and read back the same (or written into a 4.0 one)")
    # the check: a sudden change with blocks in view, a quick rise, a dip too deep
    got = " | ".join(NE.faults([(0.0, 0, -1, 0.0), (50.0, 0, -1, -6.0), (52.0, 1, -1, 0.0), (52.2, 0, 0, 0.0)], 16.0, hj,
                               [10.0, 50.3, 52.3]))
    if not all(w in got for w in ("sudden", "backwards", "more than 25%")):
        fails.append(f"NJS events: the check missed a fault: {got}")
    if song4 is not None:                           # (check.py on a v4 song with events in a level file)
        lv4 = next(x for x in song4.levels if x.difficulty == "Hard")
        f = song4.folder / lv4.filename
        before = f.read_text(encoding="utf-8")
        raw = json.loads(before)
        if not str(raw.get("version", "")).startswith("4.1"):
            fails.append(f"NJS events: the v4 song's levels are {raw.get('version')}, not 4.1")
        else:
            t_mid = song4.beat_to_sec(sorted(n.b for n in lv4.notes)[len(lv4.notes) // 2])
            for name, evs, want in (("gentle", [(0.0, 0, -1, 0.0), (t_mid - 2, 1, -1, 0.0), (t_mid, 0, 3, -1.0),
                                                (t_mid + 4, 1, -1, 0.0), (t_mid + 8, 0, 3, 0.0)], 0),
                                    ("sudden", [(0.0, 0, -1, 0.0), (t_mid, 0, -1, -5.0)], 1)):
                ev4 = [{"b": round(song4.sec_to_beat(x[0]), 4), "p": x[1], "e": x[2], "d": x[3]} for x in evs]
                jd = E._Table()
                raw["njsEvents"] = [{"b": x["b"], "i": jd.add(p=x["p"], e=x["e"], d=x["d"])} for x in ev4]
                raw["njsEventData"] = jd.rows
                f.write_text(json.dumps(raw), encoding="utf-8")
                if (check.main([str(song4.folder), "--json"]) != 0) != bool(want):
                    fails.append(f"NJS events: check.py {'missed' if want else 'reported'} the {name} NJS events")
            f.write_text(before, encoding="utf-8")
    print("NJS events: a gentle dip in a calm passage, written in v4.1 only, faults found" if not fails else "NJS events: FAILED")
    return fails


def wall_rule_checks() -> list[str]:
    """Walls, the same rule in check.py, the preview and fix_walls: a wall one row high hides only the
    blocks in its row; a crouch wall keeps the player from a middle-row block under it (fix_walls cuts it
    there); a wall gone just before a block on its swing's side still counts as beside it (fix_walls'
    window)."""
    import elements as EL
    import fix_walls
    from bsmap import Level, Song, parse_beatmap, wall_hides, wall_keeps_out
    fails = []
    low = _wall(4.0, 5.0, 1, 0, 1, 1)
    if not wall_hides(low, _cube(5.5, 1, 0, 0, 1)) or wall_hides(low, _cube(5.5, 1, 2, 0, 1)):
        fails.append("walls: a wall one row high hides a top-row block after it, or not a bottom-row one")
    duck, mid = _wall(4.0, 5.0, 0, 2, 4, 3), _wall(4.0, 5.0, 1, 0, 1, 5)
    if not wall_keeps_out(duck, _cube(4.5, 1, 1, 0, 1)) or wall_keeps_out(duck, _cube(4.5, 1, 0, 0, 1)) \
            or not wall_keeps_out(mid, _cube(4.5, 0, 0, 0, 1)) or wall_keeps_out(mid, _cube(4.5, 3, 0, 1, 1)):
        fails.append("walls: wall_keeps_out misjudges a crouch wall or a one-lane middle wall")
    if not EL.wall_entry_blocks([_cube(6.0, 2, 0, 1, 3)], [_wall(5.0, 5.85, 1, 0, 1, 1)]) \
            or abs(EL.WALL_ENTRY_PAD_S - (fix_walls.SIDE_S - fix_walls.EDGE_S)) > 1e-9:
        fails.append("walls: a wall gone 0.15 s before a block on its swing's side is not marked (fix_walls cuts it)")
    # fix_walls cuts a crouch wall around the middle-row block under it, and leaves none in the way
    song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", 120.0, "song.egg", 0.0)
    raw = {"version": "3.3.0", "colorNotes": [{"b": 9.0, "x": 1, "y": 1, "c": 0, "d": 1}],
           "obstacles": [{"b": 8.0, "x": 0, "y": 2, "d": 2.0, "w": 4, "h": 3}]}
    ver, notes, bombs, walls, _, _, _ = parse_beatmap(raw)
    lvl = Level("Expert", "Standard", "ExpertStandard.dat", ver, 16.0, 0.0, notes, bombs, walls, raw=raw)
    out, st = fix_walls.fix_level(song, lvl, False)
    after = Level("Expert", "Standard", "ExpertStandard.dat", ver, 16.0, 0.0, notes, [],
                  parse_beatmap({**raw, "obstacles": out or []})[3], raw=raw)
    song.timeline(after)
    if not st.get("walls_cut_for_reach") or any(wall_keeps_out(w, n) for w in after.walls for n in after.notes):
        fails.append(f"walls: fix_walls left a crouch wall over a middle-row block ({st})")
    print("wall rules: height, out of reach, just gone" if not fails else "wall rules: FAILED")
    return fails


def one_saber_view_checks() -> list[str]:
    """One Saber levels as the preview's camera sees them: a bottom-row block coming 0.4 s after a
    middle-row block in its lane is hidden behind it, view.clear_view moves one of them to a lane where
    both show, and one_saber.mend moves a block cut back on the spot in front of the eyes a lane over
    (towards the next block), not a row (where the first one would still hide it)."""
    import one_saber as OS
    import view as VW
    fails = []
    hj, far = VW.jump(120.0, 16.0, 0.0)
    ns = [_cube(10.0, 1, 1, 1, 1), _cube(10.4, 1, 0, 1, 0)]
    if len(VW.hidden_cubes(ns, 16.0, hj, far)) != 1:
        fails.append(f"view: a bottom-row block 0.4 s behind a middle-row one in its lane not found hidden "
                     f"({[round(VW.Sight(ns, 16.0, hj, far).share(n), 2) for n in ns]})")
    elif VW.clear_view(ns, "Expert", 16.0, hj, far) != 1 or VW.hidden_cubes(ns, 16.0, hj, far):
        fails.append("view: clear_view did not move the hidden block (or the one in front) where both show")
    eye = [_cube(10.0, 1, 1, 1, 1), _cube(10.2, 1, 1, 1, 0), _cube(10.6, 3, 0, 1, 1)]
    OS.mend(eye, "Expert")
    if (eye[1].x, eye[1].y) != (2, 1):
        fails.append(f"one saber: a block cut back on the spot in front of the eyes went to {(eye[1].x, eye[1].y)}, not a lane "
                     f"towards the next block")
    print("one saber view: hidden blocks found and moved, cut-backs moved a lane" if not fails else "one saber view: FAILED")
    return fails


def file_rule_checks(song, tmp: Path) -> list[str]:
    """What a song is told and keeps: the type of music the user sets (--music-type) is used over the
    measured one and kept with the song; lyrics written in presentation forms (Persian letters stored
    as their start/middle/end shapes, full-width Latin) are read as their letters; generated levels
    are labelled as the game names the difficulty ("Expert+ (generated)"); cover_art.py runs with
    python -I (the script's own folder off the path)."""
    import subprocess
    import unicodedata
    from bsmap import DIFF_SHOWN, GENERATED_LABEL
    fails = []
    # --music-type: over the measured type, in the report and the elements, and kept with the song
    import audio
    info: dict = {}
    create_song.build_levels(song.folder / song.song_file, ["Easy"], bpm=song.bpm, seed=1, title="Self Test",
                             artist="Self Test", a=audio.analyze(song.folder / song.song_file), info=info,
                             music_type="rock")
    if info.get("music_type") != "rock" or info.get("music_type_measured") in (None, "rock") \
            or (info.get("elements") or {}).get("family") != "rock":
        fails.append(f"music type: --music-type rock not used ({info.get('music_type')}, measured "
                     f"{info.get('music_type_measured')}, elements {(info.get('elements') or {}).get('family')})")
    keep = tmp / "music-type"
    keep.mkdir()
    create_song.save_song_music_type(keep, "rock")
    if create_song.song_music_type(keep) != "rock" or create_song.song_music_type(keep, "hiphop") != "hiphop" \
            or create_song.song_music_type(tmp / "no-such-song") is not None:
        fails.append("music type: the type set for a song is not found again (or not overridden by a new one)")
    # presentation forms read as letters (only they: a superscript two stays)
    shaped = "ﺑﺎﺮﻧ ｖｅｌａ ²"
    plain = create_song.plain_letters(shaped)
    if plain != unicodedata.normalize("NFKC", shaped[:-1]) + "²" or any("ﬀ" <= ch <= "﻾" for ch in plain):
        fails.append(f"lyrics: presentation forms not read as letters ({plain!r})")
    lrc = tmp / "shaped.lrc"
    lrc.write_text(f"[00:01.00]{shaped}\n[00:03.00]vela suni\n", encoding="utf-8")
    lyr = create_song.song_lyrics(None, str(lrc))
    if not lyr or lyr[0][1] != plain:
        fails.append(f"lyrics: an .lrc file in presentation forms read as {lyr and lyr[0]}")
    # labels as the game names the difficulties
    labels = {}
    for st in json.loads(song.info_path.read_text(encoding="utf-8")).get("_difficultyBeatmapSets", []):
        for e in st.get("_difficultyBeatmaps", []):
            labels[e["_difficulty"]] = (e.get("_customData") or {}).get("_difficultyLabel")
    want = {d: GENERATED_LABEL.format(DIFF_SHOWN[d]) for d in labels}
    if labels != want or want.get("ExpertPlus") != "Expert+ (generated)":
        fails.append(f"labels: {labels}, not {want}")
    # cover_art.py with python -I
    d_ = tmp / "cover-isolated"
    d_.mkdir()
    (d_ / "Info.dat").write_text(json.dumps({"_version": "2.1.0", "_coverImageFilename": "cover.png"}), encoding="utf-8")
    jpg = b"\xff\xd8\xff\xe0" + b"\x00" * 40
    frame = b"\x00" + b"image/jpeg\x00" + b"\x03" + b"front\x00" + jpg
    mp3 = tmp / "art-isolated.mp3"
    mp3.write_bytes(b"ID3\x03\x00\x00" + bytes([0, 0, 0, len(frame) + 10]) + b"APIC" + len(frame).to_bytes(4, "big")
                    + b"\x00\x00" + frame + b"\xff\xfb" + b"\x00" * 100)
    r = subprocess.run([sys.executable, "-I", str(SCRIPTS / "cover_art.py"), str(mp3), str(d_)], capture_output=True, text=True)
    if r.returncode != 0 or not (d_ / "cover.jpg").is_file():
        fails.append(f"cover: cover_art.py under python -I failed ({(r.stderr or r.stdout).strip()[-200:]})")
    print("songs' files: music type, presentation forms, labels, cover_art -I" if not fails else "songs' files: FAILED")
    return fails


def wiki_look_checks(song, tmp: Path) -> list[str]:
    """The mapping wiki's jump, environment and cover rules: a generated level's reaction time at most
    1200 ms and its jump distance 24-30 m (bsmap.reaction_in_range, and the self-test song's levels);
    no environment the look picks is Glass Desert (360° and 90° levels only), a look file naming it
    gets Origins, and check.py reports it (a problem in a song the plugin made, a note in a mapper's);
    covers: PNG and JPEG sizes read from their headers, check.py's notes (missing, not square, under
    256 or over 512 px), cover_art.fit_cover (with Pillow square and 256-512 px, without it the art as
    it is) and upgrade_song.py --cover, put back byte for byte by --undo."""
    import contextlib
    import io
    import cover_art as CA
    import look as LK
    import upgrade_song as U
    from bsmap import JUMP_DISTANCE_M, REACTION_MAX_MS, jump_distance, reaction_in_range, reaction_time_ms
    fails = []
    lo, hi = JUMP_DISTANCE_M
    # the jump: any note speed from 10 and any reaction time asked for comes out in range, one in range as it is
    for njs in (10, 11, 12, 14, 16, 17, 18, 20, 22):
        for want in (400, 600, 700, 900, 1250, 1333, 1600):
            got = reaction_in_range(njs, want)
            jd = 2 * njs * got / 1000
            if got > REACTION_MAX_MS + 1e-6 or not lo - 1e-6 <= jd <= hi + 1e-6:
                fails.append(f"jump: NJS {njs}, {want} ms asked for: {got:.0f} ms, JD {jd:.1f} m")
            elif want <= REACTION_MAX_MS and lo <= 2 * njs * want / 1000 <= hi and abs(got - want) > 1e-9:
                fails.append(f"jump: NJS {njs}, {want} ms is in range but became {got:.0f} ms")
    if abs(2 * 8 * reaction_in_range(8, 1333) / 1000 - lo) > 1e-6:
        fails.append("jump: under note speed 10 the jump distance does not come first")
    for lv in song.levels:
        rt, jd = reaction_time_ms(song.bpm, lv.njs, lv.offset), jump_distance(song.bpm, lv.njs, lv.offset)
        if rt > REACTION_MAX_MS + 2 or not lo - 0.1 <= jd <= hi + 0.1:
            fails.append(f"jump: {lv.characteristic} {lv.difficulty}: {rt:.0f} ms at NJS {lv.njs:g}, JD {jd:.1f} m")
    # the environment: never Glass Desert from the mood tables or a look file
    for table in (LK._ENV_BY_MOOD, LK._OLDER_BY_MOOD):
        bad = sorted({e for envs in table.values() for e in envs if e in LK.ROTATING_ONLY})
        if bad:
            fails.append(f"look: the mood tables pick {bad}, for 360° and 90° levels only")
    lf = tmp / "glass-look.json"
    lf.write_text(json.dumps({"environment": "Glass Desert"}), encoding="utf-8")
    if LK.load_look(None, str(lf))["environment"] != "OriginsEnvironment":
        fails.append("look: a look file naming Glass Desert is not played in Origins")
    g = _copy_song(song, tmp, "glass-desert")
    info = json.loads((g / "Info.dat").read_text(encoding="utf-8"))
    info["_environmentName"] = "GlassDesertEnvironment"
    if info.get("_environmentNames"):
        info["_environmentNames"] = ["GlassDesertEnvironment"] * len(info["_environmentNames"])
    (g / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = check.main([str(g), "--json", "--levels", "Easy"])
    t_ = buf.getvalue()
    if rc != 1 or not any("Glass Desert" in p_ for p_ in json.loads(t_[t_.index("{"):])["info_problems"]):
        fails.append(f"check.py: Glass Desert on the generated song's Standard levels is no problem (exit {rc})")
    gs = load_song(g)
    for lv in gs.levels:                                    # (as a mapper's song: their choice, a note)
        lv.filename = lv.filename.replace(".generated.dat", ".dat")
    probs, notes = check.look_findings(gs)
    if any("Glass Desert" in p_ for p_ in probs) or not any("Glass Desert" in n_ for n_ in notes):
        fails.append("check.py: Glass Desert in a mapper's song is not a note")
    # covers: sizes from the headers, check.py's notes

    def png(w, h):
        return (b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + w.to_bytes(4, "big") + h.to_bytes(4, "big")
                + b"\x08\x02\x00\x00\x00" + b"\x00" * 4)

    def jpg(w, h):
        app0 = b"\xff\xe0" + (16).to_bytes(2, "big") + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        sof = (b"\xff\xc0" + (17).to_bytes(2, "big") + b"\x08" + h.to_bytes(2, "big") + w.to_bytes(2, "big")
               + b"\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01")
        return b"\xff\xd8" + app0 + sof + b"\xff\xd9"
    if CA.image_size(png(600, 594)) != (600, 594) or CA.image_size(jpg(1280, 720)) != (1280, 720) \
            or CA.image_size(b"GIF89a" + b"\x00" * 20) is not None:
        fails.append("cover: sizes not read from PNG and JPEG headers")
    if [n_ for n_ in check.look_findings(load_song(song.folder))[1] if "cover" in n_]:
        fails.append("cover: the generated song's own cover gets a note")
    for data, want in ((png(600, 600), "larger than 512"), (jpg(300, 200), "not square"),
                       (png(128, 128), "smaller than 256"), (png(400, 400), None)):
        (g / "cover-test.bin").write_bytes(data)
        gs.info["_coverImageFilename"] = "cover-test.bin"
        got = [n_ for n_ in check.look_findings(gs)[1] if "cover" in n_]
        if (want is None and got) or (want is not None and not any(want in n_ for n_ in got)):
            fails.append(f"cover: check.py's note on a {CA.image_size(data)} cover: {got}")
    gs.info["_coverImageFilename"] = "no-such-cover.png"
    if not any("missing" in n_ for n_ in check.look_findings(gs)[1]):
        fails.append("cover: a missing cover gets no note")
    # fit_cover: without Pillow the picture as it is; with it square and 256-512 px
    try:
        from PIL import Image
    except ImportError:
        Image = None
    saved = sys.modules.get("PIL", False)
    sys.modules["PIL"] = None                               # (as on a computer without Pillow)
    try:
        if CA.fit_cover(png(600, 600), ".png") != (png(600, 600), ".png"):
            fails.append("cover: without Pillow fit_cover changed the picture")
    finally:
        if saved is False:
            del sys.modules["PIL"]
        else:
            sys.modules["PIL"] = saved

    def pic(w, h, fmt):
        b_ = io.BytesIO()
        Image.new("RGB", (w, h), (200, 40, 90)).save(b_, fmt)
        return b_.getvalue()
    if Image is not None:
        for (w, h), fmt, ext, side in (((1000, 1000), "PNG", ".png", 512), ((600, 400), "JPEG", ".jpg", 400),
                                       ((100, 60), "JPEG", ".jpg", 256)):
            out_, e_ = CA.fit_cover(pic(w, h, fmt), ext)
            if CA.image_size(out_) != (side, side) or e_ != ext:
                fails.append(f"cover: fit_cover made a {w}×{h} {fmt} {CA.image_size(out_)} {e_}")
        fit = pic(400, 400, "PNG")
        if CA.fit_cover(fit, ".png")[0] != fit:
            fails.append("cover: fit_cover changed a cover that fits")
    # upgrade_song.py --cover, and --undo
    u = _copy_song(song, tmp, "cover-upgrade")
    cn = json.loads((u / "Info.dat").read_text(encoding="utf-8")).get("_coverImageFilename") or "cover.png"
    big = pic(600, 600, "PNG") if Image is not None else png(600, 600)
    (u / cn).write_bytes(big)
    files0 = {p_.name: p_.read_bytes() for p_ in u.iterdir() if p_.is_file()}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        U.main([str(u), "--cover"])
    rep = json.loads(buf.getvalue().strip().splitlines()[-1])
    now = (u / cn).read_bytes()
    if (Image is not None and CA.image_size(now) != (512, 512)) \
            or (Image is None and (now != big or "Pillow" not in str(rep.get("cover")))):
        fails.append(f"upgrade --cover: the cover is {CA.image_size(now)} ({rep.get('cover')})")
    with contextlib.redirect_stdout(io.StringIO()):
        U.main([str(u), "--undo"])
    if {p_.name: p_.read_bytes() for p_ in u.iterdir() if p_.is_file()} != files0:
        fails.append("upgrade --cover: --undo did not put the song back byte for byte")
    print("the wiki's jump, environment and cover: reaction time, jump distance, Glass Desert, cover sizes, "
          + ("fit_cover with Pillow, " if Image is not None else "fit_cover without Pillow, ") + "upgrade --cover and --undo"
          if not fails else "the wiki's jump, environment and cover: FAILED")
    return fails


def fix_cubes_more_checks(tmp: Path) -> list[str]:
    """fix_cubes.py on made-up levels: a bomb on an arc's path goes (the arc and its blocks stay); a
    block drawn twice loses its copy in a mapper's level too (--undo puts it back), and check.py
    reports it."""
    import contextlib
    import io
    import elements as EL
    import fix_cubes as FC
    from bsmap import Level, parse_beatmap
    fails = []
    # an arc from a down cut to an up cut, and a bomb on its curve
    arc = {"b": 20.0, "c": 0, "x": 1, "y": 0, "d": 1, "mu": 1.0, "tb": 24.0, "tx": 1, "ty": 0, "tc": 0, "tmu": 1.0, "m": 0}
    path = [EL.arc_path(arc, 60.0)]
    on = next(((x, y) for y in range(3) for x in range(4) if EL.on_arc_path(path, 22.0, x, y, near=0.9, pad_s=0.1)), None)
    if on is None:
        fails.append("arc bombs: no cell found on the made-up arc's path")
    else:
        raw = {"version": "3.3.0", "colorNotes": [{"b": 20.0, "x": 1, "y": 0, "c": 0, "d": 1}, {"b": 24.0, "x": 1, "y": 0, "c": 0, "d": 0},
                                                  {"b": 20.0, "x": 2, "y": 0, "c": 1, "d": 1}, {"b": 24.0, "x": 2, "y": 0, "c": 1, "d": 0}],
               "bombNotes": [{"b": 22.0, "x": on[0], "y": on[1]}], "obstacles": [], "sliders": [arc], "burstSliders": []}
        ver, notes, bombs, walls, arcs, chains, _ = parse_beatmap(raw)
        for n in notes + bombs:
            n.t = n.b * 0.5
        lvl = Level("Hard", "Standard", "HardStandard.generated.dat", ver, 12.0, 0.0, notes, bombs, walls, arcs, chains, raw)
        data, st = FC.fix_level(lvl)
        if data is None or data["bombNotes"] or len(data["sliders"]) != 1 or len(data["colorNotes"]) != 4:
            fails.append(f"arc bombs: the bomb on the arc's path not taken out alone ({st})")
    # a copy in a mapper's level: fix_cubes takes it out (and --undo puts it back); check.py reports it
    f = tmp / "copies" / "Self Test - Copies"
    f.mkdir(parents=True)
    info = {"_version": "2.1.0", "_songName": "Copies", "_beatsPerMinute": 120.0, "_songFilename": "song.egg",
            "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": [
                {"_difficulty": "Normal", "_difficultyRank": 3, "_beatmapFilename": "NormalStandard.dat",
                 "_noteJumpMovementSpeed": 10.0, "_noteJumpStartBeatOffset": 0.0}]}]}
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    lv_raw = {"version": "3.3.0", "colorNotes": [{"b": 2.0, "x": 1, "y": 0, "c": 0, "d": 1}] * 2 + [{"b": 3.0, "x": 2, "y": 0, "c": 1, "d": 1}],
              "bombNotes": [], "obstacles": [], "sliders": [], "burstSliders": []}
    (f / "NormalStandard.dat").write_text(json.dumps(lv_raw), encoding="utf-8")
    before = (f / "NormalStandard.dat").read_bytes()
    s0 = load_song(f)
    probs = check.check_level(s0, s0.levels[0], json.loads(check.STATS_PATH.read_text(encoding="utf-8")), None)["problems"]
    if not any("drawn twice" in p for p in probs):
        fails.append(f"copies: check.py does not report a block drawn twice ({probs})")
    with contextlib.redirect_stdout(io.StringIO()):
        FC.main([str(f)])
    now = json.loads((f / "NormalStandard.dat").read_text(encoding="utf-8"))
    if len(now["colorNotes"]) != 2:
        fails.append(f"copies: fix_cubes left {len(now['colorNotes'])} blocks in a mapper's level with a copy (2 expected)")
    with contextlib.redirect_stdout(io.StringIO()):
        FC.main([str(f), "--undo"])
    if (f / "NormalStandard.dat").read_bytes() != before:
        fails.append("copies: fix_cubes --undo did not put the mapper's level back")
    print("fix_cubes: bombs on arcs, copies in a mapper's level" if not fails else "fix_cubes: FAILED")
    return fails


def torn_pose_fix_checks() -> list[str]:
    """fix_cubes.py pass 11 on a made-up Hard level (120 BPM): red cuts down and up on every beat; blue
    cuts with it, rests 2.5 s and comes back on the other swing, so its next six blocks are cut opposite
    to red's, two of them in a top-row pose both hands cut, and an arc joins two of them. Blue's six
    blocks turn over (none sat out, red's flow kept), the arc turns with them, no pose is cut opposite
    ways and no rule breaks; with no block sat out allowed it turns them the same; a level with no torn
    pose is left as it is."""
    import fix_cubes as FC
    from bsmap import Level, parse_beatmap
    fails = []
    red = [{"b": float(b), "x": 1, "y": 2 if b in (10, 12) else 0, "c": 0, "d": 1 if b % 2 == 0 else 0} for b in range(2, 18)]
    blue = [{"b": float(b), "x": 2, "y": 0, "c": 1, "d": 1 if b % 2 == 0 else 0} for b in range(2, 6)]
    blue += [{"b": float(b), "x": 2, "y": 2 if b in (10, 12) else 0, "c": 1, "d": 0 if b % 2 == 0 else 1} for b in range(10, 16)]
    arc = {"b": 12.0, "c": 1, "x": 2, "y": 2, "d": 0, "mu": 1.0, "tb": 13.0, "tx": 2, "ty": 0, "tc": 1, "tmu": 1.0, "m": 0}

    def level(cubes, arcs):
        raw = {"version": "3.3.0", "colorNotes": cubes, "bombNotes": [], "obstacles": [], "sliders": arcs, "burstSliders": []}
        ver, notes, bombs, walls, n_arcs, n_chains, _ = parse_beatmap(json.loads(json.dumps(raw)))
        for n in notes:
            n.t = n.b * 0.5
        return Level("Hard", "Standard", "HardStandard.generated.dat", ver, 13.0, 0.0, notes, bombs, walls, n_arcs, n_chains, raw)

    for torn in ("full", "turn"):
        data, st = FC.fix_level(level(red + blue, [arc]), torn=torn)
        if data is None:
            fails.append(f"torn poses ({torn}): fix_cubes changed nothing ({st})")
            continue
        cut = {(o["b"], o["c"]): o.get("d", 0) for o in data["colorNotes"]}
        wrong = [b for b in range(10, 16) if cut.get((float(b), 1)) != cut.get((float(b), 0))]
        if st.get("before", {}).get("torn_poses") != 2 or st.get("after", {}).get("torn_poses") != 0 or wrong \
                or st.get("torn_turned") != 6 or st.get("torn_sat_out") or len(data["colorNotes"]) != len(red) + len(blue):
            fails.append(f"torn poses ({torn}): blue's blocks after its rest not turned over to cut with red (beats {wrong}; {st})")
        if any(v for k, v in st.get("after", {}).items()):
            fails.append(f"torn poses ({torn}): a rule broken after the repair ({st['after']})")
        s = data["sliders"][0] if data.get("sliders") else {}
        if (s.get("d"), s.get("tc")) != (1, 0):
            fails.append(f"torn poses ({torn}): the arc between two blocks turned over did not turn with them ({s})")
    data, st = FC.fix_level(level(red + blue[:4], []))
    if data is not None:
        fails.append(f"torn poses: a level with no torn pose was changed ({st})")
    print("torn poses: a hand come back on the other swing turned back, its arc with it" if not fails else "torn poses: FAILED")
    return fails


def one_saber_ladder_checks(song, tmp: Path) -> list[str]:
    """One Saber levels' own ladder: built calmer below a level of the song's own that is too close;
    a calmer pace builds a calmer level (the density floor does not undo it); check.py notes two One
    Saber levels at the same level, ladder.py makes the generated one again between the ones that
    stay, and --undo puts it back."""
    import contextlib
    import io
    import shutil
    import audio
    import difficulty
    import ladder
    from metrics import level_metrics
    fails = []
    a, bpm, beats, gsong, _ = create_song.build_levels(song.folder / song.song_file, ["Easy"], bpm=song.bpm, seed=1,
                                                       title="Self Test", artist="Self Test",
                                                       a=audio.analyze(song.folder / song.song_file), info={})
    rate = lambda lv: difficulty.score(level_metrics(gsong, lv)) or 0.0  # noqa: E731
    sps = lambda lv: level_metrics(gsong, lv).get("sps", 0.0)  # noqa: E731
    base = create_song.build_one_saber_levels(a, beats, bpm, ["Easy"], seed=1)["Easy"]
    calm = create_song.build_one_saber_levels(a, beats, bpm, ["Easy"], seed=1, pace=-1.0)["Easy"]
    if sps(calm) >= sps(base):
        fails.append(f"one saber: --pace -1 built an Easy as busy as without it ({sps(calm):.2f} vs {sps(base):.2f} swings/s)")
    info: dict = {}
    even = create_song.build_one_saber_levels(a, beats, bpm, ["Easy"], seed=1, info=info, fixed={"Normal": rate(base) + 0.1})["Easy"]
    if "Easy" not in (info.get("one_saber") or {}).get("ladder_evened", {}) or rate(even) >= rate(base):
        fails.append(f"one saber: an Easy 0.1 below the song's own One Saber Normal was not built calmer "
                     f"({rate(base):.2f} -> {rate(even):.2f}, {(info.get('one_saber') or {}).get('ladder_evened')})")
    # a song whose One Saber Expert is a copy of its One Saber Normal
    f = tmp / "one-saber-ladder" / song.folder.name
    shutil.copytree(song.folder, f, ignore=shutil.ignore_patterns(".bsmapper"))
    with contextlib.redirect_stdout(io.StringIO()):
        create_song.main(["--into", str(f), "--one-saber", "--difficulties", "Normal,Expert"])
    one = {lv.difficulty: lv for lv in load_song(f).levels if lv.characteristic == "OneSaber"}
    shutil.copy2(f / one["Normal"].filename, f / one["Expert"].filename)
    # (its note speed and offset too: a whole copy, rated the same whatever the model makes of them)
    info_ = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    for st_ in info_["_difficultyBeatmapSets"]:
        if st_["_beatmapCharacteristicName"] == "OneSaber":
            by_ = {e_["_difficulty"]: e_ for e_ in st_["_difficultyBeatmaps"]}
            for k_ in ("_noteJumpMovementSpeed", "_noteJumpStartBeatOffset"):
                by_["Expert"][k_] = by_["Normal"][k_]
    (f / "Info.dat").write_text(json.dumps(info_), encoding="utf-8")
    before = {x.name: x.read_bytes() for x in f.iterdir() if x.is_file()}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        check.main([str(f), "--no-audio", "--json"])
    txt = out.getvalue()
    notes_ = json.loads(txt[txt.index("{"):]).get("ladder_notes", [])
    if not any(n.startswith("One Saber Normal") for n in notes_):
        fails.append(f"one saber: check.py has no ladder note for two One Saber levels alike ({notes_})")
    p = ladder.plan(load_song(f))
    if (p.get("one_saber") or {}).get("remake") != ["Expert"]:
        fails.append(f"one saber: ladder.py would make again {(p.get('one_saber') or {}).get('remake')}, not the Expert")
    else:
        # (the Standard levels left as they are: this case is about the One Saber ladder)
        with contextlib.redirect_stdout(io.StringIO()):
            r = ladder.apply(f, {**p, "remake": [], "set_aside": [], "displaced": [], "relabel": {}})
        now = r.get("one_saber_now", {})
        if now.get("Expert", 0) - now.get("Normal", 9) < ladder.MIN_STEP or any(r.get("one_saber_problems", {}).values()):
            fails.append(f"one saber: after ladder.py --apply {now} (problems {r.get('one_saber_problems')})")
        ladder.undo(f)
        if {x.name: x.read_bytes() for x in f.iterdir() if x.is_file()} != before:
            fails.append("one saber: ladder.py --undo did not put the song back")
    print("one saber ladder: " + (f"calmer Easy {rate(even):.2f} under a Normal at {rate(base) + 0.1:.2f}, made again "
                                  f"{p.get('one_saber', {}).get('remake')}" if not fails else "FAILED"))
    return fails


GAME_V3 = "1.29.1_4575554838"     # (a game version that reads v3 level files but no Info.dat v4)


def _fake_game(folder: Path, version: str) -> Path:
    """A made-up Beat Saber folder: its version file and an empty CustomLevels."""
    (folder / "Beat Saber_Data" / "CustomLevels").mkdir(parents=True, exist_ok=True)
    (folder / "BeatSaberVersion.txt").write_text(version, encoding="utf-8")
    return folder


def pin_game(folder):
    """Every script finds `folder` as the installed game (None: no game at all), and no game running.
    Returns what was there before (unpin_game puts it back). main() pins a game that reads v3, so the
    self-test's songs are the same files on any computer (CI has no game); the v2 and v4 builds ask
    for their format."""
    import game as G
    before = (G.find_game, G.running)
    real = getattr(G, "_selftest_real_find", G.find_game)
    G._selftest_real_find = real
    G.find_game = lambda near=None, given=None: real(near, given) if given else folder
    G.running = lambda: False
    return before


def unpin_game(before) -> None:
    import game as G
    G.find_game, G.running = before


def _crossed(notes) -> tuple[list, int]:
    """(the two-hand hits with red right of blue, as (red, blue); how many two-hand hits there are)."""
    by: dict = {}
    for n in notes:
        by.setdefault(round(n.b, 3), []).append(n)
    pairs = [sorted(g, key=lambda o: o.c) for g in by.values() if len(g) == 2 and {o.c for o in g} == {0, 1}]
    return [p for p in pairs if p[0].x > p[1].x], len(pairs)


def format_checks(wav: Path, tmp: Path) -> list[str]:
    """game.py and the format a new song is written in: the newest each game version reads (Info.dat
    v4 and level files 4.1.0 from 1.40, both 4.0.0 from 1.34.5, v3 from 1.20, else v2); the version
    read from a made-up game folder, and that folder found from a song folder in its CustomLevels; a
    new song there written for its Beat Saber 1.47 in v4, with its length in Info.dat (the song list
    shows it) and "[Custom]" after its subtitle when asked; with no game found, nothing written,
    FORMAT UNKNOWN and exit code 3 (the agent asks the user which format), and a format given needs
    no game."""
    import contextlib
    import io
    import game as G
    fails = []
    want = {(1, 47, 0): ("v4", "4.0.1", "4.1.0"), (1, 40, 0): ("v4", "4.0.1", "4.1.0"),
            (1, 39, 1): ("v4", "4.0.0", "4.0.0"), (1, 34, 5): ("v4", "4.0.0", "4.0.0"),
            (1, 34, 4): ("v3", "2.0.0", "3.3.0"), (1, 20, 0): ("v3", "2.0.0", "3.3.0"),
            (1, 19, 1): ("v2", "2.0.0", "2.0.0")}
    for v, w in want.items():
        got = G.newest_format(v)
        if (got["format"], got["info_version"], got["level_version"]) != w:
            fails.append(f"format: Beat Saber {'.'.join(map(str, v))} should get {w}, not {got}")
    game = _fake_game(tmp / "fmt" / "Beat Saber", "1.47.0_38915")
    levels_dir = game / "Beat Saber_Data" / "CustomLevels"
    real = G._selftest_real_find
    if G.read_version(game) != (1, 47, 0) or real(levels_dir / "Some Song", None) != game:
        fails.append("format: the made-up game's version, or the game from a song folder in it, not found")
    before = pin_game(None)
    try:
        G.find_game = real                          # (found from --out: the made-up game, on any computer)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            create_song.main([str(wav), "--out", str(levels_dir), "--seed", "1", "--difficulties", "Normal", "--mark-custom"])
        txt = buf.getvalue()
        rep = json.loads(txt[txt.find("{"):])
        f = next(p for p in levels_dir.iterdir() if p.is_dir())
        s = load_song(f)
        info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
        egg = sf.info(str(f / s.song_file))
        if rep.get("format") != "v4" or "1.47.0" not in str(rep.get("format_why")) or s.info_version != "4.0.1" \
                or any(lv.version != "4.1.0" for lv in s.levels):
            fails.append(f"format: a song for Beat Saber 1.47 not written in v4 4.0.1/4.1.0 ({rep.get('format')}, "
                         f"{rep.get('format_why')}, {s.info_version}, {sorted({lv.version for lv in s.levels})})")
        if abs(float(info.get("audio", {}).get("songDuration", 0)) - egg.frames / egg.samplerate) > 0.05:
            fails.append(f"format: the v4 Info.dat's length {info.get('audio', {}).get('songDuration')} is not the song's")
        if not str(info.get("song", {}).get("subTitle", "")).endswith("[Custom]"):
            fails.append(f"format: --mark-custom left the subtitle {info.get('song', {}).get('subTitle')!r}")
        # no game anywhere: nothing is made, the agent is told to ask
        G.find_game = lambda near=None, given=None: None
        empty = tmp / "fmt-none"
        empty.mkdir()
        err, code = io.StringIO(), None
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                create_song.main([str(wav), "--out", str(empty), "--seed", "1", "--difficulties", "Normal"])
        except SystemExit as e:
            code = e.code
        if code != G.ASK_EXIT or "FORMAT UNKNOWN" not in err.getvalue() or any(empty.iterdir()):
            fails.append(f"format: with no game found it did not stop to ask (exit {code}, {err.getvalue()[:80]!r})")
        with contextlib.redirect_stdout(io.StringIO()):
            create_song.main([str(wav), "--out", str(empty), "--seed", "1", "--difficulties", "Normal", "--format", "v3"])
        if not any(empty.iterdir()):
            fails.append("format: with no game found, --format v3 made nothing")
    finally:
        unpin_game(before)
    print("format: the newest each game reads, v4 with its length for 1.47, asked when no game is found"
          if not fails else "format: FAILED")
    return fails


def loudness_checks() -> list[str]:
    """loudness.py: BS.1770 loudness as the standard's own test signal reads (1 kHz at -23 dBFS in both
    channels: -23.0 LUFS); a quiet song brought to the game's level (TARGET_LUFS), its quiet and loud
    parts keeping their difference and its true peak under the ceiling; one already there left as it
    is; and one whose peaks would need more than MAX_LIMIT_DB of limiting left that much quieter."""
    import loudness as LD
    fails = []
    sr = 48000
    t = np.arange(20 * sr) / sr
    sine = (10 ** (-23 / 20) * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    got = LD.integrated(np.stack([sine, sine], axis=1), sr)
    if abs(got + 23.0) > 0.1:
        fails.append(f"loudness: the 1 kHz test tone at -23 dBFS reads {got:.2f} LUFS, not -23.0")
    rng = np.random.default_rng(7)
    y = (rng.standard_normal((30 * sr, 2)) * 0.02).astype(np.float32)
    y[:15 * sr] *= np.float32(10 ** (-10 / 20))                      # (a part 10 dB quieter)

    def gap(x) -> float:
        return 10 * np.log10(np.mean(x[15 * sr:] ** 2) / np.mean(x[:15 * sr] ** 2))
    out, info = LD.to_game_level(y, sr)
    after = LD.integrated(out, sr)
    if abs(after - LD.TARGET_LUFS) > 0.3 or abs(gap(out) - gap(y)) > 0.5 or LD.true_peak_db(out) > LD.CEILING_DBTP + 0.1:
        fails.append(f"loudness: a quiet song came out at {after:.2f} LUFS, its parts {gap(y):.1f} -> {gap(out):.1f} dB "
                     f"apart, true peak {LD.true_peak_db(out):.2f} dB ({info})")
    _, again = LD.to_game_level(out, sr)
    if "left" not in again:
        fails.append(f"loudness: a song at the game's level was changed again ({again})")
    spiky = (rng.standard_normal((30 * sr, 2)) * 0.005).astype(np.float32)
    spiky[::sr] = 0.9                                               # (a click a second, far over the bed)
    out2, info2 = LD.to_game_level(spiky, sr)
    if "quieter_by_db" not in info2 or LD.true_peak_db(out2) > LD.CEILING_DBTP + 0.1 \
            or info2.get("limited_db", 0) > LD.MAX_LIMIT_DB + 0.1:
        fails.append(f"loudness: a song too peaky to reach the level was not left quieter within the limiter's reach ({info2})")
    print("loudness: BS.1770 as the test tone reads, the game's level, quiet parts kept, limits kept" if not fails
          else "loudness: FAILED")
    return fails


def upgrade_checks(song, tmp: Path) -> list[str]:
    """upgrade_song.py on a copy of the song (v3), its audio made 8 dB quieter: for a game that shows no
    length for custom songs (the self-test's 1.29) --length leaves the song as it is; for 1.47 its
    Info.dat becomes v4 with its length and the levels read the same, --mark-custom puts "[Custom]"
    after its subtitle (once), --loudness brings its audio to the game's level, check.py finding no new
    problem (the sounds it heard come along with the louder file), and --undo puts back each
    run in turn, the song's files byte for byte."""
    import contextlib
    import io
    import loudness as LD
    import upgrade_song as U
    fails = []
    f = _copy_song(song, tmp, "upgrade")
    egg = f / song.song_file
    y, sr = sf.read(str(egg), dtype="float32", always_2d=True)
    quiet = y * np.float32(10 ** (-8 / 20))
    egg.unlink()
    create_song.encode_ogg(quiet, sr, egg)
    files0 = {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()}

    def cubes(s):
        return {lv.difficulty: sorted((round(n.t, 3), n.x, n.y, n.c, n.d) for n in lv.notes) for lv in s.levels}
    base = cubes(load_song(f))

    def run(*args) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            U.main([str(f), *args])

    def problems() -> dict:
        """check.py's problems by level and kind, with how many blocks each has"""
        import re
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            check.main([str(f), "--json"])
        t_ = buf.getvalue()
        out = {}
        for lv in json.loads(t_[t_.find("{"):])["levels"]:
            for p_ in lv["problems"]:
                m = re.match(r"(\d+) ([^(;]+)", p_)
                key = (lv["difficulty"], m.group(2).strip() if m else p_)
                out[key] = out.get(key, 0) + (int(m.group(1)) if m else 1)
        return out

    def no_new(now: dict) -> bool:
        return all(n <= p0.get(k, 0) for k, n in now.items())
    p0 = problems()
    run("--length")
    if {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()} != files0:
        fails.append("upgrade: --length changed a song for a game that shows no length for custom songs")
    before = pin_game(_fake_game(tmp / "upgrade-game", "1.47.0_38915"))
    try:
        run("--length")
        info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
        s2 = load_song(f)
        si = sf.info(str(egg))
        if not str(info.get("version", "")).startswith("4") \
                or abs(float(info.get("audio", {}).get("songDuration", 0)) - si.frames / si.samplerate) > 0.05:
            fails.append(f"upgrade: --length did not give the song an Info.dat v4 with its length ({info.get('version')})")
        if cubes(s2) != base:
            fails.append("upgrade: under the Info.dat v4 the levels do not read the same")
        if problems() != p0:
            fails.append("upgrade: check.py judges the song otherwise with its Info.dat v4")
        run("--mark-custom")
        run("--mark-custom")
        sub = json.loads((f / "Info.dat").read_text(encoding="utf-8")).get("song", {}).get("subTitle", "")
        if not sub.endswith("[Custom]") or sub.count("[Custom]") != 1:
            fails.append(f"upgrade: --mark-custom twice gave the subtitle {sub!r}")
        want = LD.to_game_level(quiet, sr)[1].get("lufs")
        run("--loudness")
        y2, sr2 = sf.read(str(egg), dtype="float32", always_2d=True)
        if want is None or abs(LD.integrated(y2, sr2) - want) > 0.3:
            fails.append(f"upgrade: --loudness left the audio at {LD.integrated(y2, sr2):.2f} LUFS, not {want}")
        if not no_new(problems()):
            fails.append("upgrade: check.py finds new problems after --loudness (the sounds it heard did not come along)")
        for _ in range(8):
            if U.undo(f).get("undo") == "nothing to undo":
                break
        files1 = {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()}
        if files1 != files0:
            diff_ = sorted(set(files0) ^ set(files1)) + sorted(k for k in files0 if k in files1 and files0[k] != files1[k])
            fails.append(f"upgrade: --undo did not put the song back byte for byte: {diff_}")
    finally:
        unpin_game(before)
    print("upgrade: length (game 1.47 only), [Custom], loudness, and --undo byte for byte" if not fails
          else "upgrade: FAILED")
    return fails


def upgrade_undo_checks(song, tmp: Path) -> list[str]:
    """upgrade_song.py --undo puts back only what its run changed, and only over files still as the run
    left them: after a run that left Info.dat alone (--loudness under an Info.dat v2) another tool's later
    change of Info.dat stays; a run that changed Info.dat (--mark-custom) is left as it is when Info.dat
    changed again since (the report names it), and --undo --force puts it back anyway; a run made by 1.6.3
    or older is judged by its report (a fitted cover never changed Info.dat) and by time; while an audio
    swap waits, nothing is upgraded or undone."""
    import contextlib
    import io
    import os
    import upgrade_song as U
    fails = []
    f = _copy_song(song, tmp, "upgrade-undo")
    egg = f / song.song_file
    y, sr = sf.read(str(egg), dtype="float32", always_2d=True)
    egg.unlink()
    create_song.encode_ogg(y * np.float32(10 ** (-8 / 20)), sr, egg)    # (8 dB quieter: --loudness changes it)
    ip = f / "Info.dat"

    def run(*args) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            U.main([str(f), *args])
        lines = [x for x in buf.getvalue().splitlines() if x.startswith("{")]
        return json.loads(lines[-1]) if lines else {}

    def later_change(who: str) -> bytes:
        inf = json.loads(ip.read_text(encoding="utf-8-sig"))
        inf["_songAuthorName"] = who                                    # (another tool's later change)
        ip.write_text(json.dumps(inf, indent=2), encoding="utf-8")
        return ip.read_bytes()

    def latest() -> Path:
        return sorted((f / ".bsmapper").glob(U.UPGRADE_DIR + "*"))[-1]

    audio0 = egg.read_bytes()
    run("--loudness")
    rec = json.loads((latest() / "upgrade.json").read_text(encoding="utf-8"))
    if rec.get("info_changed") is not False or sorted(rec.get("left", {})) != [egg.name]:
        fails.append(f"upgrade: a run's record of the files it left: {rec.get('info_changed')}, {sorted(rec.get('left', {}))}")
    info1 = later_change("another tool")
    u = run("--undo")
    if egg.read_bytes() != audio0 or ip.read_bytes() != info1 or not str(u.get("info", "")).startswith("unchanged"):
        fails.append(f"upgrade --undo of a run that left Info.dat alone took another tool's later change: {u}")
    run("--mark-custom")
    rd = latest()
    info2 = later_change("a third tool")
    u = run("--undo")
    if u.get("changed_since") != [ip.name] or ip.read_bytes() != info2 or not rd.is_dir():
        fails.append(f"upgrade --undo over a later change of Info.dat: {u}")
    u = run("--undo", "--force")
    if ip.read_bytes() != info1 or rd.exists():
        fails.append(f"upgrade --undo --force did not put back Info.dat as before the run: {u}")
    # a run made by 1.6.3 or older kept no record of the files it left
    run("--mark-custom")
    rd = latest()
    rec = json.loads((rd / "upgrade.json").read_text(encoding="utf-8"))
    (rd / "upgrade.json").write_text(json.dumps({k: v for k, v in rec.items() if k not in ("info_changed", "left")},
                                                indent=1, ensure_ascii=False), encoding="utf-8")
    t = (rd / "upgrade.json").stat().st_mtime
    as_left = ip.read_bytes()
    later_change("a fourth tool")
    os.utime(ip, (t + 10, t + 10))
    u = run("--undo")
    if u.get("changed_since") != [ip.name]:
        fails.append(f"upgrade --undo of an older run: a later change of Info.dat (by its time) not seen: {u}")
    ip.write_bytes(as_left)
    os.utime(ip, (t - 1, t - 1))
    u = run("--undo")
    if ip.read_bytes() != info1 or rd.exists():
        fails.append(f"upgrade --undo of an older run that changed Info.dat did not put it back: {u}")
    for report, want in (({"cover": "600×600 → 512×512"}, False), ({"subtitle": ["", "[Custom]"]}, True),
                         ({"length": "Info.dat v4: the song list shows 3:20"}, True),
                         ({"loudness": {"lufs": -6.0}}, False)):        # (the copy's Info.dat is v2)
        if U.run_changed_info({"info": ip.name, "report": {"song": f.name, **report}}, f) is not want:
            fails.append(f"upgrade: an older run's report {report} read as {'not ' if want else ''}changing Info.dat")
    # an audio swap waiting: nothing upgraded, nothing undone
    pend = f / ".bsmapper" / "audio-swap-pending"
    pend.mkdir()
    files = {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()}
    r1, u = run("--mark-custom"), run("--undo")
    pend.rmdir()
    if {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()} != files or "waiting" not in str(r1.get("skipped")) \
            or "waiting" not in str(u.get("undo")):
        fails.append(f"upgrade while an audio swap waits: {r1}, {u}")
    print("upgrade --undo: only what its run changed, only over files as it left them (else named; --force), "
          "older runs by report and time, nothing while a swap waits" if not fails else "upgrade --undo: FAILED")
    return fails


def lead_checks() -> list[str]:
    """lead.py on made-up parts: a lead instrument playing a tune where nobody sings is found (its
    phrases and held notes, the spans an arc may follow, where it plays), but not where a timed lyric
    line is sung over it (only after that line), nor when the part is too quiet against the band to
    be bold (under LEAD_SHARE); an instrumental (no singer: --instrumental) keeps it under any lyrics."""
    import types
    import lead as LD
    import vocals as V
    fails = []
    hop, dur = 0.01, 40.0
    n = int(dur / hop)
    midi = np.full(n, np.nan, dtype=np.float32)
    onsets: list = []
    k = 10.0
    while k < 30.0:                                         # (four quick notes and a held one, then a breath)
        for p in (67, 69, 71, 72):
            midi[int(k / hop):int((k + 0.3) / hop) - 2] = p
            onsets.append(k)
            k += 0.3
        midi[int(k / hop):int((k + 1.2) / hop)] = 74
        onsets.append(k)
        k += 1.7

    def part(name, level, m=None, ons=()):
        z = np.zeros(n, dtype=np.float32)
        return V.Part(name, hop, z, z, np.asarray(level, dtype=np.float32), np.asarray(ons, dtype=np.float32), midi=m)

    def song(loud, lyrics=(), instrumental=False):
        other = np.where(np.isfinite(midi), loud, 0.05)
        parts = {"drums": part("drums", np.full(n, 0.3)), "bass": part("bass", np.full(n, 0.2)),
                 "other": part("other", other, midi, onsets),
                 "vocals": part("vocals", np.full(n, 0.01), np.full(n, np.nan, dtype=np.float32))}
        return types.SimpleNamespace(parts=parts, lyrics=list(lyrics), voice=None, duration=dur, instrumental=instrumental)
    ld = LD.lead_line(song(0.5))
    if ld is None:
        return ["lead: a bold tune where nobody sings was not found"]
    spans = ld.spans(0.6)
    if not 12.0 <= ld.playing_s <= 20.5 or not ld.holds or not ld.phrases or not spans \
            or any(not 9.9 <= t0 < t1 <= 30.5 for t0, t1 in spans) or ld.on(10.0, 12.5) < 0.6 or ld.on(0.0, 9.5) > 0.0:
        fails.append(f"lead: the tune read wrong: plays {ld.playing_s:.1f} s, {len(ld.holds)} held, {len(ld.phrases)} phrases, "
                     f"spans {spans[:3]}")
    sung = LD.lead_line(song(0.5, [(9.0, "la la la", 20.0)]))
    if sung is None or any(x["t"] < 20.0 for x in sung.notes):
        fails.append("lead: a timed lyric line sung over the tune did not keep the lead out of it (or took it all)")
    if LD.lead_line(song(0.5, [(9.0, "la la la", 31.0)])) is not None:
        fails.append("lead: a tune sung over all through was taken for a lead instrument")
    if LD.lead_line(song(0.5, [(9.0, "la la la", 31.0)], instrumental=True)) is None:
        fails.append("lead: an instrumental's tune was dropped for lyrics it does not have")
    if LD.lead_line(song(0.1)) is not None:
        fails.append("lead: a part too quiet against the band to be bold was taken for a lead instrument")
    print("lead: a bold tune where nobody sings, its phrases and held notes; not under singing, not a quiet part"
          if not fails else "lead: FAILED")
    return fails


def crossed_figure_checks(wav: Path) -> list[str]:
    """A dance with crossed wrists (a moves file's pose written crossed, red right of blue) keeps its
    cross from Hard on, with both hands, in the shapes official maps cross (bsmap.arm_cross); Normal
    plays it uncrossed."""
    import contextlib
    import io
    import audio
    from bsmap import arm_cross
    fails = []
    moves = {"version": 2, "song": "Self Test - Drum Loop", "source": "made up for the self-test",
             "figures": {"crossed": {"about": "wrists crossed in front of the body, down and up",
                                     "poses": ["....|....|.Dd.", "....|.Uu.|....", "....|....|.Dd.", "....|.Uu.|...."]},
                         "open": {"about": "arms down at the sides, then up and out",
                                  "poses": ["....|....|d..D", "....|u..U|...."]}},
             "sections": [{"from": "0:00", "to": "0:35", "figures": ["crossed", "open"], "about": "first part"},
                          {"from": "0:35", "to": "1:10", "figures": ["open", "crossed"], "about": "second part"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        lv_ = create_song.build_levels(wav, ["Normal", "Hard", "Expert"], bpm=BPM, seed=1, title="Self Test",
                                       artist="Self Test", a=audio.analyze(wav), choreo=moves, info={})[4]
    got = {}
    for d, lv in sorted(lv_.items()):
        crossed, pairs = _crossed(lv.notes)
        got[d] = len(crossed)
        if d == "Normal" and crossed:
            fails.append(f"crossed wrists: Normal crossed the arms {len(crossed)} times")
        if d != "Normal" and len(crossed) < 2:
            fails.append(f"crossed wrists: {d} kept the dance's cross {len(crossed)} times ({pairs} two-hand hits)")
        if any(not arm_cross(r, b) for r, b in crossed):
            fails.append(f"crossed wrists: {d} crossed the arms in a shape official maps do not play")
    print(f"crossed wrists: the dance's cross kept from Hard on ({got})" if not fails else "crossed wrists: FAILED")
    return fails


def fade_end_checks(wav: Path, tmp: Path) -> list[str]:
    """A song that fades out (the drum track faded 60 dB over its last 22 s, through a loud part):
    placement.audible_end finds where it has faded FADE_CUT_DB under its body, and no level maps a block
    after that (no final hit inside the fade either); the track as it is stops rather than fades (its
    music ends where it stops, not seconds before)."""
    import contextlib
    import io
    import audio
    import placement as P
    fails = []
    y = drum_track()
    i0 = int((SECONDS - 24) * SR)
    x = np.clip((np.arange(len(y)) - i0) / (22 * SR), 0.0, 1.0)
    faded = (y * 10 ** (-60.0 * x / 20.0)).astype(np.float32)
    fw = tmp / "Self Test - Fade Out.wav"
    sf.write(str(fw), faded, SR)
    a = audio.analyze(fw)
    end = P.audible_end(a)
    if end is None or not SECONDS - 24 <= end <= SECONDS - 12:
        fails.append(f"fade-out: where it fades out of hearing not found ({end})")
    end0 = P.audible_end(audio.analyze(wav))
    if end0 is not None and end0 < SECONDS - 3.0:
        fails.append(f"fade-out: the track that stops was taken for one that fades out (cut at {end0:.1f} s)")
    if end is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            lv_ = create_song.build_levels(fw, ["Normal", "Expert"], bpm=BPM, seed=1, title="Self Test",
                                           artist="Self Test", a=a, info={})[4]
        for d, lv in sorted(lv_.items()):
            late = [round(n.t, 2) for n in lv.notes if n.t > end + 0.3]
            if late:
                fails.append(f"fade-out: {d} has blocks after the song faded out of hearing at {end:.1f} s: {late[:4]}")
    print(f"fade-out: no blocks after it fades out of hearing ({end and round(end, 1)} s)" if not fails
          else "fade-out: FAILED")
    return fails


def move_wall_checks() -> list[str]:
    """music_walls.move_walls on made-up blocks in the bottom row, a minute of them, a gap now and then:
    one hand a beat on one side of the track or the other, walls to lean away from with the blocks on
    their free side; both hands in the middle lanes, from Hard on walls to crouch under. No more than MOVE_RATE a minute and
    DUCK_SHARE of them crouch walls, none on a block; Easy and Normal crouch under none."""
    import audio as A
    import music_walls as MW
    from bsmap import Note, wall_covers
    fails = []
    a = A.analyze_array(drum_track(), SR)
    beats = A.track_beats(a, BPM)
    beat = 60.0 / BPM

    def cubes(middle: bool) -> list:
        """one hand a beat on one side, or both hands each beat in the middle lanes"""
        out = []
        for i, b in enumerate(np.arange(4.0 / beat, 64.0 / beat)):
            bar = int(b // 4)
            if bar % 4 == 3 and b % 4 >= 2:
                continue                                    # (a gap at the end of every fourth bar)
            hands = ((0, 1, 1 - i % 2), (1, 2, 1 - i % 2)) if middle else                 ((i % 2, (2 if bar % 2 else 0) + i % 2, 1 if (i // 2) % 2 == 0 else 0),)
            for c, x, d in hands:
                n = Note(float(b), x, 0, c, d)
                n.t = float(b) * beat
                out.append(n)
        return out
    got = {}
    for middle in (False, True):
        notes = cubes(middle)
        minutes = (notes[-1].t - notes[0].t) / 60.0
        for diff in ("Easy", "Normal", "Hard", "Expert", "ExpertPlus"):
            ws = MW.move_walls(notes, [], [], [], [], a, BPM, beats, diff, factor=1.0, seed=1)
            ducks = [w for w in ws if w.w == 4]
            hit = [w for w in ws if w.w == 2 and any(abs(n.t - w.t) <= MW.WITH_S for n in notes)]
            got[("middle " if middle else "sides ") + diff] = (len(ws) - len(ducks), len(hit), len(ducks))
            if len(ws) > MW.MOVE_RATE[diff] * minutes + 1 or (diff in ("Easy", "Normal") and ducks)                     or len(ducks) > MW.DUCK_SHARE.get(diff, 0) * len(ws) + 1:
                fails.append(f"move walls: {diff} has {len(ws)} walls, {len(ducks)} to crouch under")
            inside = [(round(n.t, 2), n.x, n.y) for w in ws for n in notes
                      if w.t - 0.02 <= n.t <= w.t_end and wall_covers(w, n.x, n.y)]
            if inside:
                fails.append(f"move walls: {diff} has blocks inside its walls: {inside[:4]}")
            # timed for the body: each wall a little after its sound (a lean LEAN_LAG, a crouch DUCK_LAG
            # after a beat or half beat), a crouch short and DUCK_GAP_S from the next, with a down cut in
            # the bottom row on its sound; Easy and Normal lean only where no block is near
            grid = sorted(set(float(x) for x in beats) | {(float(x) + float(y)) / 2 for x, y in zip(beats, beats[1:])})
            for w in ws:
                lag = MW.lag_beats(BPM, MW.DUCK_LAG if w.w == 4 else MW.LEAN_LAG) * beat
                if min(abs(w.t - lag - g) for g in grid) > 0.01:
                    fails.append(f"move walls: a {diff} wall at {w.t:.2f} s is not {lag:.3f} s after a beat")
                    break
            dt = sorted(w.t for w in ducks)
            if any(y - x < MW.DUCK_GAP_S for x, y in zip(dt, dt[1:])) or any(w.t_end - w.t > MW.DUCK_MAX_S + 1e-6 for w in ducks):
                fails.append(f"move walls: {diff} crouch walls closer than {MW.DUCK_GAP_S} s or longer than {MW.DUCK_MAX_S} s")
            for w in ducks:
                on = [n for n in notes if abs(n.t - (w.t - MW.lag_beats(BPM, MW.DUCK_LAG) * beat)) <= MW.WITH_S]
                if not on or any(n.d not in MW.DOWN_CUTS or n.y for n in on):
                    fails.append(f"move walls: a {diff} crouch wall at {w.t:.2f} s with no down cut in the bottom row on its sound")
                    break
            if diff in ("Easy", "Normal") and any(abs(n.t - w.t) <= MW.GAP_CLEAR_S for w in ws for n in notes):
                fails.append(f"move walls: a {diff} lean wall with blocks (the wiki: only where nothing is to hit)")
    if not got["sides Expert"][1] or not got["middle Expert"][2] or not got["middle ExpertPlus"][2]:
        fails.append(f"move walls: no lean with the blocks on Expert, or no crouch wall on Expert/Expert+ ({got})")
    print("move walls: leans with the blocks, crouch walls from Hard on, as many as each level takes" if not fails
          else "move walls: FAILED")
    return fails


def light_checks() -> list[str]:
    """lightshow.py lights every environment of environment-lights.json in each format, from cuts on
    every beat of the drum track played quiet, building, loud and calmer by turns: only the events the environment has for lights (never its rain,
    modes, characters or the old rotation events; a v2 file none past type 9, no white and no
    transitions), light groups only where it has them and only in v3 and v4, each on a group that has
    the colour or the axis it is given, white where the environment has white; nothing lights up
    after the fade that follows the last cut, and at the end every light is out and every turning
    light back (the last cut in a calm bar, and on several beats of a loud one); the v4 file refers to
    nothing past its tables. (The two with no lights, Multiplayer and Tutorial, get none.) look.py: a
    v2 song is played in an older environment (the song's own when that is one), the moods'
    environments are the game's."""
    import audio as A
    import lightshow as LS
    import look as LK
    from bsmap import Note
    fails = []
    y = drum_track()
    t = np.arange(len(y)) / SR
    a = A.analyze_array((y * np.array([0.15, 0.4, 1.0, 0.6])[((t - 2.0) // 12).astype(int).clip(0) % 4]).astype(np.float32), SR)
    beats = A.track_beats(a, BPM)
    beat = 60.0 / BPM
    every = []
    for i, b in enumerate(np.arange(8.0, (SECONDS - 8) / beat)):
        n = Note(float(b), 1 + i % 2, 0, i % 2, 1)
        n.t = float(b) * beat
        every.append(n)
    axis_track = {0: "rotX", 1: "rotY", 2: "rotZ"}
    bad: dict = {}
    grouped: set = set()
    for env, fmt, cut in ((e, f, c) for e in LS.environments() for f in ("v2", "v3", "v4") for c in (0, 33, 34, 35, 36)):
        sp = LS.spec(env)
        roles = {t: role for t, role, _ in sp["basic"]}
        lights = {t for t, role, _ in sp["basic"] if role == "light"}
        moving = {t for t, role, _ in sp["basic"] if role in ("ring_spin", "ring_zoom", "speed")}
        groups = {g["id"]: g for g in sp["groups"]}
        notes = every[:len(every) - cut]
        end = notes[-1].t + beat                            # (the lights fade from here)
        if True:
            show = LS.make(notes, beats, a, BPM, env, fmt)
            why = []
            if not show.basic and not show.cues and (lights or sp["groups"]):
                why.append("no lights")
            for t, typ, v, _ in show.basic:
                if typ not in lights | moving:
                    why.append(f"event type {typ} ({roles.get(typ, 'not in it')})")
                elif typ in lights and fmt == "v2" and (typ >= 10 or v not in (0, 1, 2, 3, 5, 6, 7)):
                    why.append(f"v2 light {typ} = {v}")
                elif typ in lights and t > end + 1e-3 and v != 0:
                    why.append(f"light {typ} on at {t:.2f} s, after the last cut's fade")
            if fmt == "v2" and show.cues:
                why.append("light groups in a v2 file")
            if fmt != "v2" and sp["groups"] and not any(c.kind == "color" for c in show.cues):
                why.append("no light groups")
            if fmt != "v2" and any(c.kind == "color" for c in show.cues):
                grouped.add(env)
            for c in show.cues:
                g = groups.get(c.g)
                if g is None or (c.kind == "color" and "color" not in g["tracks"]) \
                        or (c.kind == "rotation" and axis_track[c.axis] not in g["tracks"]):
                    why.append(f"a {c.kind} cue on group {c.g}")
                elif c.kind == "color" and c.t > end + 1e-3 and any(e[3] > 0 for e in c.events):
                    why.append(f"group {c.g} lit at {c.t:.2f} s, after the last cut's fade")
            white = any(v >= 9 for _, typ, v, _ in show.basic if typ in lights) \
                or any(e[2] == 2 for c in show.cues if c.kind == "color" for e in c.events)
            if white and fmt == "v2" or white and not sp["white"]:
                why.append("white it does not have")
            last_v: dict = {}
            for _, typ, v, _ in show.basic:                 # (in the order the game reads them)
                if typ in lights:
                    last_v[typ] = v
            last_c: dict = {}
            for c in sorted(show.cues, key=lambda c: c.t):
                last_c[(c.kind, c.g)] = c
            if any(v for v in last_v.values()) or any(
                    (c.events[-1][3] if k == "color" else abs(c.events[-1][2]) + abs(c.dist)) for (k, _), c in last_c.items()):
                why.append("not everything out (or back) at the end")
            if fmt == "v4":
                d = LS.v4_lightshow(show, LS.plain_beats(BPM))
                ok = all(0 <= e["i"] < len(d["basicEventsData"]) for e in d["basicEvents"]) \
                    and all(0 <= e["i"] < len(d["colorBoostEventsData"]) for e in d["colorBoostEvents"])
                for grp in d["eventBoxGroups"]:
                    boxes, evs = (("lightColorEventBoxes", "lightColorEvents") if grp["t"] == 1 else
                                  ("lightRotationEventBoxes", "lightRotationEvents"))
                    ok = ok and all(0 <= e["f"] < len(d["indexFilters"]) and 0 <= e["e"] < len(d[boxes])
                                    and all(0 <= x["i"] < len(d[evs]) for x in e["l"]) for e in grp["e"])
                if not ok:
                    why.append("the v4 file refers past its tables")
            if why:
                bad.setdefault(f"{env} {fmt}", sorted(set(why))[:3])
    if bad:
        fails.append(f"lights: {len(bad)} environment/format pairs wrong: {dict(list(bad.items())[:4])}")
    if not grouped:
        fails.append("lights: no environment got light groups")
    vibe = {"music_type": "pop", "valence": 0.4, "energy": 0.7}
    lk = {"environment": "WeaveEnvironment", "colors": None, "why": "a test"}
    older = LK.for_format(lk, "v2", vibe)["environment"]
    if LK.for_format(lk, "v3", vibe)["environment"] != "WeaveEnvironment" or LS.has_groups(older) \
            or LK.for_format(lk, "v2", lambda: vibe, "TriangleEnvironment")["environment"] != "TriangleEnvironment" \
            or LK.for_format(lk, "v2", vibe, "LatticeEnvironment")["environment"] != older:
        fails.append(f"look: a v2 song is not played in an older environment ({older})")
    moods = [e for tab in (LK._ENV_BY_MOOD, LK._OLDER_BY_MOOD) for envs in tab.values() for e in envs]
    if any(e not in LS.environments() or e not in LK.environments() for e in moods) \
            or any(LS.has_groups(e) for envs in LK._OLDER_BY_MOOD.values() for e in envs):
        fails.append("look: a mood's environment is not one of the game's, or an older one has light groups")
    print(f"lights: {len(LS.environments())} environments in v2, v3 and v4 ({len(grouped)} lit by light groups), only "
          "with the lights each has, all out at the end; v2 in an older environment" if not fails else "lights: FAILED")
    return fails


def lightshow_wiki_checks() -> list[str]:
    """lightshow.py by the BSMG wiki's lighting guides (references/mapping-wiki.md, "Lights"), on the
    drum track of light_checks: the lights follow the music, not the cuts (other cuts between the same
    first and last cut give the same show); the centre lights strike on the kicks and the back lasers
    on the snares; a calm part lights fewer of its sounds than a loud one, and the next part takes the
    other colour; before the drop (the music coming in louder) the lasers wind up faster every beat
    and every light goes dark for a beat, only dim with a bomb in view (the strikes the sabers read stay
    the same), and the drop strikes the lights from the back to the front; the laser speed follows the
    voice's notes (made up: slow for long ones, fast for short ones, still for staccato ones) and is set
    only where it changes; no light is struck again within a quarter beat; every light group starts at
    the song's start, a wave lasts its events, and the groups an environment's care keeps dark or still
    stay so (Pyro's projectors as basic lights too)."""
    import copy
    from types import SimpleNamespace
    import audio as A
    import lightshow as LS
    from bsmap import Note
    fails = []
    y = drum_track()
    t = np.arange(len(y)) / SR
    a = A.analyze_array((y * np.array([0.15, 0.4, 1.0, 0.6])[((t - 2.0) // 12).astype(int).clip(0) % 4]).astype(np.float32), SR)
    beats = A.track_beats(a, BPM)
    beat = 60.0 / BPM
    every = []
    for i, b in enumerate(np.arange(8.0, (SECONDS - 8) / beat)):
        n = Note(float(b), 1 + i % 2, i % 3, i % 2, 1)
        n.t = float(b) * beat
        every.append(n)
    other = every[:1] + every[1:-1:3] + every[-1:]           # (other cuts between the same first and last one)
    on = {1, 2, 5, 6, 9, 10}                                 # (a light struck: on or flash, in any colour)

    def cues(show):
        return [(c.t, c.g, c.kind, c.events, c.w, c.reverse, c.dist, c.axis) for c in show.cues]
    for env in ("DefaultEnvironment", "WeaveEnvironment"):
        s1, s2 = LS.make(every, beats, a, BPM, env, "v3"), LS.make(other, beats, a, BPM, env, "v3")
        if s1.basic != s2.basic or cues(s1) != cues(s2):
            fails.append(f"lights: other cuts change the show in {env} (lights that copy the cuts)")
    show = LS.make(every, beats, a, BPM, "DefaultEnvironment", "v3")
    plan = LS._plan(every, beats, a, BPM)
    drops = [t0 for t0, _ in plan.drops]
    n_beats = int(SECONDS / beat) - 4
    kicks = np.array([b * beat for b in range(4, n_beats) if b % 2 == 0])
    snares = np.array([b * beat for b in range(4, n_beats) if b % 2 and (b // 16) % 4])

    def struck(sh, typ):                                     # (the drop's strikes left out)
        return [(t, v) for t, ty, v, _ in sh.basic if ty == typ and v in on and not any(-0.01 < t - d < 0.25 * beat for d in drops)]
    centre, back = struck(show, 4), struck(show, 0)          # (DefaultEnvironment: 4 the centre lights, 0 the back lasers)
    if not centre or any(np.abs(kicks - t).min() > 0.06 for t, _ in centre):
        fails.append(f"lights: the centre lights strike where no kick is ({len(centre)} strikes)")
    if not back or any(np.abs(snares - t).min() > 0.06 for t, _ in back):
        fails.append(f"lights: the back lasers strike where no snare is ({len(back)} strikes)")
    calm = [t for t, _ in centre if 2.0 <= t < 13.0]
    loud = [t for t, _ in centre if 26.0 <= t < 37.0]
    if not 0 < len(calm) < len(loud):
        fails.append(f"lights: a calm part lights as many of its kicks as a loud one ({len(calm)} vs {len(loud)})")
    first = [v for t, v in centre if t < 13.0]
    second = [v for t, v in centre if 14.5 <= t < 26.0]
    if not first or not second or (max(first) >= 5) == (max(second) >= 5):
        fails.append("lights: the next part does not take the other colour")
    if len(drops) != 1:
        fails.append(f"lights: {len(drops)} drops where the music comes in louder (one)")
    else:
        t0 = drops[0]
        d0 = t0 - LS.BLACKOUT * beat
        lights = {0, 1, 2, 3, 4}
        win = [(t, ty, v, f) for t, ty, v, f in show.basic if ty in lights and d0 - 1e-3 <= t < t0 - 1e-3]
        if sorted(ty for t, ty, v, _ in win) != sorted(lights) or any(v or abs(t - d0) > 1e-3 for t, _, v, _ in win):
            fails.append(f"lights: not every light dark for the beat before the drop: {win[:6]}")
        hit = sorted((t, ty) for t, ty, v, _ in show.basic if ty in lights and v in on and t0 - 1e-3 <= t <= t0 + 0.2 * beat)
        if {ty for _, ty in hit} != lights or hit[0][1] != 4 or hit[-1][1] != 1:
            fails.append(f"lights: the drop does not strike every light from the back to the front: {hit}")
        wind = [v for t, ty, v, _ in show.basic if ty == 12 and t0 - (LS.BLACKOUT + LS.WINDUP) * beat - 1e-3 <= t < d0]
        if len(wind) < 4 or any(v2 <= v1 for v1, v2 in zip(wind, wind[1:])):
            fails.append(f"lights: the lasers do not wind up into the drop: {wind}")
        dim = LS.make(every, beats, a, BPM, "DefaultEnvironment", "v3", bombs=[t0 - 0.2])
        win = [(t, ty, v, f) for t, ty, v, f in dim.basic if ty in lights and d0 - 1e-3 <= t < t0 - 1e-3]
        if sorted(ty for _, ty, _, _ in win) != sorted(lights) or any(v not in (4, 8, 12) or not 0 < f < 0.5 for _, _, v, f in win):
            fails.append(f"lights: not dim (with a bomb in view) for the beat before the drop: {win[:6]}")
        if [e for e in show.basic if e[2] in on] != [e for e in dim.basic if e[2] in on]:
            fails.append("lights: a bomb changes the strikes the sabers read")
        for env in ("WeaveEnvironment", "PyroEnvironment"):
            for bombs, want in ((None, 0.0), ([t0 - 0.2], LS.DIM)):
                sh = LS.make(every, beats, a, BPM, env, "v3", bombs=bombs)
                at = [c for c in sh.cues if c.kind == "color" and abs(c.t - d0) < 1e-3]
                if not at or any(abs(c.events[0][3] - want) > 1e-6 for c in at):
                    fails.append(f"lights: {env}'s groups not {'dim' if want else 'dark'} for the beat before the drop")
    voiced = copy.copy(a)                                    # (a made-up voice: long notes, short ones, staccato ones)
    vn = [(30.0 + k, 1.0) for k in range(4)] + [(34.0 + k / 2, 0.3) for k in range(4)] + [(36.0 + k / 2, 0.1) for k in range(4)]
    voiced.voice = SimpleNamespace(notes=[{"t": x, "end": x + d, "pitch": 60.0, "strength": 0.8, "joined": False} for x, d in vn])
    vshow = LS.make(every, beats, voiced, BPM, "DefaultEnvironment", "v3")
    speed = [(t, v) for t, ty, v, _ in vshow.basic if ty == 12 and 29.99 <= t < 38.0]
    want = [(30.0, lambda v: 0 < v <= 2), (34.0, lambda v: v >= 4), (36.0, lambda v: v == 0)]
    if [round(t, 2) for t, _ in speed] != [w for w, _ in want] or not all(ok(v) for (_, v), (_, ok) in zip(speed, want)):
        fails.append(f"lights: the laser speed does not follow the voice's notes (long slow, short fast, staccato still): {speed}")
    for env, sh in (("DefaultEnvironment", show), ("DefaultEnvironment with a voice", vshow)):
        for typ in (12, 13):
            vals = [v for _, ty, v, _ in sh.basic if ty == typ]
            if any(v1 == v2 for v1, v2 in zip(vals, vals[1:])):
                fails.append(f"lights: the same laser speed set twice in a row in {env} (the lasers jump for nothing)")
                break
    for env, sp in LS.environments().items():
        sh = LS.make(every, beats, a, BPM, env, "v3")
        why = []
        for typ in {ty for _, ty, _, _ in sh.basic}:
            ts = [t for t, ty, v, _ in sh.basic if ty == typ and v in on]
            if any(t2 - t1 < 0.25 * beat - 1e-3 for t1, t2 in zip(ts, ts[1:])):
                why.append(f"light {typ} struck again within a quarter beat")
        groups = {}
        for c in sh.cues:
            groups.setdefault((c.kind, c.g), []).append(c)
        for (kind, g), cs in groups.items():
            if cs[0].t > 1e-6:
                why.append(f"group {g} ({kind}) has no value at the start")
            if any(c.w and c.w + 1e-6 < max(e[0] for e in c.events) for c in cs):
                why.append(f"group {g}: a wave shorter than its events")
            if kind == "color":
                ts = [c.t for c in cs if c.t > 0]
                if any(t2 - t1 < 0.25 * beat - 1e-3 for t1, t2 in zip(ts, ts[1:])):
                    why.append(f"group {g} struck again within a quarter beat")
        care = sp.get("care") or {}
        for g in care.get("dark", []):
            if any(e[3] > 0 for c in groups.get(("color", g), []) for e in c.events):
                why.append(f"group {g} lit (the care keeps it dark)")
        for g in set(care.get("still", [])) | set(care.get("dark", [])):
            if groups.get(("rotation", g)):
                why.append(f"group {g} turned (the care keeps it still)")
        if any(ty in care.get("basic_dark", []) for _, ty, _, _ in sh.basic):
            why.append("a basic light the care keeps dark")
        if why:
            fails.append(f"lights: {env}: {sorted(set(why))[:3]}")
    print("lights by the wiki: the music, not the cuts; kick and snare; calm and loud; the drop's wind-up, dark beat (dim "
          "with bombs) and strikes; laser speeds by the notes; no restrike within 1/4 beat; groups' start values, "
          "waves, care" if not fails else "lights by the wiki: FAILED")
    return fails


def quiet_tail_checks(song, tmp: Path) -> list[str]:
    """A song's quiet tail. create_song.prepare_audio ends the drum track faded out over its last
    22 s (60 dB) TAIL_KEEP_S after its music is last heard (heard_end), fading out over them, and a
    song with levels never closer than TAIL_AFTER_LAST_S after its last object. upgrade_song.py --tail
    cuts the song with a quiet ring after its music the same way (its tempo file and preview follow,
    the levels read the same, check.py notes the tail before and not after), leaves it as it is the
    second time, and --undo puts it back byte for byte."""
    import contextlib
    import io
    import upgrade_song as U
    from bsmap import object_end
    fails = []
    y = drum_track()
    i0 = int((SECONDS - 24) * SR)
    x = np.clip((np.arange(len(y)) - i0) / (22 * SR), 0.0, 1.0)
    fw = tmp / "Self Test - Quiet Tail.wav"
    sf.write(str(fw), (y * 10 ** (-60.0 * x / 20.0)).astype(np.float32), SR)
    yf, _ = sf.read(str(fw), dtype="float32", always_2d=True)
    heard = create_song.heard_end(yf, SR)
    if heard is None or not SECONDS - 22 < heard < SECONDS - 6:
        fails.append(f"quiet tail: where the fade-out is last heard not found ({heard})")
    else:
        total = len(yf) / SR
        out, info = create_song.prepare_audio(fw, tmp)
        yo, sro = sf.read(str(out), dtype="float32", always_2d=True)
        if abs(total - info.get("cut_end_s", 0) - (heard + create_song.TAIL_KEEP_S)) > 0.06 \
                or info.get("fade_out_s") != create_song.TAIL_KEEP_S or float(np.abs(yo[-int(0.01 * sro):]).max()) > 1e-3:
            fails.append(f"quiet tail: a new song does not end {create_song.TAIL_KEEP_S} s after its music, faded out ({info})")
        _, info2 = create_song.prepare_audio(fw, tmp, keep=(4.0, heard + 1.0))
        if total - info2.get("cut_end_s", 0) < heard + 1.0 + create_song.TAIL_AFTER_LAST_S - 0.01:
            fails.append(f"quiet tail: a song with levels is cut closer than {create_song.TAIL_AFTER_LAST_S} s after its last object ({info2})")
    f = _copy_song(song, tmp, "tail")
    egg = f / song.song_file
    y, sr = sf.read(str(egg), dtype="float32", always_2d=True)
    tt = np.arange(int(12 * sr)) / sr                       # 12 s of a quiet ring after the music
    ring = np.sin(2 * np.pi * 220 * tt) * np.exp(-tt / 4) * 10 ** (-40 / 20) * float(np.abs(y).max())
    y2 = np.concatenate([y, np.repeat(ring.astype(np.float32)[:, None], y.shape[1], axis=1)])
    egg.unlink()
    create_song.encode_ogg(y2, sr, egg)
    files0 = {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()}
    s0 = load_song(f)
    base = {lv.difficulty: sorted((round(n.t, 3), n.x, n.y, n.c, n.d) for n in lv.notes) for lv in s0.levels}
    want = max(create_song.heard_end(y2, sr) + create_song.TAIL_KEEP_S, object_end(s0) + create_song.TAIL_AFTER_LAST_S)
    noted = check.tail_notes(s0)
    with contextlib.redirect_stdout(io.StringIO()):
        U.main([str(f), "--tail"])
    s1 = load_song(f)
    y3, sr3 = sf.read(str(egg), dtype="float32", always_2d=True)
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    pre = float(info.get("_previewStartTime", 0)) + float(info.get("_previewDuration", 0))
    bpminfo = next((p for p in f.iterdir() if p.name.lower() == "bpminfo.dat"), None)
    count = json.loads(bpminfo.read_text(encoding="utf-8")).get("_songSampleCount") if bpminfo else len(y3)
    if not noted or abs(len(y3) / sr3 - want) > 0.06 or check.tail_notes(s1) or pre > len(y3) / sr3 + 0.01 or count != len(y3):
        fails.append(f"quiet tail: --tail ended the song at {len(y3) / sr3:.2f} s, not {want:.2f} s (noted before: "
                     f"{bool(noted)}, after: {check.tail_notes(s1)}, preview to {pre:.1f} s, tempo file {count} samples)")
    if {lv.difficulty: sorted((round(n.t, 3), n.x, n.y, n.c, n.d) for n in lv.notes) for lv in s1.levels} != base:
        fails.append("quiet tail: the levels do not read the same after --tail")
    files1 = {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()}
    with contextlib.redirect_stdout(io.StringIO()):
        U.main([str(f), "--tail"])
    if {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()} != files1:
        fails.append("quiet tail: --tail cut a song that ends as it should")
    for _ in range(4):
        if U.undo(f).get("undo") == "nothing to undo":
            break
    if {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()} != files0:
        fails.append("quiet tail: --undo did not put the song back byte for byte")
    print("quiet tail: a new song and --tail end the song 1.5 s after its music is last heard (never near its "
          "last object), check.py notes it, --undo puts it back" if not fails else "quiet tail: FAILED")
    return fails


def _ls_arc_turns() -> list[str]:
    from bsmap import opposite_cuts, turned_like
    fails = []
    want = {(0, 0, 3): 3, (4, 0, 3): 5, (4, 0, 1): 6, (2, 1, 1): 2, (2, 1, 8): 2, (6, 8, 0): 0, (8, 1, 0): 8}
    got = {k: turned_like(*k) for k in want}
    if got != want:
        fails.append(f"arcs: an arc's own direction not turned with its block (arc, block was, block now -> got, wanted): "
                     f"{[(k, got[k], w) for k, w in want.items() if got[k] != w]}")
    if not all(opposite_cuts(*p) for p in ((0, 1), (4, 7), (6, 5))) or any(opposite_cuts(*p) for p in ((0, 4), (2, 3), (8, 1), (1, 7))):
        fails.append("torn poses: cuts up against cuts down not told from cuts one way, sideways cuts or dots")
    return fails


def _ls_view() -> list[str]:
    import view as VW
    hj, far = VW.jump(122.0, 15.0, -0.261)
    run = [_cube(t, x, y, 1, d, 122.0) for t, x, y, d in ((9.97, 1, 1, 1), (10.14, 2, 1, 0), (10.31, 2, 0, 1),
                                                         (10.46, 2, 0, 0), (10.64, 2, 0, 1))]
    before = len(VW.hidden_cubes(run, 15.0, hj, far))
    moved = VW.clear_view(run, "Expert", 15.0, hj, far)
    if before != 1 or moved != 1 or VW.hidden_cubes(run, 15.0, hj, far):
        return [f"one saber view: a block with no spot in its own row where it shows not moved to another row "
                f"({before} hidden, {moved} moved, now {[(n.x, n.y) for n in run]})"]
    return []


def _ls_torn_window() -> list[str]:
    import multihits as MH
    from bsmap import Level
    got = {}
    for red_d in (0, 1):
        notes = [_cube(10.0, 1, 2, 0, red_d), _cube(10.0, 2, 0, 1, 1)]
        notes += [_cube(30.0 + 0.5 * i, 1 + i % 2, 0, i % 2, 1 if i // 2 % 2 == 0 else 0) for i in range(40)]
        lv = Level("Expert", "Standard", "ExpertStandard.generated.dat", "3.3.0", 16.0, 0.0, notes)
        got[red_d] = MH._Level(lv, 120.0, [], []).fits(notes[1], [(2, 2)], "window")
    if got[0] is not None or got[1] is None:
        return ["multi-note hits: a window up to the top row " + ("made beside the other hand cutting up there (a torn pose)"
                if got[0] is not None else "refused beside the other hand cutting the same way there")]
    return []


def _ls_colours() -> list[str]:
    import look as LK
    fails = []
    lim = LK.game_limits()
    hx = lambda c: LK.to_hex(tuple(round(float(v) * 255) for v in c[:3]))  # noqa: E731
    rgb = LK.to_rgb
    moved = []
    for env, e in LK.environments().items():
        if e.get("saberA") and e.get("saberB"):
            got, _ = LK.tidy_colors({"left": hx(e["saberA"]), "right": hx(e["saberB"])})
            if (rgb(got["left"]), rgb(got["right"])) != (rgb(hx(e["saberA"])), rgb(hx(e["saberB"]))):
                moved.append(env)
    if moved:
        fails.append(f"colours: the game's own hands changed by tidy_colors in {moved}")
    white = rgb(LK.tidy_colors({"left": "#fff4f4", "right": "#2060ff"})[0]["left"])
    if LK._hls(white)[1] > lim["lightest"] + 0.005 or not white[0] > white[1]:
        fails.append(f"colours: a pinkish white not darkened to the game's lightest block colour with its tint ({white})")
    dark = rgb(LK.tidy_colors({"left": "#060606", "right": "#2060ff"})[0]["left"])
    if LK._hls(dark)[1] < lim["darkest"] - 0.005:
        fails.append(f"colours: a near black hand not made as bright as the game's darkest ({dark})")
    reds = LK.tidy_colors({"left": "#d01818", "right": "#e02a14"})[0]
    if rgb(reds["left"]) != (0xd0, 0x18, 0x18) or LK.colour_gap(rgb(reds["left"]), rgb(reds["right"])) < lim["pair_gap"] - 0.5:
        fails.append(f"colours: two red hands not parted as far as the game's closest pair ({reds['left']}, {reds['right']})")
    return fails


def _ls_bomb_stacks() -> list[str]:
    import elements as E
    import sabers as SB
    from bsmap import Bomb
    made = [(10.0, 0, 0, 0, 1), (10.0, 2, 0, 1, 0), (11.0, 0, 0, 0, 0), (11.0, 2, 0, 1, 1), (12.0, 0, 0, 0, 1), (12.0, 2, 0, 1, 0)]
    notes = [_cube(t, x, y, c, d) for t, x, y, c, d in made]
    bl = SB.Blades(made, bpm=120.0, njs=16.0)
    on = [xy for xy in E.BOMB_CELLS if bl.clearance(10.5, *xy)[0] < SB.BLADE_CLEAR]
    off = [xy for xy in E.BOMB_CELLS if xy not in on]
    out = E.clear_bomb_paths(notes, [Bomb(21.0, x, y, 10.5) for x, y in on + off[:2]], 120.0, "Hard", [], bl)
    now = [(b.x, b.y) for _, b in out if b is not None]
    if len(on) < 2 or len(now) != len(set(now)) or any(bl.clearance(10.5, x, y)[0] < SB.BLADE_CLEAR for x, y in now):
        return [f"bombs: bombs moved off the blades' paths laid on another bomb, or left on a path ({on + off[:2]} -> {now})"]
    return []


def _ls_stack_turns() -> list[str]:
    import multihits as MH
    import placement as PL
    fails = []
    diag = [_cube(9.5, 0, 0, 0, 6), _cube(10.0, 2, 1, 0, 6), _cube(10.0, 1, 0, 0, 6)]
    PL.smooth_turns(diag, "Expert", 16.0)
    if MH.shape(diag[1:]) in ("across", "awkward"):
        fails.append(f"smooth turns: a stack turned across its line ({[(n.x, n.y, n.d) for n in diag[1:]]})")
    dot = [_cube(9.5, 1, 0, 0, 1), _cube(10.0, 1, 0, 0, 1), _cube(10.0, 1, 1, 0, 8)]
    PL.smooth_turns(dot, "Expert", 16.0)
    if dot[2].d != 8 or dot[1].d not in (0, 1, 8):
        fails.append(f"smooth turns: a stack's dot made an arrow, or its arrow turned across it ({[(n.x, n.y, n.d) for n in dot[1:]]})")
    return fails


def _ls_crossed_spots() -> list[str]:
    import fix_cubes as FC
    sp = FC._spots(_cube(1.0, 3, 1, 0, 1), "Expert", (3, 1))
    own = FC._spots(_cube(1.0, 1, 0, 0, 1), "Expert", (1, 0))
    if sp[0] != (3, 1) or {p for p in sp if p[0] == 3} != {(3, 0), (3, 1), (3, 2)} or any(p[0] == 3 for p in own):
        return [f"fix_cubes: a mapper's crossed red block at (3, 1) not offered the rows of its own lane first ({sp[:4]})"]
    return []


def _ls_entry_sides() -> list[str]:
    from bsmap import clear_entry_sides
    ns = [_cube(10.0, 2, 1, 1, 1), _cube(10.05, 2, 2, 0, 8), _cube(10.1, 3, 1, 1, 8)]
    clear_entry_sides(ns, 0.2)
    if (ns[1].x, ns[1].y) != (1, 2):
        return [f"entry sides: a red block above a blue down cut moved to {(ns[1].x, ns[1].y)}, not to red's side (1, 2)"]
    return []


def _ls_tempo() -> list[str]:
    import audio as A
    fails = []
    hop = 512 / SR
    n = int(60.0 / hop)

    def pulses(bpm):
        x = np.zeros(n, dtype=np.float32)
        for s in np.arange(0.5, 59.0, 60.0 / bpm):
            x[int(round(s / hop)):int(round(s / hop)) + 2] = 1.0
        return x

    def fake(flux, low):
        return A.Audio(SR, 60.0, hop, flux, low, flux, np.full(n, 0.5, np.float32), np.array([]), np.sort(flux),
                       np.full(n, 2500.0, np.float32))
    kick, riff = pulses(132.0), pulses(88.0)
    got = (A.kick_tempo(fake(np.maximum(kick, riff), kick), 88.0), A.kick_tempo(fake(np.maximum(kick, riff), kick), 132.0),
           A.kick_tempo(fake(riff, riff), 88.0))
    if abs(got[0] - 132.0) > 0.5 or got[1] != 132.0 or got[2] != 88.0:
        fails.append(f"tempo: the kick's beat under a riff 3:2 from it not found, or found where there is none ({got})")
    for bpm, felt in ((158.0, 158.0), (170.0, 85.0)):
        k = pulses(bpm)
        prof = A.music_profile(fake(np.maximum(k, 0.15), k), np.arange(0.5, 59.0, 60.0 / bpm), bpm)
        if prof.get("felt_bpm") != felt or prof.get("family") == "ballad":
            fails.append(f"music type: a punchy song at {bpm:g} BPM felt at {prof.get('felt_bpm')} as {prof.get('family')} "
                         f"(not at {felt:g}, nor a ballad)")
    if create_song.tempo_note(175.0) is not None or "--bpm 95" not in (create_song.tempo_note(190.0) or ""):
        fails.append("tempo: the report's note for a tempo found over 180 BPM (felt at half?) missing or given under it")
    return fails


def lesson_rule_checks() -> list[str]:
    """Rules a library's rebuild showed were missing, on made-up blocks and sounds: an arc's own direction
    turned with its block (bsmap.turned_like: turned over, rotated, from a dot) and the torn pose's cuts
    (opposite_cuts); a One Saber block hidden on screen with no spot in its own row where it shows, moved to
    another row (view.clear_view); the generator's windows never making a torn pose (multihits); the hands'
    colours held to the game's own (look.tidy_colors: every scheme the game ships kept, a white darkened
    keeping its tint, a black made brighter, two reds parted); bombs moved off a saber's path never laid on
    another (elements.clear_bomb_paths); a stack turned only along its line, its dot kept
    (placement.smooth_turns); a mapper's crossed block offered its own lane's rows (fix_cubes._spots); a block
    in a swing's way moved to its own hand's side (bsmap.clear_entry_sides); the kick's beat under a riff 3:2
    from it (audio.kick_tempo), a 158 BPM song no 79 BPM ballad (audio.music_profile) and the report's note
    for a tempo found over 180 (create_song.tempo_note)."""
    fails = []
    for part in (_ls_arc_turns, _ls_view, _ls_torn_window, _ls_colours, _ls_bomb_stacks, _ls_stack_turns,
                 _ls_crossed_spots, _ls_entry_sides, _ls_tempo):
        fails += part()
    print("more rules: arcs turned with their blocks, One Saber views, torn windows, colours, bomb stacks, stacks turned, "
          "crossed spots, entry sides, tempo and type" if not fails else "more rules: FAILED")
    return fails


def _v3(notes=(), bombs=(), walls=(), arcs=()) -> dict:
    """A v3 level file: notes (b, x, y, c, d), bombs (b, x, y), walls (b, x, y, d, w, h), arcs as written."""
    return {"version": "3.3.0", "colorNotes": [dict(zip("bxycd", n)) for n in notes], "bombNotes": [dict(zip("bxy", b)) for b in bombs],
            "obstacles": [dict(zip("bxydwh", w)) for w in walls], "sliders": list(arcs), "burstSliders": []}


def _mini_song(folder: Path, levels: dict, bpm: float = 120.0):
    """A song folder (Info.dat v2, no audio) with these Standard levels: {difficulty: (file name, level data)}."""
    from bsmap import DIFF_RANK
    folder.mkdir(parents=True)
    ents = [{"_difficulty": d, "_difficultyRank": DIFF_RANK[d], "_beatmapFilename": fn, "_noteJumpMovementSpeed": 16.0,
             "_noteJumpStartBeatOffset": 0.0} for d, (fn, _) in sorted(levels.items(), key=lambda kv: DIFFS.index(kv[0]))]
    info = {"_version": "2.1.0", "_songName": folder.name, "_songAuthorName": "Self Test", "_beatsPerMinute": bpm,
            "_songFilename": "song.egg", "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard",
                                                                     "_difficultyBeatmaps": ents}]}
    (folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    for fn, raw in levels.values():
        (folder / fn).write_text(json.dumps(raw), encoding="utf-8")
    return load_song(folder)


def _beat_rows(first: int, last: int) -> list[tuple]:
    """Both hands in turn every beat (red in lane 1, blue in lane 2, bottom row), each cutting down and up."""
    return [(float(2 * i), 1 + i % 2, 0, i % 2, 1 if i // 2 % 2 == 0 else 0) for i in range(first, last)]


def _lt_fix_wiki(tmp: Path) -> list[str]:
    import contextlib
    import io
    import fix_wiki as FWK
    fails = []
    rows = _beat_rows(2, 24) + [(16.0, 1, 1, 0, 1)]              # (red's down cut at beat 16 stacked: a multi-note hit)
    lv = _v3(rows, bombs=[(20.0, 3, 2), (20.02, 3, 2)])          # (two bombs 10 ms apart on one spot)
    f = tmp / "wiki" / "Self Test - Wiki"
    _mini_song(f, {"Easy": ("EasyStandard.audio.generated.dat", lv), "Normal": ("NormalStandard.dat", lv)})
    easy, normal = f / "EasyStandard.audio.generated.dat", f / "NormalStandard.dat"
    before = {p: p.read_bytes() for p in (easy, normal)}
    with contextlib.redirect_stdout(io.StringIO()):
        FWK.main([str(f)])
    e = json.loads(easy.read_text(encoding="utf-8"))
    if sum(o["b"] == 16.0 for o in e["colorNotes"]) != 1 or len(e["bombNotes"]) != 1 or normal.read_bytes() != before[normal]:
        fails.append(f"fix_wiki: Easy's stack and the bombs on one spot not mended to one each, or a mapper's level changed "
                     f"without --strict ({sum(o['b'] == 16.0 for o in e['colorNotes'])} blocks, {len(e['bombNotes'])} bombs)")
    with contextlib.redirect_stdout(io.StringIO()):
        FWK.main([str(f), "--strict"])
    nm = json.loads(normal.read_text(encoding="utf-8"))
    if len(nm["bombNotes"]) != 1 or sum(o["b"] == 16.0 for o in nm["colorNotes"]) != 2:
        fails.append("fix_wiki --strict: a mapper's Normal not mended (its bombs on one spot) or its stack taken (Normal may have one)")
    with contextlib.redirect_stdout(io.StringIO()):
        FWK.main([str(f), "--undo"])
    if any(p.read_bytes() != b for p, b in before.items()):
        fails.append("fix_wiki --undo did not put both levels back")
    return fails


def _lt_hot_start(tmp: Path) -> list[str]:
    import bsmap
    import fix_walls as FW
    lv = _v3(_beat_rows(4, 12), walls=[(1.0, 1, 0, 1.0, 1, 5), (2.0, 2, 0, 4.0, 1, 5)])   # (0.5-1 s and 1-3 s, middle lanes)
    song = _mini_song(tmp / "hot" / "Self Test - Hot", {"Hard": ("HardStandard.audio.generated.dat", lv), "Normal": ("NormalStandard.dat", lv)})
    gen, hum = (next(x for x in song.levels if x.generated is g) for g in (True, False))
    out, st = FW.fix_level(song, gen, False)
    st_h = FW.fix_level(song, hum, False)[1]
    bsmap.STRICT_ALL = True
    try:
        st_s = FW.fix_level(song, hum, False)[1]
    finally:
        bsmap.STRICT_ALL = False
    hot = lambda s: (s["hot_start_walls_removed"], s["hot_start_walls_moved"])  # noqa: E731
    fails = []
    if hot(st) != (1, 1) or [(round(o["b"], 3), round(o["d"], 3)) for o in out or []] != [(4.0, 2.0)]:
        fails.append(f"hot start: the wall over by 2 s not taken out or the longer one not started at 2 s "
                     f"({hot(st)}, {[(o['b'], o['d']) for o in out or []]})")
    if hot(st_h) != (0, 0) or hot(st_s) != (1, 1):
        fails.append(f"hot start: a mapper's level mended without --strict ({hot(st_h)}) or not with it ({hot(st_s)})")
    return fails


def _lt_arc_crowd(tmp: Path) -> list[str]:
    import contextlib
    import io
    import bsmap
    import elements as EL
    import fix_arcs as FA
    fails = []
    arc = {"b": 20.0, "c": 0, "x": 1, "y": 0, "d": 1, "mu": 1.0, "tb": 24.0, "tx": 1, "ty": 0, "tc": 0, "tmu": 1.0, "m": 0}
    base = [(20.0, 1, 0, 0, 1), (24.0, 1, 0, 0, 0), (20.0, 2, 0, 1, 1), (24.0, 2, 0, 1, 0)]
    raw = None
    for x, y in ((x, y) for y in range(3) for x in range(4)):
        cand = _v3(base + [(22.0, x, y, 1, 8)], arcs=[arc])
        notes = bsmap.parse_beatmap(json.loads(json.dumps(cand)))[1]
        for n_ in notes:
            n_.t = n_.b * 0.5
        if EL.blocked_arcs(notes, cand):
            raw = cand
            break
    if raw is None:
        return ["arc crowding: no spot found for a block in the made-up arc's way"]
    f = tmp / "crowd" / "Self Test - Crowd"
    song = _mini_song(f, {"Expert": ("ExpertStandard.dat", raw)})
    stats_ = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    said = lambda r, k: any("in their way" in p for p in r[k])  # noqa: E731
    r0 = check.check_level(song, song.levels[0], stats_, None)
    try:
        bsmap.STRICT_ALL = True
        r1 = check.check_level(song, song.levels[0], stats_, None)
        bsmap.STRICT_ALL = False
        if said(r0, "problems") or not any("in their way" in p and "fix_arcs.py --strict" in p for p in r0["warnings"]) \
                or not said(r1, "problems"):
            fails.append("check --strict: an arc with a block in its way in a mapper's level not a note naming fix_arcs.py "
                         "--strict, or not a problem with --strict")
        before = (f / "ExpertStandard.dat").read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            FA.main([str(f)])
        kept = (f / "ExpertStandard.dat").read_bytes() == before
        with contextlib.redirect_stdout(io.StringIO()):
            FA.main([str(f), "--strict"])
        now = json.loads((f / "ExpertStandard.dat").read_text(encoding="utf-8"))
        if not kept or now.get("sliders") or len(now.get("colorNotes", [])) != 5:
            fails.append(f"fix_arcs: an arc with a block in its way in a mapper's level taken out without --strict, or kept with "
                         f"it ({len(now.get('sliders', []))} arcs, {len(now.get('colorNotes', []))} blocks)")
    finally:
        bsmap.STRICT_ALL = False
    return fails


def _lt_v4_entry() -> list[str]:
    from types import SimpleNamespace
    from bsmap import set_level_entry
    fails = []
    mapper = {"characteristic": "Standard", "difficulty": "Expert", "beatmapAuthors": {"mappers": ["Mapper"], "lighters": ["Lighter"]},
              "environmentNameIdx": 0, "beatmapColorSchemeIdx": 0, "noteJumpMovementSpeed": 16.0, "noteJumpStartBeatOffset": 0.0,
              "lightshowDataFilename": "Lightshow.dat", "beatmapDataFilename": "Expert.dat",
              "customData": {"difficultyLabel": "Expert (Mapper)", "requirements": ["Chroma"]}}
    s4 = SimpleNamespace(info={"version": "4.0.1", "difficultyBeatmaps": [mapper]}, info_version="4.0.1")
    set_level_entry(s4, "ExpertPlus", "ExpertPlusStandard.audio.generated.dat", 18.0, 0.0, "beat-saber-mapper", like="Expert")
    ents = s4.info["difficultyBeatmaps"]
    e = ents[-1]
    if [x["difficulty"] for x in ents] != ["Expert", "ExpertPlus"] or "customData" in e \
            or e["beatmapAuthors"]["mappers"] != ["beat-saber-mapper"] or ents[0]["customData"].get("difficultyLabel") != "Expert (Mapper)":
        fails.append(f"v4 entry: a generated level took its neighbour's label or mods, or the mapper's own lost them ({e})")
    if create_song.lighters_of(s4, "Lightshow.dat", but=e) != ["Lighter"] \
            or create_song.lighters_of(s4, "Lightshow.generated.dat", but=e) != [create_song.GENERATOR]:
        fails.append("v4 entry: the lights' maker not the one of the lightshow file the level shows")
    return fails


def _lt_merge_fill() -> list[str]:
    from types import SimpleNamespace
    import merge as MG
    raw = {"version": "3.3.0", "colorNotes": [{"b": 4.0, "x": 1, "y": 0, "c": 0, "d": 1}], "bombNotes": [], "obstacles": []}
    gen = SimpleNamespace(notes=[_cube(3.0, 1, 1, 0, 1), _cube(3.0, 1, 0, 0, 1)])
    added = MG.fill_notes(raw, "3.3.0", gen, [(2.5, 10.0)], 120.0, 0.1)
    new = [o for o in raw["colorNotes"] if o["b"] == 6.0]
    if added != 2 or len(new) != 2 or {o["d"] for o in new} != {0}:
        return [f"merge: a stack filled in after a down cut not turned over whole ({[(o['y'], o['d']) for o in new]})"]
    return []


def _lt_ladder_lift(tmp: Path) -> list[str]:
    import ladder as LD
    fails = []
    lv = _v3(_beat_rows(2, 30))
    names = {"Easy": "EasyStandard.audio.generated.dat", "Normal": "NormalStandard.audio.generated.dat",
             "Hard": "HardStandard.audio.generated.dat", "Expert": "ExpertStandard.dat",
             "ExpertPlus": "ExpertPlusStandard.audio.generated.dat"}
    f = tmp / "lift" / "Self Test - Lift"
    _mini_song(f, {d: (fn, lv) for d, fn in names.items()})
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    for e in info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"]:
        if e["_difficulty"] == "Expert":
            e["_customData"] = {"_difficultyLabel": "Expert (Mapper)"}
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    rate = {"Easy": 1.2, "Normal": 2.0, "Hard": 2.8, "Expert": 4.05, "ExpertPlus": 4.6}
    calls = []

    def fake_add(folder, args, wanted):
        calls.append(list(wanted))
        for d in wanted:
            (folder / f"{d}Standard.audio.generated.dat").write_text(json.dumps(lv), encoding="utf-8")
        return 0
    real = LD.ratings, create_song.add_into
    LD.ratings = lambda s, mode="Standard": {x.difficulty: (rate[x.difficulty], x) for x in s.levels if x.characteristic == mode}
    create_song.add_into = fake_add
    try:
        created = [names["ExpertPlus"]]
        far = LD._lift_top(f, {"keep": [], "remake": ["ExpertPlus"]}, created, None)        # (4.6: far enough above)
        rate["ExpertPlus"] = 4.2
        kept = LD._lift_top(f, {"keep": ["Expert"], "remake": ["ExpertPlus"]}, created, None)
        got = LD._lift_top(f, {"keep": [], "remake": ["ExpertPlus"]}, created, None)
    finally:
        LD.ratings, create_song.add_into = real
    ents = json.loads((f / "Info.dat").read_text(encoding="utf-8"))["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"]
    top = next((e for e in ents if e["_difficulty"] == "ExpertPlus"), {})
    if far is not None or kept is not None:
        fails.append("ladder: the human top level moved up when the level above it was far enough above, or kept with --keep")
    if not got or got.get("Expert") != "ExpertPlus" or calls != [["Expert"]] or top.get("_beatmapFilename") != names["Expert"] \
            or top.get("_difficultyRank") != 9 or top.get("_customData", {}).get("_difficultyLabel") != "Expert+ (Mapper)" \
            or (f / names["ExpertPlus"]).exists() or names["ExpertPlus"] in created or "ExpertStandard.audio.generated.dat" not in created:
        fails.append(f"ladder: the human Expert under a remade Expert+ less than a step above it not moved up as "
                     f"\"Expert+ (Mapper)\" with a new Expert made under it ({got}, {calls}, {top})")
    return fails


def _lt_align_grid(tmp: Path) -> list[str]:
    import align
    tags = [6.0 + 3.0 * i for i in range(12)]
    true = [t - 3.8 for t in tags]                              # (the lyrics are 3.8 s late)
    ends = "ba da fa ga ka la ma na pa ra sa ta".split()
    late = [(t, f"Mira tolu sen {ends[i]}", t + 2.5) for i, t in enumerate(tags)]

    def aligner(_vp, lines_):
        out = []
        for t0, text, _ in lines_:
            i = ends.index(text.split()[-1])
            sure = max(0, 4 - round(abs(t0 - true[i]) * 4))
            out += [{"t": t0, "word": w, "line": i, "k": k, "score": 0.9 if k < sure else 0.1} for k, w in enumerate(text.split())]
        return out
    real = align.shift_peaks, align.find_shift
    align.shift_peaks = lambda vp, ls, *a, **k: [(-7.7, 1.0)]     # (the voice's loudness points elsewhere)
    align.find_shift = lambda vp, ls, *a, **k: (0.0, 0.5)
    try:
        r = (align.compare(tmp / "no-voice.wav", [("late", late)], find=True, align=aligner) or [{}])[0]
        ok = (align.compare(tmp / "no-voice.wav", [("right", [(t - 3.8, x, e - 3.8) for t, x, e in late])], find=True,
                            align=aligner) or [{}])[0]
    finally:
        align.shift_peaks, align.find_shift = real
    if not r.get("grid") or abs(r.get("shift", 0.0) + 3.8) > 0.15 or r.get("sure") != 48:
        return [f"lyrics shift grid: lyrics 3.8 s late, the loudness's shifts missing it, not found by the grid "
                f"(grid {r.get('grid')}, kept {r.get('shift')}, {r.get('sure')} sure)"]
    if ok.get("grid") or ok.get("shift"):
        return ["lyrics shift grid: the grid tried (or a shift kept) where the words are sure as they are"]
    return []


def lesson_tool_checks(tmp: Path) -> list[str]:
    """The tools' mends a library's rebuild showed were missing, on made-up song folders: fix_wiki.py (Easy's
    stack and bombs on one spot mended in a level the plugin made, a mapper's only with --strict, --undo);
    fix_walls.py's hot start (a wall over by 2 s goes, a longer one starts at 2 s; a mapper's level only with
    --strict); an arc with a block in its way a note in a mapper's level naming fix_arcs.py --strict, which
    takes it out (check.py, fix_arcs.py); a v4 level this plugin adds keeping none of its neighbour's label and
    mods, its lights' maker the one of its lightshow (bsmap.set_level_entry, create_song.lighters_of); merge.py
    turning a filled-in stack over whole; ladder.py moving the human top level up under a remade level less
    than a step above it (made-up ratings and building); and align.py's grid of shifts when the voice's
    loudness points elsewhere (a stand-in aligner)."""
    fails = []
    fails += _lt_fix_wiki(tmp)
    fails += _lt_hot_start(tmp)
    fails += _lt_arc_crowd(tmp)
    fails += _lt_v4_entry()
    fails += _lt_merge_fill()
    fails += _lt_ladder_lift(tmp)
    fails += _lt_align_grid(tmp)
    print("more tools: fix_wiki, hot starts, crowded arcs (--strict), v4 entries, merge stacks, the top level lifted, "
          "the lyrics' shift grid" if not fails else "more tools: FAILED")
    return fails


def _l171_finished_ladder() -> list[str]:
    from types import SimpleNamespace as NS

    def run(base: dict, step: dict) -> tuple[dict, list, dict]:
        """even_finished_ladder on made-up levels: base {d: (rating, swings/s)}, step {d: (each, each)} a
        step busier; returns ({d: the steps kept}, the builds tried, the report's info)."""
        levels, built, info = {d: NS(d=d, steps=0) for d in base}, [], {}

        def finished(d, steps):
            built.append((d, steps))
            return NS(d=d, steps=steps)

        def measure(lv):
            (r, s), (dr, ds) = base[lv.d], step.get(lv.d, (0.0, 0.0))
            return r + dr * lv.steps, s + ds * lv.steps
        create_song.even_finished_ladder(levels, finished, measure, {}, info)
        return {d: lv.steps for d, lv in levels.items()}, built, info
    fails = []
    low = {"Easy": (1.1, 1.3), "Normal": (2.0, 2.0), "Hard": (3.0, 2.8)}
    got, _, info = run({**low, "Expert": (3.9, 3.5), "ExpertPlus": (4.1, 3.9)}, {"ExpertPlus": (0.25, 0.3)})
    if got["ExpertPlus"] != 1 or info.get("ladder_evened") != {"ExpertPlus": 1}:
        fails.append(f"finished ladder: an Expert+ 0.2 over the Expert not built a step busier ({got}, {info})")
    got, _, info = run({**low, "Hard": (3.0, 2.9), "Expert": (3.1, 3.4), "ExpertPlus": (4.2, 3.55)},
                       {"Expert": (0.3, 0.3), "Hard": (0.2, 0.25)})
    if got["Expert"] != 0 or got["Hard"] != -2:
        fails.append(f"finished ladder: an Expert nearly as busy as the Expert+ made busier, or the Hard not calmer ({got})")
    got, _, info = run({**low, "Hard": (3.6, 3.0), "Expert": (3.9, 3.5), "ExpertPlus": (4.0, 3.6)},
                       {"Expert": (0.3, 0.3)})
    if set(got.values()) != {0} or "ExpertPlus" not in (info.get("ladder_uneven") or {}):
        fails.append(f"finished ladder: a pair no build parts not left and listed in ladder_uneven ({got}, {info})")
    _, built, info = run({**low, "Expert": (3.8, 3.4), "ExpertPlus": (4.6, 4.2)}, {})
    if built or info:
        fails.append(f"finished ladder: an even ladder built again ({built}, {info})")
    return fails


def _l171_kept_type(tmp: Path) -> list[str]:
    f = tmp / "kept-type"
    f.mkdir()
    create_song.save_song_music_type(f, "jazz")             # (no type the plugin knows: nothing kept)
    if create_song.song_music_type(f) is not None:
        return ["music type: a type the plugin does not know kept with the song"]
    create_song.save_song_music_type(f, "rock")
    if create_song.song_music_type(f) != "rock" or create_song.song_music_type(f, "pop") != "pop":
        return ["music type: the type the levels were built as not kept, or not given way to --music-type"]
    return []


def _l171_folder(tmp: Path) -> list[str]:
    out, game = tmp / "folders" / "out", tmp / "folders" / "game"
    cl = game / "Beat Saber_Data" / "CustomLevels"
    out.mkdir(parents=True)
    cl.mkdir(parents=True)

    def old(place: Path, name: str, title: str, sub: str, artist: str, source: str | None = None):
        f = place / name
        (f / ".bsmapper").mkdir(parents=True)
        (f / "Info.dat").write_text(json.dumps({"_version": "2.1.0", "_songName": title, "_songSubName": sub,
                                                "_songAuthorName": artist}), encoding="utf-8")
        (f / ".bsmapper-created").write_text("made by beat-saber-mapper create_song.py\n", encoding="utf-8")
        if source:
            (f / ".bsmapper" / "audio_prep.json").write_text(json.dumps({"source": source}), encoding="utf-8")
    fails = []
    sf_ = create_song.song_folder
    old(out, "Self Artist - Tune (Beat Saber Remix) (generated)", "Tune (Beat Saber Remix)", "", "Self Artist")
    f, said = sf_(out, Path("tune.wav"), "Tune", "Beat Saber Remix", "Self Artist", game=str(game))
    if f.name != "Self Artist - Tune (Beat Saber Remix) (generated)" or "folder_kept" not in said:
        fails.append(f"folder: a song built before with its version note in the title not given its folder's name ({f.name})")
    f, said = sf_(out, Path("tune.wav"), "Tune", "Beat Saber Remix", "Other Artist", game=str(game))
    if f.name != "Other Artist - Tune (generated)" or said:
        fails.append(f"folder: another artist's song given the folder's name ({f.name}, {said})")
    f, _ = sf_(out, Path("tune.wav"), "Tune", "Beat Saber Remix", "Self Artist", name="My Tune", game=str(game))
    if f.name != "My Tune":
        fails.append(f"folder: --folder-name not used ({f.name})")
    old(cl, "Self Artist - TuneTwo (generated)", "TuneTwo", "[Custom]", "Self Artist", source="two.wav")
    f, said = sf_(out, Path("two.wav"), "Tune Two", "", "Self Artist", game=str(game))
    if f != out / "Self Artist - TuneTwo (generated)" or "in place of that folder" not in said.get("folder_kept", ""):
        fails.append(f"folder: the game's folder of a song built from the same audio not named ({f.name}, {said})")
    old(cl, "x - three", "Tune  Three!", "[Custom]", "self artist")
    f, _ = sf_(out, Path("other.wav"), "tune three", "", "Self Artist", game=str(game))
    if f.name != "x - three":
        fails.append(f"folder: the same title written otherwise (case, spaces, punctuation, [Custom]) not matched ({f.name})")
    return fails


def _l171_check_notes(tmp: Path) -> list[str]:
    import dataclasses
    import difficulty
    import fix_cubes as FC
    fails = []
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    song = _mini_song(tmp / "notes-song", {"ExpertPlus": ("ExpertPlusStandard.dat", _v3(_beat_rows(0, 60)))})
    lv = song.levels[0]
    r = check.check_level(song, lv, stats, None)
    feel = r["feel"]
    if not feel or r["plays_like"] == "ExpertPlus" or [w for w in r["warnings"] if w in feel] \
            or r["feel_note"] not in r["warnings"] or not all(x in r["feel_note"] for x in feel):
        fails.append(f"check notes: a sparse Expert+ rated as an easier level not given one note with its measures ({r['warnings']})")
    score = difficulty.score
    difficulty.score = lambda m, model=None: 5.0            # (the rating reads it as its name)
    try:
        r2 = check.check_level(song, lv, stats, None)
    finally:
        difficulty.score = score
    if r2["plays_like"] != "ExpertPlus" or r2["feel_note"] or [w for w in r2["warnings"] if w in r2["feel"]] or r2["feel"] != feel:
        fails.append(f"check notes: an Expert+ rated as one still noted for its measures ({r2['warnings']})")
    said = FC._check_messages(song, lv)[0]                  # (fix_cubes' pass 11 still weighs each measure)
    if not all(any(m == x for m in said.values()) for x in feel):
        fails.append("check notes: fix_cubes no longer weighs each measure check.py lists")
    raw = {"version": "4.1.0", "njsEvents": [{"b": 8.0, "i": 0}], "njsEventData": [{"p": 0, "e": 1, "d": -2.0}]}
    for fn, noted in (("ExpertPlusStandard.generated.dat", False), ("ExpertPlusStandard.dat", True)):
        lv4 = dataclasses.replace(lv, filename=fn, version="4.1.0", raw=raw)
        if any("NJS events change" in w for w in check.check_level(song, lv4, stats, None)["warnings"]) != noted:
            fails.append(f"check notes: NJS events {'not ' if noted else ''}noted in a level {'not ' if noted else ''}made by the plugin")
    return fails


def _l171_view_tempo() -> list[str]:
    import preview as PV
    from bsmap import Level, Song
    s = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", 122.0, "song.egg", 0.0)
    run = [_cube(t, x, y, 1, d, 122.0) for t, x, y, d in ((9.97, 1, 1, 1), (10.14, 2, 1, 0), (10.31, 2, 0, 1),
                                                         (10.46, 2, 0, 0), (10.64, 2, 0, 1))]
    lv = s.timeline(Level("Expert", "OneSaber", "ExpertOneSaber.dat", "3.3.0", 15.0, -0.261, run, [], []))
    given = sorted(p["kind"] for p in PV.find_problems(lv, bpm=122.0))
    left = sorted(p["kind"] for p in PV.find_problems(lv))
    if "view" not in given or left != given:
        return [f"preview: a One Saber block hidden on screen marked only with the tempo passed ({given} / {left})"]
    return []


def rebuild_lesson_checks(tmp: Path) -> list[str]:
    """What the same rebuild taught beyond its faults, on made-up levels and folders: a new song's finished
    ladder parted where two neighbours rate less than a step apart (the harder one busier while it stays
    sparser than the next, else the easier one calmer; a pair neither parts in ladder_uneven; an even ladder
    left alone: create_song.even_finished_ladder); the type the levels were built as kept with the song,
    a type set given way to; a song built again named as its folder built before (in the output folder or
    the game's CustomLevels: the same artist and audio file, or its title and subtitle written otherwise),
    --folder-name over it (create_song.song_folder); check.py's measures off the usual range for a level's
    name one note with its rating where the rating reads it as another difficulty and none where it reads it
    as its name, still each weighed by fix_cubes, and NJS events noted only in a level the plugin did not
    make; the preview marking a One Saber block hidden on screen with no tempo passed (Level.bpm)."""
    fails = []
    fails += _l171_finished_ladder()
    fails += _l171_kept_type(tmp)
    fails += _l171_folder(tmp)
    fails += _l171_check_notes(tmp)
    fails += _l171_view_tempo()
    print("rebuild lessons: finished ladders, kept types, kept folders, check notes, One Saber views without the tempo"
          if not fails else "rebuild lessons: FAILED")
    return fails


def _l180_plain_read(tmp: Path) -> list[str]:
    import create_song as CS
    fails = []
    p = tmp / "plain-lyrics.txt"
    p.write_text("[Verse 1]\nFirst line of words\n\nChorus x2\nSing it again x2\nMax 2\n[ar:Someone]\nlast one (2x)\n",
                 encoding="utf-8")
    lyr = CS.song_lyrics(None, str(p))
    want = ["First line of words", "Sing it again", "Sing it again", "Max 2", "last one", "last one"]
    if lyr is None or list(lyr) or getattr(lyr, "plain", None) != want:
        fails.append(f"plain lyrics read as {getattr(lyr, 'plain', None)} with {len(lyr or [])} timed lines, not {want}")
    timed = tmp / "timed-lyrics.lrc"
    timed.write_text("[00:10.00]First line of words\n", encoding="utf-8")
    if not CS.is_plain(p) or CS.is_plain(timed) or getattr(CS.song_lyrics(None, str(timed)), "plain", None):
        fails.append("a file with no time tags is plain lyrics, a timed one is not")
    import align
    if [align.romanize(w) for w in ("تە", "ڕۆنێت", "دۆژە")] != ["te", "ronet", "dozhe"]:   # (made-up words)
        fails.append(f"Kurdish letters romanized as {[align.romanize(w) for w in ('تە', 'ڕۆنێت', 'دۆژە')]}")
    return fails


def _l180_words(line: int, t0: float, t1: float, score: float, words: tuple) -> list[dict]:
    step = (t1 - t0) / len(words)
    return [{"t": round(t0 + k * step, 3), "end": round(t0 + (k + 1) * step - 0.02, 3), "word": w, "r": w, "line": line,
             "k": k, "score": score} for k, w in enumerate(words)]


def _l180_plain_timed(tmp: Path) -> tuple[list[str], dict, list[str]]:
    import align
    import create_song as CS
    lines = ["one fine day we sing", "not sung here at all", "over the silence now", "crammed in here today",
             "two more lines to go", "the very last line here"]
    words = (_l180_words(0, 10.0, 12.0, 0.6, ("one", "fine", "day", "we", "sing"))
             + _l180_words(1, 13.0, 13.9, 0.05, ("not", "sung", "here", "at", "all"))
             + _l180_words(2, 14.0, 16.0, 0.5, ("over", "the", "silence", "now"))
             + _l180_words(3, 16.1, 16.3, 0.5, ("crammed", "in", "here", "today"))
             + _l180_words(4, 20.0, 22.0, 0.7, ("two", "more", "lines", "to", "go"))
             + _l180_words(5, 30.0, 32.0, 0.7, ("the", "very", "last", "line", "here")))
    hop = 0.01
    sings = np.zeros(4000, dtype=bool)
    for a_, b_ in ((10.0, 12.6), (13.0, 13.9), (16.1, 16.3), (20.0, 22.4), (30.0, 32.0)):  # (a held note after line 0)
        sings[int(a_ / hop):int(b_ / hop)] = True
    got = align.plain_timed(lines, words, sings, hop)
    fails = []
    kept = [text for _, text, _ in got["lines"]]
    if kept != [lines[0], lines[4], lines[5]]:
        fails.append(f"plain lyrics: kept {kept}, not the lines sung as written")
    why = [w for _, w in got["left_out"]]
    if len(why) != 3 or "fit" not in why[0] or "hardly sings" not in why[1] or "crammed" not in why[2]:
        fails.append(f"plain lyrics: left out for {why}")
    if got["pauses"] != [12.85, 22.65, 32.25] or [round(t1, 2) for _, _, t1 in got["lines"]] != [12.85, 22.65, 32.25]:
        fails.append(f"plain lyrics: pauses {got['pauses']} and line ends {[t1 for _, _, t1 in got['lines']]}, not where "
                     "the voice stops (a held note included)")
    lrc = align.plain_lrc(got)
    (tmp / "timed-back.lrc").write_text(lrc, encoding="utf-8")
    back = CS.song_lyrics(None, str(tmp / "timed-back.lrc"))
    if [(round(t0, 2), x, round(t1, 2)) for t0, x, t1 in back or []] != [(10.0, lines[0], 12.85), (20.0, lines[4], 22.65),
                                                                        (30.0, lines[5], 32.25)]:
        fails.append(f"plain lyrics written and read back as {list(back or [])}")
    return fails, got, lines


def _l180_plain_build(tmp: Path, got: dict, lines: list[str]) -> list[str]:
    import types
    import align
    import create_song as CS
    import vocals
    fails = []
    real = align.time_plain, vocals.stem_path
    align.time_plain = lambda vp, plain: got if plain == lines else None     # (a stand-in aligner: CI has none)
    vocals.stem_path = lambda src, folder=None: Path(src)
    try:
        a = types.SimpleNamespace(voice=object(), voice_src=str(tmp / "song.wav"))
        info: dict = {}
        lyr = CS.time_plain_lyrics(a, lines, info)
        if [x for _, x, _ in lyr] != [lines[0], lines[4], lines[5]] or a.plain_timed is not got \
                or not str((info.get("lyrics_timed") or {}).get("placed", "")).startswith("3 of 6 lines"):
            fails.append(f"plain lyrics in the build: {list(lyr)}, report {info.get('lyrics_timed')}")
        song = tmp / "plain-song"
        song.mkdir()
        plain = tmp / "plain-build.txt"
        plain.write_text("\n".join(lines) + "\n", encoding="utf-8")
        CS.save_song_lyrics(song, str(plain), 1.5, a)          # (timed on the song's audio: no shift)
        saved = song / ".bsmapper" / CS.LYRICS_FILE
        if not saved.exists() or saved.read_text(encoding="utf-8") != align.plain_lrc(got):
            fails.append("plain lyrics: the timed lines not saved with the song as they were timed")
        b = types.SimpleNamespace(voice=None)
        info2: dict = {}
        none = CS.time_plain_lyrics(b, lines, info2)
        other = tmp / "plain-song-2"
        other.mkdir()
        CS.save_song_lyrics(other, str(plain), 0.0, b)
        if list(none) or "not separated" not in str(info2.get("lyrics_timed")) or (other / ".bsmapper").exists():
            fails.append(f"plain lyrics with no voice: {list(none)}, {info2.get('lyrics_timed')}, saved anyway")
    finally:
        align.time_plain, vocals.stem_path = real
    return fails


def _l180_parts() -> list[str]:
    """Sounds buried in the mix: a hit of a separated part counts as a sound when it is strong and loud
    enough for its part (timing.part_onsets), never as a clear one: a block on it is on the music on the
    beat (no "no sound"), off the beat it is not in time (off_time, clear_sound), and the builder's
    candidate places take it between the beats where the mix has no hit (placement.candidate_moments)."""
    import audio as A
    import placement as P
    import timing as TM
    import vocals
    fails = []
    a = A.analyze_array(drum_track(), SR)
    beats = A.track_beats(a, BPM)
    hop, n = 0.01, int(SECONDS / 0.01)

    def part(name, hits, level=0.1):
        flux = np.zeros(n, dtype=np.float32)
        for u, st in hits:
            flux[int(round(u / hop))] = st
        lv = np.full(n, level, dtype=np.float32)
        return vocals.Part(name, hop, flux, np.zeros(n, dtype=np.float32), lv, np.array([u for u, _ in hits], dtype=np.float32))
    # the "and" of the first two beats of every fourth bar outside the busy part (a held tone sounds
    # there, the mix has no hit): drum hits the mix buries
    ands = [float(A.beat_time(beats, b + 0.5)) for b in range(8, 130, 8) if (b // 16) % 4 != 2]
    off = float(A.beat_time(beats, 9.5)) + 0.04                      # (one off the beat)
    weak, quiet = float(A.beat_time(beats, 25.5)), float(A.beat_time(beats, 41.5))
    drums = part("drums", [(u, 0.8) for u in ands] + [(off, 0.8), (weak, 0.1)])
    drums.level[int(quiet / hop) - 10:int(quiet / hop) + 20] = 0.02
    drums.onsets = np.sort(np.append(drums.onsets, np.float32(quiet)))
    drums.flux[int(round(quiet / hop))] = 0.8
    bass = part("bass", [(float(A.beat_time(beats, 57.5)), 0.3), (float(A.beat_time(beats, 73.5)), 0.6)], level=0.05)
    parts = {"drums": drums, "bass": bass}
    got = TM.part_onsets(parts)

    def has(arr, t, tol=0.002):
        return bool(len(arr)) and float(np.min(np.abs(np.asarray(arr) - t))) <= tol
    if not all(has(got, u) for u in ands + [off, float(A.beat_time(beats, 73.5))]):
        fails.append("part hits: a strong, loud drum or bass hit is not counted as a sound (timing.part_onsets)")
    if has(got, weak) or has(got, quiet) or has(got, float(A.beat_time(beats, 57.5))):
        fails.append("part hits: a weak or quiet hit of a part is counted as a sound (timing.part_onsets)")
    music0, grid = TM.for_build(a, beats)
    music1 = TM.Music(a, None, parts)
    if not has(music1.onsets, ands[0]) or has(music1.clear_onsets, ands[0]):
        fails.append("part hits: the music's sounds leave the parts' hits out, or count them among the clear ones")
    spb = 60.0 / BPM
    before = TM.off_time(ands + [off], music0, grid, spb)
    after = TM.off_time(ands + [off], music1, grid, spb)

    def kind(found, t):
        return next((o["kind"] for o in found if abs(o["t"] - t) <= 0.002), None)
    if not all(kind(before, u) == "silent" for u in ands):
        fails.append(f"part hits: the test's places have a sound in the mix already ({before})")
    if any(kind(after, u) for u in ands):
        fails.append(f"part hits: a block on a part's hit on the beat is still off the music: {after}")
    if kind(after, off) != "offbeat":
        fails.append(f"part hits: a block on a part's buried hit off the beat is not off the beat: {kind(after, off)}")
    if not TM.clear_sound(ands[0], music1, grid) or TM.clear_sound(off, music1, grid):
        fails.append("part hits: clear_sound takes a buried hit off the beat as clear, or one on the beat as not in time")
    # the builder: the places only a part sounds on become candidate places (not set aside)
    a.parts = None
    m0 = P.candidate_moments(a, beats)
    a.parts = parts
    m1 = P.candidate_moments(a, beats)
    spares = getattr(a, "spare_moments", None) or []
    n0 = sum(has([m["t"] for m in m0], u, 0.005) for u in ands)
    n1 = sum(has([m["t"] for m in m1], u, 0.005) for u in ands)
    if n1 < len(ands) or n0 >= n1 or any(has([m["t"] for m in spares], u, 0.005) for u in ands):
        fails.append(f"part hits: the builder's candidate places do not take the parts' buried hits ({n0} -> {n1} of {len(ands)})")
    if has([m["t"] for m in m1], off, 0.005):
        fails.append("part hits: the builder takes a part's buried hit off the beat")
    a.parts = None
    print(f"part hits: {len(got)} counted as sounds; candidate places on them {n0} -> {n1} of {len(ands)}")
    return fails


def big_lesson_checks(tmp: Path) -> list[str]:
    """The rebuild's bigger lessons (1.8.0): plain lyrics (lrclib's text with no times) read as sung lines
    (labels, notes and repeat marks), Kurdish letters romanized, the whole-song pass's lines kept or left
    out (a bad fit, no singing under it, crammed) with pauses where the voice stops (align.plain_timed),
    written as an .lrc and read back, and the build timing them (a stand-in aligner) and keeping them with
    the song, or building with none when the voice is not separated; the hits of the separated parts the
    mix buries heard as sounds (timing, the builder's candidate places)."""
    fails = []
    fails += _l180_plain_read(tmp)
    f, got, lines = _l180_plain_timed(tmp)
    fails += f
    fails += _l180_plain_build(tmp, got, lines)
    fails += _l180_parts()
    print("1.8.0 lessons: plain lyrics read, timed, kept and saved; the parts' buried hits heard" if not fails
          else "1.8.0 lessons: FAILED")
    return fails


def main() -> int:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return 0
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        pin_game(_fake_game(Path(tmp) / "game-v3", GAME_V3))      # (the same files on any computer: pin_game)
        wav = Path(tmp) / "Self Test - Drum Loop.wav"
        sf.write(str(wav), drum_track(), SR)
        out = Path(tmp) / "out"
        out.mkdir()
        create_song.main([str(wav), "--out", str(out), "--seed", "1"])
        folder = next(out.iterdir())
        song = load_song(folder)
        if any(lv.characteristic != "Standard" for lv in song.levels):     # (One Saber only with --one-saber)
            fails.append(f"a new song got levels other than Standard without asking: {sorted({lv.characteristic for lv in song.levels})}")
        if not (min(abs(song.bpm - BPM), abs(song.bpm - BPM * 2), abs(song.bpm - BPM / 2)) < 0.1):     # the exact tempo, not a rounded one
            fails.append(f"tempo {song.bpm} (the track is {BPM})")
        stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
        import audio
        import timing as TM
        a = audio.analyze(folder / song.song_file)
        # (timing judged as check.py judges it: the mix and the separated voice the levels were made from)
        music = TM.music_of(folder / song.song_file, mix=a)
        grid = TM.grid_of(music, song.bpm) if music is not None else None
        prev_sps = 0.0
        for d in DIFFS:
            lv = next((x for x in song.levels if x.difficulty == d), None)
            if lv is None:
                fails.append(f"{d}: missing")
                continue
            import sabers as SBK
            r = check.check_level(song, lv, stats, a, music, grid,
                                  blades=SBK.level_blades(song, lv, SBK.song_onset(song)) if lv.bombs else None)
            m = r["metrics"]
            for p in r["problems"]:
                fails.append(f"{d}: {p}")
            notes = lv.notes
            downs = [n for n in notes if n.d == 1]
            if d != "ExpertPlus" and downs and sum(n.y == 0 for n in downs) / len(downs) < (0.7 if d == "Expert" else 0.9):
                fails.append(f"{d}: only {sum(n.y == 0 for n in downs) / len(downs):.0%} of down cuts in the bottom row")
            if d in ("Easy", "Normal") and any(n.y == 2 for n in notes):
                fails.append(f"{d}: blocks in the top row")
            if d in ("Easy", "Normal") and any(n.x == (3 if n.c == 0 else 0) for n in notes):
                fails.append(f"{d}: a hand in the far lane")
            # (arms up tire fast: at most TOP_CAP of the blocks in the top row, CORNER_CAP in its outer
            # corners, TOP_RUN up there in a row; arms crossed only from Hard on, as official maps cross)
            import placement as P_
            from bsmap import arm_cross
            if d in P_.TOP_CAP:
                top_, corners_ = P_.top_row_counts(notes)
                if top_ > P_.TOP_CAP[d] * len(notes) + 1 or corners_ > P_.CORNER_CAP[d] * len(notes) + 1                         or P_.top_runs(notes, P_.TOP_RUN[d]):
                    fails.append(f"{d}: arms up too much: {top_} of {len(notes)} blocks in the top row, {corners_} in its corners")
            crossed_, pairs_ = _crossed(notes)
            if crossed_ and (d not in P_.ARM_CROSS_SHARE or any(not arm_cross(r_, b_) for r_, b_ in crossed_)
                             or len(crossed_) > 2 * P_.ARM_CROSS_SHARE[d] * pairs_ + 1):
                fails.append(f"{d}: arms crossed {len(crossed_)} times in {pairs_} two-hand hits")
            if m.get("onset_hit_frac", 1) < 0.85:
                fails.append(f"{d}: only {m['onset_hit_frac']:.0%} of swings on a sound")
            if m.get("parity_breaks_per100", 0) > 12:
                fails.append(f"{d}: {m['parity_breaks_per100']:.1f} flow breaks per 100 swings")
            import elements as E
            from bsmap import parse_beatmap
            v4 = E.beatmap_v4(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []))
            _, n4, b4, w4, a4, c4, _ = parse_beatmap(json.loads(json.dumps(v4)))
            cube = lambda n: (round(n.b, 3), n.x, n.y, n.c, n.d)  # noqa: E731
            wall = lambda w: (round(w.b, 3), w.x, w.y, round(w.d, 3), w.w, w.h)  # noqa: E731
            if (sorted(map(cube, n4)) != sorted(map(cube, notes)) or sorted(map(wall, w4)) != sorted(map(wall, lv.walls))
                    or len(b4) != len(lv.bombs) or a4 != lv.arcs or c4 != lv.chains):
                fails.append(f"{d}: written as a v4 level file and read back, it is not the same level")
            # each level denser than the one below; on this short track the two hardest levels both
            # use every place there is to hit (and leave a breath before each powerful double), so
            # there they only have to be about as dense
            if m.get("sps", 0) <= prev_sps * (0.95 if d == "ExpertPlus" else 1.0):
                fails.append(f"{d}: not denser than the level below ({m.get('sps', 0):.2f} swings/s)")
            prev_sps = m.get("sps", 0)
            print(f"{d:10} {len(notes):4} notes  {m.get('sps', 0):.2f} swings/s  on a sound {m.get('onset_hit_frac', 0):.0%}  "
                  f"arcs {lv.arcs} chains {lv.chains} bombs {len(lv.bombs)} walls {len(lv.walls)}")
        # the same song in the other two formats: the same blocks, and nothing for the checker to complain about
        base = {lv.difficulty: sorted((round(n.t, 3), n.x, n.y, n.c, n.d) for n in lv.notes) for lv in song.levels}
        for fmt in ("v2", "v4"):
            out2 = Path(tmp) / fmt
            out2.mkdir()
            create_song.main([str(wav), "--out", str(out2), "--seed", "1", "--format", fmt])
            other = load_song(next(out2.iterdir()))
            got = {lv.difficulty: sorted((round(n.t, 3), n.x, n.y, n.c, n.d) for n in lv.notes) for lv in other.levels}
            if fmt == "v2":     # (v2 writes each chain as a slider: dots trailing the chain's head, one swing)
                got = {d: [x for x in v if x[4] != 8 or not any(y[3] == x[3] and y[4] != 8 and 0 < x[0] - y[0] <= 0.07 for y in v)]
                       for d, v in got.items()}
            same = sorted(got) == sorted(base) and all(
                len(got[d]) == len(base[d]) and all(abs(x[0] - y[0]) <= 0.002 and x[1:] == y[1:] for x, y in zip(got[d], base[d]))
                for d in base)                               # (v4 stores beats to 4 decimals: up to ~1 ms apart)
            if not same:
                fails.append(f"format {fmt}: the blocks differ from the v3 song")
            want_major = fmt[1]
            if any(not lv.version.startswith(want_major) for lv in other.levels) or other.info_version.startswith("4") != (fmt == "v4"):
                fails.append(f"format {fmt}: files were written in another format")
            if fmt == "v2" and any(lv.arcs or lv.chains for lv in other.levels):
                fails.append("format v2: arcs or chains were written")
            # (a v4 song's tempo is in its AudioData.dat; a single tempo that says no more than the BPM is
            # read as the BPM)
            info4 = json.loads((other.folder / "Info.dat").read_text(encoding="utf-8")) if fmt == "v4" else {}
            if fmt == "v4" and not (read_tempo_regions(other.folder, info4) and (other.folder / "Lightshow.dat").exists()):
                fails.append("format v4: tempo regions or the lightshow file are missing")
            if check.main([str(other.folder), "--json"]) != 0:
                fails.append(f"format {fmt}: check.py reports problems")
            print(f"format {fmt}: {len(other.levels)} levels read back")
            fails += preview_checks(other, fmt)
            if fmt == "v4":
                fails += njs_event_checks(other)
        fails += preview_checks(song, "v3")
        fails += serve_checks(song)
        fails += look_checks(song, wav, Path(tmp))
        for raw, want in (("Sunrise (Radio Edit)", ("Sunrise", "Radio Edit")), ("Afterglow [Explicit]", ("Afterglow", "")),
                          ("Mira Tolu (Vela Suni) (feat. X) [Explicit]", ("Mira Tolu (Vela Suni)", "feat. X"))):
            if create_song.split_title(raw) != want:
                fails.append(f"title: {raw!r} became {create_song.split_title(raw)}, not {want}")
        # the cover: the art embedded in the audio file (an ID3 APIC frame here)
        import cover_art
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 40
        frame = b"\x00" + b"image/png\x00" + b"\x03" + b"front\x00" + png
        id3 = b"ID3\x03\x00\x00" + bytes([0, 0, 0, len(frame) + 10]) + b"APIC" + len(frame).to_bytes(4, "big") + b"\x00\x00" + frame
        fake_mp3 = Path(tmp) / "art.mp3"
        fake_mp3.write_bytes(id3 + b"\xff\xfb" + b"\x00" * 100)
        got_ = cover_art.embedded_cover(fake_mp3)
        if not got_ or got_[1] != ".png" or got_[0] != png:
            fails.append(f"cover: the art embedded in an mp3 was not read ({got_ and got_[1]})")
        # cover_art.py gives a song with the gradient cover.png its art (a JPEG here): the file is
        # written and Info.dat shows it (v2 and v4)
        import contextlib
        import io
        jpg = b"\xff\xd8\xff\xe0" + b"\x00" * 40
        frame = b"\x00" + b"image/jpeg\x00" + b"\x03" + b"front\x00" + jpg
        art_mp3 = Path(tmp) / "art-jpg.mp3"
        art_mp3.write_bytes(b"ID3\x03\x00\x00" + bytes([0, 0, 0, len(frame) + 10]) + b"APIC" + len(frame).to_bytes(4, "big")
                            + b"\x00\x00" + frame + b"\xff\xfb" + b"\x00" * 100)
        for key_, info_ in (("_coverImageFilename", {"_version": "2.1.0", "_coverImageFilename": "cover.png"}),
                            ("coverImageFilename", {"version": "4.0.0", "coverImageFilename": "cover.png"})):
            d_ = Path(tmp) / f"cover-{key_}"
            d_.mkdir()
            (d_ / "Info.dat").write_text(json.dumps(info_), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                cover_art.main([str(art_mp3), str(d_)])
            shown = json.loads((d_ / "Info.dat").read_text(encoding="utf-8")).get(key_)
            if shown != "cover.jpg" or not (d_ / "cover.jpg").is_file() or (d_ / "cover.jpg").read_bytes() != jpg:
                fails.append(f"cover: cover_art.py wrote the art, but Info.dat ({key_}) shows {shown}")
        # timed lyrics: a section label is a pause; translations after most lines go, a sung echo stays
        tags_ = [(1.0, "Chorus x2:"), (2.0, "Vela suni ko (the river runs so wide)"), (3.0, "Mira tolu (a lantern on the ferry)"),
                 (4.0, "Suni vela (the river runs again)"), (5.0, "Paper boats (oh, oh)")]
        cl_ = create_song.clean_lyrics(tags_)
        if [t for _, t in cl_] != ["", "Vela suni ko", "Mira tolu", "Suni vela", "Paper boats (oh, oh)"]:
            fails.append(f"lyrics: not cleaned as expected: {cl_}")
        # a backing line that is all in brackets, and one word echoed over and over, are sung, not
        # translations: many of them must not make the lead's own lines lose their brackets either
        tags_ = []
        for k_ in range(6):
            tags_ += [(10.0 * k_, "(Kavi doro pelu)"), (10.0 * k_ + 2, "Mira tolu sen ana veri"),
                      (10.0 * k_ + 6, "Tolu ran (sha, sha, sha, sha)")]
        cl_ = create_song.clean_lyrics(tags_)
        if [t for _, t in cl_] != [t for _, t in tags_]:
            fails.append(f"lyrics: backing lines in brackets taken for translations: {cl_[:3]}")
        # ... and they do not dilute the share either: 4 lead lines of 17 carry a translation, which is
        # every lead line that has words of its own
        tags_ = [(float(k), f"Kavi doro pelu {k} (we walk the night)") for k in range(4)] + [(10.0 + k, "(Mira tolu sen)") for k in range(13)]
        if any("(we walk the night)" in t for _, t in create_song.clean_lyrics(tags_)):
            fails.append("lyrics: translations kept because bracketed backing lines diluted the share")
        # a label is only the label word (with a number, "x2" or "who sings"); a sung line that opens with one stays
        for lab_, want_ in (("[Bridge]", True), ("Chorus (x2)", True), ("[Chorus: Lead]", True), ("Verse II", True),
                            ("Bridge over the water", False), ("Intro to the night", False), ("Repeat after me", False)):
            if bool(create_song.SECTION_LABEL.match(lab_)) != want_:
                fails.append(f"lyrics: {lab_!r} {'not ' if want_ else ''}taken for a section label")
        # bombs: never in the middle or top row where a hand reaches up for a block in that row soon
        # after; low bombs beside low blocks, and high ones far from the block, stay allowed
        import elements as EB
        from bsmap import Note as NB_
        def nb_(t, x, y):
            n = NB_(t, x, y, 0, 1)
            n.t = t
            return n
        if EB.in_reach(1, 2, 10.0, [nb_(10.6, 2, 2)]) is None or EB.in_reach(1, 0, 10.0, [nb_(10.6, 1, 0)]) is not None \
                or EB.in_reach(1, 2, 10.0, [nb_(10.6, 3, 2)]) is not None or EB.in_reach(1, 2, 10.0, [nb_(11.5, 1, 2)]) is not None:
            fails.append("bombs: in_reach does not keep high bombs off a hand's way to its next high block (only those)")
        # fix_arcs: an arc a hair off a block snaps to it, one trailing off before the hand's next block
        # lands on it, one ending on the grid with room gets a block, one ending off the grid in the air goes
        import types as types_
        import fix_arcs as FA
        from bsmap import Level as LevelA, Note as NoteA

        def na_(b, x, y, c, d):
            n = NoteA(b, x, y, c, d)
            n.t = b
            return n
        nts = [na_(9.0, 1, 0, 0, 1), na_(10.0, 1, 0, 0, 0), na_(19.0, 2, 0, 1, 1), na_(20.5, 2, 0, 1, 0),
               na_(29.0, 1, 0, 0, 1), na_(39.0, 2, 0, 1, 1), na_(45.0, 2, 0, 1, 1)]
        arc_ = lambda b, c, x, y, d, tb, tx, ty, tc: {"b": b, "c": c, "x": x, "y": y, "d": d, "mu": 1, "tb": tb, "tx": tx, "ty": ty, "tc": tc, "tmu": 1, "m": 0}
        raw_ = {"version": "3.3.0", "colorNotes": [{"b": n.b, "x": n.x, "y": n.y, "c": n.c, "d": n.d} for n in nts],
                "sliders": [arc_(9.0, 0, 1, 0, 1, 10.02, 1, 0, 0), arc_(19.0, 1, 2, 0, 1, 20.0, 2, 0, 0),
                            arc_(29.0, 0, 1, 0, 1, 30.13, 1, 0, 0), arc_(39.0, 1, 2, 0, 1, 41.0, 2, 1, 0)]}
        lvA = LevelA("Hard", "Standard", "HardStandard.dat", "3.3.0", 16.0, 0.0, nts, [], [], 4, 0, raw_)
        acts = [a_ for _, a_, _ in FA.plan(lvA, types_.SimpleNamespace(bpm=60.0))]
        if acts != ["snap", "land", "drop", "add"]:
            fails.append(f"fix_arcs: planned {acts}, expected snap, land, drop, add")
        # fix_arcs: in a generated level, a short arc with the hand's next block crowding where it lands
        # goes (its blocks stay); the same arc in a human level is the mapper's
        nc_ = [na_(50.0, 1, 0, 0, 1), na_(50.15, 0, 1, 0, 0), na_(50.28, 1, 0, 0, 1)]
        rc_ = {"version": "3.3.0", "colorNotes": [{"b": n.b, "x": n.x, "y": n.y, "c": n.c, "d": n.d} for n in nc_],
               "sliders": [arc_(50.0, 0, 1, 0, 1, 50.15, 0, 1, 0)]}
        for fn_, want_ in (("ExpertPlusStandard.generated.dat", ["crowd"]), ("ExpertPlusStandard.dat", [])):
            lvC = LevelA("ExpertPlus", "Standard", fn_, "3.3.0", 18.0, 0.0, nc_, [], [], 1, 0, rc_)
            got_ = [a_ for _, a_, _ in FA.plan(lvC, types_.SimpleNamespace(bpm=60.0))]
            if got_ != want_:
                fails.append(f"fix_arcs: a crowded arc in {fn_} planned {got_}, expected {want_}")
        # fix_arcs --follow-voice writes each block with its own entry: a landing block on the beat and
        # spot of a block taken out for it, with another cut, keeps its own cut (not the old block's)
        ent_ = [{"b": 8.0, "x": 1, "y": 0, "c": 0, "d": 1, "customData": {"k": 1}}, {"b": 9.0, "x": 1, "y": 0, "c": 0, "d": 1}]
        got_e = FA.cube_entries(ent_, [na_(8.0, 1, 0, 0, 1), na_(9.0, 1, 0, 0, 0)])
        if [o.get("d", 0) for o in got_e] != [1, 0] or got_e[0] is not ent_[0]:
            fails.append(f"fix_arcs: a landing block on a removed block's spot was written with the old block's cut ({got_e})")
        if not create_song.move_flow_notes({"stiff": {"steps": [{"L": [1, 0, 1]}, {"L": [1, 1, 1]}]}}) or \
                create_song.move_flow_notes({"flows": {"steps": [{"L": [1, 0, 1]}, {"L": [1, 0, 0]}, {"R": [2, 1, 3]}, {"R": [3, 0, 2]}]}}):
            fails.append("moves: move_flow_notes does not tell a stiff move from a flowing one")
        # mapper_moves.py learns only phrases that flow: a made-up human level whose most repeated
        # phrase has the left hand cutting down twice in a row (a reset) gives the flowing one only
        import types as types_m
        import mapper_moves as MM
        from bsmap import Note as N_m
        stiff_ = [{0: (1, 0, 1)}, {1: (2, 0, 0)}, {0: (1, 0, 1)}, {1: (2, 0, 1)}]
        flowing_ = [{0: (1, 0, 1)}, {1: (2, 0, 1)}, {0: (1, 1, 0)}, {1: (2, 1, 0)}]
        hn_, t_m = [], 1.0
        for phrase_, reps_ in ((stiff_, 5), (flowing_, 3)):
            for _ in range(reps_):
                for st_ in phrase_:
                    hn_ += [N_m(0.0, x_, y_, c_, d_, 0, t_m) for c_, (x_, y_, d_) in st_.items()]
                    t_m += 0.5
                t_m += 2.0
        lv_m = types_m.SimpleNamespace(characteristic="Standard", notes=hn_, generated=False, difficulty="Expert")
        got_m = MM.mapper_moves(types_m.SimpleNamespace(levels=[lv_m]))
        if len(got_m) != 1 or create_song.move_flow_notes(got_m) or \
                [{k_: tuple(v_) for k_, v_ in st_.items()} for st_ in next(iter(got_m.values()))["steps"]] != \
                [{"LR"[c_]: v_ for c_, v_ in st_.items()} for st_ in flowing_]:
            fails.append(f"moves: mapper_moves.py learned a phrase that does not flow: {got_m}")
        if not hasattr(a, "sing") or not 0 <= float(a.sing.max()) <= 1:
            fails.append("audio: no sung-note onsets (audio.sing)")
        # timed lyrics: a line with the title's word marks the moment it starts on as a strong vocal entrance
        import placement as P
        lrc = Path(tmp) / "t.lrc"
        lrc.write_text("[00:20.00] drum loop drum loop\n[00:21.00]\n", encoding="utf-8")
        a.lyrics, a.hook_words = create_song.song_lyrics(None, str(lrc)), {"drum", "loop"}
        bpm_, beats_ = audio.find_beats(a)
        moms = P.candidate_moments(a, beats_, 0)
        P.mark_lyric_lines(moms, a)
        if not any(m.get("lyric") and m["sing"] >= 1.0 and abs(m["t"] - 20.0) <= P.LYRIC_SNAP_S for m in moms):
            fails.append("lyrics: a hook line was not marked as a strong vocal entrance")
        a.lyrics = []
        # the hook from lyrics in another script than the title: the word that opens the most lines
        lyr_fa = [(1.0, "بیا بیا x", 2.0), (3.0, "بیا y", 4.0),
                  (5.0, "شب z", 6.0), (7.0, "بیا w", 8.0)]
        if create_song.hook_words("Night Drive", lyr_fa) != {"بیا"} or create_song.hook_words("Drum Loop", None) != {"drum", "loop"}:
            fails.append("lyrics: the hook was not found in lyrics written in another script")
        # hit power: a down cut beats an up cut beats a sideways one beats a dot; two blocks cut
        # down side by side in the middle beat a sideways pair on mixed rows
        if not P.swing_power(1, 1, 0) > P.swing_power(0, 1, 0) > P.swing_power(3, 1, 0) > P.swing_power(8, 1, 0):
            fails.append("power: swing_power does not rank down > up > sideways > dot")
        if not P.pair_power((1, 0, 1), (2, 0, 1)) > P.pair_power((0, 1, 3), (1, 0, 3)):
            fails.append("power: a centred down double is not stronger than a sideways pair on mixed rows")
        # the ending: a song that stops on a big hit ends on a two-hand down cut there; nothing is
        # mapped in the quiet after the music
        moms_end = P.candidate_moments(a, beats_, 0)
        stop = P.mark_final_hit(moms_end, a)
        final = next((m["t"] for m in moms_end if m.get("final")), None)
        for lv in song.levels:
            by_t = {}
            for n in lv.notes:
                by_t.setdefault(round(n.t, 3), []).append(n)
            last_t = max(by_t)
            if stop is not None and last_t > stop + 0.1:
                fails.append(f"{lv.difficulty}: blocks after the music stops ({last_t:.2f} s, it stops at {stop:.2f} s)")
            if final is not None and abs(last_t - final) >= 0.05:
                fails.append(f"{lv.difficulty}: the song's last hit ({final:.2f} s) is not played (the last block is at {last_t:.2f} s)")
            if final is not None and abs(last_t - final) < 0.05 and (len(by_t[last_t]) != 2 or any(n.d != 1 for n in by_t[last_t])):
                fails.append(f"{lv.difficulty}: the final hit is not a two-hand down cut ({[(n.c, n.d) for n in by_t[last_t]]})")
        # the voice: a syllable sung again and again on one pitch is a run (a chain); a line of
        # different notes is not
        import types
        import vocals
        nt = lambda t, p, j=True: {"t": t, "end": t + 0.18, "pitch": p, "glide": 0.0, "strength": 1.0, "joined": j}
        oh = types.SimpleNamespace(notes=[nt(10.0, 61, False), nt(10.2, 61), nt(10.4, 61.2), nt(10.6, 61)])
        line = types.SimpleNamespace(notes=[nt(20.0, 60, False), nt(20.2, 64), nt(20.4, 67), nt(20.6, 62)])
        if len(vocals.Voice._runs(oh)) != 1 or vocals.Voice._runs(line):
            fails.append("voice: repeated syllables are not told from a sung line")
        # Python started with -I (isolated) leaves out the user's packages folder, where pip often
        # puts numpy, soundfile, Demucs and PyTorch: every script still runs (userpkgs.py adds
        # it back), so nothing is reported missing or reinstalled
        import subprocess
        for script in sorted(SCRIPTS.glob("*.py")):
            if "__main__" not in script.read_text(encoding="utf-8"):
                continue                     # a library module: imported by a script, after its path setup
            run_ = subprocess.run([sys.executable, "-I", "-c", "import runpy, sys; runpy.run_path(sys.argv[1], run_name='probe')",
                                   str(script)], capture_output=True, text=True)    # its imports, not its main
            if "ModuleNotFoundError" in run_.stderr:
                fails.append(f"{script.name} does not run under python -I: {run_.stderr.strip().splitlines()[-1]}")
        # a held note the voice wobbles on (split by small loudness dips, one pitch) is one hold;
        # a run of re-sung syllables stays a run, not a hold
        wob = [nt(30.0, 64, False), nt(30.18, 64.2), nt(30.36, 64.1)]
        for n_ in wob:
            n_["end"] = n_["t"] + 0.18
        if [round(h["end"] - h["t"], 2) for h in vocals.Voice._holds(None, wob, [])] != [0.54] \
                or vocals.Voice._holds(None, wob, [wob]):
            fails.append("voice: a wobbling held note is not one hold, or a run became a hold")
        # a held note ends where the voice attacks a new syllable, unless the mix has a hit there
        # too (a drum bleeding into the separated voice)
        fake = types.SimpleNamespace(held_raw=[{"t": 40.0, "end": 41.0, "pitch": 60, "glide": 0, "strength": 1, "joined": False}],
                                     a=types.SimpleNamespace(onsets=np.array([40.0, 40.5]), hop_s=0.01,
                                                             rms=np.ones(5000), frame=lambda t: int(t / 0.01)), holds=[])
        if len(vocals.Voice.split_holds(fake, [])) != 2 or len(vocals.Voice.split_holds(fake, [40.51])) != 1:
            fails.append("voice: a held note is not split at a new syllable's attack (or is split at a drum)")
        # a line of just the title with no hook found (too short for the aligner, other backing):
        # its hook goes on the strong hit the voice sings the word on from; a line whose hook word
        # is not sung on gets none, never one on the words after it
        import placement as PLL
        rms_ = np.zeros(6000)
        rms_[1050:1150] = 1.0                                # "Moonbeam" held 10.5-11.5 s
        rms_[2135:2200] = 1.0                                # the syllables after "moon" sung on, 21.35-22.0 s
        va_ = types.SimpleNamespace(voice=types.SimpleNamespace(a=types.SimpleNamespace(
            rms=rms_, hop_s=0.01, frame=lambda t: int(round(t / 0.01)), onsets=np.array([]))))
        mom = lambda t, s: {"t": t, "sub": 1.0, "sing": s, "low": s}
        moms_ = [mom(10.5, 1.0), mom(11.0, 0.0), mom(12.0, 1.0), mom(21.35, 1.0)]
        # ("moon" is put at 20.5-21.0 s by its syllables: 21.35 is the syllables after it)
        lyr_ = [(9.8, "Mr Moonbeam", 0.0), (13.0, "we glide all night", 0.0),
                (20.0, "Sweet moon ta ri ve no ki su do", 0.0), (24.5, "and on we go", 0.0)]
        got_ = [m["t"] for m in PLL.hooks_from_lines(moms_, va_, [], lyr_, {"moonbeam"})]
        if got_ != [10.5]:
            fails.append(f"voice: a title-only line's hook is not on the word sung on from it ({got_}, want [10.5])")
        if [m["t"] for m in PLL.hooks_from_lines(moms_, va_, [mom(10.2, 1.0)], lyr_, {"moonbeam"})] != [10.2]:
            fails.append("voice: a hook line that has its hook got another one")
        # a line followed by a pause (an empty time tag), then a long instrumental part where the
        # separated "voice" goes on (a lead instrument): its sung ending is its own held word, not the solo
        rms_p = np.zeros(5000)
        rms_p[1260:1400] = 1.0                               # the last word held 12.6-14.0 s
        rms_p[2500:3100] = 1.0                               # the solo heard as a voice, 25-31 s
        vp_ = types.SimpleNamespace(voice=types.SimpleNamespace(a=types.SimpleNamespace(
            rms=rms_p, hop_s=0.01, frame=lambda t: int(round(t / 0.01)),
            onsets=np.array([12.6, 12.9, 25.0, 25.5, 30.0]))), onsets=np.array([]), hook_words=set(),
            lyrics=[(10.0, "tava lomi seru keni", 14.0), (40.0, "and on we go", 44.0)])
        ends_ = [round(r[0]["t"], 2) for r in PLL.line_end_phrases(vp_)]
        if ends_[:1] != [12.6]:
            fails.append(f"voice: a line before a pause took the instrumental part after it as its ending ({ends_})")
        # a hook word sung inside a line's sung ending, or on into it ("ve-la mi-ra to-saaa"):
        # the ending's one arc follows the singing, the hook gets none of its own; a hook arc that
        # ends before the ending starts keeps its arc
        endings_ = [(20.0, 22.6)]
        for (h0, h1), want_ in (((20.9, 21.9), True), ((19.4, 20.4), True), ((19.9, 20.6), True), ((17.0, 18.2), False)):
            if PLL.hook_in_ending(h0, h1, endings_) != want_:
                fails.append(f"voice: a hook arc {h0}-{h1} against a sung ending 20.0-22.6 {'kept' if want_ else 'dropped'}")
        # the voice singing where the timed lyrics have no line (a skipped chorus) is reported
        va_.lyrics = [(9.8, "Mr Moonbeam", 0.0), (13.0, "we glide all night", 0.0)]
        rms2 = np.zeros(6000)
        rms2[3000:4000] = 1.0                                # sung 30-40 s, no line there
        rms2[1000:1200] = 1.0                                # sung inside the lines
        va_.voice.a.rms = rms2
        gaps_ = create_song.unlyriced_singing(va_)
        if len(gaps_) != 1 or not (29.5 <= gaps_[0][0] <= 30.5 and 39.5 <= gaps_[0][1] <= 40.5):
            fails.append(f"voice: singing with no lyric line is not reported as one gap at 30-40 s ({gaps_})")
        # a line ending's "oh-ooh" arc: from the note sung again a beat after the first ("been,
        # oh-OOH"); a note held on after a breath with no new attack within about a beat (a slow
        # "oh-ooooh") gets its arc from its first moment
        import placement as PLH
        keep_ = PLH.line_end_phrases
        PLH.line_end_phrases = lambda a_: [
            [{"t": 10.0, "end": 10.46, "exclaim": True}, {"t": 10.46, "end": 11.0}, {"t": 11.0, "end": 11.6}],
            [{"t": 20.0, "end": 20.66, "exclaim": True}, {"t": 20.66, "end": 21.4}]]
        try:
            fa = types.SimpleNamespace(voice=types.SimpleNamespace(held_raw=[]), _beat_cache=0.48)
            got = [round(x, 2) for x, _ in PLH.line_end_arcs(fa)]
        finally:
            PLH.line_end_phrases = keep_
        if got != [10.46, 20.0]:
            fails.append(f"oh-ooh arcs: start {got}, expected [10.46, 20.0] (re-sung a beat later: from there; held on: from its start)")
        # an arc never links two blocks that swing the same way (down, arc, down): its first block
        # turns (with the hand's blocks since it rested); where they lead back to a double, the
        # single block before it goes instead
        import elements as EA
        from bsmap import Note as NA

        def na(t, x, c, d):
            n = NA(t * 2, x, 0, c, d)
            n.t = t
            return n
        ns1 = [na(10.0, 1, 0, 1), na(12.0, 1, 0, 1)]                       # rested before: the first turns up
        arc1 = [{"b": 20.0, "c": 0, "x": 1, "y": 0, "d": 1, "tb": 24.0, "tx": 1, "ty": 0, "tc": 1}]
        ns2 = [na(8.0, 1, 0, 1), na(8.0, 2, 1, 1), na(8.5, 1, 0, 0), na(9.0, 1, 0, 1), na(10.6, 1, 0, 1), na(10.6, 2, 1, 1)]
        arc2 = [{"b": 18.0, "c": 0, "x": 1, "y": 0, "d": 1, "tb": 21.2, "tx": 1, "ty": 0, "tc": 1}]
        EA.turn_arc_heads(ns1, arc1)
        EA.turn_arc_heads(ns2, arc2)
        if EA.same_way_arcs(ns1, arc1) or arc1[0]["d"] != 0:
            fails.append("arcs: an arc from a down block to a down block was not turned (down, arc, down)")
        if EA.same_way_arcs(ns2, arc2) or any(abs(n.t - 8.5) < 0.01 for n in ns2):
            fails.append("arcs: a same-way arc after a double was not fixed by leaving out the block before it")
        # ... its first block half of a double, a long run after its last: the block after the last goes
        ns3 = [na(10.0, 1, 0, 1), na(10.0, 2, 1, 0), na(11.2, 1, 0, 1), na(11.6, 0, 0, 2), na(11.9, 1, 0, 7),
               na(12.3, 1, 0, 0), na(12.7, 1, 0, 1), na(13.1, 1, 0, 0), na(13.5, 1, 0, 1), na(13.9, 1, 0, 0)]
        arc3 = [{"b": 20.0, "c": 0, "x": 1, "y": 0, "d": 1, "tb": 22.4, "tx": 1, "ty": 0, "tc": 1}]
        EA.turn_arc_heads(ns3, arc3)
        if EA.same_way_arcs(ns3, arc3) or any(abs(n.t - 11.6) < 0.01 for n in ns3) or arc3[0]["tc"] != 0:
            fails.append("arcs: a same-way arc from a double was not fixed by turning its last block")
        # an arc with a block in its way (the other hand's block on its curve) is caught, one with the
        # other hand's block far beside it is not; no level built here keeps one
        hd, tl = na(10.0, 1, 0, 1), na(12.0, 1, 0, 0)
        arc5 = [{"b": 20.0, "c": 0, "x": 1, "y": 0, "d": 1, "tb": 24.0, "tx": 1, "ty": 0, "tc": 0}]
        if not EA.crowded_arcs([hd, na(11.0, 1, 1, 1), tl], arc5) or EA.crowded_arcs([hd, na(11.0, 3, 1, 1), tl], arc5):
            fails.append("arcs: a block on an arc's curve not told from one far beside it")
        for lv_ in song.levels:
            song.timeline(lv_)
            if lv_.raw and EA.crowded_arcs(lv_.notes, lv_.raw.get("sliders", [])):
                fails.append(f"arcs: {lv_.difficulty} was written with an arc that has a block in its way")
        # ... a single block right after an up double, arcing into a powerful down double: neither end
        # can turn, so the arc goes (its blocks stay)
        ns4 = [na(9.0, 1, 0, 1), na(9.0, 2, 1, 1), na(9.5, 1, 0, 0), na(9.5, 2, 1, 0), na(10.0, 1, 0, 1),
               na(12.5, 1, 0, 1), na(12.5, 2, 1, 1)]
        arc4 = [{"b": 20.0, "c": 0, "x": 1, "y": 0, "d": 1, "tb": 25.0, "tx": 1, "ty": 0, "tc": 1}]
        EA.turn_arc_heads(ns4, arc4)
        if arc4 or len(ns4) != 7:
            fails.append(f"arcs: a same-way arc neither end of which can turn was kept ({arc4}, {len(ns4)} blocks)")
        # the hook word in the middle of a line: searched where it is sung, not at the line's start
        hw = PLH.hook_word_times([(10.0, "You took me up, you took me up tomorrow, tomorrow", 14.0)], {"tomorrow"})
        if len(hw) != 2 or not 12.0 <= hw[0] < hw[1] < 14.0:
            fails.append(f"lyrics: hook words inside a line are placed at {hw}")
        import placement as PL_
        # the line template: sure word places after each hook, agreeing at least TEMPLATE_MIN times
        ws_ = [{"t": h + o, "word": w, "score": 0.9} for h in (10.0, 15.0, 20.0, 25.0)
               for w, o in (("dance", 0.0), ("dance", 0.47), ("move", 2.55), ("home", 0.8))]
        ws_.append({"t": 17.0, "word": "move", "score": 0.9})             # a stray: no place
        tmpl = sorted((w, round(o, 2), h_) for w, o, h_ in PL_.line_template(ws_, [10.0, 15.0, 20.0, 25.0], {"dance"}, {"move"}))
        if tmpl != [("dance", 0.47, True), ("move", 2.55, False)]:
            fails.append(f"lyrics: the line template is wrong: {tmpl}")
        # no arc whose two blocks swing the same way (a hand following an arc lands the other way)
        import elements as ESW
        from bsmap import arc_ends as arc_ends_
        for lv in song.levels:
            sw_ = ESW.same_way_arcs(lv.notes, [{"b": hb, "c": c, "tb": tb} for hb, c, tb in arc_ends_(lv.raw)]) if lv.raw else []
            if sw_:
                fails.append(f"{lv.difficulty}: {len(sw_)} arcs whose two blocks swing the same way")
        # no block right behind a block of the other colour on the same spot (a vision block)
        import placement as PL_
        for lv in song.levels:
            vb = PL_.vision_blocks(lv.notes, PL_.VISION_S[lv.difficulty])
            if vb:
                fails.append(f"{lv.difficulty}: {len(vb)} vision blocks (e.g. at {vb[0][1].t:.2f} s)")
            cx = PL_.crossovers(lv.notes, PL_.CROSS_S[lv.difficulty])
            if cx:
                fails.append(f"{lv.difficulty}: {len(cx)} quick crossovers (e.g. at {cx[0][1].t:.2f} s)")
        # every block on a sound (scripts/audit.py: within 50 ms of a hit in the mix)
        import io, contextlib
        import audit as AU
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            AU.audit(folder)
        off = [l for l in buf.getvalue().splitlines() if "off any sound:" in l]
        if off:
            fails.append("audit: blocks off any sound: " + "; ".join(x.strip() for x in off))
        # a hook word's arc is judged as one anywhere in a line that sings the hook (timed lyrics
        # place a word late in a long line seconds off; the generator finds it by its sound)
        lyr_ = [(10.0, "we twirl and we glide all night long, captain moonbeam", 14.0), (14.0, "spin me round", 16.0)]
        if not (AU.in_hook_line(11.0, lyr_, {"moonbeam"}) and not AU.in_hook_line(15.0, lyr_, {"moonbeam"})
                and not AU.in_hook_line(11.0, lyr_, set())):
            fails.append("audit: a hook word's arc early in a long hook line is not judged as the hook's")
        # no wall beside a block on the side its swing comes from, and none fix_walls.py would cut
        import elements as EW_
        import fix_walls as FW_
        for lv in song.levels:
            wb = EW_.wall_entry_blocks(lv.notes, lv.walls)
            if wb:
                fails.append(f"{lv.difficulty}: {len(wb)} blocks with a wall on their swing's side (e.g. at {wb[0][0].t:.2f} s)")
            if FW_.fix_level(song, lv, True)[0] is not None:
                fails.append(f"{lv.difficulty}: fix_walls.py cuts walls the generator placed: {FW_.fix_level(song, lv, True)[1]}")
        # ... also a wall that ends 0.15 s before a block cut from its lane (fix_walls.py's window is
        # 0.2 s, the preview marks it within 0.1 s): the generator cuts it as fix_walls.py would
        from bsmap import Note as NW_, Wall as WW_, entry_cells as EC_, wall_covers as WC_
        cube = NW_(4.0, 1, 0, 1, 3, 0, 2.0)                  # (cut to the right: the swing comes from lane 0)
        walls_ = [WW_(2.0, 0, 0, 1.7, 1, 5, 1.0, 1.85)]
        EW_.clear_wall_entries([cube], walls_, 120.0)
        if any(w.t - FW_.SIDE_S + FW_.EDGE_S < cube.t < w.t_end + FW_.SIDE_S - FW_.EDGE_S
               and any(WC_(w, cx, cy) for cx, cy in EC_(cube.x, cube.y, cube.d)) for w in walls_):
            fails.append(f"walls: a generated wall 0.15 s before a block cut from its lane is left: {walls_}")
        # fix_cubes.py (old levels): a double right after a double on the other colour's spot moves
        # as one piece and keeps its shape; a single in the way of a double moves instead of it;
        # an arc moves with its block
        import fix_cubes as FC
        from bsmap import Level, Note as N_
        def nt(b, x, y, c, d):
            n = N_(b, x, y, c, d)
            n.t = b
            return n
        ns = [nt(10.0, 1, 0, 0, 1), nt(10.0, 2, 0, 1, 1),       # down double
              nt(10.3, 2, 0, 0, 0), nt(10.3, 3, 0, 1, 0),       # up double: red where blue just was
              nt(12.0, 2, 0, 0, 1), nt(12.2, 1, 0, 0, 0), nt(12.2, 2, 0, 1, 0)]  # single, then a double
        raw = {"version": "3.3.0", "colorNotes": [{"b": n.b, "x": n.x, "y": n.y, "c": n.c, "d": n.d} for n in ns],
               "sliders": [{"b": 10.3, "c": 0, "x": 2, "y": 0, "d": 0, "tb": 11.0, "tx": 1, "ty": 1, "tc": 1}],
               "burstSliders": []}
        lv_ = Level("Hard", "Standard", "HardStandard.generated.dat", "3.3.0", 10.0, 0.0, ns, [], [], 1, 0, raw)
        data_, st_ = FC.fix_level(lv_)
        if data_ is None or any(st_["after"].values()) or st_["cubes_removed"]:
            fails.append(f"fix_cubes: did not clear a vision block between doubles cleanly: {st_}")
        else:
            cn = {(o["b"], o["c"]): o for o in data_["colorNotes"]}
            r1, b1 = cn[(10.3, 0)], cn[(10.3, 1)]
            if (r1["y"], b1["y"]) != (0, 0) or b1["x"] <= r1["x"] or (r1["d"], b1["d"]) != (0, 0):
                fails.append(f"fix_cubes: the second double lost its shape: red {r1}, blue {b1}")
            sl = data_["sliders"][0]
            if (sl["x"], sl["y"]) != (r1["x"], r1["y"]):
                fails.append(f"fix_cubes: the arc did not move with its head block: {sl} vs {r1}")
            if (cn[(12.2, 0)]["x"], cn[(12.2, 1)]["x"]) != (1, 2):
                fails.append("fix_cubes: moved the double at 12.2 instead of the single block before it")
        # fix_cubes: a two-hand hit side by side with a hand cutting towards the other is parted
        cl = [nt(20.0, 1, 1, 0, 3), nt(20.0, 2, 1, 1, 0)]
        FC.part_clashes(cl, "Hard", 10.0)
        if FC._clashes(cl):
            fails.append(f"fix_cubes: a clashing double was not parted: {[(n.x, n.y, n.d) for n in cl]}")
        # both hands cutting inwards: a handclap on one row (parted: one hand two rows away), an arm
        # cross two rows apart (left alone), by the same rule in the build, the fixer and the preview
        clap = [nt(22.0, 0, 0, 0, 3), nt(22.0, 3, 0, 1, 2)]
        cross = [nt(24.0, 1, 2, 0, 3), nt(24.0, 2, 0, 1, 2)]
        if not FC._clashes(clap) or FC._clashes(cross):
            fails.append("fix_cubes: a handclap on one row is no clash, or an arm cross two rows apart is one")
        import placement as PCL
        if not PCL._clashes((0, 0), 3, (3, 0), 2) or PCL._clashes((1, 2), 3, (2, 0), 2):
            fails.append("placement: a handclap on one row is no clash, or an arm cross two rows apart is one")
        FC.part_clashes(clap, "Hard", 10.0)
        if FC._clashes(clap) or abs(clap[0].y - clap[1].y) != 2:
            fails.append(f"fix_cubes: a handclap was not parted into an arm cross: {[(n.x, n.y, n.d) for n in clap]}")
        # fix_cubes: a block the passes took out of down-up-down comes back on a free spot (its own is
        # taken), so the hand does not cut down twice
        up = nt(30.4, 1, 1, 0, 0)
        rs = [nt(30.0, 1, 0, 0, 1), nt(30.4, 1, 1, 1, 1), nt(30.8, 1, 0, 0, 1)]
        if FC.rescue(rs, [(up, (1, 1))], "Hard", 10.0) != 1 or up not in rs or (up.x, up.y) == (1, 1):
            fails.append(f"fix_cubes: the taken-out block did not come back on a free spot: {(up.x, up.y)}")
        # fix_cubes: a hand cutting down twice with no time to reset (a flow break) gets turned
        fb = [nt(50.0, 1, 0, 0, 1), nt(50.4, 1, 0, 0, 1), nt(50.2, 2, 0, 1, 1), nt(50.8, 2, 0, 1, 0)]
        if FC._flow_breaks(fb, -1e9, 1e9) != 1 or FC._flow_breaks(FC.fix_notes(fb, "Hard", 10.0), -1e9, 1e9):
            fails.append("fix_cubes: a flow break (down, down within 0.4 s) was not fixed")
        # ... also on Easy (no dots) where the second down is in a two-hand hit that cannot turn
        # without the hands swinging into each other: the two-hand hit before turns up instead, while
        # the final hit stays as it is
        fe = [nt(60.0, 2, 0, 1, 2), nt(60.5, 0, 0, 0, 1), nt(62.2, 0, 0, 0, 1), nt(62.2, 1, 0, 1, 1),
              nt(62.757, 0, 1, 0, 3), nt(62.757, 2, 0, 1, 1)]
        fe_left = FC.fix_notes(fe, "Easy", 10.0)
        if FC._flow_breaks(fe_left, -1e9, 1e9) or any(FC.problems(fe_left, "Easy", 10.0)) or \
                [(n.d) for n in fe_left if n.t > 62.7] != [3, 1] or len(fe_left) != 6:
            fails.append(f"fix_cubes: an Easy flow break into a two-hand hit was not fixed: {[(n.t, n.c, n.d) for n in fe_left]}")
        # fix_cubes: v2 files (a song whose levels are v2 gets v2 levels) are fixed too
        v2n = [nt(40.0, 1, 0, 0, 1), nt(40.1, 2, 0, 0, 1)]
        v2n[1].c, v2n[1].x = 1, 0                                  # blue on red's far side right after it
        raw2 = {"_version": "2.0.0", "_notes": [{"_time": n.b, "_lineIndex": n.x, "_lineLayer": n.y, "_type": n.c,
                                                 "_cutDirection": n.d} for n in v2n], "_obstacles": [], "_events": []}
        lv2 = Level("Hard", "Standard", "HardStandard.generated.dat", "2.0.0", 10.0, 0.0, v2n, [], [], 1, 0, raw2)
        d2, s2 = FC.fix_level(lv2)
        if d2 is None or any(s2.get("after", {"x": 1}).values()) or len(d2["_notes"]) != 2:
            fails.append(f"fix_cubes: a v2 level was not fixed: {s2}")
        # no 4 s stretch busier than the busiest human maps of its difficulty (a run of doubles)
        from metrics import level_metrics as lm_
        for lv in song.levels:
            cap = stats["difficulty"][lv.difficulty]["peak_sps_4s"]["p90"]
            pk = lm_(song, lv).get("peak_sps_4s", 0.0)
            if pk > cap + 1e-6:
                fails.append(f"{lv.difficulty}: busiest 4 s {pk:.2f} swings/s, above the human p90 {cap:.2f}")
        # an even ladder: no level sits much nearer the level below than the one above
        import difficulty as dif_
        lvs_ = sorted(song.levels, key=lambda x: DIFFS.index(x.difficulty))
        rs = [dif_.score(lm_(song, lv)) or 0.0 for lv in lvs_]
        sp_ = [lm_(song, lv).get("sps", 0.0) for lv in lvs_]
        for (r0, r1, r2), d, s1, s2 in zip(zip(rs, rs[1:], rs[2:]), DIFFS[1:], sp_[1:], sp_[2:]):
            room = s1 * 1.1 < 0.95 * s2                   # (one step busier would not reach the next level's density)
            if room and r1 - r0 < 0.75 * create_song.LADDER_EVEN * (r2 - r1):
                fails.append(f"{d}: uneven ladder ({r1 - r0:.2f} up from the level below, {r2 - r1:.2f} to the next)")
        # chains go on drum rolls only: this track's plain beat has none
        import elements as E_
        if E_.find_rolls(a):
            fails.append(f"chains: drum rolls found in a plain beat: {E_.find_rolls(a)[:3]}")
        # chains are quick bursts: their links never trail out over a long time
        for lv in song.levels:
            for ch in (getattr(lv, "raw", None) or {}).get("burstSliders", []):
                if (ch["tb"] - ch["b"]) * 60.0 / song.bpm > P.VOICE_CHAIN_MAX_S + 0.05:
                    fails.append(f"{lv.difficulty}: a chain trails out over {(ch['tb'] - ch['b']) * 60.0 / song.bpm:.2f} s")
                    break
        # a loop that repeats: its two-bar windows find the earlier ones they repeat
        moms_ = P.candidate_moments(a, beats_, 0)
        wins_ = {}
        for m in moms_:
            wins_.setdefault(int(m["pos"] // 8), []).append(m)
        if len(P.repeat_twins(wins_, a)) < len(wins_) // 2:
            fails.append("repeats: a looping track's windows were not found to repeat")
        # --pace: one step busier gives a busier level (Easy: this short track has room there), and
        # never a calmer one where it has none (Normal: every sound it may use is taken), only
        # faster notes: a higher note speed or, at the difficulty's top one (NJS_CAP, which a level
        # brought up to the usual density can reach already), a shorter reaction time
        import contextlib, io
        from bsmap import reaction_time_ms
        for d_, room in (("Easy", True), ("Normal", False)):
            with contextlib.redirect_stdout(io.StringIO()):
                built_ = [create_song.build_levels(wav, [d_], seed=1, pace=p_) for p_ in (0, 1)]
            lv0, lv1 = (b_[4][d_] for b_ in built_)
            rt0, rt1 = (reaction_time_ms(b_[1], b_[4][d_].njs, b_[4][d_].offset) for b_ in built_)
            n0, n1 = len(lv0.notes), len(lv1.notes)
            h0, h1 = (len({round(n.b, 3) for n in lv_.notes}) for lv_ in (lv0, lv1))
            faster = lv1.njs > lv0.njs or (lv1.njs == lv0.njs == create_song.NJS_CAP[d_] and rt1 < rt0 - 1.0)
            if room and n1 <= n0:
                fails.append(f"--pace 1 did not make {d_} busier ({n0} -> {n1} notes)")
            if not room and (n1 < n0 or (n1 == n0 and h1 < h0) or not faster):
                fails.append(f"--pace 1 made {d_} calmer or no faster ({n0} -> {n1} notes, {h0} -> {h1} hits, "
                             f"NJS {lv0.njs} -> {lv1.njs}, reaction {rt0:.0f} -> {rt1:.0f} ms)")
        fails += tempo_map_checks(song, Path(tmp))
        fails += timing_checks(song, Path(tmp))
        fails += audit_timing_checks(song)
        fails += shout_checks()
        fails += audit_lyrics_checks(song, Path(tmp))
        fails += saber_checks(song)
        fails += blade_time_checks(wav)
        fails += wall_cut_checks(song, Path(tmp))
        fails += page_code_checks()
        fails += version_checks(Path(tmp))
        fails += voice_arc_checks(song)
        fails += voice_arc_more_checks(song)
        fails += idle_wall_checks(song, Path(tmp))
        fails += ladder_checks(song, Path(tmp))
        fails += swap_checks(song, Path(tmp))
        fails += voice_cache_checks(Path(tmp))
        fails += lyrics_checks(Path(tmp))
        fails += lyrics_compare_checks(Path(tmp))
        fails += lyrics_shift_peaks_checks(Path(tmp))
        fails += audio_edge_checks(Path(tmp))
        fails += fix_timing_more_checks(song, Path(tmp))
        fails += lead_in_checks(song, Path(tmp))
        fails += restore_checks(Path(tmp))
        fails += merge_score_checks(Path(tmp))
        fails += footprint_checks(Path(tmp))
        fails += figure_checks()
        fails += hole_checks()
        fails += music_wall_checks()
        fails += sung_line_checks(Path(tmp))
        fails += moves_one_saber_checks(wav, song, Path(tmp))
        fails += figure_in_step_checks(wav)
        fails += replay_pose_checks()
        fails += flow_dot_reset_checks()
        fails += hook_attack_checks()
        fails += one_saber_dance_checks()
        fails += one_saber_blocked_rule_checks()
        fails += level_rule_checks(wav)
        fails += cube_rule_checks()
        fails += multi_hit_checks()
        fails += generate_wall_checks()
        fails += wall_rule_checks()
        fails += one_saber_view_checks()
        fails += file_rule_checks(song, Path(tmp))
        fails += wiki_look_checks(song, Path(tmp))
        fails += fix_cubes_more_checks(Path(tmp))
        fails += torn_pose_fix_checks()
        fails += one_saber_ladder_checks(song, Path(tmp))
        fails += format_checks(wav, Path(tmp))
        fails += loudness_checks()
        fails += upgrade_checks(song, Path(tmp))
        fails += upgrade_undo_checks(song, Path(tmp))
        fails += lead_checks()
        fails += crossed_figure_checks(wav)
        fails += fade_end_checks(wav, Path(tmp))
        fails += move_wall_checks()
        fails += light_checks()
        fails += lightshow_wiki_checks()
        fails += quiet_tail_checks(song, Path(tmp))
        fails += lesson_rule_checks()
        fails += lesson_tool_checks(Path(tmp))
        fails += rebuild_lesson_checks(Path(tmp))
        fails += big_lesson_checks(Path(tmp))
        # a song that only has Normal and Expert gets the three missing levels, easier and harder, in order
        part = Path(tmp) / "part"
        part.mkdir()
        create_song.main([str(wav), "--out", str(part), "--seed", "1", "--difficulties", "Normal,Expert"])
        pf = next(part.iterdir())
        # (its Expert slowed to note speed 10, as in an old map: no new level may fly faster than it)
        info_ = json.loads((pf / "Info.dat").read_text(encoding="utf-8"))
        for st_ in info_["_difficultyBeatmapSets"]:
            for e_ in st_["_difficultyBeatmaps"]:
                if e_["_difficulty"] == "Expert":
                    e_["_noteJumpMovementSpeed"] = 10.0
        (pf / "Info.dat").write_text(json.dumps(info_), encoding="utf-8")
        create_song.main(["--into", str(pf)])
        fast = [(lv.difficulty, lv.njs) for lv in load_song(pf).levels if lv.difficulty in ("Easy", "Hard") and lv.njs > 10.0]
        if fast:
            fails.append(f"filling a song: new levels fly faster than the song's Expert at note speed 10: {fast}")
        import difficulty
        from metrics import level_metrics
        filled = load_song(pf)
        have = {lv.difficulty: difficulty.score(level_metrics(filled, lv)) for lv in filled.levels}
        if sorted(have, key=DIFFS.index) != list(DIFFS):
            fails.append(f"filling a song: it has {sorted(have)} instead of all five levels")
        else:
            rates = [have[d] for d in DIFFS]
            if any(b <= a for a, b in zip(rates, rates[1:])):
                fails.append("filling a song: the levels do not rate in order: " + ", ".join(f"{r:.2f}" for r in rates))
            # (nor is a new level busier than the song's own harder level, or sparser than its easier one)
            # (Expert+ only about as dense as the Expert below it, as for a new song: it uses every place
            # there is to hit, and its report says when it is sparser and harder by its speed)
            sps = {lv.difficulty: level_metrics(filled, lv).get("sps", 0.0) for lv in filled.levels}
            if any(sps[b] <= sps[a] * (0.95 if b == "ExpertPlus" else 1.0) for a, b in zip(DIFFS, DIFFS[1:])):
                fails.append("filling a song: the levels' density is not in order: " + ", ".join(f"{d} {sps[d]:.2f}" for d in DIFFS))
            print("filled song rates:", ", ".join(f"{d} {have[d]:.2f} ({sps[d]:.2f} swings/s)" for d in DIFFS))
    for f in fails:
        print("FAIL:", f)
    print("self-test", "FAILED" if fails else "passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
