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
the places for blocks), and an arc's first block turned from a dot or added on the voice's attack; and
1.9.0's: moves danced on their words (a made-up moves file's words, the body's marks read, mirrored and
given walls to lean by), the bar line from a moves file or the beat model's downbeats, the beat model's
beat (an off-beat loop) and a tempo change tracked, rested hands coming in fresh, short figures filling
their bar, a dance danced again on every count its first place rested on, a hook found where its sound
is the beat's, the chorus template's words, word pairs' arcs, voice arcs kept through the passes after
placing and the build's record of the arcs it left out (the audit's "by design"), lyric lines timed on
the voice (where they start and stop, the lyrics compare's timing), Easy's chant, silence after a last
object near the end, the ladder's room, local imports, the preview's lights by environment, and a new
song's beats on its grid (the silence before the music set or cut, beats and blocks onto the lines, a
whole BPM only when its grid keeps within 5 ms, a tempo map only for a band that drifts, decided before the
lead and starting at 0 s with the music's first tempo, read back from v4 and v3 at the same moments, none
in v2). Not covered: merging itself (it needs two recordings of one song). Uses no real music. Exit code 1
on any failure.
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
    if not 0.1 < (data.get("wallFloor") or 0) < 0.5 or "function darkWalls" not in html:
        fails.append(f"preview ({fmt}): the review cannot tell walls too dark for the game ({data.get('wallFloor')})")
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
        need = {"envLeft", "envRight", "left", "right", "walls"}
        if not need <= set(pl["colors"]) <= need | {"envLeftBoost", "envRightBoost", "envWhite"} or \
                any(len(v) != 3 or not all(0 <= x <= 255 for x in v) for v in pl["colors"].values()):
            fails.append(f"preview ({fmt}) {lv.difficulty}: colours missing or out of range: {pl['colors']}")
        # the scene plays the level's show: its basic lights in the environment's own layout, and its
        # light groups per role where it has them
        sh = data.get("shows", {}).get(pl.get("show"))
        if sh is None or not sh["ev"] and not sh["groups"]:
            fails.append(f"preview ({fmt}) {lv.difficulty}: the scene has no lightshow ({pl.get('show')})")
        elif pl["groupLit"] and not sh["groups"]:
            fails.append(f"preview ({fmt}) {lv.difficulty}: its light groups were not read")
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
            # (a .js file that is there, outside the vendor folder: until 1.9.1 the test asked for one that
            # is not there, and passed with the server's check taken out too)
            get("vendor/three/../../preview_gl.js")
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
        print(f"serve: page, stamp and audio ok at {url}" if not fails else "serve: FAILED")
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
    version of a radio edit): every level moves 1.5 s, the song's moves too, the new end is filled on
    the beat, no problems; --undo puts every file back byte for byte (.bsmapper too), --finish deletes
    the old audio."""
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
        if mode == "undo":                                  # (the song's own moves, timed: they move with the levels)
            (f / ".bsmapper" / "moves.json").write_text(json.dumps({**SELFTEST_MOVES, "bar_line": "0:02.00"}), encoding="utf-8")
        before = _er1_tree(f)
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
            import figures as FG
            mv = json.loads((f / ".bsmapper" / "moves.json").read_text(encoding="utf-8"))
            got = [FG.parse_time(mv["sections"][0]["to"]), FG.parse_time(mv.get("bar_line") or "0:00")]
            if abs(got[0] - 31.5) > 0.05 or abs(got[1] - 3.5) > 0.05:      # (until 1.9.1 left on the old recording)
                fails.append(f"swap: the song's moves did not move 1.5 s with the levels: {mv['sections'][0]}, "
                             f"bar line {mv.get('bar_line')}")
            swap_audio.undo(f)
            after = _er1_tree(f)
            if after != before:
                fails.append(f"swap --undo: the song's files are not back as they were: "
                             f"{sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))}")
    # --remake: the Standard levels made again from the new recording, undone byte for byte
    f = tmp / "remake" / song.folder.name
    shutil.copytree(song.folder, f)
    before = _er1_tree(f)
    with contextlib.redirect_stdout(io.StringIO()):
        r = swap_audio.remake(f, wav2)
    lv = r.get("levels", {})
    if sorted(lv) != sorted(DIFFS) or any(v["problems"] for v in lv.values()) or any(
            b["rated"] <= a["rated"] for a, b in zip([lv[d] for d in DIFFS], [lv[d] for d in DIFFS][1:])):
        fails.append(f"swap --remake: levels missing, out of order or with problems: {lv}")
    swap_audio.undo(f)
    after = _er1_tree(f)
    if after != before:
        fails.append(f"swap --remake --undo: the song's files are not back as they were: "
                     f"{sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))}")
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
    a Normal) gets an even ladder again, and --undo puts it back, .bsmapper too; while an audio swap
    waits, --undo stops with a message and changes nothing."""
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
    before = _er1_tree(f)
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
    waiting = _er1_tree(f)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ladder.main([str(f), "--undo"])
        fails.append("ladder --undo ran while an audio swap was waiting")
    except SystemExit as e:
        # (until 1.9.1 any exit passed: one that put back half the files and then stopped on another error too)
        if "audio swap or lead-in is waiting" not in str(e.code) or _er1_tree(f) != waiting:
            fails.append(f"ladder --undo while an audio swap waits: stopped with {e.code!r}"
                         f"{'' if _er1_tree(f) == waiting else ', the song changed'}")
    pend.rmdir()
    with contextlib.redirect_stdout(io.StringIO()):
        ladder.main([str(f), "--undo"])
    after = _er1_tree(f)
    if after != before:
        fails.append(f"ladder --undo: the song is not back as it was: "
                     f"{sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))}")
    print("ladder: " + ", ".join(f"{d} {v:.2f}" for d, v in r["now"].items()) if not fails else "ladder: FAILED")
    return fails


def _copy_song(song, tmp: Path, name: str) -> Path:
    import shutil
    dst = tmp / name / song.folder.name
    shutil.copytree(song.folder, dst, ignore=shutil.ignore_patterns(".bsmapper"))
    return dst


def _files_of(folder: Path) -> dict:
    """The song folder's files and their bytes (its .bsmapper records left out)."""
    return {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}


def timing_checks(song, tmp: Path) -> list[str]:
    """timing.py through check.py and fix_timing.py: blocks put where nothing sounds are found and
    put right (moved or taken out), a stretch of a human-made level moved 50 ms late is found and
    re-timed, and --undo puts each file back byte for byte."""
    import fix_timing
    fails = []
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    # 1. two blocks off the grid where nothing sounds (the quiet stretch: kicks on every other beat only),
    # each where no red block is within a beat. Until 1.9.1 the part passed with none put in, testing nothing.
    f = _copy_song(song, tmp, "offtime")
    fn = next(lv.filename for lv in song.levels if lv.difficulty == "Hard")
    raw = json.loads((f / fn).read_text(encoding="utf-8"))
    planted: list[float] = []
    for b in (65.26, 69.26):
        if not any(abs(float(o.get("b", 0)) - b) < 1.0 and o.get("c", 0) == 0 for o in raw["colorNotes"]):
            raw["colorNotes"].append({"b": b, "x": 1, "y": 0, "c": 0, "d": 1 if not planted else 0, "a": 0})
            planted.append(b)
    if not planted:
        fails.append("timing: no room for a block where nothing sounds in the Hard level (a red block within a beat "
                     "of 65.26 and of 69.26): the off-time part tests nothing")
    raw["colorNotes"].sort(key=lambda o: o.get("b", 0))
    (f / fn).write_text(json.dumps(raw), encoding="utf-8")
    before_off = _files_of(f)
    off0 = [p for p in _check(load_song(f), "Hard", stats) if "no sound under them" in p]
    if planted and not off0:
        fails.append("timing: blocks put where nothing sounds are not found by check.py")
    fix_timing.main([str(f)])
    off1 = [p for p in _check(load_song(f), "Hard", stats) if "no sound under them" in p or "off the beat" in p]
    if off1:
        fails.append(f"fix_timing: blocks with no sound left after it: {off1}")
    now = json.loads((f / fn).read_text(encoding="utf-8"))
    stayed = [b for b in planted if any(abs(float(o.get("b", 0)) - b) < 1e-3 and o.get("c", 0) == 0
                                        for o in now["colorNotes"])]
    if stayed:
        fails.append(f"fix_timing: the blocks put where nothing sounds neither moved nor taken out: {stayed}")
    fix_timing.main([str(f), "--undo"])
    off_back = [n for n, b in before_off.items() if not (f / n).is_file() or (f / n).read_bytes() != b]
    if off_back:
        fails.append(f"fix_timing --undo: not back as it was: {off_back}")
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
    before_late = _files_of(f)
    late0 = [p for p in _check(load_song(f), "Expert", stats) if "late from" in p]
    if not late0:
        fails.append("timing: a stretch of a level 50 ms late is not found by check.py")
    fix_timing.main([str(f)])
    late1 = [p for p in _check(load_song(f), "Expert", stats) if " late " in p or " early " in p]
    if late1:
        fails.append(f"fix_timing: the late stretch is still there after it: {late1}")
    if (f / human).read_bytes() == before_late[human]:
        fails.append("fix_timing: the late stretch's level file was not re-timed")
    # (until 1.9.1 the re-timing was never undone here, while this part's docstring said it was)
    fix_timing.main([str(f), "--undo"])
    late_back = [n for n, b in before_late.items() if not (f / n).is_file() or (f / n).read_bytes() != b]
    if late_back:
        fails.append(f"fix_timing --undo: the re-timed level is not back byte for byte: {late_back}")
    # a level whose blocks sit as a whole on the half beats (or the thirds) of the music's beat: built on a beat
    # that far off; not one on the beat with eighths among them, nor on a grid not trusted or at twice the tempo
    import types
    import timing as TM
    g = types.SimpleNamespace(trusted=True, mult=1, beats=np.arange(0.0, 120.0, 0.5))
    beats_t = list(np.arange(2.0, 100.0, 1.0))
    half_t = [t + 0.25 for t in beats_t]
    third_t = [t + 0.5 / 3 for t in beats_t]
    eighths = beats_t + [t + 0.25 for t in beats_t[::3]]
    got = {k: TM.off_place(v, g) for k, v in (("half", half_t), ("third", third_t), ("on", eighths))}
    if "half beats" not in str(got["half"]) or "thirds" not in str(got["third"]) or got["on"] is not None \
            or TM.off_place(half_t, types.SimpleNamespace(trusted=False, mult=1, beats=g.beats)) is not None \
            or TM.off_place(half_t, types.SimpleNamespace(trusted=True, mult=2, beats=g.beats)) is not None:
        fails.append(f"timing: a level built half a beat (a third) off the music's beat not found, or one on it "
                     f"flagged: {got}")
    # (until 1.9.1 this line read the drift part's results for the off-time part's too)
    print(f"timing: off-time blocks found {bool(planted and off0)}, put right {bool(planted) and not off1 and not stayed}"
          f", drift found {late0[:1]}, fixed: {bool(late0) and not late1}, undone byte for byte: "
          f"{not off_back and not late_back}, a level built off the beat found: {bool(got['half'] and got['third'])}")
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
    if not _at_times([g["t"] for g in got], want, 0.03):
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
    # after it, where the voice starts it (a "w" or a vowel starts a word too softly for the onset
    # picker: timing.Music counts that start as a sound), one moment made there and none left behind
    vs = 20 * beat + 0.2
    for atk, want, n_want in ((vs - 0.07, [round(vs - 0.07, 3)], 61), (vs - 0.3, [round(vs, 3)], 61),
                              (vs + 0.058, [round(vs, 3)], 61)):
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
    # no attack heard where the voice starts a shouted hook and no hit within 0.05 s: the hook moves onto the
    # voice's start (a moment made there); moved by --hook-offset, it stays on its hit (no sound there)
    vs = 24 * beat + 0.2
    a5 = types.SimpleNamespace(voice=types.SimpleNamespace(rough=[{"t": vs, "strength": 1.0, "joined": False}], notes=[]),
                               voice_attacks=np.array([vs - 0.4]), hook_offset=0.0)
    ms = [dict(m) for m in moms]
    m24 = next(m for m in ms if abs(m["t"] - 24 * beat) < 1e-9)
    got = P.shouts_on_voice(ms, a5, [m24], [(vs - 0.1, "Vela", vs + 1.0)])
    if abs(got[0]["t"] - vs) > 0.001 or len(ms) != len(moms) + 1:
        fails.append(f"shouts: a shouted hook with no attack heard where the voice starts it is hit at {got[0]['t']:.3f} s, "
                     f"not there ({vs:.3f} s; {len(ms) - len(moms)} moments made)")
    a5.hook_offset = beat / 4
    ms = [dict(m) for m in moms]
    m24 = next(m for m in ms if abs(m["t"] - 24 * beat) < 1e-9)
    got = P.shouts_on_voice(ms, a5, [m24], [(vs - 0.1, "Vela", vs + 1.0)])
    if abs(got[0]["t"] - 24 * beat) > 0.001 or len(ms) != len(moms):
        fails.append(f"shouts: moved by --hook-offset, a shouted hook with no sound there is hit at {got[0]['t']:.3f} s, "
                     f"not on its hit ({24 * beat:.3f} s)")
    # the voice's start of a shouted word is a sound (timing.Music), its block no block with no sound under it;
    # one of a line of two words is not
    import timing as TM
    hop = 0.01
    n = 1200
    mix = types.SimpleNamespace(hop_s=hop, flux=np.zeros(n), onsets=np.array([1.0, 2.0, 3.0, 4.0]), path=None)
    vo = types.SimpleNamespace(hop_s=hop, flux=np.zeros(n), onsets=np.array([1.0]))
    sv = types.SimpleNamespace(voice=types.SimpleNamespace(notes=[{"t": 5.33, "strength": 0.9, "joined": False},
                                                                  {"t": 8.41, "strength": 0.9, "joined": False}], rough=None),
                               lyrics=[(5.2, "Vela!", 6.0), (8.3, "Mira tolu", 9.0)])
    st = TM.shout_starts(sv)
    if [round(float(x), 2) for x in st] != [5.33]:
        fails.append(f"shouts: the shouted words' starts are {list(st)}, not [5.33]")
    mu = TM.Music(mix, vo, None, st)
    grid = types.SimpleNamespace(trusted=False, dev=lambda T: np.zeros(len(T)))
    silent = [o["t"] for o in TM.off_time([5.33, 8.41], mu, grid, 0.5) if o["kind"] == "silent"]
    if silent != [8.41]:
        fails.append(f"shouts: blocks with no sound under them at {silent}, not only 8.41 s (5.33 s: where the voice starts "
                     f"a shouted word)")
    # a shout or hook right before the finale, while the hands set up for it: both hands cut it (its powerful
    # down double) when both are free and coming down; else one hand, the one that cut least recently
    lt = {0: 9.0, 1: 9.2}
    for name, hands, m, par, want in (("a shout, both coming down", [0, 1], {"lyric": "hook", "shout": True}, {0: "fore", 1: "fore"}, [0, 1]),
                                      ("a plain hit", [0, 1], {}, {0: "fore", 1: "fore"}, [0]),
                                      ("a shout, the hands going up", [0, 1], {"lyric": "hook"}, {0: "back", 1: "back"}, [0]),
                                      ("a shout, one hand free", [1], {"lyric": "hook"}, {1: "fore"}, [1])):
        if P.prep_cutters(hands, m, par, lt) != want:
            fails.append(f"shouts: setting up for the finale, {name} is cut by {P.prep_cutters(hands, m, par, lt)}, not {want}")
    # a sung line ending (singing stops at 9.19) right before a shout (9.34): its arc lands on the shout itself where
    # the hand that lands could not swing again in time for the shout (a hand gap and a bit), else on the plain hit
    # at 8.99 (it lands on the swing its flow brings and comes down on the shout with the other hand)
    for gap, want in ((0.334, 9.34), (0.216, 8.99), (0.14, 8.99)):
        def mo(t, **k):
            return {"t": t, "pos": t * 2.0, "sub": 1.0, "pct": 0.9, **k}
        ms = [mo(7.5, phrase=True), mo(8.17), mo(8.99, sub=0.55), mo(9.34, lyric="hook", shout=True), mo(9.48)]
        got = P.ending_landings(ms, ms[0], 9.19, gap)
        em = min(got, key=lambda m: abs(m["t"] - 9.19)) if got else None
        if em is None or em["t"] != want:
            fails.append(f"shouts: a sung ending 0.35 s before a shout (hand gap {gap}) lands on "
                         f"{em and em['t']}, not {want}")
    # a shout one beat (0.55 s) before the finale, whose first hit comes down: with no time for both hands to swing
    # back up between them (Hard: no swing back) the finale's first hit gives way (the shout keeps its down
    # double); Expert swings back on the sound 0.17 s after the shout; never the finale's only hit, nor when its
    # first hit goes up anyway, nor for a hit that is no hook
    def fm(t, **k):
        return {"t": t, "pos": t * 2.0, "sub": 1.0, "pct": 0.9, **k}
    shout_, fms = fm(10.0, lyric="hook", shout=True), [fm(10.17), fm(10.37, pct=0.85)]
    for name, args, want in (("Hard", ("Hard", shout_, 10.55, 0.216, fms, "fore", 4, False), True),
                             ("Expert", ("Expert", shout_, 10.55, 0.17, fms, "fore", 4, False), False),
                             ("the finale's first hit going up", ("Hard", shout_, 10.55, 0.216, fms, "back", 4, False), False),
                             ("the finale's only hit", ("Hard", shout_, 10.55, 0.216, fms, "fore", 1, True), False),
                             ("a stab, no hook", ("Hard", fm(10.0, stab=True), 10.55, 0.216, fms, "fore", 4, False), False)):
        if P.finale_gives_way(*args) != want:
            fails.append(f"shouts: a shout right before the finale ({name}): the finale's first hit gives way "
                         f"{P.finale_gives_way(*args)}, not {want}")
    # a dot touched to stay set up for a shout leaves the hand set up for it (taken on the other swing), whatever
    # the hand cut before; an ordinary dot is the swing the flow needs
    for prev, keep, want in (("back", None, "fore"), ("fore", None, "back"), (None, None, None),
                             ("back", "fore", "back"), ("fore", "fore", "back"), (None, "fore", "back")):
        if P.dot_parity(prev, keep) != want:
            fails.append(f"shouts: a dot after a {prev} swing (staying set up for {keep}) leaves the hand on "
                         f"{P.dot_parity(prev, keep)}, not {want}")
    # ... and a dot the hand comes in fresh with (after a rest) leaves it on neither swing, unless it stays set up
    for prev, keep, want in (("back", None, None), ("fore", None, None), ("fore", "fore", "back")):
        if P.dot_parity(prev, keep, True) != want:
            fails.append(f"shouts: a dot after a rest (a {prev} swing before it, staying set up for {keep}) leaves the "
                         f"hand on {P.dot_parity(prev, keep, True)}, not {want}")
    # a sung ending's arc whose first block cut up lands coming down: right before a hook (closer than a
    # reset) it lands on the hook itself, else the hook would come up for that hand
    ch = [{"t": 9.0}, {"t": 9.2}, {"t": 9.4, "lyric": "hook"}, {"t": 12.0}, {"t": 12.3, "final": True},
          {"t": 15.0}, {"t": 16.0, "lyric": "hook"}]
    for name, (t1, stop, par, skip), want in (("an up start, the hook next", (9.2, 9.3, "back", set()), 9.4),
                                               ("a down start", (9.2, 9.3, "fore", set()), 9.2),
                                               ("a plain hit next", (9.0, 9.1, "back", set()), 9.0),
                                               ("the plain hit next skipped", (9.0, 9.1, "back", {1}), 9.4),
                                               ("the hook past the slack", (9.2, 8.7, "back", set()), 9.2),
                                               ("the last hit next", (12.0, 12.1, "back", set()), 12.3),
                                               ("the hook after a reset", (15.0, 15.4, "back", set()), 15.0)):
        got = P.tail_onto_hook(ch, skip, t1, stop, par, "Expert")
        if abs(got - want) > 1e-9:
            fails.append(f"shouts: a sung ending's arc ({name}) lands at {got}, not {want}")
    # ... it lands on the first hit from where its hand is free again (0.12 s before its end) up to 0.42 s after
    for name, (t1, skip), want in (("the hit at its end", (9.2, set()), 9.2), ("a hit just before its end", (9.3, set()), 9.2),
                                   ("the next hit in reach", (8.7, set()), 9.0), ("none in reach", (13.0, set()), 13.0),
                                   ("the hit at its end skipped", (9.2, {1}), 9.4)):
        got = P.arc_landing_hit(ch, skip, t1)
        if abs(got - want) > 1e-9:
            fails.append(f"shouts: a sung ending's arc ({name}) is taken to land at {got}, not {want}")
    # ... and is not followed where it would keep a powerful double from its down cut: one inside it, one it lands
    # on coming up, or a shout right after a landing coming down with no room to swing back up (until 1.9.0 the
    # shout came up for that hand, or the arc ran on over it)
    for name, (t0, land, par, very, big, room), want in (
            ("no double near", (5.0, 6.0, "fore", [8.0], [8.0], False), False),
            ("a double inside", (5.0, 6.0, "back", [5.5], [5.5], True), True),
            ("a double at its start", (5.0, 6.0, "fore", [5.0], [5.0], False), False),
            ("landing on a double coming up", (5.0, 6.0, "fore", [6.0], [6.0], True), True),
            ("landing on a double coming down", (5.0, 6.0, "back", [6.0], [6.0], False), False),
            ("a shout right after a landing down", (5.0, 6.0, "back", [6.8], [6.8], False), True),
            ("... with room to swing back", (5.0, 6.0, "back", [6.8], [6.8], True), False),
            ("... after a reset", (5.0, 6.0, "back", [7.0], [7.0], False), False),
            ("... an accent, no shout", (5.0, 6.0, "back", [6.8], [], False), False),
            ("a shout right after a landing up", (5.0, 6.0, "fore", [6.8], [6.8], False), False)):
        got = P.tail_into_double(t0, land, par, very, big, lambda a_, b_, r_=room: r_, 0.9)
        if got != want:
            fails.append(f"shouts: a sung ending's arc ({name}) {'is' if got else 'is not'} left for the double")
    # the rhythm: a shouted hook word an eighth before the finale's first hit is taken in the breath before the
    # finale (another hit there is not), and a window takes the hook before a stab on a stronger beat
    if P.in_finale_breath(fm(10.3, lyric="hook", shout=True), 10.55) or not P.in_finale_breath(fm(10.3), 10.55) \
            or P.in_finale_breath(fm(10.0), 10.55) or P.in_finale_breath(fm(10.3), None):
        fails.append("shouts: the breath before the finale is not kept for every hit but the hook")
    ordered_ = [fm(10.55, finale=True, stab=True), fm(10.0), fm(10.3, lyric="hook", shout=True), fm(10.8, stab=True)]
    if [m["t"] for m in P.hooks_first(ordered_)] != [10.3, 10.55, 10.0, 10.8]:
        fails.append(f"shouts: a window takes {[m['t'] for m in P.hooks_first(ordered_)]}, not the hook first, the rest "
                     "as they were")
    print("shouts: on the voice an eighth early, late, after the aligner's time and on its consonant; a shouted hook "
          "word goes where the voice starts it; --hook-offset reaches them; a word shouted after the hook word on "
          "its own attack, else where the voice starts it, a sound; a shout before the finale keeps its double; "
          "a sung ending's arc lands on a shout too close after it; the finale's first hit gives way to a shout; "
          "the hook taken in the breath before the finale and before a stab; a set-up dot keeps the hand set up; "
          "an ending's arc landing coming down lands on the hook right after it"
          if not fails else "shouts: FAILED")
    return fails


def pair_arc_checks() -> list[str]:
    """A word sung twice (a pair of doubles) gets its arcs from both sabers or none: where one saber has
    no block on the first word (it was busy with a held word), the other saber's short link alone would
    read as a stray arc (and the audit takes it for a hook word's arc that lands early)."""
    import random
    import types
    import elements as E
    from bsmap import Note
    fails = []
    a = types.SimpleNamespace(voice=object(), lyrics=[(0.0, "sema tolu", 9.0)])

    def nt(t, c, x, y, d):
        return Note(round(t * 2.0, 4), x, y, c, d, 0, t)    # (120 BPM: two beats a second)
    span = [{"kind": "pairarc", "c": -1, "t0": 1.0, "t1": 1.4, "n": 2, "times": [1.0, 1.4]}]
    both = [nt(1.0, 0, 1, 0, 1), nt(1.0, 1, 2, 0, 1), nt(1.4, 0, 1, 1, 0), nt(1.4, 1, 2, 1, 0)]
    one = [nt(1.0, 1, 2, 0, 1), nt(1.4, 0, 1, 1, 0), nt(1.4, 1, 2, 1, 0)]
    got2 = sorted(s["c"] for s in E.make_arcs(both, a, 120.0, "Hard", random.Random(1), span))
    got1 = E.make_arcs(one, a, 120.0, "Hard", random.Random(1), span)
    if got2 != [0, 1]:
        fails.append(f"pair arcs: a word sung twice with both sabers on both words got arcs for {got2}, not both sabers")
    if got1:
        fails.append(f"pair arcs: one saber alone on the first word still got a pair arc ({[s['c'] for s in got1]})")
    # an arced burst (left hand, 2.0-2.3-2.45-2.7 s) whose first link goes (a block in its way): its second link,
    # left alone, goes too, the third staying linked to it... unless that one goes as well; a long arc beside it stays
    run_ = [nt(2.0, 0, 1, 0, 1), nt(2.3, 0, 1, 1, 0), nt(2.45, 0, 1, 0, 1), nt(2.7, 0, 1, 1, 0), nt(4.0, 0, 1, 0, 1)]
    def lk(t0, t1, c=0):
        return {"b": round(t0 * 2.0, 4), "c": c, "x": 1, "y": 0, "d": 1, "tb": round(t1 * 2.0, 4), "tx": 1, "ty": 0, "tc": 0}
    l1, l2, l3, lng = lk(2.0, 2.3), lk(2.3, 2.45), lk(2.45, 2.7), lk(2.7, 4.0)
    for name, arcs_, gone_, want in (("the first link gone", [l1, l2, l3], [l1], []),
                                     ("the middle link gone", [l1, l2, l3], [l2], [l1, l3]),
                                     ("the first two gone", [l1, l2, l3], [l1, l2], [l3]),
                                     ("a long arc after a gone link", [l3, lng], [l3], []),
                                     ("nothing gone", [l1, l2, l3], [], [])):
        got = E.run_orphans(run_, arcs_, {id(x) for x in gone_})
        if got != {id(x) for x in want}:
            fails.append(f"pair arcs: an arced burst with {name} leaves {len(got)} lone links going, not {len(want)}")
    print("pair arcs: both sabers or none; an arced burst's link left alone goes" if not fails else "pair arcs: FAILED")
    return fails


def voice_arc_keep_checks() -> list[str]:
    """A voice arc lives through the passes after placing (made up): choreo.arc_lands takes an arc as
    elements.make_arcs does (the hand's arrow where it starts, its next block an arrow or a dot, in
    time; a sung ending's near where the singing stops) and arcs_landing finds those that land; a dot
    takes a voice arc, the arc coming into it the other way from its start (the wiki: on a dot an arc
    follows the parity); smooth_turns turns the hand's cut before a voice arc's start rather than dot
    it, never one of the song's most important hits; a sung ending whose start gave way to the hook's
    doubles reaches back to the first of them, its arc from the last (the audit judges it so)."""
    import random
    import types
    from unittest import mock
    import audit
    import choreo
    import elements as E
    import placement as P
    from bsmap import Note
    fails = []
    sp = {"kind": "arc", "t0": 10.0, "t1": 11.0}
    tail = {"kind": "arc", "t0": 10.0, "t1": 11.0, "tail": True}
    blk = lambda *xs: [(t, c, 1, 0, d) for t, c, d in xs]  # noqa: E731
    for name, s_, b_, want in (("lands", sp, blk((10.0, 0, 1), (11.0, 0, 0)), True),
                               ("starts on a dot", sp, blk((10.0, 0, 8), (11.0, 0, 0)), False),
                               ("lands on a dot", sp, blk((10.0, 0, 1), (11.0, 0, 8)), True),
                               ("lands too soon", sp, blk((10.0, 0, 1), (10.3, 0, 0)), False),
                               ("lands past its slack", sp, blk((10.0, 0, 1), (11.7, 0, 0)), False),
                               ("the other hand's block", sp, blk((10.0, 0, 1), (11.0, 1, 0)), False),
                               ("an ending's, 0.4 s before the singing stops", tail, blk((10.0, 0, 1), (10.6, 0, 0)), False),
                               ("an ending's, 0.3 s before", tail, blk((10.0, 0, 1), (10.7, 0, 0)), True),
                               ("an ending's, 0.45 s after", tail, blk((10.0, 0, 1), (11.45, 0, 0)), False),
                               # (its hit planned 0.2 s before the singing stops: no sooner than 0.35 s before the stop)
                               ("an ending's, 0.45 s before the stop", {**tail, "stop": 11.2}, blk((10.0, 0, 1), (10.75, 0, 0)), False),
                               ("an ending's, 0.3 s before the stop", {**tail, "stop": 11.2}, blk((10.0, 0, 1), (10.9, 0, 0)), True),
                               ("an ending's, on a hook past the stop", {**tail, "t1": 11.6, "stop": 11.0}, blk((10.0, 0, 1), (11.6, 0, 0)), True),
                               ("an ending's, 0.7 s past the stop", {**tail, "stop": 10.7}, blk((10.0, 0, 1), (11.4, 0, 0)), False),
                               # (a held note's no sooner than 0.15 s before it ends, as the audit; a lead's phrase any time)
                               ("a held note's, 0.22 s before it ends", sp, blk((10.0, 0, 1), (10.78, 0, 0)), False),
                               ("a held note's, 0.1 s before it ends", sp, blk((10.0, 0, 1), (10.9, 0, 0)), True),
                               ("a lead's phrase's, 0.5 s before it ends", {**sp, "lead": True}, blk((10.0, 0, 1), (10.5, 0, 0)), True)):
        if choreo.arc_lands(s_, 0, b_) != want:
            fails.append(f"voice arcs kept: arc_lands wrong where an arc {name} (want {want})")
    nts = [Note(20.0, 1, 0, 0, 1, 0, 10.0), Note(22.0, 1, 1, 0, 0, 0, 11.0),
           Note(20.0, 2, 0, 1, 8, 0, 10.0), Note(22.0, 2, 1, 1, 0, 0, 11.0)]
    s0, s1 = {"kind": "arc", "t0": 10.0, "t1": 11.0, "c": 0}, {"kind": "arc", "t0": 10.0, "t1": 11.0, "c": 1}
    s2 = {"kind": "chain", "t0": 10.0, "t1": 11.0, "c": 0}
    if choreo.arcs_landing(nts, [s0, s1, s2]) != {id(s0)}:
        fails.append("voice arcs kept: arcs_landing does not find just the arc that lands")
    # arcs_flowing: of those, the ones that start and land on opposite swings (a landing dot flows too); a start
    # turned so it lands on the same swing breaks the arc (replay_bars undoes a copy that does it)
    for land_d, want in ((0, True), (8, True), (1, False), (7, False)):
        nts2 = [Note(20.0, 1, 0, 0, 1, 0, 10.0), Note(22.0, 1, 1, 0, land_d, 0, 11.0)]
        if (id(s0) in choreo.arcs_flowing(nts2, [s0])) != want:
            fails.append(f"voice arcs kept: arcs_flowing takes an arc from a down cut to a block {land_d} as "
                         f"{'flowing' if not want else 'broken'}")
    # a dot where a voice arc lands: the arc comes into it the other way from its start; none from a dot
    a = types.SimpleNamespace(voice=object(), lyrics=[(0.0, "sema tolu", 9.0)])
    for head_d, land_d, want in ((1, 8, [(0, 1, 0)]), (6, 8, [(0, 6, 5)]), (8, 0, []), (1, 0, [(0, 1, 0)])):
        notes = [Note(2.0, 1, 0, 0, head_d, 0, 1.0), Note(4.0, 1, 0, 0, land_d, 0, 2.0), Note(6.0, 3, 0, 1, 1, 0, 3.0)]
        got = [(s_["c"], s_["d"], s_["tc"]) for s_ in E.make_arcs(notes, a, 120.0, "Hard", random.Random(1),
                                                                  [{"kind": "arc", "c": 0, "t0": 1.0, "t1": 2.0, "n": 1}])]
        if got != want or notes[1].d != land_d:
            fails.append(f"voice arcs kept: a voice arc from a cut {head_d} to a block {land_d}: {got} (want {want}), "
                         f"the block now {notes[1].d}")
    # ... a held note's arc lands no sooner than 0.15 s before the note ends (the hand's block 0.22 s before: none)
    for land_t, want in ((1.78, 0), (1.9, 1)):
        notes = [Note(2.0, 1, 0, 0, 1, 0, 1.0), Note(land_t * 2.0, 1, 0, 0, 0, 0, land_t), Note(6.0, 3, 0, 1, 1, 0, 3.0)]
        got = E.make_arcs(notes, a, 120.0, "Hard", random.Random(1), [{"kind": "arc", "c": 0, "t0": 1.0, "t1": 2.0, "n": 1}])
        if len(got) != want:
            fails.append(f"voice arcs kept: a held note's arc landing {2.0 - land_t:.2f} s before it ends: {len(got)} arcs "
                         f"(want {want})")
    # smooth_turns: the hand's cut before a voice arc's start turns (a left cut) rather than the start
    # become a dot; not when that cut is one of the most important hits

    def cube(t, x, y, c, d):
        n = Note(round(t * 2.0, 4), x, y, c, d)
        n.t = t
        return n
    for mode, want in (("none", [0, 1, 8]), ("keep", [0, 2, 1]), ("keep+must", [0, 1, 8])):
        ns = [cube(9.0, 1, 0, 0, 0), cube(9.5, 1, 0, 0, 1), cube(10.1, 1, 0, 0, 1), cube(10.1, 0, 0, 1, 1)]
        P.smooth_turns(ns, "Expert", 16.0, frozenset({id(ns[2])}) if mode != "none" else frozenset(),
                       frozenset({id(ns[1])}) if mode == "keep+must" else frozenset())
        if [n.d for n in ns[:3]] != want:
            fails.append(f"voice arcs kept: smooth_turns ({mode}) left the hand's cuts {[n.d for n in ns[:3]]}, not {want}")
    # one of the most important hits (a shout's down double) right after the same hand cut down: its cut stays
    # and the hand's cut before it turns (until 1.9.0 the shout's block became a dot)
    for diff in ("Expert", "Easy"):
        ns = [cube(9.0, 1, 0, 0, 0), cube(9.5, 1, 0, 0, 1), cube(10.1, 1, 0, 0, 1), cube(10.1, 2, 0, 1, 1)]
        P.smooth_turns(ns, diff, 16.0, frozenset(), frozenset({id(ns[2]), id(ns[3])}))
        if [n.d for n in ns] != [0, 2, 1, 1]:
            fails.append(f"voice arcs kept: smooth_turns ({diff}) left a shout's double after a down cut as "
                         f"{[n.d for n in ns]}, not [0, 2, 1, 1] (its cut kept, the cut before turned)")
    # a hook word's arc against an ending's whole reach (from the first hook it gave way to)
    if not P.hook_in_ending(4.7, 4.9, [(4.7, 6.6)]) or P.hook_in_ending(4.7, 4.9, [(5.0, 6.6)]):
        fails.append("voice arcs kept: a hook word's arc not judged against the sung ending's whole reach")
    # the audit: an ending (5.0-6.6) whose start gave way to the hook's doubles at 4.7 and 5.4 has its arc
    # from the last of them; the first one's hook word is the ending's (by design, no arc of its own)
    hop = 0.01
    onsets = np.array([4.7, 5.0, 5.4, 6.0, 6.6])
    vo = types.SimpleNamespace(onsets=onsets, rms=np.ones(1000), frame=lambda t: int(round(t / hop)))
    voice = types.SimpleNamespace(a=vo, holds=[])
    au = types.SimpleNamespace(onsets=onsets, hook_words={"kolu"}, duration=10.0, lead=None, phrase_stretches=None)
    lyr = [(4.0, "teva kolu oh", 6.8)]
    with mock.patch.object(P, "line_end_phrases", lambda a_: [[{"t": 5.0, "end": 6.0, "exclaim": True}, {"t": 6.0, "end": 6.6}]]), \
            mock.patch.object(P, "line_end_arcs", lambda a_, **k_: [(5.0, 6.6)]), \
            mock.patch.object(P, "hook_word_times", lambda lyr_, hooks: [4.7]), \
            mock.patch.object(P, "hook_word_spans", lambda a_, ts: [{"kind": "arc", "t0": t, "t1": t + 0.2, "n": 1} for t in ts]), \
            mock.patch.object(P, "word_attack", lambda a_, t: t), mock.patch.object(P, "voice_spans", lambda *a_, **k_: []), \
            mock.patch.object(P, "_voice_start", lambda a_, t: None), mock.patch.object(E, "flow_fit", lambda *a_: 0.0):
        ctx = audit.Context(au, voice, lyr)
        dbl = [Note(0.0, 1, 0, 0, 1, 0, 4.7), Note(0.0, 2, 0, 1, 1, 0, 4.7), Note(0.0, 1, 0, 0, 1, 0, 5.4),
               Note(0.0, 2, 0, 1, 1, 0, 5.4), Note(0.0, 1, 1, 0, 0, 0, 6.6), Note(0.0, 2, 1, 1, 0, 0, 6.0)]
        issues, by_design = audit.level_items(ctx, dbl, [(5.4, 0, 6.6)], "Hard")
        bad = [i["text"] for k in ("arcs that do not fit the voice", "sung line endings with no arcs",
                                   "hook words sung on with no arc") for i in issues[k]]
        if bad or not any("into a line's sung ending" in x for x in by_design):
            fails.append(f"voice arcs kept: the audit does not take a sung ending's arc from the last hook it gave "
                         f"way to: {bad} {by_design}")
    # an ending whose first hit neither hand can cut (both cut a double just before it): its arc starts on
    # that double. The hand: an arrow, not already in another arc, on its own side of the track first
    lt, ld, lxy = {0: 9.8, 1: 9.8}, {0: 1, 1: 1}, {0: (1, 0), 1: (2, 0)}
    arc_ = {"kind": "arc", "c": 0, "t0": 9.0, "t1": 9.8}
    for name, args_, want in (("a double 0.2 s before", (10.0, lt, ld, lxy, [], 0.27), 0),
                              ("the left hand off its side", (10.0, lt, ld, {0: (2, 0), 1: (3, 0)}, [], 0.27), 1),
                              ("the left hand's block a dot", (10.0, lt, {0: 8, 1: 1}, lxy, [], 0.27), 1),
                              ("the left hand's block an arc's landing", (10.0, lt, ld, lxy, [arc_], 0.27), 1),
                              ("both blocks dots", (10.0, lt, {0: 8, 1: 8}, lxy, [], 0.27), None),
                              ("no double (the hands cut apart)", (10.0, {0: 9.8, 1: 9.6}, ld, lxy, [], 0.27), None),
                              ("a double longer ago than a hand's gap", (10.0, lt, ld, lxy, [], 0.15), None)):
        got = P.ending_double_head(*args_)
        if got != want:
            fails.append(f"voice arcs kept: an ending's first hit after {name}: its arc from hand {got}, not {want}")
    # an ending starting between a dance figure's counts: played, first by a hand whose next pose is a dot
    for ok_, need_, want in (({0: True, 1: True}, {0: None, 1: "fore"}, [0]),
                             ({0: True, 1: True}, {0: "fore", 1: "back"}, [0, 1]),
                             ({0: False, 1: True}, {0: None, 1: None}, [1]),
                             ({0: False, 1: False}, {0: None, 1: None}, [])):
        if P.ending_between_hands(ok_, need_) != want:
            fails.append(f"voice arcs kept: an ending's first hit between a figure's counts (free {ok_}, next pose "
                         f"needs {need_}): hands {P.ending_between_hands(ok_, need_)}, not {want}")
    # the audit takes such an arc: an ending (5.0-6.6) after a double (down and up, not the same way) 0.25 s
    # before it, its arc from there; from a double 0.6 s before (past ENDING_GIVE_MAX_S) it does not
    au2 = types.SimpleNamespace(onsets=onsets, hook_words=set(), duration=10.0, lead=None, phrase_stretches=None)
    with mock.patch.object(P, "line_end_phrases", lambda a_: [[{"t": 5.0, "end": 6.0, "exclaim": True}, {"t": 6.0, "end": 6.6}]]), \
            mock.patch.object(P, "line_end_arcs", lambda a_, **k_: [(5.0, 6.6)]), \
            mock.patch.object(P, "hook_word_times", lambda lyr_, hooks: []), \
            mock.patch.object(P, "hook_word_spans", lambda a_, ts: []), \
            mock.patch.object(P, "word_attack", lambda a_, t: t), mock.patch.object(P, "voice_spans", lambda *a_, **k_: []), \
            mock.patch.object(P, "_voice_start", lambda a_, t: None), mock.patch.object(E, "flow_fit", lambda *a_: 0.0):
        ctx = audit.Context(au2, voice, [(4.0, "sema vani oh", 6.8)])
        for tb, want_ok in ((4.75, True), (4.4, False)):
            pre = [Note(0.0, 1, 0, 0, 1, 0, tb), Note(0.0, 2, 0, 1, 0, 0, tb), Note(0.0, 1, 1, 0, 0, 0, 6.6),
                   Note(0.0, 2, 1, 1, 1, 0, 5.6)]
            issues, _ = audit.level_items(ctx, pre, [(tb, 0, 6.6)], "Hard")
            bad = [i["text"] for k in ("arcs that do not fit the voice", "sung line endings with no arcs") for i in issues[k]]
            if bool(bad) == want_ok:
                fails.append(f"voice arcs kept: the audit {'refuses' if want_ok else 'takes'} a sung ending's arc from the "
                             f"double {5.0 - tb:.2f} s before it: {bad}")
        # an arc over the ending from just before its start (its head put on the beat before the first syllable),
        # covering it to its end: the ending has its arc (until 1.9.0 only one starting 0.15 s before or later
        # counted for how far the arcs reach, and two hands' arcs side by side counted twice for how much)
        for arcs_, want_end in (([(4.84, 0, 6.5)], False), ([(5.0, 0, 5.6), (5.0, 1, 5.6), (6.2, 0, 6.6)], True)):
            pre = [Note(0.0, 1, 0, 0, 1, 0, 4.84), Note(0.0, 1, 0, 0, 0, 0, 6.5), Note(0.0, 2, 1, 1, 1, 0, 5.0),
                   Note(0.0, 1, 1, 0, 0, 0, 5.0), Note(0.0, 2, 0, 1, 0, 0, 5.6), Note(0.0, 1, 0, 0, 1, 0, 5.6),
                   Note(0.0, 1, 0, 0, 1, 0, 8.0), Note(0.0, 2, 0, 1, 1, 0, 8.0)]       # (not the song's final hit)
            issues, _ = audit.level_items(ctx, pre, arcs_, "Hard")
            if bool(issues["sung line endings with no arcs"]) != want_end:
                fails.append(f"voice arcs kept: the audit judges an ending (5.0-6.6) with arcs {arcs_} as "
                             f"{'covered' if not issues['sung line endings with no arcs'] else 'not covered'}")
        # ... and an ending's own arc from a block 0.12 s before its first syllable (the beat before it, the singer
        # a little late) fits it, as its own arc (until 1.9.0: "no held note there"); from 0.2 s before it does not
        for th_, want_fit in ((4.88, True), (4.8, False)):
            pre = [Note(0.0, 1, 0, 0, 1, 0, th_), Note(0.0, 1, 0, 0, 0, 0, 6.6), Note(0.0, 2, 0, 1, 1, 0, 5.4),
                   Note(0.0, 2, 0, 1, 0, 0, 6.0), Note(0.0, 1, 0, 0, 1, 0, 8.0), Note(0.0, 2, 0, 1, 1, 0, 8.0)]
            issues, _ = audit.level_items(ctx, pre, [(th_, 0, 6.6)], "Hard")
            if bool(issues["arcs that do not fit the voice"]) == want_fit:
                fails.append(f"voice arcs kept: the audit {'refuses' if want_fit else 'takes'} a sung ending's own arc from "
                             f"{5.0 - th_:.2f} s before it: {[i['text'] for i in issues['arcs that do not fit the voice']]}")
    print("voice arcs kept: arc_lands and arcs_landing as make_arcs takes an arc; on a dot by the flow; smooth_turns "
          "keeps an arc's start, never turning a must hit; an ending's reach from its first hook, its arc from the last; "
          "an ending's first hit never left out, its arc from the double before it when no hand is free; a shout's cut never turned"
          if not fails else "voice arcs kept: FAILED")
    return fails


def template_line_checks() -> list[str]:
    """The chorus template's words (the hook word sung again, echo words) are placed after a hook in a
    known line only where that line sings them after it: a one-word line ("Dolo!") gets no second hook
    word right after it, which made it a word sung twice and took its shout out of the powerful doubles;
    a hook found where no line is keeps them all."""
    import placement as P
    fails = []
    hooks = {"dolo"}
    lyr = [(10.0, "Dolo sema vani", 13.0), (13.5, "Dolo", 14.5), (16.0, "dolo dolo tani", 19.0)]
    hits = [10.1, 13.6, 16.1, 16.4, 30.0]
    stamps = [("sema", 0.6, False), ("dolo", 0.25, True)]
    want = {10.1: [("sema", 0.6, False)], 13.6: [], 16.1: [("dolo", 0.25, True)], 16.4: [],
            30.0: [("dolo", 0.25, True), ("sema", 0.6, False)]}
    for h, w in want.items():
        got = P.stamps_in_line(stamps, P.line_words_after(h, lyr, hooks, hits), hooks)
        if got != w:
            fails.append(f"template: after the hook at {h} s the line's words placed are {got}, not {w}")
    # a word with an apostrophe is one word, as the aligner reads it ("ka'vo")
    lyr2 = [(20.0, "Dolo ka'vo sema", 23.0)]
    got = P.stamps_in_line([("ka'vo", 0.4, False), ("sema", 0.8, False)], P.line_words_after(20.1, lyr2, hooks, [20.1]), hooks)
    if got != [("ka'vo", 0.4, False), ("sema", 0.8, False)]:
        fails.append(f"template: an echo word with an apostrophe left out of its line: {got}")
    print("template: a known line gets only the words it sings after its hook" if not fails else "template: FAILED")
    return fails


def _checkers_r1_env(tmp: Path, name: str):
    """A temporary LOCALAPPDATA (the voice cache) for one test: (set, restore)."""
    import os
    env = os.environ.get("LOCALAPPDATA")

    def restore():
        if env is None:
            os.environ.pop("LOCALAPPDATA", None)
        else:
            os.environ["LOCALAPPDATA"] = env
    os.environ["LOCALAPPDATA"] = str(tmp / name)
    return restore


def _checkers_r1_info(folder: Path, edit) -> None:
    """Change a test song's Info.dat (edit(info) changes it in place)."""
    info = json.loads((folder / "Info.dat").read_text(encoding="utf-8"))
    edit(info)
    (folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")


def _checkers_r1_json(fn, *args) -> tuple:
    """(what fn(*args) returned or the exception it raised, its output read as JSON or None)."""
    import contextlib
    import io
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            got = fn(*args)
    except BaseException as e:  # noqa: BLE001  (a stop is the finding: SystemExit included)
        got = e
    try:
        return got, json.loads(out.getvalue())
    except ValueError:
        return got, None


def checkers_r1_carry_parts_checks(tmp: Path) -> list[str]:
    """vocals.carry_over keeps the separated parts' sound features for the moved audio (carry_parts): a
    lead-in's audio (or upgrade_song's, louder) keeps the parts its levels were built on, each frame and
    onset moved and the loudness as the new audio's. Until 1.9.1 they were left behind, and check.py then
    heard none of the hits the mix buries. Made-up parts in a temporary cache."""
    import vocals
    fails = []
    restore = _checkers_r1_env(tmp, "appdata-carry-parts")
    try:
        rng = np.random.default_rng(11)
        old, new, cut = tmp / "carry-old.wav", tmp / "carry-new.wav", tmp / "carry-cut.wav"
        for p, s in ((old, 3.0), (new, 3.5), (cut, 2.75)):
            sf.write(str(p), (rng.standard_normal(int(s * SR)) * 0.05).astype(np.float32), SR)
        hop = 512 / SR
        n = 1 + 3 * SR // 512
        flux = np.linspace(0, 1, n).astype(np.float16)
        vocals.cache_dir().mkdir(parents=True, exist_ok=True)
        np.savez_compressed(vocals.cache_dir() / f"{vocals._crc(old)}.parts.npz", hop_s=np.float32(hop),
                            drums_flux=flux, drums_tonal=np.zeros(n, np.float16), drums_level=np.full(n, 0.1, np.float32),
                            drums_onsets=np.array([0.1, 1.0, 2.9], np.float32), other_flux=np.zeros(n, np.float16),
                            other_tonal=np.ones(n, np.float16), other_level=np.full(n, 0.05, np.float32),
                            other_onsets=np.array([1.5], np.float32), other_midi=np.full(n, 60.0, np.float16))
        vocals.carry_over(old, new, 0.5, 3.5, gain_db=6.0)        # (a lead-in of 0.5 s, the audio 6 dB louder)
        got = vocals.cached_parts(new)
        if not got:
            fails.append("carry parts: a lead-in left the separated parts behind (none kept for the new audio)")
        else:
            k = int(round(0.5 / hop))
            d, o = got["drums"], got["other"]
            if not np.allclose(d.onsets, [0.6, 1.5, 3.4], atol=1e-4):
                fails.append(f"carry parts: the drums' onsets not moved with the lead-in: {list(d.onsets)}")
            if abs(len(d.flux) - (1 + int(3.5 / hop))) > 1 or d.flux[:k].any() or abs(float(d.flux[k + 10]) - float(flux[10])) > 2e-3:
                fails.append("carry parts: the frames not moved with the lead-in, or not cut to the new audio's length")
            if abs(float(d.level[k + 5]) / 0.1 - 10 ** (6 / 20)) > 0.01 or float(d.level[:k].max()) != 0.0:
                fails.append(f"carry parts: the parts' loudness not as the louder audio's ({float(d.level[k + 5]):.4f})")
            if o.midi is None or not np.isnan(o.midi[:k]).all() or not np.allclose(o.midi[k:k + 20], 60.0):
                fails.append("carry parts: the pitch track not moved with its frames")
        vocals.carry_over(old, cut, -0.25, 2.75)                    # (silence cut at the start)
        got = vocals.cached_parts(cut)
        if not got or not np.allclose(got["drums"].onsets, [0.75, 2.65], atol=1e-4):
            fails.append(f"carry parts: cut at the start, the onsets are {None if not got else list(got['drums'].onsets)}")
    finally:
        restore()
    print("carry parts: moved audio keeps its separated parts, moved and as loud" if not fails else "carry parts: FAILED")
    return fails


def checkers_r1_audit_one_saber_checks(tmp: Path) -> list[str]:
    """audit.py judges a One Saber level by the blocks' timing only: the voice's rules (a shout's down
    double, arcs on held notes) are a two-hand level's, and no fixer follows the voice in one. Until 1.9.1
    each shout of a One Saber level was an item no fixer could clear. Made-up song, the voice stood in for."""
    import types
    from unittest import mock
    import audit
    import elements as E
    import placement as P
    fails = []
    hop = 0.01
    onsets = np.array([2.0, 4.0, 8.0])
    vo = types.SimpleNamespace(onsets=onsets, rms=np.ones(1200), frame=lambda t: int(round(t / hop)))
    voice = types.SimpleNamespace(a=vo, holds=[])
    a = types.SimpleNamespace(onsets=onsets, hook_words=set(), duration=12.0, lead=None, phrase_stretches=None)
    lyr = [(1.5, "kesu tava lemi", 3.5), (8.0, "Yoma!", 8.6)]
    rows = [(4.0, 1, 0, 1, 1), (8.0, 2, 0, 1, 1), (16.0, 1, 0, 1, 0)]     # (blue only; the shout at 8 s cut by one hand)
    f = tmp / "audit-one-saber" / "Self Test - One Saber"
    _mini_song(f, {"Hard": ("HardStandard.dat", _v3(rows))})
    _checkers_r1_info(f, lambda i: i["_difficultyBeatmapSets"].append({"_beatmapCharacteristicName": "OneSaber", "_difficultyBeatmaps": [
        {"_difficulty": "Hard", "_difficultyRank": 5, "_beatmapFilename": "HardOneSaber.dat", "_noteJumpMovementSpeed": 16.0,
         "_noteJumpStartBeatOffset": 0.0}]}))
    (f / "HardOneSaber.dat").write_text(json.dumps(_v3(rows)), encoding="utf-8")
    with mock.patch.object(P, "line_end_phrases", lambda a_: []), mock.patch.object(P, "line_end_arcs", lambda a_, **k_: []), \
            mock.patch.object(P, "hook_word_times", lambda lyr_, hooks: []), \
            mock.patch.object(P, "hook_word_spans", lambda a_, ts: []), mock.patch.object(P, "word_attack", lambda a_, t: t), \
            mock.patch.object(P, "voice_spans", lambda *a_, **k_: []), \
            mock.patch.object(P, "_voice_start", lambda a_, t: 8.0 if abs(t - 8.0) < 0.01 else None), \
            mock.patch.object(E, "flow_fit", lambda *a_: 0.0), mock.patch.object(audit, "level_arcs", lambda song_, lv_: []), \
            mock.patch.object(audit, "song_context", lambda folder_, song_, source_=None: audit.Context(a, voice, lyr)):
        got, out = _checkers_r1_json(lambda: audit.audit(f, as_json=True))
    lv = (out or {}).get("levels", {})
    shouts = {k: len(v["issues"].get("shouts with no down double", [])) for k, v in lv.items()}
    if shouts.get("Standard/Hard") != 1:
        fails.append(f"audit one saber: the two-hand level's shout with no down double not listed ({shouts}, {got!r})")
    if shouts.get("OneSaber/Hard") != 0:
        fails.append(f"audit one saber: a One Saber level held to the two-hand rules: its shout listed ({shouts})")
    print("audit one saber: a One Saber level gets the timing checks only" if not fails else "audit one saber: FAILED")
    return fails


def checkers_r1_corpus_checks(tmp: Path) -> list[str]:
    """analyze_corpus.py learns the ranges from a folder of human levels; until 1.9.1 a level's
    characteristic, a text column, was taken for a measure and stopped every run. Made-up levels, no audio."""
    import analyze_corpus as AC
    fails = []
    lib = tmp / "corpus-lib"
    rows = _beat_rows(2, 60)
    _mini_song(lib / "Self Test - Corpus A", {"Hard": ("HardStandard.dat", _v3(rows[::2])), "Expert": ("ExpertStandard.dat", _v3(rows))})
    _mini_song(lib / "Self Test - Corpus B", {"Normal": ("NormalStandard.dat", _v3(rows[::3])), "Expert": ("ExpertStandard.dat", _v3(rows))})
    out = tmp / "corpus-out"
    argv = sys.argv
    sys.argv = ["analyze_corpus.py", str(lib), "--out", str(out), "--no-audio"]
    try:
        got, _ = _checkers_r1_json(AC.main)
    finally:
        sys.argv = argv
    try:
        stats = json.loads((out / "corpus-stats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stats = {}
    ex = stats.get("difficulty", {}).get("Expert", {})
    if isinstance(got, BaseException) or not ex.get("sps") or "characteristic" in ex or not (out / "ladders.csv").exists():
        fails.append(f"corpus: analyze_corpus.py gave no ranges ({got!r}; Expert: {sorted(ex)[:5]})")
    print("corpus: analyze_corpus.py learns its ranges" if not fails else "corpus: FAILED")
    return fails


def checkers_r1_rate_checks(tmp: Path) -> list[str]:
    """difficulty.py rate names a level too small to rate (one block) and goes on with the rest; until 1.9.1
    it stopped there. Made-up levels."""
    import difficulty
    fails = []
    f = tmp / "rate-small" / "Self Test - One Block"
    _mini_song(f, {"Easy": ("EasyStandard.dat", _v3([(4.0, 1, 0, 0, 1)])), "Hard": ("HardStandard.dat", _v3(_beat_rows(2, 40)))})
    import contextlib
    import io
    argv, out = sys.argv, io.StringIO()
    sys.argv = ["difficulty.py", "rate", str(f)]
    try:
        with contextlib.redirect_stdout(out):
            difficulty.main()
        err = None
    except Exception as e:  # noqa: BLE001
        err = e
    finally:
        sys.argv = argv
    lines = out.getvalue().splitlines()
    if err is not None or not any(x.startswith("Easy") and "not rated" in x for x in lines) \
            or not any(x.startswith("Hard") and " rated " in x for x in lines):
        fails.append(f"rate: a one-block level stopped the ratings ({err!r}; {lines})")
    print("rate: a level too small to rate is named, the others rated" if not fails else "rate: FAILED")
    return fails


def checkers_r1_v2_tempo_checks(tmp: Path) -> list[str]:
    """A v2 level's own tempo changes (an event of type 100, the tempo in _floatValue) time its blocks, as
    the game plays them; until 1.9.1 a v2 level was timed at the song's one BPM. Made-up level."""
    fails = []
    lv = {"_version": "2.6.0", "_obstacles": [],
          "_notes": [{"_time": b, "_lineIndex": 1, "_lineLayer": 0, "_type": 0, "_cutDirection": 1} for b in (4, 8, 16, 20)],
          "_events": [{"_time": 16, "_type": 100, "_value": 0, "_floatValue": 60.0}, {"_time": 2, "_type": 1, "_value": 1}]}
    song = _mini_song(tmp / "v2-tempo" / "Self Test - Two Tempos", {"Hard": ("HardStandard.dat", lv)})
    got = [round(n.t, 3) for n in song.levels[0].notes]
    if got != [2.0, 4.0, 8.0, 12.0]:
        fails.append(f"v2 tempo: blocks at beats 4, 8, 16 and 20, the tempo halved at beat 16, play at {got} s (not 2, 4, 8, 12)")
    print("v2 tempo: a v2 level's tempo changes time its blocks" if not fails else "v2 tempo: FAILED")
    return fails


def checkers_r1_v2_free_wall_checks() -> list[str]:
    """A v2.6 free wall (type 2) stands at its own row with its own height; until 1.9.1 it was read as a
    crouch wall. Made-up walls."""
    from bsmap import parse_beatmap
    fails = []
    obs = [{"_time": 4, "_lineIndex": 1, "_type": 2, "_duration": 1, "_width": 1, "_lineLayer": 1, "_height": 2},
           {"_time": 8, "_lineIndex": 0, "_type": 0, "_duration": 1, "_width": 1},
           {"_time": 9, "_lineIndex": 0, "_type": 1, "_duration": 1, "_width": 4}]
    _, _, _, walls, _, _, _ = parse_beatmap({"_version": "2.6.0", "_notes": [], "_obstacles": obs, "_events": []})
    got = [(w.y, w.h) for w in walls]
    if got != [(1, 2), (0, 5), (2, 3)]:
        fails.append(f"v2 free walls: a free wall, a full wall and a crouch wall read as (row, height) {got}")
    print("v2 free walls: a free wall keeps its row and height" if not fails else "v2 free walls: FAILED")
    return fails


def checkers_r1_no_file_name_checks(tmp: Path) -> list[str]:
    """A level entry naming no file (empty, or no name at all) is a missing level file to check.py, and the
    song's other levels load; until 1.9.1 the song folder was read as the level and every tool stopped."""
    from bsmap import load_song as load
    fails = []
    f = tmp / "no-file-name" / "Self Test - No Name"
    _mini_song(f, {"Hard": ("HardStandard.dat", _v3(_beat_rows(2, 20)))})
    _checkers_r1_info(f, lambda i: i["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"].extend([
        {"_difficulty": "Expert", "_difficultyRank": 7, "_beatmapFilename": "", "_noteJumpMovementSpeed": 16.0},
        {"_difficulty": "ExpertPlus", "_difficultyRank": 9, "_noteJumpMovementSpeed": 16.0}]))
    try:
        got = [lv.difficulty for lv in load(f).levels]
    except Exception as e:  # noqa: BLE001
        got = repr(e)
    if got != ["Hard"]:
        fails.append(f"no file name: the song's levels read as {got}")
    rc, out = _checkers_r1_json(check.main, [str(f), "--json", "--no-audio"])
    named = sorted(p.split(":")[0] for p in (out or {}).get("info_problems", []) if "missing level file" in p)
    if named != ["Expert", "ExpertPlus"]:
        fails.append(f"no file name: check.py's missing level files {named} ({rc!r})")
    f4 = tmp / "no-file-name" / "Self Test - No Name Four"                      # (the same in a v4 Info.dat)
    f4.mkdir(parents=True)
    (f4 / "HardStandard.dat").write_text(json.dumps(_v3(_beat_rows(2, 20))), encoding="utf-8")
    (f4 / "Lights.dat").write_text(json.dumps({"version": "4.0.0"}), encoding="utf-8")

    def entry(d: str, **k) -> dict:
        return {"characteristic": "Standard", "difficulty": d, "noteJumpMovementSpeed": 16.0, "lightshowDataFilename": "Lights.dat", **k}
    (f4 / "Info.dat").write_text(json.dumps({"version": "4.0.1", "song": {"title": "No Name Four", "author": "Self Test"},
                                             "audio": {"songFilename": "song.egg", "bpm": BPM}, "difficultyBeatmaps": [
                                                 entry("Hard", beatmapDataFilename="HardStandard.dat"),
                                                 entry("Expert", beatmapDataFilename=""), entry("ExpertPlus")]}), encoding="utf-8")
    try:
        got = [lv.difficulty for lv in load(f4).levels]
    except Exception as e:  # noqa: BLE001
        got = repr(e)
    if got != ["Hard"]:
        fails.append(f"no file name: a v4 song's levels read as {got}")
    rc, out = _checkers_r1_json(check.main, [str(f4), "--json", "--no-audio"])
    named = sorted(p.split(":")[0] for p in (out or {}).get("info_problems", []) if "missing beatmapDataFilename" in p)
    if named != ["Expert", "ExpertPlus"]:
        fails.append(f"no file name: check.py's missing v4 level files {named} ({rc!r})")
    info = json.loads((f4 / "Info.dat").read_text(encoding="utf-8"))           # (and a blank tempo map's name: none)
    info["difficultyBeatmaps"], info["audio"]["audioDataFilename"] = info["difficultyBeatmaps"][:1], " "
    (f4 / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    try:
        got = [lv.difficulty for lv in load(f4).levels]
    except Exception as e:  # noqa: BLE001
        got = repr(e)
    if got != ["Hard"]:
        fails.append(f"no file name: a v4 song naming a blank tempo map read as {got}")
    print("no file name: an entry naming no file is a missing level file" if not fails else "no file name: FAILED")
    return fails


def checkers_r1_level_names_checks(tmp: Path) -> list[str]:
    """--levels takes a difficulty as the game names it (Expert+) or as the files do (ExpertPlus), and
    refuses a name that is neither; until 1.9.1 check.py and audit.py took "Expert+" for a level of that
    name and checked nothing. Made-up level."""
    import bsmap
    fails = []
    f = tmp / "level-names" / "Self Test - Names"
    _mini_song(f, {"ExpertPlus": ("ExpertPlusStandard.dat", _v3(_beat_rows(2, 20)))})
    for given in ("Expert+", "expertplus"):
        rc, out = _checkers_r1_json(check.main, [str(f), "--json", "--no-audio", "--levels", given])
        if [r.get("difficulty") for r in (out or {}).get("levels", [])] != ["ExpertPlus"]:
            fails.append(f"level names: check.py --levels {given} checked {[r.get('difficulty') for r in (out or {}).get('levels', [])]}")
    rc, out = _checkers_r1_json(check.main, [str(f), "--json", "--no-audio", "--levels", "Expert Plus Plus"])
    if not isinstance(rc, SystemExit) or rc.code != 2:
        fails.append(f"level names: check.py took an unknown difficulty ({rc!r})")
    try:
        ok = bsmap.level_names("Easy,Expert+ , HARD") == ["Easy", "ExpertPlus", "Hard"]
    except Exception:  # noqa: BLE001  (none in 1.9.0)
        ok = False
    if not ok:
        fails.append("level names: bsmap.level_names does not read the game's names")
    print("level names: --levels Expert+ checks Expert+" if not fails else "level names: FAILED")
    return fails


def checkers_r1_time_print_checks() -> list[str]:
    """A time just under a minute prints as the next minute (1:00.0), not 0:60.0, in every tool's own
    format and in an .lrc file's time tags. Until 1.9.1 the seconds were rounded after the minute was split off."""
    import align
    import audit
    import timing as TM
    fails = []
    import vocals
    got = [TM.mmss(59.96), audit.mmss(59.996), align.plain_lrc({"lines": [(59.996, "sema vani", 62.0)], "pauses": [119.999]})]
    if got != ["1:00.0", "1:00.00", "[01:00.00]sema vani\n[02:00.00]\n"]:
        fails.append(f"time print: {got}")
    shown = [getattr(m, "mmss", lambda t: None)(59.996) for m in (align, vocals)]      # (their command lines' times)
    if shown != ["1:00.00", "1:00.00"]:
        fails.append(f"time print: align.py and vocals.py print {shown}")
    print("time print: no 0:60" if not fails else "time print: FAILED")
    return fails


def checkers_r1_version_check_checks(tmp: Path) -> list[str]:
    """plugin_version.py ends in a line to act on whatever goes wrong: an http.client error (a connection
    dropped mid-answer) falls back to the marketplace's copy on this computer, and any fault in the check
    is an "unknown" line, never a traceback; its message says an installed copy is newer than the
    marketplace's newest, and names GitHub only for a marketplace on GitHub. Until 1.9.1 such an error
    stopped the check. No network: the reads are stood in for."""
    import http.client
    from unittest import mock
    import plugin_version as PV
    fails = []
    plugins = tmp / "claude-config-r1" / "plugins"
    root = plugins / "cache" / "mkt" / "bsm" / "1.2.0"
    (root / ".claude-plugin").mkdir(parents=True)
    (root / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "bsm", "version": "1.2.0"}), encoding="utf-8")
    (plugins / "installed_plugins.json").write_text(json.dumps({"version": 2, "plugins": {"bsm@mkt": [
        {"scope": "user", "installPath": str(root), "version": "1.2.0"}]}}), encoding="utf-8")
    clone = plugins / "marketplaces" / "mkt"
    (clone / "plugins" / "bsm" / ".claude-plugin").mkdir(parents=True)
    (clone / ".claude-plugin").mkdir(parents=True)
    (clone / ".claude-plugin" / "marketplace.json").write_text(
        json.dumps({"name": "mkt", "plugins": [{"name": "bsm", "source": "./plugins/bsm"}]}), encoding="utf-8")
    (clone / "plugins" / "bsm" / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "bsm", "version": "1.1.0"}),
                                                                               encoding="utf-8")

    def market(url: str) -> None:
        (plugins / "known_marketplaces.json").write_text(json.dumps({"mkt": {
            "source": {"source": "git", "url": url}, "installLocation": str(clone),
            "lastUpdated": "2026-01-01T00:00:00.000Z"}}), encoding="utf-8")

    def dropped(url: str) -> bytes:
        raise http.client.IncompleteRead(b"{\"name\"")
    market("https://github.com/someone/market.git")
    try:
        info = PV.check(root, dropped)
    except Exception as e:  # noqa: BLE001
        info = {"status": f"stopped: {e!r}"}
    if (info.get("status"), info.get("latest_from")) != ("up-to-date", "local"):
        fails.append(f"version check: a dropped answer from GitHub gave {info.get('status')} (not the local copy's answer)")
    elif "newer than 1.1.0" not in PV.message(info) or "GitHub could not be reached" not in PV.message(info):
        fails.append(f"version check: the message for a copy newer than the marketplace's: {PV.message(info)}")
    market("https://example.org/someone/market.git")                        # (a marketplace elsewhere: no GitHub)
    info = PV.check(root, dropped)
    if info.get("latest_from") != "local" or "GitHub" in PV.message(info):
        fails.append(f"version check: a marketplace not on GitHub, read from its copy: {PV.message(info)}")
    import contextlib
    import io
    out = io.StringIO()
    with mock.patch.object(PV, "check", side_effect=RuntimeError("made-up fault")):
        try:
            with contextlib.redirect_stdout(out):
                rc = PV.main([])
        except BaseException as e:  # noqa: BLE001  (the finding)
            rc = e
    if isinstance(rc, BaseException) or not out.getvalue().startswith("unknown:"):
        fails.append(f"version check: a fault in the check gave {rc!r}, {out.getvalue()[:60]!r} (not an unknown line)")
    print("version check: every fault ends in a line to act on" if not fails else "version check: FAILED")
    return fails


def checkers_r1_audit_parts_checks(tmp: Path) -> list[str]:
    """audit.py separates nothing: with no parts kept for the song it measures without them
    (vocals.cached_parts); until 1.9.1 it ran Demucs for them (vocals.parts). A made-up song, its voice
    kept in a temporary cache, the separator stood in for."""
    from unittest import mock
    import audit
    import vocals
    fails = []
    restore = _checkers_r1_env(tmp, "appdata-audit-parts")
    try:
        f = tmp / "audit-parts" / "Self Test - Parts"
        _mini_song(f, {"Hard": ("HardStandard.dat", _v3(_beat_rows(2, 12)))})
        _checkers_r1_info(f, lambda i: i.update(_songFilename="song.wav"))
        t = np.arange(8 * SR) / SR
        sf.write(str(f / "song.wav"), (0.3 * np.sin(2 * np.pi * 220 * t) * (t % 1.0 < 0.5)).astype(np.float32), SR)
        key = vocals._crc(f / "song.wav")
        vocals.cache_dir().mkdir(parents=True, exist_ok=True)
        vocals._write_flac(vocals.cache_dir() / f"{key}.flac", (0.2 * np.sin(2 * np.pi * 330 * t) * (t % 2.0 < 1.2)).astype(np.float32))
        (vocals.cache_dir() / f"{key}.json").write_text(json.dumps({"audio_crc": key, "model": vocals.ROFORMER_NAME}), encoding="utf-8")
        asked = []
        with mock.patch.object(vocals, "parts", lambda *a_, **k_: asked.append(a_) or None), \
                mock.patch.object(vocals, "demucs_available", lambda: True):
            ctx = audit.song_context(f, load_song(f))
        if ctx.voice is None:
            fails.append("audit parts: the voice kept for the song was not found (the test's own setup)")
        if asked:
            fails.append(f"audit parts: the audit asked for the song's parts to be separated ({len(asked)} times)")
    finally:
        restore()
    print("audit parts: the audit separates nothing" if not fails else "audit parts: FAILED")
    return fails


def checkers_r1_vocals_cli_checks(tmp: Path) -> list[str]:
    """python vocals.py "<audio>" lists the voice's notes (start-end, pitch), and its held notes split at the
    voice's own attacks as the build splits them (split_holds); until 1.9.1 it only counted the notes and
    listed the holds unsplit. A made-up voice in a temporary cache: no separator runs."""
    import os
    import subprocess
    from unittest import mock
    import vocals
    fails = []
    restore = _checkers_r1_env(tmp, "appdata-vocals-cli")
    try:
        src = tmp / "vocals-cli.wav"
        t = np.arange(6 * SR) / SR
        sf.write(str(src), (0.3 * np.sin(2 * np.pi * 220 * t) * (t % 1.5 < 1.0)).astype(np.float32), SR)
        key = vocals._crc(src)
        vocals.cache_dir().mkdir(parents=True, exist_ok=True)
        vocals._write_flac(vocals.cache_dir() / f"{key}.flac", (0.25 * np.sin(2 * np.pi * 262 * t) * (t % 1.5 < 1.0)).astype(np.float32))
        (vocals.cache_dir() / f"{key}.json").write_text(json.dumps({"audio_crc": key, "model": vocals.ROFORMER_NAME}), encoding="utf-8")
        r = subprocess.run([sys.executable, "-X", "utf8", str(SCRIPTS / "vocals.py"), str(src)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=dict(os.environ), timeout=600)
        notes = [x for x in r.stdout.splitlines() if x.startswith("note ")]
        if r.returncode != 0 or not notes or not notes[0].split()[1].count("-") == 1:
            fails.append(f"vocals.py: lists no sung notes (exit {r.returncode}; {r.stdout.splitlines()[:2]})")
        split = []
        real = vocals.Voice.split_holds
        with mock.patch.object(vocals.Voice, "split_holds", lambda self, onsets: split.append(len(onsets)) or real(self, onsets)):
            got, _ = _checkers_r1_json(getattr(vocals, "main", None) or (lambda argv: None), [str(src)])
        if not split:
            fails.append(f"vocals.py: its held notes not split as the build splits them ({got!r})")
    finally:
        restore()
    print("vocals.py: lists the notes and the holds the build follows" if not fails else "vocals.py: FAILED")
    return fails


def checkers_r1_clash_checks() -> list[str]:
    """check.py's two hands swinging into each other, as the preview marks them: crossed hands cutting
    apart (red right of blue, red cutting right and blue left: an official cross) are no clash, a pair
    side by side swinging inward is one, and so is a pair 2 ms apart across a 10 ms edge (one two-hand hit
    within bsmap.MOMENT_S). Until 1.9.1 the first was counted and the last missed. Made-up blocks."""
    import copy
    from bsmap import Level, Song
    fails = []
    song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", BPM, "song.egg", 0.0)
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    for name, pair, want in (("crossed hands cutting apart", ((1.0, 2, 1, 0, 3), (1.0, 1, 1, 1, 2)), False),
                             ("side by side swinging inward", ((1.0, 1, 0, 0, 3), (1.0, 2, 0, 1, 1)), True),
                             ("2 ms apart across a 10 ms edge", ((1.004, 1, 0, 0, 3), (1.006, 2, 0, 1, 1)), True)):
        ns = [_cube(*p) for p in pair] + [_cube(3.0, 1, 0, 0, 1), _cube(3.5, 2, 0, 1, 1)]
        lv = Level("Expert", "Standard", "ExpertStandard.audio.generated.dat", "3.3.0", 16.0, 0.0, [copy.copy(n) for n in ns])
        r = check.check_level(song, lv, stats, None)
        got = any("swinging into each other" in p for p in r["problems"])
        if got != want:
            fails.append(f"clash: {name} {'counted' if got else 'not counted'} as two hands swinging into each other")
    print("clash: the hands' clash as the preview marks it" if not fails else "clash: FAILED")
    return fails


def checkers_r1_flow_checks() -> list[str]:
    """check.py holds a generated level to the flow rule its docstring promises, as the preview marks it
    (metrics.flow_breaks): a hand cutting the same way again within 0.75 s is a problem, at the blocks the
    preview marks; a turn of 90 degrees flows. Until 1.9.1 only rates judged the flow. Made-up blocks."""
    import preview as PV
    from bsmap import Level, Song
    fails = []
    song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", BPM, "song.egg", 0.0)
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    ns = [_cube(1.0 + i, 1, 0, 0, 1 if i % 2 == 0 else 0) for i in range(60)] + \
         [_cube(1.5 + i, 2, 0, 1, 1 if i % 2 == 0 else 0) for i in range(60)]
    for extra, want in ((None, 0), ((31.5, 1, 0, 0, 1), 1), ((31.5, 0, 0, 0, 2), 0)):     # (none; down again; turned)
        notes = sorted(ns + ([_cube(*extra)] if extra else []), key=lambda n: (n.t, n.c))
        lv = Level("Easy", "Standard", "EasyStandard.audio.generated.dat", "3.3.0", 10.0, 0.0, notes)
        r = check.check_level(song, lv, stats, None)
        flow = [p for p in r["problems"] if "flow breaks" in p]
        marked = sorted(p["t"] for p in PV.find_problems(lv) if p["kind"] == "flow")
        got = int(flow[0].split()[0]) if flow else 0
        if got != want or got != len(marked):
            fails.append(f"flow: check.py found {got} flow breaks, the preview marks {len(marked)}, {want} made")
    # a dot is the swing the flow needs, the other way from the cut before it, as metrics.parity_breaks counts it:
    # "down, dot, up" 0.5 s apart breaks the flow; a dot 2.1 s after the down comes in fresh, either way; a Mapping
    # Extensions angle is not judged across, and stops nothing
    import metrics
    for name, cuts, want in (("down, dot, up", ((1.0, 1), (1.5, 8), (2.0, 0)), 1),
                             ("the dot 2.1 s after the down", ((1.0, 1), (3.1, 8), (3.6, 0)), 0),
                             ("an angle between", ((1.0, 1), (1.5, 1045), (2.0, 1)), 0)):
        notes = [_cube(t, 1, 0, 0, d) for t, d in cuts]
        try:
            got = len(metrics.flow_breaks(notes))
        except Exception as e:  # noqa: BLE001
            got = f"{type(e).__name__}: {e}"
        par = metrics.parity_breaks(metrics.swings(notes))
        if got != want or par != want:
            fails.append(f"flow: {name}: {got} flow breaks, {par} parity breaks, {want} made")
    print("flow: check.py's flow rule is the preview's" if not fails else "flow: FAILED")
    return fails


def checkers_r1_v4_custom_data_checks() -> list[str]:
    """The v4 round trip every fixer uses keeps what a mod added (customData on an object's moment or its
    shape) and an arc's tail block's own colour, and a row holding a list or a dict is a row; a v4 wall's
    mod data reaches mod_positioned. Until 1.9.1 the round trip dropped them, and such a row stopped it.
    Made-up level."""
    from bsmap import _Rows, mod_positioned, parse_beatmap, v3_to_v4, v4_to_v3
    fails = []
    pos = {"coordinates": [1.5, 2.0]}
    v4 = {"version": "4.0.0",
          "colorNotes": [{"b": 2.0, "r": 0, "i": 0, "customData": {"color": [1, 0, 0]}}, {"b": 4.0, "r": 0, "i": 1}],
          "colorNotesData": [{"x": 1, "y": 0, "c": 0, "d": 1, "a": 0}, {"x": 2, "y": 0, "c": 1, "d": 1, "a": 0,
                                                                        "customData": {"track": "kala"}}],
          "bombNotes": [], "bombNotesData": [],
          "obstacles": [{"b": 6.0, "r": 0, "i": 0, "customData": pos}], "obstaclesData": [{"x": 0, "y": 0, "d": 1.0, "w": 1, "h": 5}],
          "arcs": [{"hb": 2.0, "tb": 4.0, "hi": 0, "ti": 1, "ai": 0}], "arcsData": [{"m": 1.0, "tm": 1.0, "a": 0}],
          "chains": [], "chainsData": [], "spawnRotations": [], "spawnRotationsData": []}
    back = v3_to_v4(v4_to_v3(json.loads(json.dumps(v4))), v4)
    notes = [(n.get("customData"), back["colorNotesData"][n["i"]].get("customData")) for n in back["colorNotes"]]
    if notes != [({"color": [1, 0, 0]}, None), (None, {"track": "kala"})]:
        fails.append(f"v4 round trip: the blocks' mod data came back as {notes}")
    if back["obstacles"][0].get("customData") != pos:
        fails.append("v4 round trip: a wall's mod data lost")
    arc = back["arcs"][0]
    if back["colorNotesData"][arc["ti"]].get("c") != 1:
        fails.append("v4 round trip: an arc's tail block written in its head's colour")
    try:
        rows = _Rows([{"et": 1, "customData": {"lightID": [1, 2]}}])
        same = rows.add(et=1, customData={"lightID": [1, 2]}) == 0 and rows.add(et=1, customData={"lightID": [3]}) == 1
    except TypeError:
        same = False
    if not same:
        fails.append("v4 round trip: a row holding a list or a dict stops the table")
    _, _, _, walls, _, _, _ = parse_beatmap(json.loads(json.dumps(v4)))
    if not walls or not mod_positioned(walls[0].src):
        fails.append("v4 round trip: a v4 wall placed by a mod not seen as one")
    print("v4 round trip: mod data and arc tail colours kept" if not fails else "v4 round trip: FAILED")
    return fails


def checkers_r1_apostrophe_checks() -> list[str]:
    """A word with a typographic apostrophe inside ("ka’vo") is one word, as with a plain one, for every
    tool (words.WORD) and the aligner (read with "'"); until 1.9.1 it was two. Made-up words."""
    import align
    import words as LW
    fails = []
    if LW.WORD.findall("sema ka’vo kaʼvo ka'vo") != ["sema", "ka’vo", "kaʼvo", "ka'vo"]:
        fails.append(f"apostrophe: words read as {LW.WORD.findall('sema ka’vo kaʼvo ka' + chr(39) + 'vo')}")
    if [r for _, _, r in align.line_words("ka’vo sema")] != ["ka'vo", "sema"]:
        fails.append(f"apostrophe: the aligner reads {[r for _, _, r in align.line_words('ka’vo sema')]}")
    print("apostrophe: a typographic apostrophe keeps a word whole" if not fails else "apostrophe: FAILED")
    return fails


def checkers_r1_romanize_checks(tmp: Path) -> list[str]:
    """align.romanize reads a letter its tables do not have as its base letters (Turkish, Polish, Czech,
    Nordic, accented Greek), where until 1.9.1 it dropped it; lyrics that read the same as before keep
    their cached word times (the cache key changes only for those it reads otherwise). Made-up words."""
    import hashlib
    import align
    import vocals
    fails = []
    want = {"şelı": "seli", "łavo": "lavo", "čašo": "caso", "søvi": "sovi", "λέλα": "lela", "kæro": "kaero",
            "ёла": "yola", "tava": "tava"}
    got = {w: align.romanize(w) for w in want}
    if got != want:
        fails.append(f"romanize: {[(w, got[w]) for w in want if got[w] != want[w]]}")
    restore = _checkers_r1_env(tmp, "appdata-romanize")
    try:
        voice = tmp / "romanize-voice.flac"
        sf.write(str(voice), np.zeros(SR, np.float32), SR)

        def before(lyr):                                    # (the cache file 1.9.0 kept these lyrics' word times in)
            key = [voice.name, vocals._crc(voice), lyr, align.ROMAN_TAG, align.WORDS_TAG]
            return f"words-{hashlib.sha1(json.dumps(key, ensure_ascii=False).encode('utf-8')).hexdigest()[:16]}.json"
        same, other = [[1.0, "sema tava ka'vo", 2.0]], [[1.0, "sema søvi", 2.0]]
        if align._cache_file(voice, same).name != before(same):
            fails.append("romanize: lyrics read as before lost their cached word times")
        if align._cache_file(voice, other).name == before(other):
            fails.append("romanize: lyrics read otherwise kept the word times found for their old reading")
    finally:
        restore()
    print("romanize: letters outside the tables read as their base letters" if not fails else "romanize: FAILED")
    return fails


def checkers_r1_audit_record_checks(tmp: Path) -> list[str]:
    """The build record (what a level's build left without an arc on purpose) holds for the song's audio
    written again on the same clock (audit.keep_record: upgrade_song's loudness or tail), and not for other
    audio; until 1.9.1 any new audio size dropped it. Made-up record."""
    import audit
    fails = []
    f = tmp / "audit-record" / "Self Test - Record"
    _mini_song(f, {"Hard": ("HardStandard.dat", _v3(_beat_rows(2, 12)))})
    _checkers_r1_info(f, lambda i: i.update(_songFilename="song.wav"))
    song = load_song(f)
    old = tmp / "audit-record-old.wav"                      # (the audio the levels were built on)
    sf.write(str(old), np.zeros(2 * SR, np.float32), SR)
    sf.write(str(f / "song.wav"), np.zeros(2 * SR - 4410, np.float32), SR)      # (written again, its tail cut: another size)
    (f / ".bsmapper").mkdir()
    (f / ".bsmapper" / audit.RECORD_FILE).write_text(json.dumps({"audio_size": old.stat().st_size, "levels": {
        "Standard/Hard": {"file": "HardStandard.dat", "past_budget": [[2.0, 3.0]]}}}), encoding="utf-8")
    before = audit.read_records(f, song)
    keep = getattr(audit, "keep_record", None)
    kept = keep(f, old, f / "song.wav") if keep else False
    after = audit.read_records(f, song)
    if before or not kept or "Standard/Hard" not in after:
        fails.append(f"audit record: the build record of a song whose audio was written again on the same clock "
                     f"{'kept' if 'Standard/Hard' in after else 'dropped'} (before keep_record: {bool(before)})")
    other = tmp / "audit-record-other.wav"
    sf.write(str(other), np.zeros(3 * SR, np.float32), SR)
    if keep and keep(f, other, f / "song.wav") is not False:
        fails.append("audit record: kept for audio the record was not built on")
    print("audit record: the build record holds for audio on the same clock" if not fails else "audit record: FAILED")
    return fails


def checkers_r1_parity_flick_checks() -> list[str]:
    """metrics.parity_breaks follows a flick on from the way it leaves (up then down-left as one swing: an
    up cut after it flows), as the preview and fix_cubes do; until 1.9.1 it took the flick for its first cut
    and counted a break. Made-up blocks."""
    from metrics import parity_breaks, swings
    fails = []
    ns = [_cube(1.0, 1, 0, 0, 0), _cube(1.0625, 1, 0, 0, 6), _cube(1.5, 1, 0, 0, 0), _cube(2.0, 1, 0, 0, 1)]
    sws = swings(ns)
    if len(sws) != 3 or parity_breaks(sws) != 0:
        fails.append(f"parity: a flick then an up cut counted {parity_breaks(sws)} breaks over {len(sws)} swings")
    print("parity: a flick is followed on from the way it leaves" if not fails else "parity: FAILED")
    return fails


def checkers_r1_njs_default_checks() -> list[str]:
    """A level with NJS 0 in Info.dat plays at the game's default for its difficulty (Expert 12, Expert+ 16):
    its note speed and reaction time measured so, and check.py's blocked-swing window taken from it. Until
    1.9.1 such a level was measured at 10, and the window was note speed 0's. Made-up level."""
    import copy
    from unittest import mock
    from bsmap import Level, Song, default_njs, reaction_time_ms
    from metrics import level_metrics
    fails = []
    song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", BPM, "song.egg", 0.0)
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    ns = [_cube(1.0 + 0.5 * i, 1 + i % 2, 0, i % 2, 1 if i // 2 % 2 == 0 else 0) for i in range(40)]
    real = check.mode_entry_window
    for d in ("Expert", "ExpertPlus"):
        lv = Level(d, "Standard", f"{d}Standard.dat", "3.3.0", 0.0, 0.0, [copy.copy(n) for n in ns])
        m = level_metrics(song, lv)
        if m.get("njs") != default_njs(d) or abs(m.get("reaction_ms", 0) - reaction_time_ms(BPM, default_njs(d), 0.0)) > 0.5:
            fails.append(f"NJS 0: {d} measured at NJS {m.get('njs')}, reaction {m.get('reaction_ms')} ms")
        seen = []
        with mock.patch.object(check, "mode_entry_window", lambda ch, njs: seen.append(njs) or real(ch, njs)):
            check.check_level(song, lv, stats, None)
        if seen != [default_njs(d)]:
            fails.append(f"NJS 0: check.py's blocked-swing window for {d} taken at note speed {seen}")
    import difficulty
    row = {"sps": 1.0, "peak_sps_4s": 2.0, "hand_gap_p5_s": 0.3, "reaction_ms": 700.0, "njs": 0, "difficulty": "Expert"}
    if (difficulty.features(row) or [0] * 5)[4] != 1.2:                       # (a levels.csv row: rated at Expert's 12)
        fails.append(f"NJS 0: the rating takes a level's note speed as {(difficulty.features(row) or [0] * 5)[4] * 10:g}")
    print("NJS 0: measured at the difficulty's default" if not fails else "NJS 0: FAILED")
    return fails


def checkers_r1_minor_checks(tmp: Path) -> list[str]:
    """Smaller readers: an arc lands on its block when their beats differ by under 2/1000 of a beat, also
    across a rounding edge (timing.arc_tail_times, as check.py matches an arc's ends); a voice's pitch track
    shorter than its analysis leaves the last frames unvoiced, not filled with the track's start again
    (vocals.Voice). Until 1.9.1 the first was missed and the second filled. Made-up level and voice."""
    from unittest import mock
    import timing as TM
    import vocals
    from bsmap import Level, Note
    fails = []
    raw = {"version": "3.3.0", "sliders": [{"b": 4.0, "c": 0, "x": 1, "y": 0, "d": 1, "tb": 10.0006, "tx": 1, "ty": 1, "tc": 0}]}
    lv = Level("Hard", "Standard", "HardStandard.dat", "3.3.0", 10.0, 0.0,
               [Note(4.0, 1, 0, 0, 1, 0, 2.0), Note(10.0004, 1, 1, 0, 0, 0, 5.0002)], raw=raw)
    if TM.arc_tail_times(lv) != [5.0002]:
        fails.append(f"arc tails: an arc's landing block 0.0002 beats off its tail not found ({TM.arc_tail_times(lv)})")
    src = tmp / "short-pitch-voice.wav"
    t = np.arange(4 * SR) / SR
    sf.write(str(src), (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SR)
    real = vocals._yin

    def short(y, sr, hop, *a_, **k_):
        f0, ap = real(y, sr, hop, *a_, **k_)
        f0, ap = f0.copy(), ap.copy()
        f0[:len(f0) // 4], ap[:len(ap) // 4] = 220.0, 0.01           # (voiced at the start: what a refill would copy)
        return f0[:len(f0) // 2], ap[:len(ap) // 2]
    with mock.patch.object(vocals, "_yin", short):
        v = vocals.Voice(src)
    if not np.isnan(v.midi[-20:]).all():
        fails.append("voice: frames past a short pitch track filled with the track's start (voiced)")
    print("minor readers: arc tails within 2/1000 beat, a short pitch track left unvoiced" if not fails else "minor readers: FAILED")
    return fails


def checkers_r1_phrase_stretches_checks() -> list[str]:
    """audit.level_items leaves the song's analysis as it found it: phrase_stretches, set for one look at the
    held notes, is taken away again when it was not there (a build after the audit takes None for a list);
    until 1.9.1 it was left as None. Made-up voice."""
    import types
    from unittest import mock
    import audit
    import elements as E
    import placement as P
    from bsmap import Note
    fails = []
    hop = 0.01
    onsets = np.array([1.0, 2.0])
    vo = types.SimpleNamespace(onsets=onsets, rms=np.ones(500), frame=lambda t: int(round(t / hop)))
    a = types.SimpleNamespace(onsets=onsets, hook_words=set(), duration=5.0, lead=None)
    seen = []
    with mock.patch.object(P, "line_end_phrases", lambda a_: []), mock.patch.object(P, "line_end_arcs", lambda a_, **k_: []), \
            mock.patch.object(P, "hook_word_times", lambda lyr_, hooks: []), \
            mock.patch.object(P, "hook_word_spans", lambda a_, ts: []), mock.patch.object(P, "word_attack", lambda a_, t: t), \
            mock.patch.object(P, "voice_spans", lambda a_, *x_, **k_: seen.append(a_.phrase_stretches) or []), \
            mock.patch.object(P, "_voice_start", lambda a_, t: None), mock.patch.object(E, "flow_fit", lambda *a_: 0.0):
        ctx = audit.Context(a, types.SimpleNamespace(a=vo, holds=[]), [(0.8, "sema vani", 2.5)])
        audit.level_items(ctx, [Note(0.0, 1, 0, 0, 1, 0, 1.0), Note(0.0, 2, 0, 1, 1, 0, 2.0)], [], "Hard")
    if seen != [[]] or hasattr(a, "phrase_stretches"):
        fails.append(f"phrase stretches: {'left on the analysis as ' + repr(a.phrase_stretches) if hasattr(a, 'phrase_stretches') else 'not set for the look'}")
    print("phrase stretches: the analysis left as found" if not fails else "phrase stretches: FAILED")
    return fails


def checkers_r1_wall_index_checks() -> list[str]:
    """check.py tests each block against the walls near it only (bsmap.WallIndex), finding the same blocks
    hidden behind a wall, kept out of reach, beside a wall on their swing's side and inside one as testing
    every wall does, with far fewer tests: until 1.9.1 every wall was tested for every block (tens of
    seconds for a level's wall art). Made-up blocks and walls."""
    import copy
    from unittest import mock
    import elements as E
    from bsmap import Level, Song, wall_covers, wall_hides, wall_keeps_out
    fails = []
    rng = np.random.default_rng(19)
    song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", BPM, "song.egg", 0.0)
    notes = [_cube(float(t), int(rng.integers(0, 4)), int(rng.integers(0, 3)), int(rng.integers(0, 2)), int(rng.integers(0, 9)))
             for t in np.sort(rng.uniform(1.0, 200.0, 300))]
    walls = [_wall(float(t), float(t + rng.uniform(-0.2, 2.0)), int(rng.integers(0, 4)), int(rng.choice([0, 0, 2])),
                   int(rng.integers(1, 5)), int(rng.choice([1, 3, 5]))) for t in rng.uniform(0.0, 200.0, 400)]
    walls.append(_wall(5.0, 190.0, 0, 0, 1, 5))                   # (one wall over most of the song)
    lv = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16.0, 0.0, [copy.copy(n) for n in notes], [], walls)
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    calls = [0]

    def counted(fn):
        def wrap(w, n):
            calls[0] += 1
            return fn(w, n)
        return wrap
    with mock.patch.object(check, "wall_hides", counted(wall_hides)), mock.patch.object(check, "wall_keeps_out", counted(wall_keeps_out)):
        r = check.check_level(song, lv, stats, None)
    said = {}
    for p in r["problems"] + r["warnings"]:
        for key in ("hidden behind it", "hard or impossible to reach", "notes inside walls", "on the side their swing comes from"):
            if key in p:
                said[key] = int(p.split()[0])
    want = {"hidden behind it": sum(1 for n in notes if any(wall_hides(w, n) for w in walls)),
            "hard or impossible to reach": sum(1 for n in notes if any(wall_keeps_out(w, n) for w in walls)),
            "notes inside walls": sum(1 for n in notes if any(w.t <= n.t <= w.t_end and wall_covers(w, n.x, n.y) for w in walls)),
            "on the side their swing comes from": len(E.wall_entry_blocks(notes, walls))}
    want = {k: v for k, v in want.items() if v}
    if said != want or not want:
        fails.append(f"wall index: check.py found {said}, every wall tested finds {want}")
    if calls[0] > len(notes) * len(walls) // 4:
        fails.append(f"wall index: {calls[0]} wall tests for {len(notes)} blocks and {len(walls)} walls")
    print(f"wall index: the same findings with {calls[0]} wall tests, not {2 * len(notes) * len(walls)}"
          if not fails else "wall index: FAILED")
    return fails


def checkers_r1_ending_gave_way_checks() -> list[str]:
    """audit.level_items takes a sung ending's arc from the double the ending gave way to (it runs on over the
    ending to where its singing stops) as the ending's arc also where the other hand's flow arc starts at the
    ending's start: until 1.9.1 any arc there made the ending its own, and the arc from the double was listed
    as a hook word's ("hook word sung to ..."). An ending's own arc from its start shaped like a flow arc still
    is its own: a hook word's arc from a double before it is judged as a hook word's. Made-up voice and blocks."""
    import types
    from unittest import mock
    import audit
    import elements as E
    import placement as P
    from bsmap import Note
    fails = []
    hop = 0.01
    lyr = [(1.0, "tamu kesi rano veli", 6.5)]

    def hw(a_, ts):
        return [{"t0": t, "t1": 3.69} for t in ts if abs(t - 2.83) < 0.03]     # (the hook word from the double)
    for name, onsets, ending, notes, arcs, fit in (
            # (a down double at 2.83 the ending, 3.05-5.65, gave way to: the left hand's arc from it to where the
            # singing stops; the right hand cuts at 3.285 and 4.195, a flow arc between them)
            ("the other hand's flow arc at its start", [2.83, 3.05, 3.285, 4.195, 5.56], (3.05, 5.65),
             [Note(0.0, 1, 0, 0, 1, 0, 2.83), Note(0.0, 2, 0, 1, 1, 0, 2.83), Note(0.0, 2, 0, 1, 0, 0, 3.285),
              Note(0.0, 2, 0, 1, 1, 0, 4.195), Note(0.0, 1, 0, 0, 0, 0, 5.56)],
             [(2.83, 0, 5.56), (3.285, 1, 4.195)], lambda *a_: 1.0),
            ("no other arc", [2.83, 3.05, 5.56], (3.05, 5.65),
             [Note(0.0, 1, 0, 0, 1, 0, 2.83), Note(0.0, 2, 0, 1, 1, 0, 2.83), Note(0.0, 1, 0, 0, 0, 0, 5.56)],
             [(2.83, 0, 5.56)], lambda *a_: 1.0),
            # (the ending, 3.05-5.2, with its own arc from its start, the right hand's, shaped like a flow arc;
            # the left hand's hook word arc from the double at 2.83 lands where the word stops)
            ("its own arc from its start", [2.83, 3.05, 3.69, 5.15], (3.05, 5.2),
             [Note(0.0, 1, 0, 0, 1, 0, 2.83), Note(0.0, 2, 0, 1, 1, 0, 2.83), Note(0.0, 2, 0, 1, 0, 0, 3.05),
              Note(0.0, 1, 0, 0, 0, 0, 3.69), Note(0.0, 2, 0, 1, 1, 0, 5.15)],
             [(2.83, 0, 3.69), (3.05, 1, 5.15)], lambda a_, t0, t1: 1.0 if t0 > 3.0 else 0.0)):
        on = np.array(onsets)
        vo = types.SimpleNamespace(onsets=on, rms=np.ones(1000), frame=lambda t: int(round(t / hop)))
        a = types.SimpleNamespace(onsets=on, hook_words={"kesi"}, duration=10.0, lead=None)
        with mock.patch.object(P, "line_end_phrases", lambda a_, e_=ending: [[{"t": e_[0], "end": e_[1]}]]), \
                mock.patch.object(P, "line_end_arcs", lambda a_, e_=ending, **k_: [e_]), \
                mock.patch.object(P, "hook_word_times", lambda lyr_, hooks: [2.68]), \
                mock.patch.object(P, "hook_word_spans", hw), mock.patch.object(P, "word_attack", lambda a_, t: t), \
                mock.patch.object(P, "voice_spans", lambda *a_, **k_: []), mock.patch.object(P, "_voice_start", lambda a_, t: None), \
                mock.patch.object(E, "flow_fit", fit):
            ctx = audit.Context(a, types.SimpleNamespace(a=vo, holds=[]), lyr)
            issues, _ = audit.level_items(ctx, notes, arcs, "Hard")
        bad = [i["text"] for v in issues.values() for i in v]
        if bad:
            fails.append(f"sung ending's arc ({name}): {bad}")
    print("sung ending gave way: its arc from the double kept apart from the other hand's" if not fails
          else "sung ending gave way: FAILED")
    return fails


def checkers_r1_view_tempo_checks(tmp: Path) -> list[str]:
    """check.py judges a v4.1 One Saber level's hidden blocks with its NJS events timed exactly on the song's
    tempo map (preview.njs_events_s), as the page plays them; view.level_hidden's own reading times them on
    the level's blocks, and an event between two blocks a tempo change apart comes early there. Made-up v4
    song, 120 BPM to beat 8, then 240 BPM; NJS 16 dips 12% at beat 10 (4.5 s); a middle-row block at 5.0 s and
    a bottom-row block in its lane 0.4 s later, hidden half its time on screen with the dip from 4.5 s, not
    with it from 4.33 s."""
    from unittest import mock
    import preview as PV
    import view as VW
    from bsmap import load_song, v3_to_v4
    fails = []
    rows = [(float(b), 3, 0, 1, 1 if b % 2 == 0 else 0) for b in range(1, 7)]
    rows += [(12.0, 1, 1, 1, 1), (13.6, 1, 0, 1, 0)] + [(14.0 + i, 3, 0, 1, i % 2) for i in range(4)]
    raw = v3_to_v4(_v3(rows), {"version": "4.1.0", "njsEvents": [{"b": 10.0, "i": 0}],
                               "njsEventData": [{"p": 0, "e": -1, "d": -1.92}]})
    f = _r1_v4_song(tmp / "checkers-view-tempo", [(0.0, 4.0, 0.0, 8.0), (4.0, 7.0, 8.0, 20.0)], raw)
    _checkers_r1_info(f, lambda info: info["difficultyBeatmaps"][0].update(characteristic="OneSaber"))
    song = load_song(f)
    lv = song.levels[0]
    try:
        exact = PV.njs_events_s(song, lv)
        want = [round(m.t, 2) for m, _, _ in VW.level_hidden(lv, song.bpm, njs_ev=exact)]
        early = [round(m.t, 2) for m, _, _ in VW.level_hidden(lv, song.bpm)]
    except Exception as e:  # noqa: BLE001  (the view rule with no NJS events: 1.9.0)
        return [f"view tempo: the view rule takes no NJS events ({type(e).__name__}: {e})"]
    if exact != [[4.5, 0, -1, -1.92]] or want != [5.4] or early:
        return [f"view tempo: the case tests nothing (events {exact}; hidden {want} with them, {early} on the blocks' clock)"]
    seen, real = [], VW.level_hidden

    def spy(*a_, **k_):
        seen.append(k_.get("njs_ev"))
        return real(*a_, **k_)
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    with mock.patch.object(VW, "level_hidden", spy):
        r = check.check_level(song, lv, stats, None)
    told = [x for x in r["problems"] + r["warnings"] if "hidden behind a nearer block" in x]
    if seen != [exact] or len(told) != 1 or not told[0].startswith("1 blocks") or "at 5.4 s" not in told[0]:
        fails.append(f"view tempo: check.py gave the view rule the NJS events {seen} (on the tempo map: {exact}) and "
                     f"reported {told}; the block at 5.4 s is hidden")
    print("view tempo: check.py times a One Saber level's NJS events on the tempo map" if not fails
          else "view tempo: FAILED")
    return fails


def audit_arc_kind_checks() -> list[str]:
    """The audit judges an arced burst's links (one saber's block on each syllable, each linked to the
    next) as a burst, also on a hook word, not as one hook arc that lands early; and a hook arc landing
    up to 0.32 s before the word ends (as the song builder lands it) passes with 20 ms of slack, as on
    the late side."""
    import types
    from unittest import mock
    import audit
    import elements as E
    import placement as P
    from bsmap import Note
    fails = []
    hop = 0.01
    onsets = np.array([1.0, 1.3, 1.6, 5.0, 5.6, 5.67])
    vo = types.SimpleNamespace(onsets=onsets, rms=np.ones(1000), frame=lambda t: int(round(t / hop)))
    voice = types.SimpleNamespace(a=vo, holds=[])
    a = types.SimpleNamespace(onsets=onsets, hook_words={"dolo"}, duration=10.0, lead=None, phrase_stretches=None)
    lyr = [(0.5, "dolo dolo vani", 3.0), (4.6, "vani dolo sema", 7.0)]
    ends = {1.0: 2.4, 1.3: 2.4, 5.0: 6.0}

    def spans(a_, ts):
        return [{"kind": "arc", "t0": t, "t1": ends.get(round(t, 2), t + 1.0), "n": 1, "tail": True, "hookword": True}
                for t in ts]
    with mock.patch.object(P, "line_end_phrases", lambda a_: []), mock.patch.object(P, "line_end_arcs", lambda a_, **k_: []), \
            mock.patch.object(P, "hook_word_times", lambda lyr_, hooks: [1.0, 5.0]), \
            mock.patch.object(P, "hook_word_spans", spans), mock.patch.object(P, "word_attack", lambda a_, t: t), \
            mock.patch.object(P, "voice_spans", lambda *a_, **k_: []), mock.patch.object(P, "_voice_start", lambda a_, t: None), \
            mock.patch.object(E, "flow_fit", lambda *a_: 0.0):
        ctx = audit.Context(a, voice, lyr)
        burst = [Note(0.0, 1, 0, 0, d, 0, t) for t, d in ((1.0, 1), (1.3, 0), (1.6, 1))]
        issues, _ = audit.level_items(ctx, burst, [(1.0, 0, 1.3), (1.3, 0, 1.6)], "Hard")
        if issues["arcs that do not fit the voice"]:
            fails.append(f"audit: an arced burst's links on a hook word judged as hook arcs: "
                         f"{[i['text'] for i in issues['arcs that do not fit the voice']]}")
        for tt, ok in ((5.67, True), (5.6, False)):
            hook = [Note(0.0, 1, 0, 0, 1, 0, 5.0), Note(0.0, 2, 0, 1, 1, 0, 5.0), Note(0.0, 1, 1, 0, 0, 0, tt)]
            issues, _ = audit.level_items(ctx, hook, [(5.0, 0, tt)], "Hard")
            bad = [i["text"] for i in issues["arcs that do not fit the voice"]]
            if bool(bad) == ok:
                fails.append(f"audit: a hook arc landing {6.0 - tt:.2f} s before the word ends "
                             f"{'listed' if bad else 'passed'} ({bad})")
    # a shout's down double with a stacked block in one hand's swing is still its down double
    with mock.patch.object(P, "line_end_phrases", lambda a_: []), mock.patch.object(P, "line_end_arcs", lambda a_, **k_: []), \
            mock.patch.object(P, "hook_word_times", lambda lyr_, hooks: []), \
            mock.patch.object(P, "hook_word_spans", lambda a_, ts: []), mock.patch.object(P, "word_attack", lambda a_, t: t), \
            mock.patch.object(P, "voice_spans", lambda *a_, **k_: []), \
            mock.patch.object(P, "_voice_start", lambda a_, t: 8.0 if abs(t - 8.0) < 0.01 else None), \
            mock.patch.object(E, "flow_fit", lambda *a_: 0.0):
        ctx = audit.Context(a, voice, lyr + [(8.0, "Yoma!", 8.6)])
        for name, cuts, want in (("a stacked down double", ((0, 1, 0, 1), (0, 1, 1, 1), (1, 2, 0, 1)), False),
                                 ("a down double", ((0, 1, 0, 1), (1, 2, 0, 1)), False),
                                 ("a stack and the other hand up", ((0, 1, 0, 1), (0, 1, 1, 1), (1, 2, 0, 0)), True),
                                 ("one hand's stack alone", ((0, 1, 0, 1), (0, 1, 1, 1)), True)):
            shout = [Note(0.0, x, y, c, d, 0, 8.0) for c, x, y, d in cuts]
            issues, _ = audit.level_items(ctx, shout, [], "Hard")
            if bool(issues["shouts with no down double"]) != want:
                fails.append(f"audit: a shout cut as {name} {'passed' if want else 'listed'}")
    # the build's record (placement.build_level's voice_record): a held note past the level's budget of voice
    # arcs, and a held note, a sung ending or a hook word under the counts of a dance danced on its words, are
    # left without an arc on purpose; the hooks the build found are the audit's hook words (a lyrics guess
    # near a move's down double is no hook where the build found none)
    on = np.array([2.0, 3.2, 4.0, 5.0, 6.0, 7.5, 9.0])
    vo2 = types.SimpleNamespace(onsets=on, rms=np.ones(1000), frame=lambda t: int(round(t / hop)))
    a2 = types.SimpleNamespace(onsets=on, hook_words={"mira"}, duration=10.0, lead=None, phrase_stretches=None)
    lyr2 = [(1.5, "kesu tava lemi", 3.5), (3.8, "mira tolu sa", 5.2), (5.8, "vela hoka ru", 7.6)]
    lv2 = [Note(0.0, 1, 0, 0, 1, 0, 2.0), Note(0.0, 2, 0, 1, 1, 0, 3.2), Note(0.0, 1, 0, 0, 1, 0, 4.0),
           Note(0.0, 2, 0, 1, 1, 0, 4.0), Note(0.0, 1, 0, 0, 0, 0, 5.0), Note(0.0, 2, 0, 1, 0, 0, 6.0),
           Note(0.0, 1, 0, 0, 1, 0, 7.5), Note(0.0, 2, 0, 1, 1, 0, 9.0)]
    with mock.patch.object(P, "line_end_phrases", lambda a_: []), mock.patch.object(P, "line_end_arcs", lambda a_, **k_: [(6.0, 7.5)]), \
            mock.patch.object(P, "hook_word_times", lambda lyr_, hooks: [4.3]), \
            mock.patch.object(P, "hook_word_spans", lambda a_, ts: [{"t0": t, "t1": 5.0} for t in ts if abs(t - 4.0) < 0.01]), \
            mock.patch.object(P, "word_attack", lambda a_, t: t), \
            mock.patch.object(P, "voice_spans", lambda *a_, **k_: [{"t0": 2.0, "t1": 3.2}]), \
            mock.patch.object(P, "_voice_start", lambda a_, t: None), mock.patch.object(E, "flow_fit", lambda *a_: 0.0):
        ctx2 = audit.Context(a2, types.SimpleNamespace(a=vo2, holds=[]), lyr2)
        kinds = ("held notes with no arc", "sung line endings with no arcs", "hook words sung on with no arc")
        for name, rec, want, note in (
                ("no record", None, (1, 1, 1), None),
                ("past the budget", {"past_budget": [[2.0, 3.2]], "hooks": [4.0]}, (0, 1, 1), "budget of voice arcs"),
                ("a dance on the held note", {"dance_spans": [[2.0, 3.2, "held"]], "hooks": [4.0]}, (0, 1, 1),
                 "held note under the counts"),
                ("a dance on the ending", {"dance_spans": [[6.1, 7.5, "ending"]], "hooks": [4.0]}, (1, 0, 1),
                 "sung ending under the counts"),
                ("a dance on the hook", {"dance_spans": [[4.0, 5.0, "hook"]], "hooks": [4.0]}, (1, 1, 0),
                 "hook word held under the counts"),
                ("sung into a double", {"into_double": [[2.0, 3.2]], "hooks": [4.0]}, (0, 1, 1),
                 "held note sung into a powerful double"),
                ("a dance's count in the held note", {"dance_counts": [2.6], "hooks": [4.0]}, (0, 1, 1),
                 "held note under the counts"),
                ("a dance's count in the ending", {"dance_counts": [6.8], "hooks": [4.0]}, (1, 0, 1),
                 "sung ending under the counts"),
                ("a dance's count where the held note ends", {"dance_counts": [3.2], "hooks": [4.0]}, (1, 1, 1), None),
                ("a hook in a run the build planned", {"hooks": [4.0, 4.4]}, (1, 1, 0), None),
                ("no way for the held note", {"no_arc": [[2.0, 3.2, "held", "left hand: tolu"]], "hooks": [4.0]}, (0, 1, 1),
                 "held note the build found no arc for (left hand: tolu)"),
                ("no way for the ending", {"no_arc": [[6.0, 7.5, "ending", "sema"]], "hooks": [4.0]}, (1, 0, 1),
                 "sung ending the build found no arc for (sema)"),
                ("no way for the hook word", {"no_arc": [[4.0, 5.0, "hook", "vani"]], "hooks": [4.0]}, (1, 1, 0),
                 "hook word the build found no arc for (vani)"),
                ("no way for another kind", {"no_arc": [[2.0, 3.2, "hook", "vani"]], "hooks": [4.0]}, (1, 1, 1), None),
                ("a hook with the build's next hook far", {"hooks": [4.0, 5.2]}, (1, 1, 1), None),
                ("sung into a double, its kind given", {"into_double": [[2.0, 3.2, "held"]], "hooks": [4.0]}, (0, 1, 1),
                 "held note sung into a powerful double"),
                ("an ending into a double", {"into_double": [[6.1, 7.5, "ending"]], "hooks": [4.0]}, (1, 0, 1),
                 "sung ending into a powerful double"),
                ("a hook word into a double", {"into_double": [[4.0, 5.0, "hook"]], "hooks": [4.0]}, (1, 1, 0),
                 "hook word held into a powerful double"),
                ("an ending's record on the hook word", {"into_double": [[4.0, 5.0, "ending"]], "hooks": [4.0]},
                 (1, 1, 1), None),
                ("no hook found", {"hooks": []}, (1, 1, 0), None)):
            issues, by_design = audit.level_items(ctx2, lv2, [], "Hard", rec)
            got = tuple(len(issues[k]) for k in kinds)
            if got != want or (note and not any(note in b for b in by_design)):
                fails.append(f"audit: the build's record ({name}) not read: {dict(zip(kinds, got))}, by design {by_design}")
        # (a held note's arc landing where another arc starts, the note sung on into that one's word: the
        # singing goes on along it, no early landing; with no arc starting there it lands 0.4 s early)
        lv3 = lv2 + [Note(0.0, 1, 0, 0, 0, 0, 2.8), Note(0.0, 2, 0, 1, 1, 0, 2.8), Note(0.0, 2, 0, 1, 0, 0, 3.6)]
        ctx3 = audit.Context(a2, types.SimpleNamespace(a=vo2, holds=[{"t": 2.0, "end": 3.2}]), lyr2)
        for arcs3, want_early in (([(2.0, 0, 2.8), (2.8, 1, 3.6)], False), ([(2.0, 0, 2.8)], True)):
            issues, _ = audit.level_items(ctx3, sorted(lv3, key=lambda n: n.t), arcs3, "Hard", {"hooks": [4.0]})
            early = [i["text"] for i in issues["arcs that do not fit the voice"] if "before the note ends" in i["text"]]
            if bool(early) != want_early:
                fails.append(f"audit: a held note's arc landing 0.4 s early {'where another starts listed' if early else 'passed'}"
                             f" ({early})")
        # (... nor where the build cut it short on a dance's count: by design, as its record says)
        issues, notes3 = audit.level_items(ctx3, sorted(lv3, key=lambda n: n.t), [(2.0, 0, 2.8)], "Hard",
                                           {"hooks": [4.0], "onto_count": [[2.0, 2.8, 3.2]]})
        if any("before the note ends" in i["text"] for i in issues["arcs that do not fit the voice"]) \
                or not any("on a count of a dance" in b for b in notes3):
            fails.append("audit: a held note's arc the build cut short on a dance's count listed, not by design")
    # the build cuts an arc short on a dance's count with its sung end there too (choreo.arc_lands judges a copied
    # bar's landing by it) and records the cut for the audit
    import choreo
    sp_ = {"kind": "arc", "t0": 4.0, "t1": 5.0, "sung": 5.0, "tail": True}
    cut_ = P.cut_onto_count(sp_, 4.6)
    if cut_ != [4.0, 4.6, 5.0] or not choreo.arc_lands(sp_, 0, [(4.0, 0, 1, 0, 1), (4.6, 0, 1, 0, 0)]) \
            or P.cut_onto_count({"kind": "arc", "t0": 4.0, "t1": 5.0}, 5.0) is not None:
        fails.append(f"audit: an arc cut short on a dance's count not judged landing there, or not recorded ({cut_}, {sp_})")
    # voice_arcs judges a level by the audit without what an earlier pass found no arc for (it tries again), the
    # level's record kept as it is
    import voice_arcs as VA
    seen_ = {}
    lvr_ = types.SimpleNamespace(notes=[], difficulty="Hard", voice_record={"hooks": [4.0], "no_arc": [[2.0, 3.2, "held", "x"]]})
    with mock.patch.object(audit, "level_items", lambda ctx_, n_, a_, d_, rec_=None: (seen_.update(rec=rec_) or ({}, []))):
        VA.level_audit(None, lvr_, [], lambda b: b)
    if "no_arc" in (seen_.get("rec") or {}) or (seen_.get("rec") or {}).get("hooks") != [4.0] \
            or "no_arc" not in lvr_.voice_record:
        fails.append(f"audit: voice_arcs judged a level with its no-arc record ({seen_.get('rec')}), or lost it")
    print("audit: an arced burst on a hook word is a burst; a hook arc may land 0.32 s early, with 20 ms slack; "
          "a shout's stacked down double is its down double; the build's record of what it left without an arc"
          if not fails else "audit: arc kinds FAILED")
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


def local_import_checks() -> list[str]:
    """Every script uses a module it imports only inside functions where it imports it: a cache write moved into
    a function that never imported vocals failed every new word alignment (the script's own main block imported
    it, so only an import from another script failed), and the build went on without the words (attach_words
    takes any failure for no aligner). A module used inside a function must be imported at the module's top
    level (not in its main block), in that function or in a function around it (or be its argument or
    variable)."""
    import ast
    fails = []
    defs = (ast.FunctionDef, ast.AsyncFunctionDef)

    def imported(nodes) -> set:
        out = set()
        for n in nodes:
            if isinstance(n, ast.Import):
                out |= {(a.asname or a.name).split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                out |= {a.asname or a.name for a in n.names}
        return out

    def main_block(n) -> bool:
        return isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)

    def module_scope(body):                                 # (statements run on import, outside functions)
        for n in body:
            if isinstance(n, defs + (ast.ClassDef,)) or main_block(n):
                continue
            yield n
            for f in ("body", "orelse", "finalbody", "handlers"):
                yield from module_scope(getattr(n, f, []) or [])

    def own(fn):                                            # (a function's nodes, not those of functions in it)
        stack = list(ast.iter_child_nodes(fn))
        while stack:
            n = stack.pop()
            yield n
            if not isinstance(n, defs):
                stack.extend(ast.iter_child_nodes(n))

    def outer(body):                                        # (functions not inside another: module level, methods)
        for n in body:
            if isinstance(n, defs):
                yield n
            elif isinstance(n, ast.ClassDef):
                yield from outer(n.body)
            elif not main_block(n):
                for f in ("body", "orelse", "finalbody", "handlers"):
                    yield from outer(getattr(n, f, []) or [])

    for path in sorted(SCRIPTS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        scope = list(module_scope(tree.body))
        top = imported(scope) | {n.name for n in tree.body if isinstance(n, defs + (ast.ClassDef,))}
        top |= {t.id for n in scope if isinstance(n, (ast.Assign, ast.AnnAssign))
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
        local = imported(m for f in ast.walk(tree) if isinstance(f, defs) for m in ast.walk(f)) - top
        if not local:
            continue

        def visit(fn, have):
            nodes = list(own(fn))
            have = have | imported(nodes) | {n.arg for n in nodes if isinstance(n, ast.arg)} \
                | {n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
            for name in sorted({n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                                and n.id in local and n.id not in have}):
                fails.append(f"{path.name}: {fn.name} uses {name}, imported only in other functions")
            for n in nodes:
                if isinstance(n, defs):
                    visit(n, have)

        for fn in outer(tree.body):
            visit(fn, set())
    print("local imports: every module used inside a function is imported where it is used" if not fails
          else "local imports: FAILED")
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
    import elements as E_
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
    # a block 0.17 s before a sung ending (the audit counts from 0.15 s, audit.ENDING_OWN_LEAD_S: until 1.9.1 this
    # took 0.1 s), or 0.22 s into one 0.8 s long (so late it cannot cover three quarters of it), starts no arc (the
    # right hand's block may start one)
    import audit
    for t_head, t0, t1 in ((40.0, 40.17, 41.77), (39.8, 39.58, 40.38)):
        e = span(level([(t_head, 1), (44.0, 1)]), "ending", t0, t1)
        if e is not None and (e["head"] < t0 - audit.ENDING_OWN_LEAD_S - 1e-6
                              or min(t1, e["land"]) - max(t0, e["head"]) < 0.75 * (t1 - t0)):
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
    # where the voice attacks a held note 0.25 s early and sings on into it, with no block and no clear sound near
    # its start (between the beats): the first block is added on that attack; over silence, not
    lv = level([(39.0, 1), (44.0, 1)])
    e = VA.try_span(lv, [], [], "held", 40.25, 42.0, music, grid, beat_of, [40.0], sung=lambda x, y: 1.0)
    if e is None or e.get("head_fix") != "added" or abs(e["head"] - 40.0) > 1e-3:
        fails.append(f"voice arcs: no first block added where the voice attacks a held note early ({e and e['head']})")
    e = VA.try_span(level([(39.0, 1), (44.0, 1)]), [], [], "held", 40.25, 42.0, music, grid, beat_of, [40.0],
                    sung=lambda x, y: 0.0)
    if e is not None and abs(e["head"] - 40.0) < 1e-3:
        fails.append("voice arcs: a first block added 0.25 s before a held note over silence")

    def mk(spec):
        return Level("Hard", "Standard", "HardStandard.dat", "3.3.0", 14.0, 0.0,
                     sorted([Note(round(t * bpb, 4), x, y, c, d, 0, t) for t, x, y, c, d in spec], key=lambda n: n.t), [], [])
    # the right hand's block on the curve of the left hand's sung ending where the arc runs as it comes (lane 1,
    # top row, the arc rising up lane 1 there; until 1.9.1 the middle row, which the arc passes 0.4 s earlier, was
    # taken as in its way): it steps out of the arc's way (to its own side); refused, it is back where it was, and
    # undo puts it back too
    spec = [(39.0, 1, 0, 0, 1), (40.0, 1, 0, 0, 0), (44.0, 1, 0, 0, 1),
            (39.5, 3, 0, 1, 1), (40.25, 3, 0, 1, 0), (40.75, 1, 2, 1, 1), (41.5, 3, 0, 1, 0), (42.5, 3, 0, 1, 1)]
    lv = mk(spec)
    arcs: list = []
    e = VA.try_span(lv, arcs, [], "ending", 40.0, 41.6, music, grid, beat_of, [])
    blk = next(n for n in lv.notes if n.c == 1 and abs(n.t - 40.75) < 1e-3)
    if e is None or e["hand"] != "L" or blk.x < 2 or not e.get("stepped"):
        fails.append(f"voice arcs: the other hand's block on a sung ending's curve did not step aside "
                     f"({e and e['hand']}, at {(blk.x, blk.y)})")
    elif (VA.undo(lv, arcs, e), (blk.x, blk.y))[1] != (1, 2) or arcs or len(lv.notes) != len(spec):
        fails.append("voice arcs: a block stepped aside for an arc not put back with it")
    lv = mk(spec)
    e = VA.try_span(lv, [], [], "ending", 40.0, 41.6, music, grid, beat_of, [], accept=lambda: False)
    if e is not None or any((n.x, n.y) != (x, y) for n, (_, x, y, _, _) in zip(lv.notes, sorted(spec))):
        fails.append("voice arcs: a block stepped aside for a refused arc was left there")
    # the right hand's sung ending from a block cut up-left, the left hand playing on under that curve (its block at
    # 40.5 s at the top of lane 1, where the curve runs then; its blocks cannot step aside here): the first cut is
    # turned up (the same swing) and the arc curves out on its own side; refused, the cut turns back
    real_clear = E_._clear_arc_way
    E_._clear_arc_way = lambda *a_, **k_: False
    try:
        spec = [(39.5, 3, 1, 1, 7), (40.0, 2, 1, 1, 4), (43.0, 3, 0, 1, 1), (39.0, 0, 0, 0, 0), (40.5, 1, 2, 0, 1),
                (40.75, 1, 1, 0, 0), (41.0, 1, 2, 0, 1), (41.25, 0, 1, 0, 0), (42.5, 0, 0, 0, 1)]
        e = VA.try_span(mk(spec), [], [], "ending", 40.0, 41.6, music, grid, beat_of, [])
        if e is None or e["hand"] != "R" or e["first"].d != 0 or e["head_was"] != 4 or e["removed"]:
            fails.append(f"voice arcs: a first cut sending the arc over the other hand's blocks not turned "
                         f"({e and (e['hand'], e['first'].d, e['removed'])})")
        lv = mk(spec)
        e = VA.try_span(lv, [], [], "ending", 40.0, 41.6, music, grid, beat_of, [], accept=lambda: False)
        if e is not None or next(n for n in lv.notes if n.c == 1 and abs(n.t - 40.0) < 1e-3).d != 4:
            fails.append("voice arcs: a first cut turned for a refused arc did not turn back")
    finally:
        E_._clear_arc_way = real_clear
    import fix_arcs as FA
    line = FA.miss_line({"kind": "held", "t0": 94.6, "t1": 95.21, "why": ["right hand: b", "left hand: a"]})
    if line != "no arc over the held note at 1:34.60-1:35.21: left hand: a; right hand: b":
        fails.append(f"voice arcs: fix_arcs' line for an item left as it was: {line}")
    print("voice arcs: a held note's arc from 0.4 s before over singing; a sung ending's arc only where the audit "
          "counts it; another landing after a refused one; a next block in the way gives way; no landing on the "
          "first block's swing; each hand's reason for no arc; a dot turned into the hand's cut, or a first block "
          "added on the voice's attack (a held note's early one too), both undone with a refused arc; the other "
          "hand's block on the curve stepped aside, a first cut turned off the other hand, both undone too" if not fails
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
    times are kept per voice content; a lead-in's voice is the old one moved (carry_over); a cache
    file is written whole or not at all (write_whole). The separators are stood in for: no model
    runs, and the cache is a temporary one."""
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
        # a cache file is written whole or not at all: a write that fails leaves the file as it was,
        # one another run holds open is left as it was (Windows) or replaced (elsewhere), never half
        # written, and no file of a write is left behind
        note = cache / f"{key}.json"
        before = note.read_bytes()

        def half(p):
            p.write_text('{"audio_crc": "', encoding="utf-8")
            raise OSError("disk full")
        try:
            vocals.write_whole(note, half)
        except OSError:
            pass
        if note.read_bytes() != before:
            fails.append("voice cache: a write that failed left its file half written")
        wait, vocals.WHOLE_WAIT_S = vocals.WHOLE_WAIT_S, 0.3
        try:
            voice = vocals.cached_stem(src)
            with open(voice, "rb"):
                vocals._write_flac(voice, np.full(2 * SR, 0.01, np.float32))
            if len(sf.read(str(voice), dtype="float32")[0]) not in (2 * SR, 3 * SR):
                fails.append("voice cache: a voice written while another run read it is half written")
        finally:
            vocals.WHOLE_WAIT_S = wait
        left = sorted(p.name for p in cache.iterdir() if ".tmp" in p.name)
        if left:
            fails.append(f"voice cache: writes left their files behind ({', '.join(left)})")
        # the same audio written again as a float WAV (create_song's prepared audio, on every
        # build) keeps its key: libsndfile's PEAK chunk holds the time of writing and is left out;
        # a file without one keeps the key it always had (the whole file's checksum)
        import zlib
        if vocals._crc(src) != f"{zlib.crc32(src.read_bytes()):08x}":
            fails.append("voice cache: a WAV without a PEAK chunk got a new key (its kept voice is lost)")
        # the beat model's beats go with the audio, with no voice separated: to a song's egg (alias), and moved by a
        # lead-in (carry_over: 1.5 s later, those past the new end left out); until 1.9.0 the checks then had none
        import beat_model as BM
        plain = tmp / "beats-test.wav"
        sf.write(str(plain), (np.random.default_rng(9).standard_normal(4 * SR) * 0.1).astype(np.float32), SR)
        np.savez(cache / f"{vocals._crc(plain)}.beats.npz", beats=np.array([0.5, 1.0, 1.5, 2.5, 3.5]),
                 downbeats=np.array([0.5, 2.5]), model=BM.MODEL)
        egg_, moved_ = tmp / "beats-test-egg.wav", tmp / "beats-test-moved.wav"
        sf.write(str(egg_), (np.random.default_rng(10).standard_normal(4 * SR) * 0.1).astype(np.float32), SR)
        sf.write(str(moved_), (np.random.default_rng(11).standard_normal(4 * SR) * 0.1).astype(np.float32), SR)
        vocals.alias(egg_, plain)
        vocals.carry_over(plain, moved_, 1.5, 4.0)
        got_a, got_m = BM.cached(egg_), BM.cached(moved_)
        if got_a is None or list(got_a[0]) != [0.5, 1.0, 1.5, 2.5, 3.5]:
            fails.append(f"voice cache: the beat model's beats not kept for a song's egg with no voice ({got_a})")
        if got_m is None or list(got_m[0]) != [2.0, 2.5, 3.0, 4.0] or list(got_m[1]) != [2.0, 4.0]:
            fails.append(f"voice cache: the beat model's beats not moved with a lead-in ({got_m})")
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
    print("voice cache: separated again by model, word times per voice, moved with a lead-in, written whole, the beat "
          "model's beats kept with the audio" if not fails else "voice cache: FAILED")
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
    # a file that leaves out a sung chant (the aligner is seldom sure of one) is not taken for a better one by
    # a few sure words more; one clearly surer of the words it has still is (align.ranked: LEFT_OUT_W a word)
    plain_ = [(t, "Mira tolu sen", e) for t, e in zip(tags, nxt)]
    full = sorted(plain_ + [(t + 1.5, "Ta lo ta lo ta lo", t + 2.0) for t in tags[:4]])

    def stand_in(sure_lines, sure_chant):
        def al(_vp, lines):
            out, seen = [], {"line": 0, "chant": 0}
            chanted = any(text.startswith("Ta") for _, text, _ in lines)
            for i, (t0, text, _) in enumerate(lines):
                kind = "chant" if text.startswith("Ta") else "line"
                for k, w in enumerate(text.split()):
                    sure = not chanted or seen[kind] < (sure_chant if kind == "chant" else sure_lines)
                    seen[kind] += 1
                    out.append({"t": t0 + 0.2 * k, "word": w, "line": i, "k": k, "score": 0.9 if sure else 0.1})
            return out
        return al
    close = align.compare(vp, [("chant left out", plain_), ("full", full)], align=stand_in(18, 3))
    clear = align.compare(vp, [("chant left out", plain_), ("full", full)], align=stand_in(10, 2))
    if [r["name"] for r in close or []][:1] != ["full"] or [r["name"] for r in clear or []][:1] != ["chant left out"]:
        fails.append(f"lyrics compare: a file leaving out a chant taken by a few sure words, or a clearly surer one not "
                     f"({[(r['name'], r['sure'], r['total']) for r in close or []]} / {[(r['name'], r['sure'], r['total']) for r in clear or []]})")
    # one that adds lines the voice never sings (credits, an outro: the aligner fits none of their words) gains
    # nothing by them: of two as sure, the one without them
    tail = max(e for _, _, e in plain_)
    padded = plain_ + [(tail + 2.0 * j, "Rela vin sa kumo", tail + 2.0 * j + 1.5) for j in range(8)]

    def unsung(_vp, lines):
        return [{"t": t0 + 0.2 * k, "word": w, "line": i, "k": k, "score": 0.9}
                for i, (t0, text, _) in enumerate(lines) if not text.startswith("Rela") for k, w in enumerate(text.split())]
    pad = align.compare(vp, [("padded", padded), ("as sung", plain_)], align=unsung)
    if [r["name"] for r in pad or []][:1] != ["as sung"]:
        fails.append(f"lyrics compare: a file padded with lines nobody sings taken for a better one "
                     f"({[(r['name'], r['sure'], r['total'], r.get('left_out')) for r in pad or []]})")
    print("lyrics compare: a loudness shift kept only when the aligner agrees; the surest candidate first, a file "
          "leaving out a chant only when clearly surer, none for unsung lines it adds" if not fails else "lyrics compare: FAILED")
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


def lyrics_onset_checks(tmp: Path) -> list[str]:
    """align.compare's timing check (align.leads, onsets, timed_better): of two lyrics files about as sure,
    the one whose tags sit where the voice comes in goes first, though the aligner (stood in for) is a few
    words surer of the other, timed half a second early (as it often is): judged by where the aligner puts
    the lines' sure first words against their tags, or by the voice's entrances when it is sure of too few
    first words; one clearly surer stays first. A find-shift the aligner is clearly surer with but that moves
    the tags off the voice is not kept; one that moves late tags onto it is."""
    import align
    fails = []
    tags = [3.0 + 4.0 * i for i in range(10)]
    y = np.zeros(45 * SR, np.float32)
    rng = np.random.default_rng(11)
    for t in tags:                                          # (the voice: 2.5 s from each tag, quiet between)
        y[int(t * SR):int((t + 2.5) * SR)] = rng.standard_normal(int(2.5 * SR)).astype(np.float32) * 0.3
    vp = tmp / "onset-voice.wav"
    sf.write(str(vp), y, SR)
    nxt = tags[1:] + [43.0]
    on = [(t, "Kesu tava lemi sora", e) for t, e in zip(tags, nxt)]
    early = [(t - 0.5, x, e - 0.5) for t, x, e in on]

    def stand_in(sure_of):
        """Sure of sure_of(how far the lines' first tag is from the voice's first entrance) words, each where
        the voice sings it (LEAD_S after its entrance, then a word every 0.3 s), as the aligner finds them."""
        def al(_vp, lines):
            n = sure_of(lines[0][0] - tags[0])
            return [{"t": tags[i] + align.LEAD_S + 0.3 * k, "word": w, "line": i, "k": k,
                     "score": 0.9 if 4 * i + k < n else 0.1}
                    for i, (_t0, text, _) in enumerate(lines) for k, w in enumerate(text.split())]
        return al
    close = align.compare(vp, [("early", early), ("on the voice", on)],
                          align=stand_in(lambda off: 32 if off < -0.25 else 30))
    clear = align.compare(vp, [("early", early), ("on the voice", on)],
                          align=stand_in(lambda off: 34 if off < -0.25 else 24))
    got = [(r["name"], r["sure"], r.get("lead"), r.get("lead_n"), r.get("timed_better")) for r in close or []]
    if not close or close[0]["name"] != "on the voice" or close[0].get("timed_better") != "early" \
            or abs((close[0].get("lead") or 9) - align.LEAD_S) > 0.01 or abs((close[1].get("lead") or 9) - align.LEAD_S - 0.5) > 0.01:
        fails.append(f"lyrics onsets: of two files about as sure, the one timed off the voice first: {got}")
    elif not clear or clear[0]["name"] != "early" or clear[0].get("timed_better"):
        fails.append(f"lyrics onsets: a clearly surer file not first: "
                     f"{[(r['name'], r['sure'], r.get('onset')) for r in clear or []]}")
    # ... but not one that leaves out sung words the other has (its last two lines' "ooh" alone: 6 words)
    short = on[:8] + [(t, "Kesu", e) for t, _, e in on[8:]]
    fewer = align.compare(vp, [("early", early), ("on the voice", short)],
                          align=stand_in(lambda off: 32 if off < -0.25 else 30))
    if not fewer or fewer[0]["name"] != "early" or fewer[0].get("timed_better"):
        fails.append(f"lyrics onsets: a file timed better but leaving out 6 sung words taken first: "
                     f"{[(r['name'], r['sure'], r.get('left_out'), r.get('timed_better')) for r in fewer or []]}")
    # find-shift: the aligner sure of 36 words (of 40) with the lines 0.45-1.05 s earlier, 12 as they are
    off_voice = align.compare(vp, [("on the voice", on)], find=True,
                              align=stand_in(lambda off: 36 if abs(off + 0.75) <= 0.3 else 12))
    late = [(t + 0.75, x, e + 0.75) for t, x, e in on]
    onto = align.compare(vp, [("late", late)], find=True,
                         align=stand_in(lambda off: 36 if abs(off) <= 0.3 else 12))
    r0, r1 = (off_voice or [{}])[0], (onto or [{}])[0]
    if r0.get("shift") != 0.0 or r0.get("sure") != 12 or not r0.get("shift_refused"):
        fails.append(f"lyrics onsets: a shift moving the tags off the voice's entrances kept ({r0.get('shift')} s, "
                     f"{r0.get('sure')} sure, tried {r0.get('tried')})")
    elif abs(r1.get("shift", 0.0) + 0.75) > 0.3 or r1.get("shift_refused") or r1.get("sure") != 36:
        fails.append(f"lyrics onsets: a shift moving late tags onto the voice's entrances not kept "
                     f"({r1.get('shift')} s, {r1.get('sure')} sure, refused {r1.get('shift_refused')})")
    # the rule itself: the first words' lead decides when both files have LEAD_MIN of them, else the entrances
    lines = [(1.0, "Mira tolu", 2.0), (3.0, "Vela hoka", 4.0)]
    ws = [{"t": 1.2, "line": 0, "k": 0, "score": 0.9}, {"t": 3.1, "line": 1, "k": 0, "score": 0.9},
          {"t": 3.5, "line": 1, "k": 1, "score": 0.9}, {"t": 1.0, "line": 0, "k": 1, "score": 0.2}]
    if align.leads(lines, ws) != (0.15, 2):
        fails.append(f"lyrics leads: the median of the sure first words against their tags is not (0.15, 2): "
                     f"{align.leads(lines, ws)}")
    n = align.LEAD_MIN
    on_t, late_t = {"lead": align.LEAD_S, "lead_n": n}, {"lead": align.LEAD_S - 0.4, "lead_n": n}
    few = {"lead": align.LEAD_S, "lead_n": n - 1, "onset": 0.1, "onset_n": 10}
    far = {"lead": align.LEAD_S - 0.4, "lead_n": n, "onset": 0.5, "onset_n": 10}
    near = {"lead": align.LEAD_S - 0.05, "lead_n": n}
    if not align.timed_better(on_t, late_t) or align.timed_better(late_t, on_t) or align.timed_better(on_t, near) \
            or not align.timed_better(few, far) or align.timed_better(far, few):
        fails.append("lyrics leads: timed_better does not judge by the first words' lead (0.4 s off against on time; "
                     "0.05 s is no difference), or by the voice's entrances when one file has too few first words")
    print("lyrics onsets: of files about as sure, the one timed on the voice first (by the first words' lead, or the "
          "voice's entrances); a shift off the voice not kept, one onto it kept" if not fails else "lyrics onsets: FAILED")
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
    note = tmp / "note.lrc"
    note.write_text("[00:02.00]Mira tolu sen\n[00:06.00][Muzi kana]\n[00:12.00]Vela hoka\n", encoding="utf-8")
    if [(t0, text, t1) for t0, text, t1 in create_song.song_lyrics(None, str(note))] != [(2.0, "Mira tolu sen", 6.0),
                                                                                        (12.0, "Vela hoka", 22.0)]:
        fails.append(f"lyrics: a note in square brackets read as a sung line: {create_song.song_lyrics(None, str(note))}")
    moved = create_song.move_lrc("[ar:x]\n[00:59.996]la la\n[00:00.50]na\n", lambda t: None if t < 1.0 else t + 2.0)
    if moved != "[ar:x]\n[01:02.00]la la\n":
        fails.append(f"lyrics: LRC times not moved whole: {moved!r}")
    # a line with several time tags is sung at each; [mm:ss:xx] is a time too; an enhanced lrc's word times are no
    # words, and move with the line (until 1.9.0: the first tag only, the others and the word times read as words)
    multi = tmp / "multi.lrc"
    multi.write_text("[ti:x]\n[00:12.00][00:45.50]Mira tolu\n[01:02:50]Vela <01:03.10>hoka\n[01:10.00]\n", encoding="utf-8")
    got = [(t0, text) for t0, text, _ in create_song.song_lyrics(None, str(multi)) or []]
    if got != [(12.0, "Mira tolu"), (45.5, "Mira tolu"), (62.5, "Vela hoka")] or create_song.is_plain(multi):
        fails.append(f"lyrics: a line's other time tags, a [mm:ss:xx] tag or word times misread: {got}")
    moved = create_song.move_lrc("[00:12.00][00:45.50]Mira tolu\n[01:02:50]Vela <01:03.10>hoka\n", lambda t: t + 1.0)
    if moved != "[00:13.00][00:46.50]Mira tolu\n[01:03.50]Vela <01:04.10>hoka\n":
        fails.append(f"lyrics: a line's other time tags or word times not moved: {moved!r}")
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
    # lines starting in the song's last second or after its end (a longer version's repeats) are left out, said
    end_info = {}
    ended_l = create_song.after_the_end(create_song.Lyrics([(10.0, "Mira tolu", 14.0), (14.0, "Vela hoka", 19.5),
                                                            (19.5, "Dolo vani", 24.0)], [(9.0, "Chorus")]), 20.0, end_info)
    if [tuple(x) for x in ended_l] != [(10.0, "Mira tolu", 14.0), (14.0, "Vela hoka", 19.5)] \
            or getattr(ended_l, "labels", None) != [(9.0, "Chorus")] or "after the song ends" not in str(end_info) \
            or create_song.after_the_end([(10.0, "Mira tolu", 14.0)], 20.0) != [(10.0, "Mira tolu", 14.0)]:
        fails.append(f"lyrics: lines after the song's end not left out: {list(ended_l)} {end_info}")
    print("lyrics: badly timed ones flagged, moved with the audio, labels kept, lines after the song's end left out"
          if not fails else "lyrics: FAILED")
    return fails


def lyrics_on_voice_checks(tmp: Path) -> list[str]:
    """Lyric lines where the voice sings them (align.on_voice): a line whose first word the aligner is
    sure of starts there, one without moves as the lines near it (or the song's) when they agree, a slip
    of the aligner moves as its neighbours, a line with no words and lines whose words disagree stay, a
    line never moves before the one before it, an end that was the next line's start stays it. The build
    uses the moved lines (attach_words) and keeps the moves (save_lyric_moves); song_lyrics(on_voice)
    reads them for check.py and the audit, a moves file of other lyrics moves nothing, and swap_audio
    moves it with the lyrics."""
    import types
    import align
    import swap_audio
    import vocals
    fails = []
    lines = [(10.0, "Mira tolu dena", 14.0), (14.0, "Vela hoka sun", 18.0), (18.0, "Dolo vani", 20.0),
             (30.0, "Yoma rina", 34.0), (34.0, "Kesu mano", 38.0), (38.0, create_song.UNWRITTEN, 42.0),
             (42.0, "Sela kori", 46.0)]
    w = lambda t, i, k, sc: {"t": t, "end": t + 0.3, "word": "x", "line": i, "k": k, "score": sc}   # noqa: E731
    words = [w(10.8, 0, 0, 0.9), w(14.81, 1, 0, 0.8), w(18.79, 2, 0, 0.7), w(30.82, 3, 0, 0.3), w(31.5, 3, 1, 0.9),
             w(34.8, 4, 0, 0.9), w(44.0, 6, 0, 0.9)]        # (line 6's first word 2 s after its tag: a slip)
    out, moves, how = align.on_voice(lines, words)
    want = [10.8, 14.81, 18.79, 30.8, 34.8, 38.0, 42.8]
    if [round(x[0], 2) for x in out] != want or how["own"] != 4 or how["near"] != 2:
        fails.append(f"lyrics on the voice: lines not moved where sung: {[round(x[0], 2) for x in out]} {how}")
    if round(out[0][2], 2) != 14.81 or round(out[2][2], 2) != 20.79:
        fails.append(f"lyrics on the voice: a line's end not moved with it: {out[:3]}")
    spread = [w(10.8, 0, 0, 0.9), w(13.6, 1, 0, 0.9), w(18.3, 2, 0, 0.9), w(31.1, 3, 0, 0.9)]
    out2, mv2, _ = align.on_voice(lines, spread)
    if mv2[4] or mv2[6]:
        fails.append(f"lyrics on the voice: lines moved by words that disagree: {mv2}")
    far = [w(14.5, 0, 0, 0.9), w(18.5, 1, 0, 0.9), w(22.5, 2, 0, 0.9), w(34.5, 3, 0, 0.9)]
    if any(align.on_voice(lines, far)[1]):
        fails.append("lyrics on the voice: lines moved 4.5 s (lyrics of another version)")
    # a line not moved by its own first word keeps to its own sure words: moved half a second earlier with
    # the lines near it, a line whose first word comes 1.3 s after its tag (placed unsurely) starts no earlier
    # than 2 s before its first sure word; one whose first word (fairly sure) is just before its sure words
    # starts there; a chant's repeats ("su su su") are no such words
    own_lines = [(10.0, "Mira tolu", 13.0), (14.0, "Vela hoka", 17.0), (18.0, "Dolo vani", 21.0),
                 (22.0, "Tavi sela kori", 25.0), (26.0, "Su su su", 29.0), (30.0, "Yoma rina", 33.0),
                 (34.0, "Tana mira sun", 37.0)]
    wn = lambda t, i, k, sc, word: {"t": t, "end": t + 0.3, "word": word, "line": i, "k": k, "score": sc}   # noqa: E731
    own_words = [wn(9.5, 0, 0, 0.9, "Mira"), wn(13.5, 1, 0, 0.9, "Vela"), wn(17.5, 2, 0, 0.9, "Dolo"),
                 wn(23.3, 3, 0, 0.25, "Tavi"), wn(24.3, 3, 1, 0.9, "sela"), wn(24.8, 3, 2, 0.8, "kori"),
                 wn(25.2, 4, 0, 0.3, "Su"), wn(26.6, 4, 1, 0.9, "su"), wn(27.0, 4, 2, 0.9, "su"),
                 wn(29.5, 5, 0, 0.9, "Yoma"), wn(33.0, 6, 0, 0.5, "Tana"), wn(33.4, 6, 1, 0.9, "mira"),
                 wn(33.8, 6, 2, 0.9, "sun")]
    o_out, _, o_how = align.on_voice(own_lines, own_words)
    if [round(x[0], 2) for x in o_out] != [9.5, 13.5, 17.5, 22.3, 25.5, 29.5, 33.0] or o_how.get("words") != 2:
        fails.append(f"lyrics on the voice: a line not kept to its own sure words: {[round(x[0], 2) for x in o_out]} {o_how}")
    # a line whose sure first word is where its tag is (0.03 s on: no move) stays there, though its next sure words
    # come 3.5 s later (a first word held long): until 1.9.0 it lost its first word's say, and its later words
    # pushed it 1.5 s late
    held_lines = [(6.0, "Kesu lemi", 9.0), (10.0, "Oma tavi sela", 15.0), (16.0, "Yoma rina", 19.0)]
    held_words = [wn(6.0, 0, 0, 0.9, "Kesu"), wn(10.03, 1, 0, 0.9, "Oma"), wn(13.5, 1, 1, 0.9, "tavi"),
                  wn(13.8, 1, 2, 0.9, "sela"), wn(16.0, 2, 0, 0.9, "Yoma")]
    h_out = [round(x[0], 2) for x in align.on_voice(held_lines, held_words)[0]]
    if h_out != [6.0, 10.0, 16.0]:
        fails.append(f"lyrics on the voice: a line at its own sure first word moved by its later words: {h_out}")
    # outside its bounds a line goes to its first word where the aligner placed it (0.39) between them, not the
    # earliest; a first word 0.2 sure right before its next word, sure, is where its line starts (sung over a
    # beat), with only that one sure word after it; one 0.1 sure is not (the line moves with the lines near it)
    at_lines = [(10.0, "Mira tolu", 13.0), (14.0, "Vela hoka", 17.0), (18.0, "Dolo vani", 21.0),
                (22.0, "Tavi sela kori", 25.0), (26.0, "Yoma rina", 29.0), (30.0, "Tana mira", 33.0),
                (34.0, "Kesu lemi", 37.0)]
    at_words = [wn(9.5, 0, 0, 0.9, "Mira"), wn(13.5, 1, 0, 0.9, "Vela"), wn(17.5, 2, 0, 0.9, "Dolo"),
                wn(23.3, 3, 0, 0.39, "Tavi"), wn(24.3, 3, 1, 0.9, "sela"), wn(24.8, 3, 2, 0.8, "kori"),
                wn(26.4, 4, 0, 0.2, "Yoma"), wn(26.8, 4, 1, 0.9, "rina"),
                wn(30.4, 5, 0, 0.1, "Tana"), wn(30.8, 5, 1, 0.9, "mira")]
    a_out = [round(x[0], 2) for x in align.on_voice(at_lines, at_words)[0]]
    if a_out != [9.5, 13.5, 17.5, 23.3, 26.4, 29.5, 33.5]:
        fails.append(f"lyrics on the voice: a line not at its first word within its bounds, or a first word its sure "
                     f"next word vouches for not where its line starts: {a_out}")
    # a first word 3.4 s after its tag, its sure next word right after it, starts its line (it had stayed with the
    # lines near it, in a silence): the lines near it agree where they are sung, so its own time alone is wrong
    far_lines = [(10.0, "Mira tolu", 13.0), (14.0, "Vela hoka", 17.0), (18.0, "Dolo vani kesu", 24.0),
                 (24.0, "Yoma rina", 27.0)]
    far_words = [wn(10.0, 0, 0, 0.9, "Mira"), wn(14.0, 1, 0, 0.9, "Vela"), wn(21.4, 2, 0, 0.5, "Dolo"),
                 wn(21.7, 2, 1, 0.9, "vani"), wn(22.1, 2, 2, 0.9, "kesu"), wn(24.0, 3, 0, 0.9, "Yoma")]
    f_out = [round(x[0], 2) for x in align.on_voice(far_lines, far_words)[0]]
    if f_out != [10.0, 14.0, 21.4, 24.0]:
        fails.append(f"lyrics on the voice: a line whose first word is over 3 s from its tag not moved there: {f_out}")
    # a line the lyrics end with a pause whose sure words all come after the pause starts is sung after it (the
    # line and the pause swapped); one with a sure word before the pause, or followed by the next line, is not
    p_lines = [(10.0, "Mira tolu", 13.0), (14.0, "Vela hoka sumi", 16.0), (22.0, "Dolo vani kesu", 25.0),
               (26.0, "Yoma rina tavi", 28.0), (31.0, "Tana mira", 34.0)]
    p_words = [wn(10.0, 0, 0, 0.9, "Mira"), wn(10.5, 0, 1, 0.9, "tolu"), wn(17.0, 1, 0, 0.5, "Vela"),
               wn(17.4, 1, 1, 0.9, "hoka"), wn(17.8, 1, 2, 0.9, "sumi"), wn(24.1, 2, 0, 0.9, "Dolo"),
               wn(24.5, 2, 1, 0.9, "vani"), wn(25.2, 2, 2, 0.9, "kesu"), wn(27.5, 3, 0, 0.9, "Yoma"),
               wn(28.4, 3, 1, 0.9, "rina"), wn(28.8, 3, 2, 0.9, "tavi"), wn(31.0, 4, 0, 0.9, "Tana")]
    p_out = align.sung_after_pause(p_lines, p_words)
    if p_out != [(1, 14.0, 17.4)]:
        fails.append(f"lyrics on the voice: a line sung after the pause the lyrics end it with not found: {p_out}")
    # such a line, its first word 7 s after its tag, goes there when the lines near it agree where they are sung
    # (the line before it ends where it did); with no agreement near it, as far as any line moves
    s_lines = [(10.0, "Mira tolu", 13.0), (14.0, "Vela hoka", 18.0), (18.0, "Dolo vani kesu", 20.0),
               (30.0, "Yoma rina", 33.0), (34.0, "Tana mira", 37.0)]
    s_words = [wn(10.0, 0, 0, 0.9, "Mira"), wn(14.0, 1, 0, 0.9, "Vela"), wn(25.0, 2, 0, 0.5, "Dolo"),
               wn(25.4, 2, 1, 0.9, "vani"), wn(25.8, 2, 2, 0.9, "kesu"), wn(30.0, 3, 0, 0.9, "Yoma"),
               wn(34.0, 4, 0, 0.9, "Tana")]
    s_out = [(round(a, 2), round(c, 2)) for a, _, c in align.on_voice(s_lines, s_words)[0]]
    lone = [(round(a, 2), round(c, 2)) for a, _, c in
            align.on_voice(s_lines[1:3], [dict(w, line=w["line"] - 1) for w in s_words if w["line"] in (1, 2)])[0]]
    if s_out[1:3] != [(14.0, 18.0), (25.0, 27.0)] or lone != [(14.0, 21.0), (21.0, 23.0)]:
        fails.append(f"lyrics on the voice: a line timed in the pause before it not moved where it is sung: {s_out} {lone}")
    # a line started in the middle of its singing whose first word, however unsure, lies where the voice comes in
    # after a pause starts there (a pickup 0.7 s before its sure next word); not where the line already starts on
    # such a place, where the line before it is still sung, or with no pause there
    pz_lines = [(10.0, "Mira tolu", 12.0), (14.0, "Vela hoka sumi", 17.0), (18.0, "Dolo vani", 21.0)]
    pz_words = [wn(10.0, 0, 0, 0.9, "Mira"), wn(10.5, 0, 1, 0.9, "tolu"), wn(13.3, 1, 0, 0.15, "Vela"),
                wn(14.0, 1, 1, 0.9, "hoka"), wn(14.5, 1, 2, 0.9, "sumi"), wn(18.0, 2, 0, 0.9, "Dolo")]
    pz = lambda ps, ws=pz_words: [round(x[0], 2) for x in align.on_voice(pz_lines, ws, ps)[0]]   # noqa: E731
    still = [dict(w, end=13.4) if w["word"] == "tolu" else w for w in pz_words]
    if pz([13.28]) != [10.0, 13.28, 18.0] or pz([13.28, 14.0]) != [10.0, 14.0, 18.0] or pz([12.0]) != [10.0, 14.0, 18.0] \
            or pz([13.28], still) != [10.0, 14.0, 18.0] or align.on_voice(pz_lines, pz_words, [13.28])[2].get("pause") != 1:
        fails.append(f"lyrics on the voice: a line's first word where the voice comes in after a pause not taken (or taken "
                     f"where it should not be): {pz([13.28])} {pz([13.28, 14.0])} {pz([12.0])} {pz([13.28], still)}")
    # where the voice comes in after a pause: the first 10 ms 10 dB over the quiet before it (a voice made up of
    # two notes after silences, a dip of 6 dB in the middle of one not counted)
    sr_ = 16000
    tone = lambda d, amp: amp * np.sin(2 * np.pi * 220 * np.arange(int(d * sr_)) / sr_)   # noqa: E731
    v_ = np.concatenate([np.zeros(sr_), tone(1.0, 0.3), tone(0.3, 0.15), tone(0.7, 0.3), np.zeros(sr_ // 2), tone(1.0, 0.3)])
    vw = tmp / "pause_voice.wav"
    sf.write(str(vw), v_.astype(np.float32), sr_)
    pe = [round(float(t), 2) for t in align.pause_ends(vw)]
    if pe != [1.0, 3.5]:
        fails.append(f"lyrics on the voice: where the voice comes in after a pause wrong: {pe}")
    # a line whose sure first word comes 0.8 s before its tag while the lines near it moved 0.2 s later (taken
    # for a slip) starts there when its next sure words follow it ("Kesu kesu tava lemi": the repeat left out);
    # one whose first word is 2 s before them is a slip: the line moves with the lines near it
    slip_lines = [(10.0, "Mira tolu", 13.0), (14.0, "Vela hoka", 17.0), (18.0, "Dolo vani", 21.0),
                  (22.0, "Kesu kesu tava lemi", 26.0), (26.0, "Yoma rina", 29.0)]
    near_words = [wn(10.2, 0, 0, 0.9, "Mira"), wn(14.2, 1, 0, 0.9, "Vela"), wn(18.2, 2, 0, 0.9, "Dolo"),
                  wn(26.2, 4, 0, 0.9, "Yoma")]
    sung = near_words + [wn(21.2, 3, 0, 0.7, "Kesu"), wn(21.6, 3, 1, 0.8, "kesu"), wn(22.0, 3, 2, 0.95, "tava"),
                         wn(22.3, 3, 3, 0.9, "lemi")]
    slip = near_words + [wn(19.6, 3, 0, 0.7, "Kesu"), wn(22.2, 3, 1, 0.9, "kesu"), wn(22.6, 3, 2, 0.9, "tava"),
                         wn(22.9, 3, 3, 0.9, "lemi")]
    got_sung = round(align.on_voice(slip_lines, sung)[0][3][0], 2)
    got_slip = round(align.on_voice(slip_lines, slip)[0][3][0], 2)
    if got_sung != 21.2 or got_slip != 22.2:
        fails.append(f"lyrics on the voice: a sure first word its next words follow not where the line starts "
                     f"({got_sung}, want 21.2), or a slip taken ({got_slip}, want 22.2)")
    tight = [(10.0, "Mira tolu", 10.3), (10.3, "Vela hoka", 14.0)]
    t_out = align.on_voice(tight, [w(10.6, 0, 0, 0.9), w(10.2, 1, 0, 0.9)])[0]
    if not t_out[1][0] > t_out[0][0]:
        fails.append(f"lyrics on the voice: a line moved before the one before it: {t_out}")
    # the build: the lines it uses, the report, the moves it keeps; check.py's and the audit's lines
    # the second look: each line from the look the aligner fits better, never out of order
    first_ = [w(10.8, 0, 0, 0.5), w(11.2, 0, 1, 0.5), w(14.8, 1, 0, 0.9), w(18.8, 2, 0, 0.7)]
    second_ = [w(10.85, 0, 0, 0.9), w(11.25, 0, 1, 0.8), w(14.5, 1, 0, 0.4), w(9.0, 2, 0, 0.95)]
    best_ = align.better_lines(first_, second_, 3)
    if [(x["line"], x["t"]) for x in best_] != [(0, 10.85), (0, 11.25), (1, 14.8), (2, 18.8)]:
        fails.append(f"lyrics on the voice: the better look not kept line by line: {[(x['line'], x['t']) for x in best_]}")
    real_wt, real_al, real_stem = align.word_times, align._aligned, vocals.stem_path
    try:
        align.word_times = lambda voice, lyr: words
        align._aligned = lambda *args_: []                 # (the second look finds nothing better here)
        vocals.stem_path = lambda src, folder=None: Path("voice.flac")
        a = types.SimpleNamespace(lyrics=create_song.Lyrics(list(lines), [(25.0, "Chorus")]), voice=object(),
                                  voice_src="song.ogg")
        info = {}
        create_song.attach_words(a, info)
    finally:
        align.word_times, align._aligned, vocals.stem_path = real_wt, real_al, real_stem
    if [round(x[0], 2) for x in a.lyrics] != want or getattr(a.lyrics, "labels", None) != [(25.0, "Chorus")] \
            or "6 of 7 lines moved" not in str(info.get("lyrics_on_voice")) or len(a.lyric_moves or []) != 6:
        fails.append(f"lyrics on the voice: the build's lines not moved: {info.get('lyrics_on_voice')}")
    f = tmp / "on-voice"
    (f / ".bsmapper").mkdir(parents=True)
    (f / ".bsmapper" / "lyrics.lrc").write_text(
        "".join(f"[00:{t0:05.2f}]{text}\n" for t0, text, _ in lines if text != create_song.UNWRITTEN) + "[00:46.00]\n",
        encoding="utf-8")
    create_song.save_lyric_moves(f, a)
    got = create_song.song_lyrics(f, on_voice=True)
    given = create_song.song_lyrics(f)
    if [round(x[0], 2) for x in got] != [10.8, 14.81, 18.79, 30.8, 34.8, 42.8] or [x[0] for x in given][:2] != [10.0, 14.0]:
        fails.append(f"lyrics on the voice: the kept moves not read back: {[round(x[0], 2) for x in got]}")
    (f / ".bsmapper" / "lyrics.lrc").write_text("[00:10.00]Kana desu\n[00:14.00]Vela hoka sun\n", encoding="utf-8")
    other = create_song.song_lyrics(f, on_voice=True)
    if [round(x[0], 2) for x in other] != [10.0, 14.81]:
        fails.append(f"lyrics on the voice: a moves file of other lyrics moved them: {list(other)}")
    (f / ".bsmapper" / "lyrics.lrc").write_text(
        "".join(f"[00:{t0:05.2f}]{text}\n" for t0, text, _ in lines if text != create_song.UNWRITTEN), encoding="utf-8")
    shift = lambda t: t + 2.0   # noqa: E731
    extra = swap_audio.lyrics_extra(f, shift)
    for name, text in extra.items():
        (f / name).write_text(text, encoding="utf-8")
    after = create_song.song_lyrics(f, on_voice=True)
    if len(extra) != 2 or [round(x[0], 2) for x in after][:2] != [12.8, 16.81]:
        fails.append(f"lyrics on the voice: the moves not moved with the lyrics on an audio swap: "
                     f"{sorted(extra)} {[round(x[0], 2) for x in after]}")
    print("lyrics on the voice: lines moved where sung (own word, near, song), slips and disagreement left, kept "
          "for check.py and the audit, moved on an audio swap" if not fails else "lyrics on the voice: FAILED")
    return fails


def voice_stop_checks(tmp: Path) -> list[str]:
    """A timed line that runs on to the next line's tag over a pause in the singing ends where the voice
    stops (align.voice_stops), read back from the next tag (a breath inside the line never ends it), never
    before the aligner's last word of the line, only with the voice quiet after it (a soft held note keeps
    the line); a line with its own end, or followed at once, keeps it; the build keeps the ends with the
    moves, the tools read them back, and an audio swap moves them."""
    import types
    import align
    import swap_audio
    fails = []
    sr_ = 16000
    tone = lambda d, amp: amp * np.sin(2 * np.pi * 220 * np.arange(int(d * sr_)) / sr_)   # noqa: E731
    gap = lambda d: np.zeros(int(d * sr_))                  # noqa: E731
    # sung 1-4 s with a breath at 2.0-2.15, quiet to 9; sung 9-11, a soft held note (-8 dB) to 14, quiet to 15;
    # sung 15-17, quiet to the end (25 s)
    v_ = np.concatenate([gap(1.0), tone(1.0, 0.3), gap(0.15), tone(1.85, 0.3), gap(5.0), tone(2.0, 0.3),
                         tone(3.0, 0.12), gap(1.0), tone(2.0, 0.3), gap(8.0)])
    vw = tmp / "stop_voice.wav"
    sf.write(str(vw), v_.astype(np.float32), sr_)
    lines = [(1.0, "Mira tolu", 9.0), (9.0, "Vela hoka", 15.0), (15.0, "Dolo vani", 25.0)]
    out, ended = align.voice_stops(vw, lines)
    if [round(x[2], 2) for x in out] != [4.25, 15.0, 17.25] or ended != [0, 2]:
        fails.append(f"line ends: a line running on over a pause not ended where the voice stops (or a soft held "
                     f"note taken for one): {[round(x[2], 2) for x in out]} {ended}")
    own = [(1.0, "Mira tolu", 6.0), (9.0, "Vela hoka", 15.0)]
    if [round(x[2], 2) for x in align.voice_stops(vw, own)[0]] != [6.0, 15.0]:
        fails.append("line ends: a line with an end of its own (an empty tag) moved")
    wd = [{"t": 7.0, "end": 7.5, "word": "tolu", "line": 0, "k": 1, "score": 0.3}]
    if [round(x[2], 2) for x in align.voice_stops(vw, lines, wd)[0]][0] != 9.0:
        fails.append("line ends: a line ended before the aligner's last word of it")
    f = tmp / "voice-stops"
    (f / ".bsmapper").mkdir(parents=True)
    (f / ".bsmapper" / "lyrics.lrc").write_text("[00:01.00]Mira tolu\n[00:09.00]Vela hoka\n", encoding="utf-8")
    a = types.SimpleNamespace(lyric_moves=[(1.0, "Mira tolu", 1.0, 4.25)], lyrics_moved_by=0.0)
    create_song.save_lyric_moves(f, a)
    got = [(round(x[0], 2), round(x[2], 2)) for x in create_song.song_lyrics(f, on_voice=True)]
    if got != [(1.0, 4.25), (9.0, 19.0)]:
        fails.append(f"line ends: the build's end not read back for the tools: {got}")
    for name, text in swap_audio.lyrics_extra(f, lambda t: t + 2.0).items():
        (f / name).write_text(text, encoding="utf-8")
    after = [(round(x[0], 2), round(x[2], 2)) for x in create_song.song_lyrics(f, on_voice=True)]
    if after[0] != (3.0, 6.25):
        fails.append(f"line ends: the end not moved with the lyrics on an audio swap: {after}")
    # a line timed 5 s early into a silence of the voice, its first word (unsure) where the voice comes in, starts
    # there and the line before it keeps its end; not with the voice singing in between, nor 11 s away
    sl = [(10.0, "Mira tolu", 14.0), (14.0, "Vela hoka sun", 22.0), (22.0, "Dolo vani", 26.0)]
    sw = lambda t, i, k, sc: {"t": t, "end": t + 0.3, "word": "x", "line": i, "k": k, "score": sc}   # noqa: E731
    s_words = [sw(10.0, 0, 0, 0.9), sw(12.5, 0, 1, 0.9), sw(19.0, 1, 0, 0.3), sw(19.5, 1, 1, 0.3), sw(20.0, 1, 2, 0.3),
               sw(22.0, 2, 0, 0.9)]
    frames = np.zeros(2600, dtype=bool)
    frames[1000:1350] = frames[1900:2150] = frames[2200:2500] = True
    s_out, _, s_how = align.on_voice(sl, s_words, [10.0, 19.0, 22.0], (frames, 0.01))
    sung_between = frames.copy()
    sung_between[1500:1600] = True
    s_sung = align.on_voice(sl, s_words, [10.0, 15.0, 19.0, 22.0], (sung_between, 0.01))[0]
    far_l = [(10.0, "Mira tolu", 14.0), (14.0, "Vela hoka sun", 34.0), (34.0, "Dolo vani", 38.0)]
    far_w = [sw(10.0, 0, 0, 0.9), sw(30.2, 1, 0, 0.3), sw(34.0, 2, 0, 0.9)]
    far_f = np.zeros(3800, dtype=bool)
    far_f[1000:1350] = far_f[3020:3200] = far_f[3400:3700] = True
    s_far = align.on_voice(far_l, far_w, [10.0, 30.2, 34.0], (far_f, 0.01))[0]
    if [(round(a_, 2), round(c_, 2)) for a_, _, c_ in s_out][:2] != [(10.0, 14.0), (19.0, 22.0)] or s_how.get("silence") != 1 \
            or round(s_sung[1][0], 2) != 14.0 or round(s_far[1][0], 2) != 14.0:
        fails.append(f"line starts: a line timed into a silence before its singing not moved where the voice comes in "
                     f"(or moved over singing, or 16 s away): {s_out} {s_how} {s_sung[1]} {s_far[1]}")
    print("line ends and starts: a line running on over a pause ends where the voice stops (not at a breath, a soft "
          "held note or before its last word), kept for the tools, moved on an audio swap; a line timed into a silence "
          "starts where the voice comes in" if not fails else "line ends and starts: FAILED")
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
    (fix_cubes, fix_arcs, fix_cubes again) keep a record of each change: fix_cubes --undo puts back its
    latest; restore.py puts back the original and keeps the song's own records (moves, look, lyrics,
    audio prep, sounds, a merge record); a tool's --undo leaves a file as it is when another tool
    changed it later (another fixer, an evened ladder still waiting) or while a swapped recording waits;
    a level built again with --replace loses its fix records; a fix_walls record from before 1.4.5
    still undoes. Made-up files: no level is built."""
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

    # fixers in turns: each change its own record (until 1.9.1 the first record took the third change
    # over, and each --undo waited for the other's); no --undo goes over another tool's later change,
    # fix_cubes --undo puts back its latest; restore.py puts back the original
    f = song("turns")
    change(f, "fix_cubes", "B")
    change(f, "fix_arcs", "C")
    change(f, "fix_cubes", "D")
    if len(R.load_manifest(f)["edited"]) != 3:
        fails.append(f"restore: fixers in turns left {len(R.load_manifest(f)['edited'])} records, not one for each change")
    out = R.undo_edits(f, "fix_arcs")
    if cur(f) != "D" or "left as it is" not in out[0]:
        fails.append(f"restore: fix_arcs --undo over another tool's later change: {out}")
    out = R.undo_edits(f, "fix_cubes")
    if cur(f) != "C" or "latest change" not in out[0]:
        fails.append(f"restore: fix_cubes --undo after fixers in turns: {out}")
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


def _isolated_import(script: Path) -> str | None:
    """Does a script import under python -I (isolated: no user packages folder, which userpkgs.py adds back)?
    A failure message with the last line of its error when it does not, whatever the error (until 1.9.1 only a
    missing module counted: a name it imports that was renamed, or an error raised on import, passed)."""
    import subprocess
    run_ = subprocess.run([sys.executable, "-I", "-c", "import runpy, sys; runpy.run_path(sys.argv[1], run_name='probe')",
                           str(script)], capture_output=True, text=True, errors="replace")    # its imports, not its main
    if run_.returncode != 0:
        return f"{script.name} does not run under python -I: " + (run_.stderr.strip().splitlines() or [f"exit {run_.returncode}"])[-1]
    return None


def _at_times(got: list[float], want: list[float], tol: float) -> bool:
    """Are there as many hits as wanted, each within tol of its time? (Until 1.9.1 a check that zipped them
    passed when fewer came back.)"""
    return len(got) == len(want) and all(abs(g - w) <= tol for g, w in zip(got, want))


def _onset_short(d: str, m: dict, floor: float = 0.85) -> str | None:
    """A level's swings on a sound, from its check's measures: a failure when fewer than `floor` of them are,
    or when there is no such measure (until 1.9.1 a missing one passed)."""
    got = m.get("onset_hit_frac")
    if got is None:
        return f"{d}: no measure of its swings on a sound (was the audio read?)"
    return f"{d}: only {got:.0%} of swings on a sound" if got < floor else None


def _verdict(run) -> int:
    """The self-test's exit code from run() (main). A tool's sys.exit inside it (a tool's main() called in the
    self-test's own process) ends the run as a failure, not with the tool's exit code: until 1.9.1 a tool
    that exited with 0 would have ended the run green before its remaining checks."""
    try:
        return run()
    except SystemExit as e:
        print(f"FAIL: a tool's exit ({e.code!r}) ended the self-test before its remaining checks")
        print("self-test FAILED")
        return 1


def _r1_tool(name: str):
    """A development tool of tools/ (audit.py, evaluate.py) imported under a name of its own (the scripts'
    audit.py is "audit")."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"tools_r1_{name}", Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _r1_rows(first: float, last: float, step: float) -> list[tuple]:
    """Blocks every `step` beats, hands in turn (red in lane 1, blue in lane 2, bottom row), each hand cutting
    down and up in turn."""
    rows, k, b = [], 0, first
    while b <= last + 1e-9:
        c = k % 2
        rows.append((round(b, 4), 1 + c, 0, c, 1 if (k // 2) % 2 == 0 else 0))
        k, b = k + 1, b + step
    return rows


def _r1_fp_run(fc, market: Path, lib: Path) -> tuple[int, str]:
    """footprint_check.main on a made-up repository `market` (its MARKET for the run) and library `lib`: the
    exit code and what it printed."""
    import contextlib
    import io
    saved, out = fc.MARKET, io.StringIO()
    fc.MARKET = market
    try:
        with contextlib.redirect_stdout(out):
            rc = fc.main([str(lib)])
    finally:
        fc.MARKET = saved
    return rc, out.getvalue()


def tools_r1_footprint_checks(tmp: Path) -> list[str]:
    """tools/footprint_check.py in 1.9.1. A lyrics file's lines are read as create_song reads them (a line
    with two time tags, a [mm:ss:xx] tag, an enhanced line's word times, a line with no time tag but not a
    note in brackets); a mapper named only in a level's label is a name ("generated" no one's); a name is
    found in any case and in an identifier, a one-word or everyday title only as written; a lyric fragment
    counts in single quotes and backticks (an apostrophe is no quote mark), as a YAML value and with a lyrics
    line's time tag in its quote (until 1.9.1 such a quote was taken for code); a word only such quotes or
    YAML values use is not the repository's own; a name written with escapes in a Python or JSON string is
    found; a quote of two words of a lyric line, or of one word of it written as sung ("ab-cd", "abcccd"), is
    found, not when its words are everyday, sung fillers or the repository's own. Run on made-up
    repositories: a text file in UTF-16 or Windows-1252 is read, one that cannot be read fails the run, a
    name in a file or folder name is found, and what .gitignore keeps local is not searched. Made-up words
    only."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import footprint_check as fc
    fails = []
    base = tmp / "tools-r1-footprint"
    lib = base / "lib"

    def song(name: str, info: dict, lrc: str | None = None):
        s = lib / name
        s.mkdir(parents=True)
        (s / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
        if lrc is not None:
            (s / ".bsmapper").mkdir()
            (s / ".bsmapper" / "lyrics.lrc").write_text(lrc, encoding="utf-8")
    song("one", {"_songName": "Tovrel Quinzash", "_songAuthorName": "Vexil Quarn", "_levelAuthorName": "Dremmik",
                 "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": [
                     {"_difficulty": "Expert", "_customData": {"_difficultyLabel": "Expert (Zubrik Tovan)"}}]}]},
         "[ar:Vexil Quarn]\n[00:12.00][00:45.50] dorvan kelis amura teshvo\n[00:20:50] quenor valis tremo kanu\n"
         "[00:30.00]<00:30.00>zelvi <00:30.40>moranth <00:30.80>ostu <00:31.20>prenna\n"
         "[00:40.00] zevan kuvo dalem\n[00:44.00] whoa the ilvaro stays\n[00:48.00] oh yeah zevan\n"
         "[Chorus]\nkavren dulo mista perel\n")
    song("two", {"version": "4.0.1", "song": {"title": "Plavik Morrow", "author": "Self Test"},
                 "audio": {"songFilename": "song.egg", "bpm": 120},
                 "difficultyBeatmaps": [{"characteristic": "Standard", "difficulty": "Hard",
                                         "beatmapAuthors": {"mappers": ["Kestrin"], "lighters": []},
                                         "customData": {"difficultyLabel": "Hard (Morvel Ashkrel + generated)"}}]})
    try:
        terms, _ = fc.library_terms(lib)
        named = {t for t, _, _ in terms}
        lines = {t for t, what, _ in terms if what == "lyrics"}
        for line in ("dorvan kelis amura teshvo", "quenor valis tremo kanu", "zelvi moranth ostu prenna",
                     "kavren dulo mista perel"):
            if line not in lines:
                fails.append(f"footprint check: the lyrics line {line!r} (two tags, [mm:ss:xx], word times or none) "
                             "was not read")
        if any("chorus" in t.lower() for t in lines):
            fails.append("footprint check: a lyrics file's note in brackets was read as a line")
        if "valis tremo kanu" not in {t for t, what, _ in terms if what == "quoted lyrics"}:
            fails.append("footprint check: a [mm:ss:xx] line gave no lyric fragments")
        if not {"Zubrik Tovan", "Morvel Ashkrel"} <= named or any(t.lower() == "generated" for t in named):
            fails.append("footprint check: a mapper named only in a level's label was not taken as a name, or "
                         "\"generated\" was")
        artist = [("Vexil Quarn", "artist", True)]
        for text, want, what in (("made by vexil quarn here\n", 1, "a name in lower case"),
                                 ("BY VEXIL QUARN\n", 1, "a name in capitals"),
                                 ("def test_vexil_quarn():\n    pass\n", 1, "a name in an identifier"),
                                 ("x = 1  # VexilQuarn\n", 1, "a name run together"),
                                 ("a vexil quarnish thing\n", 0, "a name's words inside other words")):
            got = len(fc.find_in(text, Path("n.py"), artist, set()))
            if got != want:
                fails.append(f"footprint check: {what}: {got} found, {want} expected")
        for text, title, want, what in (("a quinzash here\n", ("Quinzash", "title", True), 0, "a one-word title in lower case"),
                                        ("the Quinzash here\n", ("Quinzash", "title", True), 1, "a one-word title as written"),
                                        ("all the time\n", ("The Time", "title", True), 0, "an everyday title in lower case"),
                                        ("tovrel quinzash\n", ("Tovrel Quinzash", "title", True), 1,
                                         "a title of two words with a rare one in lower case")):
            got = len(fc.find_in(text, Path("t.md"), [title], set()))
            if got != want:
                fails.append(f"footprint check: {what}: {got} found, {want} expected")
        frags = {"morrow vexil quinth"}
        for name, text, want, what in (("a.md", "it goes 'morrow vexil quinth' twice\n", 1, "single quotes in a page"),
                                       ("b.js", "const s = 'morrow vexil quinth';\n", 1, "single quotes in JavaScript"),
                                       ("c.js", "const s = `morrow vexil quinth`;\n", 1, "a template literal"),
                                       ("d.yml", "prompt: morrow vexil quinth again\n", 1, "a YAML value"),
                                       ("e.md", "the singer's morrow vexil quinth isn't quoted\n", 0, "apostrophes"),
                                       ("f.md", 'sung as "[00:12.00] morrow vexil quinth" there\n', 1,
                                        "a quote with a lyric line's time tag (no code)")):
            got = len(fc.find_in(text, Path(name), [], frags))
            if got != want:
                fails.append(f"footprint check: a lyric fragment in {what}: {got} found, {want} expected")
        cafe = [("Café Vorn", "title", True)]
        for name, text in (("e.py", 'T = "Caf\\u00e9 Vorn"\n'), ("e.json", '{"t": "Caf\\u00e9 Vorn"}\n')):
            if len(fc.find_in(text, Path(name), cafe, set())) != 1:
                fails.append(f"footprint check: a title written with escapes in a {name[2:]} string was not found")
        own_ = fc.own_words([(Path("a.md"), "we say 'ilvaro' here\n"), (Path("b.md"), "it is `ilvaro` there\n"),
                             (Path("c.yml"), "prompt: ilvaro\n"), (Path("d.yml"), "- ilvaro\n")])
        if "ilvaro" in own_:
            fails.append("footprint check: a word only quotes in single quotes or backticks, or YAML values, use was "
                         "taken as the repository's own")
        pairs = {t for t, what, _ in terms if what == "two-word lyric piece"}
        said = {t for t, what, _ in terms if what == "lyric word"}
        own = frozenset({"stays"})
        for text, own_, want, what in (('X = "zevan kuvo-o-o"\n', frozenset(), 1, "two words of a line, one held"),
                                       ('X = "the ilvaro"\n', frozenset(), 1, "two words of a line, one rare"),
                                       ('X = "zevan dalem"\n', frozenset(), 0, "two words not one after the other"),
                                       ('X = "oh yeah"\n', frozenset(), 0, "two everyday words of a line"),
                                       ('X = "ilvaro stays"\n', own, 1, "a rare word and one of the repository's own"),
                                       ("# sung 'il-va-ro' there\n", frozenset(), 1, "a word split into syllables"),
                                       ('# sung "ilvaaaro" there\n', frozenset(), 1, "a held word"),
                                       ('# sung "ilvaro" there\n', frozenset(), 0, "a word not written as sung"),
                                       ('# sung "who-o-oa" there\n', frozenset(), 0, "a sung filler"),
                                       ("# sung 'il-va-ro' there\n", frozenset({"ilvaro"}), 0, "the repository's own word")):
            got = len(fc.find_in(text, Path("q.py"), [], set(), own_, pairs, said))
            if got != want:
                fails.append(f"footprint check: a quote of {what}: {got} found, {want} expected")
    except Exception as e:  # noqa: BLE001  (an older footprint_check: each part a failure, not a crash)
        fails.append(f"footprint check: {type(e).__name__}: {e}")
    # made-up repositories
    plain = base / "plain"
    plain.mkdir()
    (plain / "u16.txt").write_text("sung by Vexil Quarn\n", encoding="utf-16")
    (plain / "u16le.txt").write_bytes("sung by Vexil Quarn\n".encode("utf-16-le"))
    (plain / "ansi.txt").write_bytes("café by Vexil Quarn\n".encode("cp1252"))
    (plain / "two.py").write_text('X = "zevan kuvo-o-o"\nY = "il-va-ro"\n', encoding="utf-8")
    rc, out = _r1_fp_run(fc, plain, lib)
    for name in ("u16.txt", "u16le.txt", "ansi.txt"):
        if rc != 1 or f"{name}:1: artist" not in out:
            fails.append(f"footprint check: the name in {name} (not UTF-8) was not found (exit {rc})")
    if out.count("two.py") != 2:
        fails.append(f"footprint check: a quote of two lyric words, or of one sung, was not found in a repository ({out!r})")
    bad = base / "bad"
    bad.mkdir()
    (bad / "bad.txt").write_bytes(b"\x81\x8d\x9d zq\n")
    rc, out = _r1_fp_run(fc, bad, lib)
    if rc != 1 or "bad.txt" not in out:
        fails.append(f"footprint check: a text file it cannot read passed (exit {rc})")
    named_ = base / "named"
    (named_ / "evals" / "vexil-quarn-case").mkdir(parents=True)
    (named_ / "evals" / "vexil-quarn-case" / "a.txt").write_text("nothing here\n", encoding="utf-8")
    rc, out = _r1_fp_run(fc, named_, lib)
    if rc != 1 or "folder name" not in out:
        fails.append(f"footprint check: a folder named after an artist passed (exit {rc})")
    import shutil
    import subprocess
    if shutil.which("git"):
        repo = base / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], capture_output=True)
        (repo / ".gitignore").write_text("levels.csv\n", encoding="utf-8")
        (repo / "levels.csv").write_text("Vexil Quarn,Expert,1.2\n", encoding="utf-8")
        (repo / "notes.md").write_text("nothing here\n", encoding="utf-8")
        rc, out = _r1_fp_run(fc, repo, lib)
        if rc != 0:
            fails.append(f"footprint check: a file .gitignore keeps local was searched (exit {rc}: {out.strip()[-120:]!r})")
    else:
        print("footprint check (1.9.1): no git here, the .gitignore case not run")
    print("footprint check (1.9.1): lyrics files of every form, label mappers, names in any case, in identifiers, "
          "in file names and with escapes, quotes of every kind, two-word and sung quotes, files in any encoding, "
          "what git pushes" if not fails else "footprint check (1.9.1): FAILED")
    return fails


def tools_r1_evaluate_checks(tmp: Path) -> list[str]:
    """tools/evaluate.py in 1.9.1: with --no-audio (no measure of swings on a sound) its summary shows "-"
    instead of stopping with an error; a v4 song (Info.dat and level files) is evaluated, not skipped; and the
    easier level it builds is the one generate.py builds (note speed, blocks, walls and reaction time), also
    under a human Expert slower than the easier level's own note speed. Made-up songs, no audio."""
    import contextlib
    import io
    import elements as E
    from bsmap import Note
    fails = []
    base = tmp / "tools-r1-evaluate"
    lib = base / "lib"
    easy, expert = _r1_rows(8, 200, 2.0), _r1_rows(8, 200, 0.5)

    def slow_expert(folder: Path):           # (a human Expert at NJS 9: the Easy built under it flies no faster)
        info = json.loads((folder / "Info.dat").read_text(encoding="utf-8"))
        for b in info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"]:
            if b["_difficulty"] == "Expert":
                b["_noteJumpMovementSpeed"] = 9.0
        (folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    _mini_song(lib / "Zorvel - Quana", {"Easy": ("EasyStandard.dat", _v3(easy)), "Expert": ("ExpertStandard.dat", _v3(expert))})
    slow_expert(lib / "Zorvel - Quana")
    v4 = lib / "Zorvel - Quana Four"
    v4.mkdir()
    ents = []
    for d, rows, njs in (("Easy", easy, 10.0), ("Expert", expert, 16.0)):
        (v4 / f"{d}Standard.dat").write_text(json.dumps(E.beatmap_v4([Note(*r) for r in rows], [], [], [], [], "4.0.0")),
                                              encoding="utf-8")
        ents.append({"characteristic": "Standard", "difficulty": d, "beatmapDataFilename": f"{d}Standard.dat",
                     "noteJumpMovementSpeed": njs, "noteJumpStartBeatOffset": 0.0})
    (v4 / "Info.dat").write_text(json.dumps({"version": "4.0.1", "song": {"title": "Quana Four", "author": "Zorvel"},
                                             "audio": {"songFilename": "song.egg", "bpm": 120.0},
                                             "difficultyBeatmaps": ents}), encoding="utf-8")
    EV = _r1_tool("evaluate")
    out, err = io.StringIO(), io.StringIO()
    rc = None
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = EV.main([str(lib), "--no-audio", "--csv", str(base / "out.csv")])
    except Exception as e:  # noqa: BLE001
        fails.append(f"evaluate --no-audio: {type(e).__name__}: {e}")
    onset = [ln for ln in out.getvalue().splitlines() if ln.strip().startswith("onset_hit")]
    if rc not in (0, None) or not onset or any("-" not in ln for ln in onset):
        fails.append(f"evaluate --no-audio: the summary does not show the missing onset measure as \"-\" ({onset})")
    if "Quana Four" not in err.getvalue():
        fails.append("evaluate: a v4 song was skipped")
    # the easier level as generate.py builds it
    try:
        import generate
        song = load_song(lib / "Zorvel - Quana")
        src = song.level("Expert")
        gen = EV.build_level(song, src, "Easy", generate.load_stats(), None, ["Easy"])
        copy = base / "copy" / "Zorvel - Quana"
        _mini_song(copy, {"Expert": ("ExpertStandard.dat", _v3(expert))})
        slow_expert(copy)
        got = io.StringIO()
        with contextlib.redirect_stdout(got):
            generate.main([str(copy), "--targets", "Easy", "--no-audio", "--dry-run"])
        lines_ = got.getvalue().splitlines()
        rep = json.loads("\n".join(lines_[max(i for i, ln in enumerate(lines_) if ln == "{"):]))["levels"]["Easy"]
        if (rep["notes"], rep["njs"], rep["offset"], rep["walls"]) != (len(gen.notes), gen.njs, gen.offset, len(gen.walls)):
            fails.append(f"evaluate: its Easy is not generate.py's: {len(gen.notes)} blocks, NJS {gen.njs}, offset "
                         f"{gen.offset}, {len(gen.walls)} walls against {rep['notes']}, {rep['njs']}, {rep['offset']}, {rep['walls']}")
    except Exception as e:  # noqa: BLE001
        fails.append(f"evaluate: building as generate.py does: {type(e).__name__}: {e}")
    print("evaluate: summary without audio, v4 songs, levels built as generate.py builds them" if not fails
          else "evaluate: FAILED")
    return fails


def tools_r1_audit_checks(tmp: Path) -> list[str]:
    """tools/audit.py in 1.9.1: --simulate builds a song's levels with what create_song.py builds them with
    (as build_into reads them: the song's saved lyrics, type of music, instrumental mark, the audio prep's
    move, its own grid; finished as a new song's) and names the songs it built without lyrics; a song whose
    saved moves file create_song refuses (it exits) is skipped, the run goes on (until 1.9.1 that exit ended
    the whole run); and --ref-cache is measured again when the reference songs or the --ref folders change.
    Made-up songs; the build itself and the audio analysis are stood in for."""
    import contextlib
    import inspect
    import io
    import types
    import audio as A
    fails = []
    base = tmp / "tools-r1-audit"
    AU = _r1_tool("audit")
    gen = base / "gen"
    sung_ = gen / "Zorvel - Quana"
    _mini_song(sung_, {"Expert": ("ExpertStandard.dat", _v3(_r1_rows(8, 120, 0.5)))})
    _mini_song(gen / "Zorvel - Tesh", {"Expert": ("ExpertStandard.dat", _v3(_r1_rows(8, 120, 0.5)))})
    for f in (sung_, gen / "Zorvel - Tesh"):
        (f / "song.egg").write_bytes(b"\0" * 16)        # (simulate builds the songs with audio)
    keep = sung_ / ".bsmapper"
    keep.mkdir()
    (keep / create_song.LYRICS_FILE).write_text("[00:04.00] zorvel quana teshi\n[00:08.00] mirel dovan\n[00:12.00]\n",
                                                encoding="utf-8")
    (keep / create_song.MUSIC_TYPE_FILE).write_text("rock\n", encoding="utf-8")
    (keep / create_song.INSTRUMENTAL_FILE).write_text("made up\n", encoding="utf-8")
    (keep / "audio_prep.json").write_text(json.dumps({"shift_s": 0.25}), encoding="utf-8")
    calls = []

    class Stop(Exception):
        pass

    def stop(src, wanted, **kw):
        calls.append((Path(src), list(wanted), kw))
        raise Stop

    fake_a = types.SimpleNamespace(duration=60.0)
    real = (create_song.build_levels, create_song.human_grid, A.analyze)
    defaults = {k: p.default for k, p in inspect.signature(real[0]).parameters.items()}
    create_song.build_levels, create_song.human_grid, A.analyze = stop, (lambda s_, a_: None), (lambda p_: fake_a)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            AU.simulate(gen, 1, 7)
        try:
            create_song.build_into(sung_, load_song(sung_), create_song.make_parser().parse_args(["--into", str(sung_), "--seed", "7"]),
                                   list(DIFFS), a=fake_a)
        except Stop:
            pass
        # (simulate tries the next song when a build fails: its first call is the song's, build_into's the last)
        if len(calls) < 2 or calls[0][0] != sung_ / "song.egg" or calls[-1][0] != sung_ / "song.egg":
            fails.append(f"audit --simulate: the builds stood in for are not the song's ({[c[0] for c in calls]})")
        else:
            (s_src, s_want, s_kw), (i_src, i_want, i_kw) = calls[0], calls[-1]
            same = lambda v: ("song", Path(v.folder)) if hasattr(v, "levels") else v  # noqa: E731  (a Song: by its folder)
            # (by design otherwise: all five levels are made, finished as a new song's, with no levels kept)
            by_design = {"neighbours", "neighbour_sps", "njs_above", "finish_ladder", "info"}
            differ = sorted(k for k in set(s_kw) | set(i_kw) if k not in by_design
                            and same(s_kw.get(k, defaults.get(k))) != same(i_kw.get(k, defaults.get(k))))
            if (s_src, s_want) != (i_src, i_want) or differ or s_kw.get("finish_ladder") is not True:
                fails.append(f"audit --simulate: its build differs from create_song's in {differ or 'its source or levels'}")
        # the songs built without lyrics are named
        calls.clear()
        create_song.build_levels = lambda src, wanted, **kw: (None, 120.0, [], None, {})
        ref = base / "ref"
        ref.mkdir()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            AU.main(["--ref", str(ref), "--gen", str(gen), "--simulate", "5"])
        if "1 of the 2 songs built have no lyrics" not in out.getvalue():
            fails.append("audit --simulate: the songs built without lyrics are not named")
    except Exception as e:  # noqa: BLE001
        fails.append(f"audit --simulate: {type(e).__name__}: {e}")
    finally:
        create_song.build_levels, create_song.human_grid, A.analyze = real
    # a song whose saved moves file create_song refuses: that song is skipped, the next one built
    gen3 = base / "gen3"
    for name in ("Zorvel - Abvek", "Zorvel - Brem"):
        _mini_song(gen3 / name, {"Expert": ("ExpertStandard.dat", _v3(_r1_rows(8, 120, 0.5)))})
        (gen3 / name / "song.egg").write_bytes(b"\0" * 16)
    (gen3 / "Zorvel - Abvek" / ".bsmapper").mkdir()
    (gen3 / "Zorvel - Abvek" / ".bsmapper" / create_song.MOVES_FILE).write_text("{}", encoding="utf-8")
    built_ = []

    def record(src, wanted, **kw):
        built_.append(Path(src).parent.name)
        return None, 120.0, [], None, {}
    create_song.build_levels, create_song.human_grid, A.analyze = record, (lambda s_, a_: None), (lambda p_: fake_a)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            AU.simulate(gen3, 5, 7)
        if built_ != ["Zorvel - Brem"]:
            fails.append(f"audit --simulate: a song with a moves file create_song refuses, and the next, built as {built_}")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"audit --simulate: a song's moves file create_song refuses ended the run ({type(e).__name__}: {e})")
    finally:
        create_song.build_levels, create_song.human_grid, A.analyze = real
    # --ref-cache
    try:
        ref, other, gen2, cache = base / "ref1", base / "ref2", base / "gen2", base / "ref-cache.json"
        _mini_song(ref / "Human One", {"Expert": ("ExpertStandard.dat", _v3(_r1_rows(8, 120, 0.5)))})
        _mini_song(gen2 / "Made One", {"Expert": ("ExpertStandard.generated.dat", _v3(_r1_rows(8, 120, 0.5)))})
        for k in range(3):
            _mini_song(other / f"Human {k}", {"Expert": ("ExpertStandard.dat", _v3(_r1_rows(8, 120, 1.0)))})

        def humans(refs) -> str:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                AU.main([a_ for r in refs for a_ in ("--ref", str(r))] + ["--gen", str(gen2), "--ref-cache", str(cache)])
            return next((ln.split(":")[1].split(",")[0].strip() for ln in out.getvalue().splitlines() if ln.startswith("== Expert")), "")
        first = humans([ref])
        _mini_song(ref / "Human Two", {"Expert": ("ExpertStandard.dat", _v3(_r1_rows(8, 120, 1.0)))})
        second = humans([ref])
        third = humans([other])
        if (first, second, third) != ("1 human levels", "2 human levels", "3 human levels"):
            fails.append(f"audit --ref-cache: kept measurements of other reference songs ({first}, {second}, {third})")
    except Exception as e:  # noqa: BLE001
        fails.append(f"audit --ref-cache: {type(e).__name__}: {e}")
    print("audit: --simulate builds as create_song, names songs without lyrics, skips a song it cannot build; "
          "--ref-cache measured again when its songs change" if not fails else "audit: FAILED")
    return fails


def tools_r1_selftest_checks(tmp: Path) -> list[str]:
    """The self-test's own checks fail when their data is missing: the python -I probe on a script that does
    not import for another reason than a missing module (a renamed name, an error raised on import); a hit
    check given fewer hits than wanted; a level with no measure of its swings on a sound; a tool's exit inside
    the run; and serve_checks says "ok" only when its checks passed (against a server that answers every
    request alike). Made-up names only."""
    import contextlib
    import http.server
    import io
    import types
    fails = []
    d = tmp / "tools-r1-selftest"
    d.mkdir()
    for name, body in (("renamed.py", "from json import zq_no_such_name\n"), ("raises.py", "raise RuntimeError('zq')\n")):
        (d / name).write_text(body + "if __name__ == '__main__':\n    pass\n", encoding="utf-8")
        if not _isolated_import(d / name):
            fails.append(f"self-test: the python -I probe passed {name}, which does not import")
    (d / "fine.py").write_text("import json\nif __name__ == '__main__':\n    pass\n", encoding="utf-8")
    if _isolated_import(d / "fine.py"):
        fails.append("self-test: the python -I probe failed a script that imports")
    if _at_times([1.0], [1.0, 2.0], 0.03) or not _at_times([1.0, 2.01], [1.0, 2.0], 0.03) \
            or _at_times([1.0, 2.1], [1.0, 2.0], 0.03):
        fails.append("self-test: a hit check passed fewer hits than wanted, or judged the times wrong")
    if not _onset_short("Hard", {}) or _onset_short("Hard", {"onset_hit_frac": 0.9}) \
            or not _onset_short("Hard", {"onset_hit_frac": 0.5}):
        fails.append("self-test: a level with no measure of its swings on a sound passed")
    with contextlib.redirect_stdout(io.StringIO()):
        if _verdict(lambda: sys.exit(0)) != 1 or _verdict(lambda: 0) != 0:
            fails.append("self-test: a tool's exit inside the run gave the run's verdict")

    class Same(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "1")
            self.end_headers()
            self.wfile.write(b"x")

        def log_message(self, *args):
            pass

    class Server(http.server.ThreadingHTTPServer):
        def page(self):
            return (object(),)

    def make_server(folder):
        httpd = Server(("127.0.0.1", 0), Same)
        return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"
    folder = d / "song"
    folder.mkdir()
    (folder / "lv.dat").write_text("{}", encoding="utf-8")
    (folder / "song.egg").write_bytes(b"\0" * 400)
    fake = types.SimpleNamespace(folder=folder, levels=[types.SimpleNamespace(filename="lv.dat")], song_file="song.egg")
    real = sys.modules.get("preview")
    sys.modules["preview"] = types.SimpleNamespace(make_server=make_server)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            got = serve_checks(fake)
    finally:
        if real is not None:
            sys.modules["preview"] = real
        else:
            sys.modules.pop("preview", None)
    if not got or " ok " in out.getvalue():
        fails.append("self-test: serve_checks said \"ok\" after its own checks failed")
    print("self-test's own checks: the python -I probe, hit counts, a missing measure, a tool's exit and the "
          "serve print fail when they should" if not fails else "self-test's own checks: FAILED")
    return fails


def footprint_checks(tmp: Path) -> list[str]:
    """tools/footprint_check.py refuses a folder with no songs (a wrong path must not pass), finds a
    song whose title the repository holds, and passes a song it does not hold, also one subtitled "Beat
    Saber Remix" (the game's name is no one's, while a remixer a subtitle names is a name). A piece of a
    lyric line is found in a Python string (test data), in a quote inside a docstring or a comment and in a
    page's quote, also with one rare word in it; not in a docstring's own prose, nor when its words are all
    everyday ones or the repository's own (its prose's, in two files). A title that ends in "!" is found in
    a sentence. A name broken over two lines of a docstring, a comment or a page, or written as Python
    strings one after the other, is found, also with an "'s" after it, but not over a blank line; a quote
    over a page's line break or over two comment lines, and a line of lyrics in single quotes, are found
    too. The game's own light names in environment-lights.json are no one's, while its note is still
    searched. Made-up words only."""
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
            ("h.py", 'HOOK = "you made me a zorvex"\n', 1, "one rare word"),
            ("k.md", 'A hook such as "morrow\nvexil quinth", quoted.\n', 1, "a page's quote over an unindented break"),
            ("l.py", '# a hook like "morrow\n# vexil quinth" sung\nx = 1\n', 1, "a quote over two comment lines")]:
        got = len(footprint_check.find_in(text, Path(name), [], frags, own))
        if got != want:
            fails.append(f"footprint check: {what}: {got} found, {want} expected")
    name = [("Vexil Quarn", "title", True)]
    lyric = [("dorn morrow vexil quinth", "lyrics", False)]
    for fname, text, terms, want, what in [
            ("m.py", 'def f():\n    """Seven of Vexil\n    Quarn\'s lines."""\n', name, 1, "a name over a docstring's line break"),
            ("n.py", "x = 1  # as Vexil\n# Quarn sings it\n", name, 1, "a name over two comment lines"),
            ("o.md", "the hook of Vexil\nQuarn's song\n", name, 1, "a name over a page's line break"),
            ("p.py", 'MSG = ("by Vexil "\n       "Quarn")\n', name, 1, "a name in Python strings one after the other"),
            ("q.md", "the end of Vexil\n\nQuarn's part\n", name, 0, "a name over a blank line"),
            ("r.md", "it goes 'Dorn morrow vexil quinth' twice\n", lyric, 1, "a line of lyrics in single quotes"),
            ("s.md", "Dorn morrow\nvexil quinth, it goes\n", lyric, 1, "a line of lyrics over a line break")]:
        got = len(footprint_check.find_in(text, Path(fname), terms, set()))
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


def looks_r1_light_bar_checks() -> list[str]:
    """lightshow.py: the show's bars start on the music's bar line, the beat the blocks count their bars
    from (0-3 into the grid), so a drop on the music's beat 1 flashes there, the beat before it dark;
    create_song.light_show gives the show the build's bar line (the audio's bar_starts_on_beat, else
    placement.music_bar). Until 1.9.1 the bars started on the grid's first beat: a drop 1-3 beats into
    them came at the next bar line."""
    from types import SimpleNamespace
    import lightshow as LS
    fails = []
    spb = 0.5
    beats = [k * spb for k in range(240)]
    notes = [SimpleNamespace(t=float(t)) for t in np.arange(2.0, 110.0, 0.5)]
    for bar in range(4):
        drop = (64 + bar) * spb                 # (the music turns loud on a beat 1, `bar` beats into the grid's bars)

        def loudness(t0, t1, d=drop):
            return 0.1 if t1 <= t0 else 0.1 + 0.9 * max(0.0, t1 - max(t0, d)) / (t1 - t0)
        try:
            plan = LS._plan(notes, beats, SimpleNamespace(duration=120.0, loudness=loudness), 120.0, bar=bar)
        except TypeError as e:
            fails.append(f"lights: the show takes no bar line ({e})")
            break
        got = [round(t / spb, 2) for t, _ in plan.drops]
        if got != [64 + bar]:
            fails.append(f"lights: a drop on the music's beat 1 (beat {64 + bar}, the bars from beat {bar}) lit at "
                         f"beats {got}")
    seen = []
    make, music_bar = LS.make, create_song.music_bar
    LS.make = lambda *args, **kw: seen.append(kw.get("bar"))
    create_song.music_bar = lambda *args, **kw: (2, [], "a stand-in")
    try:
        create_song.light_show([], beats, SimpleNamespace(bar_starts_on_beat=3, duration=120.0), 120.0)
        create_song.light_show([], beats, SimpleNamespace(duration=120.0), 120.0)
    finally:
        LS.make, create_song.music_bar = make, music_bar
    if seen != [3, 2]:
        fails.append(f"lights: light_show did not give the show the build's bar line ({seen}, not [3, 2])")
    print("lights: the bars from the music's bar line, a drop on its beat 1 whichever beat of the grid that is"
          if not fails else "lights (bar line): FAILED")
    return fails


def looks_r1_light_field_checks() -> list[str]:
    """lightshow.v3_parts writes every field of the light groups' v3 events, defaults too, as v4_lightshow
    does (the wiki's "write every field": some mods on Quest read omitted ones wrongly). Until 1.9.1 the
    defaults were left out."""
    import lightshow as LS
    show = LS.Show("WeaveEnvironment", cues=[LS.Cue(1.0, 0, "color", [(0.0, "on", 0, 1.0), (1.0, "to", 1, 0.5)]),
                                            LS.Cue(2.0, 1, "rotation", [(0.0, 3, 45.0, 0)], axis=1)])
    got = LS.v3_parts(show, LS.plain_beats(120.0))
    cbox, rbox = got["lightColorEventBoxGroups"][0]["e"][0], got["lightRotationEventBoxGroups"][0]["e"][0]
    want = {"filter": set("fptrcnsld"), "colour box": {"f", "w", "d", "r", "t", "b", "i", "e"},
            "colour event": {"b", "i", "c", "s", "f", "sb", "sf"},
            "rotation box": {"f", "w", "d", "s", "t", "b", "i", "a", "r", "l"},
            "rotation event": {"b", "p", "e", "l", "r", "o"}}
    have = {"filter": set(cbox["f"]) & set(rbox["f"]), "colour box": set(cbox),
            "colour event": set.intersection(*(set(e) for e in cbox["e"])), "rotation box": set(rbox),
            "rotation event": set.intersection(*(set(e) for e in rbox["l"]))}
    fails = [f"lights: a v3 {k} leaves out {sorted(want[k] - have[k])}" for k in want if want[k] - have[k]]
    print("lights: every field of the v3 light groups' events written" if not fails else "lights (v3 fields): FAILED")
    return fails


def looks_r1_figure_length_checks() -> list[str]:
    """figures.figure_from_spec: a figure with poses at their own beats lasts the whole bars its poses are in
    (a pose at beat 3.5 ends in the first bar). Until 1.9.1 a whole count was added after the last pose: one
    after beat 3 made the figure two bars long, its second bar danced nothing."""
    import figures as FG
    fails = []
    for at, want in (([0, 1.5, 2, 3.5], 4.0), ([0, 3.75], 4.0), ([0, 1.5, 2, 3], 4.0), ([0, 4], 8.0), ([0.5, 7.5], 8.0)):
        poses = [[b, ("....|....|.d..", "....|.u..|....")[i % 2]] for i, b in enumerate(at)]
        got = FG.figure_from_spec("made_up", {"poses": poses}).length
        if got != want:
            fails.append(f"figures: poses at beats {at} make a figure {got} beats long, not {want}")
    print("figures: poses at their own beats fill the bars they are in" if not fails else "figures (length): FAILED")
    return fails


LOOKS_R1_PHRASE = [{"L": [1, 0, 1], "R": [2, 0, 1]}, {"L": [1, 1, 0], "R": [2, 1, 0]}] * 2


def _looks_r1_moves_folder(tmp: Path, name: str) -> tuple[Path, dict]:
    """A made-up song folder with a moves file of figures (one named by a section)."""
    folder = tmp / name
    (folder / ".bsmapper").mkdir(parents=True)
    moves = {"version": 2, "figures": {"rise": {"poses": ["....|....|.d..", "....|.u..|....", "....|....|.d..", "....|.u..|...."]},
                                       "fall": {"poses": ["....|....|..D.", "....|..U.|....", "....|....|..D.", "....|..U.|...."]}},
             "sections": [{"from": "0:10", "to": "0:30", "figures": ["rise"]}]}
    (folder / ".bsmapper" / "moves.json").write_text(json.dumps(moves), encoding="utf-8")
    return folder, moves


def looks_r1_mapper_figure_checks(tmp: Path) -> list[str]:
    """mapper_moves.add_to_song: a human mapper's phrases added to a moves file with figures are danced
    (as figures danced hit by hit, named by no section: where no section is), and the file stays usable.
    Until 1.9.1 they went into move_defs, which a file with figures never dances."""
    import random
    import figures as FG
    import mapper_moves as MM
    folder, _ = _looks_r1_moves_folder(tmp, "looks-r1-mapper-figures")
    m = MM.add_to_song(folder, {"mapper_1": {"about": "a made-up phrase", "steps": LOOKS_R1_PHRASE}}, "made up")
    found = FG.check_moves(m)
    figs, secs = FG.song_figures(m, None, None)
    plan = FG.plan_bars({k: 2.0 * k for k in range(60)}, {}, figs, secs, random.Random(1))
    danced = sum(1 for v in plan.values() if v["fig"] == "mapper_1")
    fails = []
    if [e for e in found if not FG.is_note(e)] or not danced:
        fails.append(f"mapper moves: a mapper's phrase added to a file with figures is danced in {danced} of 60 bars "
                     f"({[e for e in found if not FG.is_note(e)]})")
    print(f"mapper moves: a phrase added to a file with figures danced in {danced} of 60 bars" if not fails
          else "mapper moves (figures): FAILED")
    return fails


def looks_r1_mapper_backup_checks(tmp: Path) -> list[str]:
    """mapper_moves.add_to_song keeps the moves file as it was before its first mapper_* moves: a later run
    leaves that backup alone. Until 1.9.1 each run copied the file over it, the earlier run's moves and all."""
    import mapper_moves as MM
    folder, moves = _looks_r1_moves_folder(tmp, "looks-r1-mapper-backup")
    for _ in range(2):
        MM.add_to_song(folder, {"mapper_1": {"about": "a made-up phrase", "steps": LOOKS_R1_PHRASE}}, "made up")
    back = json.loads((folder / ".bsmapper" / "moves.before-mapper.json").read_text(encoding="utf-8"))
    fails = [] if back == moves else ["mapper moves: a second run copied its moves over the backup of the file as it was"]
    print("mapper moves: the backup kept as the file was before its first mapper moves" if not fails
          else "mapper moves (backup): FAILED")
    return fails


def looks_r1_mapper_grid_checks() -> list[str]:
    """mapper_moves.mapper_moves learns no phrase off the grid (a level of Mapping Extensions puts blocks at
    lanes of 1000 and more), which no moves file takes. Until 1.9.1 it learnt them, and the song's moves
    file could no longer be read."""
    from types import SimpleNamespace
    import mapper_moves as MM
    notes, t = [], 1.0
    for lanes in ((1, 2), (1500, 2500)):                   # the grid's lanes, then Mapping Extensions'
        for _ in range(6):
            for y, d in ((0, 1), (1, 0), (0, 1), (1, 0)):
                notes += [SimpleNamespace(t=t, c=0, x=lanes[0], y=y, d=d), SimpleNamespace(t=t, c=1, x=lanes[1], y=y, d=d)]
                t += 0.5
        t += 4.0
    song = SimpleNamespace(levels=[SimpleNamespace(characteristic="Standard", difficulty="Expert", notes=notes, generated=False)])
    got = MM.mapper_moves(song)
    off = [k for k, v in got.items() if any(not (0 <= x <= 3 and 0 <= y <= 2 and 0 <= d <= 7)
                                            for st in v["steps"] for x, y, d in st.values())]
    fails = []
    if off or not got:
        fails.append(f"mapper moves: phrases learnt off the grid {off} (of {sorted(got)})")
    print("mapper moves: no phrase learnt off the grid" if not fails else "mapper moves (grid): FAILED")
    return fails


def looks_r1_game_scheme_checks() -> list[str]:
    """look.tidy_colors keeps every colour scheme the game ships as it is, all seven colours, with no note
    (song-look.md: walls the colour of a hand stay). Until 1.9.1 walls near a hand's colour were made a
    shade darker or lighter, which changed 13 of the game's own schemes."""
    import look as LK
    keys = {"left": "saberA", "right": "saberB", "lightsLeft": "env0", "lightsRight": "env1",
            "boostLeft": "env0Boost", "boostRight": "env1Boost", "walls": "walls"}
    hx = lambda c: LK.to_hex(tuple(round(float(v) * 255) for v in c[:3]))  # noqa: E731
    changed = []
    for env, e in LK.environments().items():
        cols = {k: hx(e[n]) for k, n in keys.items() if e.get(n)}
        if "left" not in cols or "right" not in cols:
            continue
        got, notes = LK.tidy_colors(cols)
        if notes or any(LK.to_rgb(got[k]) != LK.to_rgb(v) for k, v in cols.items()):
            changed.append(env)
    fails = [f"colours: the game's own schemes changed by tidy_colors: {changed}"] if changed else []
    print("colours: every scheme the game ships kept as it is, walls and all" if not fails
          else "colours (game schemes): FAILED")
    return fails


def looks_r1_unknown_key_checks(tmp: Path) -> list[str]:
    """A key a moves file or a look file does not know (misspelt, or one of the other kind of section's) is
    named in a note (check_moves; load_look's look_notes and color_notes): it is left out. Until 1.9.1 such
    keys were left out without a word."""
    import figures as FG
    import look as LK
    fails = []
    pose = ["....|....|.dD.", ".uU.|....|...."]
    moves = {"figures": {"sway": {"poses": pose, "lenght": 8}, "dip": {"poses": pose}, "nod": {"poses": pose}},
             "sections": [{"from": "0:00", "to": "0:20", "figures": ["sway", "dip"], "repeats": 1, "bars": 2},
                          {"words": "vo ra", "figures": ["nod"], "bar": 2}],
             "bar_change": ["0:10"]}
    found = FG.check_moves(moves)
    for key in ("lenght", "repeats", "bars", "bar", "bar_change"):
        said = [e for e in found if repr(key) in e]
        if not said or not all(FG.is_note(e) for e in said):
            fails.append(f"moves: the unknown key {key!r} not named in a note ({found})")
    lf = tmp / "looks-r1-keys.json"
    lf.write_text(json.dumps({"environment": "NiceEnvironment", "environmentName": "NiceEnvironment",
                              "colors": {"left": "#c81e1e", "right": "#1e50c8", "wall": "#404040"}}), encoding="utf-8")
    lk = LK.load_look(None, str(lf))
    if not any("'wall'" in n for n in lk.get("color_notes") or []) \
            or not any("'environmentName'" in n for n in lk.get("look_notes") or []):
        fails.append(f"look: unknown keys not named ({lk.get('look_notes')}, {lk.get('color_notes')})")
    print("moves and looks: unknown keys named in a note" if not fails else "moves and looks (unknown keys): FAILED")
    return fails


def looks_r1_shape_checks(tmp: Path) -> list[str]:
    """A moves file or a look file of the wrong shape (a list for an object, a number for a colour) is a
    mistake said in words: check_moves lists it, load_look stops with "cannot be used". Until 1.9.1 such
    files stopped the build with a Python error, and a section's figures given as one name were taken."""
    import figures as FG
    import look as LK
    fails = []
    pose = {"poses": ["....|....|.dD.", ".uU.|....|...."]}
    for label, bad in (("a list for the file", [{"figures": {"a": pose}}]), ("a list of figures", {"figures": [pose]}),
                       ("a figure as a list", {"figures": {"a": ["....|....|.d.."]}}),
                       ("an object of sections", {"figures": {"a": pose}, "sections": {"from": "0:00", "to": "0:10"}}),
                       ("a section's figures as one name",
                        {"figures": {"a": pose}, "sections": [{"from": "0:00", "to": "0:10", "figures": "a"}]})):
        try:
            said = [e for e in FG.check_moves(bad) if not FG.is_note(e)]
        except Exception as e:                              # noqa: BLE001 (any Python error is the fault)
            said = [f"{type(e).__name__}: {e}"]
            fails.append(f"moves: {label} stops with a Python error ({said[0]})")
            continue
        if not said:
            fails.append(f"moves: {label} not named as a mistake")
    for label, bad in (("a list for the file", [{"environment": "NiceEnvironment"}]),
                       ("colours as a list", {"environment": "NiceEnvironment", "colors": ["#c81e1e", "#1e50c8"]}),
                       ("a colour as a number", {"environment": "NiceEnvironment", "colors": {"left": 5, "right": "#1e50c8"}})):
        lf = tmp / f"looks-r1-shape-{label.replace(' ', '-')}.json"
        lf.write_text(json.dumps(bad), encoding="utf-8")
        try:
            LK.load_look(None, str(lf))
            fails.append(f"look: {label} taken")
        except SystemExit as e:
            if "cannot be used" not in str(e):
                fails.append(f"look: {label} stops without saying why ({e})")
        except Exception as e:                              # noqa: BLE001
            fails.append(f"look: {label} stops with a Python error ({type(e).__name__}: {e})")
    print("moves and looks: files of the wrong shape named as mistakes" if not fails else "moves and looks (shapes): FAILED")
    return fails


def looks_r1_time_checks() -> list[str]:
    """figures.parse_time keeps the sign of a time before the song ("-0:05") and takes 0-59.99 seconds after
    the minutes; a bar line before the song is a mistake. Until 1.9.1 "-0:05" read as +5 s, "-1:05" as -55 s
    and "0:75" as 75 s."""
    import figures as FG
    fails = []
    for s, want in (("-0:05", -5.0), ("-1:05", -65.0), ("1:09.5", 69.5), ("0:59.99", 59.99), (" 2:00 ", 120.0)):
        try:
            got = FG.parse_time(s)
        except ValueError as e:
            got = str(e)
        if got != want:
            fails.append(f"figures: the time {s!r} read as {got!r}, not {want}")
    for s in ("0:75", "1:60"):
        try:
            fails.append(f"figures: the time {s!r} read as {FG.parse_time(s)}")
        except ValueError:
            pass
    found = FG.check_moves({"figures": {"a": {"poses": ["....|....|.dD.", ".uU.|....|...."]}},
                            "sections": [{"from": "0:00", "to": "0:10", "figures": ["a"]}], "bar_line": "-0:05"})
    if not any("bar" in e and not FG.is_note(e) for e in found):
        fails.append(f"figures: a bar line at -0:05 not a mistake ({found})")
    print("figures: times before the song and seconds over 59 read right" if not fails else "figures (times): FAILED")
    return fails


def looks_r1_save_look_checks(tmp: Path) -> list[str]:
    """look.save_look keeps the look file as it was given: an environment lit by light groups that a v2
    build played in an older one stays the file's, for a later v4 build; only Glass Desert is kept as
    Origins. Until 1.9.1 a v2 build kept the older environment, and a later v4 build lost the chosen one."""
    import lightshow as LS
    import look as LK
    fails = []
    src = tmp / "looks-r1-look.json"
    src.write_text(json.dumps({"environment": "WeaveEnvironment", "why": "made up",
                               "colors": {"left": "#c81e1e", "right": "#1e50c8"}}), encoding="utf-8")
    song = tmp / "looks-r1-look-song"
    song.mkdir()
    used = LK.for_format(LK.load_look(None, str(src)), "v2", {"music_type": "pop", "valence": 0.5})
    LK.save_look(song, str(src), used)
    later = LK.for_format(LK.load_look(song), "v4")
    if LS.has_groups(used["environment"]) or later["environment"] != "WeaveEnvironment":
        fails.append(f"look: a v2 build played {used['environment']}, a later v4 build {later['environment']} "
                     f"(the file's: WeaveEnvironment)")
    glass, song2 = tmp / "looks-r1-glass.json", tmp / "looks-r1-glass-song"
    glass.write_text(json.dumps({"environment": "GlassDesertEnvironment"}), encoding="utf-8")
    song2.mkdir()
    LK.save_look(song2, str(glass), LK.load_look(None, str(glass)))
    kept = json.loads((song2 / ".bsmapper" / "look.json").read_text(encoding="utf-8"))["environment"]
    if kept != "OriginsEnvironment":
        fails.append(f"look: a look file naming Glass Desert kept as {kept}")
    print("look: the song keeps its look file as given (Glass Desert as Origins)" if not fails else "look (saved): FAILED")
    return fails


def looks_r1_colour_number_checks() -> list[str]:
    """look.to_rgb reads a colour of numbers as 0-1 where none is over 1 or one has a fraction (a light's
    0-1 colour can go over 1), whole numbers over 1 as 0-255. Until 1.9.1 the largest number alone decided:
    [1.2, 0.5, 0.5] was read as 0-255, nearly black."""
    import look as LK
    fails = []
    for c, want in (([1.2, 0.5, 0.5], (255, 128, 128)), ({"r": 2, "g": 0.2, "b": 0.2}, (255, 51, 51)),
                    ([0.91, 0.16, 0.23], (232, 41, 59)), ([1, 0, 0], (255, 0, 0)), ([232, 41, 59], (232, 41, 59)),
                    ([255.0, 128.0, 0.0], (255, 128, 0)), ("#e8293b", (232, 41, 59))):
        got = LK.to_rgb(c)
        if tuple(got) != want:
            fails.append(f"colours: {c} read as {tuple(got)}, not {want}")
    print("colours: colours of numbers read as 0-1 or 0-255 by their numbers" if not fails else "colours (numbers): FAILED")
    return fails


def looks_r1_njs_opening_checks() -> list[str]:
    """njs_events.faults: a level that opens on a calm passage starts at its lower NJS, which is no sudden
    change in play (a sudden change later still is). Until 1.9.1 check.py called the plugin's own dip at
    0.00 s sudden."""
    from types import SimpleNamespace
    import njs_events as NE
    calm = (0.0, 20.0)
    a = SimpleNamespace(loudness=lambda t0, t1: 0.5 if calm[0] <= (t0 + t1) / 2 <= calm[1] else 1.0)
    times, t = [], 0.5
    while t < 90.0:
        times.append(round(t, 3))
        t += 1.0 if calm[0] <= t <= calm[1] else 0.25
    ev = [(x["t"], x["p"], x["e"], x["d"]) for x in NE.plan(SimpleNamespace(difficulty="Expert", njs=16.0), a, 120.0, 0.6, times)]
    said = NE.faults(ev, 16.0, 0.6, times)
    sudden = NE.faults([(0.0, 0, -1, 0.0), (10.0, 0, -1, -2.0)], 16.0, 0.6, times)
    fails = []
    if not ev or ev[0][0] != 0.0 or ev[0][3] >= 0 or any("sudden" in f for f in said) or not any("sudden" in f for f in sudden):
        fails.append(f"NJS: a level opening on a calm passage ({ev[:2]}): {said}; a sudden change later: {sudden}")
    print("NJS: a level opening on its calm passage is no sudden change" if not fails else "NJS (opening): FAILED")
    return fails


def looks_r1_danced_twice_checks() -> list[str]:
    """figures.danced_twice says what plan_bars dances: a long part named with one figure mixes in the song's
    other figures (not danced twice in a row; check_moves judges the joins with them), and where every
    figure is named, a stretch between two sections dances them in turn, a one-bar figure twice. Until
    1.9.1 it left out both, and only a section's own figures were joined."""
    import random
    import figures as FG
    fails = []
    one_bar = {"poses": ["....|....|.dD.", ".uU.|....|....", "....|....|.dD."]}
    other = {"poses": [".uU.|....|....", "....|....|.dD."]}
    two_bar = {"poses": ["....|....|.dD.", ".uU.|....|...."] * 4}
    for label, c, bars in (
            ("a long part with one figure", {"figures": {"slow": two_bar, "quick": other},
                                             "sections": [{"from": "0:00", "to": "1:20", "figures": ["slow"]}]}, 60),
            ("a stretch between two sections", {"figures": {"tick": one_bar, "tock": other},
                                                "sections": [{"from": "0:00", "to": "0:16", "figures": ["tick", "tock"], "repeat": 1},
                                                             {"from": "0:24", "to": "0:40", "figures": ["tick", "tock"], "repeat": 1}]}, 20),
            ("two sections back to back", {"figures": {"tick": one_bar, "tock": other},
                                           "sections": [{"from": "0:00", "to": "0:16", "figures": ["tick", "tock"], "repeat": 1},
                                                        {"from": "0:16", "to": "0:40", "figures": ["tick", "tock"], "repeat": 1}]}, 20)):
        figs, secs = FG.song_figures(c, None, None)
        plan = FG.plan_bars({k: 2.0 * k for k in range(bars)}, {}, figs, secs, random.Random(1))
        starts = [plan[k]["fig"] for k in sorted(plan) if plan[k]["phase"] == 0.0]
        twice = {x for x, y in zip(starts, starts[1:]) if x == y}
        said = {n for n in figs if FG.danced_twice(c, n, figs[n].length)}
        if said != twice:
            fails.append(f"figures: {label}: danced twice in a row by the plan {sorted(twice)}, by danced_twice {sorted(said)}")
        if label == "a long part with one figure" and not any("slow then quick" in e for e in FG.check_moves(c)):
            fails.append(f"figures: {label}: the joins with the figures mixed in not judged ({FG.check_moves(c)})")
    print("figures: danced_twice as the bars' plan dances (long parts mixed, stretches between sections)"
          if not fails else "figures (danced twice): FAILED")
    return fails


def looks_r1_doc_count_checks() -> list[str]:
    """song-look.md counts the environments of its table as the table lists them. Until 1.9.1 it said 51
    of a table of 50."""
    import re
    doc = (SCRIPTS.parent / "references" / "song-look.md").read_text(encoding="utf-8")
    said = re.search(r"the (\d+) in\s+the table below", doc)
    table = {n for line in doc.splitlines() if line.startswith("| ") for n in re.findall(r"`(\w+Environment)`", line)}
    fails = [] if said and int(said.group(1)) == len(table) else \
        [f"song-look.md: the table counted as {said.group(1) if said else '?'}, it lists {len(table)}"]
    print(f"song-look.md: the table's {len(table)} environments counted right" if not fails else "song-look.md (count): FAILED")
    return fails


def looks_r1_doc_example_checks() -> list[str]:
    """song-moves.md's example moves file passes the checks it teaches: no mistake and no note. Until 1.9.1
    its figures joined the same way twice (a redesign note when built)."""
    import re
    import figures as FG
    doc = (SCRIPTS.parent / "references" / "song-moves.md").read_text(encoding="utf-8")
    block = re.search(r"## 6\. The file\s*```json\n(.*?)```", doc, re.S)
    found = FG.check_moves(json.loads(block.group(1))) if block else ["no example file found"]
    fails = [f"song-moves.md: the example moves file gets {found}"] if found else []
    print("song-moves.md: the example moves file passes its own checks" if not fails else "song-moves.md (example): FAILED")
    return fails


def looks_r1_apply_into_checks() -> list[str]:
    """look.apply_look on levels added to a song keeps what the song's own levels play: their environment
    where a 2.1.0 Info.dat has no environment list (its _environmentName), their colours where the song
    has no colour scheme (-1: the environment's own). Until 1.9.1 the look's environment and scheme took
    the index 0 those levels point at."""
    import copy
    from types import SimpleNamespace
    import look as LK
    import preview
    look = {"environment": "NiceEnvironment", "colors": LK.tidy_colors({"left": "#c81e1e", "right": "#1e50c8"})[0]}

    def seen(info, diff):
        song = SimpleNamespace(info=info, info_version=str(info.get("version") or info.get("_version")))
        lv = SimpleNamespace(characteristic="Standard", difficulty=diff)
        return preview.environment_of(song, lv), tuple(preview.level_colors(song, lv)["left"])
    v21 = {"_version": "2.1.0", "_environmentName": "BigMirrorEnvironment",
           "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": [
               {"_difficulty": "ExpertPlus", "_beatmapFilename": "ExpertPlus.dat", "_environmentNameIdx": 0,
                "_beatmapColorSchemeIdx": 0},
               {"_difficulty": "Hard", "_beatmapFilename": "Hard.dat"}]}]}
    v4 = {"version": "4.0.1", "environmentNames": ["BigMirrorEnvironment"], "colorSchemes": [],
          "difficultyBeatmaps": [{"characteristic": "Standard", "difficulty": d, "beatmapDataFilename": f"{d}.dat",
                                  "environmentNameIdx": 0, "beatmapColorSchemeIdx": 0} for d in ("ExpertPlus", "Hard")]}
    fails = []
    for label, info in (("a 2.1.0 Info.dat with no environment list", v21), ("a v4 song with no colour scheme", v4)):
        info = copy.deepcopy(info)
        before = seen(info, "ExpertPlus")
        LK.apply_look(info, look, ["Hard.dat"])
        after, added = seen(info, "ExpertPlus"), seen(info, "Hard")
        if after != before or added != ("NiceEnvironment", LK.to_rgb(look["colors"]["left"])):
            fails.append(f"look: levels added to {label}: the song's own level {before} -> {after}, the added one {added}")
    print("look: levels added with a look leave the song's own levels as they were" if not fails else "look (added levels): FAILED")
    return fails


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
    # a figure danced twice in a row whose hands end on the swing they start on (down, up, down) is danced
    # upside down the second time, as neither it nor its mirror fits: a note; down, up, down, up flows on
    thrice = FG.check_moves({"figures": {"thrice": {"poses": ["....|....|.dD.", ".uU.|....|....", "....|....|.dD."]},
                                         "four": {"poses": ["....|....|.dD.", ".uU.|....|....", "....|....|.dD.", ".uU.|....|...."]}},
                             "sections": [{"from": "0:00", "to": "0:30", "figures": ["thrice", "four"]}]})
    if sorted(e.split(":")[0] for e in thrice if "into its first" in e) != ["figure thrice", "figure thrice"] \
            or not all(FG.is_note(e) for e in thrice):
        fails.append(f"figures: a figure that cannot be danced again as written or mirrored not noted: {thrice}")
    # one hand ending on the swing it starts on, the other flowing on: danced again as it fits the other
    # hand, the first hand's first cut turned over (not upside down); a part danced on its words naming
    # the figure alone dances on to the bar line after them, so into its start again: the same notes
    lefty = {"figures": {"lefty": {"poses": ["....|....|.dD.", ".uU.|....|....", "....|....|.d.."]}},
             "sections": [{"from": "0:00", "to": "0:30", "figures": ["lefty"]}]}
    said = [e for e in FG.check_moves(lefty) if "into its first" in e]
    if len(said) != 1 or "left hand" not in said[0] or "first cut turned over" not in said[0] or "upside down" in said[0]:
        fails.append(f"figures: one hand coming into a figure danced again on the other swing not said as such: {said}")
    # a hand that touches a dot first comes in on the swing before its first cut's (the dot is that swing); a
    # part's join into a figure for one hand, and into the figure it has just danced (round again), are noted
    # where that figure comes upside down
    dotted = FG.figure_from_spec("dotted", {"poses": ["....|....|.o..", ".u..|....|...."]}).first_parities()
    if dotted != {0: "fore"}:
        fails.append(f"figures: a figure starting on a dot and then an up cut does not come in on the forehand: {dotted}")
    pair = {"poses": ["....|....|.dD.", ".uU.|....|...."]}
    solo = FG.check_moves({"figures": {"pair": pair, "solo": {"poses": [".u..|....|....", "....|....|.d.."]}},
                           "sections": [{"from": "0:00", "to": "0:30", "figures": ["pair", "solo"], "repeat": 1}]})
    round_ = FG.check_moves({"figures": {"b": {"poses": ["....|....|.dD.", ".uU.|....|....", "....|....|.dD."]},
                                         "c": {"poses": [".uU.|....|....", "....|....|.dD.", ".uU.|....|...."]}},
                             "sections": [{"from": "0:00", "to": "0:30", "figures": ["b", "c", "b"], "repeat": 1}]})
    if sum(1 for e in solo if "1 of the 2 joins" in e and "pair then solo" in e) != 1 \
            or sum(1 for e in round_ if "1 of the 3 joins" in e and "b then b" in e) != 1:
        fails.append(f"figures: a join into a one-hand figure, or into the figure just danced, that comes upside "
                     f"down not noted: {solo} / {round_}")
    worded = FG.check_moves({"figures": {"thrice": {"poses": ["....|....|.dD.", ".uU.|....|....", "....|....|.dD."]}},
                             "sections": [{"words": "kavo lemi", "figures": ["thrice"]}]})
    if sum(1 for e in worded if "into its first" in e and "upside down" in e) != 2:
        fails.append(f"figures: a figure danced on its words, alone, not noted where it comes round again: {worded}")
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
    plan = FG.plan_bars({k: 2.0 * k for k in range(8)}, {4: (0, "same"), 5: (1, "same"), 6: (0, "same")}, figs, secs,
                        random.Random(1))
    got = [(plan[k]["fig"], plan[k]["phase"]) for k in range(8)]
    if got != [("one", 0.0), ("one", 0.0), ("two", 0.0), ("two", 4.0), ("one", 0.0), ("one", 0.0), ("two", 0.0), ("two", 4.0)]:
        fails.append(f"figures: a section's figures not danced in turn (also where its music repeats inside it): {got}")
    # a bar playing an earlier bar of its own part again is that bar's copy where it dances the same figure at the
    # same place (its blocks are played again), not where the section's turn dances another figure there
    if [plan[k].get("copy_of") for k in (4, 5, 6)] != [0, 1, None]:
        fails.append(f"figures: bars of a part playing its earlier bars again not marked copies just where they "
                     f"dance the same: {[plan[k].get('copy_of') for k in (4, 5, 6)]}")
    # a part whose music repeats inside it dances every figure its section lists (a two-bar loop under a dance
    # of four bars: the figures in turn, none a copy)
    loop = {k: (k - 2, "same") for k in range(2, 8)}
    plan = FG.plan_bars({k: 2.0 * k for k in range(8)}, loop, figs, [dict(secs[0], figures=["two", "one"])], random.Random(1))
    if [plan[k]["fig"] for k in range(8)] != ["two", "two", "one", "one", "two", "two", "one", "one"] \
            or any(plan[k].get("copy_of") is not None for k in range(8)):
        fails.append(f"figures: a part whose music repeats inside it did not dance its later figures: "
                     f"{[(plan[k]['fig'], plan[k].get('copy_of')) for k in range(8)]}")
    # a part that comes back as another section with the same figures plays the bars again; a copied play of
    # the section's next figure is its turn (the next figure follows)
    again = [{"t0": 0.0, "t1": 8.0, "figures": ["one", "two"]}, {"t0": 8.0, "t1": 16.0, "figures": ["one", "two"]}]
    plan = FG.plan_bars({k: 2.0 * k for k in range(8)}, {4: (0, "same"), 5: (1, "same")}, figs, again, random.Random(1))
    got = [(plan[k]["fig"], plan[k]["phase"], plan[k].get("copy_of")) for k in range(4, 8)]
    if got != [("one", 0.0, 0), ("one", 0.0, 1), ("two", 0.0, None), ("two", 4.0, None)]:
        fails.append(f"figures: a part that comes back did not play the bars again, then its section's next figure: {got}")
    # ... unless its own part's section names other figures (the video danced that chorus otherwise);
    # with no section there, the earlier bar's figure comes back
    two_parts = [{"t0": 0.0, "t1": 8.0, "figures": ["one"]}, {"t0": 8.0, "t1": 16.0, "figures": ["two"]}]
    plan = FG.plan_bars({k: 2.0 * k for k in range(8)}, {5: (1, "same")}, figs, two_parts, random.Random(1))
    if plan[5]["fig"] != "two" or plan[5].get("copy_of") is not None:
        fails.append(f"figures: a part whose section names its own figures danced an earlier part's instead: {plan[5]}")
    plan = FG.plan_bars({k: 2.0 * k for k in range(8)}, {5: (1, "same")}, figs, two_parts[:1], random.Random(1))
    if plan[5].get("copy_of") != 1 or plan[5]["fig"] != "one":
        fails.append(f"figures: a part with no section did not play the earlier part's figure again: {plan[5]}")
    # a figure shorter than its bar (two beats) is danced again to the bar line where a part placed by its
    # time dances it (until 1.9.0 the bar's second half danced none of it); on its words it keeps its length
    short_file = {"figures": {"clap": {"poses": ["....|....|.d..", "....|....|..D.|<"], "length": 2}},
                  "sections": [{"from": "0:00", "to": "0:16", "figures": ["clap"]},
                               {"words": "kesu tava", "figures": ["clap"]}]}
    fs_, ss_ = FG.song_figures(short_file, [(20.0, "Kesu tava lemi", 22.0)], None)
    got_ = [(at, sorted(p_)) for at, p_ in fs_["clap"].poses]
    if fs_["clap"].length != 4.0 or got_ != [(0.0, [0]), (1.0, [1]), (2.0, [0]), (3.0, [1])] \
            or sorted(fs_["clap"].body) != [1.0, 3.0]:
        fails.append(f"figures: a two-beat figure not danced again to its bar line: {fs_['clap'].length} {got_} "
                     f"{fs_['clap'].body}")
    if [s_.get("beats") for s_ in ss_ if "anchor" in s_] != [2.0]:
        fails.append(f"figures: a two-beat figure danced on its words not as long as written: {ss_}")
    four = FG.figure_from_spec("four", {"poses": ["....|....|.d..", "....|....|..D."]})
    if FG.filled_bars(four) is not four:
        fails.append("figures: a figure that fills its bar was changed by filled_bars")
    # a figure longer than whole bars gets the bars that cover it, every pose danced (until 1.9.0 a ten-beat one
    # was rounded to two bars, halves to even, its last two beats never danced)
    ten = FG.figure_from_spec("ten", {"poses": ["....|....|.d..", "....|....|..D."] * 5, "length": 10})
    ten_f = FG.filled_bars(ten)
    if FG.fig_bars(10) != 3 or FG.fig_bars(2) != 1 or FG.fig_bars(8) != 2 or ten_f.length != 12.0 \
            or [at for at, _ in ten_f.poses][:10] != [at for at, _ in ten.poses]:
        fails.append(f"figures: a ten-beat figure not planned for the three bars that cover it ({FG.fig_bars(10)}, "
                     f"{ten_f.length}, {[at for at, _ in ten_f.poses]})")
    # a section's "repeat": 1 dances its one-bar figures once each, in turn (a video doing one move a bar);
    # its one-bar figures are then not danced twice in a row (no note on their seam), and a wrong count is a mistake
    once = {"from": "0:00", "to": "0:16", "figures": ["one", "three"], "repeat": 1}
    figs_once, sec_once = FG.song_figures({"figures": {"one": {"poses": ["....|....|.d..", "....|....|..D.", "....|.u..|....",
                                                                        "....|..U.|...."]},
                                                       "three": {"poses": ["....|....|z..C", "....|....|.dD."]}},
                                           "sections": [once]}, None, None)
    plan = FG.plan_bars({k: 2.0 * k for k in range(8)}, {}, figs_once, sec_once, random.Random(1))
    if [plan[k]["fig"] for k in range(4)] != ["one", "three", "one", "three"]:
        fails.append(f"figures: a section with repeat 1 did not dance its one-bar figures once each: "
                     f"{[plan[k]['fig'] for k in range(4)]}")
    seam_file = {"figures": {"tick": {"poses": ["....|....|.dD.", ".uU.|....|....", "....|....|.dD."]},
                             "tock": {"poses": ["....|....|.dD.", ".uU.|....|...."]}},
                 "sections": [dict(once, figures=["tick", "tock"])]}
    if any("into its first" in e for e in FG.check_moves(seam_file)) \
            or not any("into its first" in e for e in FG.check_moves({**seam_file, "sections": [dict(once, figures=["tick", "tock"], repeat=2)]})):
        fails.append(f"figures: a section's repeat not counted for a figure danced twice in a row: {FG.check_moves(seam_file)}")
    for bad in (0, 2.5, "x", 9):
        if not any("repeat is a whole number" in e for e in FG.check_moves({**seam_file, "sections": [dict(once, figures=["tick"], repeat=bad)]})):
            fails.append(f"figures: a section's repeat of {bad!r} not named as a mistake")
    # a words section's "except" leaves out places its words are sung but the video does not dance them (song
    # times, moved with the audio's lead-in like from and to); a time that cannot be read is a mistake
    import create_song as CS_
    lyr_ex = [(10.0, "Kavo lemi sa", 13.0), (30.0, "Kavo lemi sa", 33.0), (50.0, "Kavo lemi sa", 53.0)]
    ex_sec = {"words": "kavo lemi", "figures": ["tick"], "except": ["0:30.40"]}
    ex_file = {"figures": {"tick": {"poses": ["....|....|.dD.", ".uU.|....|...."]}}, "sections": [ex_sec]}
    got = [s_["anchor"] for s_ in FG.song_figures(ex_file, lyr_ex, None)[1]]
    moved = CS_.shift_moves(ex_file, 1.5)
    got2 = [s_["anchor"] for s_ in FG.song_figures(moved, [(t + 1.5, x, e + 1.5) for t, x, e in lyr_ex], None)[1]]
    if got != [10.0, 50.0] or got2 != [11.5, 51.5] or FG.check_moves(ex_file):
        fails.append(f"figures: a words section's except did not leave out its place: {got} {got2} {FG.check_moves(ex_file)}")
    if not any("except is a list" in e for e in FG.check_moves({**ex_file, "sections": [{**ex_sec, "except": ["soon"]}]})):
        fails.append("figures: a words section's except that cannot be read not named as a mistake")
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
    # a section written as no object (a bare name) is a mistake the check names, never a crash
    odd = {"version": 3, "figures": {"one": {"poses": ["....|....|.Dd.", "....|....|.Uu."]}},
           "sections": ["chorus", {"from": "0:00", "to": "0:30", "figures": ["one"]}]}
    try:
        errs = FG.check_moves(odd)
        secs_ = FG.song_figures(odd, None, None)[1]
    except Exception as e:
        errs, secs_ = [f"crashed: {type(e).__name__}: {e}"], []
    if not any("an object with" in e for e in errs) or len(secs_) != 1:
        fails.append(f"figures: a section that is no object not named as a mistake, or the rest not danced: {errs} {secs_}")
    # a dance figure's hand held up (an arm circling overhead: red in the top row eight beats running) stays up
    # (FIG_TOP_RUN, within FIG_TOP_SHARE of the caps); the same blocks not a figure's come down to TOP_RUN in a row
    from bsmap import Note as N_

    def overhead():
        ns = [N_((8.0 + 0.5 * i) * 2, 0 if i % 2 == 0 else 1, 2, 0, 1 if i % 2 == 0 else 2, 0, 8.0 + 0.5 * i)
              for i in range(8)]
        ns += [N_(t * 2, 2 + (int(t * 2) % 2), 0, 1, 1 if int(t * 2) % 2 == 0 else 0, 0, t)
               for t in [x * 0.5 for x in range(30)]]
        ns += [N_(t * 2, 1, 0, 0, 1 if int(t * 2) % 2 == 0 else 0, 0, t) for t in (1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 13.0, 14.0)]
        return ns
    held_ns, free_ns = overhead(), overhead()
    held_up = {(round(n.t, 2), n.c) for n in held_ns if n.y == 2}
    P.limit_top_row(held_ns, "ExpertPlus", set(), held_up)
    P.limit_top_row(free_ns, "ExpertPlus", set())
    up_held = sum(1 for n in held_ns if n.y == 2 and n.c == 0)
    up_free = sum(1 for n in free_ns if n.y == 2 and n.c == 0)
    if up_held != 8 or up_free >= 8 or P.top_runs(free_ns, P.TOP_RUN["ExpertPlus"]):
        fails.append(f"figures: a figure's hand held up not kept up, or blocks up there not a figure's not brought down: "
                     f"{up_held} {up_free}")
    print("figures: poses, blades, sideways stacks, mistakes and notes, counts, the bars' plan, the poses' "
          "diagonals and a figure's hand held up" if not fails else "figures: FAILED")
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
    # a hit between a dance figure's counts: a hand whose next block is a dot (cut from either swing) is free
    # to cut it, and a pose of two dots is no same-way pair (whose hands would come in on different swings)
    ok = {0: True, 1: True}
    got = (P.between_free(ok, {0: None, 1: None}), P.between_free(ok, {0: "fore", 1: None}), P.between_free(ok, {1: "back"}),
           P.between_free({0: False, 1: True}, {0: None, 1: None}), P.between_free(ok, {0: "fore", 1: "back"}))
    if got != ([0, 1], [1], [0], [1], []):
        fails.append(f"holes: the hands free to cut between a figure's counts are {got}, not ([0, 1], [1], [0], [1], [])")
    pairs = (P.same_way_pair({0: (1, 2, 8), 1: (2, 2, 8)}), P.same_way_pair({0: (1, 0, 1), 1: (2, 0, 1)}),
             P.same_way_pair({0: (1, 0, 1), 1: (2, 0, 0)}), P.same_way_pair({0: (1, 0, 1)}))
    if pairs != (False, True, False, False):
        fails.append(f"holes: same-way pairs taken as {pairs}, not (False, True, False, False): two dots are none")
    print("holes: empty stretches filled, quiet ones left, a copy that would empty one kept as it was; a hand with a "
          "dot next cuts between a figure's counts" if not fails else "holes: FAILED")
    return fails


def music_wall_checks() -> list[str]:
    """music_walls.py: a stretch with no beat (soft knocks at no steady beat before the drums come
    in) found, and nothing in the drums, nor in a quiet motif on the beats, whatever the bar phase; its walls on its sounds, in the lanes and clear of the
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
    # a quiet motif on the beats, two bars long (hits on four of every eight beats, three of them in a row
    # across the bar line) is a beat to play wherever the bars start (until 1.9.0 a bar's own four beats
    # decided: where the bars start on two of the four beats, each bar held two hits, and no beat)
    hit = (np.random.default_rng(6).standard_normal(int(0.25 * SR)) * np.exp(-np.arange(int(0.25 * SR)) / SR * 12)
           * 0.3).astype(np.float32)
    y2 = np.zeros(int(intro_s * SR) + len(drums), dtype=np.float32)
    for i in range(3, 28):                                   # (beats 0.5 s apart; the drums' first kick at 14 s)
        if i % 8 in (3, 4, 5, 0):
            y2[int(i * 0.5 * SR):int(i * 0.5 * SR) + len(hit)] += hit
    y2[int(intro_s * SR):] += drums
    a2 = A.analyze_array(y2, SR)
    grid2 = [0.5 * i for i in range(int(len(y2) / SR / 0.5) - 1)]
    motif = {p: MW.beatless_spans(a2, grid2, p) for p in range(4)}
    if any(motif.values()):
        fails.append(f"music walls: a quiet motif on the beats taken for a stretch with no beat (by bar phase): {motif}")
    print("music walls: the stretch with no beat (a quiet motif on the beats is none, wherever the bars start), its walls, the "
          "beat beside the track, v2" if not fails else "music walls: FAILED")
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
            # the song's end cut on the moved lines: the last line, sung before the end in the recording's timing
            # (30.0), starts after it once moved (32.0 of 32.5 s: in its last second); until 1.9.0 it was kept
            a3, info3 = types.SimpleNamespace(duration=32.5), {}
            create_song.song_lines(a3, create_song.Lyrics(list(lines)), tmp / "song.egg", 2.0, info3)
            if [x[0] for x in a3.lyrics] != ([12.0, 22.0] if want == 12.0 else [10.0, 20.0, 30.0]) \
                    or any(x[2] > 32.5 for x in a3.lyrics):
                fails.append(f"lyrics timing: the song's end cut before the saved lyrics were moved: {list(a3.lyrics)}")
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
    # (torn_pair, which every two-hand step the generator takes from a song's own moves must pass: up against
    # down in the top row is torn; the same way, another row, or sideways against up is not)
    if not P.torn_pair([[0, 0, (1, 2)], [1, 1, (2, 2)]]) or not P.torn_pair([[0, 5, (0, 2)], [1, 6, (3, 2)]]) \
            or P.torn_pair([[0, 0, (1, 2)], [1, 0, (2, 2)]]) or P.torn_pair([[0, 0, (1, 1)], [1, 1, (2, 1)]]) \
            or P.torn_pair([[0, 2, (1, 2)], [1, 0, (2, 2)]]):
        fails.append("figure in step: torn_pair does not tell a torn two-hand step from a whole one")
    # (a torn setting-up pair between the counts: one hand swings alone, the one that did not hit last, or
    # after a two-hand hit, when no hand hit last, the one that rested longer; never both)
    if P.between_hand(0, {0: 9.0, 1: 3.0}) != 1 or P.between_hand(1, {0: 3.0, 1: 9.0}) != 0 \
            or P.between_hand(None, {0: 4.0, 1: 6.0}) != 0 or P.between_hand(None, {0: 6.0, 1: 4.0}) != 1:
        fails.append("figure in step: between_hand does not pick the one hand that swings alone between the counts")
    print("figure in step: no pose cut opposite ways by its hands, the poses two-handed" if not fails
          else "figure in step: FAILED")
    return fails


def rested_figure_checks(wav: Path) -> list[str]:
    """A dance figure's play keeps its cuts as written where the hand comes in fresh: a hand that rested
    over 2 s (or starts with a dot after a rest) cuts the figure's first block as written, and a figure
    whose arms are thrown up after a rest comes up, not upside down (fig_variant, fig_cube); inside one
    play a hand that pauses up to FIG_PAUSE_S between its cuts dances on, the other swing (fig_swing_due)."""
    import contextlib
    import io
    import audio
    import placement as P
    fails = []
    for args, want, what in (
            (("back", 12.5, 10.0, 10.0, "fore", True, "fore"), "back", "a pause of 2.5 s inside the play: dances on"),
            (("back", 15.0, 10.0, 10.0, "fore", True, "fore"), "back", "a pause of 5 s: comes in fresh, as written"),
            (("fore", 15.0, 10.0, 10.0, "fore", True, "fore"), "fore", "a pause of 5 s: as written (forehand)"),
            (("back", 12.5, None, 10.0, "fore", True, "fore"), "back", "rested after another figure: as written"),
            (("back", 10.5, None, 10.0, "back", False, "fore"), "fore", "no rest: the flow's swing"),
            (("back", 10.5, 10.0, 10.0, None, True, "fore"), "back", "after the play's own dot that left it open: as written")):
        if P.fig_swing_due(*args) != want:
            fails.append(f"rested figure: {what}: {P.fig_swing_due(*args)}, not {want}")
    # Easy and Normal: a figure with a pause in it, then both arms thrown up once every eight beats (4 s), the
    # hands often resting before it: a hand that rested over 2 s throws its arm up (until 1.9.0 it came down)
    moves = {"version": 2, "song": "Self Test - Drum Loop", "source": "made up for the self-test",
             "figures": {
                 "pause_wave": {"about": "the left arm cuts down, waits, then comes up; the right keeps time", "length": 8,
                                "poses": [[0, "....|....|.dD."], [2, "....|....|..U."], [4, "....|....|..D."],
                                          [5, "....|....|.u.."], [6, "....|....|..U."]]},
                 "arms_up": {"about": "both arms thrown up once in eight beats, resting between, leaning left",
                             "length": 8, "poses": [[0, ".uU.|....|....|<"]]}},
             "sections": [{"from": "0:00", "to": "0:34", "figures": ["pause_wave"], "about": "first half"},
                          {"from": "0:34", "to": "1:10", "figures": ["arms_up"], "about": "second half"}]}
    raised, down = 0, []
    for d in ("Easy", "Normal"):
        with contextlib.redirect_stdout(io.StringIO()):
            lv = create_song.build_levels(wav, [d], bpm=BPM, seed=1, title="Self Test", artist="Self Test",
                                          a=audio.analyze(wav), choreo=moves, info={})[4][d]
        hand = {c: sorted((n for n in lv.notes if n.c == c), key=lambda n: n.t) for c in (0, 1)}
        # (the figure's count in each play: its body mark's; the song's last hit comes down as an ending's does)
        counts = sorted({round(s, 2) for s, _, _ in getattr(lv, "body_moves", None) or [] if 33.0 <= s <= 64.0})
        for c in (0, 1):
            for i, n in enumerate(hand[c]):
                if i == 0 or n.t - hand[c][i - 1].t <= 2.0 or n.d == 8 or not any(abs(n.t - s) < 0.06 for s in counts):
                    continue                                # (only the figure's count, where the hand rested over 2 s)
                if n.d in (0, 4, 5):
                    raised += 1
                else:
                    down.append(f"{d} {n.t:.2f}")
    if raised < 3 or down:
        fails.append(f"rested figure: arms thrown up after a rest came down at {down} ({raised} came up)")
    print("rested figure: a hand that comes in fresh cuts the figure as written; a pause inside a play dances on"
          if not fails else "rested figure: FAILED")
    return fails


def danced_again_checks() -> list[str]:
    """A dance danced again where the music now sounds on counts it rested on the first time (its words'
    first place in a quieter intro, the chorus with the drums on every count after it) dances them all:
    repeat_rhythm keeps that bar's own hits on the dance's counts, the earlier bar's places added, and
    replay_bars leaves the bar as it was, its own play of the figure, rather than putting the earlier
    bar's blocks there (without the counts, both take the earlier bar's rests, as until 1.9.0)."""
    import random
    import types
    import choreo
    import placement as P
    from bsmap import Note
    fails = []

    def mk(p):
        return {"pos": float(p), "t": 0.5 * p}
    # 120 BPM: bar 2 plays bar 0 again; bar 0 has hits on counts 1 and 2 only, bar 2 on all four, each a
    # count the dance puts a pose on (two-bar window 1, its first bar)
    moms = [mk(p) for p in (0, 1, 8, 9, 10, 11)]
    a = types.SimpleNamespace(spare_moments=None)
    for counts, want in (({1: {0.0, 1.0, 2.0, 3.0}}, [8.0, 9.0, 10.0, 11.0]), (None, [8.0, 9.0])):
        got = sorted(m["pos"] for m in P.repeat_rhythm(list(moms), moms, a, 0, {2: (0, 1.0)}, 0.2, counts) if m["pos"] >= 8)
        if got != want:
            fails.append(f"danced again: repeat_rhythm (counts {counts}) gave the bar played again hits at {got}, not {want}")
    # bar 3 plays bar 1 again: bar 1 red down, up; bar 3 down, up, down, up on the dance's four counts
    let = "udlrqezco"

    def cube(t, c, d):
        return Note(t * 2.0, 1 if c == 0 else 2, 0, c, d, 0, t)
    for counts, want_done, want in (({3: {0.0, 1.0, 2.0, 3.0}}, 0, "6.0rd 6.5ru 7.0rd 7.5ru"), (None, 1, "6.0rd 6.5ru")):
        ns = [cube(2.0, 0, 1), cube(2.5, 0, 0), cube(6.0, 0, 1), cube(6.5, 0, 0), cube(7.0, 0, 1), cube(7.5, 0, 0)]
        done = choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.2,
                                  random.Random(1), 120.0, {}, rest_s=1.2, counts=counts)
        got = " ".join(f"{n.t:.1f}{'rb'[n.c]}{let[n.d]}" for n in sorted(ns, key=lambda n: (n.t, n.c)) if n.t >= 6.0)
        if done != want_done or got != want:
            fails.append(f"danced again: replay_bars (counts {counts}) replayed {done} bars, the bar played again {got}")
    print("danced again: a dance danced again on counts its first place rested on keeps them all" if not fails
          else "danced again: FAILED")
    return fails


def _placement_r1_track(seconds: int = 24):
    """For the placement checks below: a made-up drum track (120 BPM, kick and snare on the beats from the
    fifth on, a hi-hat on each sixteenth between them), analysed, with no voice and no lyrics; its beats,
    its tempo and the levels' statistics."""
    import audio as A
    import elements as E
    sr, bpm = 22050, 120.0
    beat = 60.0 / bpm
    rng = np.random.default_rng(3)
    y = np.zeros(seconds * sr, dtype=np.float32)

    def add(t, s):
        i = int(t * sr)
        seg = s[:max(0, len(y) - i)]
        y[i:i + len(seg)] += seg
    tt = np.arange(int(0.25 * sr)) / sr
    kick = (np.sin(2 * np.pi * (110 * np.exp(-tt * 18) + 45) * tt) * np.exp(-tt * 14)).astype(np.float32)
    snare = (rng.standard_normal(len(tt)) * np.exp(-tt * 22) * 0.5).astype(np.float32)
    hat = (rng.standard_normal(int(0.05 * sr)) * np.exp(-np.arange(int(0.05 * sr)) / sr * 90) * 0.2).astype(np.float32)
    for b in range(4, int(seconds / beat) - 4):
        add(b * beat, kick if b % 2 == 0 else snare)
        for q in (1, 2, 3):
            add(b * beat + q * beat / 4, hat)
    a = A.analyze_array(y / max(1.0, float(np.abs(y).max())), sr)
    a.src, a.voice, a.lead, a.instrumental = None, None, None, False
    a.lyrics, a.words, a.hook_words, a.hook_offset = [], [], set(), 0.0
    beats = np.arange(0.0, seconds, beat)
    a.character = E.song_character(a, A.music_profile(a, beats, bpm))
    return a, beats, bpm, create_song.load_stats()


def _placement_r1_build(a, beats, bpm, stats, diff, **mocks):
    """One level built from the made-up track (placement.build_level, seed 1), the song's parts found to
    repeat nowhere and no echo of its ending anywhere (the loop sounds the same throughout), the placement
    functions named in mocks stood in for."""
    import contextlib
    import random
    from unittest import mock
    import placement as P
    tg = create_song.level_targets(stats, diff)
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.object(P.choreo, "song_twins", lambda *a_, **k_: {}))
        mocks = {"mark_finale_echoes": lambda *a_, **k_: [], **mocks}
        for name, fn in mocks.items():
            st.enter_context(mock.patch.object(P, name, fn))
        lv, _ = P.build_level(a, beats, stats, diff, random.Random(1), bpm, tg, None, 0)
    return lv, tg


def placement_r1_easy_endings_checks() -> list[str]:
    """An Easy level comes out the same whatever was built before it on the song's audio: the sung line
    endings another level planned are not followed there, nor do they keep a hand resting (until 1.9.1 they
    were left on the audio, and Easy, which plans none, used the last level's: a calmer Easy rebuilt after
    the others followed that level's endings), and Easy sets the song's sung endings as every level does;
    where they are unset (None, as audit.py leaves them), a level's held notes are listed all the same.
    The made-up drum track; the endings made up."""
    import types
    from unittest import mock
    import placement as P
    fails = []
    a, beats, bpm, stats = _placement_r1_track()
    lv0, _ = _placement_r1_build(a, beats, bpm, stats, "Easy")
    hits = sorted({round(n.t, 3) for n in lv0.notes})
    t0 = hits[len(hits) // 2]
    t1 = next((t for t in hits if t >= t0 + 1.2), None)
    if t1 is None:
        return ["easy endings: the made-up Easy level has too few blocks to try"]
    # (what a level built before leaves behind: an ending from one of Easy's hits to a later one)
    a.phrase_tails, a.phrase_reach, a.phrase_stretches = [(t0, t1)], [(t0, t1)], [(t0, t1)]
    a.phrase_stops = {(round(t0, 3), round(t1, 3)): t1}
    lv1, _ = _placement_r1_build(a, beats, bpm, stats, "Easy")

    def shown(lv):
        return [(round(n.t, 3), n.c, n.x, n.y, n.d) for n in sorted(lv.notes, key=lambda n: (n.t, n.c, n.y))]
    if shown(lv1) != shown(lv0) or [f["kind"] for f in lv1.vocal_spans] != [f["kind"] for f in lv0.vocal_spans]:
        fails.append(f"easy endings: an Easy level built after another level's sung endings were planned differs from "
                     f"one built before ({len(lv1.notes)} blocks, not {len(lv0.notes)}; arcs "
                     f"{[(round(f['t0'], 2), round(f['t1'], 2)) for f in lv1.vocal_spans]})")
    # Easy sets the song's sung endings (a held note's arc goes nowhere inside one), as every level does
    fa = types.SimpleNamespace(voice=types.SimpleNamespace(holds=[], runs=[]), lyrics=[], words=[], duration=60.0,
                               hook_words=set(), phrase_stretches=[(1.0, 2.0)])
    with mock.patch.object(P, "line_end_phrases", lambda a_: [[{"t": 30.0, "end": 31.0}, {"t": 31.0, "end": 31.6}]]):
        P.mark_voice_runs([], fa, "Easy", 0.571)
    if fa.phrase_stretches != [(30.0, 31.6)]:
        fails.append(f"easy endings: Easy leaves the sung endings another level set ({fa.phrase_stretches}), not the "
                     f"song's own [(30.0, 31.6)]")
    # the held notes a level follows, where audit.py has left the song's sung endings unset (None): until
    # 1.9.1 that failed
    fn = types.SimpleNamespace(voice=types.SimpleNamespace(holds=[{"t": 5.0, "end": 6.5}]), lyrics=[], duration=60.0,
                               hook_words=set(), phrase_stretches=None)
    try:
        got = [(x["t0"], x["t1"]) for x in P.voice_spans(fn, "Expert", every=True)]
    except TypeError as e:
        got = str(e)
    if got != [(5.0, 6.5)]:
        fails.append(f"easy endings: with the sung endings unset the held note's arc is {got}, not [(5.0, 6.5)]")
    print("easy endings: Easy builds the same after any level; its sung endings are the song's" if not fails
          else "easy endings: FAILED")
    return fails


def placement_r1_hook_offset_checks() -> list[str]:
    """--hook-offset moves the hook and the words placed after it, not the other lines: a line that does not
    sing the hook keeps its first word's double where the word aligner puts it (until 1.9.1 every line's
    moved, wherever the aligner was sure of its first word), and a line opening with the hook word has its
    first word's double moved, also where the aligner did not place it (until 1.9.1 not), on the voice's
    entry moved. Made-up lines and words; the hook's sound found nowhere (stood in for)."""
    import types
    from unittest import mock
    import placement as P
    fails = []
    beat = 0.5
    lyr = [(2.0, "mira tolu sen", 3.8), (4.0, "zuna kesa lo", 5.8), (6.0, "kano veli dara", 7.8),
           (8.0, "zuna peri do", 9.8)]
    words = [{"t": 2.0, "end": 2.3, "word": "mira", "line": 0, "k": 0, "score": 0.95},
             {"t": 4.0, "end": 4.3, "word": "zuna", "line": 1, "k": 0, "score": 0.95}]
    hop = 0.01
    rms = np.zeros(1200)
    for s0, s1 in ((2.0, 3.8), (4.0, 5.8), (6.0, 7.8), (8.125, 9.8)):   # (the last line's voice comes in an eighth late)
        rms[int(s0 / hop):int(s1 / hop)] = 1.0
    keep = lambda *a_, **k_: a_[2]                          # noqa: E731  (the hits as they are)
    got = {}
    for off in (0.0, 0.25):
        ms = [{"t": k * beat / 4, "grid_t": k * beat / 4, "pos": k / 4.0, "sub": 1.0 if k % 4 == 0 else 0.55 if k % 2 == 0 else 0.25,
               "metric": 1.0 if k % 4 == 0 else 0.5 if k % 2 == 0 else 0.25, "pct": 0.8, "low": 0.5, "high": 0.5,
               "sing": 0.8, "sing_lead": 0.8, "groove": 0.0, "in_groove": False, "sing_mix": 0.5} for k in range(96)]
        voice = types.SimpleNamespace(a=types.SimpleNamespace(rms=rms, hop_s=hop, frame=lambda t: int(round(t / hop))),
                                      rough=[], notes=[], holds=[], runs=[])
        a = types.SimpleNamespace(voice=voice, voice_attacks=np.array([2.0, 4.0, 6.0, 8.125]), hook_offset=off,
                                  hook_words={"zuna"}, words=words, lyrics=lyr, spare_moments=[])
        with mock.patch.object(P, "hook_moments", lambda *a_, **k_: []), mock.patch.object(P, "hooks_from_words", keep), \
                mock.patch.object(P, "stamp_hooks_on_repeats", keep), mock.patch.object(P, "hooks_from_lines", keep), \
                mock.patch.object(P, "shouts_on_voice", keep):
            P.mark_lyric_lines(ms, a)
        got[off] = [round(m["t"], 3) for m in ms if m.get("lyric")]
    if got[0.0] != [2.0, 4.0, 6.0, 8.125] or got[0.25] != [2.0, 4.25, 6.0, 8.375]:
        fails.append(f"hook offset: the lines' first words at {got[0.0]} s, moved 0.25 s by --hook-offset to {got[0.25]} s "
                     f"(not [2.0, 4.0, 6.0, 8.125] and [2.0, 4.25, 6.0, 8.375]: only the lines opening with the hook move)")
    print("hook offset: only the hook lines' first words move with --hook-offset" if not fails else "hook offset: FAILED")
    return fails


def placement_r1_burst_double_checks() -> list[str]:
    """A powerful double sung inside an arced burst (made up: a hook word on a beat between the burst's
    syllables) gets both hands, and no burst runs over it: until 1.9.1 the burst kept both hands busy to its
    last syllable, and the double had no block at all. The made-up drum track; the hook and the burst stood
    in for."""
    import placement as P
    fails = []
    a, beats, bpm, stats = _placement_r1_track()
    moms = P.candidate_moments(a, beats, 0)
    hook = min((m for m in moms if m["sub"] == 1.0), key=lambda m: abs(m["t"] - 8.5))["t"]
    run = [m["t"] for m in moms if 0.0 < abs(m["t"] - hook) <= 0.65]

    def lyr(ms, a_):
        for m in ms:
            if abs(m["t"] - hook) < 0.005:
                m["lyric"], m["sing"], m["sing_lead"] = "hook", 1.0, 1.0

    def runs(ms, a_, *r, **k):
        for m in ms:
            if any(abs(m["t"] - x) < 0.005 for x in run):
                m["burst"], m["run"] = True, 1
        return 1
    lv, _ = _placement_r1_build(a, beats, bpm, stats, "Expert", mark_lyric_lines=lyr, mark_voice_runs=runs)
    at = sorted(n.c for n in lv.notes if abs(n.t - hook) < 0.01)
    over = [(round(f["t0"], 2), round(f["t1"], 2)) for f in lv.vocal_spans if f["kind"] == "arcrun" and f["t0"] < hook < f["t1"]]
    if at != [0, 1] or over:
        fails.append(f"burst over a double: the hook at {hook:.2f} s inside a burst is cut by hands {at}, not both "
                     f"(bursts over it: {over})")
    print("burst over a double: the double keeps both hands, the burst stops before it" if not fails
          else "burst over a double: FAILED")
    return fails


def placement_r1_easy_turn_checks() -> list[str]:
    """smooth_turns on Easy never turns a hook's, the finale's or the last hit's block (fixed_ids) to mend the
    turn after it: the hit keeps its cut and the turn stays (until 1.9.1 Easy turned the hook's powerful down
    double up). Made up: a hook's down double, red down again half a second later beside a blue left cut."""
    import placement as P
    from bsmap import Note
    fails = []

    def nt(t, x, y, c, d):
        return Note(t * 2.0, x, y, c, d, 0, t)
    for diff, red_next in (("Easy", 1), ("Normal", 8)):
        ns = [nt(1.0, 1, 0, 0, 1), nt(1.0, 2, 0, 1, 1), nt(1.5, 1, 0, 0, 1), nt(1.5, 2, 0, 1, 2)]
        P.smooth_turns(ns, diff, 10.0, frozenset(), frozenset({id(ns[0]), id(ns[1])}))
        if (ns[0].d, ns[1].d, ns[2].d) != (1, 1, red_next):
            fails.append(f"easy turns: on {diff} the hook's down double came out cut {ns[0].d}/{ns[1].d} (red's next "
                         f"{ns[2].d}), not 1/1 ({red_next})")
    print("easy turns: a hook's double keeps its cut on Easy too" if not fails else "easy turns: FAILED")
    return fails


def placement_r1_partner_flow_checks() -> list[str]:
    """smooth_turns turns a same-way double's other block with it only where that hand still flows into its
    own next cut (until 1.9.1 only its cut before was checked, and one pass left the other hand turning 45
    degrees into its next cut, a flow break). Made up: red up, then red and blue down-right together, red
    left after; blue down-right before."""
    import placement as P
    from bsmap import Note
    fails = []

    def nt(t, x, y, c, d):
        return Note(t * 2.0, x, y, c, d, 0, t)
    ns = [nt(1.0, 0, 0, 0, 0), nt(1.5, 0, 0, 0, 7), nt(2.0, 0, 1, 0, 2), nt(1.0, 3, 0, 1, 7), nt(1.5, 3, 0, 1, 7)]
    P.smooth_turns(ns, "Expert", 18.0)
    breaks = []
    for c in (0, 1):
        mine = sorted((n for n in ns if n.c == c), key=lambda n: n.t)
        breaks += [(c, p.t, n.t) for p, n in zip(mine, mine[1:])
                   if n.t - p.t < 1.0 and 8 not in (p.d, n.d) and P.turn_angle(p.d, n.d) < 90]
    if breaks:
        fails.append(f"partner flow: one pass of smooth_turns leaves flow breaks (hand, from, to): {breaks}")
    print("partner flow: the other hand of a double turns only where it still flows" if not fails else "partner flow: FAILED")
    return fails


def placement_r1_burst_rhythm_checks() -> list[str]:
    """A bar that plays another bar again keeps an arced burst's syllables a sixteenth apart on a calmer
    level too (repeat_rhythm: two syllables of one burst are as close as the rhythm took them; until 1.9.1
    every hit was held the level's smallest gap apart, and one step calmer on Expert every other syllable
    went). Made-up moments."""
    import types
    import placement as P
    fails = []
    moms = [{"t": k * 0.125, "pos": k / 4.0, "pct": 0.8} for k in range(64)]
    burst = [m for m in moms if 4.0 <= m["pos"] <= 4.75]
    for m in burst:
        m["burst"], m["run"] = True, 1
    chosen = sorted([m for m in moms if m["pos"] in (0, 1, 2, 3, 8, 9, 10)] + burst, key=lambda m: m["t"])
    for gap in (0.117, 0.117 * 1.1):
        kept = [m["t"] for m in P.repeat_rhythm(chosen, moms, types.SimpleNamespace(spare_moments=[]), 0, {2: (0, 1.0)}, gap)
                if m.get("run") == 1]
        if kept != [2.0, 2.125, 2.25, 2.375]:
            fails.append(f"burst rhythm: with the smallest gap {gap:.3f} s the burst keeps {kept}, not all four syllables")
    print("burst rhythm: a burst keeps its syllables in a bar played again" if not fails else "burst rhythm: FAILED")
    return fails


def placement_r1_hook_landing_checks() -> list[str]:
    """A hook word's arc never lands so close before the next of the song's biggest hits (a stab of the
    ending's figure come again, a shout) that its hand could not come back down on it with the other: with
    every hit where the word stops that close, it lands on that big hit itself, or is not followed (until
    1.9.1 such a hit was taken all the same, and the big hit came out one-handed). Expert+, the made-up drum
    track; the hook, the stab and the word, sung to 0.05 s before the stab, stood in for."""
    import placement as P
    fails = []
    a, beats, bpm, stats = _placement_r1_track()
    moms = P.candidate_moments(a, beats, 0)
    hook = min((m for m in moms if m["sub"] == 1.0), key=lambda m: abs(m["t"] - 6.5))["t"]
    stab = min((m for m in moms if m["sub"] == 1.0), key=lambda m: abs(m["t"] - 7.5))["t"]

    def lyr(ms, a_):
        for m in ms:
            if abs(m["t"] - hook) < 0.005:
                m["lyric"], m["sing"], m["sing_lead"] = "hook", 1.0, 1.0
            if abs(m["t"] - stab) < 0.005:
                m["stab"] = True

    def spans(a_, ts):
        return [{"kind": "arc", "t0": t, "t1": stab - 0.05, "n": 1, "tail": True, "hookword": True, "attack": t}
                for t in ts if abs(t - hook) < 0.005]
    lv, tg = _placement_r1_build(a, beats, bpm, stats, "ExpertPlus", mark_lyric_lines=lyr, hook_word_spans=spans)
    at = sorted(n.c for n in lv.notes if abs(n.t - stab) < 0.01)
    near = max(0.3, tg["min_hand_gap"] + 0.05)
    crowd = [(round(f["t0"], 2), round(f["t1"], 2)) for f in lv.vocal_spans
             if f["kind"] == "arc" and 0.02 < stab - f["t1"] < near]
    if at != [0, 1] or crowd:
        fails.append(f"hook landing: the stab at {stab:.2f} s is cut by hands {at}, not both (arcs landing just "
                     f"before it: {crowd})")
    print("hook landing: a hook word's arc never lands just before a big hit" if not fails else "hook landing: FAILED")
    return fails


def placement_r1_burst_attacks_checks() -> list[str]:
    """An arced burst sung outside the lyric lines (an ad-lib after the last line) keeps its syllables after a
    line's sung ending that has no hit to land on: its syllables are matched to all of the voice's attacks
    (until 1.9.1 such an ending switched them to the attacks inside the lines, and the burst was lost).
    Made-up moments, voice and ending."""
    import types
    from unittest import mock
    import placement as P
    fails = []

    def mo(t, sub=0.25):
        return {"t": t, "grid_t": t, "pos": t * 2.0, "sub": sub, "metric": sub, "pct": 0.8, "low": 0.5, "high": 0.5,
                "sing": 0.8, "sing_lead": 0.8, "groove": 0.0, "in_groove": False, "sing_mix": 0.5}
    syl = [7.0, 7.125, 7.25, 7.375]
    moms = [mo(t, 1.0) for t in (1.0, 1.5, 2.0, 2.5)] + [mo(t) for t in syl] + [mo(t, 1.0) for t in (8.0, 8.5)]
    voice = types.SimpleNamespace(holds=[], runs=[[{"t": t} for t in syl]], a=types.SimpleNamespace(onsets=np.array([1.0, 2.0] + syl)))
    a = types.SimpleNamespace(voice=voice, voice_attacks=np.array([1.0, 2.0]), lyrics=[(1.0, "mira tolu sen", 2.5)],
                              words=[], duration=20.0, hook_words=set())
    with mock.patch.object(P, "line_end_phrases", lambda a_: []), \
            mock.patch.object(P, "line_end_arcs", lambda *a_, **k_: [(3.0, 3.8, 2.9)]), \
            mock.patch.object(P, "repeat_twins", lambda *a_, **k_: {}):
        P.mark_voice_runs(moms, a, "Expert", 0.231)
    got = [m["t"] for m in moms if m.get("run")]
    if got != syl:
        fails.append(f"burst attacks: after a sung ending with no hit to land on, the burst outside the lines keeps {got}, "
                     f"not {syl}")
    print("burst attacks: a burst outside the lines keeps its syllables" if not fails else "burst attacks: FAILED")
    return fails


def placement_r1_made_up_marks_checks() -> list[str]:
    """A block made up for a sung ending's arc to start or land on (no hit there) takes the nearest moment's
    measures and none of its marks: next to a shout, it is no shout (until 1.9.1 it copied the shout's mark,
    and a dance figure counted a shout that was not there). Made-up moments, voice and ending."""
    import types
    from unittest import mock
    import placement as P
    fails = []

    def mo(t, **k):
        return {"t": t, "grid_t": t, "pos": t * 2.0, "sub": 1.0, "metric": 1.0, "pct": 0.8, "low": 0.5, "high": 0.5,
                "sing": 0.8, "sing_lead": 0.8, "groove": 0.0, "in_groove": False, "sing_mix": 0.5, **k}
    moms = [mo(4.0), mo(4.25), mo(4.7, lyric="hook", shout=True), mo(5.35), mo(5.6), mo(7.05, lyric="hook", shout=True),
            mo(7.3), mo(7.55)]
    voice = types.SimpleNamespace(holds=[], runs=[], a=types.SimpleNamespace(onsets=np.array([4.7, 5.0, 6.5, 7.05])))
    a = types.SimpleNamespace(voice=voice, voice_attacks=np.array([5.0, 6.5]), lyrics=[], words=[], duration=20.0,
                              hook_words=set())
    with mock.patch.object(P, "line_end_phrases", lambda a_: []), \
            mock.patch.object(P, "line_end_arcs", lambda *a_, **k_: [(5.0, 6.6, 4.9)]), \
            mock.patch.object(P, "repeat_twins", lambda *a_, **k_: {}):
        P.mark_voice_runs(moms, a, "Expert", 0.231)
    made = [m for m in moms if m["t"] in (5.0, 6.5)]
    shouts = [m["t"] for m in moms if m.get("shout")]
    if len(made) != 2 or shouts != [4.7, 7.05] or any(m.get("lyric") for m in made):
        fails.append(f"made-up marks: blocks made up for a sung ending at {[m['t'] for m in made]}; shouts at {shouts}, "
                     f"not only [4.7, 7.05]")
    print("made-up marks: a block made up next to a shout is no shout" if not fails else "made-up marks: FAILED")
    return fails


def placement_r1_ending_beat_checks() -> list[str]:
    """"About a beat" in a line's sung ending (OH_REATTACK_BEATS: an exclamation sung again later than that
    starts its arc with the held note) is measured on the level's beat, which build_level hands down: with
    the song's beat estimated at 3:2 of it (a 120 BPM level whose sound reads as 80 BPM), an "oh" sung again
    0.75 s (a beat and a half) after the held word starts the arc at the word (until 1.9.1 the estimate was
    the measure, and the arc started a beat and a half late). Made-up ending and track."""
    import types
    from unittest import mock
    import placement as P
    fails = []
    fa = types.SimpleNamespace(voice=types.SimpleNamespace(held_raw=[]), _beat_cache=0.75)
    ph = [[{"t": 10.0, "end": 10.75, "exclaim": True}, {"t": 10.75, "end": 11.6}]]
    with mock.patch.object(P, "line_end_phrases", lambda a_: ph):
        try:
            got = [round(x, 2) for x, _ in P.line_end_arcs(fa, beat_s=0.5)]
        except TypeError as e:
            got = str(e)
    if got != [10.0]:
        fails.append(f"ending beat: an ending's arc on a 0.5 s beat starts at {got}, not [10.0]")
    seen = []
    with mock.patch.object(P, "line_end_phrases", lambda a_: []), \
            mock.patch.object(P, "line_end_arcs", lambda *a_, **k_: seen.append(k_.get("beat_s")) or []), \
            mock.patch.object(P, "repeat_twins", lambda *a_, **k_: {}):
        fv = types.SimpleNamespace(voice=types.SimpleNamespace(holds=[], runs=[], a=types.SimpleNamespace(onsets=np.zeros(0))),
                                   lyrics=[], words=[], duration=20.0, hook_words=set())
        try:
            P.mark_voice_runs([{"t": 1.0, "pos": 2.0}], fv, "Expert", 0.231, 0, None, 0.5)
        except TypeError:
            pass
    if seen != [0.5]:
        fails.append(f"ending beat: mark_voice_runs hands the line endings the beat {seen}, not [0.5]")
    a, beats, bpm, stats = _placement_r1_track()
    real, given = P.mark_voice_runs, []

    def spy(*args, **kw):
        given.append(args[6] if len(args) > 6 else kw.get("beat_s"))
        return real(*args, **kw)
    _placement_r1_build(a, beats, bpm, stats, "Hard", mark_voice_runs=spy)
    if given != [0.5]:
        fails.append(f"ending beat: build_level measures the sung endings on the beat {given}, not the level's [0.5]")
    print("ending beat: a sung ending's beat is the level's" if not fails else "ending beat: FAILED")
    return fails


def placement_r1_on_the_music_checks() -> list[str]:
    """on_the_music snaps onto the beat only the hook words' landings it is given (tails: the level's own):
    one called with none, as a One Saber level calls it, does not take another level's from the song's audio
    (until 1.9.1 it read the landings the last two-hand level built had left there). The made-up drum track,
    a block at 1.3 s, before the drums start."""
    import placement as P
    from bsmap import Note
    fails = []
    a, beats, bpm, stats = _placement_r1_track()

    def one(t):
        return [Note(t * bpm / 60.0, 1, 0, 0, 1, 0, t)]
    plain = one(1.3)
    P.on_the_music(plain, a, beats, bpm)
    a.hook_ends = {0.5: 1.3}                                # (another level's hook word landing there)
    stale = one(1.3)
    P.on_the_music(stale, a, beats, bpm)
    landing = one(1.3)
    try:
        P.on_the_music(landing, a, beats, bpm, [1.3])
    except TypeError:
        landing = []
    shown = lambda ns: [round(n.t, 3) for n in ns]          # noqa: E731
    if shown(stale) != shown(plain) or not landing or abs(landing[0].t - 1.3) > 0.26:
        fails.append(f"on the music: a block off the music at 1.3 s comes out at {shown(stale)} with another level's "
                     f"landing on the song's audio, at {shown(plain)} without; as a landing at {shown(landing)}")
    print("on the music: only the level's own landings snap onto the beat" if not fails else "on the music: FAILED")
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
    # bar 3 plays bar 1 again, whose down cuts at the side a sixteenth before its end (red x2, blue x3, the
    # bottom row) would come right before bar 4's pose of up cuts (red x2 top, blue x3 middle): blue's down
    # cut entered through its own next block, and no turn or move clears it (turned left it swings into red,
    # moved anywhere the hands cross or clash): the bar stays as it was; with no entry window it is copied
    from bsmap import blocked_entry
    for win, want_done in ((0.127, 0), (None, 1)):
        spec = [(2.0, 0, 1, 0, 0), (2.0, 1, 2, 0, 0), (3.875, 0, 2, 0, 1), (3.875, 1, 3, 0, 1),
                (4.0, 0, 1, 0, 0), (4.0, 1, 2, 0, 0), (5.0, 0, 1, 0, 1), (5.0, 1, 2, 0, 1),
                (6.0, 0, 1, 0, 0), (6.0, 1, 2, 0, 0), (7.5, 0, 1, 0, 1), (7.5, 1, 2, 0, 1),
                (8.0, 0, 2, 2, 5), (8.0, 1, 3, 1, 5), (8.5, 0, 1, 0, 1), (8.5, 1, 2, 0, 1)]
        ns = [Note(t * 2.0, x, y, c, d, 0, t) for t, c, x, y, d in spec]
        done = choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.05,
                                  random.Random(1), 120.0, {3: {0.0: 6.0, 3.75: 7.875}}, rest_s=1.2, entry_win=win)
        stuck = blocked_entry(ns, 0.127)
        if done != want_done or (win is not None and stuck):
            fails.append(f"replay poses: a bar played again left a block in another's swing that nothing clears "
                         f"(entry window {win}: {done} bars, {len(stuck)} blocked)")
    print("replay poses: the flow mended after a bar played again without cutting a pose opposite ways"
          if not fails else "replay poses: FAILED")
    return fails


def flow_dot_reset_checks() -> list[str]:
    """The hand flow as check.py counts it: a dot is a swing, the one the flow needs (mend_flow
    leaves down, dot, down as it is, and turns down, dot, up); a pose the hands cut together on a
    hook (a keep) is never torn, the hand's swing before it goes instead (mend_flow, and the blocks
    after a bar played again, replay_bars); a hook's or a shout's down cut is never turned up by a run
    of turns: the run's first swing goes instead, or the hand's swing before the hook where the hook
    starts the run (mend_flow, and the blocks after a bar played again; where neither may go, the bar played
    again stays as it was); a level whose resets break the flow too often has some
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
    # the same, but neither the run's first swing (8.0) nor the copy's last block before it (7.0) may go (each
    # starts a chain): the copy is undone, the shout keeps its down double
    ns = [cube(t, c, d) for t, c, d in spec]
    done = choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.2,
                              random.Random(1), 120.0, {3: {2.0: 7.0}}, keep_times=(9.0,), rest_s=1.2,
                              spans=[{"kind": "chain", "t0": 7.0, "t1": 7.4}, {"kind": "chain", "t0": 8.0, "t1": 8.4}])
    after = shown([n for n in ns if n.t > 5.9])
    if done != 0 or after != "6.0rd 6.0bd 6.5ru 6.5bu 8.0rd 8.0bd 8.5ru 8.5bu 9.0rd 9.0bd":
        fails.append(f"flow: a bar played again turned a shout up where no block could go ({done} bars): {after}")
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
    # a dot after a rest is hit either way (the hand comes in fresh): down, a rest, a dot, up flows (check.py
    # counts no break, mend_flow turns nothing); without the rest, down, dot, up is a break and turns
    for spec, breaks, want in (([(0.0, 1), (3.0, 8), (3.5, 0)], 0, "0.0rd 3.0ro 3.5ru"),
                               ([(0.0, 1), (0.5, 8), (1.0, 0)], 1, "0.0rd 0.5ro 1.0rd")):
        ns = [cube(t, 0, d) for t, d in spec]
        got = parity_breaks(swings(ns))
        choreo.mend_flow(ns, 0.9)
        if got != breaks or shown(ns) != want:
            fails.append(f"flow: a dot {'after a rest' if breaks == 0 else 'right after a cut'}: {got} breaks (want "
                         f"{breaks}), mended to {shown(ns)} (want {want})")
    errs = FG.check_moves({"figures": {"dot_then_up": {"poses": ["....|....|.d..", "....|....|.o..", "....|....|.u.."]},
                                       "dot_then_down": {"poses": ["....|....|.d..", "....|....|.o..", "....|....|.d.."]}},
                           "sections": [{"from": "0:00", "to": "0:30", "figures": ["dot_then_up", "dot_then_down"]}]})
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
    # a hit that sounds like the hook ("dena") inside a line of two words without it ("Mira sena": a rhyme)
    # is not the hook; inside the hook's own line, a line of one word (a shout) or no line at all it may be
    lyr = [(10.0, "Mira sena", 13.0), (13.0, "Tolu dena kova", 16.0), (16.0, "Hoka", 17.0)]
    for t, want in ((12.4, True), (14.2, False), (16.3, False), (20.0, False)):
        if P._in_other_line(t, lyr, {"dena"}) != want:
            fails.append(f"hook words: a hit sounding like the hook at {t} s is {'not ' if want else ''}taken for "
                         f"another word sung there (lines {lyr})")
    print("hook words: an instrument's run before the word and silence after the hit carry no hook arc; the arc is sung; "
          "a rhyme in a line of two words is no hook" if not fails else "hook words: FAILED")
    return fails


def hook_beat_checks() -> list[str]:
    """Where the hook's sound cannot be told from the beat (a loop that repeats unchanged, a song built
    with no voice separated: every hit sounds like the hook), each line that sings the hook word gets
    one hook, the hit nearest its time that sounds most sung (placement.hook_moments); until 1.9.0
    every strong hit within a second of the line was a hook, one word two to four powerful doubles."""
    import placement as P
    fails = []
    moms = [{"t": i * 0.5, "pos": float(i), "sub": 1.0, "low": 1.0, "sing": 0.0} for i in range(140)]
    real = P.A.sound_similarity
    try:
        P.A.sound_similarity = lambda a, t_ref, times, length=0.4: np.ones(len(times))
        got = [m["t"] for m in P.hook_moments(moms, None, [12.3, 28.3, 44.3])]
        moms[24]["sing"] = 0.5                              # (a sung note starting on the beat before the line's time)
        sung = [m["t"] for m in P.hook_moments(moms, None, [12.3, 28.3, 44.3])]
    finally:
        P.A.sound_similarity = real
    if got != [12.5, 28.5, 44.5]:
        fails.append(f"hook beat: the hook sounding like every beat not one hit a line, the nearest: {got}")
    if sung != [12.0, 28.5, 44.5]:
        fails.append(f"hook beat: a line's hook not on its sung note when the sound cannot tell: {sung}")
    print("hook beat: one hook a line where every beat sounds like it" if not fails else "hook beat: FAILED")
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
    # two hands crossing exactly the window apart (half a beat at 150 BPM, 43.5 s and 43.7 s: 0.20000000000000284 s
    # in floats, 0.19999 s as the file's rounded beats read them) are no quick crossover either way (until 1.9.0 the
    # build let them cross, and check.py found them crossing); 0.19 s apart is one
    edge = [Note(2.0, 1, 0, 1, 5, 0, 43.5), Note(2.0, 2, 0, 0, 3, 0, 43.7)]       # (the right hand in lane 1, then
    edge_r = [Note(2.0, 1, 0, 1, 5, 0, 43.5), Note(2.0, 2, 0, 0, 3, 0, 43.5 + 0.19999)]   # the left in lane 2)
    near_ = [Note(2.0, 1, 0, 1, 5, 0, 43.5), Note(2.0, 2, 0, 0, 3, 0, 43.69)]
    if P.crossovers(edge, P.CROSS_S["Expert"]) or P.crossovers(edge_r, P.CROSS_S["Expert"]) \
            or len(P.crossovers(near_, P.CROSS_S["Expert"])) != 1 \
            or P._crosses(edge_r, edge_r[1], 2, P.CROSS_S["Expert"]) or not P._crosses(near_, near_[1], 2, P.CROSS_S["Expert"]):
        fails.append("quick crossovers: two hands crossing exactly the window apart not judged alike however the floats round")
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


def elements_r1_connector_arc_checks() -> list[str]:
    """Flow arcs over a lead instrument's held note (elements.connector_arcs), on made-up blocks at 120 BPM:
    a block of the other hand in the arc's way steps aside, but never a chain's first block (the chain
    would be left behind: no arc is made then), never onto a spot that crowds an arc made before (it steps
    to another spot), and an arc picked after a block stepped into its way is judged as the blocks stand
    then (until 1.9.1 by how they stood at first: it was made crowded, and taken out again). The same for
    make_arcs' flow arcs after a voice arc's block stepped aside."""
    import random
    import types
    import elements as E
    from bsmap import Note
    fails = []

    def cube(t, x, y, c, d):
        return Note(t * 2.0, x, y, c, d, 0, t)

    class Lead:                                             # (a lead instrument holding its note all through)
        minutes = 1.0

        def on(self, t0, t1):
            return 1.0

        def next_start(self, t):
            return None

    class Song:
        lead, lyrics, voice = Lead(), None, None
    real_fit = E.flow_fit
    E.flow_fit = lambda a, t0, t1: 1.0                      # (the music fits a flow arc everywhere)
    try:
        # the right hand up at (2,0) at 1 s, down at (3,0) at 2 s; a left-hand chain's first block on the
        # arc's curve at 1.5 s
        x, y, head = cube(1.0, 2, 0, 1, 0), cube(2.0, 3, 0, 1, 1), cube(1.5, 2, 1, 0, 1)
        notes = sorted([cube(0.2, 1, 0, 0, 1), x, head, y, cube(3.0, 1, 0, 0, 0), cube(3.4, 2, 0, 1, 0)], key=lambda n: n.t)
        chain = {"b": round(head.b, 4), "x": 2, "y": 1, "c": 0, "d": 1, "tb": round(head.b + E.CHAIN_SPAN_BEATS, 4),
                 "tx": 2, "ty": 0, "sc": 4, "s": 1.0}
        try:
            new = E.connector_arcs(notes, [], Song(), 120.0, "Expert", random.Random(1), {"arcs": 1.0}, [chain])
        except TypeError:
            new = None
            fails.append("connector arcs: connector_arcs is not given the chains")
        if new is not None and ((head.x, head.y) != (2, 1) or any(abs(s["b"] - chain["b"]) < 1e-3 or abs(s["tb"] - chain["b"]) < 1e-3
                                                                 for s in new if s["c"] == chain["c"])):
            fails.append(f"connector arcs: a chain's first block stepped out of an arc's way ({head.x}, {head.y}), "
                         f"or an arc on it: {[(s['b'], s['tb']) for s in new]}")
        # a left-hand arc made before lands at (0,1) at 1.4 s, cut left; the left block in the new arc's way
        # (1.5 s) stepping a lane out would crowd where that arc lands: it steps elsewhere
        h0, t0_, x, y, blk = cube(0.6, 0, 0, 0, 0), cube(1.4, 0, 1, 0, 2), cube(1.0, 2, 0, 1, 0), cube(2.0, 3, 0, 1, 1), \
            cube(1.5, 2, 1, 0, 1)
        notes = sorted([h0, t0_, x, blk, y, cube(3.0, 1, 0, 0, 0), cube(3.4, 2, 0, 1, 0)], key=lambda n: n.t)
        made = {"b": h0.b, "c": 0, "x": 0, "y": 0, "d": 0, "mu": 1, "tb": t0_.b, "tx": 0, "ty": 1, "tc": 2, "tmu": 1, "m": 0}
        new = E.connector_arcs(notes, [made], Song(), 120.0, "Expert", random.Random(1), {"arcs": 1.0})
        if E.crowded_arcs(notes, [made] + new):
            fails.append(f"connector arcs: a block stepped out of a new arc's way crowds an arc made before (now at "
                         f"{blk.x}, {blk.y})")
        # flow arcs on both hands, each two beats long: the left hand's from 1.0 s, drawn before the right hand's
        # from 1.5 s, steps that hand's block at 1.5 s up a row out of its way; the right hand's arc is judged from
        # there (its way is no longer clear: it is not made)
        notes = sorted([cube(t, x, y, c, d) for t, c, x, y, d in
                        ((0.0, 0, 2, 2, 0), (0.5, 1, 0, 2, 1), (1.0, 0, 1, 2, 1), (1.5, 1, 2, 1, 4), (2.0, 0, 3, 2, 4),
                         (2.25, 0, 0, 1, 7), (2.5, 1, 2, 0, 6), (4.0, 0, 1, 0, 8), (4.4, 1, 2, 0, 8))], key=lambda n: n.t)
        new = E.connector_arcs(notes, [], Song(), 120.0, "Expert", random.Random(1), {"arcs": 1.0})
        if E.crowded_arcs(notes, new):
            fails.append(f"connector arcs: an arc made with a block stepped into its way: "
                         f"{[(s['b'], s['c']) for s in E.crowded_arcs(notes, new)]}")
    finally:
        E.flow_fit = real_fit
    # make_arcs: the left hand's sung note (1-2 s) steps the right block at 1.7 s a lane out of its arc's way, onto
    # the way of the right hand's flow arc from there (1.7-2.8 s): that one is judged as the blocks stand then
    # (not made; until 1.9.1 by how they stood at first)
    real = (E.melody_share, E._held, E._melody_held)
    E.melody_share, E._held, E._melody_held = (lambda a: 0.0), (lambda a, t0, t1: 1.0), (lambda a, t0, t1: 0.0)
    try:
        notes = sorted([cube(1.0, 1, 1, 0, 6), cube(2.0, 1, 0, 0, 5), cube(1.7, 1, 0, 1, 4), cube(0.3, 3, 1, 1, 1),
                        cube(2.8, 3, 1, 1, 7), cube(30.0, 0, 0, 0, 8), cube(60.0, 3, 0, 1, 8)], key=lambda n: n.t)
        song = types.SimpleNamespace(voice=None, lyrics=None, sing=None, lead=None)
        arcs = E.make_arcs(notes, song, 120.0, "Expert", random.Random(1), [{"kind": "arc", "c": 0, "t0": 1.0, "t1": 2.0, "n": 1}])
        if E.crowded_arcs(notes, arcs):
            fails.append(f"arcs: a flow arc made with a block stepped into its way for a voice arc: "
                         f"{[(s['b'], s['c']) for s in E.crowded_arcs(notes, arcs)]}")
    finally:
        E.melody_share, E._held, E._melody_held = real
    print("elements r1: flow arcs keep chains whole and arcs clear" if not fails else "elements r1: connector arcs FAILED")
    return fails


def elements_r1_one_saber_arc_checks() -> list[str]:
    """A One Saber level's held sung note keeps its arc where the hits under it go (one_saber.build_one_saber_level,
    made-up hits at 120 BPM, the song's analysis stubbed): its first hit is not left out before a part that comes
    back, nor made a dot, the timing never takes it out (it moves onto a sound at most), and with no hit to land on
    in time (none, or one copied past the music's end) the hits under the note stay (until 1.9.1 they went whatever
    came of the arc, and the level kept a gap with neither blocks nor an arc)."""
    import random
    import types
    from unittest import mock
    import choreo
    import elements as E
    import music_walls as MW
    import one_saber as OS
    import placement as P
    import timing as TM
    fails = []

    def mom(pos):
        return {"t": pos * 0.5, "pos": float(pos)}
    a = types.SimpleNamespace(voice=None, lyrics=None, lead=None, hook_ends=None)
    tg = {"min_hand_gap": 0.2, "sps": 3.0, "njs": 14.0, "reaction_ms": 800}
    beats = [0.5 * i for i in range(40)]

    def plan_head_off(times, music, grid, spb, tails=(), heads=()):
        # (the first hit, 3.0 s, is off time: a head moves onto the sound 0.04 s on, any other block there goes)
        moves, drops = {}, set()
        for t in times:
            if abs(t - 3.0) < 1e-6:
                if any(abs(h - t) < 1e-6 for h in heads):
                    moves[round(t, 4)] = 3.04
                else:
                    drops.add(round(t, 4))
        return moves, drops, {}
    real_flow = OS.flow_cube

    def dot_head(st, d_last, p, lane, m, *args, **kw):
        x, y, d = real_flow(st, d_last, p, lane, m, *args, **kw)
        return (x, y, 8) if abs(m["t"] - 3.0) < 1e-6 else (x, y, d)
    every = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
    # (positions in beats; the held note sung from beat 6, 3.0 s, to 4.0 s, its hit on beat 7 under it; extra: hits a
    # bar played again adds after the music's end, `stop`)
    cases = (("its first hit before a part that comes back", every, {2: (0,)}, None, None, (), None, "Hard"),
             ("its first hit off time", every, {}, plan_head_off, None, (), None, "Hard"),
             ("no hit to land on in time", (0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14), {}, None, None, (), None, "Hard"),
             ("its landing hit copied past the music's end", (0, 1, 2, 3, 4, 5, 6, 7), {}, None, 3.9, (8,), None, "Hard"),
             ("its first hit a dot", every, {}, None, None, (), dot_head, "Normal"))
    for what, pos, twins, plan, stop, extra, flow, diff in cases:
        moms = [mom(p) for p in pos]
        with mock.patch.object(P, "candidate_moments", lambda *a_, **k_: [dict(m) for m in moms]), \
                mock.patch.object(P, "mark_lyric_lines", lambda *a_, **k_: None), \
                mock.patch.object(P, "mark_voice_runs", lambda *a_, **k_: None), \
                mock.patch.object(P, "mark_voice_holds", lambda *a_, **k_: None), \
                mock.patch.object(P, "audible_end", lambda *a_, **k_: None), \
                mock.patch.object(P, "mark_final_hit", lambda *a_, **k_: None), \
                mock.patch.object(P, "music_stop", lambda *a_, stop=stop, **k_: stop), \
                mock.patch.object(MW, "beatless_spans", lambda *a_, **k_: []), \
                mock.patch.object(choreo, "song_twins", lambda *a_, twins=twins, **k_: dict(twins)), \
                mock.patch.object(P, "pick_rhythm", lambda moms_, *a_, **k_: list(moms_)), \
                mock.patch.object(P, "repeat_rhythm", lambda picked, *a_, extra=extra, **k_: picked + [mom(p) for p in extra]), \
                mock.patch.object(P, "voice_spans", lambda *a_, **k_: [{"kind": "arc", "t0": 3.0, "t1": 4.0, "n": 1}]), \
                mock.patch.object(TM, "for_build", lambda *a_, **k_: (None, None)), \
                mock.patch.object(TM, "plan_fixes", plan or (lambda *a_, **k_: ({}, set(), {}))), \
                mock.patch.object(OS, "flow_cube", flow or real_flow), \
                mock.patch.object(E, "melody_share", lambda *a_: 0.0), \
                mock.patch.object(E, "_held", lambda *a_: 0.0), mock.patch.object(E, "_melody_held", lambda *a_: 0.0):
            lvl = OS.build_one_saber_level(a, beats, {}, diff, random.Random(3), 120.0, tg, 0)
            arcs = E.make_arcs(lvl.notes, a, 120.0, diff, random.Random(1), lvl.vocal_spans)
        under = [n for n in lvl.notes if 3.1 < n.t < 3.9]
        if len(arcs) < len(lvl.vocal_spans) or (not arcs and not under):
            fails.append(f"One Saber: a held note's arc lost ({what}): {len(lvl.vocal_spans)} spans, {len(arcs)} arcs, "
                         f"blocks at {[round(n.t, 2) for n in lvl.notes if 2.4 < n.t < 4.6]}")
    print("elements r1: One Saber held notes keep their arcs or their hits" if not fails else "elements r1: One Saber arcs FAILED")
    return fails


def elements_r1_one_saber_tails_checks() -> list[str]:
    """A One Saber level's timing keeps blocks on the beat only where its own held notes' arcs land
    (one_saber.build_one_saber_level, made-up hits at 120 BPM, the song's analysis stubbed): not where the last
    two-hand level built had its hook words' arcs land, left on the song's audio (until 1.9.1 it took those,
    a.hook_ends)."""
    import random
    import types
    from unittest import mock
    import choreo
    import elements as E
    import music_walls as MW
    import one_saber as OS
    import placement as P
    import timing as TM
    fails = []
    a = types.SimpleNamespace(voice=None, lyrics=None, lead=None, hook_ends={0.8: 1.3})     # (another level's)
    tg = {"min_hand_gap": 0.2, "sps": 3.0, "njs": 14.0, "reaction_ms": 800}
    moms = [{"t": p * 0.5, "pos": float(p)} for p in range(12)]
    seen = []

    def plan(times, music, grid, spb, tails=(), heads=()):
        seen.extend(tails)
        return {}, set(), {}
    with mock.patch.object(P, "candidate_moments", lambda *a_, **k_: [dict(m) for m in moms]), \
            mock.patch.object(P, "mark_lyric_lines", lambda *a_, **k_: None), \
            mock.patch.object(P, "mark_voice_runs", lambda *a_, **k_: None), \
            mock.patch.object(P, "mark_voice_holds", lambda *a_, **k_: None), \
            mock.patch.object(P, "audible_end", lambda *a_, **k_: None), \
            mock.patch.object(P, "mark_final_hit", lambda *a_, **k_: None), \
            mock.patch.object(P, "music_stop", lambda *a_, **k_: None), \
            mock.patch.object(MW, "beatless_spans", lambda *a_, **k_: []), \
            mock.patch.object(choreo, "song_twins", lambda *a_, **k_: {}), \
            mock.patch.object(P, "pick_rhythm", lambda moms_, *a_, **k_: list(moms_)), \
            mock.patch.object(P, "repeat_rhythm", lambda picked, *a_, **k_: picked), \
            mock.patch.object(P, "voice_spans", lambda *a_, **k_: []), \
            mock.patch.object(TM, "for_build", lambda *a_, **k_: (None, None)), \
            mock.patch.object(TM, "plan_fixes", plan), \
            mock.patch.object(E, "melody_share", lambda *a_: 0.0):
        OS.build_one_saber_level(a, [0.5 * i for i in range(40)], {}, "Hard", random.Random(3), 120.0, tg, 0)
    if any(abs(t - 1.3) < 1e-6 for t in seen):
        fails.append(f"One Saber: the timing kept blocks on the beat where another level's hook words land ({seen})")
    print("elements r1: One Saber keeps only its own arcs' landings on the beat" if not fails
          else "elements r1: One Saber landings FAILED")
    return fails


def elements_r1_dot_rest_checks() -> list[str]:
    """A dot a hand comes in on 1.0-1.7 s after its last cut (under 2 s: check.py takes it as the swing the
    flow needs) is not a fresh start: choreo.mend_flow turns the cut after it so it swings the other way
    from the dot (until 1.9.1 a rest of the difficulty's reset time made the dot fresh, and the break
    stayed: limit_resets could not turn it back either)."""
    import choreo
    import placement as PL
    from bsmap import Note
    from metrics import parity_breaks, swings
    fails = []
    for diff in ("Normal", "Hard", "Expert"):
        rest = PL.RESET_S[diff]
        gap = rest + 0.1
        notes = [Note(0.0, 2, 0, 1, 1, 0, 0.0), Note(gap * 2, 2, 0, 1, 8, 0, gap), Note((gap + 0.4) * 2, 2, 0, 1, 0, 0, gap + 0.4)]
        choreo.mend_flow(notes, rest, (), min(rest, PL.MUST_RESET_S))
        choreo.limit_resets(notes, rest, 0.0)
        if parity_breaks(swings(notes)):
            fails.append(f"flow: {diff} left the cut after a dot {gap:.1f} s after the hand's down cut on the dot's swing "
                         f"({[n.d for n in notes]})")
    print("elements r1: a dot under 2 s after a cut is a swing of the flow" if not fails else "elements r1: dot rest FAILED")
    return fails


def elements_r1_hand_lead_checks() -> list[str]:
    """Multi-note hits stay even between the hands (multihits.add_multi_hits): with every loud hit on the
    right hand's moments, the right hand takes HAND_LEAD of them and no more (until 1.9.1 the hits that
    waited were all tried again with no lead kept, and the right hand took every one)."""
    import numpy as np
    import multihits as MH
    from bsmap import Note
    fails = []

    class Song:
        def strength(self, t):
            return 1.0 if abs(t - round(t)) < 0.01 else 0.4

        def percentile(self, t):
            return 0.95 if abs(t - round(t)) < 0.01 else 0.5

        def loudness(self, t0, t1):
            return 1.0

    class Lv:
        difficulty, characteristic, njs = "Expert", "Standard", 16.0
    lv = Lv()
    lv.notes = [Note(k, 2 if k % 2 == 0 else 1, 0, 1 if k % 2 == 0 else 0, 1 if k % 4 in (0, 1) else 0, 0, k * 0.5)
                for k in range(120)]
    MH.add_multi_hits(lv, Song(), np.arange(0.0, 61.0, 0.5), 120.0, [], [])
    per = {}
    for n in lv.notes:
        per.setdefault((round(n.t, 3), n.c), []).append(n)
    by_hand = [sum(1 for (t, c), g in per.items() if c == h and len(g) > 1) for h in (0, 1)]
    if abs(by_hand[1] - by_hand[0]) > MH.HAND_LEAD:
        fails.append(f"multi-note hits: one hand {abs(by_hand[1] - by_hand[0])} ahead of the other (left, right: {by_hand})")
    print("elements r1: multi-note hits kept even between the hands" if not fails else "elements r1: hand lead FAILED")
    return fails


def elements_r1_tempo_map_checks() -> list[str]:
    """voice_arcs on a level with a tempo map (made up: 120 BPM, 10% faster from 100 s): try_span sees the
    preview marks its new arc brings (a bomb on its path; local_marks picks the arcs by the level's own
    beats: until 1.9.1 by their beat times the seconds per beat around the arc, and the new arc was not
    among them), and complete() counts the blocks out of time with the seconds per beat check.py uses (the
    audit's spb; until 1.9.1 the tempo at beat 0)."""
    import numpy as np
    import types
    from unittest import mock
    import timing as TM
    import voice_arcs as VA
    from bsmap import Bomb, Level, Note
    from preview import find_problems
    fails = []

    def beat_of(t):
        return 2.0 * t if t <= 100.0 else 200.0 + 2.2 * (t - 100.0)

    def sec_of(b):
        return b / 2.0 if b <= 200.0 else 100.0 + (b - 200.0) / 2.2

    def cube(t, x, y, c, d):
        return Note(round(beat_of(t), 4), x, y, c, d, 0, t)
    music = types.SimpleNamespace(onsets=np.array([181.0, 181.6]), voice_onsets=np.zeros(0))
    grid = types.SimpleNamespace(trusted=False)
    # the right hand's down cut at 180.0 s where a held note starts (180.0-181.6); a bomb low in the right
    # lanes 0.8 s on, where an arc from that cut runs (any landing on the right)
    notes = [cube(t, 1 if c == 0 else 2, 0, c, d) for t, c, d in ((179.0, 0, 1), (179.5, 1, 0), (180.0, 1, 1),
                                                                  (180.5, 0, 0), (183.0, 0, 1), (183.5, 1, 0))]
    bombs = [Bomb(round(beat_of(180.8), 4), x, 0, 180.8) for x in (2, 3)]
    lv = Level("Hard", "Standard", "HardStandard.dat", "3.3.0", 14.0, 0.0, notes, bombs, [])
    arcs: list = []
    e = VA.try_span(lv, arcs, [], "held", 180.0, 181.6, music, grid, beat_of, [])
    if e is not None:
        full = Level("Hard", "Standard", "full.generated.dat", "3.3.0", 14.0, 0.0, lv.notes, lv.bombs, [])
        full.raw = {"version": "3.3.0", "sliders": arcs}
        marks = [p for p in find_problems(full) if p["kind"] == "arcbomb"]
        if marks:
            fails.append(f"voice arcs: on a level with a tempo map an arc was made with a bomb on its path "
                         f"({e['head']}-{e['land']} s)")
    seen = []
    ctx = types.SimpleNamespace(voice=None, spb=0.5)
    with mock.patch.object(TM, "off_time", lambda times, music_, grid_, spb, tails=(): seen.append(spb) or []), \
            mock.patch.object(VA, "level_audit", lambda *a_, **k_: {}):
        VA.complete(lv, arcs, [], ctx, music, grid, beat_of, lambda b: b * 0.6 if b <= 8 else 4.8 + (b - 8) * 0.5)
    if not seen or any(abs(s - 0.5) > 1e-9 for s in seen):
        fails.append(f"voice arcs: blocks out of time counted with {seen} s per beat, not check.py's 0.5")
    print("elements r1: voice arcs judged by the level's own beats" if not fails else "elements r1: tempo map FAILED")
    return fails


def elements_r1_arc_landing_checks() -> list[str]:
    """A bar played again keeps a voice arc as make_arcs will take it (choreo, made up at 120 BPM):
    arc_lands asks when the next syllable comes (a span's "next") and a time to land by, arc_way_clear
    whether a block is in the arc's way, and replay_bars takes no copy that puts the other hand's block on
    the curve of an arc whose way is clear, nor one that brings its landing past where the next syllable
    can come (until 1.9.1 neither was asked: the copy kept a span whose arc make_arcs then refused)."""
    import random
    import choreo
    from bsmap import Note
    fails = []
    sp = {"kind": "arc", "t0": 10.0, "t1": 11.0, "next": 11.05}
    blk = [(10.0, 0, 1, 0, 1), (11.3, 0, 1, 0, 0)]
    if choreo.arc_lands(sp, 0, blk):
        fails.append("voice arcs kept: arc_lands took an arc landing 0.25 s after the next syllable")
    try:
        if choreo.arc_lands({"kind": "arc", "t0": 10.0, "t1": 11.0}, 0, blk, 11.2):
            fails.append("voice arcs kept: arc_lands took an arc landing after the time it must land by")
    except TypeError:
        fails.append("voice arcs kept: arc_lands is given no time to land by")
    way = getattr(choreo, "arc_way_clear", None)
    s1 = {"kind": "arc", "t0": 6.0, "t1": 7.0, "c": 1}
    head, land = (6.0, 1, 2, 0, 0), (7.0, 1, 3, 0, 1)
    if way is None or not way(s1, 1, [head, (6.5, 0, 0, 0, 1), land]) or way(s1, 1, [head, (6.5, 0, 2, 1, 1), land]):
        fails.append("voice arcs kept: no arc_way_clear, or it does not tell a block in an arc's way")

    def cube(t, x, y, c, d):
        return Note(t * 2.0, x, y, c, d, 0, t)
    # bar 3 (6-8 s) plays bar 1 (2-4 s) again; the right hand follows a held note 6.0-7.0 s from its up cut
    # (2,0) to its down cut (3,0); bar 1's left block at 2.5 s is at (2,1), on that arc's curve 0.5 s in
    for blocker, want in (((2, 1), 0), ((0, 0), 1)):
        spec = [(2.0, 2, 0, 1, 0), (2.5, blocker[0], blocker[1], 0, 1), (3.0, 3, 0, 1, 1), (3.5, 0, 0, 0, 0),
                (6.0, 2, 0, 1, 0), (6.5, 0, 0, 0, 1), (7.0, 3, 0, 1, 1), (7.5, 0, 0, 0, 0),
                (8.5, 2, 0, 1, 0), (9.0, 1, 0, 0, 1)]
        ns = [cube(*s) for s in spec]
        span = {"kind": "arc", "t0": 6.0, "t1": 7.0, "c": 1, "n": 1}
        done = choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.2,
                                  random.Random(1), 120.0, {}, rest_s=1.2, spans=[span])
        if done != want:
            fails.append(f"voice arcs kept: a bar played again with the left hand's block at {blocker} ({done} bars, "
                         f"want {want}): {[(n.t, n.c, n.x, n.y) for n in ns if 6.0 <= n.t <= 7.0]}")
    # the held note's arc lands at 7.0 s now; in bar 1 the left hand plays that beat and the right hand lands a
    # beat later (3.5 s): the copy would land it at 7.5 s, inside the held note's landing window but past where
    # its next syllable can come (7.0 - 0.05 + 0.15 s), so it is not taken; bar 1 with the right hand on that
    # beat is
    for land_hand, want in ((0, 0), (1, 1)):
        spec = [(2.0, 2, 0, 1, 0), (2.5, 0, 0, 0, 1), (3.0, 3 if land_hand else 1, 0, land_hand, 1 if land_hand else 0),
                (3.5, 1 if land_hand else 3, 0, 1 - land_hand, 0 if land_hand else 1),
                (6.0, 2, 0, 1, 0), (6.5, 0, 0, 0, 1), (7.0, 3, 0, 1, 1), (7.5, 0, 0, 0, 0),
                (8.5, 2, 0, 1, 0), (9.0, 1, 0, 0, 1)]
        ns = [cube(*s) for s in spec]
        span = {"kind": "arc", "t0": 6.0, "t1": 7.0, "c": 1, "n": 1}
        done = choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.2,
                                  random.Random(1), 120.0, {}, rest_s=1.2, spans=[span])
        if done != want:
            fails.append(f"voice arcs kept: a bar played again landing a held note's arc at "
                         f"{7.0 if land_hand else 7.5} s ({done} bars, want {want}): "
                         f"{[(n.t, n.c) for n in ns if 6.0 <= n.t <= 8.0]}")
    print("elements r1: bars played again keep voice arcs as make_arcs takes them" if not fails
          else "elements r1: arc landing FAILED")
    return fails


def elements_r1_wall_lane_checks() -> list[str]:
    """Walls keep off every lane an arc's curve passes through (elements.make_walls, music_walls): a curve
    swinging out past the grid's right edge (clipped at 3.5) is in lane 3, a point between two lanes is in
    both (until 1.9.1 rounded half to even: 3.5 went to a lane 4 off the grid and 2.5 to lane 2 alone, and
    a lane-3 accent wall stood over the arc)."""
    import random
    import elements as E
    import music_walls as MW
    from bsmap import Note, wall_covers
    fails = []
    # the right hand cuts right at (3,0) and lands down at (3,0) a second later: the curve leaves the grid
    arc = {"b": 20.0, "c": 1, "x": 3, "y": 0, "d": 3, "mu": 1, "tb": 22.0, "tx": 3, "ty": 0, "tc": 1, "tmu": 1, "m": 0}
    edge = [(t, x, y) for t, x, y in E.arc_path(arc, 120.0) if x >= 3.4]
    pts = MW._points([], [], [arc], [], 120.0)
    lanes = {x for _, x, _ in pts}
    if not edge or not lanes <= {0, 1, 2, 3} or not all(any(abs(t - t_) < 1e-9 and x_ == 3 for t_, x_, _ in pts) for t, _, _ in edge):
        fails.append(f"walls: the arc's curve past the right edge is not in lane 3 (lanes {sorted(lanes)})")

    # the right hand's arc from (3,0) cut right to (3,0) cut left 4 s later runs at the grid's right edge (3.5) from
    # 8.75 to 11.25 s, its blocks out of a wall's reach at 9.5 s; the left hand plays in lane 0 then: an accent
    # wall on the hit at 9.5 s has neither side free
    arc = {"b": 16.0, "c": 1, "x": 3, "y": 0, "d": 3, "mu": 1, "tb": 24.0, "tx": 3, "ty": 0, "tc": 2, "tmu": 1, "m": 0}

    class Loud:
        def percentile(self, t):
            return 1.0 if abs(t - 9.5) < 0.01 else 0.2
    notes = [Note(t * 2.0, 0, 0, 0, 1 if k % 2 == 0 else 0, 0, t)
             for k, t in enumerate((1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.25, 9.75, 10.25, 10.75, 13.0, 14.0, 15.0, 16.0))]
    notes += [Note(16.0, 3, 0, 1, 3, 0, 8.0), Note(24.0, 3, 0, 1, 2, 0, 12.0)]
    notes.sort(key=lambda n: n.t)
    walls = E.make_walls(notes, [], Loud(), 120.0, "Expert", 60.0, random.Random(1), [arc], {"walls": 1.0}, None)
    over = [w for w in walls if w.t <= 12.0 and w.t_end >= 8.0 and wall_covers(w, 3, 0)]
    if over:
        fails.append(f"walls: an accent wall in lane 3 over an arc swinging out past it ({[(round(w.t, 2), w.x) for w in over]})")
    print("elements r1: walls keep off an arc's lanes at the grid's edge" if not fails else "elements r1: wall lanes FAILED")
    return fails


def elements_r1_arc_moment_checks() -> list[str]:
    """A block or bomb is in an arc's way only where the arc is as it comes (elements.on_arc_path, used by
    the build, check.py, the preview and fix_cubes): next to the curve's far end while the arc has only
    just started it is not (until 1.9.1 any point of the curve counted while the arc ran), next to where
    the arc is then it is."""
    import elements as E
    from bsmap import Note
    fails = []
    # a right-hand arc from (1,0) cut up at 10 s to (3,2) at 14 s (beats at 60 BPM: seconds)
    path = [E.arc_path({"b": 10.0, "c": 1, "x": 1, "y": 0, "d": 0, "tb": 14.0, "tx": 3, "ty": 2, "tc": 0}, 60.0)]
    if E.on_arc_path(path, 10.5, 3, 2, near=0.9, pad_s=0.1):
        fails.append("arcs: a block by the arc's far end counted in its way while the arc had just begun")
    if not E.on_arc_path(path, 10.5, 1, 1, near=0.9, pad_s=0.1) or not E.on_arc_path(path, 13.9, 3, 2, near=0.9, pad_s=0.1):
        fails.append("arcs: a block where the arc is as it comes not counted in its way")
    # so a left-hand block in the top right corner 0.4 s into the arc is no block in its way
    head, tail = Note(10.0, 1, 0, 1, 0, 0, 10.0), Note(14.0, 3, 2, 1, 0, 0, 14.0)
    if not E.arc_path_clear(head, tail, [head, Note(10.4, 3, 2, 0, 1, 0, 10.4), tail]):
        fails.append("arcs: arc_path_clear took a block by the curve's far end as in the way at the arc's start")
    print("elements r1: a block is in an arc's way where the arc is as it comes" if not fails else "elements r1: arc moment FAILED")
    return fails


def elements_r1_chain_arc_checks() -> list[str]:
    """Chains and arcs keep out of each other's way (made up, 120 BPM, Expert): make_chains makes no chain whose
    slices lie on the curve of the other hand's arc as it runs there, and voice_arcs.try_span makes no arc over
    the other hand's chain as it is cut (until 1.9.1 neither was asked)."""
    import random
    import types
    import numpy as np
    import elements as E
    import voice_arcs as VA
    from bsmap import Level, Note
    fails = []

    def cube(t, x, y, c, d):
        return Note(t * 2.0, x, y, c, d, 0, t)
    # the right hand's arc from its up cut at (2,0) at 1.0 s to its down cut at (3,0) at 2.0 s (it runs high
    # through lanes 2-3 at 1.5 s); a drum roll at 1.5 s on the left hand's right cut at (1,1)
    arc = {"b": 2.0, "c": 1, "x": 2, "y": 0, "d": 0, "mu": 1, "tb": 4.0, "tx": 3, "ty": 0, "tc": 1, "tmu": 1, "m": 0}
    notes = [cube(0.5, 1, 0, 0, 1), cube(1.0, 2, 0, 1, 0), cube(1.5, 1, 1, 0, 3), cube(2.0, 3, 0, 1, 1),
             cube(3.0, 1, 0, 0, 0), cube(3.5, 2, 0, 1, 0)]
    real = E.find_rolls, E._bass_hit, E._flourish
    E.find_rolls, E._bass_hit, E._flourish = (lambda a_: [(1.5, 1.7, 4)]), (lambda a_, t: 0.0), (lambda a_, t: 0)
    try:
        chains = E.make_chains(notes, None, 120.0, "Expert", random.Random(1), arc_ends={(2.0, 1), (4.0, 1)}, arcs=[arc])
    except TypeError:
        chains = None
        fails.append("chains: make_chains is not given the arcs")
    finally:
        E.find_rolls, E._bass_hit, E._flourish = real
    if chains:
        fails.append(f"chains: a chain made with its slices on the other hand's arc ({chains})")
    # the left hand's chain there (head (1,1), slices to (3,1)); a held note 1.0-2.0 s on the right hand's up cut:
    # every arc from it runs over the chain's slices as they are cut
    chain = {"b": 3.0, "x": 1, "y": 1, "c": 0, "d": 3, "tb": round(3.0 + E.CHAIN_SPAN_BEATS, 4), "tx": 3, "ty": 1,
             "sc": 5, "s": 1.0}
    lv = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16.0, 0.0,
               [cube(0.5, 1, 0, 0, 1), cube(1.0, 2, 0, 1, 0), cube(1.5, 1, 1, 0, 3), cube(3.0, 1, 0, 0, 0),
                cube(3.5, 2, 0, 1, 1)], [], [])
    music = types.SimpleNamespace(onsets=np.array([2.0]), voice_onsets=np.zeros(0))
    arcs: list = []
    e = VA.try_span(lv, arcs, [chain], "held", 1.0, 2.0, music, types.SimpleNamespace(trusted=False),
                    lambda t: 2.0 * t, [])
    if e is not None:
        over = [p for s in arcs for p in E.arc_path(s, 120.0) if abs(p[0] - 1.5) <= 0.1
                and any(np.hypot(p[1] - cx, p[2] - 1) < 0.9 for cx in (2, 3))]
        if over:
            fails.append(f"voice arcs: an arc made over the other hand's chain as it is cut ({e['head']}-{e['land']} s)")
    print("elements r1: chains and arcs keep out of each other's way" if not fails else "elements r1: chains and arcs FAILED")
    return fails


def elements_r1_stack_checks() -> list[str]:
    """voice_arcs.try_span and the arcs' clearing never break a stack (made up, 120 BPM): a first block cut with
    another of its hand at one moment is not turned alone (its cut stays), nor is one of a pair of dots turned
    into the arc's cut, and a stack of the other hand in an arc's way does not step aside one block at a time
    (until 1.9.1 each was done, and the stack's other block kept the old cut or spot)."""
    import types
    import numpy as np
    import elements as E
    import voice_arcs as VA
    from bsmap import Level, Note
    fails = []

    def cube(t, x, y, c, d):
        return Note(t * 2.0, x, y, c, d, 0, t)
    music = types.SimpleNamespace(onsets=np.array([41.6, 42.0]), voice_onsets=np.zeros(0))
    grid = types.SimpleNamespace(trusted=False)
    beat_of = lambda t: 2.0 * t  # noqa: E731

    def level(left):
        right = [cube(t, 3, 0, 1, 1 if k % 2 == 0 else 0) for k, t in enumerate((39.5, 41.0, 41.5, 42.5, 43.0))]
        return Level("Hard", "Standard", "HardStandard.dat", "3.3.0", 14.0, 0.0,
                     sorted(right + [cube(*s) for s in left], key=lambda n: n.t), [], [])
    # a held note 40.0-42.0 s on the left hand's stack of down-left cuts; its way blocked unless the first cut turns
    lv = level([(39.0, 0, 0, 0, 0), (40.0, 0, 0, 0, 6), (40.0, 1, 1, 0, 6), (44.0, 0, 0, 0, 0)])
    real = E.arc_path_clear, E._clear_arc_way
    E.arc_path_clear = lambda h, t, ns: h.d != 6 or h.c != 0
    E._clear_arc_way = lambda *a_, **k_: False
    try:
        VA.try_span(lv, [], [], "held", 40.0, 42.0, music, grid, beat_of, [])
    finally:
        E.arc_path_clear, E._clear_arc_way = real
    cuts = {n.d for n in lv.notes if n.c == 0 and abs(n.t - 40.0) < 1e-6}
    if len(cuts) != 1:
        fails.append(f"voice arcs: one block of a stack turned for an arc ({sorted(cuts)})")
    # a sung ending from 40.0 s on the left hand's pair of dots
    lv = level([(39.0, 0, 0, 0, 1), (40.0, 0, 0, 0, 8), (40.0, 1, 0, 0, 8), (44.0, 0, 0, 0, 1)])
    VA.try_span(lv, [], [], "ending", 40.0, 41.6, music, grid, beat_of, [])
    cuts = {n.d for n in lv.notes if n.c == 0 and abs(n.t - 40.0) < 1e-6}
    if len(cuts) != 1:
        fails.append(f"voice arcs: one of a pair of dots turned into an arc's cut ({sorted(cuts)})")
    # the right hand's arc from its up cut at (2,0) at 1.0 s to its down cut at (3,0) at 2.0 s; the left hand's
    # stack at (2,1) and (2,2) at 1.5 s in its way
    head, tail = cube(1.0, 2, 0, 1, 0), cube(2.0, 3, 0, 1, 1)
    s1, s2 = cube(1.5, 2, 1, 0, 0), cube(1.5, 2, 2, 0, 0)
    ns = sorted([cube(0.5, 1, 0, 0, 1), head, s1, s2, tail, cube(3.0, 1, 0, 0, 1)], key=lambda n: n.t)
    E._clear_arc_way(head, tail, ns, set(), 0.3, "Expert")
    if (s1.x - s2.x, s1.y - s2.y) != (0, -1):
        fails.append(f"arcs: a stack stepped out of an arc's way one block at a time (now {(s1.x, s1.y)}, {(s2.x, s2.y)})")
    print("elements r1: stacks stay whole under voice arcs" if not fails else "elements r1: stacks FAILED")
    return fails


def elements_r1_torn_run_checks() -> list[str]:
    """choreo.mend_flow never turns a run it can spare no block of where the turn would have the hands cut
    a two-hand pose opposite ways (the run's first block, the pose's block and the hand's swing before
    it all a hook's): the run stays as it is; and replay_bars undoes a bar played again that would leave
    such a run after it (the blocks each a chain's start) (until 1.9.1 both turned it all the same)."""
    import random
    import choreo
    from bsmap import Note
    fails = []

    def cube(t, c, d, y=0):
        return Note(t * 2.0, 1 if c == 0 else 2, y, c, d, 0, t)
    # red down at 0.0 and down again at 0.5 (a break), blue with it at 0.5 down in the top row (a pose
    # cut together); every one of them a hook's: nothing may go
    ns = [cube(0.0, 0, 1), cube(0.5, 0, 1, 2), cube(0.5, 1, 1, 2), cube(0.0, 1, 0)]
    choreo.mend_flow(ns, 0.9, [0.0, 0.5])
    pose = {n.c: n.d for n in ns if abs(n.t - 0.5) < 1e-6}
    if pose.get(0) != pose.get(1):
        fails.append(f"flow: mend_flow turned one hand of a pose the hands cut together ({pose})")
    # bar 3 plays bar 1 again and leaves red on a down cut (7.0) before bar 4's pose both hands cut down (8.0,
    # top row); the copy's red 7.0 and the pose each start a chain, so no block may go: the copy is undone
    spec = [(2.0, 0, 1), (2.5, 0, 0), (3.0, 0, 1), (2.0, 1, 1), (2.5, 1, 0),
            (6.0, 0, 1), (6.5, 0, 0), (6.0, 1, 1), (6.5, 1, 0), (7.0, 1, 1),
            (8.0, 0, 1), (8.0, 1, 1), (8.5, 0, 0), (8.5, 1, 0), (9.0, 0, 1)]
    ns = [cube(t, c, d, 2 if t == 8.0 else 0) for t, c, d in spec]
    choreo.replay_bars(ns, [0.5 * i for i in range(40)], 0, {3: (1, 0.9)}, ("same",), 0.2, random.Random(1), 120.0,
                       {3: {2.0: 7.0}}, rest_s=1.2, spans=[{"kind": "chain", "t0": 7.0, "t1": 7.4},
                                                           {"kind": "chain", "t0": 8.0, "t1": 8.4}])
    pose = {n.c: n.d for n in ns if abs(n.t - 8.0) < 1e-6}
    if pose.get(0) != pose.get(1):
        fails.append(f"flow: a bar played again turned one hand of a pose the hands cut together ({pose})")
    print("elements r1: no pose cut opposite ways for a run nothing could be spared of" if not fails
          else "elements r1: torn run FAILED")
    return fails


def elements_r1_accent_wall_checks() -> list[str]:
    """Only accent walls (elements.make_walls) give way to the dance's leans (music_walls.body_walls): a
    beatless stretch's pulse walls in the outer lanes, the same shape, stay (until 1.9.1 any wall one lane
    wide on an outer lane counted as an accent and went)."""
    import elements as E
    import music_walls as MW
    from bsmap import Note, Wall
    fails = []
    accent_wall = getattr(E, "AccentWall", None)
    if accent_wall is None:
        fails.append("walls: elements has no AccentWall, the mark body_walls tells an accent wall by")
        accent_wall = Wall                                 # (as make_walls made them until 1.9.1)

    class Loud:
        def percentile(self, t):
            return 0.7
    notes = []
    for i in range(8, 180):
        t = i * 0.5
        if 30.0 <= t < 34.0:
            continue
        notes.append(Note(t * 2, i % 2, 0, i % 2, 1 if i % 4 < 2 else 0, 0, t))
    beats = [0.5 * i for i in range(200)]
    pulse = MW._wall(31.2, 0.5, 120.0, 3, 0, 1, 3)          # (a beatless stretch's pulse wall, lane 3)
    accent = accent_wall(31.2 * 2, 3, 0, 0.5, 1, 5, 31.2, 31.45)
    for wall, kind in ((pulse, "pulse"), (accent, "accent")):
        _, gone, _ = MW.body_walls([(31.0, "left", "b:0")], notes, [], [], [], [wall], Loud(), 120.0, beats, "Normal", 1.0)
        if (kind == "pulse") == bool(gone):
            fails.append(f"walls: a {kind} wall {'gave way' if gone else 'did not give way'} to the dance's lean")
    print("elements r1: only accent walls give way to the dance" if not fails else "elements r1: accent walls FAILED")
    return fails


def elements_r1_hook_down_checks() -> list[str]:
    """choreo.mend_flow never turns the down cut of a hook, a shout or the final hit up, also where it can spare
    neither the run's first block nor the swing before it (both such hits): the final double forced down 0.43 s
    after the finale's down double stays down, and so does a shout's down double 0.6 s after a hook's (a flow
    break is left; until 1.9.1 the run was turned all the same, and both hands came up on the final hit)."""
    import choreo
    import placement as PL
    from bsmap import Note
    fails = []
    for diff in ("Easy", "Hard", "Expert"):
        rest = PL.RESET_S[diff]
        for what, t_a, t_b in (("the final hit after the finale's", 9.5, 9.93), ("a shout after a hook's", 9.5, 10.1)):
            ns = [Note(t * 2.0, 1 if c == 0 else 2, 0, c, d, 0, t) for t, d in ((9.0, 0), (t_a, 1), (t_b, 1)) for c in (0, 1)]
            choreo.mend_flow(ns, rest, [t_a, t_b], min(rest, PL.MUST_RESET_S))
            if any(n.d != 1 for n in ns if n.t >= t_a):
                fails.append(f"flow: {diff} turned up the down double of {what} "
                             f"({[(n.t, n.c, n.d) for n in ns if n.t >= t_a]})")
    print("elements r1: hooks, shouts and the final hit keep their down cuts" if not fails else "elements r1: hook down FAILED")
    return fails


def elements_r1_burst_link_checks() -> list[str]:
    """An arced burst's links (elements.make_arcs, made-up blocks at 120 BPM and a made-up voice stem): none
    where the voice does not sing through, by the audit's rule for every arc (audit.ARC_SUNG), nor one that
    would be left with no link beside it, a stray arc on its own (until 1.9.1 every link was made, one over
    silence where a burst was copied onto a moment the voice does not sing)."""
    import random
    import types
    import numpy as np
    import elements as E
    from bsmap import Note
    fails = []
    real = E.melody_share
    E.melody_share = lambda a: 0.0
    try:
        # the right hand's burst, a block every 0.3 s from 5.0 s cut down and up in turn; the voice is silent
        # for half of one link: the first (the links after it stay), or the second of three (none stays)
        for quiet, last, want in (((5.05, 5.2), 6.2, [(5.3, 5.6), (5.6, 5.9), (5.9, 6.2)]), ((5.3, 5.45), 5.9, []),
                                  (None, 5.9, [(5.0, 5.3), (5.3, 5.6), (5.6, 5.9)])):
            rms = np.ones(1000)                             # (100 frames a second)
            if quiet:
                rms[int(round(quiet[0] * 100)):int(round(quiet[1] * 100))] = 0.0
            voice = types.SimpleNamespace(a=types.SimpleNamespace(rms=rms, frame=lambda t: int(round(t * 100))))
            song = types.SimpleNamespace(voice=voice, lyrics=[(0.0, "zuvo kerat", 9.0)], sing=None, lead=None)
            ts = [round(5.0 + 0.3 * k, 2) for k in range(int(round((last - 5.0) / 0.3)) + 1)]
            notes = [Note(t * 2.0, 2, k % 2, 1, 1 if k % 2 == 0 else 0, 0, t) for k, t in enumerate(ts)]
            notes += [Note(2.0, 1, 0, 0, 1, 0, 1.0), Note(18.0, 1, 0, 0, 0, 0, 9.0)]
            notes.sort(key=lambda n: n.t)
            arcs = E.make_arcs(notes, song, 120.0, "Expert", random.Random(1),
                               [{"kind": "arcrun", "c": 1, "t0": 5.0, "t1": last, "n": len(ts)}])
            got = sorted((round(x["b"] / 2, 2), round(x["tb"] / 2, 2)) for x in arcs if x["c"] == 1)
            if got != want:
                fails.append(f"arcs: a burst's links with the voice quiet at {quiet}: {got}, want {want}")
    finally:
        E.melody_share = real
    print("elements r1: arced bursts link only where the voice sings" if not fails else "elements r1: burst links FAILED")
    return fails


def elements_r1_ending_lead_checks() -> list[str]:
    """voice_arcs starts a sung ending's arc as early before it as the audit takes one (audit.ENDING_OWN_LEAD_S;
    until 1.9.1 from 0.1 s before, and a block 0.12 s before an ending started no arc the audit would have
    counted)."""
    import audit
    import voice_arcs as VA
    fails = []
    if abs(VA.HEAD["ending"][0] - audit.ENDING_OWN_LEAD_S) > 1e-9:
        fails.append(f"voice arcs: a sung ending's arc may start {VA.HEAD['ending'][0]} s before it, the audit takes "
                     f"{audit.ENDING_OWN_LEAD_S} s")
    print("elements r1: sung endings' arcs start where the audit takes them" if not fails else "elements r1: ending lead FAILED")
    return fails


def elements_r1_angle_hit_checks() -> list[str]:
    """A multi-note hit cut at an angle that is none of the game's eight ways (a Mapping Extensions angle,
    1000 + degrees) has the shape "unknown" (multihits.shape), and check.py judges a made-up level with one
    through (until 1.9.1 shape stopped with a KeyError, and check.py with it)."""
    import copy
    import check
    import multihits as MH
    from bsmap import Level, Note, Song
    fails = []
    notes = [Note(t * 2.0, 1 if i % 2 == 0 else 2, 0, i % 2, 1 if i % 4 < 2 else 0, 0, t)
             for i, t in enumerate(1.0 + 0.5 * k for k in range(16))]
    notes += [Note(19.0, 1, 0, 0, 1030, 0, 9.5), Note(19.0, 1, 1, 0, 1030, 0, 9.5)]     # (a stack cut at 30 degrees)
    notes.sort(key=lambda n: n.t)
    try:
        got = [MH.shape(g) for g in MH.groups(notes)]
        if got != ["unknown"]:
            fails.append(f"multi-note hits: a hit cut at a Mapping Extensions angle has the shape {got}, not unknown")
        song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", 120.0, "song.egg", 0.0)
        lv = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16.0, 0.0, [copy.copy(n) for n in notes], [], [])
        song.timeline(lv)
        check.check_level(song, lv, json.loads(check.STATS_PATH.read_text(encoding="utf-8")), None)
    except Exception as e:                                  # noqa: BLE001 (the fault this case is about)
        fails.append(f"multi-note hits: a hit cut at a Mapping Extensions angle stops the check ({e!r})")
    print("elements r1: hits cut at an angle none of the eight are judged" if not fails else "elements r1: angle hits FAILED")
    return fails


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


def fixers_r1_cube_checks(tmp: Path) -> list[str]:
    """fix_cubes.py on made-up levels: in a level with a block drawn twice (red twice on one spot at one
    moment, cut two ways) a double written blue first keeps each block in its own entry (until 1.9.1 the
    level went to a pairing in file order and the double came out crossed); a level whose problem no pass
    mends is no new file (until 1.9.1 it was rewritten and recorded on every run); and fix_level_checked
    leaves the song's own level as it was read (until 1.9.1 the passes moved its blocks in place)."""
    import fix_cubes as FC
    fails = []
    rows = [(2.0 + k, 1 + k % 2, 0, k % 2, 1 if k // 2 % 2 == 0 else 0) for k in range(60)
            if 2.0 + k not in (10.0, 11.0, 20.0, 21.0, 30.0, 31.0)]
    rows += [(10.0, 2, 0, 1, 1), (10.0, 1, 0, 0, 1),          # (a double, written blue first)
             (20.0, 1, 0, 0, 1), (20.5, 1, 0, 1, 1),          # (blue right behind red: something to mend)
             (30.0, 0, 0, 0, 1), (30.0, 0, 0, 0, 0)]          # (red drawn twice on one spot, cut two ways)
    rows.sort(key=lambda r: r[0])                             # (by beat only, as editors write them)
    song = _mini_song(tmp / "fixers-r1" / "Self Test - Entries", {"Expert": ("ExpertStandard.generated.dat", _v3(rows))})
    data, _ = FC.fix_level(song.levels[0], song.bpm)
    at10 = {o["c"]: o["x"] for o in (data or {}).get("colorNotes", []) if abs(float(o["b"]) - 10.0) < 1e-6}
    if data is None or not at10.get(0, 9) < at10.get(1, -1):
        fails.append(f"fix_cubes: a double written blue first, in a level with a block drawn twice, came out crossed "
                     f"or was not written (red's lane {at10.get(0)}, blue's {at10.get(1)})")
    # a level whose problem (blue right behind red) no pass mends: the passes stood in for by one that changes nothing
    rows = [(2.0 + k, 1 + k % 2, 0, k % 2, 1 if k // 2 % 2 == 0 else 0) for k in range(20) if 2.0 + k not in (10.0, 11.0)]
    rows += [(10.0, 1, 0, 0, 1), (10.5, 1, 0, 1, 1)]
    arc = {"b": 4.0, "c": 0, "x": 1, "y": 0, "d": 1, "tb": 6.0, "tx": 1, "ty": 0, "tc": 1}   # (fields left out, as editors do)
    f = tmp / "fixers-r1" / "Self Test - Unmended"
    song = _mini_song(f, {"Expert": ("ExpertStandard.generated.dat", _v3(sorted(rows), arcs=[arc]))})
    keep = FC.fix_notes
    FC.fix_notes = lambda notes, *a, **k: notes
    try:
        data, _ = FC.fix_level(song.levels[0], song.bpm)
    finally:
        FC.fix_notes = keep
    if data is not None:
        fails.append("fix_cubes: a level no pass changed came back as a new file (rewritten and recorded on every run)")
    # fix_level_checked works on a copy: the song's own level stays as it was read
    song = load_song(f)
    lvl = song.levels[0]
    before = [(n.b, n.x, n.y, n.c, n.d) for n in lvl.notes]
    data, _ = FC.fix_level_checked(song, lvl, song.bpm)
    if data is None:
        fails.append("fix_cubes: fix_level_checked mended nothing in a level with blue right behind red")
    elif [(n.b, n.x, n.y, n.c, n.d) for n in lvl.notes] != before:
        fails.append("fix_cubes: fix_level_checked moved or turned the song's own blocks in place")
    print("fixers r1, fix_cubes: each block its own entry, no new file with no change, the song's level left as read"
          if not fails else "fixers r1, fix_cubes: FAILED")
    return fails


def fixers_r1_arc_checks(tmp: Path) -> list[str]:
    """fix_arcs.py on made-up levels: an arc ending in the air in a level whose tempo halves is judged on the
    level's own clock (no block added where the other hand's block comes 0.1 s later on that very spot; until
    1.9.1 the end was read at the song's one BPM); an arc's end snaps onto a block a hair off on another spot
    only with the way there clear (until 1.9.1 onto any); two entries alike (a block drawn twice) each keep
    their own (until 1.9.1 both took the last); and --follow-voice leaves the caller's blocks as they were
    (voice_arcs.py stood in for; until 1.9.1 its turned and stepped blocks stayed in the caller's level)."""
    import types
    import fix_arcs as FA
    import voice_arcs as VA
    from bsmap import Note
    fails = []
    # 120 BPM, 60 from beat 8: red's arc from beat 18 ends in the air at beat 20 (16 s) in lane 2, middle row,
    # where a blue block comes at beat 20.1 (16.1 s)
    rows = [(2.0, 1, 0, 0, 1), (3.0, 2, 0, 1, 1), (4.0, 1, 0, 0, 0), (5.0, 2, 0, 1, 0), (18.0, 1, 0, 0, 1),
            (20.1, 2, 1, 1, 1), (23.0, 1, 0, 0, 1), (24.0, 2, 0, 1, 0)]
    arc = {"b": 18.0, "c": 0, "x": 1, "y": 0, "d": 1, "mu": 1, "tb": 20.0, "tx": 2, "ty": 1, "tc": 0, "tmu": 1, "m": 0}
    raw = {**_v3(rows, arcs=[arc]), "bpmEvents": [{"b": 0, "m": 120}, {"b": 8, "m": 60}]}
    song = _mini_song(tmp / "fixers-r1" / "Self Test - Arc Tempo", {"Expert": ("ExpertStandard.dat", raw)})
    acts = [act for _, act, _ in FA.plan(song.levels[0], song)]
    if acts != ["drop"]:
        fails.append(f"fix_arcs: an arc ending in the air 0.1 s before the other hand's block on that spot, after the "
                     f"tempo halved: {acts}, not taken out")
    # the arc's end onto a block 0.03 beats off on another spot: with red crowding there, not; the way clear, or
    # the block on the arc's own spot, yes
    got = []
    for i, (spot, crowd) in enumerate((((2, 2), True), ((2, 2), False), ((1, 0), True))):
        rows = [(2.0 + 2 * k, 0, 0, 0, 1 if k % 2 == 0 else 0) for k in range(12)]        # (red keeps time in lane 0)
        rows += [(8.0, 1, 0, 1, 1), (10.03, *spot, 1, 0), (14.0, 2, 0, 1, 1)] + ([(10.1, 2, 1, 0, 0)] if crowd else [])
        arc = {"b": 8.0, "c": 1, "x": 1, "y": 0, "d": 1, "mu": 1, "tb": 10.0, "tx": 1, "ty": 0, "tc": 0, "tmu": 1, "m": 0}
        s = _mini_song(tmp / "fixers-r1" / f"Self Test - Snap {i}", {"Expert": ("ExpertStandard.dat", _v3(sorted(rows), arcs=[arc]))})
        got.append([act for _, act, _ in FA.plan(s.levels[0], s)])
    if "snap" in got[0] or got[1] != ["snap"] or got[2] != ["snap"]:
        fails.append(f"fix_arcs: an arc's end onto a block a hair off on another spot, red crowding there / the way clear "
                     f"/ on its own spot: {got} (expected no snap, snap, snap)")
    # two entries alike (a block drawn twice): each block its own
    entries = [{"b": 4.0, "x": 1, "y": 0, "c": 0, "d": 1, "a": 0}, {"b": 4.0, "x": 1, "y": 0, "c": 0, "d": 1, "a": 15}]
    out = FA.cube_entries(entries, [Note(4.0, 1, 0, 0, 1), Note(4.0, 1, 0, 0, 1)])
    if sorted(o.get("a") for o in out) != [0, 15]:
        fails.append(f"fix_arcs: a block drawn twice written back with one entry twice ({[o.get('a') for o in out]})")
    # --follow-voice: voice_arcs turns a first block and steps a block aside in place, in a span it does not keep
    lvl = song.levels[0]
    before = [(n.b, n.x, n.y, n.c, n.d) for n in lvl.notes]

    def complete(lv, arcs, chains, *a):
        lv.notes[0].d, lv.notes[1].x = 8, 3
        return []
    keep = {k: getattr(VA, k) for k in ("level_audit", "off_count", "complete", "missing", "count")}
    VA.level_audit, VA.off_count, VA.complete = (lambda *a, **k: {}), (lambda *a, **k: 0), complete
    VA.missing, VA.count = (lambda *a, **k: []), (lambda *a, **k: 0)
    try:
        ctx = types.SimpleNamespace(voice=types.SimpleNamespace(a=types.SimpleNamespace(onsets=[])))
        FA.follow_voice(song, lvl, ctx, None, None)
    finally:
        for k, v in keep.items():
            setattr(VA, k, v)
    if [(n.b, n.x, n.y, n.c, n.d) for n in lvl.notes] != before:
        fails.append("fix_arcs --follow-voice: the caller's level kept the blocks voice_arcs turned and stepped aside")
    print("fixers r1, fix_arcs: the level's own clock, snaps with the way clear, entries alike, the caller's blocks kept"
          if not fails else "fixers r1, fix_arcs: FAILED")
    return fails


def fixers_r1_retime_checks(tmp: Path) -> list[str]:
    """fix_timing.py's re-timing on made-up levels: a chain moves whole with its first block in v3 and v4
    files (until 1.9.1 its end moved by the correction at its own moment: at a stretch's edge it came out
    squashed or ran backwards); a wall a mapper gave a negative length keeps it (until 1.9.1 it became 0
    long); an object no correction reaches keeps its beat exactly, in a v4 level on two tempo regions (until
    1.9.1 every beat was rounded on the way); and a level thinned from another takes every round of that
    level's correction (the measures stood in for; until 1.9.1 only the first)."""
    import contextlib
    import io
    import types
    import fix_timing as FT
    import timing as TM
    from bsmap import Level, Song, parse_beatmap
    fails = []

    def level(song, raw):
        ver, notes, bombs, walls, arcs, chains, _ = parse_beatmap(raw)
        lv = Level("Expert", "Standard", "ExpertStandard.dat", ver, 16.0, 0.0, notes, bombs, walls, arcs, chains, raw, None)
        song.timeline(lv)
        return lv

    plain = Song(tmp, tmp / "Info.dat", {}, "2.1.0", "Self Test", "Self Test", 120.0, "song.egg", 0.0)
    # a stretch from 5 to 10 s ends on red's block at beat 20 (10 s), where a chain a quarter beat long starts;
    # a wall of negative length (a fake wall) at beat 14
    rows = [(10.0 + k, 1 + k % 2, 0, k % 2, 1 if k // 2 % 2 == 0 else 0) for k in range(11)] + [(24.0, 1, 0, 0, 1)]
    raw3 = {**_v3(rows, walls=[(14.0, 0, 0, -1.0, 1, 5)]),
            "burstSliders": [{"b": 20.0, "x": 1, "y": 0, "c": 0, "d": 1, "tb": 20.25, "tx": 1, "ty": 0, "sc": 4, "s": 1}]}
    raw4 = {"version": "4.0.0", "colorNotes": [{"b": r[0], "r": 0, "i": 0} for r in rows],
            "colorNotesData": [{"x": 1, "y": 0, "c": 0, "d": 1, "a": 0}], "bombNotes": [], "bombNotesData": [],
            "obstacles": [{"b": 14.0, "r": 0, "i": 0}], "obstaclesData": [{"x": 0, "y": 0, "d": -1.0, "w": 1, "h": 5}],
            "arcs": [], "arcsData": [], "chains": [{"hb": 20.0, "tb": 20.25, "hr": 0, "tr": 0, "i": 0, "ci": 0}],
            "chainsData": [{"tx": 1, "ty": 0, "c": 4, "s": 1}], "spawnRotations": [], "spawnRotationsData": []}
    lv3 = level(plain, raw3)
    bad = []
    for lag in (0.06, 0.12):
        st_ = [{"t0": 5.0, "t1": 10.0, "lag": lag}]
        o3, o4 = FT.retime_raw(raw3, plain, lv3, 0.0, st_), FT.retime_raw(raw4, plain, lv3, 0.0, st_)
        ch3, ch4 = o3["burstSliders"][0], o4["chains"][0]
        head = next(o["b"] for o in o3["colorNotes"] if o["c"] == 0 and abs(o["b"] - 20.0) < 0.5)
        w4 = o4["obstaclesData"][o4["obstacles"][0]["i"]]["d"]
        if abs(ch3["tb"] - ch3["b"] - 0.25) > 1e-3 or abs(ch4["tb"] - ch4["hb"] - 0.25) > 1e-3 or abs(ch3["b"] - head) > 1e-3:
            bad.append(f"lag {lag}: chain v3 {ch3['b']}-{ch3['tb']}, v4 {ch4['hb']}-{ch4['tb']}, its block at {head}")
        if o3["obstacles"][0]["d"] != -1.0 or w4 != -1.0:
            bad.append(f"lag {lag}: the fake wall's length {o3['obstacles'][0]['d']} (v3), {w4} (v4)")
    if bad:
        fails.append(f"fix_timing: a re-timed stretch's chain or fake wall: {bad}")
    # a v4 level on two tempo regions (120 BPM to 10 s, 120 BPM on twice the beats after): a stretch from 12 to 18 s
    regions = Song(tmp, tmp / "Info.dat", {}, "4.0.1", "Self Test", "Self Test", 120.0, "song.egg", 0.0,
                   regions=[(0.0, 10.0, 0.0, 20.0), (10.0, 40.0, 20.0, 80.0)])
    rawc = {"version": "4.0.0", "colorNotes": [{"b": 2.123456 + 1.5 * k, "r": 0, "i": k % 2} for k in range(40)],
            "colorNotesData": [{"x": 1, "y": 0, "c": 0, "d": 1, "a": 0}, {"x": 2, "y": 0, "c": 1, "d": 1, "a": 0}],
            "bombNotes": [{"b": 33.333333, "r": 0, "i": 0}], "bombNotesData": [{"x": 0, "y": 2}],
            "obstacles": [{"b": 5.555555, "r": 0, "i": 0}, {"b": 40.777777, "r": 0, "i": 0}],
            "obstaclesData": [{"x": 0, "y": 0, "d": 1.234567, "w": 1, "h": 5}],
            "arcs": [], "arcsData": [], "chains": [], "chainsData": []}
    outc = FT.retime_raw(rawc, regions, level(regions, rawc), 0.0, [{"t0": 12.0, "t1": 18.0, "lag": 0.04}])
    objs = list(zip(rawc["colorNotes"] + rawc["bombNotes"] + rawc["obstacles"],
                    outc["colorNotes"] + outc["bombNotes"] + outc["obstacles"]))
    inside = [(a["b"], o["b"]) for a, o in objs if 11.9 <= regions.beat_to_sec(a["b"]) <= 18.1]
    outside = [(a["b"], o["b"]) for a, o in objs if not 11.8 <= regions.beat_to_sec(a["b"]) <= 18.2]
    if any(a == o for a, o in inside) or any(a != o for a, o in outside) or outc["obstaclesData"] != rawc["obstaclesData"]:
        fails.append(f"fix_timing: in a v4 level on two tempo regions, objects outside the re-timed stretch changed "
                     f"({[x for x in outside if x[0] != x[1]][:3]}) or ones inside it did not move")
    # a level thinned from another (every other pair of its blocks) when the denser one is re-timed in two rounds
    f = tmp / "fixers-r1" / "Self Test - Rounds"
    rows = [(4.0 + k, 1 + k % 2, 0, k % 2, 1 if k // 2 % 2 == 0 else 0) for k in range(48)]
    _mini_song(f, {"Expert": ("ExpertStandard.dat", _v3(rows)),
                   "Hard": ("HardStandard.dat", _v3([r for k, r in enumerate(rows) if k % 4 < 2]))})
    (f / "song.egg").write_bytes(b"\0")
    first = {"whole": None, "stretches": [{"t0": 5.0, "t1": 10.0, "lag": -0.04}], "measured": True}
    second = {"whole": None, "stretches": [{"t0": 6.0, "t1": 8.0, "lag": -0.02}], "measured": True}
    none = {"whole": None, "stretches": [], "measured": True}
    seen: dict = {}
    later = [second]

    def findings(song, lv, music, grid, audio_timed):
        seen[lv.filename] = seen.get(lv.filename, 0) + 1
        return {"off_time": [], "drift": first if seen[lv.filename] == 1 else none}
    keep = (check.timing_findings, TM.music_of, TM.grid_of, TM.drift, FT.ladder)
    check.timing_findings, FT.ladder = findings, (lambda *a, **k: [1.0, 2.0])
    TM.music_of, TM.grid_of = (lambda *a, **k: types.SimpleNamespace()), (lambda *a, **k: types.SimpleNamespace(trusted=True, mult=1))
    TM.drift = lambda *a, **k: later.pop(0) if later else none
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rep = FT.fix_song(f, None, True)
    finally:
        check.timing_findings, TM.music_of, TM.grid_of, TM.drift, FT.ladder = keep
    got = {r["level"]: (sum(c.startswith("re-timed") for c in r.get("changes", [])), r.get("kept")) for r in rep}
    if got.get("Expert") != (2, True) or got.get("Hard") != (2, True):
        fails.append(f"fix_timing: a level thinned from one re-timed in two rounds: (rounds, kept) {got}, both (2, True) expected")
    print("fixers r1, fix_timing: chains whole, fake walls kept, untouched beats exact, every round for a thinned level"
          if not fails else "fixers r1, fix_timing: FAILED")
    return fails


def _r1_one_saber_song(song, tmp: Path, name: str) -> tuple[Path, str]:
    """A copy of the self-test's song with a made-up One Saber Hard level made from the audio: blue cuts on the
    kicks, and an arc lands 40 ms after a beat where nothing sounds (check.py: off the beat). Returns the song
    folder and the level's file name."""
    f = _copy_song(song, tmp, name)
    fn = "HardOneSaber.audio.generated.dat"
    beats = sorted([float(b) for b in range(4, 133, 2)] + [67.08])
    rows = [(b, 2, 0, 1, 1 if k % 2 == 0 else 0) for k, b in enumerate(beats)]
    d = {b: r[4] for b, r in zip(beats, rows)}
    arc = {"b": 66.0, "c": 1, "x": 2, "y": 0, "d": d[66.0], "mu": 1, "tb": 67.08, "tx": 2, "ty": 0, "tc": d[67.08],
           "tmu": 1, "m": 0}
    (f / fn).write_text(json.dumps(_v3(rows, arcs=[arc])), encoding="utf-8")
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    info["_difficultyBeatmapSets"].append({"_beatmapCharacteristicName": "OneSaber", "_difficultyBeatmaps": [
        {"_difficulty": "Hard", "_difficultyRank": 5, "_beatmapFilename": fn, "_noteJumpMovementSpeed": 10.0,
         "_noteJumpStartBeatOffset": 0.0}]})
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    return f, fn


def fixers_r1_one_saber_timing_checks(song, tmp: Path) -> list[str]:
    """fix_timing.py on a made-up One Saber level made from the audio (on the self-test's song): blue cuts on
    the kicks, and an arc lands 40 ms after a beat where nothing sounds (check.py: off the beat). fix_timing
    moves the block, and the arc's end with it, onto the beat, and check.py finds the level in time (until
    1.9.1 it left One Saber levels as they were, while check.py sent the user to it for them)."""
    import contextlib
    import io
    import fix_timing as FT
    import timing as TM
    fails = []
    f, fn = _r1_one_saber_song(song, tmp, "fixers-r1-one-saber")

    def judged():
        s = load_song(f)
        lv = next(x for x in s.levels if x.characteristic == "OneSaber")
        music = TM.music_of(f / s.song_file)
        grid = TM.grid_of(music, s.bpm)
        ht = TM.human_timed(s.levels)
        return lv, check.timing_findings(s, lv, music, grid, lv.generated and id(lv) not in ht)["off_time"]
    lv, off0 = judged()
    land = next(n.t for n in lv.notes if abs(n.b - 67.08) < 1e-6)
    if not any(abs(o["t"] - land) < 0.01 for o in off0):
        fails.append(f"one saber timing: the arc's end 40 ms after the beat is not found off time ({off0}): the case tests nothing")
    with contextlib.redirect_stdout(io.StringIO()):
        FT.main([str(f), "--levels", "Hard"])
    lv, off1 = judged()
    there = [n.b for n in lv.notes if 66.5 < n.b < 67.5]
    tails = [float(s_["tb"]) for s_ in lv.raw.get("sliders", [])]
    if off1 or len(there) != 1 or abs(there[0] - 67.0) > 0.02 or not any(abs(t - there[0]) < 1e-3 for t in tails):
        fails.append(f"one saber timing: fix_timing left the arc's end off the beat (block at {there}, arc ends {tails}, "
                     f"off time {off1})")
    print("fixers r1, fix_timing on One Saber: the arc's end moved onto the beat" if not fails
          else "fixers r1, fix_timing on One Saber: FAILED")
    return fails


def _r1_v4_song(folder: Path, regions: list, level: dict) -> Path:
    """A made-up v4 song folder (Info.dat, AudioData.dat with these tempo regions (sec0, sec1, beat0, beat1),
    an empty lightshow) with one Standard Expert level, Expert.dat; no audio."""
    folder.mkdir(parents=True)
    fs = 44100
    info = {"version": "4.0.1", "song": {"title": folder.name, "subTitle": "", "author": "Self Test"},
            "audio": {"songFilename": "song.egg", "songDuration": regions[-1][1], "audioDataFilename": "AudioData.dat",
                      "bpm": 120.0, "lufs": 0, "previewStartTime": 0, "previewDuration": 10},
            "songPreviewFilename": "song.egg", "coverImageFilename": "", "environmentNames": ["DefaultEnvironment"],
            "colorSchemes": [], "difficultyBeatmaps": [
                {"characteristic": "Standard", "difficulty": "Expert", "beatmapAuthors": {"mappers": [], "lighters": []},
                 "environmentNameIdx": 0, "beatmapColorSchemeIdx": 0, "noteJumpMovementSpeed": 16,
                 "noteJumpStartBeatOffset": 0, "lightshowDataFilename": "Lightshow.dat", "beatmapDataFilename": "Expert.dat"}]}
    audio_data = {"version": "4.0.0", "songChecksum": "", "songSampleCount": int(regions[-1][1] * fs), "songFrequency": fs,
                  "bpmData": [{"si": int(s0 * fs), "ei": int(s1 * fs), "sb": b0, "eb": b1} for s0, s1, b0, b1 in regions],
                  "lufsData": []}
    for name, data in (("Info.dat", info), ("AudioData.dat", audio_data), ("Expert.dat", level),
                       ("Lightshow.dat", {"version": "4.0.0", "basicEvents": [], "basicEventsData": []})):
        (folder / name).write_text(json.dumps(data), encoding="utf-8")
    return folder


def fixers_r1_wall_checks(tmp: Path) -> list[str]:
    """fix_walls.py on made-up v4 songs: a wall over a block where the song's tempo map runs twice as fast is
    cut by the seconds around the block on the level's own clock (until 1.9.1 by the level's own tempo
    changes only: on a tempo map the piece before ended half a second too close); and a v4 wall's custom
    data, in its moment and its shape row, stays with the pieces cut from it (until 1.9.1 it was lost)."""
    import contextlib
    import io
    import fix_walls as FW
    fails = []

    def level(walls):
        return {"version": "4.0.0",
                "colorNotes": [{"b": 8.0, "r": 0, "i": 0}, {"b": 50.0, "r": 0, "i": 1}, {"b": 52.0, "r": 0, "i": 2}],
                "colorNotesData": [{"x": 1, "y": 0, "c": 0, "d": 1, "a": 0}, {"x": 0, "y": 0, "c": 0, "d": 1, "a": 0},
                                   {"x": 3, "y": 0, "c": 1, "d": 1, "a": 0}],
                "bombNotes": [], "bombNotesData": [], "arcs": [], "arcsData": [], "chains": [], "chainsData": [],
                "spawnRotations": [], "spawnRotationsData": [], **walls}
    # 120 BPM, twice as fast from 10 s (beat 20): red's block at beat 50 (17.5 s) in lane 0, under a wall there
    # from beat 40 (15 s) to 60 (20 s)
    f = _r1_v4_song(tmp / "fixers-r1" / "Self Test - Wall Regions", [(0.0, 10.0, 0.0, 20.0), (10.0, 30.0, 20.0, 100.0)],
                    level({"obstacles": [{"b": 40.0, "r": 0, "i": 0}],
                           "obstaclesData": [{"x": 0, "y": 0, "d": 20.0, "w": 1, "h": 5}]}))
    with contextlib.redirect_stdout(io.StringIO()):
        FW.main([str(f)])
    lv = load_song(f).levels[0]
    t = next(n.t for n in lv.notes if n.b == 50.0)
    lane0 = [(round(w.t, 3), round(w.t_end, 3)) for w in lv.walls if w.x == 0]
    over = [p for p in lane0 if p[0] < t + FW.GAP_S - 1e-3 and p[1] > t - (FW.HIDE_S + FW.HIDE_PAD_S) + 1e-3]
    if not lane0 or over:
        fails.append(f"fix_walls: on a tempo map, the wall over a block at {t:.2f} s cut to {lane0} (a piece within "
                     f"{FW.HIDE_S + FW.HIDE_PAD_S:.2f} s before it or {FW.GAP_S:.2f} s after)")
    # 120 BPM all through: the same wall and block, the wall with custom data in its moment and in its shape row
    f = _r1_v4_song(tmp / "fixers-r1" / "Self Test - Wall Data", [(0.0, 30.0, 0.0, 60.0)],
                    level({"obstacles": [{"b": 40.0, "r": 0, "i": 0, "customData": {"track": "wallA"}}],
                           "obstaclesData": [{"x": 0, "y": 0, "d": 20.0, "w": 1, "h": 5,
                                              "customData": {"color": [0.2, 0.4, 0.6, 1.0]}}]}))
    with contextlib.redirect_stdout(io.StringIO()):
        FW.main([str(f)])
    raw = json.loads((f / "Expert.dat").read_text(encoding="utf-8"))
    rows = raw.get("obstaclesData", [])
    pieces = [(o.get("customData"), rows[o["i"]].get("customData") if 0 <= o.get("i", -1) < len(rows) else None)
              for o in raw.get("obstacles", [])]
    if len(pieces) < 2 or any(p != ({"track": "wallA"}, {"color": [0.2, 0.4, 0.6, 1.0]}) for p in pieces):
        fails.append(f"fix_walls: a v4 wall's custom data not kept by the pieces cut from it: {pieces}")
    print("fixers r1, fix_walls: cut by the level's own clock on a tempo map, a v4 wall's custom data kept"
          if not fails else "fixers r1, fix_walls: FAILED")
    return fails


def fixers_r1_idle_wall_checks(tmp: Path) -> list[str]:
    """idle_walls.py on a made-up level whose first block comes at 12 s, in a song whose audio is 3 s ahead of
    its levels (a time offset of 3 s): no wall in the level's first seconds (LEAD_S; until 1.9.1 the lead-in
    was measured on the audio's clock and walls came at once), and a bar is heard where it sounds: with the
    audio silent until 9 s, the bar from 6 s (the audio's 9 s) gets walls and the one from 4 s none (until
    1.9.1 each bar was heard 3 s early)."""
    import types
    import idle_walls as IW
    fails = []
    f = tmp / "fixers-r1" / "Self Test - Idle Offset"
    _mini_song(f, {"Expert": ("ExpertStandard.dat", _v3([(24.0 + k, 1 + k % 2, 0, k % 2, 1) for k in range(16)]))})
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    info["_songTimeOffset"] = 3.0
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    song = load_song(f)
    lvl = song.levels[0]
    walls, _ = IW.plan(song, lvl, None, 8.0)
    early = sorted(round(w["b"] * 0.5, 2) for w in walls if w["b"] * 0.5 < IW.LEAD_S)
    if not walls or early:
        fails.append(f"idle_walls: with a time offset, walls in the level's first {IW.LEAD_S} s: {early} s")
    asked = []

    def loudness(t0, t1):
        asked.append((round(t0, 3), round(t1, 3)))
        return 1.0 if t1 - t0 > 20 or t0 >= 9.0 else 0.0
    walls, _ = IW.plan(song, lvl, types.SimpleNamespace(duration=60.0, loudness=loudness), 8.0)
    bars = {b0: [w for w in walls if b0 <= w["b"] < b0 + 4] for b0 in (8.0, 12.0)}
    heard = [w for w in asked if w[1] - w[0] <= 20]          # (each bar's 2 s, at the audio's time: the level's + 3 s)
    if bars[8.0] or not bars[12.0] or heard != [(7.0, 9.0), (9.0, 11.0), (11.0, 13.0), (13.0, 15.0)]:
        fails.append(f"idle_walls: with a time offset, the bars not heard at the audio's time ({heard}): walls in the "
                     f"bar from 4 s {len(bars[8.0])} (silent), from 6 s {len(bars[12.0])} (sounding)")
    print("fixers r1, idle_walls: lead-in on the level's clock, bars heard at the audio's"
          if not fails else "fixers r1, idle_walls: FAILED")
    return fails


def fixers_r1_wiki_checks(tmp: Path) -> list[str]:
    """fix_wiki.py on a made-up generated level: red's two-block hit at beat 20 (a down cut below an up cut,
    a chain going up from the upper one) between red's up cuts: what the fix does with the stack leaves the
    chain's first block cut along its chain (until 1.9.1 the stack was turned down, the chain still going up)."""
    import fix_wiki as FWK
    fails = []
    rows = [(4.0 + k, 2, 0, 1, 1 if k % 2 == 0 else 0) for k in range(30)]               # (blue keeps time in lane 2)
    rows += [(18.0, 1, 0, 0, 1), (19.0, 1, 0, 0, 0), (20.0, 1, 0, 0, 1), (20.0, 1, 1, 0, 0), (21.0, 1, 0, 0, 0),
             (22.0, 1, 0, 0, 1)]
    raw = {**_v3(sorted(rows)),
           "burstSliders": [{"b": 20.0, "x": 1, "y": 1, "c": 0, "d": 0, "tb": 20.25, "tx": 1, "ty": 2, "sc": 3, "s": 1}]}
    song = _mini_song(tmp / "fixers-r1" / "Self Test - Wiki Chain", {"Expert": ("ExpertStandard.generated.dat", raw)})
    data, _, log = FWK.fix_level(song, song.levels[0])
    out = data or raw
    head = [o["d"] for o in out["colorNotes"] if o["b"] == 20.0 and o["c"] == 0 and (o["x"], o["y"]) == (1, 1)]
    if head != [out["burstSliders"][0]["d"]]:
        fails.append(f"fix_wiki: a chain's first block turned away from its chain ({head}, the chain {out['burstSliders'][0]['d']}; {log})")
    print("fixers r1, fix_wiki: a chain's first block keeps its cut" if not fails else "fixers r1, fix_wiki: FAILED")
    return fails


def fixers_r1_hand_edit_checks(song, tmp: Path) -> list[str]:
    """Each fixer (fix_cubes, fix_arcs, fix_timing, fix_walls, idle_walls, fix_wiki) on a made-up song (fix_timing's
    made from the self-test's audio), then a change by hand to the level it wrote, stamped with the very time of
    its write: --undo leaves the hand edit as it is and says why, --undo --force puts the level back byte for
    byte as it was before the fixer, and --force without --undo changes nothing. Until 1.9.1 the fixers kept no
    fingerprint of the file they left (restore.record_left), so a hand edit within 2 s of their write was taken
    for their own and put back over without a word, and they had no --force."""
    import contextlib
    import io
    import os
    import fix_arcs as FA
    import fix_cubes as FC
    import fix_timing as FT
    import fix_walls as FW
    import fix_wiki as FWK
    import idle_walls as IW
    fails = []
    base = tmp / "fixers-r1-hand-edit"
    cases = []
    # fix_cubes: a mapper's level with a block drawn twice (the copy goes)
    f = base / "Self Test - Hand Cubes"
    _mini_song(f, {"Expert": ("ExpertStandard.dat", _v3([(4.0, 1, 0, 0, 1), (4.0, 1, 0, 0, 1), (5.0, 2, 0, 1, 1)]))})
    cases.append(("fix_cubes", FC.main, f, "ExpertStandard.dat", []))
    # fix_arcs: red's arc ends in the air 0.1 s before blue's block on that spot, after the tempo halved (it goes)
    rows = [(2.0, 1, 0, 0, 1), (3.0, 2, 0, 1, 1), (4.0, 1, 0, 0, 0), (5.0, 2, 0, 1, 0), (18.0, 1, 0, 0, 1),
            (20.1, 2, 1, 1, 1), (23.0, 1, 0, 0, 1), (24.0, 2, 0, 1, 0)]
    arc = {"b": 18.0, "c": 0, "x": 1, "y": 0, "d": 1, "mu": 1, "tb": 20.0, "tx": 2, "ty": 1, "tc": 0, "tmu": 1, "m": 0}
    f = base / "Self Test - Hand Arcs"
    _mini_song(f, {"Expert": ("ExpertStandard.dat", {**_v3(rows, arcs=[arc]), "bpmEvents": [{"b": 0, "m": 120}, {"b": 8, "m": 60}]})})
    cases.append(("fix_arcs", FA.main, f, "ExpertStandard.dat", []))
    # fix_timing: an arc's end 40 ms off the beat in a One Saber level (it moves onto the beat)
    f, fn = _r1_one_saber_song(song, base, "hand-timing")
    cases.append(("fix_timing", FT.main, f, fn, ["--levels", "Hard"]))
    # fix_walls: a wall over red's block at beat 50 in lane 0 (it is cut)
    f = base / "Self Test - Hand Walls"
    _mini_song(f, {"Expert": ("ExpertStandard.dat", _v3([(8.0, 1, 0, 0, 1), (50.0, 0, 0, 0, 1), (52.0, 3, 0, 1, 1)],
                                                         walls=[(40.0, 0, 0, 20.0, 1, 5)]))})
    cases.append(("fix_walls", FW.main, f, "ExpertStandard.dat", []))
    # idle_walls: 12 s with no block before the first (no audio: each bar gets walls)
    f = base / "Self Test - Hand Idle"
    _mini_song(f, {"Expert": ("ExpertStandard.dat", _v3([(24.0 + k, 1 + k % 2, 0, k % 2, 1) for k in range(16)]))})
    cases.append(("idle_walls", IW.main, f, "ExpertStandard.dat", []))
    # fix_wiki: a stack (a multi-note hit) and two bombs 10 ms apart on one spot in a level the plugin made
    f = base / "Self Test - Hand Wiki"
    _mini_song(f, {"Easy": ("EasyStandard.audio.generated.dat",
                            _v3(_beat_rows(2, 24) + [(16.0, 1, 1, 0, 1)], bombs=[(20.0, 3, 2), (20.02, 3, 2)]))})
    cases.append(("fix_wiki", FWK.main, f, "EasyStandard.audio.generated.dat", []))

    def run(main, *argv) -> str:
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                main(list(argv))
        except SystemExit as e:
            out.write(f"(exit: {e.code})")
        return out.getvalue()

    def line_of(said: str, fn: str) -> str:
        return next((x for x in said.splitlines() if fn in x), said.strip())
    done = []
    for name, main, f, fn, args in cases:
        p = f / fn
        before = p.read_bytes()
        try:
            run(main, str(f), *args)
            if p.read_bytes() == before:
                fails.append(f"hand edit, {name}: the made-up level was not changed by {name}: the case tests nothing")
                continue
            st = p.stat()
            data = json.loads(p.read_text(encoding="utf-8"))
            data["customData"] = {**data.get("customData", {}), "bookmarks": [{"b": 4.0, "n": "Mark"}]}
            p.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))     # (the hand edit stamped with the time of the write)
            hand = p.read_bytes()
            said = line_of(run(main, str(f), "--undo"), fn)
            if p.read_bytes() != hand or "left as it is" not in said or "outside these tools" not in said:
                fails.append(f"hand edit, {name}: --undo after a hand edit at the time of its write "
                             f"{'put the level back over it' if p.read_bytes() != hand else 'kept it'}: {said!r}")
            said = line_of(run(main, str(f), "--undo", "--force"), fn)
            if p.read_bytes() != before or "--force:" not in said:
                fails.append(f"hand edit, {name}: --undo --force did not put the level back as it was before {name}: {said!r}")
            said = run(main, str(f), "--force")
            if p.read_bytes() != before or "with --undo only" not in said:
                fails.append(f"hand edit, {name}: --force without --undo not refused: {said.strip()[-200:]!r}")
            done.append(name)
        except Exception as e:  # noqa: BLE001
            fails.append(f"hand edit, {name}: {e.__class__.__name__}: {e}")
    print(f"fixers r1, a hand edit after a fixer's write: kept by --undo, put back by --undo --force ({', '.join(done)})"
          if not fails else "fixers r1, a hand edit after a fixer's write: FAILED")
    return fails


def fixers_r1_view_motion_checks(tmp: Path) -> list[str]:
    """fix_cubes.py on a made-up One Saber level of a mapper's (v4.1, 120 BPM, NJS 16, eased 12% lower from beat 4
    on: an NJS dip): a bottom-row block 0.45 s behind a middle-row block in its lane is hidden half its time on
    screen at the dip's speed, not at the base NJS. check.py --strict reports it; fix_cubes.py --strict moves it,
    the blocks moving as in the dip, keeps the NJS events, and check.py then reports nothing; fix_timing.py's
    mend after a removal (smooth) moves it too. Until 1.9.1 both judged the view at the base NJS: they found
    nothing hidden and left the level as it was, while check.py, following the NJS events, sent the user to
    fix_cubes.py."""
    import contextlib
    import io
    import bsmap
    import fix_cubes as FC
    import fix_timing as FT
    import view as VW
    from bsmap import v3_to_v4
    fails = []
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    rows = [(float(b), 3, 0, 1, 1 if b % 2 == 0 else 0) for b in [*range(4, 16), *range(24, 34)]]
    rows += [(20.0, 1, 1, 1, 1), (20.9, 1, 0, 1, 0)]          # (blue in lane 1: middle row, then bottom row 0.45 s later)
    nev = {"njsEvents": [{"b": 4.0, "i": 0}], "njsEventData": [{"p": 0, "e": 3, "d": -1.92}]}
    f = tmp / "fixers-r1" / "Self Test - View Dip"
    _mini_song(f, {"Expert": ("ExpertOneSaber.dat", v3_to_v4(_v3(sorted(rows)), {"version": "4.1.0", **nev}))})
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    info["_difficultyBeatmapSets"][0]["_beatmapCharacteristicName"] = "OneSaber"
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")

    def judged():
        s = load_song(f)
        bsmap.STRICT_ALL = True                             # (as check.py --strict: a mapper's level held to every rule)
        try:
            got = check.check_level(s, s.levels[0], stats, None)
        finally:
            bsmap.STRICT_ALL = False
        return s, s.levels[0], got["problems"], got["warnings"]
    song, lv, p0, w0 = judged()
    at_base = VW.hidden_cubes(lv.notes, 16.0, *VW.jump(song.bpm, 16.0, 0.0))
    in_dip = [round(m.t, 2) for m, _, _ in VW.level_hidden(lv, song.bpm)]
    if at_base or in_dip != [10.45] or not any("hidden behind a nearer block" in x for x in p0):
        fails.append(f"view in an NJS dip: the made-up block is not hidden in the dip only ({in_dip} s in the dip, "
                     f"{len(at_base)} at the base NJS) or check.py does not report it ({p0}): the case tests nothing")
    # fix_timing's mend after a removal, on the same level
    try:
        sm = FT.smooth(song, lv)
        left = [round(m.t, 2) for m, _, _ in VW.level_hidden(sm, song.bpm)]
        if left or not sm.raw.get("njsEvents"):
            fails.append(f"fix_timing (smooth): the block hidden in the NJS dip not moved ({left} s), or its NJS events lost")
    except Exception as e:  # noqa: BLE001
        fails.append(f"fix_timing (smooth) on a v4.1 One Saber level: {e.__class__.__name__}: {e}")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            FC.main([str(f), "--strict"])
    finally:
        bsmap.STRICT_ALL = False
    _, lv1, p1, w1 = judged()
    raw1 = json.loads((f / "ExpertOneSaber.dat").read_text(encoding="utf-8"))
    moved = [(round(a.t, 2), (a.x, a.y), (b.x, b.y)) for a, b in zip(lv.notes, lv1.notes) if (a.x, a.y) != (b.x, b.y)]
    if p1 or [x for x in w1 if x not in w0] or {k: raw1.get(k) for k in nev} != nev:
        fails.append(f"fix_cubes --strict: a block hidden in an NJS dip (moved {moved}); check.py then reports {p1}, warns "
                     f"anew {[x for x in w1 if x not in w0]}; NJS events {'kept' if {k: raw1.get(k) for k in nev} == nev else 'lost'}")
    print(f"fixers r1, a One Saber block hidden in an NJS dip: moved by fix_cubes and fix_timing's mend ({moved})"
          if not fails else "fixers r1, a One Saber block hidden in an NJS dip: FAILED")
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
    cross from Hard on, with both hands, in the shapes official maps cross (bsmap.arm_cross), on every
    count: a hit between two crossed counts (an eighth of the busy part's hi-hat) is left out so the
    hands have room to cross (placement's cross_room); Normal plays it uncrossed."""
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
        # (the dance's poses side by side in the middle lanes, both hands cutting down or up in one row:
        # from Hard on crossed, every count; one pair the other figure moved in there may stay)
        by_t: dict = {}
        for n in lv.notes:
            by_t.setdefault(round(n.t, 3), []).append(n)
        side = [g for g in by_t.values() if len(g) == 2 and {n.c for n in g} == {0, 1} and g[0].y == g[1].y
                and g[0].d == g[1].d and g[0].d in (0, 1) and {n.x for n in g} == {1, 2}]
        plain = [round(g[0].t, 2) for g in side if next(n for n in g if n.c == 1).x == 2]
        room = (getattr(lv, "stats_note", None) or {}).get("crossed_room")
        if d != "Normal" and (len(plain) > 1 or not room):
            fails.append(f"crossed wrists: {d} left counts of the crossed dance uncrossed ({plain} of {len(side)}),"
                         f" {room} hits between its counts left out")
        if d == "Normal" and room:
            fails.append(f"crossed wrists: Normal left out {room} hits to cross arms it never crosses")
    print(f"crossed wrists: the dance's cross kept from Hard on, on every count ({got})" if not fails else "crossed wrists: FAILED")
    return fails


DANCE_WORDS_MOVES = {
    "version": 3, "song": "Self Test - Drum Loop", "source": "made up for the self-test",
    "figures": {
        "side_sway": {"about": "both arms down and up on one side as the body leans that way, then the other side",
                      "poses": ["....|....|zZ..|<", "....|qQ..|....", "....|....|zZ..", "q..E|....|....",
                                "....|....|..cC|>", "....|..eE|....", "....|....|..cC", "q..E|....|...."]},
        "open": {"about": "arms down at the sides, then up and out", "poses": ["....|....|d..D", "....|q..E|...."]},
        "dip": {"about": "both hands dropped low as the body goes down", "count": 2,
                "poses": ["....|....|.dD.|v", ".qE.|....|...."]},
    },
    "sections": [{"words": "dolo vani", "figures": ["side_sway"], "bars": 2, "about": "made-up words"},
                 {"from": "0:00", "to": "1:10", "figures": ["open", "dip"], "about": "the rest"}],
}


def dance_count_checks() -> list[str]:
    """A dance on its words keeps its counts and a hook word is hit where it starts (1.9.0): a held
    note's arc with a two-hand count of the dance in its way lands on that count, none where that leaves
    it under ARC_ON_COUNT_MIN_S (placement.arc_onto_count); a hook word found by its sound on its second
    note in every chorus alike moves onto its start where the aligner, sure of the word in two lines,
    puts it there alike (hooks_onto_word_starts), onto a hit the voice starts a note on (none: it stays);
    a shift the aligner's words disagree on, a small one, or one word alone moves nothing."""
    import types
    import placement as P
    fails = []
    for t0, t1, counts, want in ((10.0, 11.0, [], 11.0), (10.0, 11.0, [11.2], 11.0), (10.0, 11.0, [10.8, 10.6], 10.6),
                                 (10.0, 11.0, [10.3], None), (10.0, 11.0, [10.02, 10.7], 10.7)):
        got = P.arc_onto_count(t0, t1, counts)
        if got != want:
            fails.append(f"dance counts: an arc {t0}-{t1} s with the dance's counts at {counts} lands at {got}, not {want}")
    # three lines singing a two-note hook word ("ve-lo"): found by its sound on "lo", a quarter beat after
    # the word starts; the aligner sure of it in two of the lines
    moms = [{"t": k * 0.125, "pos": k / 4} for k in range(400)]
    starts = [11.0, 21.0, 31.0]

    def run(sure_t, onsets, lines=(0, 1)):
        hits = [next(m for m in moms if abs(m["t"] - (s_ + 0.25)) < 1e-9) for s_ in starts]
        line_of = {id(h): [i] for i, h in enumerate(hits)}
        sure = [{"t": t_, "line": i, "score": 0.9} for i, t_ in zip(lines, sure_t)]
        a = types.SimpleNamespace(voice=types.SimpleNamespace(a=types.SimpleNamespace(onsets=np.array(onsets))))
        return [round(m["t"], 3) for m in P.hooks_onto_word_starts(moms, a, hits, line_of, sure)], getattr(a, "hook_shift", None)
    word_ons = [s_ + 0.01 for s_ in starts] + [s_ + 0.26 for s_ in starts]
    got, shift = run([11.01, 20.99], word_ons)
    if got != [11.0, 21.0, 31.0] or shift is None or abs(shift + 0.25) > 0.02:
        fails.append(f"dance counts: hooks found on a hook word's second note not moved onto its start: {got} ({shift})")
    got, _ = run([11.01, 20.99], [s_ + 0.01 for s_ in starts[:2]] + [s_ + 0.26 for s_ in starts])
    if got != [11.0, 21.0, 31.25]:
        fails.append(f"dance counts: a hook moved where the voice starts no note: {got}")
    for sure_t, why in (([11.0, 21.13], "the aligner's words disagreeing"), ([11.2, 21.19], "a small shift"),
                        ([11.01], "one word alone")):
        got, _ = run(sure_t, word_ons, (0, 1)[:len(sure_t)])
        if got != [11.25, 21.25, 31.25]:
            fails.append(f"dance counts: hooks moved with {why}: {got}")
    # the hands of a dance's counts and the voice arcs landing there (1.9.0): a two-hand pose played with one hand
    # goes to the hand an arc lands with (else the hands' turns); a torn pose too; a sung ending's first hit right
    # before a count both its hands hold: one hand on another figure's count, none on a dance on its words (listed
    # by design); no crossed double where an arc starts or lands
    hands_ = [[0, 1, 0, 1], [1, 2, 0, 1]]
    both_ = {0: True, 1: True}
    if P.thinned_hand(hands_, [0], both_, 0, [], {0: 1.0, 1: 0.5}) != [hands_[0]] \
            or P.thinned_hand(hands_, [], both_, 0, [], {0: 1.0, 1: 0.5}) != [hands_[1]] \
            or P.thinned_hand(hands_, [1], {0: True, 1: False}, None, [], {0: 0.5, 1: 1.0}) != [hands_[0]]:
        fails.append("dance counts: a pose played with one hand not given to the hand an arc lands with")
    if [P.torn_keeper(0, d_) for d_ in ([], [0], [0, 1], [1])] != [1, 0, 1, 1]:
        fails.append("dance counts: a torn pose not played by the hand an arc lands with")
    got_ = [P.before_count_hands(*a_) for a_ in (([0], {0, 1}, False, False), ([0, 1], {1}, True, True),
                                                 ([0], {0, 1}, True, False), ([0], {0, 1}, True, True), ([], {0, 1}, True, True))]
    if got_ != [([], False), ([0], False), ([0], False), ([], True), ([], False)]:
        fails.append(f"dance counts: a sung ending's first hit before a count's hands not decided as designed: {got_}")
    if P.arc_end_times([{"kind": "arc", "t0": 10.0, "t1": 11.004}, {"kind": "chain", "t0": 12.0, "t1": 12.2}]) != {10.0, 11.0}:
        fails.append("dance counts: the arcs' ends wrong")
    from bsmap import Note as N_

    def pair_at(t_):
        out_ = []
        for c_, x_ in ((0, 1), (1, 2)):
            n_ = N_(t_ * 2, x_, 0, c_, 1)
            n_.t = t_
            out_.append(n_)
        return out_
    crossing = [pair_at(11.0), pair_at(11.0)]
    P.cross_arms(crossing[0], "Expert", {}, [11.0], 16.0, 0.5)
    P.cross_arms(crossing[1], "Expert", {}, [u for u in [11.0] if round(u, 2) not in P.arc_end_times(
        [{"kind": "arc", "t0": 9.0, "t1": 11.0}])], 16.0, 0.5)
    if [sorted((n_.c, n_.x) for n_ in g_) for g_ in crossing] != [[(0, 2), (1, 1)], [(0, 1), (1, 2)]]:
        fails.append(f"dance counts: a dance's crossed count an arc lands on crossed, or another not: "
                     f"{[sorted((n_.c, n_.x) for n_ in g_) for g_ in crossing]}")
    # a hook word sung on a pickup an eighth before a crossed count of a dance on its words: played on the count
    # (not a shout, a line's first hit, a hook on a count, or one too far before it)
    def hits_(marks):
        return [{"t": t_, **mk_} for t_, mk_ in marks]
    for marks, starts_, want in (([(10.0, {}), (10.8, {"lyric": "hook", "sing": 0.9}), (11.0, {})], set(), [(10.8, 11.0)]),
                                 ([(10.8, {"lyric": "hook", "shout": True}), (11.0, {})], set(), []),
                                 ([(10.8, {"lyric": "hook"}), (11.0, {})], {0}, []),
                                 ([(10.5, {"lyric": "hook"}), (11.0, {})], set(), []),
                                 ([(10.8, {"lyric": "hook"}), (10.9, {}), (11.0, {})], set(), [])):
        hs_ = hits_(marks)
        got_ = P.hooks_onto_crossed_counts(hs_, lambda m_: m_["t"] == 11.0, lambda m_: m_["t"] in (10.0, 10.9, 11.0),
                                           starts_, 0.4)
        if got_ != want or (want and (hs_[-1].get("lyric") != "hook" or hs_[-2].get("lyric") or hs_[-1].get("sing") != 0.9)):
            fails.append(f"dance counts: a hook before a dance's crossed count moved as {got_}, not {want} ({marks})")
    # a dance's words at a line's start: a first word far from the line's time gives way to it, one the aligner
    # is only fairly sure of (a backing voice over it) and a sure one alike (the build starts each line where
    # the voice sings it, align.on_voice: a sure first word it left is a slip, a word stretched back to the line
    # before); one close to it is kept
    import figures as FG
    lyr = [(10.0, "Tava lemi, ko", 12.0), (20.0, "tava lemi ru", 22.0), (30.0, "tava lemi", 32.0), (40.0, "su tava lemi", 44.0)]
    words = [{"t": 11.1, "word": "Tava", "line": 0, "k": 0, "score": 0.37},
             {"t": 20.3, "word": "tava", "line": 1, "k": 0, "score": 0.37},
             {"t": 31.1, "word": "tava", "line": 2, "k": 0, "score": 0.9},
             {"t": 42.6, "word": "tava", "line": 3, "k": 1, "score": 0.37}]
    got = FG.word_anchors("tava lemi", lyr, words)
    if got != [(10.0, False), (20.3, True), (30.0, False), (42.6, True)]:
        fails.append(f"dance counts: a dance's words at a line's start placed by a word far from the line: {got}")
    # ... unless the word after it, sure, follows it closely (a first word sung over a beat: where it is sung);
    # not one that follows it a second later, nor one before it, nor a first word the aligner is all but blind to
    lyr2 = [(50.0, "Tava lemi", 52.0), (60.0, "Tava lemi", 62.0), (70.0, "Tava lemi", 72.0), (80.0, "Tava lemi", 82.0)]
    words2 = [{"t": 50.9, "word": "Tava", "line": 0, "k": 0, "score": 0.17},
              {"t": 51.25, "word": "lemi", "line": 0, "k": 1, "score": 0.8},
              {"t": 60.9, "word": "Tava", "line": 1, "k": 0, "score": 0.2},
              {"t": 62.0, "word": "lemi", "line": 1, "k": 1, "score": 0.8},
              {"t": 70.9, "word": "Tava", "line": 2, "k": 0, "score": 0.2},
              {"t": 70.7, "word": "lemi", "line": 2, "k": 1, "score": 0.8},
              {"t": 80.9, "word": "Tava", "line": 3, "k": 0, "score": 0.05},
              {"t": 81.2, "word": "lemi", "line": 3, "k": 1, "score": 0.8}]
    got = FG.word_anchors("tava lemi", lyr2, words2)
    if got != [(50.9, True), (60.0, False), (70.0, False), (80.0, False)]:
        fails.append(f"dance counts: an unsure first word a sure one follows closely not taken (or another taken): {got}")
    # an unsure word later in a line is where the aligner put it when a sure word of the line comes after it (in
    # the line's order between them); else it is spread over the line only as far as the aligner's last word of
    # it: a line running on to a time tag 10 s on (a long instrumental after it) put one sung 1.6 s in 6 s in
    wd = lambda t, i, k, sc, word: {"t": t, "end": t + 0.4, "word": word, "line": i, "k": k, "score": sc}   # noqa: E731
    lyr3 = [(90.0, "Tava lemi sora kesu mira", 100.0), (110.0, "Tava lemi sora kesu mira", 120.0)]
    words3 = [wd(90.0, 0, 0, 0.9, "Tava"), wd(90.5, 0, 1, 0.8, "lemi"), wd(91.0, 0, 2, 0.1, "sora"),
              wd(91.6, 0, 3, 0.05, "kesu"), wd(92.0, 0, 4, 0.7, "mira"),
              wd(110.0, 1, 0, 0.9, "Tava"), wd(110.5, 1, 1, 0.8, "lemi"), wd(111.0, 1, 2, 0.1, "sora"),
              wd(111.6, 1, 3, 0.05, "kesu"), wd(112.1, 1, 4, 0.1, "mira")]
    got = [(round(t, 2), s) for t, s in FG.word_anchors("kesu mira", lyr3, words3)]
    if got != [(91.6, False), (111.5, False)]:
        fails.append(f"dance counts: an unsure word late in a line spread over the line's whole time: {got}")
    print("dance counts: arcs land on the dance's counts; hook words hit where they start; a first word far from"
          " its line gives way unless a sure word follows it closely; an unsure later word where the aligner"
          " put it before a sure one, else spread only as far as the line's words" if not fails else "dance counts: FAILED")
    return fails


def offbeat_track() -> tuple[np.ndarray, list[float]]:
    """A made-up loop the plain beat tracker hears half a beat off: soft kicks on the beats, loud open
    hats and stabs on the off-beats (as in songs whose strongest onsets are their off-beats). Returns
    it and its true beat times."""
    rng = np.random.default_rng(5)
    sec = 40
    y = np.zeros(sec * SR, dtype=np.float32)
    beat = 60.0 / BPM

    def add(t, sound):
        i = int(t * SR)
        seg = sound[:max(0, len(y) - i)]
        y[i:i + len(seg)] += seg
    tt = np.arange(int(0.25 * SR)) / SR
    kick = (np.sin(2 * np.pi * (90 * np.exp(-tt * 18) + 45) * tt) * np.exp(-tt * 14) * 0.35).astype(np.float32)
    n = int(0.12 * SR)
    hat = (rng.standard_normal(n) * np.exp(-np.arange(n) / SR * 30) * 0.9).astype(np.float32)
    stab = (np.sign(np.sin(2 * np.pi * 220 * np.arange(n) / SR)) * np.exp(-np.arange(n) / SR * 25) * 0.4).astype(np.float32)
    beats = [b * beat for b in range(2, int(sec / beat) - 2)]
    for t in beats:
        add(t, kick)
        add(t + beat / 2, hat)
        add(t + beat / 2, stab)
    return y / max(1.0, float(np.abs(y).max())), beats


def grid_alignment_checks(tmp: Path) -> list[str]:
    """A new song's beats on its levels' grid (create_song): grid_lead moves the audio so that the beats' own
    sounds fall on the grid's whole beats, the nearer way (a little silence added, or cut from the silence
    before the music, never more than GRID_CUT_MAX_S of its lead-in; the sounds a frame off the tracked beats
    count where they are), and prepare_audio adds or cuts it; grid_beats puts a tracked beat within SNAP_S of
    the grid's beat on it and leaves one further off, on the plain grid and on a tempo map's; a TempoMap counts
    a moment to its beat and back; fit_tempo_map gives a band that keeps one tempo no map, one that drifts from
    it (no click) a few regions that start at 0 s, meet on bar lines, last TEMPO_MIN_BEATS or more and end with
    the song, every beat near the map's, a band that starts at another tempo a lead-in up to the bar line at or
    before its first beat and that tempo from there, and no map for a tracker half a beat off the kick drum for
    a while, nor for one wandering around a studio band's steady sounds; a band whose steady beats start late
    counted from 0 s at its first tempo (no tempo made up for the intro), and grid_lead, for a band that
    drifts, sets the silence so its first tempo puts a whole beat at 0 s (the map then starts with it, no
    lead-in at a tempo of its own). The tempo found is a whole BPM only when its grid keeps within
    BPM_WHOLE_DRIFT_S of the measured one's over the song (clicks at 122.013 BPM stay at it, at 114 at 114)."""
    import math
    import types
    import audio
    fails = []
    CS = create_song
    real_track, real_model = audio.track_beats, CS.on_model_beat
    try:
        CS.on_model_beat = lambda a, src, bpm, beats, info: beats
        for bpm_, first, want in ((120.0, 2.37, 0.13), (120.0, 2.10, -0.10), (120.0, 1.70, -0.20),
                                  (120.0, 2.002, 0.0), (60.0, 2.6, 0.4), (60.0, 2.3, 0.7)):
            spb_ = 60.0 / bpm_
            audio.track_beats = lambda a, bpm, *args, _f=first, _s=spb_, **kw: np.array([_f + k * _s for k in range(80)])
            got = CS.grid_lead(None, Path("x.wav"), bpm_)
            if abs(got - want) > 1e-3:
                fails.append(f"grid lead: beats at {first} s + k * {spb_} s got {got:+.4f} s, not {want:+.4f}")
        # (the sounds at the beats a frame, 11.6 ms, before the tracked beats every other bar: the grid between)
        audio.track_beats = lambda a, bpm, *args, **kw: np.array([2.37 + k * 0.5 for k in range(80)])
        snd = types.SimpleNamespace(onsets=np.array([2.37 + k * 0.5 - (0.0116 if (k // 4) % 2 else 0.0) for k in range(80)]))
        got = CS.grid_lead(snd, Path("x.wav"), 120.0)
        if abs(got - 0.1358) > 1e-3:
            fails.append(f"grid lead: the beats' sounds half a frame before them on average, a lead of {got:+.4f} s, not +0.1358")
    finally:
        audio.track_beats, CS.on_model_beat = real_track, real_model
    # the tempo found: a whole BPM only when its grid keeps within BPM_WHOLE_DRIFT_S of the measured one's
    for bpm_, dur_, want in ((122.013, 189.0, 122.013), (113.998, 223.0, 114.0), (128.0094, 256.0, 128.0094),
                             (131.998, 220.0, 132.0), (90.01, 60.0, 90.0), (90.02, 60.0, 90.02)):
        if abs(audio.whole_bpm(bpm_, dur_) - want) > 1e-9:
            fails.append(f"tempo: {bpm_} BPM over {dur_:.0f} s taken as {audio.whole_bpm(bpm_, dur_)}, not {want}")
    sr_ = 22050
    rng_c = np.random.default_rng(3)
    click = (rng_c.standard_normal(int(0.02 * sr_)) * np.exp(-np.arange(int(0.02 * sr_)) / (0.003 * sr_))).astype(np.float32) * 0.5
    for bpm_ in (122.013, 114.0):
        y = np.zeros(int(190.0 * sr_), dtype=np.float32)
        for k in range(int((188.0 - 2.0) * bpm_ / 60.0)):
            i0 = int(round((2.0 + k * 60.0 / bpm_) * sr_))
            y[i0:i0 + len(click)] += (1.0 if k % 4 == 0 else 0.6) * click
        w = tmp / f"clicks-{bpm_}.wav"
        sf.write(str(w), y, sr_)
        got, _ = audio.find_beats(audio.analyze(w))
        if abs(got - bpm_) > 0.003:
            fails.append(f"tempo: clicks at {bpm_} BPM found at {got}")
    # prepare_audio: the lead added before the music, or cut from the silence before it
    sr_ = 22050
    for head_in, extra, head_want in ((2.1, -0.09, 2.01), (2.1, 0.13, 2.23), (0.3, -0.2, 1.8)):
        y = np.zeros(int((head_in + 4.0) * sr_), dtype=np.float32)
        n0 = int(round(head_in * sr_))
        tt = np.arange(len(y) - n0) / sr_
        y[n0:] = (0.3 * np.sin(2 * np.pi * 220 * tt) * np.minimum(1.0, tt / 0.005)).astype(np.float32)
        w = tmp / f"grid-lead-{head_in}-{extra}.wav"
        sf.write(str(w), y, sr_)
        got_w, info = CS.prepare_audio(w, tmp, extra=extra)
        yo, sro = sf.read(str(got_w), dtype="float32", always_2d=True)
        head = int(np.argmax(np.abs(yo[:, 0]) > 1e-3)) / sro
        if abs(head - head_want) > 0.003 or abs(float(info.get("shift_s", 0.0)) - (head_want - head_in)) > 1e-3:
            fails.append(f"grid lead: music {head_in} s in, {extra:+.2f} s for the grid: it starts {head:.3f} s in "
                         f"(shift {info.get('shift_s')}), not {head_want} s")
    # grid_beats: within SNAP_S onto the grid's beat, further off left; the plain grid and a tempo map's
    b = np.array([2.0 + 0.5 * k for k in range(20)])
    off = np.array([0.005, -0.011, 0.02, -0.03] * 5)
    want_b = np.where(np.abs(off) <= CS.SNAP_S, b, b + off)
    if float(np.max(np.abs(CS.grid_beats(b + off, 120.0) - want_b))) > 1e-9:
        fails.append("grid beats: a tracked beat near the grid's beat not put on it, or one further off moved")
    tm = CS.TempoMap([(0.0, 10.0, 0.0, 20.0), (10.0, 30.0, 20.0, 60.4)])
    sec = np.array([tm.beat_to_sec(float(k)) for k in range(4, 56)])
    off2 = np.tile([0.008, -0.004, 0.025, -0.019], len(sec) // 4)
    want2 = np.where(np.abs(off2) <= CS.SNAP_S, sec, sec + off2)
    if float(np.max(np.abs(CS.grid_beats(sec + off2, 120.0, tm) - want2))) > 1e-9:
        fails.append("grid beats: on a tempo map, a tracked beat near the map's beat not put on it, or one further off moved")
    if any(abs(tm.beat_to_sec(tm.sec_to_beat(x)) - x) > 1e-9 for x in (0.0, 3.3, 9.999, 10.0, 17.25, 29.9, 33.0)) \
            or abs(tm.sec_to_beat(10.0) - 20.0) > 1e-9 or abs(tm.sec_to_beat(35.0) - 70.5) > 1e-9:
        fails.append("tempo map: a moment not counted to its beat and back, or past the last region not at its tempo")
    # fit_tempo_map on made-up beats, kick drum (flux_low) and sounds (onsets)
    hop = 0.01

    def heard(kicks, dur, onsets=None):
        fl = np.zeros(int(dur / hop) + 1)
        for t in kicks:
            if 0 <= int(round(t / hop)) < len(fl):
                fl[int(round(t / hop))] = 1.0
        return types.SimpleNamespace(flux_low=fl, hop_s=hop, duration=dur, onsets=onsets)

    def on_grid_phase(bt, bpm):                        # (as grid_lead leaves them: their place on the grid's beat)
        spb_ = 60.0 / bpm
        ang = 2 * np.pi * (bt % spb_) / spb_
        ph = (math.atan2(float(np.sin(ang).sum()), float(np.cos(ang).sum())) / (2 * np.pi) * spb_) % spb_
        return bt + (spb_ - ph) % spb_

    def off_map(regs, bt):
        tm_ = CS.TempoMap(regs)
        return np.array([abs(tm_.beat_to_sec(round(tm_.sec_to_beat(x))) - x) for x in bt])
    rng = np.random.default_rng(7)
    steady = np.array([2.0 + 0.5 * k for k in range(296)]) + rng.normal(0, 0.002, 296)
    if CS.fit_tempo_map(steady, 120.0, heard(steady[::2], 152.0), 152.0, 0):
        fails.append("tempo map: a band keeping one tempo got one")
    bt, t = [], 2.0
    while t < 150.0:
        bt.append(t)
        t += 0.5 * (1 + 0.003 * math.sin(2 * math.pi * t / 120))
    bt = np.array(bt)
    bpm = round(60.0 / float(np.mean(np.diff(bt))), 3)
    bt = on_grid_phase(bt, bpm)
    end = float(bt[-1]) + 2.0
    regs = CS.fit_tempo_map(bt, bpm, heard(bt[::2], end, np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))), end, 0)
    if len(regs) < 2:
        fails.append(f"tempo map: a band drifting from its tempo (no click) got none: {regs}")
    else:
        inner = [r[2] for r in regs[1:]]
        o, plain = off_map(regs, bt), np.array([abs(round(x * bpm / 60) * 60 / bpm - x) for x in bt])
        if regs[0][0] != 0.0 or regs[0][2] != 0.0 or abs(regs[-1][1] - end) > 1e-6 \
                or any(abs(r[1] - q[0]) > 1e-6 or abs(r[3] - q[2]) > 1e-6 for r, q in zip(regs, regs[1:])):
            fails.append(f"tempo map: its regions do not run from 0 s to the song's end one after another: {regs}")
        if any(abs(x - round(x)) > 1e-6 or (round(x) - round(inner[0])) % 4 for x in inner) \
                or any(r[3] - r[2] < CS.TEMPO_MIN_BEATS for r in regs[1:-1]):
            fails.append(f"tempo map: a tempo changing off a bar line, or held under {CS.TEMPO_MIN_BEATS} beats: {regs}")
        if float(np.median(o)) > 0.012 or float(o.max()) > 0.035 or float(plain.max()) < 0.05:
            fails.append(f"tempo map: the drifting band's beats {1000 * float(np.median(o)):.0f} ms off the map's beats "
                         f"(the most {1000 * float(o.max()):.0f} ms; one tempo's grid {1000 * float(plain.max()):.0f} ms)")
    # (a band starting at 117.6 BPM, then at 120: a lead-in up to its first beat's bar line, then those tempos)
    late = np.array([35.0 - 0.51 * (70 - k) for k in range(6, 70)] + [0.5 * k for k in range(70, 300)])
    regs = CS.fit_tempo_map(late, 120.0, heard(late[::2], 152.0), 152.0, 0)
    if len(regs) < 3 or regs[0][1] > late[0] + 1e-6 or abs((regs[1][3] - regs[1][2]) / (regs[1][1] - regs[1][0]) * 60 - 60 / 0.51) > 0.3 \
            or float(off_map(regs, late).max()) > 0.012:
        fails.append(f"tempo map: a band starting at another tempo not followed from its first beat: {regs}")
    # (grid_lead puts that first tempo's whole beat at 0 s: the map then starts with it, no lead-in of its own)
    def lead_for(bt_, dur_, tm_=True):
        real_track, real_model, real_bar = audio.track_beats, CS.on_model_beat, CS.music_bar
        try:
            audio.track_beats = lambda a, bpm, *args, **kw: bt_.copy()
            CS.on_model_beat = lambda a, src, bpm, beats, info: beats
            CS.music_bar = lambda a, beats, lines=(), mapper_grid=False, downbeats=None: (0, [], "")
            plan_: dict = {}
            return CS.grid_lead(heard(bt_[::2], dur_), Path("x.wav"), 120.0, tempo_map=tm_, plan=plan_), plan_
        finally:
            audio.track_beats, CS.on_model_beat, CS.music_bar = real_track, real_model, real_bar
    lead, plan = lead_for(late, 152.0)
    sh = late + lead
    regs = CS.fit_tempo_map(sh, 120.0, heard(sh[::2], 152.0 + lead), 152.0 + lead, 0, keep=plan.get("tempo_map", False))
    if abs(lead - 0.19) > 0.002 or plan != {"tempo_map": True} or not regs \
            or abs((regs[0][3] - regs[0][2]) / (regs[0][1] - regs[0][0]) * 60 - 60 / 0.51) > 0.05 or float(off_map(regs, sh).max()) > 0.012:
        fails.append(f"tempo map: the silence for a band starting at another tempo {lead:+.3f} s (not +0.19, {plan}), then {regs}")
    # (also where one tempo from 0 s keeps that band's first beats before the lead, its first tempo through 0 s
    # already: until 1.9.0's last fix the lead went to the beats' place over the song, and the map started with a
    # tempo of its own up to the music's first beats)
    by0 = np.array([0.01 + 0.51 * j for j in range(60, 177)] + [0.01 + 0.51 * 176 + 0.5 * (j - 176) for j in range(177, 300)])
    end0 = float(by0[-1]) + 2.0
    lead, plan = lead_for(by0, end0)
    sh = by0 + lead
    regs = CS.fit_tempo_map(sh, 120.0, heard(sh[::2], end0 + lead), end0 + lead, 0, keep=plan.get("tempo_map", False))
    if abs(lead + 0.01) > 0.002 or plan != {"tempo_map": True} or not regs or regs[0][1] < sh[60] \
            or abs((regs[0][3] - regs[0][2]) / (regs[0][1] - regs[0][0]) * 60 - 60 / 0.51) > 0.05 \
            or float(off_map(regs, sh[sh < regs[0][1]]).max()) > 0.012:
        fails.append(f"tempo map: a band whose first tempo runs through 0 s given silence {lead:+.3f} s (not -0.01, {plan}), "
                     f"then {regs[:2]}")
    # (a band keeping one tempo: grid_lead plans no map, also not in a format that keeps none; keep makes one)
    lead, plan = lead_for(steady, 152.0)
    lead2, plan2 = lead_for(steady, 152.0, tm_=False)
    kept_ = CS.fit_tempo_map(steady, 120.0, heard(steady[::2], 152.0), 152.0, 0, keep=True)
    if plan != {"tempo_map": False} or plan2 != {"tempo_map": False} or abs(lead - lead2) > 1e-9 \
            or not kept_ or float(off_map(kept_, steady).max()) > 0.012:
        fails.append(f"tempo map: a band keeping one tempo planned one ({plan}, {plan2}), or keep made none ({kept_})")
    # (a band rushing 60 ms for a few bars: whether it gets a map is the same wherever its audio starts; until
    # 1.9.0's last fix the one tempo's grid was judged where 0 s put it, off the music before the lead)
    g_ = 2.0 + 0.5 * np.arange(296)
    rush = g_ + 0.06 * np.exp(-((g_ - 75.0) / 9.0) ** 2)
    got_ = []
    for d_ in (0.0, 0.03, 0.06, 0.09, 0.13, 0.19, 0.25):
        b_ = rush + d_
        e_ = float(b_[-1]) + 2.0
        got_.append(bool(CS.fit_tempo_map(b_, 120.0, heard(b_[::2], e_, np.sort(np.concatenate([b_, (b_[:-1] + b_[1:]) / 2]))), e_, 0)))
    if len(set(got_)) > 1:
        fails.append(f"tempo map: a band rushing for a few bars got one or none by where its audio starts: {got_}")
    # (a band whose steady beats start late, 15.3 s in, its count from 0 s at its first tempo one off one tempo's)
    late2 = np.array([0.51 * k for k in range(30, 94)] + [0.51 * 93 + 0.5 * (k - 93) for k in range(94, 330)])
    end2 = float(late2[-1]) + 2.0
    regs = CS.fit_tempo_map(late2, 120.0, heard(late2[::2], end2), end2, 0)
    if not regs or regs[0][1] < late2[60] or abs((regs[0][3] - regs[0][2]) / (regs[0][1] - regs[0][0]) * 60 - 60 / 0.51) > 0.1:
        fails.append(f"tempo map: a band whose steady beats start late given a tempo of its own before them: {regs}")
    # (a tracker half a beat off the kick drum for 64 beats; one wandering 40 ms around a studio band's sounds)
    slip = np.array([2.0 + 0.5 * k for k in range(296)])
    kick = slip[::2].copy()
    slip[100:164] += 0.25
    if CS.fit_tempo_map(slip, 120.0, heard(kick, 152.0), 152.0, 0):
        fails.append("tempo map: a tracker half a beat off the kick drum for a while made one")
    grid_ = np.array([2.0 + 0.25 * k for k in range(592)])
    wander = grid_[::2] + 0.04 * np.sin(2 * np.pi * grid_[::2] / 40.0)
    if CS.fit_tempo_map(wander, 120.0, heard([], 152.0, grid_), 152.0, 0):
        fails.append("tempo map: a tracker wandering around a studio band's steady sounds made one")
    print("grid: the beats' sounds on the grid's beats (lead added or cut), beats onto the grid, tempo maps for a "
          "drifting band only" if not fails else "grid: FAILED")
    return fails


def songbuild_r1_tempo_count_checks() -> list[str]:
    """A tempo map counts every beat of the music (create_song.fit_tempo_map): a steady click track at 118.2 BPM
    whose tracked beats lie on the analysis's frames (11.6 ms, a beat 43.7 frames long, so its gaps are 43 and 44
    frames by turns) gets no region that counts 16 beats where the music has 17 (1.9.0's dips to 112 BPM: the
    count carried what each gap left over against their median, a whole frame off); where the count goes wrong
    anyway (that carry put back for the test) no map rather than a lost beat; and an intro that wavers at
    another tempo for 24 s, before the first window that keeps one, is counted beat for beat from the lead-in's
    end, at every place of the bar line."""
    import types
    CS = create_song
    fails = []
    hop = 512 / 44100

    def song(times):
        end = float(times[-1]) + 2.0
        a = types.SimpleNamespace(hop_s=hop, flux_low=np.zeros(int((end + 2.0) / hop)), duration=end,
                                  onsets=np.asarray(times, float))
        for t in times:
            a.flux_low[int(round(t / hop))] = 1.0
        return a

    def stray(regions, music, start=0.0):
        """The most a music beat at or after `start` lies off its own number on the map (the numbers lined up on
        the middle third of the song)."""
        tm = CS.TempoMap(regions)
        mb = np.array([tm.sec_to_beat(float(t)) for t in music])
        n = np.arange(len(music), dtype=float)
        mid = slice(len(music) // 3, 2 * len(music) // 3)
        d = mb - (n + float(np.round(np.median(mb[mid] - n[mid]))))
        return float(np.max(np.abs(d[np.asarray(music) >= start])))
    music = 1.0 + np.arange(600) * 60.0 / 118.2
    tracked = np.round(music / hop) * hop
    a = song(music)
    regs = CS.fit_tempo_map(tracked, 118.59, a, a.duration, 0, keep=True)
    if not regs or stray(regs, music) > 0.25:
        fails.append(f"tempo map: a steady 118.2 BPM click track tracked on the frames counted off the music: "
                     f"{[round((r[3] - r[2]) / (r[1] - r[0]) * 60, 1) for r in regs]} BPM, a click up to "
                     f"{stray(regs, music) if regs else 0:.2f} beats off its number")

    def carried(beats, spb):
        d = np.diff(np.asarray(beats, dtype=float))
        one = (d > spb / (1 + CS.TEMPO_STEP)) & (d < spb * (1 + CS.TEMPO_STEP))
        out, cum = [0], 0.0
        for k in range(len(d)):
            near = d[max(0, k - 8):k + 9][one[max(0, k - 8):k + 9]]
            cum += float(d[k]) / (float(np.median(near)) if len(near) else spb)
            out.append(int(np.floor(cum + 0.5)))
        return np.asarray(out, dtype=float)
    own = CS.beat_count
    CS.beat_count = carried
    try:
        regs_c = CS.fit_tempo_map(tracked, 118.59, a, a.duration, 0, keep=True)
    finally:
        CS.beat_count = own
    if regs_c and stray(regs_c, music) >= 0.5:
        fails.append(f"tempo map: a count that lost beats made a map that loses them "
                     f"({stray(regs_c, music):.2f} beats off) instead of none")
    rng = np.random.default_rng(3)
    intro = 0.42 + np.arange(50) * 0.48 + rng.uniform(-0.04, 0.04, 50)
    music2 = np.concatenate([intro, intro[-1] + 0.48 + np.arange(200) * 0.5])
    a2 = song(music2)
    for bar in range(4):
        regs2 = CS.fit_tempo_map(np.round(music2 / hop) * hop, 121.0, a2, a2.duration, bar, keep=True)
        start = regs2[1][0] if len(regs2) > 1 and regs2[0][3] <= 8 else 0.0    # (beats in a lead-in squeezed)
        if not regs2 or stray(regs2, music2, start) >= 0.5:
            fails.append(f"tempo map: an intro wavering at 125 BPM before a steady 120 counted off the music (bar "
                         f"line at {bar}): a beat up to {stray(regs2, music2, start) if regs2 else 0:.2f} beats off its number")
    print("tempo map: every beat counted (a click track on the frames, a wavering intro), no map rather than a lost "
          "beat" if not fails else "tempo map: FAILED")
    return fails


def songbuild_r1_singing_order_checks() -> list[str]:
    """build_levels reads the voice's syllable attacks and the lead line off the lyric lines as it sings them
    (a made-up voice and aligner, the build stopped where it tracks the beats): plain lyrics once the voice has
    timed them, a line given 1.5 s late once moved to where the voice sings it. Until 1.9.1 plain lyrics gave no
    attacks at all and a moved line kept those of where it had been."""
    import types
    import align
    import vocals
    CS = create_song
    hop = 0.01
    fails = []

    class Stop(Exception):
        pass

    def voice_of(onsets):
        t_ = np.arange(3000) * hop                       # (it sings from its first attack to its last)
        va = types.SimpleNamespace(hop_s=hop, onsets=np.asarray(onsets, dtype=float),
                                   rms=np.where((t_ >= onsets[0]) & (t_ <= onsets[-1] + 0.25), 0.5, 0.0))
        return types.SimpleNamespace(a=va, notes=[{"t": float(t), "strength": 1.0, "joined": False} for t in onsets],
                                     holds=[], runs=[], split_holds=lambda onsets_: None)

    def run(lyrics, voice, placed, moved_to):
        """a's lyric lines, attacks and the lines attach_lead saw, after build_levels' singing steps."""
        a = types.SimpleNamespace(hop_s=hop, flux=np.zeros(3000), onsets=np.arange(0.0, 30.0, 0.5), duration=30.0,
                                  frame=lambda t: int(max(0, min(2999, round(t / hop)))))
        seen = {}
        real = (vocals.available, vocals.voice, vocals.cached_stem, vocals.stem_model, vocals.parts, vocals.stem_path,
                align.time_plain, align.voice_words, align.sung_after_pause, CS.A.track_beats, CS.attach_lead)

        def words(path, lines):
            got = moved_to or list(lines)
            return ([{"t": t0 + 0.1, "end": t0 + 0.4, "score": 0.9, "line": i, "word": "x"}
                     for i, (t0, _, _) in enumerate(got)], got, [bool(moved_to)] * len(got),
                    {"own": len(got) if moved_to else 0, "median": -1.5 if moved_to else 0.0, "stopped": []})

        def stop(*args_, **kw_):
            raise Stop()

        def lead(a_, info_=None):
            seen["lead_lines"] = [round(x[0], 2) for x in a_.lyrics]
            a_.lead = None
        try:
            vocals.available, vocals.voice = (lambda: True), (lambda p: voice)
            vocals.cached_stem, vocals.stem_model = (lambda p: None), (lambda p: "made-up")
            vocals.parts, vocals.stem_path = (lambda p, pitch=False: None), (lambda p, folder=None: Path("voice.flac"))
            align.time_plain = lambda path, plain: {"lines": list(placed), "left_out": []}
            align.voice_words, align.sung_after_pause = words, (lambda given, w: [])
            CS.A.track_beats, CS.attach_lead = stop, lead
            try:
                CS.build_levels(Path("made-up song.ogg"), [], bpm=120.0, a=a, lyrics=lyrics, title="Made Up", info={})
            except Stop:
                pass
        finally:
            (vocals.available, vocals.voice, vocals.cached_stem, vocals.stem_model, vocals.parts, vocals.stem_path,
             align.time_plain, align.voice_words, align.sung_after_pause, CS.A.track_beats, CS.attach_lead) = real
        return a, seen

    lines = [(10.0, "Mira tolu vani", 14.8), (15.0, "Vela hoka suna", 19.8)]
    a, _ = run(CS.Lyrics([], plain=[t for _, t, _ in lines]), voice_of(np.arange(10.0, 20.0, 0.5)), lines, None)
    att = len(getattr(a, "voice_attacks", []))
    if [x[0] for x in a.lyrics] != [10.0, 15.0] or att != 20 or int(np.sum(getattr(a, "syll", 0))) != 20:
        fails.append(f"singing: plain lyrics timed from the voice give {att} of its 20 syllable attacks")
    late = [(11.5, "Mira tolu vani", 15.5)]
    a, seen = run(CS.Lyrics(late), voice_of(np.arange(10.0, 14.0, 0.25)), [], [(10.0, "Mira tolu vani", 14.0)])
    va = sorted(float(x) for x in getattr(a, "voice_attacks", []))
    if len(va) != 16 or (va and va[0] != 10.0) or seen.get("lead_lines") != [10.0]:
        fails.append(f"singing: a line moved 1.5 s earlier onto the voice keeps {len(va)} of its 16 attacks "
                     f"(first {va[0] if va else None}), the lead line read off the lines at {seen.get('lead_lines')}")
    print("singing: the voice's attacks and the lead line read off the lines as sung (plain lyrics timed, lines "
          "moved onto the voice)" if not fails else "singing: FAILED")
    return fails


def songbuild_r1_force_given_checks(wav: Path, tmp: Path) -> list[str]:
    """create_song.py --force over a song it made, given the moves, lyrics and look that song keeps in its own
    .bsmapper (SKILL.md: pass the same files again): the new song keeps all three, the moves and lyrics where the
    first build put them (on the song's audio already: not moved by its lead-in a second time). Until 1.9.1 they
    were gone with the old folder before they were kept (the build stopped, or kept none) and were moved twice."""
    import contextlib
    import io
    fails = []
    out = tmp / "force-given"
    out.mkdir()
    mf, lf, kf = tmp / "force-moves.json", tmp / "force-lyrics.lrc", tmp / "force-look.json"
    mf.write_text(json.dumps(SELFTEST_MOVES), encoding="utf-8")
    lf.write_text("[00:08.00]Tavi mora lun\n[00:12.00]Sena kilo dava\n[00:16.00]\n", encoding="utf-8")
    kf.write_text(json.dumps({"environment": "TheWeekndEnvironment",
                              "colors": {"left": "#e8293b", "right": "#2f7bff", "walls": "#a0182a"}}), encoding="utf-8")
    base = [str(wav), "--out", str(out), "--seed", "1", "--format", "v3", "--difficulties", "Normal"]
    with contextlib.redirect_stdout(io.StringIO()):
        create_song.main(base + ["--moves", str(mf), "--lyrics", str(lf), "--look", str(kf)])
    keep = next(out.iterdir()) / ".bsmapper"
    names = ("moves.json", "lyrics.lrc", "look.json")
    first = {n: (keep / n).read_text(encoding="utf-8") for n in names}
    err = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            create_song.main(base + ["--force", "--moves", str(keep / names[0]), "--lyrics", str(keep / names[1]),
                                     "--look", str(keep / names[2])])
    except (Exception, SystemExit) as e:                    # noqa: BLE001  (the old build stopped here)
        err = e
    again = {n: (keep / n).read_text(encoding="utf-8") if (keep / n).exists() else None for n in names}
    moved = [n for n in names if again[n] is not None and again[n] != first[n]]
    if err is not None or None in again.values() or moved:
        fails.append(f"--force given the song's own moves, lyrics and look: {err!r}; kept "
                     f"{[n for n in names if again[n] is not None]}, moved again {moved}")
    # (--into a song with a 2 s lead-in, given another song's saved files, 1.5 s on that song's audio: 0.5 s on)
    into, other = tmp / "force-into", tmp / "force-other"
    for f_, sh in ((into, 2.0), (other, 1.5)):
        (f_ / ".bsmapper").mkdir(parents=True)
        (f_ / ".bsmapper" / "audio_prep.json").write_text(json.dumps({"shift_s": sh}), encoding="utf-8")
    sm = create_song.moves_shift(into, str(other / ".bsmapper" / "moves.json"))
    sl = create_song.lyrics_shift(into, str(other / ".bsmapper" / "lyrics.lrc"))
    if abs(sm - 0.5) > 1e-9 or abs(sl - 0.5) > 1e-9:
        fails.append(f"--into given another song's saved moves and lyrics: moved {sm:+.2f} s and {sl:+.2f} s, not "
                     "+0.50 s (they are on that song's audio)")
    print("--force: the song's own moves, lyrics and look given again are kept where they were" if not fails
          else "--force: FAILED")
    return fails


def songbuild_r1_into_marks_checks(tmp: Path) -> list[str]:
    """create_song.py --into a made-up song that has every Standard level, given --music-type and --instrumental
    (SKILL.md: that sets the type for a song already in the library): nothing is built, both are kept with the
    song and said; with --dry-run nothing is written. Until 1.9.1 such a song kept neither."""
    import contextlib
    import io
    fails = []
    diffs = ["Easy", "Normal", "Hard", "Expert", "ExpertPlus"]
    level = {"_version": "2.0.0", "_notes": [{"_time": 4, "_lineIndex": 1, "_lineLayer": 0, "_type": 0,
                                              "_cutDirection": 1}], "_obstacles": [], "_events": []}
    info = {"_version": "2.0.0", "_songName": "Made Up Tune", "_songAuthorName": "Nobody", "_beatsPerMinute": 120,
            "_songTimeOffset": 0, "_songFilename": "song.egg", "_coverImageFilename": "cover.png",
            "_environmentName": "DefaultEnvironment",
            "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": [
                {"_difficulty": d, "_difficultyRank": r, "_beatmapFilename": f"{d}Standard.dat",
                 "_noteJumpMovementSpeed": 10, "_noteJumpStartBeatOffset": 0} for d, r in zip(diffs, (1, 3, 5, 7, 9))]}]}
    got = {}
    for name, extra in (("dry", ["--dry-run"]), ("kept", [])):
        f = tmp / f"into-marks-{name}"
        f.mkdir()
        for d in diffs:
            (f / f"{d}Standard.dat").write_text(json.dumps(level), encoding="utf-8")
        (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            create_song.main(["--into", str(f), "--music-type", "rock", "--instrumental"] + extra)
        got[name] = (create_song.song_music_type(f), create_song.song_instrumental(f), said.getvalue())
    if got["kept"][:2] != ("rock", True) or "rock" not in got["kept"][2] or got["dry"][:2] != (None, False):
        fails.append(f"--into --music-type on a song with every level: kept {got['kept'][:2]} ({got['kept'][2]!r}), "
                     f"with --dry-run {got['dry'][:2]}")
    print("--into --music-type and --instrumental kept on a song with every level" if not fails
          else "--into marks: FAILED")
    return fails


def songbuild_r1_docstring_checks() -> list[str]:
    """What create_song.py --help says of the format (its module docstring) is what --format does: the newest the
    game reads, exit code 3 when it is not found (until 1.9.1: "v3 by default"); beat_model.three_halves' docstring
    says what it returns without downbeats (an empty array; until 1.9.1: None)."""
    import beat_model as BM
    import game as G
    fails = []
    doc = " ".join((create_song.__doc__ or "").split())
    if "v3 by default" in doc or "newest the installed Beat Saber reads" not in doc or f"exit code {G.ASK_EXIT}" not in doc:
        fails.append("create_song.py --help: the format paragraph does not say what --format does (the newest the "
                     f"game reads, exit code {G.ASK_EXIT} when it is not found)")
    got = BM.three_halves(np.arange(0.0, 10.0, 0.5), [])
    hd = " ".join((BM.three_halves.__doc__ or "").split())
    if not isinstance(got, np.ndarray) or len(got) or "None without downbeats" in hd or "empty array" not in hd:
        fails.append(f"beat_model.three_halves without downbeats returns {got!r}, its docstring says otherwise")
    print("docstrings: create_song.py's format and three_halves' return say what they do" if not fails
          else "docstrings: FAILED")
    return fails


def songbuild_r1_ladder_on_map_checks(wav: Path, tmp: Path) -> list[str]:
    """A new song on a tempo map (made up: 120 BPM, then 123 from 30 s while the drums keep 120): the build evens
    its ladder on the ratings its levels get as written, their beats counted on the map as the report, check.py
    and ladder.py count them. Until 1.9.1 it rated them on the plain grid, where the blocks after 30 s fall off
    every subdivision: the ladder was evened on other ratings than the report's."""
    import contextlib
    import copy
    import io
    import difficulty
    from metrics import level_metrics
    fails = []
    real_fit, real_even, seen = create_song.fit_tempo_map, create_song.even_finished_ladder, []

    def made_up(beats, bpm, a, end_s, bar=0, first=None, keep=False):
        return [(0.0, 30.0, 0.0, 60.0), (30.0, float(end_s), 60.0, round(60.0 + (float(end_s) - 30.0) * 123.0 / 60.0, 6))]

    def even(levels, finished, measure, pushes, info=None):
        seen.extend((d, measure(lv)[0], copy.deepcopy(lv)) for d, lv in levels.items())
        return real_even(levels, finished, measure, pushes, info)
    out = tmp / "ladder-on-map"
    out.mkdir()
    try:
        create_song.fit_tempo_map, create_song.even_finished_ladder = made_up, even
        with contextlib.redirect_stdout(io.StringIO()):
            create_song.main([str(wav), "--out", str(out), "--seed", "1", "--format", "v3", "--difficulties", "Normal,Hard"])
    finally:
        create_song.fit_tempo_map, create_song.even_finished_ladder = real_fit, real_even
    song_ = load_song(next(out.iterdir()))
    off = []
    for d, r, lv in seen:
        for n in lv.notes:
            n.b = song_.sec_to_beat(n.t)                    # (its blocks' beats as the written song counts them)
        written = difficulty.score(level_metrics(song_, lv)) or 0.0
        if abs(r - written) > 0.005:
            off.append(f"{d} {r:.3f}, as written {written:.3f}")
    if len(seen) != 2 or not song_.regions or off:
        fails.append(f"ladder on a tempo map: the build rated {len(seen)} levels other than as written ({'; '.join(off)}; "
                     f"map {len(song_.regions)} regions)")
    print("ladder on a tempo map: the build rates its levels as their files count their beats" if not fails
          else "ladder on a tempo map: FAILED")
    return fails


def songbuild_r1_voice_record_checks(tmp: Path) -> list[str]:
    """create_song.save_voice_record when a level is written again with no record of its own (--into --replace
    --derived: derived from Expert+, as a made-up song's Hard is here): the record an earlier build of its place
    left is dropped, the song's other levels keep theirs. Until 1.9.1 the old one was kept, and audit.py listed
    the new level's singing with no arc as left so by design."""
    import types
    import audit
    fails = []
    f = tmp / "voice-record"
    f.mkdir()
    egg = f / "song.egg"
    egg.write_bytes(b"\x00" * 1000)
    rec = types.SimpleNamespace(voice_record={"held": [[12.0, 13.5]], "hooks": []})
    create_song.save_voice_record(f, [("Standard", "Hard", "HardStandard.audio.generated.dat", rec),
                                      ("Standard", "Expert", "ExpertStandard.audio.generated.dat", rec)], egg)
    create_song.save_voice_record(f, [("Standard", "Hard", "HardStandard.audio.generated.dat", types.SimpleNamespace())], egg)
    got = json.loads((f / ".bsmapper" / audit.RECORD_FILE).read_text(encoding="utf-8")).get("levels") or {}
    if sorted(got) != ["Standard/Expert"]:
        fails.append(f"voice record: a level written again with no record of its own keeps the old one: {sorted(got)}")
    print("voice record: a level written again without one drops its old record" if not fails
          else "voice record: FAILED")
    return fails


def _made_up_jpeg(fill: int) -> bytes:
    """A few bytes a reader takes for a JPEG (its start, an 0xFF 0xE0 marker, its end), told apart by `fill`."""
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + bytes([fill]) * 40 + b"\xff\xd9"


def _id3_tag(ver: int, frames: bytes, flags: int = 0) -> bytes:
    n = len(frames)
    return b"ID3" + bytes([ver, 0, flags]) + bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F]) + frames


def songbuild_r1_cover_pic_checks(tmp: Path) -> list[str]:
    """cover_art reads a v2.2 tag's PIC frame (encoding, a 3-letter format, the picture type, then the
    description): one of type 0 ("other") and one with a UTF-16 description are found. Until 1.9.1 the
    description was read from the picture type's byte, and neither was found (the song got a gradient)."""
    import cover_art as CA
    fails = []
    img = _made_up_jpeg(7)
    for name, enc, ptype, desc in (("type 0", 0, 0, b"\x00"), ("utf-16", 1, 3, b"\xff\xfeA\x00\x00\x00")):
        body = bytes([enc]) + b"JPG" + bytes([ptype]) + desc + img
        f = tmp / f"made-up pic {name.replace(' ', '-')}.mp3"
        f.write_bytes(_id3_tag(2, b"PIC" + len(body).to_bytes(3, "big") + body) + b"\xff\xfb" + b"\x00" * 64)
        got = CA.embedded_cover(f)
        if not got or got[0] != img:
            fails.append(f"cover: a v2.2 PIC picture ({name}) not found")
    print("cover: v2.2 PIC pictures of type 0 and with a UTF-16 description found" if not fails else "cover pic: FAILED")
    return fails


def songbuild_r1_cover_tags_checks(tmp: Path) -> list[str]:
    """cover_art takes the front cover (picture type 3) over a back cover stored before it (ID3 and FLAC), and
    reads an unsynchronised v2.3 tag and a v2.4 frame with a data length and its own unsynchronisation. Until 1.9.1
    the first picture was taken whatever it showed, and the stored extra bytes stayed in the picture (it broke)."""
    import cover_art as CA
    fails = []
    back, front = _made_up_jpeg(4), _made_up_jpeg(3)

    def unsync(b: bytes) -> bytes:
        out = bytearray()
        for k, x in enumerate(b):
            out.append(x)
            if x == 0xFF and (k + 1 == len(b) or b[k + 1] >= 0xE0 or b[k + 1] == 0):
                out.append(0)
        return bytes(out)

    def apic(ver: int, ptype: int, img: bytes, fmt_flags: int = 0) -> bytes:
        body = b"\x00image/jpeg\x00" + bytes([ptype]) + b"\x00" + img
        if fmt_flags & 0x02:
            body = unsync(body)
        if fmt_flags & 0x01:
            n = len(b"\x00image/jpeg\x00" + bytes([ptype]) + b"\x00" + img)
            body = bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F]) + body
        n = len(body)
        size = (bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F]) if ver == 4 else n.to_bytes(4, "big"))
        return b"APIC" + size + bytes([0, fmt_flags]) + body

    def flac_picture(ptype: int, img: bytes, last: bool) -> bytes:
        b = (ptype.to_bytes(4, "big") + len(b"image/jpeg").to_bytes(4, "big") + b"image/jpeg" + (0).to_bytes(4, "big")
             + bytes(16) + len(img).to_bytes(4, "big") + img)
        return bytes([(0x80 if last else 0) | 6]) + len(b).to_bytes(3, "big") + b
    cases = {
        "an ID3 back cover before the front": (".mp3", _id3_tag(3, apic(3, 4, back) + apic(3, 3, front))),
        "an unsynchronised v2.3 tag": (".mp3", _id3_tag(3, unsync(apic(3, 3, front)), flags=0x80)),
        "a v2.4 frame with a data length, unsynchronised": (".mp3", _id3_tag(4, apic(4, 3, front, fmt_flags=0x03))),
        "a FLAC back cover before the front": (".flac", b"fLaC" + bytes([0]) + (34).to_bytes(3, "big") + bytes(34)
                                               + flac_picture(4, back, False) + flac_picture(3, front, True)),
    }
    for n, (name, (ext, data)) in enumerate(cases.items()):
        f = tmp / f"made-up cover {n}{ext}"
        f.write_bytes(data + (b"\xff\xfb" + b"\x00" * 64 if ext == ".mp3" else b""))
        got = CA.embedded_cover(f)
        if not got or got[0] != front:
            fails.append(f"cover: {name}: {'the back cover' if got and got[0] == back else 'no or a broken picture'}")
    print("cover: the front cover first (ID3, FLAC), unsynchronised tags and v2.4 frame data read" if not fails
          else "cover tags: FAILED")
    return fails


def songbuild_r1_short_clip_checks(tmp: Path) -> list[str]:
    """audio.find_beats on a made-up clip of 2 s (a click every half second): no tempo tracks 8 beats there, and
    it gives its first estimate, tracked. Until 1.9.1 it stopped with a TypeError."""
    import audio as A
    fails = []
    sr = 44100
    y = np.zeros(2 * sr, dtype=np.float32)
    burst = (np.random.default_rng(1).uniform(-0.8, 0.8, 400) * np.exp(-np.arange(400) / 80)).astype(np.float32)
    for t in np.arange(0.1, 2.0, 0.5):
        y[int(t * sr):int(t * sr) + 400] += burst
    clip = tmp / "made-up short clip.wav"
    sf.write(str(clip), y, sr)
    try:
        bpm, beats = A.find_beats(A.analyze(clip))
        if not A.BPM_RANGE[0] <= bpm <= A.BPM_RANGE[1] or len(beats) >= 8:
            fails.append(f"short clip: find_beats gave {bpm} BPM and {len(beats)} beats")
    except Exception as e:                                  # noqa: BLE001  (the old reader stopped here)
        fails.append(f"short clip: find_beats stopped: {e!r}")
    print("short clip: a tempo found for a clip too short to track 8 beats" if not fails else "short clip: FAILED")
    return fails


def songbuild_r1_blank_tags_checks(tmp: Path) -> list[str]:
    """create_song.tags on made-up files whose title and artist tags are spaces only: taken as none, so the
    title and artist come from the file's name ("Artist - Title"), the artist "Unknown" without one. Until
    1.9.1 they were taken: an empty title and artist, and a song folder named "-  (generated)"."""
    fails = []
    for name, want in (("Vela Suni - Mira Tolu", ("Mira Tolu", "Vela Suni")), ("Kesu Lemi", ("Kesu Lemi", "Unknown"))):
        f = tmp / f"{name}.flac"
        with sf.SoundFile(str(f), "w", 44100, 1, format="FLAC") as w:
            w.title, w.artist = "   ", "   "
            w.write(np.zeros(4410, dtype=np.float32))
        got = create_song.tags(f)
        if got != want:
            fails.append(f"tags: a file {name!r} with tags of spaces only read as {got}, not {want}")
    print("tags: a title or artist of spaces only is none" if not fails else "tags: FAILED")
    return fails


def songbuild_r1_built_before_checks(tmp: Path) -> list[str]:
    """create_song.built_before with two made-up albums of one artist ripped as "01.wav" (10 s and 12 s): a song
    this tool built from the first (0.5 s of lead-in added) is found again for that file under another title,
    not for the other album's. Until 1.9.1 the file's name was enough: the other song took its folder's name, and
    --force replaced it."""
    fails = []
    sr = 8000
    place = tmp / "built-before"
    song = place / "Vela Suni - Mira Tolu (generated)"
    (song / ".bsmapper").mkdir(parents=True)
    (song / ".bsmapper-created").write_text("made by beat-saber-mapper create_song.py\n", encoding="utf-8")
    (song / "Info.dat").write_text(json.dumps({"_version": "2.0.0", "_songName": "Mira Tolu", "_songSubName": "",
                                               "_songAuthorName": "Vela Suni"}), encoding="utf-8")
    (song / ".bsmapper" / "audio_prep.json").write_text(json.dumps({"source": "01.wav", "pad_s": 0.5, "cut_start_s": 0.0,
                                                                    "cut_end_s": 0.0, "shift_s": 0.5}), encoding="utf-8")
    sf.write(str(song / "song.egg"), np.zeros(int(10.5 * sr), dtype=np.float32), sr, format="WAV")
    found = {}
    for album, secs, title in (("album one", 10.0, "Mira Tolu (Edit)"), ("album two", 12.0, "Kesu Lemi")):
        src = tmp / album / "01.wav"
        src.parent.mkdir()
        sf.write(str(src), np.zeros(int(secs * sr), dtype=np.float32), sr)
        found[album] = [p.name for p in create_song.built_before([place], src, title, "", "Vela Suni")]
    if found != {"album one": [song.name], "album two": []}:
        fails.append(f"built before: the song built from one album's 01.wav found for {found}")
    print("built before: a song's own recording found again, another of the same file name not" if not fails
          else "built before: FAILED")
    return fails


def songbuild_r1_time_offset_checks(song, tmp: Path) -> list[str]:
    """create_song.py --into a copy of the self-test's song given a time offset (_songTimeOffset 0.35 s) and no
    Easy: it stops and says why (levels built from the audio would be 0.35 s off the song's own in the game),
    with nothing written. Until 1.9.1 it built them on the audio's seconds, the offset left out."""
    import contextlib
    import io
    import shutil
    fails = []
    f = tmp / "time-offset"
    shutil.copytree(song.folder, f)
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    if "_songTimeOffset" not in info:
        return [f"time offset: the self-test's song has no v2 Info.dat to give one ({info.get('version')})"]
    info["_songTimeOffset"] = 0.35
    for st in info["_difficultyBeatmapSets"]:
        st["_difficultyBeatmaps"] = [e for e in st["_difficultyBeatmaps"] if e["_difficulty"] != "Easy"]
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()}
    said, code = io.StringIO(), None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(said):
            code = create_song.main(["--into", str(f), "--difficulties", "Easy", "--dry-run"])
    except SystemExit as e:
        code = e.code
    after = {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()}
    if "time offset" not in str(code) or after != before:
        fails.append(f"time offset: --into a song with _songTimeOffset 0.35 s not stopped ({str(code)[:80]!r}), "
                     f"or it wrote files")
    print("time offset: --into stops on a song whose levels the game plays off its audio" if not fails
          else "time offset: FAILED")
    return fails


def songbuild_r1_lrc_reader_checks(tmp: Path) -> list[str]:
    """create_song's lrc reader on made-up files: an [offset:+500] is taken off every line (half a second earlier)
    and move_lrc writes the times it gives (no [offset:] row left to take off again); of a bilingual file's two
    lines under one tag the first is the line (no line of no length); a line tagged with hours is read. Until
    1.9.1 the offset was left out, each same-tag pair gave a line of no length, and an hour tag's line was gone."""
    fails = []
    files = {"offset": "[ar:Nobody]\n[offset:+500]\n[00:10.00]Mira tolu\n[00:14.00]Vela hoka\n",
             "bilingual": "[00:10.00]Mira tolu\n[00:10.00](Kesu lemi dava)\n[00:14.00]Vela hoka\n[00:14.00]Sena kilo\n",
             "hours": "[01:02:03.45]Mira tolu\n[00:10.00]Vela hoka\n"}
    want = {"offset": [(9.5, "Mira tolu", 13.5), (13.5, "Vela hoka", 23.5)],
            "bilingual": [(10.0, "Mira tolu", 14.0), (14.0, "Vela hoka", 24.0)],
            "hours": [(10.0, "Vela hoka", 20.0), (3723.45, "Mira tolu", 3733.45)]}
    for name, text in files.items():
        f = tmp / f"made-up {name}.lrc"
        f.write_text(text, encoding="utf-8")
        got = [(round(a, 3), t, round(b, 3)) for a, t, b in (create_song.song_lyrics(None, str(f)) or [])]
        if got != want[name]:
            fails.append(f"lrc ({name}): read as {got}, not {want[name]}")
    moved = create_song.move_lrc(files["offset"], lambda t: t + 1.0)
    if "[offset:" in moved or "[00:10.50]Mira tolu" not in moved:
        fails.append(f"lrc: an lrc with an [offset:] moved 1 s later written as {moved!r}")
    print("lrc: [offset:] taken off, one line per tag of a bilingual file, hour tags read" if not fails
          else "lrc: FAILED")
    return fails


def songbuild_r1_bar_for_lights_checks(wav: Path) -> list[str]:
    """build_levels keeps the bar its blocks are built on with the analysis (a.bar_starts_on_beat), where the
    lights read it (light_show): a made-up moves file's bar line on a beat the music's own guess does not take
    sets it, as it sets the blocks' bar. Until 1.9.1 only the report had it, and the lights guessed their own."""
    import contextlib
    import io
    import audio
    from placement import bar_phase
    fails = []
    a = audio.analyze(wav)
    beats = audio.track_beats(a, BPM)
    k = next(i for i in range(20, 40) if i % 4 == (bar_phase(a, beats) + 1) % 4)
    moves = {**DANCE_WORDS_MOVES, "bar_line": f"0:{float(beats[k]):05.2f}",
             "sections": [{"from": "0:00", "to": "1:10", "figures": ["open"], "about": "made-up part"}]}
    used, real = [], create_song.music_bar

    def blocks_bar(*args_, **kw_):
        got = real(*args_, **kw_)
        if "mapper_grid" in kw_:                                # (the call whose bar the blocks are built on)
            used.append(got[0])
        return got
    create_song.music_bar = blocks_bar
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            create_song.build_levels(wav, ["Normal"], bpm=BPM, seed=1, title="Made Up Tune", artist="Nobody", a=a,
                                     choreo=moves, info={})
    finally:
        create_song.music_bar = real
    got = getattr(a, "bar_starts_on_beat", None)
    if not used or got != used[-1] or got != k % 4:
        fails.append(f"bar for the lights: the analysis keeps bar {got}, the blocks were built on {used[-1:]} "
                     f"(the moves file's bar line on beat {k % 4})")
    print("bar for the lights: the blocks' bar kept with the analysis" if not fails else "bar for the lights: FAILED")
    return fails


def songbuild_r1_moves_shape_checks(tmp: Path) -> list[str]:
    """song_moves on made-up moves files of the wrong shape (a list for the whole file; an old-style move, and a
    step, that are lists, not objects): each stops with "is not a usable moves file", no Python error. Until 1.9.1
    each stopped with AttributeError."""
    fails = []
    cases = {"a list for the file": [{"figures": {}, "sections": []}],
             "a move that is a list": {"move_defs": {"wave": [{"L": [1, 0, 1]}]}},
             "a step that is a list": {"move_defs": {"wave": {"steps": [["L", "R"]]}}}}
    for name, body in cases.items():
        f = tmp / f"made-up moves ({name}).json"
        f.write_text(json.dumps(body), encoding="utf-8")
        try:
            create_song.song_moves(None, str(f))
            said = "read as moves"
        except SystemExit as e:
            said = str(e.code)
        except Exception as e:                                  # (what the old code stopped with)
            said = f"{e.__class__.__name__}: {e}"
        if "is not a usable moves file" not in said:
            fails.append(f"moves file of {name}: {said[:120]}")
    print("moves files of the wrong shape: said so" if not fails else "moves files of the wrong shape: FAILED")
    return fails


def songbuild_r1_shift_moves_checks(tmp: Path) -> list[str]:
    """A moves file moved onto a song whose silent start was cut by 4 s (create_song.shift_moves, saved by
    save_song_moves): a section that lies in the cut is left out and named, one that starts in it starts at
    0:00.00, a words section's place in the cut and a bar change there are left out, the bar line there gives way
    to the first bar change after the cut, and the saved file reads with no error (until 1.9.1 the section was
    saved as 0:00.00-0:00.00 and every later build stopped on it: it ends before it starts)."""
    import figures as FG
    CS = create_song
    fails = []
    c = {"figures": {"wave": {"poses": ["....|...E|....", "....|....|z..."]},
                     "twirl": {"poses": ["....|q...|....", "....|....|...C"]}},
         "bar_line": "0:01.00", "bar_changes": ["0:02.50", "0:21.00"],
         "sections": [{"from": "0:00", "to": "0:03", "figures": ["wave"], "about": "opening sway"},
                      {"from": "0:03", "to": "0:40", "figures": ["twirl"], "about": "middle twirl"},
                      {"words": "dombo kela", "figures": ["wave"], "except": ["0:03.50", "0:30.00"]}]}
    got = CS.shift_moves(c, -4.0)
    errs = [e for e in FG.check_moves(got) if not FG.is_note(e)]
    spans = [(x.get("from"), x.get("to")) for x in got["sections"] if "from" in x]
    words = next((x for x in got["sections"] if "words" in x), {})
    if errs or spans != [("0:00.00", "0:36.00")] or words.get("except") != ["0:26.00"] \
            or got.get("bar_line") != "0:17.00" or got.get("bar_changes"):
        fails.append(f"moves: a moves file moved onto audio cut by 4 s at the start: sections {spans}, except "
                     f"{words.get('except')}, bar line {got.get('bar_line')}, bar changes {got.get('bar_changes')}, "
                     f"errors {errs}")
    src = tmp / "made-up moves.json"
    src.write_text(json.dumps(c), encoding="utf-8")
    song = tmp / "Made Up Song"
    song.mkdir()
    import contextlib
    import io
    said = io.StringIO()
    with contextlib.redirect_stderr(said):
        CS.save_song_moves(song, str(src), -4.0)
    saved = json.loads((song / ".bsmapper" / CS.MOVES_FILE).read_text(encoding="utf-8"))
    if [e for e in FG.check_moves(saved) if not FG.is_note(e)] or not all(
            x in said.getvalue() for x in ("0:00-0:03", "0:03.50", "0:02.50", "0:01.00")):
        fails.append(f"moves: the saved moves of a song whose start was cut do not read, or what was left out is "
                     f"not said: {[e for e in FG.check_moves(saved) if not FG.is_note(e)]}, said {said.getvalue()!r}")
    print("moves: what lies in the audio cut from the start left out of the moved moves file" if not fails
          else "moves: FAILED")
    return fails


def songbuild_r1_tempo_tail_checks() -> list[str]:
    """A tempo map's tail past the last window music_phase trusts follows the tracked beats only where the music
    keeps them (create_song.followed_tail), on made-up drums: a band that slows from 120 to 112 BPM after that
    window gets a region at 112 from the bar line it slows on, every drum beat to the end on its own beat of the
    map (until 1.9.1 the map ran on at 120, its last beats 3.6 beats off); a band that fades out into a held chord
    while the tracker wanders at 114, and one that keeps 120 while the tracker drifts to 116, keep 120 to the end
    (no grid of the tracked beats stands out of the onsets more than the running tempo's); and with the measure's
    thresholds off those two do follow the tracker (so the test tells them apart)."""
    import audio as A
    CS = create_song
    fails = []

    def band(segs, fade=None, chord_from=None):
        """Kick and snare by turns on the beats, a hi-hat on each eighth, from 1 s at (beats, BPM) segments; fade:
        (t0, t1) the drums from full to silent; chord_from: a held chord from there on. The analysis, the beats."""
        rng = np.random.default_rng(4)
        times, t = [], 1.0
        for n, bpm in segs:
            for _ in range(n):
                times.append(t)
                t += 60.0 / bpm
        y = (rng.standard_normal(int((t + 3.0) * SR)) * 0.002).astype(np.float32)
        tt = np.arange(int(0.25 * SR)) / SR
        kick = (np.sin(2 * np.pi * (110 * np.exp(-tt * 18) + 45) * tt) * np.exp(-tt * 14)).astype(np.float32)
        snare = (rng.standard_normal(len(tt)) * np.exp(-tt * 22) * 0.5).astype(np.float32)
        th = np.arange(int(0.05 * SR)) / SR
        hat = (rng.standard_normal(len(th)) * np.exp(-th * 90) * 0.12).astype(np.float32)

        def add(x, sound, g):
            i = int(x * SR)
            seg = sound[:max(0, len(y) - i)]
            y[i:i + len(seg)] += seg * g
        for k, x in enumerate(times):
            g = 1.0 if fade is None else float(np.clip((fade[1] - x) / (fade[1] - fade[0]), 0.0, 1.0))
            if g > 0:
                add(x, kick if k % 2 == 0 else snare, g)
                add(x, hat, g)
                add(x + ((times[k + 1] if k + 1 < len(times) else x + 0.5) - x) / 2, hat, g)
        if chord_from is not None:
            tc = np.arange(len(y) - int(chord_from * SR)) / SR
            pad = sum(np.sin(2 * np.pi * f * tc) for f in (220.0, 277.2, 329.6)) * 0.05 * np.minimum(1.0, tc / 2.0)
            y[int(chord_from * SR):] += pad.astype(np.float32)
        return A.analyze_array(y, SR), np.asarray(times)

    def tracked(times, wander=None):
        """The tracker's beats: the music's first 96 on the analysis's frames; then up to 30 ms off the music's,
        or (wander: BPM) off a pulse of the tracker's own."""
        rng = np.random.default_rng(9)
        hop = A.HOP / SR
        rest = times[96:] if wander is None else \
            times[95] + 60.0 / wander * np.arange(1, int((times[-1] - times[95]) * wander / 60.0) + 1)
        return np.concatenate([np.round(times[:96] / hop) * hop, rest + rng.uniform(-0.03, 0.03, len(rest))])

    def tempo(regs):
        return (regs[-1][3] - regs[-1][2]) / (regs[-1][1] - regs[-1][0]) * 60.0 if regs else 0.0
    a, times = band([(96, 120.0), (52, 112.0)])
    regs = CS.fit_tempo_map(tracked(times), 120.0, a, a.duration, 0, keep=True)
    off = 99.0
    if regs:
        tm = CS.TempoMap(regs)
        mb = np.array([tm.sec_to_beat(float(x)) for x in times]) - np.arange(len(times))
        off = float(np.max(np.abs(mb[96:] - np.round(np.median(mb[20:80])))))
    if off > 0.1:
        fails.append(f"tempo map tail: a band that slows from 120 to 112 BPM after the last trusted window not "
                     f"followed: the map ends at {tempo(regs):.2f} BPM, a drum beat {off:.2f} beats off its own")
    for name, wander, kw in (("fades out into a held chord", 114.0, {"fade": (49.0, 55.0), "chord_from": 47.0}),
                             ("keeps 120 BPM", 116.0, {})):
        a, times = band([(96, 120.0), (52, 120.0)], **kw)
        trk = tracked(times, wander)
        regs = CS.fit_tempo_map(trk, 120.0, a, a.duration, 0, keep=True)
        if abs(tempo(regs) - 120.0) > 0.05:
            fails.append(f"tempo map tail: a band that {name} while the tracker goes at {wander:.0f} BPM: the map "
                         f"ends at {tempo(regs):.2f} BPM, not on at 120")
        own = CS.TAIL_CLEAR, CS.TAIL_GAIN
        CS.TAIL_CLEAR, CS.TAIL_GAIN = 0.0, -1.0
        try:
            loose = CS.fit_tempo_map(trk, 120.0, a, a.duration, 0, keep=True)
        finally:
            CS.TAIL_CLEAR, CS.TAIL_GAIN = own
        if abs(tempo(loose) - 120.0) <= 0.05:
            fails.append(f"tempo map tail: a band that {name}: with the thresholds off the tracker at {wander:.0f} "
                         f"BPM still not followed (the test cannot tell)")
    print("tempo map tail: past the last trusted window a band that slows followed, a fade-out and a wandering "
          "tracker not" if not fails else "tempo map tail: FAILED")
    return fails


def songbuild_r1_chain_arc_build_checks() -> list[str]:
    """The song builder gives make_chains the level's arcs (create_song.add_elements, made up: 120 BPM drums,
    Expert): with the right hand's arc running high through lanes 2-3 at 1.5 s and a drum roll there on the left
    hand's right cut at (1,1), no chain is made whose slices lie on that arc as it runs (until 1.9.1 the build
    called make_chains without the arcs, and the chain was made)."""
    import random
    import audio as A
    import elements as E
    from bsmap import Level, Note
    fails = []
    t = np.arange(int(6.0 * SR)) / SR
    y = (np.random.default_rng(3).standard_normal(len(t)) * 0.002).astype(np.float32)
    tt = np.arange(int(0.2 * SR)) / SR
    kick = (np.sin(2 * np.pi * (110 * np.exp(-tt * 18) + 45) * tt) * np.exp(-tt * 14)).astype(np.float32)
    for k in range(11):
        i = int((0.5 + 0.5 * k) * SR)
        y[i:i + len(kick)] += kick
    a = A.analyze_array(y, SR)

    def cube(s, x, y_, c, d):
        return Note(s * 2.0, x, y_, c, d, 0, s)
    arc = {"b": 2.0, "c": 1, "x": 2, "y": 0, "d": 0, "mu": 1, "tb": 4.0, "tx": 3, "ty": 0, "tc": 1, "tmu": 1, "m": 0}
    lv = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16.0, 0.0,
               [cube(0.5, 1, 0, 0, 1), cube(1.0, 2, 0, 1, 0), cube(1.5, 1, 1, 0, 3), cube(2.0, 3, 0, 1, 1),
                cube(3.0, 1, 0, 0, 0), cube(3.5, 2, 0, 1, 0)], [], [])
    real = E.make_arcs, E.find_rolls, E._bass_hit, E._flourish
    E.make_arcs = lambda *a_, **k_: [dict(arc)]
    E.find_rolls, E._bass_hit, E._flourish = (lambda a_: [(1.5, 1.7, 4)]), (lambda a_, t_: 0.0), (lambda a_, t_: 0)
    try:
        create_song.add_elements(lv, a, np.arange(0.5, 6.0, 0.5), 120.0, create_song.load_stats(), 1)
    finally:
        E.make_arcs, E.find_rolls, E._bass_hit, E._flourish = real
    on = [ch for ch in lv.raw.get("burstSliders", []) if ch["c"] == 0 and abs(ch["b"] - 3.0) < 1e-3]
    if on:
        fails.append(f"chains: the build made a chain with its slices on the other hand's arc ({on})")
    print("chains in a build: none on the other hand's arc" if not fails else "chains in a build: FAILED")
    return fails


def songbuild_r1_blades_lights_checks() -> list[str]:
    """The song builder's sabers (create_song.level_blades) see the lights the page plays: a made-up show of
    36,000 basic events over 200 s is thinned evenly as the page thins it (preview.thin_lights), its last event
    at the show's end (until 1.9.1 the events past 30,000 were cut off, the lights frozen from 166 s on)."""
    import types
    import preview as PV
    from bsmap import Level, Note
    fails = []
    bpm = 120.0
    lv = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16.0, 0.0,
               [Note(2.0 * k, k % 4, 0, k % 2, 1, 0, float(k)) for k in range(1, 200)], [], [])
    events = [{"_time": round(k * 200.0 / 36000 * bpm / 60.0, 4), "_type": k % 5, "_value": 1 + k % 3, "_floatValue": 1.0}
              for k in range(36000)]
    bl = create_song.level_blades(lv, types.SimpleNamespace(path=None, duration=200.0), None, bpm, [], events=events)
    want = PV.thin_lights([[round(e["_time"] * 60.0 / bpm, 4), e["_type"], e["_value"], e["_floatValue"]] for e in events])
    if [list(e) for e in bl.lights] != [list(e) for e in want]:
        fails.append(f"blade lights: the builder's sabers read {len(bl.lights)} light events to "
                     f"{bl.lights[-1][0] if bl.lights else None} s, the page {len(want)} to {want[-1][0]} s")
    print("blade lights: the builder's sabers see the page's thinned lights" if not fails else "blade lights: FAILED")
    return fails


def songbuild_r1_blades_tempo_checks() -> list[str]:
    """On a song with a tempo map (made up: 120 BPM, then 126 from 10 s; blocks on the map's beats, built on the
    plain grid as the builder builds them) the builder's sabers (create_song.level_blades with the map) move as
    check.py's and the page's move on the file the map writes: every block, wall and arc at the time the file
    gives it, and each cut as hard, judged on the map's beats (until 1.9.1 the builder took the plain grid's
    times and one tempo: the cuts after the change counted off the beat)."""
    import copy
    import types
    import elements as E
    import sabers as SB
    from bsmap import Level, Note, Song, Wall, parse_beatmap
    fails = []
    bpm = 120.0
    tm = create_song.TempoMap([(0.0, 10.0, 0.0, 20.0), (10.0, 60.0, 20.0, 125.0)])
    notes, walls = [], []
    for k in range(80):
        s = tm.beat_to_sec(4.0 + k * 1.5)
        notes.append(Note(s * bpm / 60.0, (k * 3) % 4, k % 3 if k % 5 else 0, k % 2, (0, 1, 2, 3, 8)[k % 5], 0, s))
    for s0 in (5.0, 21.3, 33.7):
        walls.append(Wall(s0 * bpm / 60.0, 0, 0, 1.37, 1, 5, s0, s0 + 1.37 * 60.0 / bpm))
    arc = {"b": notes[30].b, "c": notes[30].c, "x": notes[30].x, "y": notes[30].y, "d": notes[30].d, "mu": 1,
           "tb": notes[32].b, "tx": notes[32].x, "ty": notes[32].y, "tc": notes[32].d, "tmu": 1, "m": 0}
    lv = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16.0, 0.0, notes, [], walls)
    lv.raw = {"sliders": [arc], "burstSliders": []}
    a = types.SimpleNamespace(path=None, duration=60.0)
    try:
        mine = create_song.level_blades(lv, a, None, bpm, [arc], walls, events=[], beat_map=tm)
    except TypeError:
        fails.append("blades on a tempo map: level_blades takes no tempo map")
        print("blades on a tempo map: FAILED")
        return fails
    # the file as the build writes it (remap_beats, the map's tempos as BPM events), read back as check.py reads it
    lv2 = copy.deepcopy(lv)
    create_song.remap_beats(lv2, tm, bpm)
    data = E.beatmap_v3(lv2.notes, lv2.walls, [], lv2.raw["sliders"], [], {})
    data["bpmEvents"] = [{"b": round(r[2], 4), "m": round((r[3] - r[2]) / (r[1] - r[0]) * 60.0, 6)} for r in tm.regions]
    data = json.loads(json.dumps(data))
    ver, n_, b_, w_, a2, c2, ch_ = parse_beatmap(data)
    song_ = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", bpm, "song.egg", 0.0)
    back = song_.timeline(Level("Expert", "Standard", "ExpertStandard.dat", ver, 16.0, 0.0, n_, b_, w_, a2, c2, data, ch_))
    theirs = SB.level_blades(song_, back, None, mine.duration, lights=[])
    if mine.notes != theirs.notes or sorted(mine.walls) != sorted(theirs.walls) \
            or [(s["t"], s["tt"]) for s in mine.arcs] != [(s["t"], s["tt"]) for s in theirs.arcs]:
        fails.append("blades on a tempo map: the builder's blocks, walls or arcs are not at the file's times")
    if [tuple(round(v, 4) for v in m) for m in mine.tempo] != [tuple(round(v, 4) for v in m) for m in theirs.tempo]:
        fails.append(f"blades on a tempo map: the builder's sabers count beats by {mine.tempo}, the page by {theirs.tempo}")
    if [k["s"] for c in (0, 1) for k in mine.cuts[c]] != [k["s"] for c in (0, 1) for k in theirs.cuts[c]]:
        fails.append("blades on a tempo map: the builder ranks how hard its cuts are swung differently from check.py")
    print("blades on a tempo map: the builder's sabers are check.py's" if not fails else "blades on a tempo map: FAILED")
    return fails


def songbuild_r1_lightshow_f_checks(tmp: Path) -> list[str]:
    """A v4 lightshow row with no brightness (official files leave out every field that is 0) is read with
    brightness 0 for the builder's sabers (create_song.lightshow_events); until 1.9.1 it was read as 1."""
    import types
    fails = []
    tmp = tmp / "v4-lightshow-f"
    tmp.mkdir()
    (tmp / "Lights.lightshow.dat").write_text(json.dumps({
        "version": "4.0.0", "basicEvents": [{"b": 4.0, "i": 0}, {"b": 6.0, "i": 1}],
        "basicEventsData": [{"t": 1, "i": 1}, {"t": 4, "i": 5, "f": 0.5}]}), encoding="utf-8")
    ev = create_song.lightshow_events(types.SimpleNamespace(beat_to_sec=lambda b: b * 0.5), tmp, "Lights.lightshow.dat", 120.0)
    got = [(e["_time"], e["_type"], e["_value"], e["_floatValue"]) for e in ev]
    if got != [(4.0, 1, 1, 0), (6.0, 4, 5, 0.5)]:
        fails.append(f"v4 lightshow: rows read as {got}, meant [(4.0, 1, 1, 0), (6.0, 4, 5, 0.5)]")
    print("v4 lightshow: a row with no brightness read as 0" if not fails else "v4 lightshow: FAILED")
    return fails


def songbuild_r1_into_ladder_checks(wav: Path, song, tmp: Path) -> list[str]:
    """--into on a song with none of its own Standard levels (the self-test's song with them taken out) evens
    and finishes its ladder as a new song's build does: build_levels gets no neighbours and finish_ladder, the
    finished ladder is made (even_finished_ladder), and the levels come out as build_levels makes them with
    those arguments from the same analysis and seed (until 1.9.1 build_into passed an empty {} and no
    finish_ladder, which skipped both the even ladder and the finished one)."""
    import contextlib
    import io
    import shutil
    fails = []
    f = tmp / "into-ladder"
    shutil.copytree(song.folder, f, ignore=shutil.ignore_patterns(".bsmapper"))
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    for key in ("_difficultyBeatmapSets", "difficultyBeatmaps"):
        if key in info:
            info[key] = [x for x in info[key] if x.get("_beatmapCharacteristicName", x.get("characteristic")) != "Standard"]
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    s_ = load_song(f)
    if any(lv.characteristic == "Standard" for lv in s_.levels):
        fails.append("into ladder: the song still has Standard levels")
        return fails
    wanted = ["Normal", "Hard", "Expert"]
    real_build, real_even = create_song.build_levels, create_song.even_finished_ladder
    seen, kws = [], []

    def build(src, wanted_, **kw):
        kws.append(dict(kw))
        return real_build(src, wanted_, **kw)

    def even(*a_, **k_):
        seen.append(1)
        return real_even(*a_, **k_)
    import audio as A
    a = A.analyze(f / s_.song_file)
    try:
        create_song.build_levels, create_song.even_finished_ladder = build, even
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, _, _, levels, _, _ = create_song.build_into(
                f, s_, create_song.make_parser().parse_args(["--into", str(f), "--seed", "1"]), wanted, a=a)
    finally:
        create_song.build_levels, create_song.even_finished_ladder = real_build, real_even
    kw = kws[-1] if kws else {}
    if kw.get("neighbours") is not None or not kw.get("finish_ladder") or not seen:
        fails.append(f"into ladder: built with neighbours {kw.get('neighbours')!r}, finish_ladder "
                     f"{kw.get('finish_ladder')!r}, the finished ladder {'made' if seen else 'not made'}")
    else:
        ref_kw = {**kw, "neighbours": None, "neighbour_sps": None, "finish_ladder": True, "info": {}}
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, _, _, ref = real_build(f / s_.song_file, wanted, **{**ref_kw, "a": A.analyze(f / s_.song_file)})
        sig = lambda ls: {d: [(round(n.b, 3), n.x, n.y, n.c, n.d) for n in lv.notes] for d, lv in ls.items()}  # noqa: E731
        if sig(levels) != sig(ref):
            fails.append("into ladder: --into's levels are not the new song's ladder from the same audio and seed")
    print("into ladder: a song with no levels of its own gets a new song's even, finished ladder" if not fails
          else "into ladder: FAILED")
    return fails


def songbuild_r1_one_saber_dip_checks(wav: Path, tmp: Path) -> list[str]:
    """One Saber levels in v4.1 are kept clear of blocks hidden at the speed their NJS dips set
    (create_song.view_in_dips, run as njs_for_format plans the dips; until 1.9.1 the view pass ran only at the
    base NJS, before the dips were planned, and check.py reported the blocks a dip hides). Made up, 120 BPM,
    NJS 16: a middle-row block, then a bottom-row block in its lane 0.42 s later, in a calm passage the dip
    slows by 2 m/s (hidden half its time on screen there, not at the base speed): after njs_for_format check.py finds
    no block hidden. And a One Saber build in v4.1 with a dip as deep as the wiki's range allows over most of
    the song (made-up calm passage): check.py --strict finds nothing wrong."""
    import contextlib
    import io
    import elements as E
    import njs_events as NE
    from bsmap import Level, Note
    fails = []
    rows = [(float(b), 3, 0, 1, 1 if b % 2 == 0 else 0) for b in range(4, 16)] + [(20.0, 1, 1, 1, 1), (20.84, 1, 0, 1, 0)] \
        + [(float(b), 3, 0, 1, b % 2) for b in range(24, 34)]
    lv = Level("Expert", "OneSaber", "ExpertOneSaber.generated.dat", "3.3.0", 16.0, 0.0,
               [Note(b, x, y, c, d, 0, b / 2.0) for b, x, y, c, d in rows], [], [])
    lv.raw = {"sliders": [], "burstSliders": []}
    real = NE.calm_passages
    NE.calm_passages = lambda times, a_: [(2.0, 17.0, 24)]
    try:
        create_song.njs_for_format({"Expert": lv}, "v4", "4.1.0", None, 120.0)
    finally:
        NE.calm_passages = real
    raw = E.beatmap_v4(lv.notes, lv.walls, [], [], [], "4.1.0", lv.njs_events)
    song_ = _mini_song(tmp / "Zq One", {"Expert": ("ExpertOneSaber.generated.dat", json.loads(json.dumps(raw)))})
    info = json.loads((song_.folder / "Info.dat").read_text(encoding="utf-8"))
    info["_difficultyBeatmapSets"][0]["_beatmapCharacteristicName"] = "OneSaber"
    (song_.folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    song_ = load_song(song_.folder)
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    hid = [x for x in check.check_level(song_, song_.levels[0], stats, None)["problems"] if "hidden behind a nearer block" in x]
    if not lv.njs_events or hid:
        fails.append(f"one saber dip: {'no NJS dip planned' if not lv.njs_events else 'check.py: ' + hid[0][:160]}")
    out = tmp / "one-saber-dip"
    out.mkdir()
    real = NE.calm_passages, NE.DIP
    NE.calm_passages, NE.DIP = (lambda times, a_: [(8.0, max(times) + 0.5, 1.0)]), NE.LIMIT
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            create_song.main([str(wav), "--out", str(out), "--seed", "1", "--difficulties", "Expert", "--one-saber",
                              "--format", "v4"])
    finally:
        NE.calm_passages, NE.DIP = real
    folder = next(out.iterdir())
    one = [lv_ for lv_ in load_song(folder).levels if lv_.characteristic == "OneSaber"]
    if not one or not (one[0].raw or {}).get("njsEvents"):
        fails.append(f"one saber dip: the build made no One Saber level with NJS events ({[lv_.version for lv_ in one]})")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bad = check.main([str(folder), "--strict"])
    if bad != 0:
        fails.append(f"one saber dip: check.py --strict reports problems on the build ({buf.getvalue()[-600:]})")
    print("one saber dip: blocks clear at the dip's speed, check.py --strict clean" if not fails
          else "one saber dip: FAILED")
    return fails


def studio_grid_checks() -> list[str]:
    """A studio band's beat (create_song.studio_beats): where the song's sounds keep one place in the beat over
    the song, the tracked beats are its one grid's, at the place most of the beats' sounds are
    (beat_sound_phase: its densest, not the mean that a stretch on another layer pulls off it), also where
    the tracker sat 60 ms late on a swelling bass for 20 s and half a beat off after a break (the report says
    so); a part recorded off the rest's grid (an intro 45 ms after it) or at a tempo of its own (an intro
    at 133 BPM) keeps its beats as tracked (off_grid_parts), a tracker that wavers around the grid's beat
    for 16 beats does not; a band that drifts keeps them all, and so does a tracked beat that changes tempo
    for a part where the music's onset strength is not known."""
    import types
    CS = create_song
    fails = []
    rng = np.random.default_rng(11)
    spb, ph = 0.5, 0.137
    k = np.arange(4, 236)
    grid = ph + spb * k
    # (sixteenths on the grid, a frame of jitter; a swelling bass 60 ms after the beats from 40 to 60 s)
    six = np.sort(np.concatenate([grid + q * spb / 4 for q in range(4)]))
    swell = grid[(grid >= 40.0) & (grid < 60.0)] + 0.06
    ons = np.sort(np.concatenate([six + rng.uniform(-0.003, 0.003, len(six)), swell]))
    a = types.SimpleNamespace(onsets=ons, _tracked_beat=(120.0, grid))
    tracked = grid + rng.uniform(-0.004, 0.004, len(grid))
    late = (tracked >= 40.0) & (tracked < 60.0)
    tracked[late] += 0.06
    flip = (tracked >= 90.0) & (tracked < 100.0)
    tracked[flip] += spb / 2
    if not CS.studio_grid(a, 120.0):
        fails.append("studio grid: a song whose sounds keep one place in the beat not taken for a studio band's")
    info: dict = {}
    got = CS.studio_beats(a, 120.0, tracked, info)
    if len(got) != len(grid) or float(np.abs(got - grid).max()) > 0.004 or "0:40" not in str(info.get("studio_grid")) \
            or "1:20" not in str(info.get("studio_grid")) or not np.array_equal(a._tracked_beat[1], got):
        fails.append(f"studio grid: beats a tracker moved off a studio band's grid not put back on it "
                     f"({len(got)} of {len(grid)}, {float(np.abs(got[:len(grid)] - grid[:len(got)]).max()) * 1000:.0f} ms off): "
                     f"{info.get('studio_grid')}")
    # the beats' sounds: most on the beat, a third of them on a layer 60 ms after it
    snd = types.SimpleNamespace(onsets=np.concatenate([grid[:150], grid[150:] + 0.06]))
    beat_at = np.concatenate([grid[:150], grid[150:] + 0.06])
    got_ph = CS.beat_sound_phase(snd, beat_at, spb)
    if abs(got_ph - ph) > 0.003:
        fails.append(f"studio grid: the beats' sounds' place {got_ph * 1000:.0f} ms, not where most of them are ({ph * 1000:.0f})")
    # a band that drifts 60 ms over the song: no studio band, its beats as tracked
    drift = grid + 0.06 * (grid - grid[0]) / (grid[-1] - grid[0])
    ons_d = np.sort(np.concatenate([drift + q * spb / 4 for q in range(4)]))
    a_d = types.SimpleNamespace(onsets=ons_d)
    if CS.studio_grid(a_d, 120.0) or not np.array_equal(CS.studio_beats(a_d, 120.0, drift), drift):
        fails.append("studio grid: a band that drifts from one tempo taken for a studio band's (its beats moved)")
    # a tracked beat that changes tempo for a part (110 BPM from 60 to 80 s): as tracked
    tc = np.concatenate([grid[grid < 60.0], 60.0 + np.arange(0.0, 20.0, 60.0 / 110.0)])
    tc = np.concatenate([tc, tc[-1] + spb * np.arange(1, 120)])
    if not np.array_equal(CS.studio_beats(a, 120.0, tc), tc):
        fails.append("studio grid: beats that change tempo for a part put on the one grid")
    # an intro recorded 45 ms after the rest's grid (its beats loud, its ornaments anywhere, so no clear place of
    # its own), the beats tracked on it; from 40 to 60 s the tracker on a weaker layer 60 ms after the kicks
    hop = 0.01
    env = np.zeros(int(125.0 / hop))

    def put(ts, v):
        i_ = np.round(np.asarray(ts) / hop).astype(int)
        i_ = i_[(i_ >= 0) & (i_ < len(env))]
        env[i_] = np.maximum(env[i_], v)
    intro = grid < 20.0
    on_b = np.where(intro, grid + 0.045, grid)
    sixs = np.sort(np.concatenate([on_b[~intro] + q * spb / 4 for q in (1, 2, 3)]))
    orn = rng.uniform(2.0, 20.0, 80)
    swell2 = grid[(grid >= 40.0) & (grid < 60.0)] + 0.06
    put(on_b, 1.0)
    put(sixs, 0.4)
    put(orn, 0.3)
    put(swell2, 0.6)
    a_p = types.SimpleNamespace(onsets=np.sort(np.concatenate([on_b, sixs, orn, swell2])), flux=env, hop_s=hop)
    tr = on_b + rng.uniform(-0.003, 0.003, len(grid))
    tr[(grid >= 40.0) & (grid < 60.0)] += 0.06
    info_p: dict = {}
    got_p = CS.studio_beats(a_p, 120.0, tr, info_p) if CS.studio_grid(a_p, 120.0) else None
    if got_p is None:
        fails.append("studio grid: a studio band's song with an intro off its grid not taken for a studio band's")
    else:
        kept_ = np.array([np.abs(got_p - t).min() for t in tr[intro]])
        rest_ = np.array([np.abs(grid - t).min() for t in got_p[got_p > 21.0]])
        if kept_.max() > 1e-6 or rest_.max() > 0.004 or "as tracked in 0:0" not in str(info_p.get("studio_grid")):
            fails.append(f"studio grid: an intro off the rest's grid not kept as tracked (its beats {kept_.max() * 1000:.0f} ms "
                         f"off theirs), or the rest off the grid ({rest_.max() * 1000:.0f} ms): {info_p.get('studio_grid')}")
    # a quiet intro at a tempo of its own (133 BPM, its soft hits on its beats, too faint for a part off the
    # grid): as tracked; a tracker that wavers around the grid's beat for 16 beats (three short, one long: 4%
    # fast by their median): on the grid
    env3 = np.zeros(int(125.0 / hop))

    def put3(ts, v):
        i_ = np.round(np.asarray(ts) / hop).astype(int)
        i_ = i_[(i_ >= 0) & (i_ < len(env3))]
        env3[i_] = np.maximum(env3[i_], v)
    song_b = grid[16:]
    intro_b = song_b[0] - 0.45 * np.arange(16, 0, -1)
    six3 = np.sort(np.concatenate([song_b + q * spb / 4 for q in (1, 2, 3)]))
    put3(intro_b, 0.25)
    put3(song_b, 1.0)
    put3(six3, 0.4)
    a_t = types.SimpleNamespace(onsets=np.sort(np.concatenate([intro_b, song_b, six3])), flux=env3, hop_s=hop)
    tr3 = np.concatenate([intro_b, song_b]) + rng.uniform(-0.003, 0.003, len(intro_b) + len(song_b))
    w0 = 16 + 100
    tr3[w0:w0 + 16] += np.cumsum(np.tile([-0.04, -0.04, -0.04, 0.13], 4)) * spb
    info_t: dict = {}
    got_t = CS.studio_beats(a_t, 120.0, tr3, info_t) if CS.studio_grid(a_t, 120.0) else None
    if got_t is None:
        fails.append("studio grid: a studio band's song with an intro at a tempo of its own not taken for a studio band's")
    else:
        kept_t = max(float(np.abs(got_t - t).min()) for t in tr3[:16])
        rest_t = max(float(np.abs(grid - t).min()) for t in got_t[got_t > song_b[0] - 0.1])
        if kept_t > 1e-6 or rest_t > 0.004 or "as tracked in 0:0" not in str(info_t.get("studio_grid")):
            fails.append(f"studio grid: an intro at a tempo of its own not kept as tracked ({kept_t * 1000:.0f} ms off), or "
                         f"a wavering tracker or the rest off the grid ({rest_t * 1000:.0f} ms): {info_t.get('studio_grid')}")
    if not fails:
        print("studio grid: a studio band's slips (a late layer, half a beat after a break, a wavering tracker) on its "
              "grid, its sounds' densest place, an intro off it or at a tempo of its own kept as tracked, no grid for "
              "a drifting band or (its onset strength not known) a part at another tempo")
    return fails


def tempo_map_file_checks(wav: Path, tmp: Path) -> list[str]:
    """A new song with a tempo map (fit_tempo_map, made up here: 120 BPM, then 121 from beat 60 while the drums
    keep 120) written in v4 (AudioData.dat's regions) and in v3 (each level's bpmEvents, and BPMInfo.dat as the
    official editor keeps them), read back by bsmap: the map's tempos, every block at the same moment in both
    and in the v3 song by either record, the report's tempo map, nothing for check.py to complain about (every
    block still on its drum hit) and the preview; a v2 song gets no map (its levels would carry it as BPM
    events not every game version and tool reads)."""
    import contextlib
    import io
    fails = []
    real, asked, songs = create_song.fit_tempo_map, [], {}

    def made_up(beats, bpm, a, end_s, bar=0, first=None, keep=False):
        asked.append(bpm)
        return [(0.0, 30.0, 0.0, 60.0), (30.0, float(end_s), 60.0, round(60.0 + (float(end_s) - 30.0) * 121.0 / 60.0, 6))]
    try:
        create_song.fit_tempo_map = made_up
        for fmt in ("v4", "v3", "v2"):
            out_ = tmp / f"tempo-map-{fmt}"
            out_.mkdir()
            n_asked, buf = len(asked), io.StringIO()
            with contextlib.redirect_stdout(buf):
                create_song.main([str(wav), "--out", str(out_), "--seed", "1", "--format", fmt, "--difficulties", "Normal,Hard"])
            text = buf.getvalue()
            i = text.find('{\n "title"')
            report = json.JSONDecoder().raw_decode(text[i:])[0] if i >= 0 else {}
            song_ = songs[fmt] = load_song(next(out_.iterdir()))
            maps = (report.get("grid") or {}).get("tempo_map") or []
            if fmt == "v2":
                if len(asked) > n_asked or maps or song_.regions or (song_.folder / "BPMInfo.dat").exists():
                    fails.append("tempo map: a v2 song got one (its levels would carry it as BPM events not every game "
                                 "version and tool reads)")
                continue
            tempos = [round((r[3] - r[2]) / (r[1] - r[0]) * 60.0, 2) for r in song_.regions]
            if tempos != [120.0, 121.0] or len(maps) != 2 or not maps[1].endswith("121.00 BPM"):
                fails.append(f"tempo map ({fmt}): read back as {tempos}, the report's {maps}")
            if fmt == "v4":
                ad = json.loads((song_.folder / "AudioData.dat").read_text(encoding="utf-8"))
                if len(ad.get("bpmData", [])) != 2:
                    fails.append(f"tempo map (v4): AudioData.dat holds {len(ad.get('bpmData', []))} regions, not 2")
            else:
                for lv in song_.levels:
                    ev = [(round(float(e["b"]), 3), round(float(e["m"]), 2)) for e in lv.raw.get("bpmEvents", [])]
                    late = [n for n in lv.notes if abs(song_.beat_to_sec(n.b) - n.t) > 0.001]
                    if ev != [(0.0, 120.0), (60.0, 121.0)] or late:
                        fails.append(f"tempo map (v3, {lv.difficulty}): bpmEvents {ev}; {len(late)} blocks at another "
                                     f"moment by BPMInfo.dat than by them")
            with contextlib.redirect_stdout(io.StringIO()):
                bad = check.main([str(song_.folder), "--json"])
            if bad != 0:
                fails.append(f"tempo map ({fmt}): check.py reports problems (blocks off their drum hits?)")
            fails += preview_checks(song_, fmt)
        t4 = {lv.difficulty: sorted(round(n.t, 3) for n in lv.notes) for lv in songs["v4"].levels}
        t3 = {lv.difficulty: sorted(round(n.t, 3) for n in lv.notes) for lv in songs["v3"].levels}
        if sorted(t4) != sorted(t3) or any(len(t4[d]) != len(t3[d]) or any(abs(x - y) > 0.002 for x, y in zip(t4[d], t3[d]))
                                           for d in t4):
            fails.append("tempo map: the v4 and v3 songs' blocks are not at the same moments")
    finally:
        create_song.fit_tempo_map = real
    print("tempo map files: v4 AudioData, v3 bpmEvents and BPMInfo.dat read back at the same moments, none for v2"
          if not fails else "tempo map files: FAILED")
    return fails


def music_phase_checks() -> list[str]:
    """create_song.music_phase numbers the music's beats by counting them (beat_count): a part at another tempo (a
    120 -> 126 -> 120 song, a 96 BPM chorus in a 120 BPM song) keeps every grid beat on the music's, a half-beat slip
    of the tracker for a few bars gains no beat; and the kick's gap to the tracked beats is taken around where
    most are and wrapped: a kick half a beat off, a little early or late each time, keeps every window."""
    import types
    import create_song as CS
    fails = []
    hop = 0.01

    def run(segs, kick_off=0.0, slip=None, jit=0.0):
        beats, t = [], 2.0
        for dur, tempo in segs:
            for _ in range(int(round(dur * tempo / 60.0))):
                beats.append(t)
                t += 60.0 / tempo
        beats = np.array(beats)
        trk = beats.copy()
        if slip:
            trk[(trk >= slip[0]) & (trk < slip[1])] += 0.25
        a = types.SimpleNamespace(hop_s=hop, flux_low=np.zeros(int((t + 3) / hop)))
        rng = np.random.default_rng(7)
        for x in beats:
            a.flux_low[int(round((x + kick_off + rng.uniform(-jit, jit)) / hop))] = 1.0
        rows = CS.music_phase(trk, 120.0, a, (beats[0], beats[-1]))
        nums = [K - int(np.argmin(np.abs(beats - sec))) for K, sec in rows]
        return len(rows), len(set(nums))
    for name, segs, kw in (("a part 5% faster", [(30, 120), (40, 126), (30, 120)], {}),
                           ("a 96 BPM chorus", [(30, 120), (30, 96), (30, 120)], {}),
                           ("a step to 124 BPM", [(40, 120), (60, 124)], {}),
                           ("the tracker half a beat late for 8 s", [(80, 120)], {"slip": (40.0, 48.0)})):
        n, ways = run(segs, **kw)
        if not n or ways != 1:
            fails.append(f"music's beat: {name}: its beats numbered {ways} ways against the music's ({n} samples)")
    n_off, _ = run([(80, 120)], kick_off=0.25, jit=0.012)
    n_on, _ = run([(80, 120)], jit=0.012)
    if n_off < n_on:
        fails.append(f"music's beat: a kick half a beat off the tracked beats left {n_on - n_off} windows out")
    print("music's beat: numbered by counting it through a part at another tempo and a tracker's slip; a kick half "
          "a beat off kept" if not fails else "music's beat: FAILED")
    return fails


def tempo_change_checks() -> list[str]:
    """A song that changes tempo (beat_model.tempo_stretches, audio.track_beats' stretches): where the model's
    beats keep another steady tempo for 16 beats or more the beat is tracked at that tempo there (a click
    track 120 BPM, a stretch at 96, back to 120: every click on the tracked beat), kept where it lands better
    on the hits; a stretch in a simple ratio whose beats the song's own beat holds (2:1, 3:2: another level of
    the same beat), a short one, a wandering one and one at no song's tempo are no tempo change; one near a
    simple ratio that drifts across the song's beats (a medley's part at 103 BPM in a 158 BPM song) is; a beat
    the model misses where the tempo turns is no wander, nor one in five it misses in the stretch."""
    import types
    import audio
    import beat_model as BM
    fails = []
    hop = 0.01
    clicks = list(np.arange(0.5, 30.0, 0.5)) + list(np.arange(30.0, 55.0, 0.625)) + list(np.arange(55.0, 80.0, 0.5))
    a = types.SimpleNamespace(hop_s=hop, flux=np.zeros(int(81.0 / hop)))
    for t in clicks:
        a.flux[int(round(t / hop))] = 1.0
    bt = np.array(clicks, float)
    got = BM.tempo_stretches(bt, 0.5)
    if len(got) != 1 or abs(got[0][2] - 0.625) > 0.01 or abs(got[0][0] - 30.0) > 1.5 or abs(got[0][1] - 55.0) > 1.5:
        fails.append(f"tempo changes: the slower stretch not found: {got}")
    plain = audio.track_beats(a, 120.0, prior=bt)
    moved = audio.track_beats(a, 120.0, prior=bt, stretches=got)
    def on(beats):
        g = np.asarray(beats)
        return float(np.mean([np.min(np.abs(g - c)) <= 0.03 for c in clicks if 31 <= c <= 54]))
    if on(moved) < 0.95 or on(moved) <= on(plain):
        fails.append(f"tempo changes: the beat not tracked at the slower tempo there ({on(plain):.0%} -> {on(moved):.0%})")
    if BM.onset_fit(a, moved, 30.0, 55.0) < BM.TEMPO_BETTER * BM.onset_fit(a, plain, 30.0, 55.0) and on(plain) < 0.9:
        fails.append("tempo changes: the beat at the slower tempo does not land better on the hits")
    # (a beat the model misses where the tempo turns, or adds: still the stretch)
    gap = np.delete(bt, np.searchsorted(bt, 30.0) + 1)
    if len(BM.tempo_stretches(gap, 0.5)) != 1:
        fails.append("tempo changes: a missed beat where the tempo turns hid the stretch")
    # (a beat the model adds in the stretch every ten: still the stretch, at its tempo)
    extra = np.array(sorted(list(bt) + [30.0 + 0.625 * k + 0.3 for k in range(2, 38, 10)]))
    got_x = BM.tempo_stretches(extra, 0.5)
    if len(got_x) != 1 or abs(got_x[0][2] - 0.625) > 0.003:
        fails.append(f"tempo changes: a stretch with a beat the model added every ten beats not found at its tempo: {got_x}")
    # (one beat in five the model misses in the stretch: still the stretch, at its tempo)
    holes = np.array([t for t in bt if not (30.0 < t < 55.0 and int(round((t - 30.0) / 0.625)) % 5 == 4)])
    got5 = BM.tempo_stretches(holes, 0.5)
    if len(got5) != 1 or abs(got5[0][2] - 0.625) > 0.01:
        fails.append(f"tempo changes: a stretch whose beats the model misses one in five not found: {got5}")

    def changes(beats, grid):
        """The stretches on_beat tries: tempo_stretches less those the song's own beat (grid: as tracked from its
        onsets alone, here steady at 120 BPM) holds (another_level)."""
        return [s for s in BM.tempo_stretches(beats, 0.5) if not BM.another_level(s, beats, 0.5, grid)]
    steady, off = np.arange(0.5, 99.0, 0.5), np.arange(0.75, 99.0, 0.5)
    # no tempo change: twice as slow, 3:2 (the song's beat holds their beats, also one tracked half a beat off the
    # music's), a short stretch, a wandering one
    for name, seg, grid in (("twice as slow", np.arange(30.0, 55.0, 1.0), steady), ("3:2", np.arange(30.0, 55.0, 0.75), steady),
                            ("twice as slow, the beat half a beat off", np.arange(30.0, 55.0, 1.0), off),
                            ("short", np.arange(30.0, 36.0, 0.625), steady)):
        b2 = np.array(sorted(list(np.arange(0.5, 30.0, 0.5)) + list(seg) + list(np.arange(seg[-1] + 0.5, 80.0, 0.5))))
        if changes(b2, grid):
            fails.append(f"tempo changes: a stretch {name} taken for a tempo change: {changes(b2, grid)}")
    # a tempo change near 3:2 whose beats drift across the song's half beats (0.655 of its tempo): one
    drift = np.arange(30.0, 64.0, 0.5 / 0.655)
    b4 = np.array(sorted(list(np.arange(0.5, 30.0, 0.5)) + list(drift) + list(np.arange(drift[-1] + 0.5, 95.0, 0.5))))
    if len(changes(b4, steady)) != 1:
        fails.append(f"tempo changes: a part at 0.655 of the song's tempo, its beats off the song's half beats, not "
                     f"taken for a tempo change: {BM.tempo_stretches(b4, 0.5)}")
    # the model's beat by the share of its spacings on the song's beat where their median, a whole 0.02 s frame
    # off, misses it (a medley at 158 BPM with slower parts: 63% of them on its beat, the median 0.40 s for 0.38);
    # not where the model hears the song's beat only half the time
    rng2 = np.random.default_rng(5)
    for share, want in ((63, 1.0), (52, None)):
        sp = [0.38] * (share - 23) + [0.40] * 23 + [0.46] * ((100 - share) // 2) + [0.58] * (100 - share - (100 - share) // 2)
        rng2.shuffle(sp)
        fit, ratio = BM.model_fit(np.cumsum([1.0] + sp), 158.0)
        if fit != want:
            fails.append(f"tempo changes: a model with {share}% of its spacings on a 158 BPM beat (their median 0.40 s) "
                         f"{'not used' if want else 'used'}: fit {fit}, ratio {ratio:.3f}")
    # a stretch at no tempo a song's beat is tracked at (beats 0.12 s apart in a noisy intro): none
    blip = np.arange(30.0, 33.0, 0.122)
    b5 = np.array(sorted(list(np.arange(0.5, 30.0, 0.5)) + list(blip) + list(np.arange(blip[-1] + 0.5, 80.0, 0.5))))
    if BM.tempo_stretches(b5, 0.5):
        fails.append(f"tempo changes: beats 0.12 s apart taken for a tempo change: {BM.tempo_stretches(b5, 0.5)}")
    rng = np.random.default_rng(3)
    wander = 30.0 + np.cumsum(0.62 * (1 + rng.uniform(-0.2, 0.2, 40)))
    b3 = np.array(sorted(list(np.arange(0.5, 30.0, 0.5)) + list(wander) + list(np.arange(wander[-1] + 0.5, 90.0, 0.5))))
    if BM.tempo_stretches(b3, 0.5):
        fails.append(f"tempo changes: a wandering stretch taken for a tempo change: {BM.tempo_stretches(b3, 0.5)}")
    # a model counting two eighths of a 6/8 song's dotted beat (its beat 2/3 of the song's, bars of three of its
    # beats): the song's beats are its bars' first beats and the middles a beat and a half after them
    m_bt = 1.0 + np.arange(30) * (0.6 * 2 / 3)
    m_db = m_bt[::3]
    th = [round(float(x), 3) for x in BM.three_halves(m_bt, m_db)]
    want = [round(1.0 + 0.6 * k, 3) for k in range(len(th))]
    if th != want or len(th) != 20:
        fails.append(f"tempo changes: a 6/8 song's beats from a model counting its eighths in twos wrong: {th[:6]}")
    print("tempo changes: a stretch at another steady tempo tracked at it; another level of the beat, a short or a "
          "wandering stretch no tempo change; a dotted beat counted in two eighths" if not fails else "tempo changes: FAILED")
    return fails


def beat_model_checks(tmp: Path) -> list[str]:
    """The beat model's beats (beat_model, optional; faked here): where the song's strongest onsets
    are its off-beats the plain tracker sits half a beat off, and with the model's beats as its prior
    on the beat (the report says so), also when the model counts twice as fast, and where it follows
    another layer or counts sixteenths for a while (the beat carried across); a beat already on the
    model's beats stays where its onsets are; check.py's grid is the same beat (the model's cached
    beats); a model hearing another beat (3:2) or none leaves the beat as tracked; the model's downbeats set the
    bars' beat 1 (after a moves file's bar line, before the bass drum's guess; not on a mapper's grid);
    its results kept in the cache by recording, another model's ignored."""
    import audio
    import beat_model as BM
    import create_song
    import soundfile as sf
    import vocals as V
    from placement import model_bar, music_bar
    fails = []
    y, true = offbeat_track()
    wav = tmp / "Self Test - Off Beat.wav"
    sf.write(str(wav), y, SR)
    a = audio.analyze(wav)
    true = np.asarray(true)

    def on_half(g):
        g = np.asarray(g, float)
        j = np.searchsorted(g, true[4:-4])
        ok = (j >= 1) & (j < len(g))
        fr = (true[4:-4][ok] - g[j[ok] - 1]) / (g[j[ok]] - g[j[ok] - 1])
        return float(np.mean(np.minimum(fr, 1 - fr) < 0.12)), float(np.mean(np.abs(fr - 0.5) < 0.12))
    plain = audio.track_beats(a, BPM)
    if on_half(plain)[1] < 0.8:
        fails.append(f"beat model: the off-beat loop not heard off the beat by the plain tracker {on_half(plain)} (test broken)")
    model = (true + 0.02, true[::4] + 0.02)                 # (the model's beats a little after the onsets, as it hears them)
    real_beats, real_avail = BM.beats, BM.available
    try:
        BM.beats = lambda src: model
        info = {}
        got = create_song.on_model_beat(a, wav, BPM, plain, info)
        if on_half(got)[0] < 0.9 or "half a beat off" not in str((info.get("beat_model") or {}).get("note")) \
                or getattr(a, "model_downbeats", None) is None:
            fails.append(f"beat model: the off-beat loop not moved onto the model's beat {on_half(got)}: {info.get('beat_model')}")
        # a beat already on the model's beats keeps its own place, on the onsets
        on = audio.track_beats(a, BPM, prior=true)
        again = create_song.on_model_beat(a, wav, BPM, on, {})
        moved = np.abs(np.asarray(again)[:, None] - np.asarray(on)[None, :]).min(axis=1)
        if float(np.median(moved)) > 0.008:
            fails.append(f"beat model: a beat already on the model's beats moved {float(np.median(moved)) * 1000:.0f} ms")
        # a model counting twice as fast (its beats on the beats and half beats alike): its every other beat from
        # its bars' first, the grid's beats, pull the beat onto the music's
        half = 60.0 / BPM / 2
        fast = np.sort(np.concatenate([true, true + half])) + 0.02
        BM.beats = lambda src: (fast, true[::4] + 0.02)
        info = {}
        got = create_song.on_model_beat(a, wav, BPM, plain, info)
        if on_half(got)[0] < 0.9 or "twice as fast" not in str((info.get("beat_model") or {}).get("counts")):
            fails.append(f"beat model: a model counting twice as fast left the beat to chance {on_half(got)}: "
                         f"{info.get('beat_model')}")
        # ... that follows another layer of the music for 7 s (its beats and downbeats a sixteenth early there) and
        # counts uneven sixteenths for 5 s (its downbeats a sixteenth late there): the first left out, the beat
        # carried across both from the stretches around them, on the music's beat there too
        sx = half / 2
        lay = fast.copy()
        lay[(lay >= 14.0) & (lay < 21.0)] -= sx
        six = np.arange(round((26.0 - true[0]) / sx), round((31.0 - true[0]) / sx))
        lay = np.sort(np.concatenate([lay[(lay < 26.0) | (lay >= 31.0)], true[0] + 0.02 + sx * six[six % 5 != 4]]))
        dn = true[::4] + 0.02
        dn = np.where((dn >= 14.0) & (dn < 21.0), dn - sx, np.where((dn >= 26.0) & (dn < 31.0), dn + sx, dn))
        BM.beats = lambda src: (lay, dn)
        info = {}
        got = np.asarray(create_song.on_model_beat(a, wav, BPM, plain, info), float)
        part = true[((true >= 14.0) & (true < 21.0)) | ((true >= 26.0) & (true < 31.0))]
        off = float(np.median(np.abs(got[None, :] - part[:, None]).min(axis=1)))
        left = str((info.get("beat_model") or {}).get("left_out"))
        if on_half(got)[0] < 0.9 or off > 0.03 or "0:1" not in left:
            fails.append(f"beat model: a model following another layer or counting sixteenths for a while moved the beat "
                         f"off the music's there ({off * 1000:.0f} ms, {on_half(got)}): {info.get('beat_model')}")
        # the checks judge a level's timing on the same beat: the recording's tracked beat on the model's beats
        # when the model heard it already (its cached beats), as tracked when it did not
        import timing as TM
        real_cached = BM.cached
        try:
            BM.cached = lambda src: model
            music = TM.Music(a)
            music.src = wav
            judged = TM.Grid(music).beats
            BM.cached = lambda src: None
            unheard = TM.tracked_beat(a, wav)[1]
        finally:
            BM.cached = real_cached
        if on_half(judged)[0] < 0.9 or on_half(unheard)[1] < 0.8:
            fails.append(f"beat model: check.py's grid not on the beat the build used {on_half(judged)}, or moved "
                         f"without the model's beats {on_half(unheard)}")
        # a model whose beat wavers between the song's and twice it (no level of it holds): its downbeats, on the
        # music's beats, still pull the beat onto them
        per = 60.0 / BPM
        sp = [0.4, 0.6, 0.45, 0.55, 1.0, 1.0] * (len(true) // 4)    # (its median 0.55-0.6 of a beat: no level)
        waver = np.asarray(true[0] + 0.02 + per * np.concatenate([[0.0], np.cumsum(sp)]))
        waver = waver[waver < true[-1] + 0.1]
        BM.beats = lambda src: (waver, true[::4] + 0.02)
        info = {}
        got = create_song.on_model_beat(a, wav, BPM, plain, info)
        if on_half(got)[0] < 0.9 or "moved onto them" not in str((info.get("beat_model") or {}).get("note")):
            fails.append(f"beat model: a model whose beat wavers left the beat half a beat off its downbeats "
                         f"{on_half(got)}: {info.get('beat_model')}")
        # a model counting two eighths of a 6/8 song's dotted beat (3:2, bars of three of its beats): its bars'
        # first beats and the beats a beat and a half after them pull the beat onto the music's
        m_bt = true[0] + 0.02 + np.arange(int((true[-1] - true[0]) / (per / 1.5))) * (per / 1.5)
        BM.beats = lambda src: (m_bt, m_bt[::3])
        info = {}
        got = create_song.on_model_beat(a, wav, BPM, plain, info)
        if on_half(got)[0] < 0.9 or "6/8" not in str((info.get("beat_model") or {}).get("counts")):
            fails.append(f"beat model: a model counting a dotted beat in two eighths left the beat off it {on_half(got)}: "
                         f"{info.get('beat_model')}")
        # a model hearing another beat (3:2 in bars of four), or no model: the beat as tracked
        BM.beats = lambda src: (np.arange(1.0, 38.0, 60.0 / BPM / 1.5), np.arange(1.0, 38.0, 4 * 60.0 / BPM / 1.5))
        info = {}
        if not np.array_equal(create_song.on_model_beat(a, wav, BPM, plain, info), plain) \
                or "another beat" not in str(info.get("beat_model")) or getattr(a, "model_downbeats", None) is not None:
            fails.append(f"beat model: a model hearing another beat used (its beat or its bars): {info.get('beat_model')}")
        BM.beats = lambda src: None
        BM.available = lambda: False
        info = {}
        if not np.array_equal(create_song.on_model_beat(a, wav, BPM, plain, info), plain) \
                or "not installed" not in str(info.get("beat_model")):
            fails.append(f"beat model: without the model the beat changed: {info.get('beat_model')}")
    finally:
        BM.beats, BM.available = real_beats, real_avail
    # the model's downbeats: the bars' beat 1, after a moves file's bar line, not on a mapper's grid
    g = np.arange(0.0, 40.0, 0.5)
    if model_bar(g, g[2::4] + 0.02) != 2 or model_bar(g, g[2::4][:5]) is not None \
            or model_bar(g, np.concatenate([g[2::8], g[0::8]])) is not None:
        fails.append("beat model: the bars' beat 1 from its downbeats wrong")
    if music_bar(a, g, [], downbeats=g[3::4])[0] != 3 or "downbeats" not in music_bar(a, g, [], downbeats=g[3::4])[2] \
            or music_bar(a, g, [float(g[5])], downbeats=g[3::4])[0] != 1 \
            or "downbeats" in music_bar(a, g, [], mapper_grid=True, downbeats=g[3::4])[2]:
        fails.append("beat model: the bars' beat 1 not taken from the bar line first, then the downbeats")
    # kept in the cache by recording; another model's ignored
    real_dir, real_avail = V.cache_dir, BM.available
    try:
        V.cache_dir = lambda: tmp / "beat-cache"
        BM.available = lambda: False
        (tmp / "beat-cache").mkdir(exist_ok=True)
        key = V._key_of(wav)
        np.savez(tmp / "beat-cache" / f"{key}.beats.npz", beats=true, downbeats=true[::4], model=BM.MODEL)
        got = BM.beats(wav)
        if got is None or not np.allclose(got[0], true) or BM.cached(wav) is None:
            fails.append("beat model: its kept beats not read back")
        np.savez(tmp / "beat-cache" / f"{key}.beats.npz", beats=true, downbeats=true[::4], model="another model")
        if BM.beats(wav) is not None:
            fails.append("beat model: another model's kept beats used")
        # the checks' look-up (cached) never runs the model, even where it could: another model's beats are none
        # (until 1.9.0 it ran this model then, and a check judged on beats the build never used)
        BM.available = lambda: True
        ran = []
        real_beats = BM.beats
        BM.beats = lambda src: ran.append(src) or (true, true[::4])
        try:
            if BM.cached(wav) is not None or ran:
                fails.append("beat model: the checks' look-up ran the model on a song kept with another model's beats")
        finally:
            BM.beats = real_beats
    finally:
        V.cache_dir, BM.available = real_dir, real_avail
    print("beat model: an off-beat loop moved onto the model's beat (also by the downbeats of a model whose beat "
          "wavers, and by a 6/8 model's dotted beat), a beat on it left on its onsets, another beat or no model left "
          "as tracked, the bars' beat 1 from its downbeats, kept by recording" if not fails
          else "beat model: FAILED")
    return fails


def bar_line_checks(wav: Path) -> list[str]:
    """The music's bar lines a moves file gives (figures.bar_lines, placement.music_bar): read and
    checked (a time it cannot read, changes without a bar line); moved with the audio's lead-in like
    the sections; a bar line on another beat than the music's own guess sets the bars (the report says
    so) and the time sections' figures start on it; where the bars change, the longest part's bars,
    the others named in a note; a bar line between the grid's beats noted."""
    import contextlib
    import io
    import audio
    import create_song
    import figures as FG
    import numpy as np
    from placement import bar_phase, music_bar
    fails = []
    if FG.bar_lines({"bar_line": "0:12.5", "bar_changes": ["1:00", 30]}) != [12.5, 30.0, 60.0] or FG.bar_lines(None):
        fails.append("bar lines: not read in order")
    errs = FG.check_moves({**DANCE_WORDS_MOVES, "bar_line": "0:x"})
    if not any("bar_line" in e for e in errs):
        fails.append(f"bar lines: a time it cannot read not reported: {errs}")
    errs = FG.check_moves({**DANCE_WORDS_MOVES, "bar_changes": ["0:30"]})
    if not any("need a bar_line" in e for e in errs):
        fails.append(f"bar lines: changes without a bar line not reported: {errs}")
    if any("bar" in e for e in FG.check_moves({**DANCE_WORDS_MOVES, "bar_line": "0:12.50", "bar_changes": ["0:40"]})):
        fails.append("bar lines: a good bar line reported")
    sh = create_song.shift_moves({"figures": {}, "bar_line": "0:12.50", "bar_changes": ["0:40.00"]}, 1.5)
    if (sh or {}).get("bar_line") != "0:14.00" or (sh or {}).get("bar_changes") != ["0:41.50"]:
        fails.append(f"bar lines: not moved with the audio's lead-in: {sh}")
    a = audio.analyze(wav)
    beats = audio.track_beats(a, BPM)
    own = bar_phase(a, beats)
    k = next(i for i in range(20, 40) if i % 4 == (own + 1) % 4)  # (a beat 1 the music's own guess does not take)
    got, notes, src = music_bar(a, beats, [float(beats[k])])
    if got != k % 4 or notes or "bar line" not in src:
        fails.append(f"bar lines: the bar line's beat not taken ({got}, beat {k % 4}, from {src}): {notes}")
    # the bars change: the part that lasts longest keeps its bars, the other is named
    k2 = next(i for i in range(60, 80) if i % 4 == (k + 2) % 4)
    got, notes, _ = music_bar(a, beats, [float(beats[k]), float(beats[k2])])
    if got != k2 % 4 or not any("bars change" in n_ for n_ in notes):
        fails.append(f"bar lines: where the bars change, not the longest part's ({got}, {k2 % 4}): {notes}")
    got, notes, _ = music_bar(a, beats, [float(beats[k] + beats[k + 1]) / 2])
    if not any("between the beats" in n_ for n_ in notes):
        fails.append(f"bar lines: a bar line between the beats not noted: {notes}")
    # (at the first beat a beat is still one beat long: a bar line a fifth of a beat from it is no note)
    got, notes, _ = music_bar(a, beats, [float(beats[0]) + 0.2 * float(beats[1] - beats[0])])
    if any("between the beats" in n_ for n_ in notes):
        fails.append(f"bar lines: a bar line near the first beat taken for one between the beats: {notes}")
    # a bar line between two beats goes to the one the beat model's downbeats fall on, not the nearest; one
    # on a beat the model clearly puts elsewhere stays, noted
    bts = np.asarray(beats, dtype=float)
    db = bts[(np.arange(len(bts)) % 4) == (k + 1) % 4]
    mid = float(bts[k]) + 0.45 * float(bts[k + 1] - bts[k])    # (nearer beat k, the model's beat 1 is k + 1)
    got, notes, _ = music_bar(a, beats, [mid], downbeats=db)
    if got != (k + 1) % 4 or not any("downbeats fall" in n_ for n_ in notes):
        fails.append(f"bar lines: a bar line between the beats not put on the model's beat 1 ({got}, {(k + 1) % 4}): {notes}")
    got, notes, _ = music_bar(a, beats, [mid], downbeats=None)
    if got != k % 4:
        fails.append(f"bar lines: a bar line between the beats with no model not on the nearest beat ({got}, {k % 4})")
    got, notes, _ = music_bar(a, beats, [float(bts[k])], downbeats=db)
    if got != k % 4 or not any("hears beat 1 1 beat after" in n_ for n_ in notes):
        fails.append(f"bar lines: a bar line the model puts a beat later not kept and noted ({got}, {k % 4}): {notes}")
    # a whole build: the report's bars and the time sections' figures from the bar line
    t1 = float(beats[k])
    moves = {**DANCE_WORDS_MOVES, "bar_line": f"0:{t1:05.2f}",
             "sections": [{"from": "0:00", "to": "1:10", "figures": ["open"], "about": "the rest"}]}
    info = {}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        lv = create_song.build_levels(wav, ["Expert"], bpm=BPM, seed=1, title="Self Test", artist="Self Test",
                                      a=audio.analyze(wav), choreo=moves, info=info)[4]["Expert"]
    if info.get("bar_starts_on_beat") != k % 4 or "moves file" not in str(info.get("bars_from")):
        fails.append(f"bar lines: the build's bars not from the moves file's bar line: "
                     f"{info.get('bar_starts_on_beat')} {info.get('bars_from')}")
    # (the part dances "open" and, mixed in, "dip": both put their first pose low, "open" in the outer
    # lanes and "dip" in the middle ones, either way up; their second count is higher or a hand alone)
    spb = 60.0 / BPM
    bar_ts = [t1 + 4 * spb * j for j in range(-1, 5)]
    pairs = [[n for n in lv.notes if abs(n.t - t) <= 0.03 and n.c in (0, 1)] for t in bar_ts]
    pairs = [[min((n for n in p_ if n.c == c), key=lambda n: n.y) for c in (0, 1)]    # (a hand's stack: its lowest)
             for p_ in pairs if len({n.c for n in p_}) == 2]
    firsts = [p_ for p_ in pairs if all(n.y == 0 for n in p_) and {n.x for n in p_} in ({0, 3}, {1, 2})]
    if len(pairs) < 4 or len(firsts) < len(pairs):
        fails.append(f"bar lines: the time sections' figures not danced from the bar line: "
                     f"{[[(n.c, n.x, n.y, n.d) for n in p_] for p_ in pairs]}")
    print("bar lines: read, checked and moved with the audio; the moves file's bar line sets the bars and the "
          "figures' counts; where the bars change the longest part's" if not fails else "bar lines: FAILED")
    return fails


def dance_word_checks(wav: Path) -> list[str]:
    """Moves danced on their words and the body's moves (figures.py, music_walls.body_walls): a pose's
    body mark read, written back and mirrored; where the lyrics sing a section's words (the aligner's
    sure words, else the line's times; never across two lines); a file's mistakes and notes (a time
    and words both, no sections, a mark its own blocks leave no wall for); bars planned from the beat
    the words are sung on, every place the same way, their figures nowhere else; walls to lean and
    crouch with the dance (none in a block's way, on Easy and Normal only where no block comes,
    crouches from Hard, an accent wall making way); words never sung or no lyrics: their figures danced
    nowhere, and a bar repeating a worded bar's music not copying its dance; and a whole build: the move on
    its words the same way at every place, the walls of its leans on the other side."""
    import contextlib
    import io
    import random
    import audio
    import figures as FG
    import music_walls as MW
    from bsmap import Note, wall_covers
    from choreo import bar_times
    fails = []
    # a pose's body mark
    if FG.parse_body("....|....|.dD.|v") != "down" or FG.parse_pose("....|....|.dD.|v") != FG.parse_pose("....|....|.dD.") \
            or FG.parse_body("....|....|.dD.") is not None or FG.parse_pose("....|....|....|<") != {} \
            or FG.parse_body("....|....|....|<") != "left":
        fails.append("dance words: a pose's body mark not read apart from its blocks")
    try:
        FG.parse_pose("....|....|.dD.|x")
        fails.append("dance words: a body mark other than <, > or v was read")
    except ValueError:
        pass
    f = FG.figure_from_spec("sw", DANCE_WORDS_MOVES["figures"]["side_sway"])
    if f.body != {0.0: "left", 4.0: "right"} or f.variant(True, False).body != {0.0: "right", 4.0: "left"} \
            or f.variant(False, True).body != f.body or FG.pose_str(f.poses[0][1], f.body[0.0]) != "....|z...|.Z..|<":
        fails.append(f"dance words: a figure's body moves not kept, mirrored or written back: {f.body}")
    # where the lyrics sing the words: the aligner's time where it is sure, else the line's own (its words
    # spread over it, as far as the end of the aligner's last word of it: 23.0 s); any case and punctuation;
    # never across two lines
    lyr = [(10.0, "Dolo vani, sema!", 13.0), (20.0, "ke ru dolo vani", 24.0), (30.0, "dolo", 31.0), (31.0, "vani", 32.0)]
    words = [{"t": 10.21, "end": 10.5, "word": "Dolo", "line": 0, "k": 0, "score": 0.9},
             {"t": 22.7, "end": 23.0, "word": "dolo", "line": 1, "k": 2, "score": 0.1}]
    got = FG.word_anchors("dolo vani", lyr, words)
    if got != [(10.21, True), (21.5, False)]:
        fails.append(f"dance words: the words' places in the lyrics wrong: {got}")
    if FG.word_anchors("tuma", lyr, words) or FG.word_anchors("dolo vani", [], None):
        fails.append("dance words: words the lyrics never sing were found")
    # the report marks a place whose first word is sung about half a beat from a beat ('^': a pickup, whose
    # dance starts on the beat before or after as the word's exact time decides), '~' one placed by the line
    import create_song as CS_
    rep = CS_.words_report({"sections": [{"words": "dolo vani", "figures": ["a"]}]},
                           [{"sid": 0, "anchor": 10.03, "sure": True}, {"sid": 0, "anchor": 22.24, "sure": True},
                            {"sid": 0, "anchor": 30.5, "sure": False}], beats=[0.5 * i for i in range(80)])
    if rep != ['"dolo vani" (a): danced at 0:10.03, ^0:22.24, ~0:30.50']:
        fails.append(f"dance words: the report's marks for pickups and line times wrong: {rep}")
    # a file's mistakes and notes
    both = FG.check_moves({"figures": {"a": {"poses": ["....|....|d..."]}},
                           "sections": [{"words": "dolo", "from": "0:10", "to": "0:20", "figures": ["a"]},
                                        {"words": " ", "figures": ["a"]}]})
    if not any("not both" in e for e in both) or not any("needs the words" in e for e in both) \
            or any(FG.is_note(e) for e in both if "not both" in e or "needs the words" in e):
        fails.append(f"dance words: a section placed both ways, or with no words, not refused: {both}")
    bare = FG.check_moves({"figures": {"a": {"poses": ["....|....|d...", "....|.u..|...."]}}})
    walled = FG.check_moves({"figures": {"a": {"poses": ["....|....|d..U|<", "....|.u..|...."]}},
                             "sections": [{"from": "0:00", "to": "0:20", "figures": ["a"]}]})
    if not any("names no sections" in e for e in bare) or not all(FG.is_note(e) for e in bare) \
            or not any("gets no wall" in e for e in walled) or not all(FG.is_note(e) for e in walled):
        fails.append(f"dance words: a file with no sections, or a mark with no room for its wall, not noted: {bare} / {walled}")
    if [e for e in FG.check_moves(DANCE_WORDS_MOVES) if not FG.is_note(e)]:
        fails.append(f"dance words: the self-test's moves have mistakes: {FG.check_moves(DANCE_WORDS_MOVES)}")
    # the bars planned: from the beat nearest the first word, every place the same way, the figures danced
    # on words nowhere else
    beats = [i * 0.5 for i in range(160)]
    figs, secs = FG.song_figures(DANCE_WORDS_MOVES, [(12.3, "Dolo vani, ke ru", 14.0), (28.3, "dolo vani ke", 30.0),
                                                     (44.3, "sema tolu", 46.0)], None)
    bt = {k: v[0] for k, v in bar_times(beats, 0).items()}
    plan = FG.plan_bars(bt, {}, figs, secs, random.Random(1), beats, 0)
    wk = [k for k in sorted(plan) if plan[k].get("anchor") is not None]
    starts = sorted({round(bt[k] + (0.5 * -plan[k]["phase"] if plan[k]["phase"] < 0 else 0.0), 2)
                     for k in wk if plan[k]["phase"] <= 0})
    if starts != [12.5, 28.5] or {plan[k]["variant_of"] for k in wk} != {plan[wk[0]]["inst"]} \
            or len({plan[k]["inst"] for k in wk}) != 2:
        fails.append(f"dance words: the move not planned from its words' beats, the same way each time: {starts}")
    if any(k not in wk and (plan[k]["fig"] == "side_sway" or figs[plan[k]["fig"]].worded) for k in plan):
        fails.append("dance words: a move danced on its words also danced elsewhere")
    if not FG.same_dance(plan, wk[0], wk[0]) or FG.same_dance(plan, wk[0], min(k for k in plan if k not in wk)) \
            or not FG.same_dance(plan, 0, 1):
        fails.append("dance words: bars danced on words copied from other bars, or other bars kept apart")
    # words never sung, or a song with no lyrics: the words' figures are danced nowhere, with a time section
    # around or none; a bar whose music plays a bar danced on its words again does not copy that dance
    for lyr_ in ([(12.3, "sema tolu", 14.0)], None):
        f2, s2 = FG.song_figures(DANCE_WORDS_MOVES, lyr_, None)
        p2 = FG.plan_bars(bt, {}, f2, s2, random.Random(1), beats, 0)
        if not p2 or any(p2[k]["fig"] == "side_sway" or f2[p2[k]["fig"]].worded for k in p2):
            fails.append(f"dance words: a move on words never sung danced elsewhere ({lyr_ and 'unsung words' or 'no lyrics'})")
    f3, s3 = FG.song_figures({**DANCE_WORDS_MOVES, "sections": DANCE_WORDS_MOVES["sections"][:1]}, [(12.3, "sema tolu", 14.0)], None)
    p3 = FG.plan_bars(bt, {}, f3, s3, random.Random(1), beats, 0)
    if not p3 or any(p3[k]["fig"] == "side_sway" for k in p3):
        fails.append("dance words: with no time section, a move on words never sung danced in the free bars")
    p4 = FG.plan_bars(bt, {30: (wk[0],)}, figs, secs, random.Random(1), beats, 0)
    if p4[30].get("copy_of") == wk[0] or p4[30]["fig"] == "side_sway" or figs[p4[30]["fig"]].worded:
        fails.append(f"dance words: a bar playing a worded bar's music again copied its dance where the words are not sung: {p4[30]}")
    bm = FG.body_moves(plan, figs, beats, 0)
    flipped = FG.body_moves(plan, figs, beats, 0, lambda fb: True)
    if [(t, k) for t, k, _ in bm if k != "down"][:2] != [(12.5, "left"), (14.5, "right")] \
            or [k for _, k, _ in flipped if k != "down"][:2] != ["right", "left"]:
        fails.append(f"dance words: the dance's body moves not where it is danced, or not mirrored: {bm[:4]}")
    # walls with the dance, on made-up blocks: one hand a beat on the left lanes, a gap at 30-34 s

    class Loud:
        def percentile(self, t):
            return 0.7
    notes = []
    for i in range(8, 180):
        t = i * 0.5
        if 30.0 <= t < 34.0:
            continue
        n = Note(t * 2, i % 2, 0, i % 2, 1 if i % 4 < 2 else 0)
        n.t = t
        notes.append(n)
    moves = [(12.5, "left", "a:0"), (16.0, "right", "a:4"), (31.0, "left", "b:0"), (32.0, "right", "b:2"), (60.0, "down", "c:0")]
    from elements import AccentWall
    accent = AccentWall(31.2 * 2, 3, 0, 0.5, 1, 5, 31.2, 31.45)    # (an accent wall, as elements.make_walls makes them)
    lag = MW.lag_beats(120.0, MW.LEAN_LAG) * 0.5
    seen = {}
    for diff in ("Easy", "Normal", "Hard", "Expert", "ExpertPlus"):
        ws, gone, note = MW.body_walls(moves, notes, [], [], [], [accent], Loud(), 120.0, beats, diff, 1.0)
        seen[diff] = [(round(w.t - lag, 2) if w.w == 2 else "crouch", w.x) for w in ws]
        inside = [(n.t, n.x) for w in ws for n in notes if w.t - 0.3 <= n.t <= w.t_end + 1.0 and wall_covers(w, n.x, n.y)]
        if inside:
            fails.append(f"dance words: {diff} put a wall of the dance where blocks are: {inside[:3]}")
        if diff in ("Easy", "Normal") and (any(w.w == 4 for w in ws) or any(abs(n.t - w.t) <= MW.GAP_CLEAR_S for w in ws for n in notes)):
            fails.append(f"dance words: {diff} crouches, or leans with blocks: {seen[diff]}")
        if note["moves"] != 5 or not note["left_out"].get("a block on the wall's side"):
            fails.append(f"dance words: {diff} did not count the moves left with no wall, and why: {note}")
        if any(w.w == 2 and w.x == 2 and abs(w.t - 31.0 - lag) < 0.01 for w in ws) and gone != [accent]:
            fails.append(f"dance words: {diff}'s wall of the dance did not take an accent wall's place")
    if (12.5, 2) not in seen["Hard"] or (31.0, 2) not in seen["Normal"] or (32.0, 0) not in seen["Normal"] \
            or ("crouch", 0) not in seen["Expert"] or any(x == (16.0, 0) for d_ in seen for x in seen[d_]):
        fails.append(f"dance words: the dance's walls not where the blocks leave room for them: {seen}")
    # a lean whose wall's lanes get a block in their bottom row soon after (a sway's other side): a
    # head-height wall over them, the bottom row behind it in sight; a top-row block there instead
    # would be hidden behind it: no wall

    def lean_case(extra):
        ns = [n for n in notes if not 49.0 <= n.t <= 52.0]
        for t_, x_, y_, c_, d_ in extra:
            n_ = Note(t_ * 2, x_, y_, c_, d_)
            n_.t = t_
            ns.append(n_)
        ns.sort(key=lambda n_: n_.t)
        return MW.body_walls([(50.0, "left", "s:0")], ns, [], [], [], [], Loud(), 120.0, beats, "Expert", 1.0)
    low, high = (lean_case([(50.0, 0, 0, 0, 1), (50.0, 1, 0, 1, 1), (50.75, x_, y_, 1, 0)]) for x_, y_ in ((2, 0), (3, 2)))
    if [(w.x, w.y, w.w, w.h) for w in low[0]] != [(2, 2, 2, 3)] or high[0] \
            or high[2]["left_out"] != {"a block on the wall's side": 1}:
        fails.append(f"dance words: no head-height wall where a sway's other side comes low, or one hiding a top-row block: "
                     f"{low[0]} {high[0]} {high[2]}")
    # a whole build: the move on its words the same way at each place, the walls of its leans on the
    # other side from its blocks, none in their way
    info: dict = {}
    lyr = create_song.Lyrics([(12.3, "Dolo vani, ke ru", 14.0), (28.3, "dolo vani ke", 30.0), (44.3, "Dolo vani!", 46.0),
                              (60.0, "sema tolu", 62.0)])
    # (an accent wall the dance's walls take the place of leaves the level: body_walls drops it, made to drop
    # one more here, the first wall made before them, so it is there to check)
    real_body_walls, gone_walls = MW.body_walls, {}

    def forced_drop(moves, notes, bombs, arcs, chains, walls, *rest, **kw):
        out, dropped, note = real_body_walls(moves, notes, bombs, arcs, chains, walls, *rest, **kw)
        extra = next((w for w in walls if not any(w is d_ for d_ in dropped)), None)
        if extra is not None and rest[3] not in gone_walls:   # (rest[3]: the difficulty)
            gone_walls[rest[3]] = extra
            dropped = list(dropped) + [extra]
        return out, dropped, note
    MW.body_walls = forced_drop
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            a_dw = audio.analyze(wav)
            lv_ = create_song.build_levels(wav, ["Normal", "Hard", "Expert"], bpm=BPM, seed=1, title="Self Test",
                                           artist="Self Test", a=a_dw, choreo=DANCE_WORDS_MOVES, info=info,
                                           lyrics=lyr)[4]
    finally:
        MW.body_walls = real_body_walls
    if len(gone_walls) != 3:
        fails.append(f"dance words: the build's walls before the dance's not checked in every level: {sorted(gone_walls)}")
    for d, w0 in gone_walls.items():
        if any(w is w0 or (abs(w.b - w0.b) < 1e-6 and (w.x, w.y, w.w, w.h) == (w0.x, w0.y, w0.w, w0.h))
               for w in lv_[d].walls):
            fails.append(f"dance words: {d} kept a wall the dance's walls took the place of (at {w0.t:.2f} s)")
    places = info.get("moves_on_words") or []
    if len(places) != 1 or places[0].count(":") != 3 + 1 or "not found" in places[0]:
        fails.append(f"dance words: the report does not say where the move was danced on its words: {places}")
    ex = lv_["Expert"]
    words_at = [round(t0 * 2) / 2 for t0 in (12.3, 28.3, 44.3)]
    cuts = [sorted((n.c, n.d) for n in ex.notes if abs(n.t - tb) <= 0.03) for tb in words_at]
    if len({tuple(c_) for c_ in cuts}) != 1 or len(cuts[0]) != 2:
        fails.append(f"dance words: Expert did not dance the move on its words the same way at each place: {cuts}")
    # (a block stands only on a sound heard there: the mix's hits, and the separated parts' where they are. With
    # no separator, the kick where the loop's held tone stops is not heard in the mix, its flux under the
    # detector's floor: that count cannot be danced, and is not judged)
    heard = np.concatenate([np.asarray(a_dw.onsets)] + [np.asarray(p.onsets) for p in (getattr(a_dw, "parts", None) or {}).values()
                                                       if getattr(p, "onsets", None) is not None])
    counts = [round(tb + 0.5 * k, 2) for tb in words_at for k in range(8)]
    unheard = [t for t in counts if not len(heard) or float(np.min(np.abs(heard - t))) > 0.06]
    if len(unheard) > 3:
        fails.append(f"dance words: {len(unheard)} of the dance's {len(counts)} counts have no sound heard: {unheard}")
    one_hand = [t for t in counts if t not in unheard
                and sorted(n.c for n in ex.notes if abs(n.t - t) <= 0.06) != [0, 1]]   # (the loop's beats tracked within 0.06 s)
    if one_hand:
        fails.append(f"dance words: Expert played counts of the dance on its words (two-hand poses) without both hands: {one_hand}")
    for d, lv in sorted(lv_.items()):
        note = getattr(lv, "body_note", None) or {}
        inside = [(round(n.t, 2), n.x) for w in lv.walls for n in lv.notes
                  if w.t - 0.02 <= n.t <= w.t_end and wall_covers(w, n.x, n.y)]
        if inside:
            fails.append(f"dance words: {d} has blocks inside its walls: {inside[:3]}")
        if d != "Normal" and not note.get("walls"):
            fails.append(f"dance words: {d} made no wall of the dance's leans or crouches: {note}")
        if d == "Normal" and any(w.w == 4 and w.y == 2 for w in lv.walls):
            fails.append("dance words: Normal has a wall to crouch under")
        for w in lv.walls:                                  # (a lean on the words: away from that beat's blocks)
            tb = next((x for x in words_at if 0.0 < w.t - x < 0.3), None)
            if w.w == 2 and w.h == 5 and w.x in (0, 2) and tb is not None \
                    and any(abs(n.t - tb) <= 0.03 and (n.x >= 2) == (w.x == 2) for n in lv.notes):
                fails.append(f"dance words: {d}'s lean on the words at {tb} s leans into its own blocks")
    # a dance on its words whose hook word falls on a count it cuts up as written: played upside down, so
    # the hook comes down with both hands on the dance's own pose, no pair set up inside the dance for it
    # (with no voice the hook word is the hit on the beat before the words' beat: the dance's second count)
    rise = {**DANCE_WORDS_MOVES, "figures": {**DANCE_WORDS_MOVES["figures"],
                                             "rise": {"about": "both arms down, up, down, up", "poses": [
                                                 "....|....|zZ..", "....|qQ..|....", "....|....|zZ..", "....|qQ..|...."]}},
            "sections": [{"words": "dolo vani", "figures": ["rise"], "bars": 1, "offset": -2, "about": "made-up words"},
                         DANCE_WORDS_MOVES["sections"][1]]}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        ex2 = create_song.build_levels(wav, ["Expert"], bpm=BPM, seed=1, title="Self Test", artist="Self Test",
                                       a=audio.analyze(wav), choreo=rise, info={}, lyrics=lyr)[4]["Expert"]
    for tb in (w - 0.5 for w in words_at):
        at = [n for n in ex2.notes if abs(n.t - tb) <= 0.03]
        between = [round(n.t, 2) for n in ex2.notes if tb - 0.47 < n.t < tb - 0.03]
        if len(at) != 2 or any(n.d not in (1, 6, 7) for n in at) or between:
            fails.append(f"dance words: a hook on a count cut up as written not brought down by the dance itself at {tb} s:"
                         f" {[(n.c, n.x, n.y, n.d) for n in at]}, set up between the counts at {between}")
    print(f"dance words: body marks, the words' places, the plan from their beats, walls with the dance ({seen['Expert']});"
          " a hook on a count cut up danced upside down" if not fails else "dance words: FAILED")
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
                    if ok and any(d[boxes][e["e"]]["s"] and not d[boxes][e["e"]]["b"] for e in grp["e"]):
                        why.append("a spread that leaves its cue's first event alone")
                if not ok:
                    why.append("the v4 file refers past its tables")
            elif fmt == "v3":
                parts = LS.v3_parts(show, LS.plain_beats(BPM))
                if any((bx.get("r") if "r" in bx and "a" not in bx else bx.get("s")) and not bx.get("b")
                       for key in ("lightColorEventBoxGroups", "lightRotationEventBoxGroups")
                       for grp in parts[key] for bx in grp["e"]):
                    why.append("a spread that leaves its cue's first event alone")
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


def ladder_room_checks() -> list[str]:
    """ladder.plan, on made-up ratings: a level made again between an AI level and a human level with too
    little room between them (ROOM_STEP a step) takes the AI level with it, the one further from its label
    when both sides are AI levels; an AI level with room enough stays. And a level built between the
    song's levels (create_song, made-up ratings): a busier build that rates further from its room is not
    taken for a density margin when its density is already in order (it is when it is not); blocks that
    cannot reach the room are moved there by their speed, never past the song's levels beside it."""
    import ladder
    import create_song as CS
    from types import SimpleNamespace as NS

    def run(spec: dict, keep: frozenset = frozenset()) -> dict:
        old = ladder.ratings, ladder.one_saber_plan
        ladder.ratings = lambda song, mode="Standard": ({d: (r, NS(generated=g)) for d, (r, g) in spec.items()}
                                                        if mode == "Standard" else {})
        ladder.one_saber_plan = lambda song: {}
        try:
            return ladder.plan(None, keep=keep)
        finally:
            ladder.ratings, ladder.one_saber_plan = old
    fails = []
    # (a human Expert that plays like a Hard: the Hard made again under it has 0.86 of room over the Normal)
    p = run({"Easy": (1.04, True), "Normal": (2.2, True), "Hard": (3.03, True), "Expert": (3.06, False),
             "ExpertPlus": (4.27, True)})
    if p["remake"] != ["Normal", "Hard"] or "Normal" in p["stays"]:
        fails.append(f"ladder: a Hard made again with too little room over the Normal, the Normal not made with it ({p})")
    p = run({"Easy": (1.0, True), "Normal": (1.9, True), "Hard": (3.6, True), "Expert": (3.7, False),
             "ExpertPlus": (4.6, True)})
    if p["remake"] != ["Hard"]:
        fails.append(f"ladder: an AI level with room enough made again ({p['remake']})")
    p = run({"Easy": (2.0, True), "Normal": (2.5, True), "Hard": (2.8, False), "Expert": (3.7, True),
             "ExpertPlus": (4.6, True)})
    if p["remake"] != ["Easy", "Normal"]:
        fails.append(f"ladder: the Easy under a Normal made again with too little room not made with it ({p['remake']})")
    # a tight run whose neighbours cannot be made again (two human levels) does not stop the search: the tight run
    # above it, beside an AI level, still takes that level with it (until 1.9.0 the search stopped at the first)
    p = run({"Easy": (1.85, False), "Hard": (2.72, False), "ExpertPlus": (3.61, True)}, keep=frozenset({"Easy"}))
    if p["remake"] != ["Normal", "Expert", "ExpertPlus"]:
        fails.append(f"ladder: a tight run above one that cannot be helped not looked at ({p['remake']}, {p['notes']})")
    room = (3.52, 3.86)
    if abs(CS.room_miss(3.0, room) - 0.52) > 1e-9 or CS.room_miss(3.6, room) != 0.0 or abs(CS.room_miss(4.0, room) - 0.14) > 1e-9:
        fails.append("ladder room: how far a rating is outside its room read wrong")
    # (a busier build rated lower: refused while the density is in order, taken when it is sparser than the level below)
    if CS.density_step_ok(3.43, 3.26, room, 0.02, 3.08, 2.94, 4.28) \
            or not CS.density_step_ok(3.43, 3.26, room, 0.02, 2.90, 2.94, 4.28) \
            or not CS.density_step_ok(3.43, 3.60, room, 0.02, 3.08, 2.94, 4.28):
        fails.append("ladder room: a density step traded a rating for a margin (or refused a needed one)")
    rates = {1: 3.41, 2: 3.54, 3: 3.52, 4: 3.50, 5: 3.48, -1: 3.30, -2: 3.31}
    tried = []

    def try_speed(k):
        tried.append(k)
        return f"lv{k}", rates[k]
    got = CS.by_speed(3.43, room, 0.02, (3.13, 4.25), try_speed)
    up = CS.by_speed(3.43, room, 0.02, (3.13, 3.50), try_speed)          # (the level above at 3.50: the nearest under it)
    inside = CS.by_speed(3.60, room, 0.02, (3.13, 4.25), try_speed)
    rates.update({-1: 3.80, -2: 3.70})
    down = CS.by_speed(4.00, room, 0.02, (3.13, 4.25), try_speed)
    if got != ("lv2", 2, 3.54) or tried[:2] != [1, 2] or up != ("lv5", 5, 3.48) or inside is not None or down != ("lv-1", -1, 3.80):
        fails.append(f"ladder room: a level not moved into its room by its speed as it should be: {got} {up} {inside} {down}")
    print("ladder room: levels made again get room between the levels that stay; a level between the song's levels "
          "keeps its room by rating, and reaches it by its speed" if not fails else "ladder room: FAILED")
    return fails


def preview_r1_files_checks() -> list[str]:
    """1.9.1, the preview's audit: a file Info.dat names is read only in the song's own folder (an audio
    or cover named with "../" or an absolute path is missing: not packed into the page, not served, not
    read for the sabers; a lightshow file the same), the page's data and title never break the page (a
    name holding "<!--<script", a title holding a placeholder), and --difficulty is read as the page reads
    a level's name."""
    import base64
    import re
    import threading
    import urllib.error
    import urllib.request
    import preview as PV
    import sabers as SB
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "elsewhere"
        out.mkdir()
        sf.write(str(out / "zq.egg"), np.full((6 * 8000, 1), 0.01, dtype="float32"), 8000, format="OGG", subtype="VORBIS")
        pic = b"\x89PNG\r\n\x1a\n" + b"zq-made-up-picture" * 8
        (out / "zq.png").write_bytes(pic)
        notes = [(float(b), 1 + b % 2, 0, b % 2, 1) for b in range(2, 6)]
        song = _mini_song(root / "Zq Song", {"Hard": ("Hard.dat", _v3(notes)), "ExpertPlus": ("ExpertPlus.dat", _v3(notes))})
        info = json.loads((song.folder / "Info.dat").read_text(encoding="utf-8"))
        for audio, cover in (("../elsewhere/zq.egg", "../elsewhere/zq.png"), (str(out / "zq.egg"), str(out / "zq.png"))):
            info.update({"_songFilename": audio, "_coverImageFilename": cover})
            (song.folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
            s2 = load_song(song.folder)
            if PV.song_audio(s2) or PV.song_cover(s2):
                fails.append(f"preview files: an audio or cover file outside the song's folder is read ({audio})")
            html, rep = PV.build_page(song.folder)
            if rep.get("audio") or rep.get("note") != "no audio file found" or "zq-made-up-picture" in html \
                    or base64.b64encode(pic).decode()[:40] in html:
                fails.append(f"preview files: a file outside the song's folder is packed into the page ({audio})")
            if abs(SB.song_duration(s2) - 4.5) > 0.01 or SB.song_onset(s2) is not None:
                fails.append(f"preview files: the sabers read an audio file outside the song's folder ({audio})")
        httpd, url = PV.make_server(song.folder, port=0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            for path in ("audio", "cover", "vendor/three/../../preview_gl.js"):
                try:
                    urllib.request.urlopen(url + path, timeout=30)
                    fails.append(f"preview files: --serve sends a file outside its folders (/{path})")
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        fails.append(f"preview files: /{path} outside its folder got {e.code}, not 404")
        finally:
            httpd.shutdown()
            httpd.server_close()
        # a v4 level's lightshow file named outside the song: not read (and read when it is in the folder)
        v4 = root / "Zq Four"
        v4.mkdir()
        show = {"version": "4.0.0", "basicEvents": [{"b": 2, "i": 0}], "basicEventsData": [{"t": 0, "i": 1, "f": 1}],
                "eventBoxGroups": [{"b": 1, "g": 0, "t": 0}]}
        (out / "Show.dat").write_text(json.dumps(show), encoding="utf-8")
        (v4 / "Show.dat").write_text(json.dumps(show), encoding="utf-8")
        (v4 / "Hard.dat").write_text(json.dumps({"version": "4.0.0", "colorNotes": [{"b": 2, "i": 0}], "colorNotesData": [{"x": 1, "y": 0, "c": 0, "d": 1}]}),
                                     encoding="utf-8")
        for name, lit in (("../elsewhere/Show.dat", False), ("Show.dat", True)):
            (v4 / "Info.dat").write_text(json.dumps({"version": "4.0.1", "song": {"title": "Zq Four", "author": "Self Test"},
                                                     "audio": {"songFilename": "song.egg", "bpm": 120.0},
                                                     "difficultyBeatmaps": [{"characteristic": "Standard", "difficulty": "Hard",
                                                                             "beatmapDataFilename": "Hard.dat", "lightshowDataFilename": name,
                                                                             "noteJumpMovementSpeed": 16, "noteJumpStartBeatOffset": 0}]}),
                                         encoding="utf-8")
            s4 = load_song(v4)
            lv = s4.levels[0]
            got = (bool(PV.light_events(s4, lv)), PV.group_lit(s4, lv), bool(PV._lightshow(s4, lv)))
            if got != (lit, lit, lit):
                fails.append(f"preview files: the lightshow file {name!r} read {got}, meant {lit}")
        # the page's data never ends or breaks its script; a title holding a placeholder stays the title
        info.update({"_songFilename": "song.egg", "_coverImageFilename": "", "_levelAuthorName": "<!--<script>Zq & Qz",
                     "_songName": "Zq __IMPORTMAP__ /*__DATA__*/null __AUDIO__ /*__GL__*/"})
        (song.folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
        html, rep = PV.build_page(song.folder, with_audio=False)
        m = re.search(r"const SONG = (\{.*?\});\n", html)
        data = json.loads(m.group(1)) if m else {}
        if not m or any(ch in m.group(1) for ch in "<>&") or data.get("mapper") != "<!--<script>Zq & Qz":
            fails.append("preview files: the page's data holds a raw <, > or & (a name with \"<!--<script\" breaks the page)")
        if '<script type="importmap">{"imports"' not in html or "Zq __IMPORTMAP__ /*__DATA__*/null __AUDIO__ /*__GL__*/ - level preview" not in html \
                or data.get("title") != info["_songName"]:
            fails.append("preview files: a title holding a placeholder takes the place of what fills it")
        # --difficulty as the page reads a level's name ("Expert+" opened Hard until 1.9.1)
        for asked, meant in (("Expert+", "ExpertPlus"), ("expert plus", "ExpertPlus"), ("hard", "Hard"), ("Medium", "Hard")):
            rep = PV.build_page(song.folder, asked, with_audio=False)[1]
            if rep["start"] != meant or (asked == "Medium") != ("difficulty" in rep):
                fails.append(f"preview files: --difficulty {asked!r} opens {rep['start']}, meant {meant}")
    return fails


def preview_r1_check_rule_checks() -> list[str]:
    """1.9.1, the preview's audit: the marks for crossed hands, two blocks on one spot and a block in a wall
    follow check.py's own rules (made-up generated levels, 120 BPM): crossed hands in any rows (from Hard on
    the shapes official maps never cross) paired within 20 ms, blocks on one spot less than 20 ms apart, a
    block in a wall only while the wall passes (not 20 ms before it, and view.py's moves the same)."""
    import preview as PV
    import view as VW
    from bsmap import Note
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    fails = []

    def marks(diff, notes, walls=(), version="3.3.0", human=False):
        fn = f"{diff}Standard.dat" if human else f"{diff}Standard.generated.dat"
        raw = _v3(notes, walls=walls) if version.startswith("3") else {
            "_version": version, "_notes": [{"_time": b, "_lineIndex": x, "_lineLayer": y, "_type": c, "_cutDirection": d} for b, x, y, c, d in notes],
            "_obstacles": [{"_time": b, "_lineIndex": x, "_type": 0 if h >= 3 else 1, "_duration": dd, "_width": w} for b, x, y, dd, w, h in walls]}
        with tempfile.TemporaryDirectory() as tmp:
            song = _mini_song(Path(tmp) / "Zq", {diff: (fn, raw)})
            lv = song.levels[0]
            got = PV.find_problems(lv, bpm=song.bpm)
            r = check.check_level(song, lv, stats, None)
        return got, r["problems"] + r["warnings"], lv

    flow = [(float(b), 3, 0, 1, 1 if b % 2 == 0 else 0) for b in range(8, 24)]   # (the blue hand alone: no cross)
    # crossed hands: in other rows (Easy any; Hard a shape official maps never cross), and 1 ms apart across a
    # hundredth of a second (12.0045 / 12.0055 s); none where official maps cross (Hard, both cutting down)
    for diff, pair, crossed in (("Easy", [(24.0, 2, 0, 0, 1), (24.0, 1, 1, 1, 1)], True),
                                ("Hard", [(24.0, 2, 0, 0, 0), (24.0, 1, 1, 1, 1)], True),
                                ("Hard", [(24.0, 2, 0, 0, 1), (24.0, 1, 1, 1, 1)], False),
                                ("Easy", [(24.009, 2, 0, 0, 1), (24.011, 1, 0, 1, 1)], True)):
        got, said, _ = marks(diff, flow + pair)
        mark = any(p["kind"] in ("crossed", "clash") and abs(p["t"] - 12.0) < 0.01 for p in got)
        told = any("crossed hands" in x for x in said)
        if mark != crossed or told != crossed:
            fails.append(f"preview r1: crossed hands {pair} on {diff}: marked {mark}, check.py {told}, meant {crossed}")
    # two blocks on one spot 4 ms apart across a hundredth (10.004 / 10.006 s) and 15 ms apart: marked, as
    # check.py; a copy of a block named a copy
    for pair, kind in (([(20.008, 0, 2, 0, 1), (20.012, 0, 2, 1, 1)], "Two blocks on the same spot"),
                       ([(20.0, 0, 2, 0, 1), (20.03, 0, 2, 1, 1)], "Two blocks on the same spot"),
                       ([(20.0, 0, 2, 0, 1), (20.0, 0, 2, 0, 1)], "The same block twice")):
        got, said, _ = marks("Expert", flow + pair)
        spot = [p for p in got if p["kind"] == "spot"]
        if len(spot) != 1 or not spot[0]["text"].startswith(kind) or len(spot[0]["notes"]) != 2 \
                or not any("same spot" in x or "drawn twice" in x for x in said):
            fails.append(f"preview r1: blocks on one spot {pair}: marked {[p['text'] for p in spot]}, check.py {said}")
    # a block 10 ms before a wall in its lane (a human v2 Easy): no block in a wall, as check.py; one while the
    # wall passes: in it; view.py's moves count a wall as the marks do
    for wall_b, inside in ((60.02, False), (59.9, True)):
        got, said, lv = marks("Easy", [(float(b), 3, 0, 1, 8) for b in (8, 10, 12, 14)] + [(60.0, 0, 0, 0, 8)],
                              walls=[(wall_b, 0, 0, 2.0, 1, 5)], version="2.6.0", human=True)
        mark = any(p["kind"] == "wall" for p in got)
        told = any("inside walls" in x for x in said)
        ok_view = VW._walls_ok(lv.notes[-1], lv.walls)
        if mark != inside or told != inside or ok_view == inside:
            fails.append(f"preview r1: a block and a wall from beat {wall_b}: marked {mark}, check.py {told}, "
                         f"view.py's moves take the spot {ok_view}; meant in the wall {inside}")
    return fails


def preview_r1_wall_index_checks() -> list[str]:
    """1.9.1, the preview's audit: find_problems tests a block only against the walls near it in time (a
    level with thousands of walls took tens of seconds), with the same marks as testing every wall
    (made-up blocks and walls)."""
    import random
    import elements as E
    import preview as PV
    from bsmap import Level, wall_hides, wall_keeps_out
    rng = random.Random(7)
    notes = sorted((_cube(round(rng.uniform(2, 120), 3), rng.randrange(4), rng.randrange(3), rng.randrange(2), rng.randrange(9))
                    for _ in range(300)), key=lambda n: n.t)
    walls = []
    for _ in range(600):
        t0 = round(rng.uniform(1, 121), 3)
        walls.append(_wall(t0, t0 + rng.choice([0.0, 0.05, 0.4, 1.5, 6.0]), rng.randrange(4), rng.choice([0, 0, 1, 2]),
                           rng.choice([1, 1, 2, 3, 4]), rng.choice([1, 2, 3, 5])))
    walls.sort(key=lambda w: w.t)
    walls.append(_wall(0.5, 140.0, 0, 0, 1, 1))          # (one long wall over everything)
    lv = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16, 0, notes, [], walls)
    calls = [0]
    keep = PV.wall_hides, PV.wall_keeps_out

    def counted(f):
        def g(w, n):
            calls[0] += 1
            return f(w, n)
        return g
    PV.wall_hides, PV.wall_keeps_out = counted(wall_hides), counted(wall_keeps_out)
    try:
        got = PV.find_problems(lv)
    finally:
        PV.wall_hides, PV.wall_keeps_out = keep
    every = 2 * len(notes) * len(walls)
    if calls[0] > every / 10:
        fails = [f"preview r1: find_problems tested {calls[0]} block-wall pairs of {every} (every block against every wall)"]
    else:
        fails = []
    # the same marks as every wall tested
    meant = {("wall", i) for i, n in enumerate(notes) if any(w.t <= n.t <= w.t_end and PV.wall_covers(w, n.x, n.y) for w in walls)}
    meant |= {("hidden", i) for i, n in enumerate(notes) if any(wall_hides(w, n) for w in walls)}
    meant |= {("reach", i) for i, n in enumerate(notes) if any(wall_keeps_out(w, n) for w in walls)}
    ids = {id(n): i for i, n in enumerate(notes)}
    meant |= {("wallside", ids[id(n)]) for n, _ in E.wall_entry_blocks(notes, walls)}
    have = {(p["kind"], p["notes"][0]) for p in got if p["kind"] in ("wall", "hidden", "reach", "wallside")}
    if have != meant or len(meant) < 20:
        fails.append(f"preview r1: the walls near a block in time mark other blocks than every wall does "
                     f"({len(have - meant)} more, {len(meant - have)} fewer, of {len(meant)})")
    return fails


def preview_r1_arc_bomb_checks() -> list[str]:
    """1.9.1, the preview's audit: a bomb on an arc's path is marked on the arc's head block at the bomb's
    own moment, not on whichever block is nearest the bomb in time (a made-up generated Expert, 120 BPM: a
    red arc from beat 10 to 14 running at about (1.5, 2.1) at beat 12, a bomb there, a blue block at 11.75)."""
    import preview as PV
    raw = _v3([(10.0, 1, 0, 0, 0), (14.0, 2, 2, 0, 1), (11.75, 3, 0, 1, 1), (13.0, 3, 0, 1, 0)], bombs=[(12.0, 2, 2)],
              arcs=[{"b": 10.0, "c": 0, "x": 1, "y": 0, "d": 0, "mu": 1, "tb": 14.0, "tx": 2, "ty": 2, "tc": 1, "tmu": 1, "m": 0}])
    with tempfile.TemporaryDirectory() as tmp:
        song = _mini_song(Path(tmp) / "Zq", {"Expert": ("ExpertStandard.generated.dat", raw)})
        lv = song.levels[0]
        got = [p for p in PV.find_problems(lv) if p["kind"] == "arcbomb"]
    head = next(i for i, n in enumerate(lv.notes) if n.c == 0 and abs(n.b - 10.0) < 1e-6)
    if len(got) != 1 or got[0]["notes"][:1] != [head] or abs(got[0]["t"] - 6.0) > 1e-3:
        return [f"preview r1: a bomb on an arc's path marked {[(p['t'], p['notes']) for p in got]}, "
                f"meant on the arc's head block (#{head}) at the bomb's 6.0 s"]
    return []


def preview_r1_tempo_checks() -> list[str]:
    """1.9.1, the preview's audit: the page counts beats on the level's tempo map (preview.tempo_map: the
    same line as Song.beat_to_sec with a level's tempo changes or the song's tempo regions), and so do the
    sabers (how hard a cut on the beat is swung): made-up maps, 120 BPM turning 126 at beat 64."""
    import re
    import preview as PV
    import sabers as SB
    from bsmap import Level, Song
    fails = []

    def to_sec(tm, b):                                  # (the page's beatToSec)
        k = 0
        while k + 1 < len(tm) and tm[k + 1][1] <= b:
            k += 1
        return tm[k][0] + (b - tm[k][1]) * 60.0 / tm[k][2]

    def to_beat(tm, t):                                 # (the page's secToBeat)
        k = 0
        while k + 1 < len(tm) and tm[k + 1][0] <= t:
            k += 1
        return tm[k][1] + (t - tm[k][0]) * tm[k][2] / 60.0

    song = Song(Path("."), Path("Info.dat"), {}, "4.0.1", "", "", 120.0, "song.egg", 0.0)
    lv = Level("Expert", "Standard", "ExpertStandard.dat", "3.3.0", 16, 0)
    maps = [("one tempo", [], None), ("tempo events", [], [(0.0, 120.0), (64.0, 126.0)]),
            ("tempo regions", [(0.0, 32.0, 0.0, 64.0), (32.0, 62.476190, 64.0, 128.0)], None),
            ("regions, the last not the longest", [(0.0, 32.0, 0.0, 64.0), (32.0, 62.476190, 64.0, 128.0), (40.0, 50.0, 70.0, 90.0)], None)]
    for name, regions, changes in maps:
        song.regions, lv.bpm_changes = regions, changes
        try:
            tm = PV.tempo_map(song, lv)
        except AttributeError:
            fails.append("preview r1: the page is given no tempo map")
            break
        off = max(abs(to_sec(tm, b) - song.beat_to_sec(b, changes)) for b in np.arange(-8.0, 300.0, 0.37))
        back = max(abs(to_beat(tm, to_sec(tm, b)) - b) for b in np.arange(-8.0, 128.0, 0.37))
        if off > 1e-5 or (back > 1e-5 and "last" not in name):
            fails.append(f"preview r1: the page's tempo map ({name}) is not Song.beat_to_sec's: {off:.6f} s, back {back:.6f} beats")
    # the page's own numbers: every beat on the map, none at Info.dat's one BPM (only the song card shows it)
    page = PV.TEMPLATE.read_text(encoding="utf-8")
    if len(re.findall(r"SONG\.bpm", page)) != 2 or "function secToBeat(lv, t)" not in page or "function beatToSec(lv, b)" not in page:
        fails.append(f"preview r1: the page still counts beats at the song's one BPM ({len(re.findall(r'SONG[.]bpm', page))} places)")
    # a v3 level with a tempo event: the page gets its map, and the sabers swing a cut on a beat after the change
    # as one on the beat (one hand, no music, no lights: raw = 0.45 x the beat's weight + 0.15 x the gap's)
    notes = [(float(b), 1, 0, 0, 1 if b % 2 == 0 else 0) for b in range(56, 97)]
    raw = _v3(notes)
    raw["bpmEvents"] = [{"b": 0.0, "m": 120.0}, {"b": 64.0, "m": 126.0}]
    with tempfile.TemporaryDirectory() as tmp:
        s2 = _mini_song(Path(tmp) / "Zq", {"Expert": ("ExpertStandard.generated.dat", raw)})
        lv2 = s2.levels[0]
        html, _ = PV.build_page(s2.folder, with_audio=False)
        data = json.loads(re.search(r"const SONG = (\{.*?\});\n", html).group(1))
        if data["levels"][0].get("tempo") != [[0.0, 0.0, 120.0], [32.0, 64.0, 126.0]]:
            fails.append(f"preview r1: the page's tempo map is {data['levels'][0].get('tempo')}")
        bl = SB.level_blades(s2, lv2)
    cuts = bl.cuts[0]
    wrong = []
    for i, cut in enumerate(cuts):
        gap = min(1, (cut["t"] - cuts[i - 1]["t"]) / 0.8) if i else 1
        weight = (cut["raw"] - 0.15 * gap) / 0.45
        beat = round(s2.sec_to_beat(cut["t"]) if cut["t"] < 32 else 64 + (cut["t"] - 32) * 126 / 60)
        if abs(weight - (1 if beat % 4 == 0 else 0.65)) > 1e-6:
            wrong.append(beat)
    if len(cuts) != len(notes) or wrong:
        fails.append(f"preview r1: the sabers judge cuts on beats {wrong[:6]} off the beat (a tempo change read at one BPM)")
    return fails


def preview_r1_check_mark_checks() -> list[str]:
    """1.9.1, the preview's audit: every problem check.py reports for a level is marked on the page too, on
    its block or at its moment (made-up generated levels, 120 BPM: a block outside the grid, a red block in
    One Saber, a turned block, hits across their cut and on Easy, a slider with an arrow after a dot, NJS
    events past the wiki's limit, an arc ending with no block, an arc between two down cuts, six arcs at once,
    a bomb where a hand reaches, bombs stacked on one spot, a wall with a negative width, a hot start, a block
    before the song; and blocks built off the music's beat, from the timing findings)."""
    import preview as PV
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    fails = []
    flow = [(float(b), 3, 0, 1, 1 if b % 2 == 0 else 0) for b in range(8, 40)]   # (the blue hand alone, flowing)

    def arc(b, x, y, d, tb, tx, ty, tc, c=0):
        return {"b": b, "c": c, "x": x, "y": y, "d": d, "mu": 1, "tb": tb, "tx": tx, "ty": ty, "tc": tc, "tmu": 1, "m": 0}
    cases = [
        ("grid", "Expert", flow + [(20.5, 4, 0, 0, 1)], {}, "outside the grid"),
        ("red", "Expert", flow + [(20.5, 0, 0, 0, 1)], {"mode": "OneSaber"}, "red blocks in a One Saber level"),
        ("turned", "Expert", flow + [(17.0, 0, 0, 0, 1, 10)], {}, "turned off their direction"),
        ("hit", "Expert", flow + [(20.5, 0, 1, 0, 1), (20.5, 1, 1, 0, 1)], {}, "side by side across their cut"),
        ("hit", "Easy", flow + [(20.5, 0, 0, 0, 1), (20.5, 0, 1, 0, 1)], {}, "multi-note hits or sliders on Easy"),
        ("slider", "Expert", flow + [(20.5, 0, 2, 0, 8), (20.5625, 0, 1, 0, 1), (20.625, 0, 0, 0, 8)], {}, "an arrow after a dot"),
        ("njs", "Expert", flow, {"v4": True, "njs": {"njsEvents": [{"b": 16.0, "i": 0}], "njsEventData": [{"p": 0, "e": 1, "d": 6.0}]}},
         "NJS events: the NJS is"),
        ("arcend", "Expert", flow + [(20.0, 0, 0, 0, 1)], {"arcs": [arc(20.0, 0, 0, 1, 22.0, 1, 2, 0)]}, "arcs that end with no block"),
        ("arcway", "Expert", flow + [(20.0, 0, 0, 0, 1), (22.0, 0, 0, 0, 1)], {"arcs": [arc(20.0, 0, 0, 1, 22.0, 0, 0, 1)]},
         "arcs whose two blocks swing the same way"),
        ("arcs", "Expert", flow + [(20.0 + k / 4, 0, 0, 0, 1 if k % 2 == 0 else 0) for k in range(6)] + [(30.0, 0, 0, 0, 1)],
         {"arcs": [arc(20.0 + k / 4, 0, 0, 1 if k % 2 == 0 else 0, 30.0, 0, 0, 1) for k in range(6)]}, "arcs going at once for the left hand"),
        ("bombreach", "Expert", flow + [(21.0, 0, 1, 0, 1)], {"bombs": [(20.0, 1, 1)]}, "bombs where a hand reaches"),
        ("bombstack", "Expert", flow, {"bombs": [(20.5, 0, 0), (20.51, 0, 0)]}, "bombs less than 20 ms after another"),
        ("badwall", "Expert", flow, {"walls": [(20.0, 0, 0, 1.0, -1, 1)]}, "walls with a negative length, width or height"),
        ("hotstart", "Expert", [(2.0, 3, 0, 1, 0)] + flow, {}, "hot start"),
        ("outside", "Expert", [(-1.0, 3, 0, 1, 0)] + flow, {}, "before the song starts"),
        ("outside", "Expert", flow + [(130.0, 0, 0, 0, 1)], {}, "after its audio ends"),
    ]
    for kind, diff, notes, extra, said_part in cases:
        mode = extra.get("mode", "Standard")
        if extra.get("v4"):
            from bsmap import v3_to_v4
            raw = v3_to_v4(_v3(notes), {"version": "4.1.0", **extra["njs"]})
        else:
            raw = _v3([n[:5] for n in notes], bombs=extra.get("bombs", ()), walls=extra.get("walls", ()), arcs=extra.get("arcs", ()))
            for o, n in zip(raw["colorNotes"], notes):
                if len(n) > 5:
                    o["a"] = n[5]
        with tempfile.TemporaryDirectory() as tmp:
            song = _mini_song(Path(tmp) / "Zq", {diff: (f"{diff}{mode}.generated.dat", raw)})
            if mode != "Standard":
                info = json.loads((song.folder / "Info.dat").read_text(encoding="utf-8"))
                info["_difficultyBeatmapSets"][0]["_beatmapCharacteristicName"] = mode
                (song.folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
                song = load_song(song.folder)
            lv = song.levels[0]
            kw = {"duration": 60.0} if "duration" in PV.find_problems.__code__.co_varnames else {}
            got = PV.find_problems(lv, bpm=song.bpm, song=song, **kw) if kw else PV.find_problems(lv, bpm=song.bpm)
            got_clock = PV.find_problems(lv, bpm=song.bpm, **kw)      # (no song: the level's own clock)
            r = check.check_level(song, lv, stats, None, duration=60.0)
        told = any(said_part in x for x in r["problems"])
        marked = [p for p in got if p["kind"] == kind and p["sev"] == "error"]
        marked_clock = [p for p in got_clock if p["kind"] == kind]
        if not told or not marked or len(marked_clock) != len(marked):
            fails.append(f"preview r1: {kind} ({diff} {mode}): check.py {'reports' if told else 'does not report'} it "
                         f"({said_part!r}), the preview marks it {len(marked)} times ({len(marked_clock)} on the level's clock)")
    # objects after the song's audio, on the page: build_page measures the audio's length as check.py does
    import re
    import numpy as np
    import soundfile as sf
    with tempfile.TemporaryDirectory() as tmp:
        rows = [(float(b), 3, 0, 1, 1 if b % 2 == 0 else 0) for b in range(4, 11)] + [(14.0, 0, 0, 0, 1)]
        song = _mini_song(Path(tmp) / "Zq", {"Expert": ("ExpertStandard.generated.dat", _v3(rows))})
        sf.write(str(song.folder / "song.egg"), np.full((6 * 8000, 1), 0.01, dtype="float32"), 8000, format="OGG", subtype="VORBIS")
        html, _ = PV.build_page(song.folder, with_audio=False)
        data = json.loads(re.search(r"const SONG = (\{.*?\});\n", html).group(1))
        got = [p["t"] for lv in data["levels"] for p in lv["problems"] if p["kind"] == "outside"]
        if got != [7.0]:
            fails.append(f"preview r1: the page marks objects after a 6 s song's audio at {got}, meant [7.0]")
    # blocks built off the music's beat (timing.off_place, from the timing findings check.py's main adds)
    from bsmap import Level
    lv = Level("Expert", "Standard", "ExpertStandard.generated.dat", "3.3.0", 16, 0, [_cube(5.0, 1, 0, 0, 1)], [], [])
    got = PV.timing_problems(lv, {"off_time": [], "drift": {}, "off_place": "its blocks sit on the half beats of the music's beat"})
    if [k for k, *_ in got] != ["offplace"] or "offplace" not in PV.ALWAYS_ERRORS:
        fails.append(f"preview r1: blocks built off the music's beat are not marked ({got})")
    return fails


def preview_r1_flow_dot_checks() -> list[str]:
    """1.9.1, the preview's audit: the flow mark takes a dot as the swing the flow needs, as the plugin's docs
    and check.py count the flow (the cut after it swings the other way from it), and a dot the hand comes in
    on after a rest of 2 s as a fresh swing (made-up generated Expert, 120 BPM: the red hand alone)."""
    import metrics
    import preview as PV
    from bsmap import Level
    fails = []
    for name, cuts, flagged in (("down, dot, up", [(8.0, 1), (9.0, 8), (10.0, 0)], True),
                                ("down, dot, down", [(8.0, 1), (9.0, 8), (10.0, 1)], False),
                                ("down, dot 1 s later, up right after it", [(8.0, 1), (10.0, 8), (10.5, 0)], True),
                                ("down, a rest, dot, up", [(8.0, 1), (14.0, 8), (15.0, 0)], False),
                                ("down, dot, dot, down", [(8.0, 1), (9.0, 8), (10.0, 8), (11.0, 1)], True),
                                ("down, up", [(8.0, 1), (9.0, 0)], False)):
        notes = [_cube(b / 2, 1, 0, 0, d) for b, d in cuts]
        lv = Level("Expert", "Standard", "ExpertStandard.generated.dat", "3.3.0", 16, 0, notes, [], [])
        got = [p for p in PV.find_problems(lv, bpm=120.0) if p["kind"] == "flow"]
        if bool(got) != flagged:
            fails.append(f"preview r1: flow {name}: marked {[p['text'] for p in got]}, meant {'a flow break' if flagged else 'none'}")
        fb = len(metrics.flow_breaks(notes))                # (check.py's flow rule: the same breaks)
        if fb != int(flagged):
            fails.append(f"preview r1: flow {name}: metrics.flow_breaks finds {fb}, meant {int(flagged)}")
    return fails


def preview_r1_light_f_checks() -> list[str]:
    """1.9.1, the preview's audit: a v3 or v4 basic light event with no brightness has brightness 0 (official
    files leave out every field whose value is 0, as bsmap reads a v4 lightshow), a v2 event with none full
    brightness (made-up songs: an event on at full, then one fading to brightness 0 with its field left out)."""
    import preview as PV
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        v3 = {"version": "3.3.0", "colorNotes": [{"b": 2, "x": 1, "y": 0, "c": 0, "d": 1}],
              "basicBeatmapEvents": [{"b": 4, "et": 1, "i": 1, "f": 1.0}, {"b": 6, "et": 4, "i": 4}]}
        v2 = {"_version": "2.6.0", "_notes": [{"_time": 2, "_lineIndex": 1, "_lineLayer": 0, "_type": 0, "_cutDirection": 1}],
              "_events": [{"_time": 4, "_type": 1, "_value": 1}]}
        for name, raw, meant in (("v3", v3, [1.0, 0.0]), ("v2", v2, [1.0])):
            song = _mini_song(root / f"Zq {name}", {"Hard": ("HardStandard.dat", raw)})
            lv = song.levels[0]
            got = [e[3] for e in PV.light_events(song, lv)], [e[3] for e in PV._basic_and_boost(song, lv)[0]]
            if got != (meant, meant):
                fails.append(f"preview r1: {name} light brightness read {got}, meant {meant} (a left-out v3 brightness is 0)")
        v4 = root / "Zq Four"
        v4.mkdir()
        show = {"version": "4.0.0", "basicEvents": [{"b": 4, "i": 0}, {"b": 6, "i": 1}],
                "basicEventsData": [{"t": 1, "i": 1, "f": 1.0}, {"t": 1, "i": 4}]}
        (v4 / "Show.dat").write_text(json.dumps(show), encoding="utf-8")
        (v4 / "Hard.dat").write_text(json.dumps({"version": "4.0.0", "colorNotes": [{"b": 2, "i": 0}],
                                                 "colorNotesData": [{"x": 1, "y": 0, "c": 0, "d": 1}]}), encoding="utf-8")
        (v4 / "Info.dat").write_text(json.dumps({"version": "4.0.1", "song": {"title": "Zq Four", "author": "Self Test"},
                                                 "audio": {"songFilename": "song.egg", "bpm": 120.0},
                                                 "difficultyBeatmaps": [{"characteristic": "Standard", "difficulty": "Hard",
                                                                         "beatmapDataFilename": "Hard.dat", "lightshowDataFilename": "Show.dat",
                                                                         "noteJumpMovementSpeed": 16, "noteJumpStartBeatOffset": 0}]}),
                                     encoding="utf-8")
        from bsmap import lights_v4_to_v3
        s4 = load_song(v4)
        lv = s4.levels[0]
        got = [e[3] for e in PV.light_events(s4, lv)], [e[3] for e in PV._basic_and_boost(s4, lv)[0]]
        bs = [float(e["f"]) for e in lights_v4_to_v3(show)[0]]
        if got != ([1.0, 0.0], [1.0, 0.0]) or bs != [1.0, 0.0]:
            fails.append(f"preview r1: v4 light brightness read {got} (bsmap {bs}), meant [1.0, 0.0]")
    return fails


def preview_r1_view_motion_checks() -> list[str]:
    """1.9.1, the preview's audit: view.py judges One Saber blocks moving as the page moves them, at the speed
    the level's NJS events set (made-up One Saber Expert, v4.1, 120 BPM, NJS 16, eased 12% lower by 2 s: a
    middle-row block, then a bottom-row block in its lane 0.45 s later is hidden half its time on screen in
    the dip, 0.40 s later is not, the other way round at the base speed); check.py and the page agree."""
    import preview as PV
    import view as VW
    from bsmap import v3_to_v4
    fails = []
    hj, far = VW.jump(120.0, 16.0, 0.0)
    if not hasattr(VW, "Motion"):
        fails.append("preview r1: view.py has no Motion (it moves every block at the base NJS)")
    else:
        mo = VW.Motion(16.0, far, [(2.0, 0, 3, -1.92)], 20.0)
        if abs(mo.pos(5.0) - 72.32) > 0.01 or abs(mo.appears(10.0, hj) - (10.0 - far / 14.08)) > 0.002:
            fails.append(f"preview r1: Motion pos(5) {mo.pos(5.0):.3f} (meant 72.32), appears {mo.appears(10.0, hj):.4f}")
    stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
    flow = [(float(b), 3, 0, 1, 1 if b % 2 == 0 else 0) for b in range(4, 16)]
    for gap_b, hidden in ((0.9, True), (0.8, False)):
        rows = flow + [(20.0, 1, 1, 1, 1), (20.0 + gap_b, 1, 0, 1, 0)] + [(float(b), 3, 0, 1, b % 2) for b in range(24, 34)]
        raw = v3_to_v4(_v3(rows), {"version": "4.1.0", "njsEvents": [{"b": 4.0, "i": 0}],
                                   "njsEventData": [{"p": 0, "e": 3, "d": -1.92}]})
        with tempfile.TemporaryDirectory() as tmp:
            song = _mini_song(Path(tmp) / "Zq", {"Expert": ("ExpertOneSaber.generated.dat", raw)})
            info = json.loads((song.folder / "Info.dat").read_text(encoding="utf-8"))
            info["_difficultyBeatmapSets"][0]["_beatmapCharacteristicName"] = "OneSaber"
            (song.folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
            song = load_song(song.folder)
            lv = song.levels[0]
            got = [round(m.t, 2) for m, _, _ in VW.level_hidden(lv, song.bpm)]
            marks = [p["t"] for p in PV.find_problems(lv, bpm=song.bpm, song=song) if p["kind"] == "view"] \
                if "song" in PV.find_problems.__code__.co_varnames else \
                [p["t"] for p in PV.find_problems(lv, bpm=song.bpm) if p["kind"] == "view"]
            told = any("hidden behind a nearer block" in x for x in check.check_level(song, lv, stats, None)["problems"])
        meant = [round((20.0 + gap_b) / 2, 2)] if hidden else []
        if got != meant or marks != meant or told != hidden:
            fails.append(f"preview r1: One Saber blocks {gap_b / 2:.2f} s apart in an NJS dip: view.py hides {got}, the page "
                         f"marks {marks}, check.py {'reports' if told else 'does not report'} it; meant {meant}")
    return fails


def preview_r1_light_thin_checks() -> list[str]:
    """1.9.1, the preview's audit: a lightshow busier than the page takes (MAX_LIGHT_EVENTS) reads coarser in
    time all through, each light ending as the show leaves it, and the report says so (until then the events
    past the cap were cut off: the lights froze on their last state). Made-up song, 120 BPM: 40,000 events
    switching five lights on and off, each switched off at the end."""
    import re
    import preview as PV
    fails = []
    ev = [{"b": 4 + i * 0.01, "et": i % 5, "i": 1 + i % 3, "f": 1.0} for i in range(40000)]
    ev += [{"b": 410.0, "et": k, "i": 0, "f": 0.0} for k in range(5)]
    raw = {"version": "3.3.0", "colorNotes": [{"b": 8, "x": 1, "y": 0, "c": 0, "d": 1}], "basicBeatmapEvents": ev}
    with tempfile.TemporaryDirectory() as tmp:
        song = _mini_song(Path(tmp) / "Zq", {"Hard": ("HardStandard.dat", raw)})
        lv = song.levels[0]
        got = PV.light_events(song, lv)
        end = {}
        for e in got:
            end[e[1]] = e[2]
        if len(got) > PV.MAX_LIGHT_EVENTS or not got or abs(got[-1][0] - 205.0) > 1e-6 or end != {k: 0 for k in range(5)} \
                or got[len(got) // 2][0] < 60.0:
            fails.append(f"preview r1: a busy lightshow read as {len(got)} events, the last at {got[-1][0] if got else None} s, "
                         f"the lights ending {end} (meant at most {PV.MAX_LIGHT_EVENTS}, spread to 205 s, every light off)")
        html, report = PV.build_page(song.folder, with_audio=False)
        data = json.loads(re.search(r"const SONG = (\{.*?\});\n", html).group(1))
        sh = next(iter(data["shows"].values()))
        if len(sh["ev"]) > PV.MAX_LIGHT_EVENTS or abs(sh["ev"][-1][0] - 205.0) > 1e-6 or "thinned" not in str(report.get("lights")) \
                or "lightsAll" in data["levels"][0] or "evAll" in sh:
            fails.append(f"preview r1: the page's lightshow has {len(sh['ev'])} events to {sh['ev'][-1][0]} s, the report says "
                         f"{report.get('lights')!r}")
    return fails


def preview_r1_scene_code_checks() -> list[str]:
    """1.9.1, the preview's audit, the page's code: the 3D tunnel's end glow is in the scene (it sat inside a
    comment); the 3D view's pools grow with a busy stretch (bombs past 64, walls past 48, cubes past 320 and
    chain links past 200 of a colour on screen were left out); a chain of one slice has no links (one was
    drawn at its tail)."""
    import re
    import preview as PV
    gl = PV.GL_CODE.read_text(encoding="utf-8")
    page = PV.TEMPLATE.read_text(encoding="utf-8")
    fails = []
    if not re.search(r"^\s*scene\.add\(endGlow\);", gl, re.M):
        fails.append("preview r1: the 3D tunnel's end glow is never added to the scene")
    caps = [c for c in ("nb < 64", "nw >= MAXW", "cnt[cc] >= MAXN", "ln[cc] >= 200") if c in gl]
    grown = [m for m in ("cubes[cc] = room(cubes[cc]", "arrows = room(arrows", "dots = room(dots", "bombs = room(bombs",
                         "spikes = room(spikes", "walls = room(walls", "edges = room(edges", "glows = room(glows",
                         "links[cc] = room(links[cc]") if m not in gl]
    if caps or grown or "function room(mesh, i)" not in gl:
        fails.append(f"preview r1: the 3D view's pools have fixed caps {caps} (not grown: {grown})")
    body = re.search(r"function chainLinks\(ch\) \{(.*?)\n\}", page, re.S)
    if not body or "Math.max(2" in body.group(1) or "n = ch.n | 0" not in body.group(1):
        fails.append("preview r1: a chain of one slice is drawn with a link")
    return fails


def preview_r1_color_checks() -> list[str]:
    """1.9.1, the preview's audit (the looks area's finding): Info.dat colours are read by look.to_rgb's rule,
    0-1 where no number is over 1 or one has a fraction (a light's colour over 1 too), whole numbers over 1
    0-255; one that is no colour is left out, not an error (made-up colours, and a made-up song's level
    with a light colour over 1 in its custom data)."""
    import preview as PV
    fails = []
    cases = [({"r": 2, "g": 0.2, "b": 0.2}, [255, 51, 51]), ({"r": 1.2, "g": 0.5, "b": 0.5}, [255, 128, 128]),
             ({"r": 0.5, "g": 0.25, "b": 1.0}, [128, 64, 255]), ({"r": 2, "g": 1, "b": 0}, [2, 1, 0]),
             ({"r": 200, "g": 100.5, "b": 0}, [200, 100, 0]), ("#ff8000", [255, 128, 0]), (" #a1b2c3 ", [161, 178, 195]),
             ("#+10203", None), ({"r": "zq", "g": 0, "b": 0}, None), ({"r": 1, "g": 0}, None)]
    for c, meant in cases:
        try:
            got = PV._rgb(c)
        except (TypeError, ValueError) as e:
            got = f"an error ({e})"
        if got != meant:
            fails.append(f"preview r1: colour {c!r} read as {got}, meant {meant}")
    with tempfile.TemporaryDirectory() as tmp:
        song = _mini_song(Path(tmp) / "Zq Colour", {"Hard": ("Hard.dat", _v3([(2.0, 1, 0, 0, 1)]))})
        info = json.loads((song.folder / "Info.dat").read_text(encoding="utf-8"))
        info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]["_customData"] = {"_envColorLeft": {"r": 2, "g": 0.2, "b": 0.2}}
        (song.folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
        song = load_song(song.folder)
        got = PV.level_colors(song, song.levels[0])["envLeft"]
        if got != [255, 51, 51]:
            fails.append(f"preview r1: a level's left light colour {{r: 2, g: 0.2, b: 0.2}} shown as {got}, meant [255, 51, 51]")
    return fails


def preview_r1_clash_pair_checks() -> list[str]:
    """1.9.1, the preview's audit (check.py's pairing from 1.9.1, the checkers area's): a red and a blue block
    at most 11 ms apart are one two-hand hit for the "swing into each other" mark, across a 10 ms rounding
    edge too (made-up Hard, 120 BPM: red cutting right beside a blue down cut, 2 ms apart at 1.004 and 1.006 s;
    at one moment; 15 ms apart: no hit)."""
    import preview as PV
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, (tr, tb, meant) in enumerate(((1.004, 1.006, 1), (1.5, 1.5, 1), (1.000, 1.015, 0))):
            notes = [(tr / 0.5, 1, 0, 0, 3), (tb / 0.5, 2, 0, 1, 1)]
            song = _mini_song(Path(tmp) / f"Zq Pair {k}", {"Hard": ("Hard.dat", _v3(notes))})
            got = sum(1 for p in PV.find_problems(song.levels[0]) if p["kind"] == "clash")
            if got != meant:
                fails.append(f"preview r1: red at {tr} s and blue at {tb} s side by side, swinging into each other: "
                             f"{got} marks, meant {meant} (one two-hand hit within 11 ms)")
    return fails


def preview_r1_njs_zero_checks() -> list[str]:
    """1.9.1, the preview's audit (the checkers area's NJS 0 finding): an Expert+ level whose NJS is 0 plays at its
    difficulty's default speed (16), so a block is in the way of another's swing over that speed's window
    (0.15 s), not the slow levels' 0.2 s (made-up Expert+, 120 BPM: a blue block where a red down cut's swing
    comes in from, 0.17 s after it at NJS 0 and at NJS 16: no mark; 0.12 s after it: a mark)."""
    import preview as PV
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, (njs, gap, meant) in enumerate(((0.0, 0.17, 0), (16.0, 0.17, 0), (0.0, 0.12, 1))):
            notes = [(4.0, 1, 0, 0, 1), (4.0 + gap / 0.5, 1, 1, 1, 1)]
            song = _mini_song(Path(tmp) / f"Zq Speed {k}", {"ExpertPlus": ("ExpertPlus.dat", _v3(notes))})
            info = json.loads((song.folder / "Info.dat").read_text(encoding="utf-8"))
            info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]["_noteJumpMovementSpeed"] = njs
            (song.folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
            song = load_song(song.folder)
            got = sum(1 for p in PV.find_problems(song.levels[0]) if p["kind"] == "blocked")
            if got != meant:
                fails.append(f"preview r1: Expert+ at NJS {njs:g}, a block in a swing's way {gap} s after it: {got} marks, "
                             f"meant {meant} (NJS 0 is the default 16: a 0.15 s window)")
    return fails


def preview_r1_odd_cut_checks() -> list[str]:
    """1.9.1, the preview's audit (found on the way): a block cut a way that is none of the game's nine (as a
    Mapping Extensions angle, or a broken file) no longer stops the preview: the flow is not judged across it
    and a multi-note hit of it has no shape (made-up Hard, 120 BPM: such a block before a dot, between two cuts,
    stacked on another)."""
    import preview as PV
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, notes in enumerate(([(2.0, 1, 0, 0, 9), (2.5, 1, 0, 0, 8)], [(2.0, 1, 0, 0, 1), (2.5, 1, 0, 0, 9), (3.0, 1, 0, 0, 1)],
                                   [(2.0, 1, 0, 0, -1), (2.5, 1, 0, 0, 8), (3.0, 1, 0, 0, 0)],
                                   [(2.0, 1, 0, 0, 1005), (2.0, 1, 1, 0, 1005), (2.5, 2, 0, 1, 1200)])):
            song = _mini_song(Path(tmp) / f"Zq Odd {k}", {"Hard": ("Hard.dat", _v3(notes))})
            try:
                PV.find_problems(song.levels[0])
                PV.build_page(song.folder, with_audio=False)
            except Exception as e:  # noqa: BLE001
                fails.append(f"preview r1: blocks cut {[n[4] for n in notes]} stop the preview ({type(e).__name__}: {e})")
    return fails


def preview_light_checks() -> list[str]:
    """preview.py's scene lights: each environment's own layout of basic lights (a newer environment's
    lights and switches by the game's names; the classic types in a classic one), the roles light
    groups take by their names, the index filters (chunks and sections sized as the game sizes them, the
    limit), and the light groups' show as the game plays it: a wave lights the elements one after
    another (the box's events taking their length off its spread), a later event box cancels what an
    earlier one still had to come, a spread leaves the first event alone unless set to reach it and
    gives the last element all of it, a fade is read rising, along its easing, and a light fading out
    keeps its colour; colour boost read. And the game's own rules (made-up shows): .NET's random
    generator behind random filters (their order and their limit's pick, with the seed), step and offset
    with no step, the limit's gaps (unless the limit is set to count in a spread too), only the first box
    in a group over an element, a later group cutting each element's events where it reaches that
    element (a colour on its beat, a turn after it), turns with loops and ways (and flipped), the easings
    the game knows (others come at once; a fade never overshoots, a turn does), strobes (blinking or
    pulsing, an extend starting them again), the first event coming at once, a long fast strobe read
    coarser rather than cut short, v4 colour events at once, faded and extended."""
    import types
    import numpy as np
    import preview as PV
    fails = []
    slots, roles = PV.light_layout("BritneyEnvironment")
    if slots.get(6) != 106 or slots.get(5) != 5 or 12 in slots or roles.get(106) != 0 or roles.get(108) != 4:
        fails.append(f"preview lights: Britney's basic lights not read by their names: {slots} {roles}")
    slots, roles = PV.light_layout("DefaultEnvironment")
    if any(slots.get(t) != t for t in (0, 1, 2, 3, 4, 5, 8, 9, 12, 13)) or any(roles.get(t) != t for t in range(5)):
        fails.append(f"preview lights: a classic environment lost its classic layout: {slots} {roles}")
    if PV.light_layout("NoSuchEnvironment")[0].get(2) != 2:
        fails.append("preview lights: an unknown environment does not get the classic layout")
    want = {"Lasers: Left": 2, "Main Lasers: Top Right": 3, "Runway: Runway": 4, "Chevron: Main": 4,
            "Background: Clouds": 0, "Rings: Big Ring": 1, "Hoops: Hoop L1": 2, "Lasers Top: SideSet 01 R": 3,
            "Structures: Background Towers Left": 0, "Top Lasers: TopLasersSet01 Local": 1}
    got = {k: PV.light_role(k) for k in want}
    if got != want:
        fails.append(f"preview lights: light groups take the wrong roles: { {k: v for k, v in got.items() if want[k] != v} }")
    units = lambda n, **f: [u[0] for u in PV._units(n, f)]  # noqa: E731
    if units(10, f=1, p=2, t=1) != [5, 6, 7, 8, 9] or units(10, f=2, p=1, t=3) != [1, 4, 7] \
            or units(4, f=1, p=1, t=0, r=1) != [3, 2, 1, 0] or units(10, f=1, p=1, t=0, l=0.5) != [0, 1, 2, 3, 4] \
            or [u for u in PV._units(6, {"f": 1, "p": 1, "c": 3})] != [[0, 1], [2, 3], [4, 5]]:
        fails.append("preview lights: index filters (sections, step and offset, reverse, limit, chunks) read wrong")
    song = types.SimpleNamespace(beat_to_sec=lambda b, ch=None: b * 0.5, folder=Path("."), info={}, info_version="2.0.0")

    def show(color=(), rotation=(), boost=()):
        raw = {"version": "3.0.0", "lightColorEventBoxGroups": list(color), "lightRotationEventBoxGroups": list(rotation),
               "colorBoostBeatmapEvents": list(boost), "basicBeatmapEvents": []}
        return types.SimpleNamespace(raw=raw, bpm_changes=[], characteristic="Standard", difficulty="Expert")

    def at(series, t):
        p = [x for x in series if x[0] <= t + 1e-9]
        return p[-1] if p else None

    every = {"f": 1, "p": 1, "t": 0}
    # group 18 of Britney: the left speaker lights (96 elements), the left lasers' role
    on = lambda b, w=0.0: {"b": b, "g": 18, "e": [{"f": every, "w": w, "d": 1, "r": 0, "t": 1, "e": [{"b": 0, "i": 0, "c": 0, "s": 1.0}]}]}  # noqa: E731
    off = lambda b: {"b": b, "g": 18, "e": [{"f": every, "w": 0, "d": 1, "r": 0, "t": 1, "e": [{"b": 0, "i": 0, "c": 0, "s": 0.0}]}]}  # noqa: E731
    # an environment known to have no light groups (Origins) plays none of a level's event box groups, and the
    # page does not take the level for group-lit there (until 1.9.0 every group played as one on role 1 there)
    grp, _ = PV.group_lights(song, show([on(4)]), "OriginsEnvironment")
    if grp or PV.group_lit(song, show([on(4)]), "OriginsEnvironment") or not PV.group_lit(song, show([on(4)]), "BritneyEnvironment"):
        fails.append(f"preview lights: event box groups played in an environment with no light groups: {sorted(grp)}")
    grp, _ = PV.group_lights(song, show([on(4)]), "BritneyEnvironment")
    p = at(grp.get("2", []), 2.05)
    if not p or abs(p[1] - 1.0) > 0.05 or p[2] < 0.95 or (at(grp["2"], 1.9) or [0, 0])[1] > 0.05:
        fails.append(f"preview lights: a group switched on at beat 4 does not light its role then: {grp.get('2', [])[:4]}")
    grp, _ = PV.group_lights(song, show([on(4, w=4.0), off(6)]), "BritneyEnvironment")
    mid, late = at(grp["2"], 2.6), at(grp["2"], 3.5)   # (a wave over 4 beats, cancelled halfway by the switch off)
    if not mid or not 0.5 < mid[1] < 0.9 or not late or late[1] > 0.05:
        fails.append(f"preview lights: a wave or its cancelling by a later event box is not followed: {grp['2'][:8]}")
    # a turn spread over the elements: only with "affects first" set does the first event fan out
    turn = lambda b, first: {"b": 0, "g": 0, "e": [{"f": every, "w": 0, "d": 1, "s": 40.0, "t": 1, "b": first, "a": 1, "r": 0,  # noqa: E731
                                                     "l": [{"b": 0, "p": 0, "e": -1, "r": 10.0, "o": 0}]}]}
    _, t0 = PV.group_lights(song, show(rotation=[turn(0, 0)]), "BritneyEnvironment")
    _, t1 = PV.group_lights(song, show(rotation=[turn(0, 1)]), "BritneyEnvironment")
    a0, a1 = at(next(iter(t0.values()), []), 0.1), at(next(iter(t1.values()), []), 0.1)
    if not a0 or not a1 or abs(a0[1] - 10.0) > 0.5 or not 25 < a1[1] < 31:
        fails.append(f"preview lights: a turn's spread and its first event are not read as the game does: {a0} {a1}")
    lv = show([on(0)], boost=[{"b": 2, "o": True}, {"b": 6, "o": False}])
    basic, boost = PV._basic_and_boost(song, lv)
    if boost != [[1.0, 1], [3.0, 0]]:
        fails.append(f"preview lights: colour boost not read: {boost}")
    # chunks and sections as the game sizes them (rounded up), the limit's count apart
    if [u for u in PV._units(8, {"f": 1, "p": 1, "c": 3})] != [[0, 1, 2], [3, 4, 5], [6, 7]] \
            or units(8, f=1, p=3, t=0) != [0, 1, 2] or units(8, f=1, p=3, t=2) != [6, 7] \
            or [len(x) for x in PV._filtered(10, {"f": 1, "p": 1, "l": 0.5})] != [10, 5]:
        fails.append("preview lights: chunks, sections or the limit not sized as the game sizes them")

    def page(series, t):                                # (as the page reads a role: preview_page.html, groupAt)
        p = [x for x in series if x[0] <= t + 1e-6]
        if not p:
            return None
        i = len(p) - 1
        a, nx = series[i], series[i + 1] if i + 1 < len(series) else None
        if nx and nx[-1] == 1 and nx[0] > a[0]:
            u = min(1.0, (t - a[0]) / (nx[0] - a[0]))
            return [a[k] + (nx[k] - a[k]) * u for k in range(1, len(a) - 1)]
        return a[1:-1]
    box = lambda b, evs, w=0.0, d=1, r=0.0, t=1, first=0, i=0: {  # noqa: E731
        "b": b, "g": 18, "e": [{"f": every, "w": w, "d": d, "r": r, "t": t, "b": first, "i": i, "e": evs}]}
    # a fade (a "to" event) is read as the game plays it: rising all the way, not dark and then lit at once
    grp, _ = PV.group_lights(song, show([box(0, [{"b": 0, "i": 0, "c": 1, "s": 0.0}, {"b": 8, "i": 1, "c": 1, "s": 1.0}])]),
                             "BritneyEnvironment")
    half = page(grp.get("2", []), 2.0)
    if not half or abs(half[0] - 0.5) > 0.05:
        fails.append(f"preview lights: a fade over 8 beats not read as rising: halfway {half}")
    # a light fading out keeps its colour (a dark point is no white)
    grp, _ = PV.group_lights(song, show([box(0, [{"b": 0, "i": 0, "c": 1, "s": 1.0}, {"b": 4, "i": 1, "c": 1, "s": 0.0}])]),
                             "BritneyEnvironment")
    half = page(grp.get("2", []), 1.0)
    if not half or abs(half[0] - 0.5) > 0.05 or half[2] < 0.95:
        fails.append(f"preview lights: a light fading out loses its colour on the way: halfway {half}")
    # a wave as the game spreads it: the box's events take their length off the spread (the last element
    # starts 0.25 beats after the first for a spread of 1.25 over events lasting a beat); a value spread
    # in waves gives the last element all of it
    cues = [(0.0, 18, "color", [(every, 1.25, 1, 0.0, 1, 0, [(0.0, "on", 0, 1.0, 0), (1.0, "to", 0, 0.0, 0)], 0, 0)])]
    col, _ = PV._element_events(song, show(), cues, {18: {"elements": 8}})
    starts = [v[0][0] for _, v in sorted(col[18].items())]
    if abs(starts[0]) > 1e-6 or abs(starts[-1] - 0.25 * 0.5) > 1e-6:
        fails.append(f"preview lights: a wave's elements not started as the game spreads them: {starts}")
    cues = [(0.0, 18, "rotation", [(every, 0.0, 1, 10.0, 1, 1, [(0.0, "on", 0, 0.0, 0)], 0, 0)])]
    _, rot = PV._element_events(song, show(), cues, {18: {"elements": 8}})
    fan = [v[0][3] for _, v in sorted(rot[18].items())]
    if abs(fan[0]) > 1e-6 or abs(fan[-1] - 10.0) > 1e-6:
        fails.append(f"preview lights: a value spread in waves does not reach its whole value on the last element: {fan}")
    # an eased move: the page follows its curve (ease in: a quarter of the way at half the time)
    cues = [(0.0, 18, "color", [(every, 0.0, 1, 0.0, 1, 0, [(0.0, "on", 0, 0.0, 0), (8.0, "to", 0, 1.0, 1)], 0, 0)])]
    import unittest.mock as um
    with um.patch.object(PV, "_group_cues", lambda s_, l_: cues):
        grp, _ = PV.group_lights(song, show(), "BritneyEnvironment")
    half = page(grp.get("2", []), 2.0)
    if not half or abs(half[0] - 0.25) > 0.05:
        fails.append(f"preview lights: an eased fade not read along its curve: halfway {half}")
    # the random filters: .NET's System.Random (these numbers are .NET's own for the seeds 42 and -5)
    r = PV._NetRandom(42)
    r2 = PV._NetRandom(-5)
    if [r.next(1000) for _ in range(6)] + [r.next(7) for _ in range(4)] != [668, 140, 125, 522, 168, 262, 5, 3, 1, 5] \
            or [r2.next(1000) for _ in range(3)] != [338, 284, 262]:
        fails.append("preview lights: the random filters' generator is not .NET's System.Random")
    rf = lambda **f: {"f": 1, "p": 1, "t": 0, "s": 42, **f}  # noqa: E731
    if PV._filtered(4, rf(n=2)) != ([[2], [0], [3], [1]], [0, 1, 2, 3]) \
            or PV._filtered(4, rf(n=3, l=0.5)) != ([[0], [1], [2], [3]], [1, 2]) \
            or PV._units(4, rf(n=2, l=0.5)) != [[0], [3]] or PV._units(4, rf(n=1, l=0.5)) != [[0], [1]]:
        fails.append("preview lights: a random filter's order or its limit's pick is not the game's: "
                     f"{PV._filtered(4, rf(n=2))} {PV._filtered(4, rf(n=3, l=0.5))} {PV._units(4, rf(n=2, l=0.5))}")
    if PV._units(8, {"f": 2, "p": 3, "t": 0}) != [[3]] or PV._units(4, {"f": 2, "p": 4, "t": 1}) != []:
        fails.append("preview lights: step and offset with no step, or an offset past the end, not read as the game")
    # the limit leaves gaps in a spread unless it is set to count in it ("d" 1: the beat spread)
    gap = lambda also: [(0.0, 18, "color", [(rf(n=3, l=0.5, d=also), 1.0, 2, 0.0, 1, 0, [(0.0, "on", 0, 1.0, None)], 0, 0)])]  # noqa: E731
    beats = lambda c: {e: v[0][-1] for e, v in sorted(c[18].items())}  # noqa: E731
    g0 = beats(PV._element_events(song, show(), gap(0), {18: {"elements": 4}})[0])
    g1 = beats(PV._element_events(song, show(), gap(1), {18: {"elements": 4}})[0])
    if g0 != {1: 1.0, 2: 2.0} or g1 != {1: 0.0, 2: 1.0}:
        fails.append(f"preview lights: a limit's gaps in a step spread not as the game's: {g0} {g1}")
    # only the first box of a group reaches an element (a second box over it is left out)
    two = [(0.0, 18, "color", [(every, 0.0, 1, 0.0, 1, 0, [(0.0, "on", 0, 0.3, None)], 0, 0),
                               (every, 0.0, 1, 0.0, 1, 0, [(0.0, "on", 0, 1.0, None)], 0, 0)])]
    col, _ = PV._element_events(song, show(), two, {18: {"elements": 4}})
    if any(len(v) != 1 or abs(v[0][3] - 0.3) > 1e-9 for v in col[18].values()):
        fails.append(f"preview lights: a second box over the same elements is not left out: {col[18]}")
    # a later group cuts each element's events where it reaches that element (a step: element k at beat 2 + k)
    a_ = (0.0, 18, "color", [(every, 0.0, 1, 0.0, 1, 0, [(0.0, "on", 0, 1.0, None), (3.0, "on", 0, 0.5, None)], 0, 0)])
    b_ = (2.0, 18, "color", [(every, 1.0, 2, 0.0, 1, 0, [(0.0, "on", 0, 0.0, None)], 0, 0)])
    col, _ = PV._element_events(song, show(), [a_, b_], {18: {"elements": 4}})
    cut = {e: [round(x[-1], 3) for x in v] for e, v in sorted(col[18].items())}
    ra = (0.0, 18, "rotation", [(every, 0.0, 1, 0.0, 1, 0, [(0.0, "on", 0, 0.0, None), (2.0, "to", 0, 90.0, 0)], 0, 0)])
    rb = (2.0, 18, "rotation", [(every, 0.0, 1, 0.0, 1, 0, [(0.0, "on", 0, 45.0, None)], 0, 0)])
    _, rot = PV._element_events(song, show(), [ra, rb], {18: {"elements": 2}})
    if cut != {0: [0.0, 2.0], 1: [0.0, 3.0], 2: [0.0, 3.0, 4.0], 3: [0.0, 3.0, 5.0]} \
            or [round(x[-1], 3) for x in rot[18][(0, 0)]] != [0.0, 2.0, 2.0]:
        fails.append(f"preview lights: a later group does not cut each element's events as the game: {cut} {rot[18]}")
    # turns: loops and ways (the short way, clockwise, counter-clockwise), halfway through a linear turn
    tv = lambda loops, way, to: [(0.0, "on", 0, 0.0, None, 0, 0, 0.0), (1.0, "to", 0, to, 0, loops, way, 2.0)]  # noqa: E731
    mid = lambda evs: round(float(PV._turn_states(evs, np.array([0.5]))[0]), 3)  # noqa: E731
    got = [mid(tv(1, 1, 90.0)), mid(tv(0, 2, 90.0)), mid(tv(1, 0, 270.0)), mid(tv(1, 0, 0.0)), mid(tv(0, 0, 180.0))]
    if got != [225.0, -135.0, -225.0, 180.0, 90.0]:
        fails.append(f"preview lights: turns' loops and ways not as the game turns them: {got}")
    # a flipped box turns its degrees and spread the other way, a spread of over a whole turn adds loops
    fl_lv = types.SimpleNamespace(raw={"version": "3.0.0", "lightRotationEventBoxGroups": [{"b": 0, "g": 0, "e": [{
        "f": every, "w": 0, "d": 1, "s": 400.0, "t": 1, "b": 1, "a": 1, "r": 1,
        "l": [{"b": 0, "p": 0, "e": 0, "l": 2, "r": 30.0, "o": 1}]}]}]}, bpm_changes=[], characteristic="Standard",
        difficulty="Expert")
    _, rot = PV._element_events(song, fl_lv, PV._group_cues(song, fl_lv), {0: {"elements": 2}})
    ends = [(round(v[0][3], 3), v[0][5], v[0][6]) for _, v in sorted(rot[0].items())]
    if ends != [(-30.0, 2, 1), (-70.0, 3, 1)]:
        fails.append(f"preview lights: a flipped box or a spread of more than a whole turn not read as the game: {ends}")
    # the easings the game knows (others: at once); a fade stops at its end, a turn swings past it
    out_back = float(PV._ease(np.array([0.5]), 23)[0])
    fade = [(0.0, "on", 0, 0.0, None, 0, 0.0, 0, 2.0, 0.0), (1.0, "to", 0, 1.0, 23, 0, 0.0, 0, 2.0, 2.0)]
    swing = float(PV._turn_states([(0.0, "on", 0, 0.0, None, 0, 0, 0.0), (1.0, "to", 0, 90.0, 23, 0, 0, 2.0)],
                                  np.array([0.5]))[0])
    if PV._ease_of(5) is not None or PV._ease_of(-1) is not None or PV._ease_of(26) != 26 or PV._ease_of(None) != 0 \
            or abs(out_back - 1.0876975) > 1e-4 or abs(float(PV._colour_states(fade, np.array([0.5]))[0][0]) - 1.0) > 1e-9 \
            or not 97 < swing < 99 or len(PV._sample_times([fade[:1] + [fade[1][:4] + (26,) + fade[1][5:]]])) < 30:
        fails.append(f"preview lights: easings not as the game's: out-back {out_back}, a turn {swing}")
    # strobes: 2 a beat at 120 BPM (4 a second) blink, or pulse; an extend starts them again; the first event at once
    st = lambda f, sf, more=(): [(0.0, "on", 0, 1.0, None, f, 0.0, sf, 2.0, 0.0), *more]  # noqa: E731
    br = lambda evs, ts: [round(float(x), 3) for x in PV._colour_states(evs, np.array(ts))[0]]  # noqa: E731
    ext = st(2, 0, [(1.1, "hold", 0, 0.0, None, 0, 0.0, 0, 2.0, 2.2)])
    if br(st(2, 0), [0.1, 0.2, 0.3]) != [1.0, 0.0, 1.0] or br(st(2, 1), [0.0625, 0.125]) != [0.5, 1.0] \
            or br(ext, [1.2, 1.3]) != [1.0, 0.0] or br(st(2, 0), [1.2, 1.3]) != [0.0, 1.0] \
            or br([(1.0, "to", 0, 1.0, 0, 0, 0.0, 0, 2.0, 2.0)], [0.5, 1.0]) != [0.0, 1.0]:
        fails.append("preview lights: strobes (blinking, pulsing, started again by an extend) or a first event "
                     f"not as the game's: {br(st(2, 0), [0.1, 0.2, 0.3])} {br(st(2, 1), [0.0625, 0.125])} {br(ext, [1.2, 1.3])}")
    # a long fast strobe is read more coarsely, never cut short
    fast = [(0.0, 18, "color", [(every, 0.0, 1, 0.0, 1, 0, [(0.0, "on", 0, 1.0, None, 8, 0.0, 1)], 0, 0)])]
    with um.patch.object(PV, "_group_cues", lambda s_, l_: fast), um.patch.object(PV, "MAX_GROUP_POINTS", 60):
        grp, _ = PV.group_lights(song, show(), "BritneyEnvironment")
    ser = grp.get("2", [])
    if not ser or len(ser) > 60 or ser[-1][0] < 25:
        fails.append(f"preview lights: a long strobe cut short or over the point limit: {len(ser)} points, "
                     f"last at {ser[-1][0] if ser else None}")
    # v4: a colour event with no easing, or one the game does not know, comes at once; an extend holds
    ls = {"indexFilters": [{"f": 1, "p": 1, "t": 0}], "lightColorEventBoxes": [{"w": 0, "d": 1, "s": 0, "t": 1, "b": 0, "e": 0}],
          "eventBoxGroups": [{"t": 1, "b": 0, "g": 18, "e": [{"f": 0, "e": 0, "l": [{"b": k, "i": k} for k in range(4)]}]}],
          "lightColorEvents": [{"p": 0, "c": 0, "e": -1, "b": 1.0}, {"p": 0, "c": 0, "e": 5, "b": 0.5},
                               {"p": 0, "c": 0, "e": 0, "b": 0.2}, {"p": 1, "c": 0, "e": -1, "b": 0.0}]}
    v4 = types.SimpleNamespace(raw={"version": "4.0.0"}, bpm_changes=[], characteristic="Standard", difficulty="Expert")
    with um.patch.object(PV, "_lightshow", lambda s_, l_: ls):
        cue = PV._group_cues(song, v4)
    modes = [e[1] for e in cue[0][3][0][6]] if cue else []
    if modes != ["on", "on", "to", "hold"]:
        fails.append(f"preview lights: v4 colour events' easing not read as the game's: {modes}")
    # sections past the group's end run back toward it, as the game counts them (its step: +1 when the
    # section's end is at or after its start, else -1)
    if PV._filtered(4, {"f": 1, "p": 3, "t": 2}) != ([[], [3]], [0, 1]) \
            or PV._filtered(4, {"f": 1, "p": 3, "t": 2, "r": 1}) != ([[], [0]], [0, 1]) \
            or PV._filtered(5, {"f": 1, "p": 4, "t": 3}) != ([[], [], [4]], [0, 1, 2]):
        fails.append("preview lights: a section past the group's end not read as the game: "
                     f"{PV._filtered(4, {'f': 1, 'p': 3, 't': 2})} {PV._filtered(5, {'f': 1, 'p': 4, 't': 3})}")
    # a filter type the game does not know (or none) drops the box; a limit of 0 or less keeps all, one
    # above 1 keeps all and sizes the spreads it counts in for more places
    if PV._filtered(4, {"p": 1, "t": 0}) != ([], []) or PV._filtered(4, {"f": 3, "p": 1}) != ([], []) \
            or PV._filtered(4, {"f": 1, "p": 1, "l": -0.5})[1] != [0, 1, 2, 3] \
            or PV._filtered(4, {"f": 1, "p": 1, "l": 1.5})[1] != [0, 1, 2, 3] \
            or PV._visible_count(4, {"l": 1.5}) != 6 or PV._visible_count(4, {"l": 0.0}) != 4:
        fails.append("preview lights: a filter type, or a limit of 0 or less or above 1, not read as the game")
    wide = lambda lim: [(0.0, 18, "color", [({"f": 1, "p": 1, "t": 0, "l": lim, "d": 1}, 5.0, 1, 0.0, 1, 0,  # noqa: E731
                                              [(0.0, "on", 0, 1.0, None)], 0, 0)])]
    sw = lambda lim: [round(v[0][-1], 3) for _, v in  # noqa: E731
                      sorted(PV._element_events(song, show(), wide(lim), {18: {"elements": 4}})[0][18].items())]
    if sw(1.5) != [0.0, 1.0, 2.0, 3.0] or sw(1.0) != [0.0, 1.667, 3.333, 5.0]:
        fails.append(f"preview lights: a limit above 1 does not size the beat spread it counts in: {sw(1.5)} {sw(1.0)}")
    # a box with no events still takes its elements: it ends their earlier group's events and leaves
    # a later box over them in the same group out
    ev = lambda b, s_: (b, "on", 0, s_, None)  # noqa: E731
    lit = (0.0, 18, "color", [(every, 0.0, 1, 0.0, 1, 0, [ev(0.0, 1.0), ev(4.0, 0.2)], 0, 0)])
    empty = (2.0, 18, "color", [(every, 0.0, 1, 0.0, 1, 0, [], 0, 0)])
    first_empty = (6.0, 18, "color", [(every, 0.0, 1, 0.0, 1, 0, [], 0, 0),
                                      (every, 0.0, 1, 0.0, 1, 0, [ev(0.0, 0.7)], 0, 0)])
    col, _ = PV._element_events(song, show(), [lit, empty, first_empty], {18: {"elements": 2}})
    if any([x[-1] for x in v] != [0.0] for v in col[18].values()):
        fails.append(f"preview lights: a box with no events does not take its elements as the game: {col[18]}")
    # a group the environment does not have plays nothing (the game drops it)
    col, _ = PV._element_events(song, show(), [(0.0, 77, "color", lit[3])], {18: {"elements": 2}})
    if col.get(77):
        fails.append("preview lights: a light group the environment lacks still lights")
    # an extend as an element's first event keeps its own values (a colour extend its colour and
    # brightness, a turn extend its angle)
    tab = PV._colour_table([(0.0, "hold", 1, 0.8, None, 0, 0.0, 0, 2.0, 0.0)])
    turn0 = float(PV._turn_states([(0.0, "hold", 0, 45.0, None, 0, 0, 0.0)], np.array([0.5]))[0])
    if abs(tab[1][0] - 0.8) > 1e-9 or list(tab[2][0]) != [0.0, 1.0, 0.0] or abs(turn0 - 45.0) > 1e-6:
        fails.append(f"preview lights: an extend as the first event does not keep its own values: "
                     f"{tab[1][0]} {list(tab[2][0])} {turn0}")
    # the game's conversions: a spread type other than a wave (1) is a step, a missing one too; a wave
    # over the beat of the box's last listed event; colours other than 0-2 the primary; a v3 way outside
    # 0-2 the short way; yes/no fields only at 1
    raw3 = {"version": "3.0.0", "basicBeatmapEvents": [],
            "lightColorEventBoxGroups": [{"b": 0, "g": 18, "e": [{"f": every, "w": 2.0, "r": 0, "b": 2,
                                                                 "e": [{"b": 0, "i": 0, "c": 5, "s": 1.0, "f": 0, "sf": 3}]}]}],
            "lightRotationEventBoxGroups": [{"b": 0, "g": 0, "e": [{"f": every, "w": 0, "s": 10.0, "a": 1, "r": 2, "b": 2,
                                                                    "l": [{"b": 0, "p": 0, "e": -1, "r": 30.0, "o": 7}]}]}]}
    lv3 = types.SimpleNamespace(raw=raw3, bpm_changes=[], characteristic="Standard", difficulty="Expert")
    cues = PV._group_cues(song, lv3)
    cb = next(c for c in cues if c[2] == "color")[3][0]
    rb = next(c for c in cues if c[2] == "rotation")[3][0]
    if cb[2] != 0 or cb[4] != 0 or cb[5] != 0 or cb[6][0][2] != 0 or cb[6][0][7] != 0 \
            or rb[3] != 10.0 or rb[5] != 0 or rb[6][0][3] != 30.0 or rb[6][0][6] != 0:
        fails.append(f"preview lights: a box's or an event's fields not converted as the game: {cb} {rb}")
    stepw = [(0.0, 18, "color", [(every, 2.0, 0, 0.0, 0, 0, [ev(0.0, 1.0)], 0, 0)])]
    wave_last = [(0.0, 18, "color", [(every, 2.0, 1, 0.0, 1, 0, [ev(0.0, 1.0), ev(1.5, 0.5), ev(1.0, 0.2)], 0, 0)])]
    st0 = [v[0][-1] for _, v in sorted(PV._element_events(song, show(), stepw, {18: {"elements": 2}})[0][18].items())]
    wl = [v[0][-1] for _, v in sorted(PV._element_events(song, show(), wave_last, {18: {"elements": 2}})[0][18].items())]
    if st0 != [0.0, 2.0] or wl != [0.0, 1.0]:
        fails.append(f"preview lights: a step's spread, or a wave over its last listed event, not as the game: {st0} {wl}")
    # a role's brightness counts the elements the show never reaches as dark: one lit of sixteen is dim
    one = [(0.0, 18, "color", [({"f": 2, "p": 0, "t": 1000}, 0.0, 1, 0.0, 1, 0, [ev(0.0, 1.0)], 0, 0)])]
    with um.patch.object(PV, "_group_cues", lambda s_, l_: one):
        grp, _ = PV.group_lights(song, show(), "BritneyEnvironment")
    p1 = at(grp.get("2", []), 1.0)
    want1 = 0.5 / PV.GROUP_REPS + 0.5
    if not p1 or abs(p1[1] - want1) > 0.02:
        fails.append(f"preview lights: one lit element of a group reads as the whole group lit: {p1} (want {want1:.3f})")
    # two colours fading at different speeds in one role (made up: three quarters of the lights in the
    # primary colour fading out over a beat, the rest white and staying): the brightness and each
    # colour's light run straight, their mix bends; the page's straight lines between its points follow it
    out_ = lambda q: ({"f": 1, "p": 4, "t": q}, 0.0, 1, 0.0, 1, 0, [ev(0.0, 1.0), (1.0, "to", 0, 0.0, 0)], 0, 0)  # noqa: E731
    fades = [(0.0, 18, "color", [out_(0), out_(1), out_(2),
                                 ({"f": 1, "p": 4, "t": 3}, 0.0, 1, 0.0, 1, 0, [(0.0, "on", 2, 1.0, None)], 0, 0)])]
    with um.patch.object(PV, "_group_cues", lambda s_, l_: fades):
        grp, _ = PV.group_lights(song, show(), "BritneyEnvironment")
    col, _ = PV._element_events(song, show(), fades, {18: {"elements": 96}})
    worst = 0.0
    for tt in np.arange(0.02, 0.5, 0.01):
        tot, top, cw = 0.0, 0.0, np.zeros(3)
        for v in col[18].values():
            b_, c_ = PV._colour_states(v, np.array([tt]))
            b_ = max(float(b_[0]), 0.0)
            tot, top, cw = tot + b_, max(top, b_), cw + c_[0] * b_
        bt = 0.5 * tot / PV.GROUP_REPS + 0.5 * top
        truth = cw / max(cw.sum(), 1e-9) * bt
        pg = page(grp["2"], tt)
        shown_ = np.array([pg[1], pg[2], 1 - pg[1] - pg[2]]) * pg[0]
        worst = max(worst, float(np.abs(shown_ - truth).max()))
    if worst > 0.08:
        fails.append(f"preview lights: two colours fading at different speeds read off their mix by {worst:.2f}")
    # a role's turn: its elements read within half a turn of each other (170 and 190 degrees: about 180, not 0)
    fan = [(0.0, 18, "rotation", [(every, 0.0, 1, 20.0, 1, 1, [(0.0, "on", 0, 170.0, None)], 0, 0)])]
    with um.patch.object(PV, "_group_cues", lambda s_, l_: fan):
        _, trn = PV.group_lights(song, show(), "BritneyEnvironment")
    pt = at(next(iter(trn.values()), []), 1.0)
    if not pt or abs(abs(pt[1]) - 180.0) > 2.0:
        fails.append(f"preview lights: a role's turn averages its elements across the half turn: {pt}")
    print("preview lights: environments' own layouts, group roles, filters, waves, cancelling, spreads, fades, "
          "easing, boost, random filters, limits, first boxes, cuts, turns, strobes, v4 events, sections past the end, "
          "empty boxes, first extends, the game's field conversions, role averages and colour mixes read"
          if not fails else "preview lights: FAILED")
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
    # turning lights sway back, never round, as the game turns them (preview.py reads the files the game's
    # way: it turns the short way unless a turn's way is written): a ring (made up) swings half a turn and
    # more in a loud part, and each element lands on each of its angles with no whole turn added
    import types
    import preview as PV
    to_beat = LS.plain_beats(BPM)
    song = types.SimpleNamespace(beat_to_sec=lambda b, ch=None: b * 60.0 / BPM, folder=Path("."), info={},
                                 info_version="2.0.0")
    spb = 60.0 / BPM
    plan = types.SimpleNamespace(spb=spb, sections=[(2.0, 2.0 + 32 * spb, 3, None)], drops=[], start=2.0,
                                 end=2.0 + 34 * spb, out=2.0 + 33 * spb,
                                 bars=[types.SimpleNamespace(t0=2.0 + 4 * i * spb, t1=2.0 + 4 * (i + 1) * spb) for i in range(8)])
    ring = {"id": 5, "name": "Rings: Test Ring", "tracks": ["rotZ"], "elements": 4}
    sh = LS.Show(env="TestEnvironment")
    LS._group_turns(sh, plan, {"turn": [ring]})
    groups = {5: ring}
    for fmt in ("v3", "v4"):
        if fmt == "v3":
            lv = types.SimpleNamespace(raw={"version": "3.0.0", **LS.v3_parts(sh, to_beat)}, bpm_changes=[],
                                       characteristic="Standard", difficulty="Expert")
            cues = PV._group_cues(song, lv)
        else:
            lv = types.SimpleNamespace(raw={"version": "4.0.0"}, bpm_changes=[], characteristic="Standard",
                                       difficulty="Expert")
            import unittest.mock as um
            with um.patch.object(PV, "_lightshow", lambda s_, l_: LS.v4_lightshow(sh, to_beat)):
                cues = PV._group_cues(song, lv)
        _, rot = PV._element_events(song, lv, cues, groups)
        widest, off = 0.0, []
        for g, els in rot.items():
            for key, v in els.items():
                _te, start, _span, _ease = PV._turn_table(v)
                widest = max([widest] + [abs(b[3] - a_[3]) for a_, b in zip(v, v[1:]) if PV._moves_into(b)])
                off += [(g, round(e[0], 2), e[3], round(float(x), 1)) for e, x in zip(v, start) if abs(x - e[3]) > 1e-6]
        if widest < 180 or off:
            fails.append(f"lights: {fmt}: turning lights go round instead of back (widest swing {widest:.0f}): {off[:3]}")
    # into a drop (made up): a loud part's sway on the bar that ends at the drop, or a calm part's swing
    # home, never comes into the wind-up; the wind-up runs from its first swing to the drop's own hold,
    # and no element goes round on the way
    bar = lambda i: types.SimpleNamespace(t0=2.0 + 4 * i * spb, t1=2.0 + 4 * (i + 1) * spb)  # noqa: E731
    at_b = lambda k: 2.0 + k * spb  # noqa: E731
    plans = {"a loud part into the drop": ([(at_b(0), at_b(16), 3, None), (at_b(16), at_b(32), 3, None)], at_b(16)),
             "a calm part before the drop": ([(at_b(0), at_b(12), 3, None), (at_b(12), at_b(24), 0, None),
                                              (at_b(24), at_b(40), 3, None)], at_b(24))}
    for name, (secs, drop) in plans.items():
        plan = types.SimpleNamespace(spb=spb, sections=secs, drops=[(drop, 1.0)], start=2.0, end=secs[-1][1] + 2 * spb,
                                     out=secs[-1][1] + spb, bars=[bar(i) for i in range(int((secs[-1][1] - 2.0) / (4 * spb)))])
        sh = LS.Show(env="TestEnvironment")
        LS._group_turns(sh, plan, {"turn": [ring]})
        dark0 = drop - LS.BLACKOUT * spb
        winds = sorted(round(dark0 - k * spb, 4) for k in (4.0, 3.0, 2.0, 1.5, 1.0, 0.5))
        inside = [(round(c.t, 4), c.events[0][1]) for c in sh.cues if winds[0] - 1e-3 <= c.t <= drop + 1e-3]
        if inside != [(w, 3) for w in winds] + [(round(drop, 4), -1)]:
            fails.append(f"lights: {name}: the wind-up is not its swings alone up to the drop's hold: {inside}")
        lv = types.SimpleNamespace(raw={"version": "3.0.0", **LS.v3_parts(sh, to_beat)}, bpm_changes=[],
                                   characteristic="Standard", difficulty="Expert")
        _, rot = PV._element_events(song, lv, PV._group_cues(song, lv), groups)
        off = []
        for g, els in rot.items():
            for key, v in els.items():
                _te, start, _span, _ease = PV._turn_table(v)
                off += [(round(e[0], 2), e[3], round(float(x), 1)) for e, x in zip(v, start) if abs(x - e[3]) > 1e-6]
        if off:
            fails.append(f"lights: {name}: a turning light goes round into the drop: {off[:3]}")
    print("lights by the wiki: the music, not the cuts; kick and snare; calm and loud; the drop's wind-up, dark beat (dim "
          "with bombs) and strikes; laser speeds by the notes; no restrike within 1/4 beat; groups' start values, "
          "waves, care; turning lights sway back, never round, into a drop too" if not fails else "lights by the wiki: FAILED")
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
    # walls show: none darker than the game's own darkest walls (a near-black wall is lifted, its hue
    # kept); walls the colour of a hand stay, as three of the game's own schemes have them (until 1.9.1
    # they were made a shade darker, or lighter where darker would not show)
    for w in ("#0a0a0a", "#2a0f3a", "#140604"):
        got = rgb(LK.tidy_colors({"left": "#d01818", "right": "#2060ff", "walls": w})[0]["walls"])
        h0, h1 = LK._hls(rgb(w))[0], LK._hls(got)[0]
        if LK._hls(got)[1] < lim["walls_darkest"] - 0.005 or (LK._hls(rgb(w))[2] > 0.2 and LK._hue_gap(h0, h1) > 3):
            fails.append(f"colours: dark walls {w} not made as bright as the game's darkest walls, hue kept ({LK.to_hex(got)})")
    for hands, w in ((("#d01818", "#2060ff"), "#d41a1a"), (("#6e1010", "#2060ff"), "#701212")):
        got = rgb(LK.tidy_colors({"left": hands[0], "right": hands[1], "walls": w})[0]["walls"])
        if got != rgb(w):
            fails.append(f"colours: walls the colour of a hand ({w} by {hands[0]}) changed ({LK.to_hex(got)})")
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
    # a two-hand down cut in the bottom row with a pose right above it a moment later: its cuts
    # never both turn inward (the hands would swing into each other)
    from bsmap import swing_clash
    ns = [_cube(20.0, 0, 0, 0, 1), _cube(20.0, 3, 0, 1, 1), _cube(20.14, 0, 1, 0, 4), _cube(20.14, 3, 1, 1, 5)]
    clear_entry_sides(ns, 0.15)
    r, b = ns[0], ns[1]
    if swing_clash(r.x, r.y, r.d, b.x, b.y, b.d) or swing_clash(ns[2].x, ns[2].y, ns[2].d, ns[3].x, ns[3].y, ns[3].d):
        return [f"entry sides: a two-hand hit turned to swing into each other: {[(n.x, n.y, n.d) for n in ns]}"]
    # a down cut in the bottom left corner, the other hand's beside it, an up cut right above it a
    # moment later: the lane beside it is in the other hand's way, so the up cut goes a row up (and
    # where the top row is not used stays, never moved to and fro between the two swings' ways)
    from bsmap import blocked_entry
    fails = []
    for top, want in ((True, (0, 2)), (False, (0, 1))):
        ns = [_cube(30.0, 0, 0, 0, 1), _cube(30.0, 1, 0, 1, 1), _cube(30.12, 0, 1, 0, 0)]
        k = clear_entry_sides(ns, 0.13, top)
        if (ns[2].x, ns[2].y) != want or (top and (k != 1 or blocked_entry(ns, 0.13))) or (not top and k):
            fails.append(f"entry sides: an up cut above a down cut beside the other hand's (top row {'used' if top else 'not used'}) "
                         f"moved to {(ns[2].x, ns[2].y)} ({k} fixes), not to {want}")
    return fails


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


def _ls_chant() -> list[str]:
    """Easy: a hook word chanted again right after both hands' down double (under 2 s, nothing cut between)
    swings back up (placement.chanted_again); not after a longer rest, one hand's down cut, two moments
    apart, an up double, nor on another difficulty."""
    import placement as P
    t0 = {0: 10.0, 1: 10.0}
    cases = (("Easy", 10.96, t0, {0: 1, 1: 1}, True), ("Easy", 10.96, t0, {0: 6, 1: 7}, True),
             ("Normal", 10.96, t0, {0: 1, 1: 1}, False), ("Easy", 12.5, t0, {0: 1, 1: 1}, False),
             ("Easy", 10.96, {0: 10.0, 1: 10.4}, {0: 1, 1: 1}, False), ("Easy", 10.96, t0, {0: 1, 1: 0}, False),
             ("Easy", 10.96, t0, {0: 0, 1: 0}, False), ("Easy", 10.96, {0: -9.0, 1: -9.0}, {0: None, 1: None}, False))
    bad = [(d, t, lt, ld) for d, t, lt, ld, want in cases if P.chanted_again(d, t, lt, ld) != want]
    return [f"chant: a hook word chanted again judged wrong (Easy, right after a down double, swings up): {bad}"] if bad else []


def _ls_end_silence() -> list[str]:
    """A new song whose levels' last object would come 2 s or less before its end gets silence up to 3 s after
    it (create_song.end_silence, last_object_end, pad_end): a wall to move for counts to its end, a wall
    beside the lanes and nothing else do not; a song ending later after it gets none."""
    import tempfile
    from bsmap import Bomb, Level, Note, Wall
    fails = []
    lv = Level("Expert", "Standard", "x.dat", "3.3.0", 16.0, 0.0,
               [Note(0, 1, 0, 0, 1, t=90.0)], [Bomb(0, 0, 0, t=91.0)],
               [Wall(0, 1, 0, 1.0, 1, 5, t=91.5, t_end=92.0), Wall(0, 3, 0, 4.0, 1, 5, t=93.0, t_end=95.0)])
    last = create_song.last_object_end({"Expert": lv}, {})
    got = [create_song.end_silence(d, last) for d in (93.4, 94.0, 94.1)] + [create_song.end_silence(10.0, 0.0)]
    if last != 92.0 or got != [1.6, 1.0, 0.0, 0.0]:
        fails.append(f"end silence: the last object (a wall to move for, not one beside the lanes) or the silence after "
                     f"it wrong: last {last}, added {got} (want 92.0, [1.6, 1.0, 0.0, 0.0])")
    with tempfile.TemporaryDirectory() as td:
        w = Path(td) / "x.wav"
        sf.write(str(w), np.full((SR, 2), 0.1, dtype=np.float32), SR, subtype="FLOAT")
        y, sr_ = sf.read(str(create_song.pad_end(w, Path(td), 0.5)), dtype="float32", always_2d=True)
        if len(y) != SR + SR // 2 or float(np.abs(y[SR:]).max()) != 0.0 or float(y[:SR].min()) < 0.099:
            fails.append(f"end silence: a song padded by 0.5 s came out {len(y) / sr_:.3f} s long or changed before its end")
    return fails


def _er1_tree(folder: Path) -> dict:
    """Every file under folder (its .bsmapper too), by its path inside it: a song as a whole."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


class _er1_patch:
    """Module attributes set for a while and put back afterwards: [(module, name, value)]."""

    def __init__(self, pairs):
        self.pairs, self.old = pairs, []

    def __enter__(self):
        for obj, name, value in self.pairs:
            self.old.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)
        return self

    def __exit__(self, *exc):
        for obj, name, value in reversed(self.old):
            setattr(obj, name, value)
        return False


def _er1_v2_song(folder: Path, sets: dict, bpm: float = 120.0, audio: str = "song.egg", **info_extra) -> Path:
    """A song folder with an Info.dat v2: sets = {characteristic: {difficulty: (file name, level data, njs)}}."""
    from bsmap import DIFF_RANK
    folder.mkdir(parents=True)
    info = {"_version": "2.1.0", "_songName": "Self Test", "_songSubName": "", "_songAuthorName": "Self Test",
            "_levelAuthorName": "Self Test", "_beatsPerMinute": bpm, "_songTimeOffset": 0, "_songFilename": audio,
            "_previewStartTime": 1.0, "_previewDuration": 5.0, **info_extra, "_difficultyBeatmapSets": []}
    for ch, levels in sets.items():
        ents = []
        for d, (fn, raw, njs) in sorted(levels.items(), key=lambda kv: DIFF_RANK[kv[0]]):
            ents.append({"_difficulty": d, "_difficultyRank": DIFF_RANK[d], "_beatmapFilename": fn,
                         "_noteJumpMovementSpeed": njs, "_noteJumpStartBeatOffset": 0.0})
            (folder / fn).write_text(json.dumps(raw), encoding="utf-8")
        info["_difficultyBeatmapSets"].append({"_beatmapCharacteristicName": ch, "_difficultyBeatmaps": ents})
    (folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    return folder


def _er1_clicks(path: Path, seconds: float, start: float = 0.0, gain: float = 0.3, fmt: str | None = None) -> np.ndarray:
    """Made-up music: a click and a short low tone on every beat (BPM) from `start` s, silence before it."""
    sr = 22050
    y = np.zeros(int(seconds * sr), np.float32)
    n = np.arange(int(0.12 * sr))
    hit = (np.sin(2 * np.pi * 110 * n / sr) * np.exp(-n / (0.03 * sr))).astype(np.float32)
    t = start
    while t < seconds - 0.2:
        i = int(t * sr)
        y[i:i + len(hit)] += gain * hit[:len(y) - i]
        t += 60.0 / BPM
    y = np.stack([y, y], axis=1)
    if fmt == "vorbis":
        create_song.encode_ogg(y, sr, path)
    else:
        sf.write(str(path), y, sr, format="WAV")
    return y


def _er1_rows(step: float, first: float = 4.0, last: float = 40.0) -> list[tuple]:
    """Both hands in turn every `step` beats (red in lane 1, blue in lane 2, bottom row), each cutting down and up."""
    out, b, i = [], first, 0
    while b < last:
        out.append((b, 1 + i % 2, 0, i % 2, 1 if (i // 2) % 2 == 0 else 0))
        b += step
        i += 1
    return out


def editors_r1_restore_checks(tmp: Path) -> list[str]:
    """restore.py's records of files changed in place: two fixers run in turns (A, B, A) can both be undone,
    latest first, back to the original (until 1.9.1 the first record took the third change over, and each
    --undo waited for the other's); a change made by hand within the same second as a fixer's, seen by the
    fingerprint the fixer kept (record_left), is never put back over without --force. Made-up files."""
    import restore as R
    fails = []
    left = getattr(R, "record_left", lambda *a, **k: None)     # (a fixer keeps the file's fingerprint after its write)
    f = tmp / "er1-restore" / "turns"
    (f / ".bsmapper").mkdir(parents=True)
    (f / "Info.dat").write_text("{}", encoding="utf-8")
    (f / "Hard.dat").write_text("A", encoding="utf-8")

    def change(tool, new):
        R.record_edit(f, "Hard.dat", tool, f".before-{tool}", {"n": 1})
        (f / "Hard.dat").write_text(new, encoding="utf-8")
        left(f, "Hard.dat", tool)

    def cur():
        return (f / "Hard.dat").read_text(encoding="utf-8")
    try:
        change("fix_cubes", "B")
        change("fix_arcs", "C")
        change("fix_cubes", "D")
        got = []
        for tool in ("fix_cubes", "fix_arcs", "fix_cubes"):
            R.undo_edits(f, tool)
            got.append(cur())
        if got != ["C", "B", "A"] or R.load_manifest(f).get("edited") or len(list((f / ".bsmapper").iterdir())) != 1:
            fails.append(f"F6: fixers run in turns (A, B, A) not undone latest first: {got}")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"F6: fixers run in turns: {e.__class__.__name__}: {e}")
    g = tmp / "er1-restore" / "by-hand"
    (g / ".bsmapper").mkdir(parents=True)
    (g / "Hard.dat").write_text("A", encoding="utf-8")
    try:
        R.record_edit(g, "Hard.dat", "fix_walls", ".before-fix_walls", {"n": 1})
        (g / "Hard.dat").write_text("B", encoding="utf-8")
        left(g, "Hard.dat", "fix_walls")
        (g / "Hard.dat").write_text("H", encoding="utf-8")        # (a hand edit, the same second)
        out = R.undo_edits(g, "fix_walls")
        if (g / "Hard.dat").read_text(encoding="utf-8") != "H" or "left as it is" not in out[0]:
            fails.append(f"F7: a change by hand after a fixer put back over without a word: {out}")
        R.undo_edits(g, "fix_walls", force=True)
        if (g / "Hard.dat").read_text(encoding="utf-8") != "A":
            fails.append("F7: --undo --force did not put back the file as it was before the fixer")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"F7: a change by hand after a fixer: {e.__class__.__name__}: {e}")
    print("restore (round 1): fixers in turns undone, a hand edit kept" if not fails else "restore (round 1): FAILED")
    return fails


def _er1_moves_times(f: Path) -> list[float]:
    import figures as FG
    c = json.loads((f / ".bsmapper" / "moves.json").read_text(encoding="utf-8"))
    return [FG.parse_time(s[k]) for s in c["sections"] for k in ("from", "to")] + [FG.parse_time(c["bar_line"])]


def editors_r1_lead_in_checks(tmp: Path) -> list[str]:
    """swap_audio.py --lead-in on a made-up song with a time offset (0.5 s), its audio in song.ogg, its own
    moves, type of music and instrumental mark: a write that fails half way leaves no half-written song.egg
    (E25); every block keeps its moment on the new audio (E3: until 1.9.1 the offset was counted twice); the
    moves move with the audio (E1), the type and mark stay, through --finish too (E2); --undo --dry-run and
    --finish --dry-run change nothing (E9); --undo puts back the whole song, .bsmapper too. A cut
    start drops the lights and lyrics before it instead of piling them up at 0, and the levels' span counts an
    arc's tail (E24). Made from another copy of the recording, the voice cache moves by the two files'
    loudness, not by the copy's (E27)."""
    import contextlib
    import io
    import loudness
    import vocals
    import swap_audio as SA
    from bsmap import load_song
    fails = []
    lv = _v3(_beat_rows(2, 11))
    f = _er1_v2_song(tmp / "er1-lead-in" / "Self Test - Lead", {"Standard": {"Expert": ("ExpertStandard.dat", lv, 16.0)}},
                     audio="song.ogg", _songTimeOffset=0.5)
    y = _er1_clicks(f / "song.ogg", 14.0, fmt="vorbis")
    bs = f / ".bsmapper"
    bs.mkdir()
    (bs / "moves.json").write_text(json.dumps({"bar_line": "0:04.00", "figures": {},
                                               "sections": [{"from": "0:02.00", "to": "0:08.00", "figures": []}]}),
                                   encoding="utf-8")
    (bs / "music_type.txt").write_text("rock\n", encoding="utf-8")
    (bs / "instrumental").write_text("no singing\n", encoding="utf-8")
    before = _er1_tree(f)
    t0 = sorted(n.t + load_song(f).song_offset for n in load_song(f).levels[0].notes)
    m0 = _er1_moves_times(f)

    def broken(src_, dst_, *a, **k):
        Path(dst_).write_bytes(b"half")
        raise OSError("in use")
    try:
        with _er1_patch([(create_song, "write_audio", broken)]):
            SA.lead_in(f, fill=False)
        fails.append("E25: a lead-in whose audio write failed did not stop")
    except OSError:
        if _er1_tree(f) != before:
            fails.append("E25: a write that failed half way left the song changed (a half-written song.egg)")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E25: {e.__class__.__name__}: {e}")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = SA.lead_in(f, fill=False)
        shift = r.get("lead_in_s") or 0.0
        new = load_song(f)
        t1 = sorted(n.t + new.song_offset for n in new.levels[0].notes)
        if not shift or len(t1) != len(t0) or any(abs(a + shift - b) > 2e-3 for a, b in zip(t0, t1)):
            fails.append(f"E3: blocks of a song with a time offset not moved by the lead-in's {shift} s: "
                         f"{[round(b - a, 3) for a, b in zip(t0, t1)][:3]}")
        if any(abs(a + shift - b) > 0.011 for a, b in zip(m0, _er1_moves_times(f))):
            fails.append(f"E1: the song's moves did not move with the audio ({m0} -> {_er1_moves_times(f)})")
        if not (bs / "music_type.txt").is_file() or not (bs / "instrumental").is_file():
            fails.append("E2: the song's type of music or instrumental mark set aside by a lead-in")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"lead-in (round 1): {e.__class__.__name__}: {e}")
    waiting = _er1_tree(f)
    for what, run in (("E9: --undo --dry-run", lambda: SA.undo(f, dry_run=True)),
                      ("E9: --finish --dry-run", lambda: SA.finish(f, dry_run=True))):
        try:
            run()
            if _er1_tree(f) != waiting:
                fails.append(f"{what} changed the song")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"{what}: {e.__class__.__name__}: {e}")
    try:
        if SA.pending_dir(f).exists():
            SA.undo(f)
        if _er1_tree(f) != before:
            fails.append("lead-in --undo did not put back the whole song (.bsmapper included)")
        with contextlib.redirect_stdout(io.StringIO()):
            SA.lead_in(f, fill=False)
        SA.finish(f)
        if not all((bs / n).is_file() for n in ("music_type.txt", "instrumental", "moves.json")):
            fails.append(f"E2: after --finish the song's own records are {sorted(p.name for p in bs.iterdir())}")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"lead-in (round 1): {e.__class__.__name__}: {e}")
    # a cut start: what falls before the new start goes (lights, lyric lines); an arc's tail ends the levels' span
    lv2 = _v3([(b, 1, 0, 0, 1) for b in (14.0, 16.0, 18.0)], arcs=[{"b": 18.0, "c": 0, "x": 1, "y": 0, "d": 1, "mu": 1.0,
                                                                   "tb": 26.0, "tx": 2, "ty": 0, "tc": 0, "tmu": 1.0, "m": 0}])
    lv2["basicBeatmapEvents"] = [{"b": 2.0, "et": 1, "i": 3, "f": 1}, {"b": 14.0, "et": 1, "i": 3, "f": 1}]
    g = _er1_v2_song(tmp / "er1-lead-in" / "Self Test - Late", {"Standard": {"Expert": ("ExpertStandard.dat", lv2, 16.0)}})
    _er1_clicks(g / "song.egg", 20.0, start=6.0, fmt="vorbis")
    (g / ".bsmapper").mkdir()
    (g / ".bsmapper" / "lyrics.lrc").write_text("[00:01.00]zo ka\n[00:07.50]mi lo\n", encoding="utf-8")
    try:
        span = SA.object_span(load_song(g), {})
        if span is None or abs(span[1] - 13.0) > 0.01:
            fails.append(f"E24: the levels' span leaves out an arc's tail ({span}, the tail ends at 13.0 s)")
        with contextlib.redirect_stdout(io.StringIO()):
            r = SA.lead_in(g, fill=False)
        if not (r.get("lead_in_s") or 0) < 0:
            fails.append(f"E24: no cut start ({r.get('lead_in_s')})")
        else:
            ev = json.loads((g / "ExpertStandard.dat").read_text(encoding="utf-8"))["basicBeatmapEvents"]
            lrc = (g / ".bsmapper" / "lyrics.lrc").read_text(encoding="utf-8")
            if len(ev) != 1 or "zo ka" in lrc:
                fails.append(f"E24: a cut start kept what was before it at 0: lights {ev}, lyrics {lrc!r}")
        SA.undo(g)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E24: {e.__class__.__name__}: {e}")
    # another copy of the recording, 6 dB louder: the voice cache moves by the two audio files' difference
    c = _er1_v2_song(tmp / "er1-lead-in" / "Self Test - Copy", {"Standard": {"Expert": ("ExpertStandard.dat", lv, 16.0)}},
                     audio="song.ogg")
    _er1_clicks(c / "song.ogg", 14.0, fmt="vorbis")
    copy_ = tmp / "er1-lead-in" / "louder copy.wav"
    sf.write(str(copy_), 2.0 * y, 22050)
    got = []
    try:
        with _er1_patch([(vocals, "carry_over", lambda old, new, shift, dur, gain=0.0, *a: got.append(gain) or False)]):
            with contextlib.redirect_stdout(io.StringIO()):
                SA.lead_in(c, fill=False, src=copy_)
        old_egg = SA.pending_dir(c) / "files" / "song.ogg"
        lo = [loudness.integrated(*sf.read(str(p), dtype="float32", always_2d=True)) for p in (old_egg, c / "song.egg")]
        if not got or abs(got[0] - (lo[1] - lo[0])) > 0.5:
            fails.append(f"E27: the voice cache of a lead-in from a copy moved by {got} dB; the audio got "
                         f"{lo[1] - lo[0]:.1f} dB louder")
        SA.undo(c)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E27: {e.__class__.__name__}: {e}")
    print("lead-in (round 1): offset, moves, records, dry runs, cut start, copy's loudness" if not fails
          else "lead-in (round 1): FAILED")
    return fails


def editors_r1_retempo_checks(tmp: Path) -> list[str]:
    """swap_audio.py --retempo on a made-up song (a mapper's level and a generated one, no restore point):
    --dry-run changes nothing (E9); the levels keep their moments at the new BPM; restore.py puts back the
    whole song (E4: until 1.9.1 it put back the BPM and left the levels scaled), and so does --retempo --undo
    (E4: until 1.9.1 there was none)."""
    import shutil
    import swap_audio as SA
    import restore as R
    from bsmap import load_song
    fails = []
    lv = _v3(_beat_rows(2, 30))
    f = _er1_v2_song(tmp / "er1-retempo" / "Self Test - Tempo",
                     {"Standard": {"Hard": ("HardStandard.audio.generated.dat", lv, 10.0), "Expert": ("ExpertStandard.dat", lv, 16.0)}})
    _er1_clicks(f / "song.egg", 20.0, fmt="vorbis")
    before = _er1_tree(f)
    t0 = {x.filename: [n.t for n in x.notes] for x in load_song(f).levels}
    try:
        SA.retempo(f, 121.0, dry_run=True)
        if _er1_tree(f) != before:
            fails.append("E9: --retempo --dry-run changed the song")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E9: --retempo --dry-run: {e.__class__.__name__}: {e}")
    for how in ("restore.py", "--retempo --undo"):
        try:
            g = tmp / "er1-retempo" / how.strip("-").replace(" ", "-")
            shutil.copytree(f, g)
            SA.retempo(g, 121.0)
            s = load_song(g)
            if abs(s.bpm - 121.0) > 1e-6 or any(abs(a - b) > 2e-3 for x in s.levels for a, b in zip(t0[x.filename], (n.t for n in x.notes))):
                fails.append("retempo: the levels did not keep their moments at the new BPM")
            if how == "restore.py":
                R.restore(g)
            else:
                SA.undo_tool(g, SA.RETEMPO)
            if _er1_tree(g) != before:
                fails.append(f"E4: {how} after --retempo did not put back the whole song: "
                             f"{sorted(k for k in set(before) | set(_er1_tree(g)) if before.get(k) != _er1_tree(g).get(k))}")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E4: {how} after --retempo: {e.__class__.__name__}: {e}")
    print("retempo (round 1): dry run, restore.py and --undo" if not fails else "retempo (round 1): FAILED")
    return fails


def editors_r1_refill_checks(tmp: Path) -> list[str]:
    """swap_audio.py --refill (the generator stubbed: nothing filled, the parts only taken out): refused while
    a swap that stopped half way waits (E28); after one, each file it changes is recorded, so --refill --undo
    puts back the whole song (until 1.9.1 a copy was kept with no record, the first one for good)."""
    import shutil
    import swap_audio as SA
    fails = []
    lv = _v3(_beat_rows(2, 30))
    f = _er1_v2_song(tmp / "er1-refill" / "Self Test - Refill", {"Standard": {"Expert": ("ExpertStandard.audio.generated.dat", lv, 16.0)}})
    _er1_clicks(f / "song.egg", 20.0, fmt="vorbis")
    before = _er1_tree(f)
    with _er1_patch([(SA, "fill_parts", lambda *a, **k: {}), (SA, "timing_check", lambda *a, **k: {})]):
        pend = SA.pending_dir(f)
        pend.mkdir(parents=True)
        try:
            SA.refill(f, [(4.0, 8.0)])
            fails.append("E28: --refill ran while a swap with no record waited")
        except SystemExit:
            pass
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E28: --refill while a swap waits: {e.__class__.__name__}: {e}")
        shutil.rmtree(pend)
        if _er1_tree(f) != before:
            fails.append("E28: --refill while a swap waited changed the song")
            shutil.rmtree(pend.parent)
            for k, v in before.items():
                (f / k).write_bytes(v)
        try:
            SA.refill(f, [(4.0, 8.0)])
            import restore as R
            if not any(e.get("what") == SA.REFILL for e in R.load_manifest(f).get("edited", [])):
                fails.append("E28: --refill kept no record of the files it changed")
            SA.undo_tool(f, SA.REFILL)
            if _er1_tree(f) != before:
                fails.append("E28: --refill --undo did not put back the whole song")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E28: {e.__class__.__name__}: {e}")
    print("refill (round 1): refused while a swap waits, recorded, undone" if not fails else "refill (round 1): FAILED")
    return fails


def editors_r1_remake_checks(tmp: Path) -> list[str]:
    """swap_audio.py --remake on a made-up song with a mapper's Standard and One Saber level and its moves, no
    restore point (the analysis and the build stubbed; the build writes the records the real one writes):
    the One Saber level is set aside and the report says so (E7); --undo puts back the whole song, .bsmapper
    too (E5: until 1.9.1 the restore point and records stayed as the build left them); audio given from inside
    the song folder works and is undone (E8: until 1.9.1 a FileNotFoundError); a build that fails puts the
    song back (E8)."""
    import contextlib
    import io
    import shutil
    from types import SimpleNamespace
    import difficulty
    import mapper_moves
    import metrics
    import preview
    import swap_audio as SA
    from bsmap import load_song, set_level_entry
    fails = []
    lv = _v3(_beat_rows(2, 10))

    def make(name):
        f = _er1_v2_song(tmp / "er1-remake" / name, {"Standard": {"Expert": ("ExpertStandard.dat", lv, 16.0)},
                                                       "OneSaber": {"Expert": ("ExpertOneSaber.dat", lv, 16.0)}})
        _er1_clicks(f / "song.egg", 10.0)
        (f / ".bsmapper").mkdir()
        (f / ".bsmapper" / "moves.json").write_text(json.dumps({"figures": {}, "sections": [
            {"from": "0:01.00", "to": "0:05.00", "figures": []}]}), encoding="utf-8")
        return f

    def fake_add_into(folder, args, wanted):
        from generate import backup, write_manifest
        song = load_song(folder)
        bdir = backup(song)
        fn = "ExpertStandard.audio.generated.dat"
        (folder / fn).write_text(json.dumps(lv), encoding="utf-8")
        set_level_entry(song, "Expert", fn, 16, 0, "Expert (generated)", None)
        song.info_path.write_text(json.dumps(song.info, indent=2), encoding="utf-8")
        create_song.save_song_music_type(folder, "pop")
        write_manifest(bdir, song, [fn], {})
        return 0

    def failing_add_into(folder, args, wanted):
        (folder / "ExpertStandard.audio.generated.dat").write_text("{", encoding="utf-8")
        raise RuntimeError("the build failed")
    new_audio = tmp / "er1-remake" / "new.wav"
    stubs = [(create_song, "write_audio", lambda src, dst, *a, **k: (shutil.copy2(src, dst), {})[1]),
             (create_song, "preview_start", lambda a: 1.0), (create_song, "add_into", fake_add_into),
             (SA.A, "analyze", lambda p: SimpleNamespace(duration=12.0)), (SA, "fitted_bpm", lambda a: 128.0),
             (mapper_moves, "mapper_moves", lambda song: {}), (difficulty, "score", lambda m: 1.0),
             (metrics, "level_metrics", lambda *a, **k: {}), (preview, "find_problems", lambda *a, **k: [])]
    (tmp / "er1-remake").mkdir(parents=True, exist_ok=True)
    _er1_clicks(new_audio, 12.0)
    with _er1_patch(stubs), contextlib.redirect_stdout(io.StringIO()):
        f = make("Self Test - Remake")
        before = _er1_tree(f)
        try:
            r = SA.remake(f, new_audio)
            if (f / "ExpertOneSaber.dat").exists() or "OneSaber" not in json.dumps(r):
                fails.append(f"E7: --remake left the One Saber level in place or did not say it was set aside ({r})")
            SA.undo(f)
            if _er1_tree(f) != before:
                fails.append("E5: --remake --undo did not put back the whole song")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E5: --remake: {e.__class__.__name__}: {e}")
        g = make("Self Test - Inside")
        shutil.copy2(new_audio, g / "bought.wav")
        before = _er1_tree(g)
        try:
            SA.remake(g, g / "bought.wav")
            SA.undo(g)
            if _er1_tree(g) != before:
                fails.append("E8: --remake with audio from the song folder, then --undo, did not put the song back")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E8: --remake with audio from the song folder: {e.__class__.__name__}: {e}")
        h = make("Self Test - Broken")
        before = _er1_tree(h)
        try:
            with _er1_patch([(create_song, "add_into", failing_add_into)]):
                SA.remake(h, new_audio)
            fails.append("E8: a --remake whose build failed did not stop")
        except RuntimeError:
            if _er1_tree(h) != before:
                fails.append("E8: a --remake whose build failed left the song changed")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E8: a --remake whose build failed: {e.__class__.__name__}: {e}")
    print("remake (round 1): other modes, exact --undo, audio inside, failed build" if not fails else "remake (round 1): FAILED")
    return fails


def editors_r1_ladder_checks(tmp: Path) -> list[str]:
    """ladder.py on made-up songs (ratings and the builds stubbed; the builds write the records the real ones
    write): plan() with a kept AI level, in any order of the levels (E19: until 1.9.1 a KeyError); a build that
    fails puts the song back, and --undo then has nothing to do (E10); the restore point is the Info.dat from
    before the ladder, and --undo puts back the whole song, a lightshow the build wrote over and the song's
    records too (E6); a One Saber level made again under a new name leaves no old file in the song, --undo
    puts it back, and the result says why it gained little (the coordinator's 1.9.0 rebuild finding)."""
    from types import SimpleNamespace as NS
    import ladder
    import preview
    import restore as R
    from bsmap import load_song, set_level_entry
    fails = []
    gen, hum = NS(generated=True), NS(generated=False)
    for order in (["Hard", "Expert", "ExpertPlus"], ["Expert", "Hard", "ExpertPlus"]):
        spec = {"Hard": (3.6, gen), "Expert": (3.7, gen), "ExpertPlus": (4.6, hum)}
        try:
            with _er1_patch([(ladder, "ratings", lambda song, mode="Standard": {d: spec[d] for d in order} if mode == "Standard" else {})]):
                p = ladder.plan(NS(levels=[]), keep={"Hard"})
            if "Expert" not in p["remake"] or "Hard" in p["remake"]:
                fails.append(f"E19: plan with a kept AI level ({order}): {p['remake']}")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E19: plan with a kept AI level ({order}): {e.__class__.__name__}: {e}")
    lv = _v3(_beat_rows(2, 20))

    def fake_add_into(folder, args, wanted):
        from generate import backup, write_manifest
        song = load_song(folder)
        bdir = backup(song)
        files = []
        for d in wanted:
            fn = f"{d}Standard.audio.generated.dat"
            (folder / fn).write_text(json.dumps(lv), encoding="utf-8")
            set_level_entry(song, d, fn, 10, 0, f"{d} (generated)", None)
            files.append(fn)
        if (folder / "Lightshow.generated.dat").exists():
            (folder / "Lightshow.generated.dat").write_text('{"new": 1}', encoding="utf-8")
        song.info_path.write_text(json.dumps(song.info, indent=2), encoding="utf-8")
        create_song.save_song_music_type(folder, "pop")
        write_manifest(bdir, song, files, {})
        return 0

    def failing_add_into(folder, args, wanted):
        (folder / "HardStandard.audio.generated.dat").write_text("{", encoding="utf-8")
        raise RuntimeError("the build failed")
    rate = {"Standard": {}, "OneSaber": {}}

    def ratings(song, mode="Standard"):
        return {x.difficulty: (rate[mode].get(x.filename, 2.0), x) for x in song.levels if x.characteristic == mode and x.notes}
    with _er1_patch([(create_song, "add_into", fake_add_into), (preview, "find_problems", lambda *a, **k: []),
                     (ladder, "ratings", ratings)]):
        # a build that fails half way
        f = _er1_v2_song(tmp / "er1-ladder" / "Self Test - Fails", {"Standard": {
            "Hard": ("HardStandard.audio.generated.dat", lv, 10.0), "Expert": ("ExpertStandard.dat", lv, 16.0)}})
        before = _er1_tree(f)
        try:
            with _er1_patch([(create_song, "add_into", failing_add_into)]):
                ladder.apply(f, {"set_aside": [], "displaced": [], "remake": ["Hard"], "relabel": {}, "keep": []})
            fails.append("E10: a ladder whose build failed did not stop")
        except RuntimeError:
            if _er1_tree(f) != before or "nothing" not in str(ladder.undo(f).get("undo")):
                fails.append("E10: a ladder whose build failed left the song changed (or a ladder to undo)")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E10: {e.__class__.__name__}: {e}")
        # a song with mappers' levels only, no restore point, a lightshow the build writes over
        g = _er1_v2_song(tmp / "er1-ladder" / "Self Test - Records", {"Standard": {
            "Easy": ("EasyStandard.dat", lv, 10.0), "Normal": ("NormalStandard.dat", lv, 10.0), "Expert": ("ExpertStandard.dat", lv, 16.0)}})
        (g / "Lightshow.generated.dat").write_text('{"old": 1}', encoding="utf-8")
        info0 = (g / "Info.dat").read_bytes()
        before = _er1_tree(g)
        try:
            ladder.apply(g, {"set_aside": ["Normal"], "displaced": [], "remake": ["Normal"], "relabel": {}, "keep": []})
            if (g / ".bsmapper" / "Info.dat.original").read_bytes() != info0:
                fails.append("E6: the restore point a ladder made is not the Info.dat from before it")
            ladder.undo(g)
            if _er1_tree(g) != before:
                fails.append(f"E6: ladder --undo did not put back the whole song: "
                             f"{sorted(k for k in set(before) | set(_er1_tree(g)) if before.get(k) != _er1_tree(g).get(k))}")
            if "nothing" not in R.restore(g):
                fails.append("E6: restore.py found something to restore after the ladder was undone")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E6: {e.__class__.__name__}: {e}")
        # a One Saber level made again under another name than its old file's
        old_name = "ExpertOneSaber.generated.dat"
        h = _er1_v2_song(tmp / "er1-ladder" / "Self Test - One", {
            "Standard": {"Expert": ("ExpertStandard.dat", lv, 16.0)},
            "OneSaber": {"Normal": ("NormalOneSaber.audio.generated.dat", lv, 10.0), "Expert": (old_name, lv, 12.0)}})
        rate["OneSaber"].update({"NormalOneSaber.audio.generated.dat": 3.40, old_name: 3.72,
                                 "ExpertOneSaber.audio.generated.dat": 3.76})

        def fake_one_saber(folder, args, wanted):
            from generate import backup, write_manifest
            song = load_song(folder)
            bdir = backup(song)
            files = []
            for d in wanted:
                fn = f"{d}OneSaber.audio.generated.dat"
                (folder / fn).write_text(json.dumps(_v3(_beat_rows(2, 22))), encoding="utf-8")
                set_level_entry(song, d, fn, 12, 0, f"{d} (generated)", None, characteristic="OneSaber")
                files.append(fn)
            song.info_path.write_text(json.dumps(song.info, indent=2), encoding="utf-8")
            write_manifest(bdir, song, files, {}, replaced=True)
            return 0
        before = _er1_tree(h)
        try:
            p = ladder.plan(load_song(h))
            if (p.get("one_saber") or {}).get("remake") != ["Expert"]:
                fails.append(f"one saber ladder (round 1): plan {(p.get('one_saber') or {})}")
            with _er1_patch([(create_song, "add_one_saber_into", fake_one_saber)]):
                r = ladder.apply(h, {**p, "remake": [], "set_aside": [], "displaced": [], "relabel": {}})
            named = {x.filename for x in load_song(h).levels} | {"Info.dat"}
            stray = sorted(x.name for x in h.iterdir() if x.is_file() and x.suffix == ".dat" and x.name not in named)
            if stray:
                fails.append(f"one saber ladder (round 1): a level file no Info.dat entry names stayed: {stray}")
            if not any("Expert" in n and "no more sounds" in n for n in r.get("one_saber_notes", [])):
                fails.append(f"one saber ladder (round 1): no note that the Expert made again gained little ({r.get('one_saber_notes')})")
            led = sorted((h / ".bsmapper").glob("ladder-*"))[-1]
            man = json.loads((led / "ladder.json").read_text(encoding="utf-8"))
            if ladder.changed_since(h, led, man) or old_name in man.get("left", {}):
                fails.append(f"one saber ladder (round 1): files as the ladder left them seen as changed "
                             f"({ladder.changed_since(h, led, man)}), or the old file among them ({sorted(man.get('left', {}))})")
            ladder.undo(h)
            if _er1_tree(h) != before:
                fails.append("one saber ladder (round 1): --undo did not put back the whole song")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"one saber ladder (round 1): {e.__class__.__name__}: {e}")
        # made again under its old name: the build (--replace) drops the fixes' record of the old level and its
        # copy; --undo brings them back with the level (until 1.9.1 they were lost)
        same = "ExpertOneSaber.audio.generated.dat"
        h2 = _er1_v2_song(tmp / "er1-ladder" / "Self Test - Same", {
            "Standard": {"Expert": ("ExpertStandard.dat", lv, 16.0)},
            "OneSaber": {"Normal": ("NormalOneSaber.audio.generated.dat", lv, 10.0), "Expert": (same, lv, 12.0)}})
        R.record_edit(h2, same, "fix_cubes", ".before-fix_cubes", {"n": 1})
        (h2 / same).write_text(json.dumps(_v3(_beat_rows(2, 21))), encoding="utf-8")
        rate["OneSaber"][same] = 3.72
        before = _er1_tree(h2)
        try:
            p2 = ladder.plan(load_song(h2))
            with _er1_patch([(create_song, "add_one_saber_into", fake_one_saber)]):
                ladder.apply(h2, {**p2, "remake": [], "set_aside": [], "displaced": [], "relabel": {}})
            if R.load_manifest(h2).get("edited"):
                fails.append("one saber ladder (round 1): the fixes' record of a level made again under its name stayed")
            ladder.undo(h2)
            if _er1_tree(h2) != before:
                fails.append("one saber ladder (round 1): --undo did not bring back the fixes' record of the level made "
                             "again under its name")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"one saber ladder (round 1), the same name: {e.__class__.__name__}: {e}")
    print("ladder (round 1): plan, failed build, restore point, records, One Saber file" if not fails else "ladder (round 1): FAILED")
    return fails


def editors_r1_upgrade_checks(tmp: Path) -> list[str]:
    """upgrade_song.py --loudness --length on a made-up v2 song whose audio is a .wav file, with mods' data
    in its Info.dat and a build record: the new audio is an .egg that Info.dat names (E26: until 1.9.1 Ogg
    Vorbis went into song.wav); Info.dat v4 names the mods' data its own way (E16); the build record keeps
    up with the new file's size (readers-checkers 14); --undo --dry-run changes nothing, also while the game
    runs (E13); --undo puts back the whole song."""
    import game as G
    import upgrade_song as U
    fails = []
    lv = _v3(_beat_rows(2, 20))
    f = _er1_v2_song(tmp / "er1-upgrade" / "Self Test - Upgrade", {"Standard": {"Expert": ("ExpertStandard.dat", lv, 16.0)}},
                     audio="song.wav", _customData={"_contributors": [{"_role": "Kavo", "_name": "Lumi Tor"}]})
    info = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
    info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]["_customData"] = {"_difficultyLabel": "Zarn (Pelo)",
                                                                                  "_requirements": ["Kizmo"]}
    (f / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    _er1_clicks(f / "song.wav", 10.0, gain=0.05)
    (f / ".bsmapper").mkdir()
    (f / ".bsmapper" / "voice_record.json").write_text(json.dumps({"audio_size": (f / "song.wav").stat().st_size,
                                                                   "levels": {}}), encoding="utf-8")
    before = _er1_tree(f)
    gf = {"format": "v4", "version": "1.40.0", "info_version": "4.0.1"}
    try:
        U.upgrade(f, True, True, None, gf, False)
        new = json.loads((f / "Info.dat").read_text(encoding="utf-8"))
        name = (new.get("audio") or {}).get("songFilename", "")
        if not name.endswith(".egg") or (f / "song.wav").exists() or sf.info(str(f / name)).format != "OGG":
            fails.append(f"E26: a .wav song's audio encoded again: Info.dat names {name!r}, song.wav "
                         f"{'still there' if (f / 'song.wav').exists() else 'gone'}")
        e = new["difficultyBeatmaps"][0].get("customData", {})
        if e.get("difficultyLabel") != "Zarn (Pelo)" or e.get("requirements") != ["Kizmo"] or "_difficultyLabel" in e \
                or (new.get("customData") or {}).get("contributors") != [{"role": "Kavo", "name": "Lumi Tor"}]:
            fails.append(f"E16: Info.dat v4 keeps v2's names for the mods' data: {e}, {new.get('customData')}")
        size = json.loads((f / ".bsmapper" / "voice_record.json").read_text(encoding="utf-8"))["audio_size"]
        if not name or not (f / name).exists() or size != (f / name).stat().st_size:
            fails.append("readers-checkers 14: the build record does not name the size of the audio encoded again")
        done = _er1_tree(f)
        import contextlib
        import io
        with _er1_patch([(G, "running", lambda: True)]), contextlib.redirect_stdout(io.StringIO()):
            try:
                U.main([str(f), "--undo", "--dry-run"])
            except SystemExit:
                pass
        if _er1_tree(f) != done:
            fails.append("E13: --undo --dry-run changed the song (while the game ran)")
        U.undo(f)
        if _er1_tree(f) != before:
            fails.append("upgrade (round 1): --undo did not put back the whole song")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"upgrade (round 1): {e.__class__.__name__}: {e}")
    print("upgrade (round 1): audio name, v4 mods' data, build record, undo dry run" if not fails else "upgrade (round 1): FAILED")
    return fails


def editors_r1_merge_checks(tmp: Path) -> list[str]:
    """merge.py and unmerge.py on made-up versions of a song: --find tells titles in other scripts apart
    (E14); the merged song never takes a version's own folder and id, keeps the base's records, writes a note
    speed of 0 out as the speed it played at, and unmerge.py puts everything back (E11, E17, E22); a merge
    that fails half way puts back the originals and PlayerData, and leaves no half-made song (E12); v4 labels
    under the v4 key (E15); the time moves drop v2 tempo events and arcs before 0, move v3 fake objects, and
    fills land on the base's time offset (E21); unmerge.py on a merge with no originals stops with a message
    (E20), and puts back a merge made in an original's folder (E11)."""
    import contextlib
    import io
    import shutil
    import merge
    import unmerge
    from bsmap import load_song
    from types import SimpleNamespace as NS
    fails = []
    root = tmp / "er1-merge"
    cl = root / "CustomLevels"
    cl.mkdir(parents=True)
    # --find
    for i, t in enumerate(("Бзыр", "Ζαλτ", "خوزم", "!!!", "???")):
        _er1_v2_song(cl / f"title {i}", {"Standard": {"Easy": ("EasyStandard.dat", _v3(_beat_rows(2, 4)), 10.0)}}, _songName=t)
    try:
        if [len(g) for g in merge.find_groups(cl)] or len({merge.norm_title(t) for t in ("Бзыр", "Ζαλτ", "خوزم")}) != 3:
            fails.append(f"E14: --find groups titles in other scripts (or of signs only): {merge.find_groups(cl)}")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E14: {e.__class__.__name__}: {e}")
    for p in cl.iterdir():
        shutil.rmtree(p)
    lv1, lv2, lv3 = _v3(_er1_rows(0.5)), _v3(_er1_rows(0.25)), _v3(_er1_rows(1.0))   # (Normal, Expert; Easy)

    def versions():
        a = _er1_v2_song(cl / "Kavo - Lirun (Mapa)", {"Standard": {"Hard": ("HardStandard.dat", lv1, 10.0),
                                                                    "Expert": ("ExpertStandard.dat", lv2, 16.0)}},
                         _songName="Lirun", _songAuthorName="Kavo", _levelAuthorName="Mapa")
        b = _er1_v2_song(cl / "Kavo - Lirun (Mapo)", {"Standard": {"Expert": ("ExpertStandard.audio.generated.dat", lv3, 0.0)}},
                         _songName="Lirun", _songAuthorName="Kavo", _levelAuthorName="Mapo")
        for d in (a, b):
            shutil.copy2(root / "song.egg", d / "song.egg")
        (a / ".bsmapper").mkdir()
        (a / ".bsmapper" / "music_type.txt").write_text("rock\n", encoding="utf-8")
        return a, b
    _er1_clicks(root / "song.egg", 24.0, fmt="vorbis")
    pd = root / "PlayerData.dat"
    stat = lambda lid, d, hs: {"levelId": lid, "difficulty": d, "beatmapCharacteristicName": "Standard",  # noqa: E731
                               "highScore": hs, "playCount": 1}
    pd_text = json.dumps({"version": "2.0.26", "localPlayers": [{"playerId": "1", "playerName": "p", "levelsStatsData": [
        stat("custom_level_Kavo - Lirun (Mapa)", 2, 500), stat("custom_level_Kavo - Lirun (Mapo)", 3, 700)],
        "favoritesLevelIds": []}]})
    pd.write_text(pd_text, encoding="utf-8")
    a, b = versions()
    before = {**{f"a/{k}": v for k, v in _er1_tree(a).items()}, **{f"b/{k}": v for k, v in _er1_tree(b).items()}}
    args = [str(a), str(b), "--base", str(a), "--no-fill", "--playerdata", str(pd), "--archive", str(root / "archive")]
    with _er1_patch([(merge, "game_running", lambda: False), (unmerge, "game_running", lambda: False)]):
        try:
            with _er1_patch([(merge, "migrate_playerdata", lambda *a_, **k_: (_ for _ in ()).throw(OSError("held open")))]), \
                    contextlib.redirect_stdout(io.StringIO()):
                merge.main(args)
            fails.append("E12: a merge whose PlayerData step failed did not stop")
        except OSError:
            left = sorted(p.name for p in cl.iterdir()) + sorted(p.name for p in (root / "archive").iterdir())
            if left != ["Kavo - Lirun (Mapa)", "Kavo - Lirun (Mapo)"] or pd.read_text(encoding="utf-8") != pd_text:
                fails.append(f"E12: a merge that failed half way left {left} (or PlayerData changed)")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E12: {e.__class__.__name__}: {e}")
        for p in list(cl.iterdir()) + list((root / "archive").iterdir()):
            shutil.rmtree(p)
        pd.write_text(pd_text, encoding="utf-8")
        a, b = versions()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                merge.main(args)
            merged = [p for p in cl.iterdir()]
            if len(merged) != 1 or merged[0].name in ("Kavo - Lirun (Mapa)", "Kavo - Lirun (Mapo)"):
                fails.append(f"E11: the merged song took a version's own folder: {[p.name for p in merged]}")
            m = merged[0]
            if not (m / ".bsmapper" / "music_type.txt").is_file():
                fails.append("E17: the merged song lost the base's records")
            low = [x for x in load_song(m).levels if ".Mapo." in x.filename]
            if not low or low[0].difficulty == "Expert" or abs(low[0].njs - 12.0) > 1e-6:
                fails.append(f"E22: an Expert with note speed 0 under another label flies at "
                             f"{[(x.difficulty, x.njs) for x in low]}, not the 12 it played at")
            with _er1_patch([(sys, "argv", ["unmerge.py", str(m)])]), contextlib.redirect_stdout(io.StringIO()):
                unmerge.main()
            after = {**{f"a/{k}": v for k, v in _er1_tree(a).items()}, **{f"b/{k}": v for k, v in _er1_tree(b).items()}}
            scores = json.loads(pd.read_text(encoding="utf-8"))["localPlayers"][0]["levelsStatsData"]
            if after != before or sorted((s["levelId"], s["difficulty"]) for s in scores) != \
                    [("custom_level_Kavo - Lirun (Mapa)", 2), ("custom_level_Kavo - Lirun (Mapo)", 3)]:
                fails.append("E11: unmerge.py did not put back the versions and their scores")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E11: {e.__class__.__name__}: {e}")
        # a merge made in an original's folder (merge.py until 1.9.0), and one with no originals
        for p in list(cl.iterdir()):
            shutil.rmtree(p)
        arc = root / "archive2"
        a, b = versions()
        arc.mkdir()
        for d in (a, b):
            shutil.move(str(d), str(arc / d.name))
        shutil.copytree(arc / a.name, a)
        (a / ".bsmapper" / "merge.json").write_text(json.dumps({"merged": "x", "report": {"base": a.name}, "score_moves": [],
                                                               "originals": [{"from": str(d), "archived_to": str(arc / d.name)}
                                                                             for d in (a, b)]}), encoding="utf-8")
        try:
            with _er1_patch([(sys, "argv", ["unmerge.py", str(a)])]), contextlib.redirect_stdout(io.StringIO()):
                unmerge.main()
            if sorted(p.name for p in cl.iterdir()) != [a.name, b.name] or (a / ".bsmapper" / "merge.json").exists():
                fails.append("E11: unmerge.py of a merge made in an original's folder did not put the originals back")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E11: unmerge.py of a merge made in an original's folder: {e.__class__.__name__}: {e}")
        o = root / "out" / "Kavo - Lirun (merged)"
        (o / ".bsmapper").mkdir(parents=True)
        (o / ".bsmapper" / "merge.json").write_text(json.dumps({"merged": "x", "originals": [], "score_moves": []}), encoding="utf-8")
        try:
            with _er1_patch([(sys, "argv", ["unmerge.py", str(o)])]):
                unmerge.main()
            fails.append("E20: unmerge.py of a merge with no originals did not stop")
        except SystemExit as e:
            if "nothing to put back" not in str(e.code):
                fails.append(f"E20: unmerge.py of a merge with no originals: {e.code}")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            fails.append(f"E20: unmerge.py of a merge with no originals: {e.__class__.__name__}: {e}")
    # a v4 label; the time moves; fills on the base's time offset
    try:
        base_v4 = {"version": "4.0.1", "difficultyBeatmaps": [{"characteristic": "Standard", "difficulty": "Expert",
                                                                "beatmapDataFilename": "E.dat", "lightshowDataFilename": "L.dat",
                                                                "customData": {"difficultyLabel": "Expert (Pelo)"}}]}
        (root / "v4").mkdir()
        (root / "v4" / "L.dat").write_text("{}", encoding="utf-8")
        ent = {"_difficulty": "ExpertPlus", "_beatmapFilename": "E.dat", "_customData": {"difficultyLabel": "Expert (Pelo)",
                                                                                         "_difficultyLabel": "ExpertPlus (Pelo)"},
               "_v4": base_v4["difficultyBeatmaps"][0]}
        cd = merge.v4_info(base_v4, root / "v4", [ent])["difficultyBeatmaps"][0].get("customData", {})
        if cd != {"difficultyLabel": "ExpertPlus (Pelo)"}:
            fails.append(f"E15: a v4 level's label after the merge: {cd}")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E15: {e.__class__.__name__}: {e}")
    try:
        v2 = {"_version": "2.6.0", "_notes": [{"_time": 4, "_lineIndex": 1, "_lineLayer": 0, "_type": 0, "_cutDirection": 1}],
              "_events": [{"_time": 4, "_type": 100, "_value": 0, "_floatValue": 90}, {"_time": 4, "_type": 1, "_value": 1}],
              "_obstacles": [], "_sliders": [{"_colorType": 0, "_headTime": 1, "_headLineIndex": 1, "_headLineLayer": 0,
                                               "_headCutDirection": 1, "_headControlPointLengthMultiplier": 1.0,
                                               "_tailTime": 6, "_tailLineIndex": 1, "_tailLineLayer": 0, "_tailCutDirection": 0,
                                               "_tailControlPointLengthMultiplier": 1.0, "_sliderMidAnchorMode": 0}]}
        v3 = {**_v3([(4.0, 1, 0, 0, 1)], arcs=[{"b": 1.0, "c": 0, "x": 1, "y": 0, "d": 1, "mu": 1.0, "tb": 6.0, "tx": 1,
                                               "ty": 0, "tc": 0, "tmu": 1.0, "m": 0}]),
              "customData": {"fakeColorNotes": [{"b": 8.0, "x": 1, "y": 0, "c": 0, "d": 1}]}}
        own = _er1_v2_song(root / "own", {"Standard": {"Easy": ("EasyStandard.dat", v2, 10.0), "Hard": ("HardStandard.dat", v3, 10.0)}})
        s = load_song(own)
        moved = {x.filename: merge.convert_raw(x, s, lambda t: t - 1.0, 120.0, 0.0)[0] for x in s.levels}
        e2, e3 = moved["EasyStandard.dat"], moved["HardStandard.dat"]
        if any(o.get("_type") == 100 for o in e2["_events"]) or e2["_sliders"] or e3["sliders"] \
                or e3["customData"]["fakeColorNotes"][0]["b"] != 6.0:
            fails.append(f"E21: the time moves: v2 tempo events {e2['_events']}, arcs before 0 {e2['_sliders']}, "
                         f"{e3['sliders']}, a v3 fake block at {e3['customData']['fakeColorNotes']}")
        from bsmap import Note
        gen = NS(notes=[Note(12.0, 1, 0, 0, 1, t=6.0)])
        raw = {"version": "3.3.0", "colorNotes": [], "obstacles": []}
        merge.fill_notes(raw, "3.3.0", gen, [(4.0, 10.0)], 120.0, 0.1, 0.5)
        if [o["b"] for o in raw["colorNotes"]] != [11.0]:
            fails.append(f"E21: a fill at 6.0 s in a song with a 0.5 s time offset at beat {[o['b'] for o in raw['colorNotes']]}, not 11")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E21: {e.__class__.__name__}: {e}")
    print("merge (round 1): titles, own folder, records, NJS 0, failed step, v4 label, time moves, unmerge"
          if not fails else "merge (round 1): FAILED")
    return fails


def editors_r1_generate_checks(tmp: Path) -> list[str]:
    """generate.py: --source naming a level with no blocks stops with a message (E23: until 1.9.1 a traceback);
    --out with --dry-run makes no copy and leaves an earlier one as it is (E23)."""
    import contextlib
    import io
    import generate
    fails = []
    f = _er1_v2_song(tmp / "er1-generate" / "Self Test - Gen", {"Standard": {
        "Hard": ("HardStandard.dat", _v3(_beat_rows(2, 60)), 10.0), "Expert": ("ExpertStandard.dat", _v3([]), 16.0)}})
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            generate.main([str(f), "--source", "Expert", "--no-audio"])
        fails.append("E23: --source naming a level with no blocks did not stop")
    except SystemExit as e:
        if "no blocks" not in str(e.code):
            fails.append(f"E23: --source naming a level with no blocks: {e.code}")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E23: --source naming a level with no blocks: {e.__class__.__name__}: {e}")
    out = tmp / "er1-generate" / "out"
    (out / f.name).mkdir(parents=True)
    (out / f.name / generate.COPY_MARK).write_text("an earlier copy\n", encoding="utf-8")
    (out / f.name / "kept.txt").write_text("x", encoding="utf-8")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            generate.main([str(f), "--out", str(out), "--dry-run", "--no-audio", "--targets", "Easy"])
        if not (out / f.name / "kept.txt").exists() or (out / f.name / "Info.dat").exists():
            fails.append("E23: --out with --dry-run made the copy again")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fails.append(f"E23: --out with --dry-run: {e.__class__.__name__}: {e}")
    print("generate (round 1): empty source, dry run with --out" if not fails else "generate (round 1): FAILED")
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
    in a swing's way moved to its own hand's side, never to and fro between two swings' ways
    (bsmap.clear_entry_sides); an Easy hook word chanted again swinging back up (placement.chanted_again); a
    song ending more than 2 s after its levels' last object (create_song.end_silence); the
    kick's beat under a riff 3:2
    from it (audio.kick_tempo), a 158 BPM song no 79 BPM ballad (audio.music_profile) and the report's note
    for a tempo found over 180 (create_song.tempo_note)."""
    fails = []
    for part in (_ls_arc_turns, _ls_view, _ls_torn_window, _ls_colours, _ls_bomb_stacks, _ls_stack_turns,
                 _ls_crossed_spots, _ls_entry_sides, _ls_chant, _ls_end_silence, _ls_tempo):
        fails += part()
    print("more rules: arcs turned with their blocks, One Saber views, torn windows, colours, bomb stacks, stacks turned, "
          "crossed spots, entry sides, Easy chants, the song's end, tempo and type" if not fails else "more rules: FAILED")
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
    """A hole filled from a generated level: the fill's first swing, a stack cut down right after the level's own
    down cut, and its last one, cut down right before the level's own next down cut, are left out; the swings
    between keep their ways (turning the first over would turn every one after it over too)."""
    from types import SimpleNamespace
    import merge as MG
    fails = []
    raw = {"version": "3.3.0", "colorNotes": [{"b": 4.0, "x": 1, "y": 0, "c": 0, "d": 1}, {"b": 12.0, "x": 1, "y": 0, "c": 0, "d": 1}],
           "bombNotes": [], "obstacles": []}
    gen = SimpleNamespace(notes=[_cube(3.0, 1, 1, 0, 1), _cube(3.0, 1, 0, 0, 1), _cube(3.5, 1, 0, 0, 0), _cube(4.0, 1, 1, 0, 1),
                                 _cube(4.5, 1, 0, 0, 0), _cube(5.0, 1, 1, 0, 1)])
    added = MG.fill_notes(raw, "3.3.0", gen, [(2.5, 6.0)], 120.0, 0.1)
    got = [(o["b"], o["d"]) for o in raw["colorNotes"] if o["b"] not in (4.0, 12.0)]
    if added != 3 or got != [(7.0, 0), (8.0, 1), (9.0, 0)]:
        fails.append(f"merge: the fill's swings at its joins not left out, or the ones between turned ({added} added: {got})")
    raw = {"version": "3.3.0", "colorNotes": [{"b": 4.0, "x": 1, "y": 0, "c": 0, "d": 1}], "bombNotes": [], "obstacles": []}
    gen = SimpleNamespace(notes=[_cube(4.5, 1, 1, 0, 1), _cube(5.0, 1, 0, 0, 0)])
    added = MG.fill_notes(raw, "3.3.0", gen, [(2.5, 10.0)], 120.0, 0.1)
    got = [(o["b"], o["d"]) for o in raw["colorNotes"] if o["b"] != 4.0]
    if added != 2 or got != [(9.0, 1), (10.0, 0)]:
        fails.append(f"merge: a fill swing cut the same way 2.5 s after the level's own left out ({added} added: {got})")
    return fails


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
    # a word keeps its vowel marks and joiners (until 1.9.0 each cut it in two), and k counts only the words the
    # aligner reads: in a line starting with a number, the first word it reads is k == 0 (made-up words)
    got = [(k, w) for k, w, _ in align.line_words("2 دُمی سا\u200cنو ka'vo")]
    if got != [(0, "دُمی"), (1, "سا\u200cنو"), (2, "ka'vo")]:
        fails.append(f"a lyric line's words as the aligner reads them: {got}")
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
            if (short_ := _onset_short(d, m)):
                fails.append(short_)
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
        # a line the voice sings on after the final hit (a tag, "..., oh, those days" after the band's last hit):
        # the level ends on its last syllable and the other sounds after the hit still ring (no block); the hit's
        # own word, a quiet sung outro, a syllable after a long pause and a song without lyrics have no tag
        import types as types_t
        hop_t = 0.01
        rms_t = np.full(3000, 0.05)                         # (a made-up voice: loud to 20 s, then quiet ...)
        rms_t[:2000] = 1.0
        for x0_t, lv_t in ((21.0, 0.8), (21.5, 0.9), (22.2, 0.5), (24.5, 0.9)):   # (... but for the tag's syllables)
            rms_t[int(x0_t / hop_t):int((x0_t + 0.3) / hop_t)] = lv_t

        def voice_of(r_):
            def loud_(t0_, t1_):
                i0_ = int(round(t0_ / hop_t))
                return float(r_[i0_:max(int(round(t1_ / hop_t)), i0_ + 1)].mean())
            return types_t.SimpleNamespace(a=types_t.SimpleNamespace(rms=r_, hop_s=hop_t, loudness=loud_))
        a_t = types_t.SimpleNamespace(voice=voice_of(rms_t), voice_attacks=np.array([20.6, 20.8, 21.0, 21.5, 22.2, 24.5]))
        if P.sung_tag(a_t, 20.5) != [21.0, 21.5, 22.2]:
            fails.append(f"ending: the syllables sung on after the final hit are not its tag ({P.sung_tag(a_t, 20.5)})")
        moms_t = [{"t": t_} for t_ in (19.0, 20.5, 20.8, 21.02, 21.3, 21.52, 22.21, 22.6)]
        a_t.spare_moments = [{"t": 21.1}, {"t": 21.49}]
        stop_t = P._tag_end(moms_t, a_t, 20.5)
        if abs(stop_t - (22.2 + P.TAG_ON_S)) > 1e-9 or [m_["t"] for m_ in moms_t] != [19.0, 20.5, 21.02, 21.52, 22.21] \
                or [m_["t"] for m_ in a_t.spare_moments] != [21.49]:
            fails.append(f"ending: a tag's level does not end on its last syllable, or keeps the ringing after the hit "
                         f"({stop_t:.2f}, {[m_['t'] for m_ in moms_t]}, {[m_['t'] for m_ in a_t.spare_moments]})")
        outro_t = np.where(np.arange(3000) < 2000, 1.0, 0.2)       # (sung on at a fifth of the voice's loudness)
        for why_t, va_t, t_t, r_t in (("the hit's own word", [20.6, 20.7], 20.5, rms_t), ("a quiet outro", [21.0, 21.5], 20.5, outro_t),
                                      ("a syllable after a long pause", [24.5], 22.3, rms_t), ("no lyrics", [], 20.5, rms_t)):
            a_t.voice, a_t.voice_attacks = voice_of(r_t), np.array(va_t)
            moms_t = [{"t": t_} for t_ in (20.5, 20.8, 21.02)]
            if P.sung_tag(a_t, t_t) or P._tag_end(moms_t, a_t, t_t) != t_t or len(moms_t) != 3:
                fails.append(f"ending: {why_t} after the final hit taken for a sung tag")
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
        for script in sorted(SCRIPTS.glob("*.py")):
            if "__main__" not in script.read_text(encoding="utf-8"):
                continue                     # a library module: imported by a script, after its path setup
            if (bad_ := _isolated_import(script)):
                fails.append(bad_)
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
        # ... its first block turned would swing its curve onto the other hand's blocks beside it: its last
        # block turns instead (the arc kept, clear; until 1.9.0 the first turned and the arc went as crowded)

        def nb(t, x, y, c, d):
            n = NA(t * 2, x, y, c, d)
            n.t = t
            return n
        ns6 = [nb(10.0, 1, 0, 0, 2), nb(10.33, 3, 1, 1, 3), nb(10.5, 2, 0, 1, 6), nb(10.67, 2, 2, 1, 8),
               nb(11.33, 2, 0, 1, 6), nb(12.0, 1, 0, 0, 0)]
        arc6 = [{"b": 20.0, "c": 0, "x": 1, "y": 0, "d": 2, "mu": 1, "tb": 24.0, "tx": 1, "ty": 0, "tc": 0, "tmu": 1, "m": 0}]
        EA.turn_arc_heads(ns6, arc6)
        if len(arc6) != 1 or EA.same_way_arcs(ns6, arc6) or EA.crowded_arcs(ns6, arc6) or ns6[0].d != 2 or ns6[-1].d != 1 \
                or arc6[0]["tc"] != 1:
            fails.append(f"arcs: a same-way arc whose first block turned would swing onto the other hand's blocks not turned "
                         f"at its last block ({arc6}, {[(n.t, n.d) for n in ns6 if n.c == 0]})")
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
        # --pace: one step busier gives a busier level (Hard: this short track has room there), and
        # never a calmer one where it has none (Normal: every sound it may use is taken), only faster
        # notes: a higher note speed or, at the difficulty's top one (NJS_CAP, which a level brought up
        # to the usual density can reach already), a shorter reaction time. Easy is never calmer: with
        # its blocks on the grid's lines its hits sit a beat apart on this loop, the next sounds a
        # sixteenth too close for its gaps at that pace (until 1.9.0 it took a few more where its
        # tracked beats, a frame short of the beat apart, slipped under its anchors' spacing; without
        # the voice separator it has room), and its notes come no faster (NJS 10 is its top, and the
        # shortest jump distance keeps its reaction time at 1200 ms)
        import contextlib, io
        from bsmap import reaction_time_ms
        for d_, room in (("Hard", True), ("Normal", False), ("Easy", None)):
            with contextlib.redirect_stdout(io.StringIO()):
                built_ = [create_song.build_levels(wav, [d_], seed=1, pace=p_) for p_ in (0, 1)]
            lv0, lv1 = (b_[4][d_] for b_ in built_)
            rt0, rt1 = (reaction_time_ms(b_[1], b_[4][d_].njs, b_[4][d_].offset) for b_ in built_)
            n0, n1 = len(lv0.notes), len(lv1.notes)
            h0, h1 = (len({round(n.b, 3) for n in lv_.notes}) for lv_ in (lv0, lv1))
            faster = lv1.njs > lv0.njs or (lv1.njs == lv0.njs == create_song.NJS_CAP[d_] and rt1 < rt0 - 1.0)
            if room and n1 <= n0:
                fails.append(f"--pace 1 did not make {d_} busier ({n0} -> {n1} notes)")
            if room is None and (n1 < n0 or (n1 == n0 and h1 < h0)):
                fails.append(f"--pace 1 made {d_} calmer ({n0} -> {n1} notes, {h0} -> {h1} hits)")
            if room is False and (n1 < n0 or (n1 == n0 and h1 < h0) or not faster):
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
        fails += local_import_checks()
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
        fails += lyrics_onset_checks(Path(tmp))
        fails += lyrics_on_voice_checks(Path(tmp))
        fails += voice_stop_checks(Path(tmp))
        fails += audio_edge_checks(Path(tmp))
        fails += fix_timing_more_checks(song, Path(tmp))
        fails += lead_in_checks(song, Path(tmp))
        fails += restore_checks(Path(tmp))
        fails += merge_score_checks(Path(tmp))
        fails += footprint_checks(Path(tmp))
        fails += tools_r1_footprint_checks(Path(tmp))
        fails += tools_r1_evaluate_checks(Path(tmp))
        fails += tools_r1_audit_checks(Path(tmp))
        fails += tools_r1_selftest_checks(Path(tmp))
        fails += figure_checks()
        fails += looks_r1_light_bar_checks()
        fails += looks_r1_light_field_checks()
        fails += looks_r1_figure_length_checks()
        fails += looks_r1_mapper_figure_checks(Path(tmp))
        fails += looks_r1_mapper_backup_checks(Path(tmp))
        fails += looks_r1_mapper_grid_checks()
        fails += looks_r1_game_scheme_checks()
        fails += looks_r1_unknown_key_checks(Path(tmp))
        fails += looks_r1_shape_checks(Path(tmp))
        fails += looks_r1_time_checks()
        fails += looks_r1_save_look_checks(Path(tmp))
        fails += looks_r1_colour_number_checks()
        fails += looks_r1_njs_opening_checks()
        fails += looks_r1_danced_twice_checks()
        fails += looks_r1_doc_count_checks()
        fails += looks_r1_doc_example_checks()
        fails += looks_r1_apply_into_checks()
        fails += hole_checks()
        fails += music_wall_checks()
        fails += sung_line_checks(Path(tmp))
        fails += moves_one_saber_checks(wav, song, Path(tmp))
        fails += figure_in_step_checks(wav)
        fails += rested_figure_checks(wav)
        fails += replay_pose_checks()
        fails += placement_r1_easy_endings_checks()
        fails += placement_r1_hook_offset_checks()
        fails += placement_r1_burst_double_checks()
        fails += placement_r1_easy_turn_checks()
        fails += placement_r1_partner_flow_checks()
        fails += placement_r1_burst_rhythm_checks()
        fails += placement_r1_hook_landing_checks()
        fails += placement_r1_burst_attacks_checks()
        fails += placement_r1_made_up_marks_checks()
        fails += placement_r1_ending_beat_checks()
        fails += placement_r1_on_the_music_checks()
        fails += danced_again_checks()
        fails += flow_dot_reset_checks()
        fails += hook_attack_checks()
        fails += hook_beat_checks()
        fails += one_saber_dance_checks()
        fails += one_saber_blocked_rule_checks()
        fails += level_rule_checks(wav)
        fails += cube_rule_checks()
        fails += multi_hit_checks()
        fails += elements_r1_connector_arc_checks()
        fails += elements_r1_one_saber_arc_checks()
        fails += elements_r1_one_saber_tails_checks()
        fails += elements_r1_dot_rest_checks()
        fails += elements_r1_hand_lead_checks()
        fails += elements_r1_tempo_map_checks()
        fails += elements_r1_arc_landing_checks()
        fails += elements_r1_wall_lane_checks()
        fails += elements_r1_arc_moment_checks()
        fails += elements_r1_chain_arc_checks()
        fails += elements_r1_stack_checks()
        fails += elements_r1_torn_run_checks()
        fails += elements_r1_accent_wall_checks()
        fails += elements_r1_hook_down_checks()
        fails += elements_r1_burst_link_checks()
        fails += elements_r1_ending_lead_checks()
        fails += elements_r1_angle_hit_checks()
        fails += generate_wall_checks()
        fails += wall_rule_checks()
        fails += one_saber_view_checks()
        fails += file_rule_checks(song, Path(tmp))
        fails += wiki_look_checks(song, Path(tmp))
        fails += fix_cubes_more_checks(Path(tmp))
        fails += torn_pose_fix_checks()
        fails += fixers_r1_cube_checks(Path(tmp))
        fails += fixers_r1_arc_checks(Path(tmp))
        fails += fixers_r1_retime_checks(Path(tmp))
        fails += fixers_r1_one_saber_timing_checks(song, Path(tmp))
        fails += fixers_r1_wall_checks(Path(tmp))
        fails += fixers_r1_idle_wall_checks(Path(tmp))
        fails += fixers_r1_wiki_checks(Path(tmp))
        fails += fixers_r1_hand_edit_checks(song, Path(tmp))
        fails += fixers_r1_view_motion_checks(Path(tmp))
        fails += one_saber_ladder_checks(song, Path(tmp))
        fails += format_checks(wav, Path(tmp))
        fails += loudness_checks()
        fails += upgrade_checks(song, Path(tmp))
        fails += upgrade_undo_checks(song, Path(tmp))
        fails += lead_checks()
        fails += crossed_figure_checks(wav)
        fails += dance_word_checks(wav)
        fails += dance_count_checks()
        fails += bar_line_checks(wav)
        fails += beat_model_checks(Path(tmp))
        fails += tempo_change_checks()
        fails += music_phase_checks()
        fails += grid_alignment_checks(Path(tmp))
        fails += studio_grid_checks()
        fails += songbuild_r1_tempo_count_checks()
        fails += songbuild_r1_shift_moves_checks(Path(tmp))
        fails += songbuild_r1_singing_order_checks()
        fails += songbuild_r1_force_given_checks(wav, Path(tmp))
        fails += songbuild_r1_into_marks_checks(Path(tmp))
        fails += songbuild_r1_docstring_checks()
        fails += songbuild_r1_ladder_on_map_checks(wav, Path(tmp))
        fails += songbuild_r1_voice_record_checks(Path(tmp))
        fails += songbuild_r1_cover_pic_checks(Path(tmp))
        fails += songbuild_r1_cover_tags_checks(Path(tmp))
        fails += songbuild_r1_short_clip_checks(Path(tmp))
        fails += songbuild_r1_blank_tags_checks(Path(tmp))
        fails += songbuild_r1_built_before_checks(Path(tmp))
        fails += songbuild_r1_time_offset_checks(song, Path(tmp))
        fails += songbuild_r1_lrc_reader_checks(Path(tmp))
        fails += songbuild_r1_bar_for_lights_checks(wav)
        fails += songbuild_r1_moves_shape_checks(Path(tmp))
        fails += songbuild_r1_tempo_tail_checks()
        fails += songbuild_r1_chain_arc_build_checks()
        fails += songbuild_r1_blades_lights_checks()
        fails += songbuild_r1_blades_tempo_checks()
        fails += songbuild_r1_lightshow_f_checks(Path(tmp))
        fails += songbuild_r1_into_ladder_checks(wav, song, Path(tmp))
        fails += songbuild_r1_one_saber_dip_checks(wav, Path(tmp))
        fails += tempo_map_file_checks(wav, Path(tmp))
        fails += fade_end_checks(wav, Path(tmp))
        fails += move_wall_checks()
        fails += light_checks()
        fails += lightshow_wiki_checks()
        fails += preview_light_checks()
        fails += preview_r1_files_checks()
        fails += preview_r1_check_rule_checks()
        fails += preview_r1_wall_index_checks()
        fails += preview_r1_arc_bomb_checks()
        fails += preview_r1_tempo_checks()
        fails += preview_r1_check_mark_checks()
        fails += preview_r1_flow_dot_checks()
        fails += preview_r1_light_f_checks()
        fails += preview_r1_view_motion_checks()
        fails += preview_r1_light_thin_checks()
        fails += preview_r1_scene_code_checks()
        fails += preview_r1_color_checks()
        fails += preview_r1_clash_pair_checks()
        fails += preview_r1_njs_zero_checks()
        fails += preview_r1_odd_cut_checks()
        fails += pair_arc_checks()
        fails += voice_arc_keep_checks()
        fails += template_line_checks()
        fails += audit_arc_kind_checks()
        fails += checkers_r1_carry_parts_checks(Path(tmp))
        fails += checkers_r1_audit_one_saber_checks(Path(tmp))
        fails += checkers_r1_corpus_checks(Path(tmp))
        fails += checkers_r1_rate_checks(Path(tmp))
        fails += checkers_r1_v2_tempo_checks(Path(tmp))
        fails += checkers_r1_v2_free_wall_checks()
        fails += checkers_r1_no_file_name_checks(Path(tmp))
        fails += checkers_r1_level_names_checks(Path(tmp))
        fails += checkers_r1_time_print_checks()
        fails += checkers_r1_version_check_checks(Path(tmp))
        fails += checkers_r1_audit_parts_checks(Path(tmp))
        fails += checkers_r1_vocals_cli_checks(Path(tmp))
        fails += checkers_r1_clash_checks()
        fails += checkers_r1_flow_checks()
        fails += checkers_r1_v4_custom_data_checks()
        fails += checkers_r1_apostrophe_checks()
        fails += checkers_r1_romanize_checks(Path(tmp))
        fails += checkers_r1_audit_record_checks(Path(tmp))
        fails += checkers_r1_parity_flick_checks()
        fails += checkers_r1_njs_default_checks()
        fails += checkers_r1_minor_checks(Path(tmp))
        fails += checkers_r1_phrase_stretches_checks()
        fails += checkers_r1_wall_index_checks()
        fails += checkers_r1_ending_gave_way_checks()
        fails += checkers_r1_view_tempo_checks(Path(tmp))
        fails += ladder_room_checks()
        fails += quiet_tail_checks(song, Path(tmp))
        fails += lesson_rule_checks()
        fails += editors_r1_restore_checks(Path(tmp))
        fails += editors_r1_lead_in_checks(Path(tmp))
        fails += editors_r1_retempo_checks(Path(tmp))
        fails += editors_r1_refill_checks(Path(tmp))
        fails += editors_r1_remake_checks(Path(tmp))
        fails += editors_r1_ladder_checks(Path(tmp))
        fails += editors_r1_upgrade_checks(Path(tmp))
        fails += editors_r1_merge_checks(Path(tmp))
        fails += editors_r1_generate_checks(Path(tmp))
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
    sys.exit(_verdict(main))
