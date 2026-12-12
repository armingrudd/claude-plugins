"""Watch and review a song's levels in the browser, without the game.

Usage:
    python preview.py "<song folder>" --serve [--difficulty Hard] [--port 8765] [--open]
    python preview.py "<song folder>" [--out <file.html>] [--open] [--no-audio]

The page plays every level of the song (Standard, One Saber, No Arrows, Lawless) in 3D with its audio (blocks, arcs, chains,
bombs, walls), in the level's own colours and lit by its own lightshow, and is made for reviewing, not just watching: problems (flow breaks, blocks in
walls, hands swinging into each other, swings blocked by another block, crossed hands, blocks
hidden or out of reach behind walls, arcs through blocks) are marked on the block and on the
timeline, as errors or, in human-made levels, as style notes; two sabers can swing through
every cut and two levels can play side by side. For an agent reviewing levels (through the
address and window.preview, not in the page's menus) each hand's path can be shown, a section
can loop, and a contact sheet shows the next hit moments at a glance. Nothing is loaded from
the internet.

--serve   runs a small server on this computer only (127.0.0.1) and prints its URL at once
          ({"url": ...}; open it right away, the page comes as soon as it is built), then the
          levels' report. The page is built again when the song's files change and reloads
          itself, so a level that is regenerated shows up by itself. Stop it with Ctrl+C.
The page opens on Hard (or the level nearest to it) at the start of the song.
(file)    writes one self-contained HTML file with the audio packed in, to share or open
          anywhere. Default: a `bsmapper-preview` folder in the system's temp folder (the
          song folder is not touched).

The page's address takes settings (for links and for an agent driving it):
    #level=Hard&t=62.5 (or beat=128) &compare=Expert &strip=12 &sabers=0 &paths=1
    &loop=60-68 &style=0 &fx=0 &hits=0 &panel=0
and `window.preview` offers the same from JavaScript (levels(), level(), compare(), seek(),
seekBeat(), play(), pause(), strip(), sabers(), paths(), styleNotes(), effects(), hits(), cutStrengths(), loop(), problems(),
gotoProblem(), nextProblem(), nextHits(), state()).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import tempfile
import webbrowser
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import (DIFFS, DIR_NAMES, DIR_VEC, _version_of, arc_end_spots, blocked_entry, default_njs,  # noqa: E402
                   arm_cross, half_jump_beats, load_song, mode_entry_window, wall_covers, wall_hides, wall_keeps_out)
import elements as E  # noqa: E402
from elements import arc_path_clear  # noqa: E402
from difficulty import score  # noqa: E402
from metrics import level_metrics, swing_dir, swing_exit_dir, swings  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent / "preview_page.html"
GL_CODE = Path(__file__).resolve().parent / "preview_gl.js"      # the 3D view (three.js)
VENDOR = Path(__file__).resolve().parent / "vendor" / "three"     # three.js, with its LICENSE
LABELS = {"Easy": "Easy", "Normal": "Normal", "Hard": "Hard", "Expert": "Expert", "ExpertPlus": "Expert+"}
# the modes the preview plays (all on the normal grid; 360/90 degree levels need a turning track
# and Lightshow has no blocks): Standard first, the others after it in the level list
MODES = {"Standard": "", "OneSaber": "One Saber", "NoArrows": "No Arrows", "Lawless": "Lawless"}
MAX_AUDIO_MB = 40
# the served page may load only from this server (and the data it carries): nothing from the internet
PAGE_CSP = ("default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; "
            "media-src 'self' blob:; connect-src 'self' blob:; font-src 'self' data:; base-uri 'none'; form-action 'none'")
FLOW_RESET_S = 0.75   # less time than this to cut the same way again counts as a flow break


def _g(d: dict, k: str, default=0):
    """Official v3/v4 files leave out fields whose value is 0."""
    v = d.get(k, default)
    return default if v is None else v


def arcs_and_chains(raw: dict) -> tuple[list[dict], list[dict]]:
    """Every arc and chain of a level file, in beats: arcs as head/tail spot, cut and
    control length; chains as head spot, tail spot, links and squish."""
    major = _version_of(raw).split(".")[0]
    arcs, chains = [], []
    if major == "2":
        for s in raw.get("_sliders", []):
            arcs.append({"b": _g(s, "_headTime"), "c": _g(s, "_colorType"), "x": _g(s, "_headLineIndex"), "y": _g(s, "_headLineLayer"),
                         "d": _g(s, "_headCutDirection"), "mu": _g(s, "_headControlPointLengthMultiplier", 1),
                         "tb": _g(s, "_tailTime"), "tx": _g(s, "_tailLineIndex"), "ty": _g(s, "_tailLineLayer"),
                         "tc": _g(s, "_tailCutDirection"), "tmu": _g(s, "_tailControlPointLengthMultiplier", 1)})
    elif major == "3":
        for s in raw.get("sliders", []):
            arcs.append({k: _g(s, k) for k in ("b", "c", "x", "y", "d", "mu", "tb", "tx", "ty", "tc", "tmu")})
        for s in raw.get("burstSliders", []):
            chains.append({**{k: _g(s, k) for k in ("b", "c", "x", "y", "d", "tb", "tx", "ty")},
                           "n": _g(s, "sc", 3), "s": _g(s, "s", 1)})
    elif major == "4":
        nd = raw.get("colorNotesData", [])
        ad = raw.get("arcsData", [])
        cd = raw.get("chainsData", [])
        pick = lambda tab, i: tab[i] if 0 <= i < len(tab) else {}  # noqa: E731
        for s in raw.get("arcs", []):
            h, t, a = pick(nd, _g(s, "hi")), pick(nd, _g(s, "ti")), pick(ad, _g(s, "ai"))
            arcs.append({"b": _g(s, "hb"), "c": _g(h, "c"), "x": _g(h, "x"), "y": _g(h, "y"), "d": _g(h, "d"), "mu": _g(a, "m"),
                         "tb": _g(s, "tb"), "tx": _g(t, "x"), "ty": _g(t, "y"), "tc": _g(t, "d"), "tmu": _g(a, "tm")})
        for s in raw.get("chains", []):
            h, c = pick(nd, _g(s, "i")), pick(cd, _g(s, "ci"))
            chains.append({"b": _g(s, "hb"), "c": _g(h, "c"), "x": _g(h, "x"), "y": _g(h, "y"), "d": _g(h, "d"),
                           "tb": _g(s, "tb"), "tx": _g(c, "tx"), "ty": _g(c, "ty"), "n": _g(c, "c", 3), "s": _g(c, "s", 1)})
    return arcs, chains


# wrong in any level (everything else is a style choice in human maps): a block in a wall, two
# blocks on one spot, a bomb on a block, and blocks out of time with the music (timing.py)
ALWAYS_ERRORS = {"wall", "spot", "bomb", "silent", "offbeat", "drift"}


def timing_problems(lvl, tf: dict | None) -> list[tuple]:
    """The timing findings of a level (timing.py, as check.py reports them) as (kind, note, text,
    other notes): an off-time block marked on it (and the blocks it is hit with), a drifting
    stretch or level on its first block."""
    if not tf or not lvl.notes:
        return []
    import timing as TM
    notes = lvl.notes
    out = []
    for o in tf.get("off_time", []):
        at = [n for n in notes if abs(n.t - o["t"]) < 0.003]
        if not at:
            continue
        text = ("No sound under this block (it should sit on a hit or a sung syllable)" if o["kind"] == "silent"
                else f"Off the beat ({o['beat_ms']} ms) on a faint sound")
        out.append((o["kind"], at[0], text, at[1:]))
    dr = tf.get("drift") or {}
    if dr.get("whole") is not None:
        out.append(("drift", notes[0], f"The whole level is {TM.describe_lag(dr['whole'])} against the music", ()))
    for s in dr.get("stretches", []):
        first = next((n for n in notes if n.t >= s["t0"] - 1e-3), None)
        if first is not None:
            out.append(("drift", first, f"Blocks {TM.describe_lag(s['lag'])} from {TM.mmss(s['t0'])} to {TM.mmss(s['t1'])} "
                                        "against the rest of the level", ()))
    return out


def find_problems(lvl, timing: dict | None = None, blades=None, bpm: float | None = None) -> list[dict]:
    """What a reviewer should look at, each tied to its moment and blocks (indices into
    lvl.notes): the checks of check.py, pinned to the block so the page can mark it. `timing`:
    the level's timing findings (check.timing_findings), when the song's audio was measured;
    `blades`: the level's sabers (sabers.level_blades), for bombs on a saber's path; `bpm`: the
    song's tempo, for One Saber blocks hidden on screen behind a nearer one (view.py).

    Severity, as check.py rates them: "error" for what is wrong in any level (a block in a
    wall, two blocks on one spot, a bomb on a block, blocks out of time with the music) and for
    everything in a generated level (it promises to follow the strict rules); "style" for the
    rest in human-made levels, where mappers break the strict rules on purpose."""
    notes = lvl.notes
    idx = {id(n): i for i, n in enumerate(notes)}
    out: list[dict] = []

    def add(kind, n, text, others=(), t=None):
        sev = "error" if kind in ALWAYS_ERRORS or lvl.generated else "style"
        out.append({"t": round(n.t if t is None else t, 4), "kind": kind, "sev": sev, "text": text,
                    "notes": [idx[id(n)]] + [idx[id(o)] for o in others if id(o) in idx]})

    for kind, n, text, others in timing_problems(lvl, timing):
        add(kind, n, text, others)
    # a wall right beside a block on the side its swing comes from: the saber goes through the wall
    for n, _w in E.wall_entry_blocks(notes, lvl.walls):
        add("wallside", n, "A wall on the side this block's swing comes from (the saber goes through it)")

    # flow: one hand has to cut (nearly) the same way again with no time to bring the saber
    # back (a reset). Turns of 90 degrees or more flow; slower resets are normal mapping.
    for c in (0, 1):
        prev = None
        for sw in (s for s in swings(notes) if s[0].c == c):
            d = swing_dir(sw)
            if d == 8:
                prev = None          # a dot can be hit either way
                continue
            if prev is not None and sw[0].t - prev[1] < FLOW_RESET_S:
                (x0, y0), (x1, y1) = DIR_VEC[prev[0]], DIR_VEC[d]
                if x0 * x1 + y0 * y1 > 0.01:       # less than 90 degrees apart
                    add("flow", sw[0], f"{'Left' if c == 0 else 'Right'} hand cuts {DIR_NAMES[prev[0]]} then {DIR_NAMES[d]} "
                                       f"{sw[0].t - prev[1]:.2f} s later (no time to reset)")
            prev = (swing_exit_dir(sw), sw[-1].t)     # (a flick leaves the way its last block is cut)
    # blocks inside a wall
    for n in notes:
        w = next((w for w in lvl.walls if w.t - 0.02 <= n.t <= w.t_end and w.d > 0 and wall_covers(w, n.x, n.y)), None)
        if w is not None:
            add("wall", n, "Block inside a wall")
    # two blocks on one spot, hands swinging into each other, crossed hands
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 2), []).append(n)
    for grp in by_t.values():
        seen = {}
        for n in grp:
            if (n.x, n.y) in seen:
                o = seen[(n.x, n.y)]
                add("spot", n, "The same block twice (fix_cubes.py takes the copy out)" if (o.c, o.d) == (n.c, n.d)
                    and abs(o.b - n.b) < 0.001 else "Two blocks on the same spot", [o])
            seen[(n.x, n.y)] = n
        for r in (n for n in grp if n.c == 0):
            for b in (n for n in grp if n.c == 1):
                if r.x <= b.x and ((r.y == b.y and b.x - r.x == 1 and (r.d in (3, 5, 7) or b.d in (2, 4, 6))) or
                                   (r.d in (3, 5, 7) and b.d in (2, 4, 6) and abs(r.y - b.y) < 2)):   # (two rows apart: an arm cross)
                    add("clash", r, "Both hands swing into each other", [b])
                elif r.x > b.x and r.d in (2, 4, 6) and b.d in (3, 5, 7) and abs(r.y - b.y) < 2:
                    add("clash", r, "Both hands swing into each other (arms crossed)", [b])
                elif r.x > b.x and r.y == b.y and (lvl.difficulty in ("Easy", "Normal") or not arm_cross(r, b)):
                    # (official maps cross the arms in a few shapes from Hard on: bsmap.arm_cross)
                    add("crossed", r, "Hands crossed (red right of blue)", [b])
    # a block on the side another block's swing comes in from (with one saber only one arriving with it)
    for a, b in blocked_entry(notes, mode_entry_window(lvl.characteristic, lvl.njs)):
        add("blocked", a, "Another block is in the way of this swing", [b])
    # bombs on a block's spot
    for o in lvl.bombs:
        n = next((n for n in notes if abs(n.t - o.t) < 0.15 and n.x == o.x and n.y == o.y), None)
        if n is not None:
            add("bomb", n, "Bomb on the same spot as a block")
    # blocks coming right after a floor wall in its lanes: hidden behind it until too late
    for n in notes:
        if any(wall_hides(w, n) for w in lvl.walls):
            add("hidden", n, "Block hidden behind a wall until just before it arrives")
    # blocks a wall keeps the player from reaching: past a middle-lane wall, above a crouch wall
    for n in notes:
        if any(wall_keeps_out(w, n) for w in lvl.walls):
            add("reach", n, "A wall keeps the player from reaching this block")
    # a block right behind a block on the same spot, of the other colour or of its own colour straight
    # in front of the eyes: hidden until late
    import placement as PL
    for front, hidden in PL.vision_blocks(notes, PL.VISION_S.get(lvl.difficulty, 0.3)):
        add("vision", hidden, "Block hidden right behind a block of the other colour (its arrow shows too late)"
            if front.c != hidden.c else "Block hidden right in front of the eyes behind a block of its own colour "
            "(its arrow shows too late)")
    # One Saber: a block behind a nearer one for half its time on screen or more (view.py)
    if bpm and lvl.characteristic == "OneSaber" and notes:
        import view as VW
        for m, share, front in VW.level_hidden(lvl, bpm):
            add("view", m, f"Block hidden behind a nearer block for {share:.0%} of its time on screen", [front])
    # a quick crossover: the arms must cross
    for first, second in PL.crossovers(notes, PL.CROSS_S.get(lvl.difficulty, 0.2)):
        add("cross", second, "Quick crossover: this block is on the other hand's side right after its block")
    # a block in an arc's way: on its curve while it runs, or crowding where it lands
    for hb, c, tb, hs, ts in (arc_end_spots(lvl.raw) if lvl.raw else []):
        head, tail = E.cube_at(notes, hb, c, spot=hs), E.cube_at(notes, tb, c, spot=ts)
        if head is not None and tail is not None and not arc_path_clear(head, tail, notes):
            add("arc", tail, "A block in an arc's way (on its curve, or crowding where it lands)")
    # a bomb on an arc's path (the saber follows the arc right through it)
    if lvl.bombs and lvl.raw:
        from elements import arc_path, on_arc_path
        paths = [arc_path(s, 60.0) for s in arcs_and_chains(lvl.raw)[0]]   # (in beats: 60 BPM = one beat a second)
        for o in lvl.bombs:
            if on_arc_path(paths, o.b, o.x, o.y, near=0.9, pad_s=0.1):
                head = min(notes, key=lambda n: abs(n.b - o.b)) if notes else None
                if head is not None:
                    add("arcbomb", head, "A bomb on the path of an arc")
    # a bomb on a saber's path, as the page moves the sabers (sabers.py): in a generated level a bomb
    # a blade's own path comes within 0.4 m of; in a human-made one a bomb the sabers still go
    # through when they dodge (the blade is cutting a block right there)
    if blades is not None and lvl.bombs and notes:
        import sabers as SB
        for o, d, c, why in SB.bomb_findings(blades, lvl.bombs, lvl.generated):
            n = min((m for m in notes if m.c == c), key=lambda m: abs(m.t - o.t), default=None) or min(notes, key=lambda m: abs(m.t - o.t))
            side = "left" if c == 0 else "right"
            add("bombpath", n, f"A bomb {d:.2f} m from the {side} saber as it swings (generated bombs keep {SB.BLADE_CLEAR} m off)"
                if why == "path" else f"A bomb the {side} saber cannot get around (it is cutting a block right there)", t=o.t)
    out.sort(key=lambda p: p["t"])
    return out


def rating_and_movement(song, lvl) -> tuple[float | None, dict]:
    """The level's 1-5 rating, and how the sabers move: cut turns (degrees from swinging straight
    back, part of the rating) and saber travel (grid cells a second, both hands). Both are
    nice-to-haves: never fail the preview over them."""
    try:
        m = level_metrics(song, lvl)
    except Exception:  # noqa: BLE001
        return None, {}
    try:
        s = score(m)
        rated = None if s is None else round(s, 2)
    except Exception:  # noqa: BLE001
        rated = None
    return rated, {"turn": round(m.get("turn_deg", 0.0), 1), "travel": round(m.get("travel_per_s", 0.0), 2)}


# the game's standard colours (The First, 0-255): left/right blocks, left/right lights, walls
DEFAULT_COLORS = {"left": [200, 20, 20], "right": [40, 142, 210], "envLeft": [217, 22, 22],
                  "envRight": [48, 172, 255], "walls": [255, 48, 48]}
# every environment's own default palette, as the game ships it
ENV_COLORS_PATH = Path(__file__).resolve().parent.parent / "references" / "environment-colors.json"
_ENV_COLORS: dict | None = None


def environment_of(song, lvl) -> str:
    """The environment a level is played in: its own pick from the song's list, else the song's."""
    entry = _info_entry(song, lvl)
    names = song.info.get("environmentNames") or song.info.get("_environmentNames") or []
    idx = entry.get("environmentNameIdx", entry.get("_environmentNameIdx"))
    if isinstance(idx, int) and 0 <= idx < len(names):
        return str(names[idx])
    return str(song.info.get("_environmentName") or (names[0] if names else "DefaultEnvironment"))


def environment_palette(name: str) -> dict | None:
    global _ENV_COLORS
    if _ENV_COLORS is None:
        try:
            _ENV_COLORS = json.loads(ENV_COLORS_PATH.read_text(encoding="utf-8"))["environments"]
        except (OSError, ValueError, KeyError):
            _ENV_COLORS = {}
    return _ENV_COLORS.get(name) or _ENV_COLORS.get(name + "Environment")
# light event types the page shows: back lasers, ring lights, left/right lasers, centre lights,
# ring rotation, ring zoom, left/right laser speed
LIGHT_TYPES = {0, 1, 2, 3, 4, 8, 9, 12, 13}
MAX_LIGHT_EVENTS = 30000


def _rgb(c) -> list[int] | None:
    """A colour from Info.dat ({r, g, b} in 0-1, sometimes 0-255, or a hex string) as 0-255 ints."""
    if isinstance(c, str):
        h = c.lstrip("#")
        if len(h) in (6, 8):
            try:
                return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
            except ValueError:
                return None
        return None
    if isinstance(c, dict) and all(k in c for k in ("r", "g", "b")):
        v = [float(c["r"]), float(c["g"]), float(c["b"])]
        scale = 1.0 if max(v) > 1.5 else 255.0
        return [max(0, min(255, round(x * scale))) for x in v]
    return None


def _info_entry(song, lvl) -> dict:
    if song.info_version.startswith("4"):
        return next((b for b in song.info.get("difficultyBeatmaps", [])
                     if b.get("characteristic", "Standard") == lvl.characteristic and b.get("difficulty") == lvl.difficulty), {})
    for s in song.info.get("_difficultyBeatmapSets", []):
        if s.get("_beatmapCharacteristicName", "Standard") == lvl.characteristic:
            for b in s.get("_difficultyBeatmaps", []):
                if b.get("_difficulty") == lvl.difficulty:
                    return b
    return {}


def level_mappers(song, lvl) -> str:
    """Who mapped this level, as its files say: the level's own mappers (v4) or the song's level
    author (v2). Empty when the files do not say."""
    names = [m for m in ((_info_entry(song, lvl).get("beatmapAuthors") or {}).get("mappers") or []) if m]
    if names:
        return ", ".join(names[:3])
    return str(song.info.get("_levelAuthorName") or "")


def _version_tuple(v) -> tuple:
    """"4.0.1" -> (4, 0, 1); anything unreadable -> (0,)."""
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return (0,)


def level_colors(song, lvl) -> dict:
    """The colours this level is played in: its environment's palette (the game's standard one if
    unknown), then the song's colour scheme for this level, then the level's own custom colours
    (SongCore), the last one winning."""
    out = {k: list(v) for k, v in DEFAULT_COLORS.items()}
    pal = environment_palette(environment_of(song, lvl))
    if pal:                                                  # the environment's own palette
        for key, name in (("left", "saberA"), ("right", "saberB"), ("envLeft", "env0"), ("envRight", "env1"), ("walls", "walls")):
            if pal.get(name):
                out[key] = [max(0, min(255, round(x * 255))) for x in pal[name]]
    entry = _info_entry(song, lvl)
    schemes = song.info.get("_colorSchemes") or song.info.get("colorSchemes") or []
    idx = entry.get("_beatmapColorSchemeIdx", entry.get("beatmapColorSchemeIdx"))
    if isinstance(idx, int) and 0 <= idx < len(schemes):
        sc = schemes[idx]
        cs = sc.get("colorScheme", sc)
        if "colorScheme" in sc or not str(song.info.get("version", "")).startswith("4"):
            notes = lights = bool(sc.get("useOverride", True))
        elif _version_tuple(song.info.get("version")) >= (4, 0, 1):
            # (from Info.dat 4.0.1 on the game uses a scheme's block and wall colours only with
            # overrideNotes and its light colours only with overrideLights; older v4 files get both)
            notes, lights = bool(sc.get("overrideNotes")), bool(sc.get("overrideLights"))
        else:
            notes = lights = True
        for key, name, use in (("left", "saberAColor", notes), ("right", "saberBColor", notes),
                               ("envLeft", "environmentColor0", lights), ("envRight", "environmentColor1", lights),
                               ("walls", "obstaclesColor", notes)):
            c = _rgb(cs.get(name)) if use else None
            if c:
                out[key] = c
    cd = entry.get("_customData") or entry.get("customData") or {}
    for key, names in (("left", ("_colorLeft", "colorLeft")), ("right", ("_colorRight", "colorRight")),
                       ("envLeft", ("_envColorLeft", "envColorLeft")), ("envRight", ("_envColorRight", "envColorRight")),
                       ("walls", ("_obstacleColor", "obstacleColor"))):
        c = next((_rgb(cd[n]) for n in names if n in cd), None)
        if c:
            out[key] = c
    return out


def group_lit(song, lvl) -> bool:
    """Does the level light its environment with light groups (v3 event box groups, or those of a v4
    level's lightshow file)? The page draws only the basic lights, so the rest of its scene then
    pulses with the hits."""
    raw = lvl.raw or {}
    major = _version_of(raw).split(".")[0] if raw else "2"
    if major == "3":
        return bool(raw.get("lightColorEventBoxGroups") or raw.get("lightRotationEventBoxGroups"))
    if major == "4":
        name = _info_entry(song, lvl).get("lightshowDataFilename")
        p = song.folder / name if name else None
        if p and p.is_file():
            try:
                return bool(json.loads(p.read_text(encoding="utf-8-sig")).get("eventBoxGroups"))
            except (OSError, ValueError):
                return False
    return False


def light_events(song, lvl) -> list[list]:
    """The level's basic lighting events as [seconds, type, value, brightness] (v2 _events, v3
    basicBeatmapEvents, v4 the song's lightshow file). Group lighting (v3/v4 event boxes) is
    not read; the page then makes lights that pulse with the hits."""
    raw, out = lvl.raw or {}, []
    sec = lambda b: round(song.beat_to_sec(float(b), lvl.bpm_changes), 4)  # noqa: E731
    major = _version_of(raw).split(".")[0] if raw else "2"
    if major == "2":
        for e in raw.get("_events", []):
            if e.get("_type") in LIGHT_TYPES:
                out.append([sec(e.get("_time", 0)), int(e.get("_type", 0)), int(e.get("_value", 0)), float(e.get("_floatValue", 1))])
    elif major == "3":
        for e in raw.get("basicBeatmapEvents", []):
            if e.get("et", 0) in LIGHT_TYPES:
                out.append([sec(e.get("b", 0)), e.get("et", 0), int(e.get("i", 0)), float(e.get("f", 1))])
    else:
        name = _info_entry(song, lvl).get("lightshowDataFilename")
        p = song.folder / name if name else None
        if p and p.is_file():
            try:
                ls = json.loads(p.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                ls = {}
            data = ls.get("basicEventsData", [])
            for e in ls.get("basicEvents", []):
                i = e.get("i", 0)
                d = data[i] if 0 <= i < len(data) else {}
                if d.get("t", 0) in LIGHT_TYPES:
                    out.append([sec(e.get("b", 0)), d.get("t", 0), int(d.get("i", 0)), float(d.get("f", 1))])
    out.sort(key=lambda e: e[0])
    return out[:MAX_LIGHT_EVENTS]


def song_timing(song, levels: list) -> dict:
    """id(level) -> its timing findings (check.timing_findings), measured on the song's audio and
    its separated voice when cached. Empty without the audio or the audio libraries: the preview
    never fails over this."""
    path = song_audio(song)
    if path is None:
        return {}
    try:
        import timing as TM
        from check import timing_findings
        music = TM.music_of(path)
        if music is None:
            return {}
        grid = TM.grid_of(music, song.bpm)
        ht = TM.human_timed(levels)
        return {id(lv): timing_findings(song, lv, music, grid, lv.generated and id(lv) not in ht) for lv in levels if lv.notes}
    except Exception as e:                      # (a nice-to-have: say so, show the rest)
        print(f"timing not measured: {e}", file=sys.stderr)
        return {}


def song_blades(song, levels: list) -> dict:
    """id(level) -> its sabers (sabers.level_blades) for each level with bombs, with the strength of
    the song's own music as the page hears it. Empty when that cannot be worked out: the preview
    never fails over it."""
    if not any(lv.bombs and lv.notes for lv in levels):
        return {}
    try:
        import sabers as SB
        onset, duration = SB.song_onset(song), SB.song_duration(song)
        return {id(lv): SB.level_blades(song, lv, onset, duration) for lv in levels if lv.bombs and lv.notes}
    except Exception as e:                      # (a nice-to-have: say so, show the rest)
        print(f"bombs not measured against the sabers: {e}", file=sys.stderr)
        return {}


def njs_events_s(song, lvl) -> list:
    """A v4.1 level's NJS events with their times in seconds: [t, p, e, d] (njs_events.py)."""
    if not lvl.raw or not str(lvl.version).startswith("4"):
        return []
    import njs_events as NE
    return [[round(song.beat_to_sec(b, lvl.bpm_changes), 4), p, e, d] for b, p, e, d in NE.read(lvl.raw)]


def level_data(song, lvl, timing: dict | None = None, blades=None) -> dict:
    sec = lambda b: round(song.beat_to_sec(b, lvl.bpm_changes), 4)  # noqa: E731
    njs = lvl.njs if lvl.njs > 0.01 else default_njs(lvl.difficulty)
    hj_s = half_jump_beats(song.bpm, njs, lvl.offset) * 60.0 / song.bpm
    arcs, chains = arcs_and_chains(lvl.raw)
    for a in arcs + chains:
        a["t"], a["tt"] = sec(float(a.pop("b"))), sec(float(a.pop("tb")))
    mode = MODES.get(lvl.characteristic, lvl.characteristic)
    rated, move = rating_and_movement(song, lvl)
    return {
        # Standard levels keep their plain id (old links still work); other modes are e.g. "OneSaber-Expert"
        "id": lvl.difficulty if lvl.characteristic == "Standard" else f"{lvl.characteristic}-{lvl.difficulty}",
        "label": LABELS.get(lvl.difficulty, lvl.difficulty),
        "mode": mode,                  # "" for Standard, else e.g. "One Saber"
        "by": level_mappers(song, lvl),   # who mapped it, as the files say
        "file": lvl.filename,
        "generated": lvl.generated,
        "njs": round(njs, 2),
        "hj": round(hj_s, 4),          # half jump: how long a block is in view before it reaches you (s)
        "njsEv": njs_events_s(song, lvl),   # NJS events (v4.1): [s, p, e, d], the speed set relative to njs
        "notes": [[round(n.t, 4), n.x, n.y, n.c, n.d, n.a] for n in lvl.notes],
        "bombs": [[round(o.t, 4), o.x, o.y] for o in lvl.bombs],
        "walls": [[round(w.t, 4), round(w.t_end, 4), w.x, w.y, w.w, w.h] for w in lvl.walls if w.d > 0 and w.w and w.h],
        "arcs": arcs,
        "chains": chains,
        "problems": find_problems(lvl, timing, blades, song.bpm),
        "rated": rated,
        "move": move,
        "colors": level_colors(song, lvl),
        "environment": environment_of(song, lvl),
        "lights": light_events(song, lvl),
        "groupLit": group_lit(song, lvl),
    }


def vendor_files() -> dict[str, Path]:
    """The three.js modules by the name the page imports them with."""
    out = {}
    for f in sorted(VENDOR.rglob("*.js")):
        rel = f.relative_to(VENDOR).as_posix()
        out["three" if rel == "build/three.module.js" else "three/core" if rel == "build/three.core.js" else "three/addons/" + rel] = f
    return out


def import_map(served: bool) -> str:
    """Where the page finds three.js: from the local server, or packed into the page as data:
    URLs (one self-contained file). No path leads to the internet."""
    imports = {}
    for name, f in vendor_files().items():
        if served:
            imports[name] = "/vendor/three/" + f.relative_to(VENDOR).as_posix()
        else:
            imports[name] = "data:text/javascript;base64," + base64.b64encode(f.read_bytes()).decode("ascii")
    return json.dumps({"imports": imports}).replace("</", "<\\/")


def gl_code() -> str:
    return GL_CODE.read_text(encoding="utf-8").replace("</script", "<\\/script")


def start_level(levels: list[dict]) -> str:
    """The level shown first unless one is asked for: Hard, or the Standard level nearest to it."""
    std = [lv for lv in levels if not lv["mode"]] or levels
    rank = {d: i for i, d in enumerate(DIFFS)}
    return min(std, key=lambda lv: (abs(rank.get(lv["id"].split("-")[-1], 2) - rank["Hard"]),
                                    -rank.get(lv["id"].split("-")[-1], 0)))["id"]


def build_page(folder: str | Path, difficulty: str | None = None, with_audio: bool = True,
               audio_url: str | None = None) -> tuple[str, dict]:
    """The page as one HTML string. With audio_url the page streams the audio from there
    (--serve) instead of carrying it inside."""
    song = load_song(folder)
    modes = list(MODES)
    levels = sorted((lv for lv in song.levels if lv.characteristic in MODES),
                    key=lambda lv: (modes.index(lv.characteristic), DIFFS.index(lv.difficulty) if lv.difficulty in DIFFS else 99))
    if not levels:
        raise SystemExit("This song has no levels the preview can play (Standard, One Saber, No Arrows or Lawless).")
    timings = song_timing(song, levels)
    blades = song_blades(song, levels)
    data = {
        "title": song.title or song.folder.name,
        "artist": song.artist,
        "folder": song.folder.name,
        # (names the song in the settings a page keeps over a reload: another song served at the
        # same address later starts afresh, on the first level and at the start)
        "song": f"{zlib.crc32(song.folder.resolve().name.encode('utf-8')):08x}",
        "bpm": song.bpm,
        "levels": [level_data(song, lv, timings.get(id(lv)), blades.get(id(lv))) for lv in levels],
        "live": bool(audio_url),
    }
    ids = [lv["id"] for lv in data["levels"]]
    data["start"] = difficulty if difficulty in ids else start_level(data["levels"])
    data["mapper"] = song_mappers(song)
    cover = song_cover(song)                  # shown in the song card: served, or packed into the page if small
    if cover and audio_url:
        # the address names this song's cover file: the browser keeps covers a while, and the next
        # song served on the same port must not show the last one's
        st = cover.stat()
        data["cover"] = f"/cover?v={zlib.crc32(f'{song.folder.name}|{cover.name}|{st.st_size}|{st.st_mtime_ns}'.encode()):08x}"
    elif cover and cover.stat().st_size <= MAX_COVER_MB * 1e6:
        data["cover"] = f"data:{COVER_TYPES[cover.suffix.lower()]};base64," + base64.b64encode(cover.read_bytes()).decode("ascii")
    audio_b64, note = "", ""
    audio_path = song_audio(song)
    if with_audio and audio_path:
        size_mb = audio_path.stat().st_size / 1e6
        if audio_url:
            data["audioUrl"] = audio_url
        elif size_mb <= MAX_AUDIO_MB:
            audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
        else:
            note = f"audio left out ({size_mb:.0f} MB is too big to pack into the page; use --serve)"
    elif with_audio:
        note = "no audio file found"
    data["audio"] = bool(audio_b64 or data.get("audioUrl"))
    html = TEMPLATE.read_text(encoding="utf-8")
    page_json = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    # title first, data last, so text inside the song's own data is never taken for a placeholder
    html = html.replace("__TITLE__", _esc(f"{data['artist']} - {data['title']}" if data["artist"] else data["title"]), 1)
    html = html.replace("__IMPORTMAP__", import_map(served=bool(audio_url)), 1).replace("/*__GL__*/", gl_code(), 1)
    html = html.replace("__AUDIO__", audio_b64, 1).replace("/*__DATA__*/null", page_json, 1)
    report = {"levels": {(lv["mode"] + " " + lv["label"]).strip(): {"cubes": len(lv["notes"]), "rated": lv["rated"],
                                       "problems": sum(p["sev"] == "error" for p in lv["problems"]),
                                       "style_notes": sum(p["sev"] == "style" for p in lv["problems"])}
                         for lv in data["levels"]},
              "start": data["start"], "audio": data["audio"]}
    if note:
        report["note"] = note
    return html, report


def song_audio(song) -> Path | None:
    p = song.folder / song.song_file if song.song_file else None
    return p if p and p.is_file() else None


COVER_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}
MAX_COVER_MB = 2


def song_cover(song) -> Path | None:
    """The song's cover image (named in Info.dat), if it is there and is an image."""
    name = song.info.get("_coverImageFilename") or song.info.get("coverImageFilename")
    p = song.folder / name if name else None
    return p if p and p.is_file() and p.suffix.lower() in COVER_TYPES else None


def song_mappers(song) -> str:
    """Who mapped the song: Info.dat's level author (v2) or the levels' mappers (v4)."""
    if song.info.get("_levelAuthorName"):
        return str(song.info["_levelAuthorName"])
    names = []
    for e in song.info.get("difficultyBeatmaps", []):
        for m in (e.get("beatmapAuthors") or {}).get("mappers", []):
            if m and m not in names:
                names.append(m)
    return ", ".join(names[:3])


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def song_stamp(folder: Path) -> str:
    """Changes whenever a level file or Info.dat changes (the served page then reloads itself)."""
    parts = [f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in sorted(folder.glob("*.dat"))]
    return str(abs(hash("|".join(parts))))


def files_stamp(folder: Path) -> tuple:
    """The song's files and its records as they are now (name, size, time): a page built for
    one state of them is served again until one changes."""
    out = []
    for d in (folder, folder / ".bsmapper"):
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file():
                    st = p.stat()
                    out.append((d.name, p.name, st.st_size, st.st_mtime_ns))
    return tuple(out)


def serve(folder: Path, difficulty: str | None, port: int, with_audio: bool, open_it: bool) -> None:
    """Serve the page on this computer only (127.0.0.1). The address is printed at once, so the
    page can be opened while it is built (the browser waits for it); it is built again only when
    the song's files change, and reloads itself then, so regenerated levels show up by
    themselves."""
    httpd, url = make_server(folder, difficulty, port, with_audio)
    print(json.dumps({"url": url}), flush=True)
    if open_it:
        webbrowser.open(url)
    _, report = httpd.page()                   # (the first load gets this page, not a second build)
    report["url"] = url
    report["stop"] = "Ctrl+C, or end this process"
    print(json.dumps(report, indent=1), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def make_server(folder: Path, difficulty: str | None = None, port: int = 0, with_audio: bool = True):
    """The preview server (not started yet; it already listens, so a browser opened now waits for
    it) and its URL. `server.page()` is the page and its report, built once for each state of the
    song's files."""
    import http.server
    import socketserver
    import threading

    folder = Path(folder)
    built: dict = {}
    lock = threading.Lock()

    def page() -> tuple[str, dict]:
        key = files_stamp(folder)
        with lock:
            if built.get("key") != key:
                built["page"] = build_page(folder, difficulty, with_audio, audio_url="/audio")
                built["key"] = key
            return built["page"]

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            if "Cache-Control" not in (extra or {}):
                self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _local(self) -> bool:
            """Addressed to this computer by name: a web page that points its own domain at
            127.0.0.1 (DNS rebinding) sends its domain as the host, and is refused."""
            host = (self.headers.get("Host") or "").strip().lower()
            port = self.server.server_address[1]
            return host in (f"127.0.0.1:{port}", f"localhost:{port}", "127.0.0.1", "localhost")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = self.path.split("?")[0]
            if not self._local():
                return self._send(403, b"forbidden", "text/plain")
            try:
                if path in ("/", "/index.html"):
                    html, _ = page()
                    self._send(200, html.encode("utf-8"), "text/html; charset=utf-8", {"Content-Security-Policy": PAGE_CSP})
                elif path.startswith("/vendor/three/"):
                    f = (VENDOR / path[len("/vendor/three/"):]).resolve()
                    if VENDOR.resolve() in f.parents and f.suffix == ".js" and f.is_file():
                        self._send(200, f.read_bytes(), "text/javascript; charset=utf-8", {"Cache-Control": "max-age=3600"})
                    else:
                        self._send(404, b"not found", "text/plain")
                elif path == "/stamp":
                    self._send(200, song_stamp(folder).encode(), "text/plain")
                elif path == "/audio":
                    self._audio()
                elif path == "/cover":
                    c = song_cover(load_song(folder, with_levels=False))
                    if c:
                        self._send(200, c.read_bytes(), COVER_TYPES[c.suffix.lower()], {"Cache-Control": "max-age=300"})
                    else:
                        self._send(404, b"no cover", "text/plain")
                else:
                    self._send(404, b"not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as e:   # show the reason in the browser instead of a dead page
                self._send(500, f"preview failed: {e}".encode(), "text/plain; charset=utf-8")

        def _audio(self):
            p = song_audio(load_song(folder, with_levels=False))
            if not p:
                return self._send(404, b"no audio", "text/plain")
            size = p.stat().st_size
            m = re.match(r"bytes=(\d*)-(\d*)$", (self.headers.get("Range") or "").strip())
            if m and (m.group(1) or m.group(2)):
                a = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2)))
                b = min(int(m.group(2)) if m.group(1) and m.group(2) else size - 1, size - 1)
                if a >= size or a > b:
                    return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
                with open(p, "rb") as fh:                   # (only the part asked for: the page jumps around the song)
                    fh.seek(a)
                    body = fh.read(b - a + 1)
                return self._send(206, body, "audio/ogg", {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"})
            self._send(200, p.read_bytes(), "audio/ogg", {"Accept-Ranges": "bytes"})

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        # on Windows address reuse lets a second server share the port silently; there a
        # taken port must fail so the fallback below picks a free one
        allow_reuse_address = sys.platform != "win32"

    try:
        httpd = Server(("127.0.0.1", port), Handler)
    except OSError:
        httpd = Server(("127.0.0.1", 0), Handler)   # port taken: any free one
    httpd.page = page
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", help="song folder (with Info.dat)")
    ap.add_argument("--difficulty", help="level to show first (default: Hard, or the level nearest to it)")
    ap.add_argument("--out", help="HTML file to write (default: <temp>/bsmapper-preview/<song folder>.html)")
    ap.add_argument("--serve", action="store_true",
                    help="serve the page on 127.0.0.1 instead of writing a file; it reloads itself when the levels change")
    ap.add_argument("--port", type=int, default=8765, help="port for --serve (default 8765; any free one if taken)")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    ap.add_argument("--no-audio", action="store_true", help="leave the audio out (silent playback)")
    args = ap.parse_args(argv)
    folder = Path(args.song)
    if args.serve:
        return serve(folder, args.difficulty, args.port, not args.no_audio, args.open)
    html, report = build_page(folder, args.difficulty, not args.no_audio)
    if args.out:
        out = Path(args.out)
    else:
        safe = re.sub(r'[<>:"/\\|?*]+', "_", folder.resolve().name).strip() or "song"
        out = Path(tempfile.gettempdir()) / "bsmapper-preview" / f"{safe}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    report["page"] = str(out.resolve())
    report["size_mb"] = round(out.stat().st_size / 1e6, 1)
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
