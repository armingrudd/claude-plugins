"""Put levels back in time with the music: a level or a stretch of it that comes early or late is
re-timed, and in levels made from the audio every block with no sound under it (or off the beat on a
faint sound) moves onto a sound in time. timing.py measures; check.py and the preview report it.

Usage:
    python fix_timing.py <song folder> [<song folder> ...] [--levels Hard,Expert] [--dry-run] [--undo [--force]]

1. Drift (any level: being in time is no matter of style): where both timing measures agree that the
   whole level, or a stretch of it, comes early or late, every object in it (blocks, bombs, walls,
   arcs, chains; in v2 and v3 files the level's lights too) moves by the measured lag, so the patterns
   stay exactly as the mapper made them (a chain moves whole, with its first block). A stretch's
   correction reaches EDGE_S past its first and last block (a wall or a light right at its edge goes
   with it); an object no correction reaches keeps its beat exactly as written. The level is measured
   again after each correction, up to DRIFT_ROUNDS times. A level thinned from another (sharing its
   block moments) takes that level's correction, every round of it.
2. Off-time blocks (levels made from the audio): each moves onto the nearest sound in time within
   0.2 s (timing.plan_fixes: one on the beat first, else a clear hit or a sung syllable), else it is
   taken out, with an arc or chain that starts or ends on it. An arc's landing block only snaps onto
   the beat; an arc's or chain's first block is never taken out. Arcs and chains move with their
   blocks. Then fix_cubes.py's passes smooth what a removal left (a flow break, ...; in a One Saber
   level a block hidden on screen too), an arc left with a block in its way goes (its blocks stay),
   and in a generated level every wall fix_walls.py would cut is cut as it cuts it (walls are scenery
   there): one a moved or turned block now stands beside or behind, and so any other, a hot start too.
   A block still off time after that (its way had none, or would add a mark) gets a second look
   (timing.fix_options), smallest change first: onto another sound in time, or onto a grid point (a
   quarter or third of the mapped beat) with a sound within 50 ms, up to 0.25 s away; else taken out.
   The first way that puts it right and adds no mark is kept.
3. Bombs (levels made from the audio): a moved or removed block can leave a bomb where a saber now
   swings; in every level changed here such a bomb moves to a free cell or goes, as fix_cubes.py's
   pass 8 does (elements.clear_bomb_paths).
It works on the Standard and One Saber levels, the ones check.py checks and judges the timing of
(until 1.9.1 Standard levels only, while check.py sent the user here for a One Saber level too);
--levels names difficulties, of both.
A level is changed only when its timing gets better and nothing else gets worse: the preview's marks
(errors in any level; in a generated level its style notes too; in a One Saber level its view marks
too) do not grow and the ladder of the level's mode stays in order. Each changed file is first copied
to <song>/.bsmapper/<file>.before-fix_timing (once); --undo puts it back, never over a change made
after it (by another tool, or by hand in an editor: until 1.9.1 a hand edit was put back over without
a word), unless --force, which loses that change. v2, v3 and v4 files (a v4 song's lightshow file is
shared by all its levels and stays as it is).
"""
from __future__ import annotations

import argparse
import bisect
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import restore  # noqa: E402
import timing as TM  # noqa: E402
from bsmap import DIFF_RANK, Level, _version_of, arc_ends, load_song, parse_beatmap, v3_to_v4, v4_to_v3  # noqa: E402

SUFFIX = ".before-fix_timing"
MODES = ("Standard", "OneSaber")   # the levels it works on: check.py's (until 1.9.1 Standard only)
EDGE_S = 0.06
DRIFT_ROUNDS = 3       # measure again after a correction, up to this many times
LIGHT_KEYS_V3 = ("basicBeatmapEvents", "colorBoostBeatmapEvents", "lightColorEventBoxGroups", "lightRotationEventBoxGroups",
                 "lightTranslationEventBoxGroups", "vfxEventBoxGroups", "rotationEvents", "waypoints")


# ---- time ----

def beats_per_second(song, lvl):
    """The level's local tempo (beats per second) at a beat: its own tempo changes, the song's v4
    tempo regions, or the song's BPM."""
    changes = lvl.bpm_changes

    def bps(b: float) -> float:
        if changes:
            cur = song.bpm
            for cb, m in changes:
                if cb <= b:
                    cur = m
            return cur / 60.0
        if song.regions:
            r = next((r for r in song.regions if b < r[3]), song.regions[-1])
            return (r[3] - r[2]) / max(r[1] - r[0], 1e-9)
        return song.bpm / 60.0
    return bps


def lag_at(t: float, whole: float, stretches: list) -> float:
    """The correction (s) at time t: the whole level's, plus a stretch's within its edges."""
    v = whole
    for s in stretches:
        if s["t0"] - EDGE_S <= t <= s["t1"] + EDGE_S:
            v += s["lag"]
    return v


# ---- moving objects in a level file ----

def _num(o: dict, k: str) -> float:
    return float(o.get(k, 0.0) or 0.0)


def retime_raw(raw: dict, song, lvl, whole: float, stretches: list) -> dict:
    """The level file with every object moved by the correction at its moment (seconds of the
    level's own timeline -> beats at the local tempo). An object no correction reaches keeps its beat
    exactly as written (until 1.9.1 every beat in the file was rounded to 4 decimals on the way: in a
    level on a tempo map, the beats outside a stretch changed by hundredths of a millisecond, and the
    file's diff showed every object as moved). A chain moves whole, by its first block's correction: its
    links keep their length (until 1.9.1 its end moved by the correction at its own moment, and at a
    stretch's edge a chain came out squashed or ran backwards). A wall ends where its end moves to; a
    wall a mapper gave a negative length (a fake wall: check.py lists it, fix_wiki.py takes it out)
    keeps it (until 1.9.1 it became 0 long, a flash wall)."""
    raw = copy.deepcopy(raw)
    bps = beats_per_second(song, lvl)

    def shift(b: float) -> float:
        """The correction at beat b, in beats (0.0: none reaches it)."""
        lag = lag_at(song.beat_to_sec(b, lvl.bpm_changes), whole, stretches)
        return lag * bps(b) if lag else 0.0

    def move(o: dict, k: str) -> float:
        """o[k] moved by the correction at its beat, left as written where none reaches it; the shift."""
        b = _num(o, k)
        s = shift(b)
        if s:
            o[k] = round(b + s, 4)
        return s

    def wall(o: dict, k: str, d: float) -> float | None:
        """A wall's start o[k] moved; its new length, or None where it keeps its own."""
        s = _num(o, k)
        ds = move(o, k)
        de = shift(s + d) if d >= 0 else ds
        return round(max(0.0, d + de - ds), 4) if de != ds else None

    major = _version_of(raw).split(".")[0]
    if major == "2":
        for key in ("_notes", "_events", "_waypoints"):
            for o in raw.get(key, []):
                move(o, "_time")
        for o in raw.get("_obstacles", []):
            nd = wall(o, "_time", _num(o, "_duration"))
            if nd is not None:
                o["_duration"] = nd
        for o in raw.get("_sliders", []):
            for k in ("_headTime", "_tailTime"):
                if k in o:
                    move(o, k)
    elif major == "3":
        for key in ("colorNotes", "bombNotes") + LIGHT_KEYS_V3:
            for o in raw.get(key, []):
                move(o, "b")
        for o in raw.get("obstacles", []):
            nd = wall(o, "b", _num(o, "d"))
            if nd is not None:
                o["d"] = nd
        for o in raw.get("sliders", []):
            move(o, "b")
            move(o, "tb")
        for o in raw.get("burstSliders", []):
            h = _num(o, "b")
            if move(o, "b"):
                o["tb"] = round(_num(o, "tb") + o["b"] - h, 4)
    else:
        for key in ("colorNotes", "bombNotes", "spawnRotations", "njsEvents"):
            for o in raw.get(key, []):
                move(o, "b")
        data = raw.get("obstaclesData", [])
        for o in raw.get("obstacles", []):
            i = int(o.get("i", 0))
            d = _num(data[i], "d") if 0 <= i < len(data) else 0.0
            nd = wall(o, "b", d)
            if nd is not None and 0 <= i < len(data) and abs(nd - d) > 1e-4:   # (the shape table is shared: a new shape)
                data.append({**data[i], "d": nd})
                o["i"] = len(data) - 1
        for o in raw.get("arcs", []):
            move(o, "hb")
            move(o, "tb")
        for o in raw.get("chains", []):
            h = _num(o, "hb")
            if move(o, "hb"):
                o["tb"] = round(_num(o, "tb") + o["hb"] - h, 4)
    return raw


def move_cubes(raw: dict, moves: dict, drops: set) -> dict:
    """The level file with the blocks at the beats in `moves` ({beat: new beat}, both rounded to 3)
    moved and those at the beats in `drops` taken out, arcs and chains following their blocks (an arc
    or chain that starts or ends on a block taken out goes). A key may also be (beat, colour): only that
    hand's blocks there (a slider's trailing dot: until 1.9.3 the other hand's block on its beat moved or
    went with it)."""
    raw = copy.deepcopy(raw)
    k = lambda b: round(float(b), 3)  # noqa: E731

    def to(b, c, old):
        kb = k(b)
        return moves.get((kb, c), moves.get(kb, old))

    def gone(b, c) -> bool:
        kb = k(b)
        return kb in drops or (kb, c) in drops
    major = _version_of(raw).split(".")[0]
    if major == "2":
        keep = []
        for o in raw.get("_notes", []):
            if o.get("_type") in (0, 1):
                if gone(_num(o, "_time"), o.get("_type")):
                    continue
                o["_time"] = to(_num(o, "_time"), o.get("_type"), o.get("_time", 0.0))
            keep.append(o)
        raw["_notes"] = keep
        out = []
        for s in raw.get("_sliders", []):
            c = s.get("_colorType", 0)
            if gone(_num(s, "_headTime"), c) or gone(_num(s, "_tailTime"), c):
                continue
            s["_headTime"] = to(_num(s, "_headTime"), c, s.get("_headTime", 0.0))
            s["_tailTime"] = to(_num(s, "_tailTime"), c, s.get("_tailTime", 0.0))
            out.append(s)
        if "_sliders" in raw:
            raw["_sliders"] = out
        return raw
    if major == "3":
        raw["colorNotes"] = [o for o in raw.get("colorNotes", []) if not gone(_num(o, "b"), o.get("c", 0))]
        for o in raw["colorNotes"]:
            o["b"] = to(_num(o, "b"), o.get("c", 0), o.get("b", 0.0))
        arcs = []
        for s in raw.get("sliders", []):
            c = s.get("c", 0)
            if gone(_num(s, "b"), c) or gone(_num(s, "tb"), c):
                continue
            s["b"], s["tb"] = to(_num(s, "b"), c, s.get("b", 0.0)), to(_num(s, "tb"), c, s.get("tb", 0.0))
            arcs.append(s)
        chains = []
        for s in raw.get("burstSliders", []):
            c = s.get("c", 0)
            if gone(_num(s, "b"), c):
                continue
            nb = to(_num(s, "b"), c, None)
            if nb is not None:                              # (the links keep their length)
                s["tb"] = round(_num(s, "tb") + nb - _num(s, "b"), 4)
                s["b"] = nb
            chains.append(s)
        for key, val in (("sliders", arcs), ("burstSliders", chains)):
            if key in raw:
                raw[key] = val
        return raw
    nd = raw.get("colorNotesData", [])
    colour = lambda i: (nd[i].get("c", 0) if isinstance(i, int) and 0 <= i < len(nd) else 0)  # noqa: E731
    raw["colorNotes"] = [o for o in raw.get("colorNotes", []) if not gone(_num(o, "b"), colour(o.get("i", 0)))]
    for o in raw["colorNotes"]:
        o["b"] = to(_num(o, "b"), colour(o.get("i", 0)), o.get("b", 0.0))
    for key in ("arcs", "chains"):
        out = []
        for s in raw.get(key, []):
            c = colour(s.get("hi" if key == "arcs" else "i", 0))
            tc = colour(s.get("ti", 0)) if key == "arcs" else c
            h, t = _num(s, "hb"), _num(s, "tb")
            if gone(h, c) or (key == "arcs" and gone(t, tc)):
                continue
            nh = to(h, c, None)
            if key == "chains" and nh is not None:
                s["tb"] = round(t + nh - h, 4)
            elif key == "arcs":
                s["tb"] = to(t, tc, s.get("tb", 0.0))
            if nh is not None:
                s["hb"] = nh
            out.append(s)
        if key in raw:
            raw[key] = out
    return raw


def level_from(song, lvl, raw: dict) -> Level:
    """A level read from changed file data (as load_song would read it)."""
    ver, notes, bombs, walls, arcs, chains, _ = parse_beatmap(raw)
    out = Level(lvl.difficulty, lvl.characteristic, lvl.filename, ver, lvl.njs, lvl.offset, notes, bombs, walls,
                arcs, chains, raw, lvl.bpm_changes)
    song.timeline(out)
    return out


def smooth(song, lvl) -> Level:
    """fix_cubes.py's passes on a level a removal left (a One Saber level's view too, with the song's
    tempo), then an arc left with a block in its way goes (its blocks stay), and in a generated level
    every wall fix_walls.fix_level cuts is cut: a wall now beside, right before or over a block (the
    block moved, so the wall makes way), and so any other it would cut there, a hot start too (walls
    are scenery in a generated level; mod-placed ones stay). A v4 level is worked on as v3 data and
    comes back as v4."""
    import fix_cubes
    import fix_walls
    import elements as E
    v4_file = lvl.raw if _version_of(lvl.raw).startswith("4") else None
    njs_ev = None
    if v4_file is not None:
        if lvl.characteristic == "OneSaber":            # (its NJS events, for the view: the v3 copy has none)
            import preview as PV
            njs_ev = PV.njs_events_s(song, lvl)
        lvl = level_from(song, lvl, v4_to_v3(v4_file))
    # (poses cut opposite ways: fix_cubes.py's own pass 11; the song's tempo for a One Saber level's view,
    # its blocks moving at the speed its NJS events set, as fix_cubes.py gives it: until 1.9.1 at the base NJS)
    raw, _ = fix_cubes.fix_level(lvl, song.bpm, torn="off", njs_ev=njs_ev)
    lv = level_from(song, lvl, raw) if raw is not None else lvl
    if _version_of(lv.raw).startswith("3") and lv.raw.get("sliders"):
        crowded = {id(s) for s in E.crowded_arcs(lv.notes, lv.raw["sliders"])}
        crowded |= E.run_orphans(lv.notes, lv.raw["sliders"], crowded)     # (a burst's link left alone goes too)
        if crowded:
            raw = copy.deepcopy(lv.raw)
            raw["sliders"] = [s for s in lv.raw["sliders"] if id(s) not in crowded]
            lv = level_from(song, lvl, raw)
    if lv.generated:
        walls, _ = fix_walls.fix_level(song, lv, True)     # (mod-placed walls stay: they are not ours to drop here)
        if walls is not None:
            raw = copy.deepcopy(lv.raw)
            raw["_obstacles" if _version_of(raw).startswith("2") else "obstacles"] = walls
            lv = level_from(song, lvl, raw)
    return level_from(song, lv, v3_to_v4(lv.raw, v4_file)) if v4_file is not None else lv


# ---- judging a level ----

def marks(lvl, tf: dict | None) -> tuple[int, int]:
    """(timing findings, the other marks that count against the level: the preview's errors, and in
    a generated level its style notes too)."""
    from preview import find_problems
    other = sum(1 for p in find_problems(lvl) if p["sev"] == "error" or lvl.strict)   # (no timing passed: none of those)
    if not tf:
        return 0, other
    return len(tf["off_time"]) + len(tf["drift"]["stretches"]) + (tf["drift"]["whole"] is not None), other


def ladder(song, levels: dict, mode: str = "Standard") -> list[float]:
    """The ratings of the mode's levels (Standard, One Saber: check.py's ladders) in difficulty order
    (levels: filename -> level to use)."""
    from difficulty import score
    from metrics import level_metrics
    out = []
    for lv in sorted((l for l in song.levels if l.characteristic == mode), key=lambda l: DIFF_RANK.get(l.difficulty, 0)):
        use = levels.get(lv.filename, lv)
        try:
            out.append(score(level_metrics(song, use)) or 0.0)
        except Exception:
            out.append(0.0)
    return out


def in_order(r: list[float]) -> bool:
    return all(a < b for a, b in zip(r, r[1:]))


# ---- off-time blocks ----

def _apply_plan(song, lv, moves_t: dict, drops_t: set) -> tuple[Level, int, int]:
    """The level with the planned moves and drops (moments in seconds) made, smoothed."""
    bps = beats_per_second(song, lv)
    beat_of: dict = {}
    for n in lv.notes:
        beat_of.setdefault(round(n.t, 4), n.b)
    keys = sorted(beat_of)

    def cube(t: float):
        """The block moment a planned moment stands for (timing's moments are rounded by numpy, which
        can differ from round() in the 4th decimal: a lookup by value would miss the block)."""
        i = bisect.bisect_left(keys, t)
        k = min((keys[j] for j in (i - 1, i) if 0 <= j < len(keys)), key=lambda x: abs(x - t), default=None)
        return k if k is not None and abs(k - t) <= 0.0015 else None
    mv, dp = {}, set()
    from metrics import SWING_MERGE_S

    def trailing(k: float) -> list[tuple]:
        """(beat, colour) of the blocks the same swing cuts after the moment k (a slider's dots): that hand's
        only (move_cubes; until 1.9.3 by beat, so the other hand's block on a trailing dot's beat moved too)."""
        hands = {n.c for n in lv.notes if abs(n.t - k) <= 0.0015}
        out, last = [], {c: k for c in hands}
        for n in sorted((n for n in lv.notes if n.c in hands and k + 0.0015 < n.t <= k + 4 * SWING_MERGE_S), key=lambda n: n.t):
            if n.t - last[n.c] <= SWING_MERGE_S:
                out.append((n.b, n.c))
                last[n.c] = n.t
        return out
    for t, nt in moves_t.items():
        k = cube(t)
        if k is not None:
            shift = (nt - k) * bps(beat_of[k])
            mv[round(beat_of[k], 3)] = round(beat_of[k] + shift, 4)
            for b, c in trailing(k):
                mv[(round(b, 3), c)] = round(b + shift, 4)
    for t in drops_t:
        k = cube(t)
        if k is not None:
            dp.add(round(beat_of[k], 3))
            dp |= {(round(b, 3), c) for b, c in trailing(k)}
    if not mv and not dp:
        return lv, 0, 0
    out = level_from(song, lv, move_cubes(lv.raw, mv, dp))
    out = smooth(song, out)
    return out, len(mv), len(dp)


def _off_count(song, lv, music, grid, spb) -> int:
    return len(TM.off_time(TM.cut_times(lv.notes), music, grid, spb, TM.arc_tail_times(lv)))


def _heads(lv) -> list[float]:
    """The moments of the blocks an arc or a chain starts on (never taken out)."""
    by = {(round(n.b, 3), n.c): n.t for n in lv.notes}
    heads = [by[(round(hb, 3), c)] for hb, c, _ in arc_ends(lv.raw) if (round(hb, 3), c) in by]
    return heads + [n.t for n in lv.notes if (round(n.b, 3), n.c) in _chain_heads(lv.raw)]


def fix_off_time(song, lv, music, grid, spb) -> tuple[Level, int, int]:
    """The level with its off-time blocks put right (timing.plan_fixes): all at once when that adds
    no mark, else one moment at a time, each kept only if it adds none. Then a second look at each
    moment still off time (timing.fix_options, smallest change first): the first way that puts it
    right and adds no mark is kept."""
    moves_t, drops_t, _ = TM.plan_fixes(TM.cut_times(lv.notes), music, grid, spb, TM.arc_tail_times(lv), _heads(lv))
    cur, done_m, done_d = lv, 0, 0
    if moves_t or drops_t:
        other0 = marks(lv, None)[1]
        off0 = _off_count(song, lv, music, grid, spb)
        full, nm, nd = _apply_plan(song, lv, moves_t, drops_t)
        if marks(full, None)[1] <= other0 and _off_count(song, full, music, grid, spb) < off0:
            cur, done_m, done_d = full, nm, nd
        else:
            for t in sorted(set(moves_t) | drops_t):
                trial, m, d = _apply_plan(song, cur, {t: moves_t[t]} if t in moves_t else {}, {t} if t in drops_t else set())
                if (m or d) and marks(trial, None)[1] <= marks(cur, None)[1] \
                        and _off_count(song, trial, music, grid, spb) < _off_count(song, cur, music, grid, spb):
                    cur, done_m, done_d = trial, done_m + m, done_d + d
    for o in TM.off_time(TM.cut_times(cur.notes), music, grid, spb, TM.arc_tail_times(cur)):
        off_now, marks_now = _off_count(song, cur, music, grid, spb), marks(cur, None)[1]
        for nt in TM.fix_options(o["t"], TM.cut_times(cur.notes), music, grid, TM.arc_tail_times(cur), _heads(cur)):
            trial, m, d = _apply_plan(song, cur, {o["t"]: nt} if nt is not None else {}, {o["t"]} if nt is None else set())
            if (m or d) and marks(trial, None)[1] <= marks_now and _off_count(song, trial, music, grid, spb) < off_now:
                cur, done_m, done_d = trial, done_m + m, done_d + d
                break
    return cur, done_m, done_d


# ---- one song ----

def fix_song(folder: Path, want: set | None, dry_run: bool) -> list[dict]:
    from check import timing_findings
    song = load_song(folder)
    if not song.song_file or not (folder / song.song_file).exists():
        print(f"{folder.name}: no audio file, nothing measured")
        return []
    music = TM.music_of(folder / song.song_file)
    if music is None:
        print(f"{folder.name}: the audio could not be read")
        return []
    grid = TM.grid_of(music, song.bpm)
    # (the levels check.py checks, and which of them it judges as made from the audio, as it does)
    std = [lv for lv in song.levels if lv.characteristic in MODES and lv.notes]
    ht = TM.human_timed(song.levels)
    src = TM.timing_sources(std)
    spb = TM.spb_of(song)
    found = {id(lv): timing_findings(song, lv, music, grid, lv.generated and id(lv) not in ht) for lv in std}
    changed: dict = {}
    rounds_of: dict = {}                                    # (file -> the drift corrections made in it, round by round)
    report = []
    for lv in sorted(std, key=lambda l: -len(l.notes)):     # (densest first: a thinned level takes its source's correction)
        if want and lv.difficulty not in want:
            continue
        tf = found[id(lv)]
        s = src.get(id(lv))
        # (thinned from a level just re-timed: the same correction, every round of it; until 1.9.1 only its
        # first round, and a stretch the first one brought out in the source stayed off in this level)
        replay = list(rounds_of.get(s.filename, [])) if s is not None and s.filename in changed else []
        inherited = bool(replay)
        dr = replay.pop(0) if inherited else tf["drift"]
        rec = {"level": lv.difficulty, "file": lv.filename}
        what, made = [], []
        cur = lv
        for _round in range(DRIFT_ROUNDS):                 # (a correction can bring out a stretch inside it)
            if dr is None or (dr["whole"] is None and not dr["stretches"]):
                break
            cur = level_from(song, lv, retime_raw(cur.raw, song, cur, dr["whole"] or 0.0, dr["stretches"]))
            made.append(dr)
            what.append("re-timed: " + "; ".join(
                ([f"whole level {TM.describe_lag(dr['whole'])}"] if dr["whole"] is not None else [])
                + [f"{TM.mmss(x['t0'])}-{TM.mmss(x['t1'])} {TM.describe_lag(x['lag'])}" for x in dr["stretches"]]))
            dr = (replay.pop(0) if replay else None) if inherited else TM.drift(TM.cut_times(cur.notes), music, grid)
        if tf["off_time"] and lv.generated and id(lv) not in ht:
            cur, nm, nd = fix_off_time(song, cur, music, grid, spb)
            if nm or nd:
                what.append(f"{nm} block moments moved onto a sound in time, {nd} taken out")
        if not what:
            continue
        music_tf = timing_findings(song, cur, music, grid, lv.generated and id(lv) not in ht)
        t0, o0 = marks(lv, tf)
        t1, o1 = marks(cur, music_tf)
        trial = dict(changed)
        trial[lv.filename] = cur
        before_r, after_r = ladder(song, changed, lv.characteristic), ladder(song, trial, lv.characteristic)
        ok = (t1 < t0 or (inherited and t1 <= t0)) and o1 <= o0 and (in_order(after_r) or not in_order(before_r))
        rec.update({"changes": what, "timing_before": t0, "timing_after": t1, "marks_before": o0, "marks_after": o1,
                    "kept": ok})
        if not ok:
            rec["why_not"] = ("the timing would not get better" if t1 >= t0 else
                              "it would add marks" if o1 > o0 else "the ladder would fall out of order")
        print(f"{folder.name} {lv.difficulty}: {'; '.join(what)} -> timing {t0}->{t1}, other marks {o0}->{o1}"
              + ("" if ok else f" (not done: {rec['why_not']})"))
        report.append(rec)
        if ok:
            changed[lv.filename] = cur
            rounds_of[lv.filename] = made
    # a block moved or taken out can leave a bomb where a saber now swings (sabers.py): in each changed
    # level made by this tool such a bomb moves to a free cell or goes, as fix_cubes.py's pass 8 does
    hear = None
    for fn, lv in list(changed.items()):
        if not (lv.strict and lv.bombs):
            continue
        import fix_cubes
        import sabers as SB
        if hear is None:
            hear = (SB.song_onset(song), SB.song_duration(song))
        v4_file = lv.raw if _version_of(lv.raw).startswith("4") else None
        work = level_from(song, lv, v4_to_v3(v4_file)) if v4_file is not None else lv
        import preview as PV                                # (a v4 level's lights: the song's lightshow file, as the game shows them)
        data, bst = fix_cubes.fix_bomb_paths(song, work, None, *hear, PV.light_events(song, lv) if v4_file is not None else None)
        if data is not None and bst.get("bombs_on_blades"):
            changed[fn] = level_from(song, lv, v3_to_v4(data, v4_file) if v4_file is not None else data)
            note = (f"{bst['bombs_moved']} bombs moved off a saber's path, "
                    f"{bst['bombs_removed_from_blades']} taken out")
            next(r for r in report if r["file"] == fn)["changes"].append(note)
            print(f"{folder.name} {lv.difficulty}: {note}")
    if dry_run or not changed:
        return report
    for fn, lv in changed.items():
        rec = next(r for r in report if r["file"] == fn)
        restore.record_edit(folder, fn, "fix_timing", SUFFIX, {"changes": rec["changes"]}, song.info_path.name)
        (folder / fn).write_text(json.dumps(lv.raw, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        restore.record_left(folder, fn, "fix_timing")                # (the file as left: --undo sees a later hand edit)
    return report


def _chain_heads(raw: dict) -> set:
    major = _version_of(raw).split(".")[0]
    if major == "3":
        return {(round(_num(s, "b"), 3), int(s.get("c", 0))) for s in raw.get("burstSliders", [])}
    if major == "4":
        nd = raw.get("colorNotesData", [])
        out = set()
        for s in raw.get("chains", []):
            i = int(s.get("i", 0))
            out.add((round(_num(s, "hb"), 3), int((nd[i] if 0 <= i < len(nd) else {}).get("c", 0))))
        return out
    return set()


def undo(folder: Path, want: set | None, force: bool = False) -> None:
    files = {l.filename for l in load_song(folder).levels if l.difficulty in want} if want else None
    for line in restore.undo_edits(folder, "fix_timing", files, force=force):
        print(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--levels", help="comma list of difficulties (default: all Standard and One Saber levels)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back the level files from before fix_timing (not over a "
                    "change made after it: see --force)")
    ap.add_argument("--force", action="store_true",
                    help="with --undo: put the files back also over a change made after this tool's (by another "
                         "tool, or by hand in an editor): that change is lost")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    if args.force and not args.undo:
        sys.exit("--force goes with --undo only.")
    want = {x.strip() for x in args.levels.split(",")} if args.levels else None
    out = []
    for folder in map(Path, args.songs):
        if args.undo:
            undo(folder, want, args.force)
            continue
        out.append({"song": folder.name, "levels": fix_song(folder, want, args.dry_run)})
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
