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
import bisect
import json
import math
import re
import sys
import tempfile
import webbrowser
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import (DIFFS, DIR_NAMES, DIR_VEC, MOMENT_S, WALL_HIDE_S, WALL_REACH_S, _version_of, arc_end_spots,  # noqa: E402
                   blocked_entry, default_njs, arm_cross, half_jump_beats, load_song, mode_entry_window, swing_clash,
                   wall_covers, wall_hides, wall_keeps_out)
import elements as E  # noqa: E402
from difficulty import score  # noqa: E402
from metrics import DOUBLE_S, level_metrics, swing_dir, swing_exit_dir, swings  # noqa: E402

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
DOT_FRESH_S = 2.0     # a dot this long after the hand's last swing is a fresh swing, cut either way; sooner it is
#                       the swing the flow needs (metrics.parity_breaks' max_gap, as check.py counts the flow)
OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2, 4: 7, 7: 4, 5: 6, 6: 5}   # the cut the other way (up / down, up-left / down-right...)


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


# wrong in any level (everything else is a style choice in human maps), as check.py reports them: a block
# in a wall or outside the grid, two blocks on one spot, a bomb on a block, a red block in a One Saber
# level, and blocks out of time with the music (timing.py)
ALWAYS_ERRORS = {"wall", "grid", "spot", "bomb", "red", "silent", "offbeat", "drift", "offplace"}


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
    if tf.get("off_place"):            # (the first level built from the audio: where its blocks sit, as check.py)
        out.append(("offplace", notes[0], tf["off_place"][:1].upper() + tf["off_place"][1:], ()))
    dr = tf.get("drift") or {}
    if dr.get("whole") is not None:
        out.append(("drift", notes[0], f"The whole level is {TM.describe_lag(dr['whole'])} against the music", ()))
    for s in dr.get("stretches", []):
        first = next((n for n in notes if n.t >= s["t0"] - 1e-3), None)
        if first is not None:
            out.append(("drift", first, f"Blocks {TM.describe_lag(s['lag'])} from {TM.mmss(s['t0'])} to {TM.mmss(s['t1'])} "
                                        "against the rest of the level", ()))
    return out


def in_wall(w, n) -> bool:
    """Is block n inside wall w: in a cell the wall covers while it passes, as check.py counts "notes
    inside walls" (metrics.level_metrics). (Until 1.9.1 the preview also counted a block up to 20 ms
    before the wall, and only walls of a positive length: an error check.py did not report.)"""
    return w.t <= n.t <= w.t_end and wall_covers(w, n.x, n.y)


class WallsNear:
    """A level's walls by the second they can touch a block in (by the rules here: inside it, beside its
    swing's way in, hiding it, keeping the player from it), so each block is tested against the walls
    near it in time only, in the level's own order. (Until 1.9.1 every block was tested against every
    wall, three times: a level with thousands of walls took tens of seconds.)"""
    LEAD_S = max(WALL_REACH_S, E.WALL_ENTRY_PAD_S) + 0.05             # (before a wall starts)
    TAIL_S = max(WALL_HIDE_S, WALL_REACH_S, E.WALL_ENTRY_PAD_S) + 0.05  # (after it ends)
    SPAN_S = 3600.0                                                      # (a wall longer than this: always near)

    def __init__(self, walls):
        self.walls = list(walls)
        self.by_s: dict = {}
        self.always: list = []
        for i, w in enumerate(self.walls):
            lo, hi = min(w.t, w.t_end) - self.LEAD_S, max(w.t, w.t_end) + self.TAIL_S
            if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo > self.SPAN_S:
                self.always.append(i)
                continue
            for k in range(math.floor(lo), math.floor(hi) + 1):
                self.by_s.setdefault(k, []).append(i)

    def at(self, t: float) -> list:
        """The walls that may touch a block at t seconds."""
        near = self.by_s.get(math.floor(t), []) if math.isfinite(t) else range(len(self.walls))
        return [self.walls[i] for i in (sorted({*near, *self.always}) if self.always else near)]


def spot_pairs(notes: list) -> list[tuple]:
    """(block, the block before it on its spot, copy) for each block that comes less than 20 ms after
    another on the same spot, as check.py finds them: copy when it is the same block again (moment,
    colour and direction: a block drawn twice, fix_cubes.py takes the copy out), else two blocks on
    one spot. (Until 1.9.1 the preview compared blocks within one hundredth of a second only: a pair
    10-20 ms apart, or one across such a step, was not marked.)"""
    out, seen = [], {}
    for n in notes:
        k = (n.x, n.y)
        key = (round(n.b, 3), n.c, n.d)
        if k in seen and abs(seen[k][0] - n.t) < 0.02:
            out.append((n, seen[k][2], seen[k][1] == key))
        seen[k] = (n.t, key, n)
    return out


def two_hand_pairs(notes: list, within: float = MOMENT_S) -> list[tuple]:
    """(red, blue): a red and a blue block at most `within` seconds apart, one two-hand hit, as check.py
    pairs them from 1.9.1 (bsmap.two_hand_pairs is the master copy). (Until 1.9.1 the preview grouped
    blocks by their times rounded to 10 ms: a red and a blue block 2 ms apart across a rounding edge were
    no hit.)"""
    blues = sorted((n for n in notes if n.c == 1), key=lambda n: n.t)
    ts = [n.t for n in blues]
    out = []
    for r in (n for n in notes if n.c == 0):
        i = bisect.bisect_left(ts, r.t - within - 1e-9)
        while i < len(ts) and ts[i] <= r.t + within + 1e-9:
            out.append((r, blues[i]))
            i += 1
    return out


def crossed_pairs(notes: list, difficulty: str) -> list[tuple]:
    """(red block, blue block) for each two-hand hit with crossed hands, as check.py counts them
    (metrics.level_metrics): a red swing and the blue swing within metrics.DOUBLE_S of it, the red
    swing's first block right of the blue one's, in any rows; from Hard on only the shapes official
    maps never cross (bsmap.arm_cross). (Until 1.9.1 the preview marked only hands crossed in one row,
    and paired blocks within one hundredth of a second only.)"""
    sws = swings(notes)
    blue = [s for s in sws if s[0].c == 1]
    bt = [s[0].t for s in blue]
    out = []
    for s in sws:
        if s[0].c != 0:
            continue
        j = bisect.bisect_left(bt, s[0].t - DOUBLE_S)
        if j < len(bt) and abs(bt[j] - s[0].t) <= DOUBLE_S:
            r, b = s[0], blue[j][0]
            if r.x > b.x and (difficulty in ("Easy", "Normal") or not arm_cross(r, b)):
                out.append((r, b))
    return out


def arc_block(notes: list, s: dict, tail: bool = False):
    """The block an arc (arcs_and_chains) starts on (tail: ends on): its colour's block at that beat on
    that spot, else its colour's block nearest that beat; None in a level with no block of its colour."""
    b, spot = (s["tb"], (s["tx"], s["ty"])) if tail else (s["b"], (s["x"], s["y"]))
    return E.cube_at(notes, b, s["c"], spot=spot) or min((n for n in notes if n.c == s["c"]),
                                                          key=lambda n: abs(n.b - b), default=None)


def find_problems(lvl, timing: dict | None = None, blades=None, bpm: float | None = None, *, song=None,
                  duration: float | None = None) -> list[dict]:
    """What a reviewer should look at, each tied to its moment and blocks (indices into
    lvl.notes): the problems check.py reports for a level (check_marks says which of its notes are
    left out), pinned to the block so the page can mark it, and the preview's own flow breaks (a
    hand cutting the same way again within FLOW_RESET_S) and bombs on an arc's path. `timing`: the
    level's timing findings
    (check.timing_findings), when the song's audio was measured; `blades`: the level's sabers
    (sabers.level_blades), for bombs on a saber's path; `bpm`: the song's tempo, for One Saber
    blocks hidden on screen behind a nearer one (view.py), sliders and NJS events; not given, the
    song's (`song`) or the tempo of the song that timed the level (Level.bpm); `song`: the level's
    song, for the moments of arcs and NJS events (without it they are read off the level's own
    timed objects: level_clock); `duration`: the song's audio length (s), for objects after it.

    Severity, as check.py rates them: "error" for what is wrong in any level (ALWAYS_ERRORS: a
    block in a wall or outside the grid, two blocks on one spot, a bomb on a block, a red block in
    One Saber, blocks out of time with the music) and for everything in a generated level (it
    promises to follow the strict rules); "style" for the rest in human-made levels, where mappers
    break the strict rules on purpose."""
    bpm = bpm or (song.bpm if song is not None else None) or getattr(lvl, "bpm", None)
    sec = (lambda b: song.beat_to_sec(b, lvl.bpm_changes)) if song is not None else level_clock(lvl, bpm)
    notes = lvl.notes
    idx = {id(n): i for i, n in enumerate(notes)}
    out: list[dict] = []

    def add(kind, n, text, others=(), t=None):
        # (n None: a mark of no block, a wall's or a bomb's, at t)
        sev = "error" if kind in ALWAYS_ERRORS or lvl.strict else "style"
        out.append({"t": round(n.t if t is None else t, 4), "kind": kind, "sev": sev, "text": text,
                    "notes": [idx[id(m)] for m in (n, *others) if m is not None and id(m) in idx]})

    for kind, n, text, others in timing_problems(lvl, timing):
        add(kind, n, text, others)
    near = WallsNear(lvl.walls)
    # a wall right beside a block on the side its swing comes from: the saber goes through the wall
    for n in notes:
        if E.wall_entry_blocks([n], near.at(n.t)):
            add("wallside", n, "A wall on the side this block's swing comes from (the saber goes through it)")

    # flow: one hand has to cut (nearly) the same way again with no time to bring the saber
    # back (a reset). Turns of 90 degrees or more flow; slower resets are normal mapping. A dot is a
    # swing too, the one the flow needs (the other way from the hand's cut before it), as the plugin
    # builds levels and check.py counts the flow (metrics.parity_breaks): the cut after it must swing the
    # other way from it; a dot the hand comes in on DOT_FRESH_S after its last swing is a fresh swing,
    # either way. (Until 1.9.1 every dot was taken as either way: "down, dot, up" was not marked.)
    for c in (0, 1):
        prev = None                  # (the way the hand's last swing leaves, its last and first block's time, a dot's)
        for sw in (s for s in swings(notes) if s[0].c == c):
            d = swing_dir(sw)
            if d == 8:
                fresh = prev is None or sw[0].t - prev[2] >= DOT_FRESH_S
                prev = None if fresh else (OPPOSITE[prev[0]], sw[-1].t, sw[0].t, prev[0])
                continue
            if d not in DIR_VEC or swing_exit_dir(sw) not in DIR_VEC:
                # (a cut of none of the game's nine directions, as a Mapping Extensions angle: the flow is not
                # judged across it; until 1.9.1 it stopped the preview with a Python error)
                prev = None
                continue
            if prev is not None and sw[0].t - prev[1] < FLOW_RESET_S:
                (x0, y0), (x1, y1) = DIR_VEC[prev[0]], DIR_VEC[d]
                if x0 * x1 + y0 * y1 > 0.01:       # less than 90 degrees apart
                    hand, gap = "Left" if c == 0 else "Right", sw[0].t - prev[1]
                    add("flow", sw[0], f"{hand} hand cuts {DIR_NAMES[prev[0]]} then {DIR_NAMES[d]} {gap:.2f} s later (no time to reset)"
                        if prev[3] is None else
                        f"{hand} hand's dot is cut {DIR_NAMES[prev[0]]} (the other way from the {DIR_NAMES[prev[3]]} cut before it), "
                        f"then it cuts {DIR_NAMES[d]} {gap:.2f} s later (no time to reset)")
            prev = (swing_exit_dir(sw), sw[-1].t, sw[0].t, None)     # (a flick leaves the way its last block is cut)
    # blocks inside a wall (in_wall: check.py's rule)
    for n in notes:
        if any(in_wall(w, n) for w in near.at(n.t)):
            add("wall", n, "Block inside a wall")
    # two blocks on one spot (less than 20 ms apart, as check.py finds them)
    for n, o, copy in spot_pairs(notes):
        add("spot", n, "The same block twice (fix_cubes.py takes the copy out)" if copy else "Two blocks on the same spot", [o])
    # hands swinging into each other: a two-hand hit (two_hand_pairs) side by side, the hands' cuts
    # meeting, red left of blue or in its lane (check.py's rule, bsmap.swing_clash; crossed hands below)
    for r, b in two_hand_pairs(notes):
        if r.x <= b.x and swing_clash(r.x, r.y, r.d, b.x, b.y, b.d):   # (two rows apart: an arm cross)
            add("clash", r, "Both hands swing into each other", [b])
    # crossed hands, as check.py counts them (crossed_pairs); crossed arms swinging into each other named so
    # (official maps cross the arms in a few shapes from Hard on: bsmap.arm_cross)
    for r, b in crossed_pairs(notes, lvl.difficulty):
        if r.d in (2, 4, 6) and b.d in (3, 5, 7) and abs(r.y - b.y) < 2:
            add("clash", r, "Both hands swing into each other (arms crossed)", [b])
        else:
            add("crossed", r, "Hands crossed (red right of blue)", [b])
    # a block on the side another block's swing comes in from (with one saber only one arriving with it);
    # the window at the speed the blocks come at: a level's NJS 0 is its difficulty's default, as the game
    # plays it (until 1.9.1 the window of NJS 0, an Easy level's, in an Expert+ level too)
    njs = lvl.njs if lvl.njs > 0.01 else default_njs(lvl.difficulty)
    for a, b in blocked_entry(notes, mode_entry_window(lvl.characteristic, njs)):
        add("blocked", a, "Another block is in the way of this swing", [b])
    # bombs on a block's spot
    for o in lvl.bombs:
        n = next((n for n in notes if abs(n.t - o.t) < 0.15 and n.x == o.x and n.y == o.y), None)
        if n is not None:
            add("bomb", n, "Bomb on the same spot as a block")
    # blocks coming right after a floor wall in its lanes: hidden behind it until too late
    for n in notes:
        if any(wall_hides(w, n) for w in near.at(n.t)):
            add("hidden", n, "Block hidden behind a wall until just before it arrives")
    # blocks a wall keeps the player from reaching: past a middle-lane wall, above a crouch wall
    for n in notes:
        if any(wall_keeps_out(w, n) for w in near.at(n.t)):
            add("reach", n, "A wall keeps the player from reaching this block")
    # a block right behind a block on the same spot, of the other colour or of its own colour straight
    # in front of the eyes: hidden until late
    import placement as PL
    for front, hidden in PL.vision_blocks(notes, PL.VISION_S.get(lvl.difficulty, 0.3)):
        add("vision", hidden, "Block hidden right behind a block of the other colour (its arrow shows too late)"
            if front.c != hidden.c else "Block hidden right in front of the eyes behind a block of its own colour "
            "(its arrow shows too late)")
    # One Saber: a block behind a nearer one for half its time on screen or more (view.py), the blocks
    # moving as the page moves them (with the level's NJS events: until 1.9.1 at the base NJS)
    if bpm and lvl.characteristic == "OneSaber" and notes:
        import njs_events as NE
        import view as VW
        njs_ev = [(sec(b), p_, e_, d_) for b, p_, e_, d_ in NE.read(lvl.raw)] \
            if lvl.raw and str(lvl.version).startswith("4") else []
        for m, share, front in VW.level_hidden(lvl, bpm, njs_ev=njs_ev):
            add("view", m, f"Block hidden behind a nearer block for {share:.0%} of its time on screen", [front])
    # a quick crossover: the arms must cross
    for first, second in PL.crossovers(notes, PL.CROSS_S.get(lvl.difficulty, 0.2)):
        add("cross", second, "Quick crossover: this block is on the other hand's side right after its block")
    # a block in an arc's way: on its curve while it runs, or crowding where it lands
    for _, head, tail in E.blocked_arcs(notes, lvl.raw):    # (as check.py judges it)
        add("arc", tail, "A block in an arc's way (on its curve, or crowding where it lands)")
    # a bomb on an arc's path (the saber follows the arc right through it): marked on the arc's head
    # block, at the bomb's moment (until 1.9.1 on the block nearest the bomb in time, either hand's, at
    # that block's moment)
    if lvl.bombs and lvl.raw:
        from elements import arc_path, on_arc_path
        arcs = [(s, arc_path(s, 60.0)) for s in arcs_and_chains(lvl.raw)[0]]   # (in beats: 60 BPM = one beat a second)
        for o in lvl.bombs:
            s = next((s for s, path in arcs if on_arc_path([path], o.b, o.x, o.y, near=0.9, pad_s=0.1)), None)
            if s is not None:
                add("arcbomb", arc_block(notes, s), "A bomb on the path of an arc", t=o.t)
    # a bomb on a saber's path, as the page moves the sabers (sabers.py): in a generated level a bomb
    # a blade's own path comes within 0.4 m of; in a human-made one a bomb the sabers still go
    # through when they dodge (the blade is cutting a block right there)
    if blades is not None and lvl.bombs and notes:
        import sabers as SB
        for o, d, c, why in SB.bomb_findings(blades, lvl.bombs, lvl.strict):
            n = min((m for m in notes if m.c == c), key=lambda m: abs(m.t - o.t), default=None) or min(notes, key=lambda m: abs(m.t - o.t))
            side = "left" if c == 0 else "right"
            add("bombpath", n, f"A bomb {d:.2f} m from the {side} saber as it swings (generated bombs keep {SB.BLADE_CLEAR} m off)"
                if why == "path" else f"A bomb the {side} saber cannot get around (it is cutting a block right there)", t=o.t)
    check_marks(lvl, add, bpm, sec, duration)
    out.sort(key=lambda p: p["t"])
    return out


def level_clock(lvl, bpm: float | None = None):
    """Seconds for a beat of a timed level (Song.timeline) without its song: the line through its two
    nearest timed objects (blocks, bombs, walls), `bpm` with one or none. Exact with one tempo, and
    between objects with a tempo change between them only near it."""
    pts: dict = {}
    for o in (*lvl.notes, *lvl.bombs, *lvl.walls):
        pts.setdefault(round(o.b, 6), o.t)
    bs = sorted(pts)
    ts = [pts[b] for b in bs]

    def sec(b: float) -> float:
        if len(bs) >= 2:
            i = min(max(bisect.bisect_right(bs, b) - 1, 0), len(bs) - 2)
            return ts[i] + (b - bs[i]) * (ts[i + 1] - ts[i]) / (bs[i + 1] - bs[i])
        b0, t0 = (bs[0], ts[0]) if bs else (0.0, 0.0)
        return t0 + (b - b0) * 60.0 / bpm if bpm else t0
    return sec


def _shape_known(group) -> bool:
    """Whether multihits.shape can judge a multi-note hit: not one whose one arrow way is none of the
    game's eight, as a Mapping Extensions angle (shape stops with an error on it, and check.py with it)."""
    ways = {n.d for n in group if n.d != 8}
    return len(ways) != 1 or next(iter(ways)) in DIR_VEC


def check_marks(lvl, add, bpm: float | None, sec, duration: float | None = None) -> None:
    """The marks for check.py's problems that are not marked above, by check.py's own rules (check_level),
    each on its block, or at its moment where it has none (a wall's, a bomb's, an NJS event's). (Until
    1.9.1 the page never marked them: a red block in a One Saber level, blocks outside the grid or turned off
    their direction, multi-note hits and sliders against the wiki, NJS events, arcs ending with no block or
    swinging the same way, more than five arcs at once, bombs where a hand reaches or stacked on one spot,
    walls against the format's rules, a hot start, objects outside the song, and blocks built off the
    music's beat.) check.py's notes (its warnings) are not marked: rates and shares over the whole level
    (its quickest gaps, flow breaks and sharp turns per 100, swings on a sound, the top row's share, empty
    stretches, how it rates and feels), bombs right next to a block, two hands cutting opposite ways in the
    top row, hits that are not a stack, window or tower, a dot beside an arrow, towers one after another,
    the song's end, NJS events in a human level; nor the song's own problems (Info.dat, its files, its
    look) and the ladder's."""
    import multihits as MH
    import music_walls as MW
    notes, d = lvl.notes, lvl.difficulty
    by_b = sorted(notes, key=lambda n: n.b)
    bb = [n.b for n in by_b]

    def near_beat(b: float, tol: float) -> list:
        return by_b[bisect.bisect_left(bb, b - tol):bisect.bisect_right(bb, b + tol)]

    for n in notes:
        if not (0 <= n.x <= 3 and 0 <= n.y <= 2):
            add("grid", n, "Block outside the grid (lanes 0-3, rows 0-2)")
    if lvl.characteristic == "OneSaber":                 # (One Saber turns the left saber off)
        for n in notes:
            if n.c == 0:
                add("red", n, "A red block in a One Saber level: the left saber is off, it cannot be cut")
    for n in notes:
        if n.a % 45 if n.d == 8 else n.a:
            add("turned", n, "A block turned off its direction (an arrow's angle offset must be 0, a dot's a multiple of 45)")
    # multi-note hits and sliders (multihits.py, the mapping wiki and the ranking criteria)
    hits = [(g, MH.shape(g) if _shape_known(g) else "unknown") for g in MH.groups(notes)]
    runs = MH.sliders(notes, bpm) if bpm else []
    for g, k in hits:
        if k == "across":
            add("hit", g[0], "One hand's blocks side by side across their cut (hitbox abuse)", g[1:])
        elif k == "awkward":
            add("hit", g[0], "One hand's arrows pointing different ways in one hit (an awkward curve)", g[1:])
    if d == "Easy":
        for g, _ in hits:
            add("hit", g[0], "A multi-note hit on Easy (the mapping wiki: none on Easy)", g[1:])
        for r in runs:
            add("hit", r[0][0], "A slider on Easy (the mapping wiki: none on Easy)", [n for m in r for n in m][1:])
    elif d in ("Normal", "Hard"):
        for g, k in hits:
            if len(g) >= 3 or k == "window":
                add("hit", g[0], f"A {'window' if k == 'window' else 'hit of three blocks or more'} on {d} (the mapping wiki: "
                                 "stacks and sliders two blocks long at most)", g[1:])
        for r in runs:
            if sum(len(m) for m in r) >= 3:
                add("hit", r[0][0], f"A slider of three blocks or more on {d} (the mapping wiki: two at most)",
                    [n for m in r for n in m][1:])
    for r in runs:
        f = MH.slider_faults(r, bpm)
        if f:
            add("slider", r[0][0], f"A slider breaking the ranking criteria's rules ({', '.join(f)})", [n for m in r for n in m][1:])
    # NJS events (v4.1): within 25% of the base NJS, a smooth easing where blocks are in view, rises spread out
    if bpm and lvl.raw and str(lvl.version).startswith("4"):
        import njs_events as NE
        nev = NE.read(lvl.raw)
        if nev:
            import timing as TM
            base = lvl.njs if lvl.njs > 0.01 else default_njs(d)
            hj_s = half_jump_beats(bpm, base, lvl.offset) * 60.0 / bpm
            for f in NE.faults([(sec(b), p_, e_, d_) for b, p_, e_, d_ in nev], base, hj_s, TM.cut_times(notes)):
                m = re.search(r" at (-?\d+(?:\.\d+)?) s", f)
                add("njs", None, f"NJS events: {f}", t=float(m.group(1)) if m else sec(nev[0][0]))
    # arcs: ending with no block of their colour (not running on into another arc), two blocks swinging the
    # same way, more than five going at once for one hand
    arcs = [{"b": hb, "c": c, "tb": tb, "x": h[0], "y": h[1], "tx": e[0], "ty": e[1]}     # (as check.py reads them: arc_ends)
            for hb, c, tb, h, e in arc_end_spots(lvl.raw)] if lvl.raw else []
    for s in arcs:
        if not any(n.c == s["c"] and abs(n.b - s["tb"]) < 2e-3 for n in near_beat(s["tb"], 2e-3)) \
                and not any(o["c"] == s["c"] and abs(o["b"] - s["tb"]) < 2e-3 for o in arcs):
            add("arcend", arc_block(notes, s), "An arc that ends with no block (it reads as broken)", t=sec(s["tb"]))
        if E.same_way_arcs(near_beat((s["b"] + s["tb"]) / 2, abs(s["tb"] - s["b"]) / 2 + 2e-3), [s]):
            head = arc_block(notes, s)
            add("arcway", head, "An arc whose two blocks swing the same way (the saber must come back along it with "
                                "nothing to cut)", t=head.t if head is not None else sec(s["b"]))
    for c in (0, 1):
        going = 0
        for b, step, i in sorted([(s["b"], 1, i) for i, s in enumerate(arcs) if s["c"] == c]
                                 + [(s["tb"], -1, i) for i, s in enumerate(arcs) if s["c"] == c]):
            going += step
            if going > 5:
                add("arcs", arc_block(notes, arcs[i]), f"More than five arcs going at once for the {'left' if c == 0 else 'right'} "
                                                       "hand (the ranking criteria: five at most)", t=sec(b))
                break
    # bombs: where a hand reaches up for its next block; less than 20 ms after another on the same spot
    by_t = sorted(notes, key=lambda n: n.t)
    tt = [n.t for n in by_t]
    for o in lvl.bombs:
        n = E.in_reach(o.x, o.y, o.t, by_t[bisect.bisect_left(tt, o.t):bisect.bisect_right(tt, o.t + E.BOMB_REACH_S + 1e-6)])
        if n is not None:
            add("bombreach", n, "A bomb where a hand reaches for its next block", t=o.t)
    last_at: dict = {}
    for o in sorted(lvl.bombs, key=lambda o: o.t):
        if (o.x, o.y) in last_at and o.t - last_at[(o.x, o.y)] < E.BOMB_STACK_S:
            add("bombstack", None, "A bomb less than 20 ms after another on the same spot", t=o.t)
        last_at[(o.x, o.y)] = o.t
    # walls the map format and the ranking criteria rule out
    for w in lvl.walls:
        if w.d < 0 or w.w < 0 or w.h < 0:
            add("badwall", None, "A wall with a negative length, width or height", t=w.t)
        if w.w > 0 and w.h > 0 and 0 <= w.t_end - w.t < 0.015 and MW._moving(w):
            add("badwall", None, "A wall to dodge that lasts under 15 ms", t=w.t)
        if w.d > 0 and w.w > 0 and w.h > 0 and wall_covers(w, 1, 1) and wall_covers(w, 2, 1):
            add("badwall", None, "A wall over both middle lanes, too low to crouch under", t=w.t)
    # the first thing to hit or dodge at least 1.5 s in (no hot start), nothing before the song or after its audio
    acts = ([(n.t, n) for n in notes] + [(o.t, None) for o in lvl.bombs] + [(w.t, None) for w in lvl.walls if MW._moving(w)])
    if acts:
        first = min(acts, key=lambda a_: a_[0])
        if first[0] < 1.5:
            add("hotstart", first[1], f"The first thing to hit or dodge comes {first[0]:.2f} s in (a hot start: the ranking "
                                      "criteria ask 1.5 s at least, the mapping wiki plans about 2 s)", t=first[0])
        for a_, n in acts:
            if a_ < 0 or (duration and a_ > duration):
                add("outside", n, "Before the song starts or after its audio ends (BeatSaver rejects such a map)", t=a_)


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
MAX_LIGHT_EVENTS = 30000     # a busier lightshow reads coarser in time on the page (thin_lights)


def thin_lights(ev: list, cap: int = MAX_LIGHT_EVENTS) -> list:
    """A lightshow's events ([seconds, type or slot, value, ...], in time order) cut down to `cap` evenly
    over the song: each light's last event in each time step kept, the step as short as fits, so a busy
    show reads coarser in time all through (until 1.9.1 the events past the cap were cut off, and the
    lights froze on their last state from there to the end)."""
    if len(ev) <= cap:
        return ev
    t0 = ev[0][0]

    def thinned(step: float) -> list:
        last: dict = {}
        for e in ev:
            last[(e[1], math.floor((e[0] - t0) / step))] = e          # (the last of each light in each step)
        return sorted(last.values(), key=lambda e: e[0])
    lo, hi = 0.0, max(ev[-1][0] - t0, 1e-3)
    while len(thinned(hi)) > cap:
        hi *= 2
    for _ in range(24):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(thinned(mid)) <= cap else (mid, hi)
    return thinned(hi)


COLOR_FLOAT_MAX = 8.0   # numbers of a colour with a fraction, none over this, are a 0-1 colour (look.FLOAT_MAX)


def _rgb(c) -> list[int] | None:
    """A colour from Info.dat ({r, g, b} numbers, or a "#rrggbb" string) as 0-255 ints; None when it is
    none. The numbers are 0-1, as the game keeps colours, where none is over 1 or one has a fraction
    (none over COLOR_FLOAT_MAX: a light's 0-1 colour can go over 1, brighter; held at full here); whole
    numbers over 1 are 0-255. The rule is look.to_rgb's, its master copy (which raises an error where
    this gives None). (Until 1.9.1 the largest number alone decided, over 1.5 meaning 0-255:
    {"r": 2, "g": 0.2, "b": 0.2}, a light colour over 1, read as (2, 0, 0), all but black; and a
    number that was not one stopped the page with a Python error.)"""
    if isinstance(c, str):
        h = c.strip().lstrip("#")
        if len(h) in (6, 8) and all(ch in "0123456789abcdefABCDEF" for ch in h):
            return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
        return None
    if isinstance(c, dict) and all(k in c for k in ("r", "g", "b")):
        try:
            v = [float(c["r"]), float(c["g"]), float(c["b"])]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(x) for x in v):
            return None
        unit = max(v) <= 1.0 or (any(x != int(x) for x in v) and max(v) <= COLOR_FLOAT_MAX)
        return [max(0, min(255, round(x * (255.0 if unit else 1.0)))) for x in v]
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
    (SongCore), the last one winning. The lights' colours under colour boost too (envLeftBoost,
    envRightBoost) where the environment or the scheme has them, and a scheme's own white."""
    out = {k: list(v) for k, v in DEFAULT_COLORS.items()}
    env = environment_of(song, lvl)
    pal = environment_palette(env)
    if pal:                                                  # the environment's own palette
        for key, name in (("left", "saberA"), ("right", "saberB"), ("envLeft", "env0"), ("envRight", "env1"), ("walls", "walls")):
            if pal.get(name):
                out[key] = [max(0, min(255, round(x * 255))) for x in pal[name]]
        boosts = [pal.get("env0Boost"), pal.get("env1Boost")]
        if (environment_lights(env) or {}).get("boost", True) and all(b and sum(b) > 0.01 for b in boosts):
            out["envLeftBoost"], out["envRightBoost"] = ([max(0, min(255, round(x * 255))) for x in b] for b in boosts)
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
                               ("walls", "obstaclesColor", notes), ("envWhite", "environmentColorW", lights)):
            c = _rgb(cs.get(name)) if use else None
            if c:
                out[key] = c
        if lights and (_rgb(cs.get("environmentColor0")) or _rgb(cs.get("environmentColor1"))):
            # (the scheme's lights under boost: its own boost colours, else its plain ones)
            for key, name, plain in (("envLeftBoost", "environmentColor0Boost", "envLeft"),
                                     ("envRightBoost", "environmentColor1Boost", "envRight")):
                c = _rgb(cs.get(name))
                out[key] = c if c and sum(c) > 2 else list(out[plain])
    cd = entry.get("_customData") or entry.get("customData") or {}
    for key, names in (("left", ("_colorLeft", "colorLeft")), ("right", ("_colorRight", "colorRight")),
                       ("envLeft", ("_envColorLeft", "envColorLeft")), ("envRight", ("_envColorRight", "envColorRight")),
                       ("walls", ("_obstacleColor", "obstacleColor")),
                       ("envLeftBoost", ("_envColorLeftBoost", "envColorLeftBoost")),
                       ("envRightBoost", ("_envColorRightBoost", "envColorRightBoost"))):
        c = next((_rgb(cd[n]) for n in names if n in cd), None)
        if c:
            out[key] = c
    return out


def group_lit(song, lvl, env: str | None = None) -> bool:
    """Does the level light its environment with light groups (v3 event box groups, or those of a v4
    level's lightshow file)? The page draws only the basic lights, so the rest of its scene then
    pulses with the hits. Never in an environment `env` known to have no light groups (Origins, Nice,
    Big Mirror...: the game plays none of those events there; until 1.9.0 the page lit the scene's
    dark parts there too)."""
    rec = environment_lights(env) if env else None
    if rec is not None and not rec.get("groups"):
        return False
    raw = lvl.raw or {}
    major = _version_of(raw).split(".")[0] if raw else "2"
    if major == "3":
        return bool(raw.get("lightColorEventBoxGroups") or raw.get("lightRotationEventBoxGroups"))
    if major == "4":
        p = song_path(song, _info_entry(song, lvl).get("lightshowDataFilename"))   # (until 1.9.1 any path)
        if p:
            try:
                return bool(json.loads(p.read_text(encoding="utf-8-sig")).get("eventBoxGroups"))
            except (OSError, ValueError):
                return False
    return False


def light_events(song, lvl, cap: int | None = MAX_LIGHT_EVENTS) -> list[list]:
    """The level's basic lighting events as [seconds, type, value, brightness] (v2 _events, v3
    basicBeatmapEvents, v4 the song's lightshow file). Group lighting (v3/v4 event boxes) is
    not read; the page then makes lights that pulse with the hits. A v3/v4 event with no
    brightness has brightness 0 (official files leave out every field whose value is 0; until 1.9.1
    it was read as full brightness); a v2 event with none full brightness (older files have no
    _floatValue)."""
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
                out.append([sec(e.get("b", 0)), e.get("et", 0), int(e.get("i", 0)), float(e.get("f", 0))])
    else:
        p = song_path(song, _info_entry(song, lvl).get("lightshowDataFilename"))   # (until 1.9.1 any path)
        if p:
            try:
                ls = json.loads(p.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                ls = {}
            data = ls.get("basicEventsData", [])
            for e in ls.get("basicEvents", []):
                i = e.get("i", 0)
                d = data[i] if 0 <= i < len(data) else {}
                if d.get("t", 0) in LIGHT_TYPES:
                    out.append([sec(e.get("b", 0)), d.get("t", 0), int(d.get("i", 0)), float(d.get("f", 0))])
    out.sort(key=lambda e: e[0])
    return thin_lights(out, cap) if cap else out      # (until 1.9.1 cut off after MAX_LIGHT_EVENTS)


# ---------------------------------------------------------------------------
# the scene's lights: each environment's own layout, its light groups, colour boost
# ---------------------------------------------------------------------------
# The scene has five light roles: 0 the back lights, 1 the structure's own lights ("rings"), 2 and 3
# the left and right lasers, 4 the centre lights. Each environment's basic lights and light groups
# take a role by the game's own names for them (references/environment-lights.json): "Runway",
# "Chevron" the centre, a laser on the left the left lasers, "Background", "Towers" the back... The
# classic environments (no light groups) keep the classic types 0-4 as they are.
ENV_LIGHTS_PATH = Path(__file__).resolve().parent.parent / "references" / "environment-lights.json"
_ENV_LIGHTS: dict | None = None
_CENTRE_WORDS = ("runway", "chevron", "lane", "floor", "player", "stage", "display", "centre", "center",
                 "platform", "track", "spectrogram", "monitor", "door", "fret", "string", "dance", "equalizer",
                 "skull", "head", "face", "helmet", "visor", "logo", "text", "icon", "dots")
_BACK_WORDS = ("background", "distant", "tower", "mountain", "building", "star", "cloud", "window", "vista",
               "aurora", "hemisphere", "moon", "sun", "far ", "bg ", "scaffold", "debris", "crowd", "figure",
               "particle", "underground", "house", "garden", "tree", "cars", "flower", "sphere", "heart", "ghost",
               "obelisk", "ambient", "sky", "water", "galaxy", "bloom", "silhouette", "roof", "lightning", "rain",
               "dust", "graffiti", "train", "flare")
_LASER_WORDS = ("laser", "beam", "projector", "flag", "spike", "fire", "lasher", "spotlight", "bolt")
# where an environment's names mislead: (environment, the group name's start) -> role
_ROLE_OF = {("ColliderEnvironment", "Center Blocks"): 1}
GROUP_REPS = 16         # elements followed in each light group (spread evenly over a bigger one)
GROUP_TOL = 0.04        # how far the page's reading of a role's brightness and colour may stray from the show
TURN_TOL = 2.0          # ... and of its turn (degrees)
MAX_GROUP_POINTS = 12000   # per role
JUMP_S = 0.0025         # two points of a role's light this close: a change at once (the page draws lines between points)
EASED_STEPS = 8         # points read inside an eased move (straight lines between them follow its curve)
EASES = frozenset({0, 1, 2, 3, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 100, 101, 102})  # (the game's easings)
STROBE_HOLD_S = 1000.0  # a strobe with no event after it runs on this long (as in the game)
STROBE_MAX_MARKS = 20000  # most blinks (half cycles, or pulse steps) read in one strobe's stretch
_LS_CACHE: dict = {}


def environment_lights(name: str) -> dict | None:
    """An environment's lights as the game defines them (references/environment-lights.json)."""
    global _ENV_LIGHTS
    if _ENV_LIGHTS is None:
        try:
            _ENV_LIGHTS = json.loads(ENV_LIGHTS_PATH.read_text(encoding="utf-8"))["environments"]
        except (OSError, ValueError, KeyError):
            _ENV_LIGHTS = {}
    return _ENV_LIGHTS.get(name) or _ENV_LIGHTS.get(str(name) + "Environment")


def _side(name: str) -> int:
    """-1 a light on the left, 1 on the right, 0 neither, by its name ("Left Lasers", "Hoop L1",
    "SideSet 01 R", "LatticeTopLeft")."""
    n = " " + re.sub(r"[^a-z0-9]+", " ", str(name).lower()) + " "
    left = "left" in n or re.search(r" l\d* ", n) is not None
    right = re.search(r"(?<!b)right", n) is not None or re.search(r" r\d* ", n) is not None
    return -1 if left and not right else 1 if right and not left else 0


def light_role(name: str, env: str = "") -> int:
    """The scene's role for a light or light group of an environment, by its name."""
    for (e, start), role in _ROLE_OF.items():
        if e == env and str(name).startswith(start):
            return role
    n = " " + str(name).lower().replace("_", " ") + " "
    side = _side(name)
    if any(w in n for w in _CENTRE_WORDS):
        return 4
    if side and any(w in n for w in _LASER_WORDS):
        return 2 if side < 0 else 3
    if any(w in n for w in _BACK_WORDS):
        return 0
    if side:
        return 2 if side < 0 else 3
    return 1


def light_layout(env: str) -> tuple[dict, dict]:
    """How the page reads an environment's basic events: event type -> the page's slot (0-4 the
    classic lights, 100 + type the other lights, 5 colour boost, 8 and 9 ring spin and zoom, 12 and 13
    the left and right laser speed; types that switch other things are left out), and each light
    slot -> its role. An environment the file does not know: the classic layout."""
    rec = environment_lights(env)
    if not rec or not rec.get("basic"):
        return {t: t for t in (0, 1, 2, 3, 4, 5, 8, 9, 12, 13)}, {t: t for t in range(5)}
    classic = not rec.get("groups")
    slots: dict = {}
    roles: dict = {}
    for ty, kind, name in rec["basic"]:
        ty = int(ty)
        if kind == "light":
            s = ty if classic and 0 <= ty <= 4 else 100 + ty
            slots[ty] = s
            roles[s] = ty if s == ty else light_role(name, env)
        elif kind in ("boost", "ring_spin", "ring_zoom"):
            slots[ty] = {"boost": 5, "ring_spin": 8, "ring_zoom": 9}[kind]
        elif kind == "speed":
            slots[ty] = 12 if _side(name) < 0 else 13
    return slots, roles


def _lightshow(song, lvl) -> dict:
    """A v4 level's lightshow file, read once per change of the file."""
    p = song_path(song, _info_entry(song, lvl).get("lightshowDataFilename"))   # (until 1.9.1 any path)
    if not p:
        return {}
    try:
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
        if key not in _LS_CACHE:
            _LS_CACHE.clear()
            _LS_CACHE[key] = json.loads(p.read_text(encoding="utf-8-sig"))
        return _LS_CACHE[key]
    except (OSError, ValueError):
        return {}


def _num(v, d: float = 0.0) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else d


def _basic_and_boost(song, lvl) -> tuple[list, list]:
    """Every basic event of the level, [seconds, type, value, brightness], and its colour boost
    switches, [seconds, 1 on / 0 off] (v2 type 5, v3 colour boost events, v4 the lightshow file's).
    A v3/v4 event's left-out brightness is 0, a v2 event's 1 (as light_events reads them; until 1.9.1
    1 in every version)."""
    raw = lvl.raw or {}
    sec = lambda b: round(song.beat_to_sec(_num(b), lvl.bpm_changes), 4)  # noqa: E731
    major = _version_of(raw).split(".")[0] if raw else "2"
    ev: list = []
    boost: list = []
    if major == "2":
        for e in raw.get("_events") or []:
            ty = int(_num(e.get("_type")))
            if ty == 5:
                boost.append([sec(e.get("_time")), 1 if int(_num(e.get("_value"))) == 1 else 0])
            else:
                ev.append([sec(e.get("_time")), ty, int(_num(e.get("_value"))), _num(e.get("_floatValue"), 1.0)])
    elif major == "3":
        for e in raw.get("basicBeatmapEvents") or []:
            ty = int(_num(e.get("et")))
            if ty == 5:
                boost.append([sec(e.get("b")), 1 if int(_num(e.get("i"))) == 1 else 0])
            else:
                ev.append([sec(e.get("b")), ty, int(_num(e.get("i"))), _num(e.get("f"))])
        for e in raw.get("colorBoostBeatmapEvents") or []:
            boost.append([sec(e.get("b")), 1 if e.get("o") else 0])
    else:
        ls = _lightshow(song, lvl)
        data, bdata = ls.get("basicEventsData") or [], ls.get("colorBoostEventsData") or []
        for e in ls.get("basicEvents") or []:
            i = e.get("i", 0)
            d = data[i] if isinstance(i, int) and 0 <= i < len(data) else {}
            ev.append([sec(e.get("b")), int(_num(d.get("t"))), int(_num(d.get("i"))), _num(d.get("f"))])
        for e in ls.get("colorBoostEvents") or []:
            i = e.get("i", 0)
            d = bdata[i] if isinstance(i, int) and 0 <= i < len(bdata) else {}
            boost.append([sec(e.get("b")), 1 if _num(d.get("b")) else 0])
    ev.sort(key=lambda e: e[0])
    boost.sort(key=lambda e: e[0])
    return ev, boost


def _ease_of(v) -> int | None:
    """A save file's easing number as the game reads it (BeatmapTypeConverters.ConvertEaseType): None, no
    easing, for -1, 4-18 (sine, cubic, quartic, quintic, exponential) and any number it does not know;
    omitted, linear (0)."""
    e = int(_num(v))
    return e if e in EASES else None


def _group_cues(song, lvl) -> list:
    """The light group events of a level (v3: its own event box groups; v4: its lightshow file's) as
    (beat, group, "color" | "rotation", boxes). A box: (index filter, beat spread, spread type 1 wave /
    any other a step, value spread, its type, spread affects the first event, events, axis, the value
    spread's easing); a colour the game does not know is the primary, a yes/no field is set only at 1. Colour events: (beat offset, "on" | "to" | "hold", colour 0 primary / 1 secondary / 2 white,
    brightness, easing, strobes per beat, strobe brightness, strobe fade); rotation events: (beat offset,
    "on" | "to" | "hold", 0, degrees, easing, loops, way: 0 the short way, 1 clockwise, 2 counter-
    clockwise). An easing is the game's (_ease_of): an event with none comes at once ("on"); "hold" is an
    extend (the event before it carried on); a flipped box turns its degrees the other way."""
    raw = lvl.raw or {}
    major = _version_of(raw).split(".")[0] if raw else "2"
    out: list = []
    if major == "3":
        for gr in raw.get("lightColorEventBoxGroups") or []:
            boxes = []
            for bx in gr.get("e") or []:
                evs = []
                for e in bx.get("e") if isinstance(bx.get("e"), list) else []:
                    i = int(_num(e.get("i")))           # (v3 colour events have no easing: 1 is a linear fade)
                    mode = "to" if i == 1 else "hold" if i == 2 else "on"
                    evs.append((_num(e.get("b")), mode, _colour_type(e.get("c")), _num(e.get("s")), 0 if mode == "to" else None,
                                int(_num(e.get("f"))), _num(e.get("sb")), _flag(e.get("sf"))))
                boxes.append((bx.get("f") or {}, _num(bx.get("w")), int(_num(bx.get("d"))), _num(bx.get("r")),
                              int(_num(bx.get("t"))), _flag(bx.get("b")), evs, 0, _ease_of(bx.get("i"))))
            out.append((_num(gr.get("b")), int(_num(gr.get("g"))), "color", boxes))
        for gr in raw.get("lightRotationEventBoxGroups") or []:
            boxes = []
            for bx in gr.get("e") or []:
                flip = -1.0 if _flag(bx.get("r")) else 1.0
                evs = [_turn_event(e, flip, "o") for e in bx.get("l") or []]
                boxes.append((bx.get("f") or {}, _num(bx.get("w")), int(_num(bx.get("d"))), _num(bx.get("s")) * flip,
                              int(_num(bx.get("t"))), _flag(bx.get("b")), evs, int(_num(bx.get("a"))),
                              _ease_of(bx.get("i"))))
            out.append((_num(gr.get("b")), int(_num(gr.get("g"))), "rotation", boxes))
    elif major == "4":
        ls = _lightshow(song, lvl)
        at = lambda lst, i: lst[i] if isinstance(i, int) and 0 <= i < len(lst) else {}  # noqa: E731
        filters = ls.get("indexFilters") or []
        cbx, cev = ls.get("lightColorEventBoxes") or [], ls.get("lightColorEvents") or []
        rbx, rev = ls.get("lightRotationEventBoxes") or [], ls.get("lightRotationEvents") or []
        for gr in ls.get("eventBoxGroups") or []:
            kind = int(_num(gr.get("t"), 1))
            if kind not in (1, 2):                  # (translation and FX events move and shape, they do not light)
                continue
            boxes = []
            for bx in gr.get("e") or []:
                fl = at(filters, bx.get("f"))
                if kind == 1:
                    b = at(cbx, bx.get("e"))
                    evs = []
                    for le in bx.get("l") or []:
                        e = at(cev, le.get("i"))
                        ease = _ease_of(e.get("e"))         # (omitted: linear)
                        mode = "hold" if int(_num(e.get("p"))) == 1 else "on" if ease is None else "to"
                        evs.append((_num(le.get("b")), mode, _colour_type(e.get("c")), _num(e.get("b")), ease,
                                    int(_num(e.get("f"))), _num(e.get("sb")), _flag(e.get("sf"))))
                    boxes.append((fl, _num(b.get("w")), int(_num(b.get("d"))), _num(b.get("s")),
                                  int(_num(b.get("t"))), _flag(b.get("b")), evs, 0, _ease_of(b.get("e"))))
                else:
                    b = at(rbx, bx.get("e"))
                    flip = -1.0 if _flag(b.get("f")) else 1.0
                    evs = [_turn_event(at(rev, le.get("i")), flip, "d", _num(le.get("b"))) for le in bx.get("l") or []]
                    boxes.append((fl, _num(b.get("w")), int(_num(b.get("d"))), _num(b.get("s")) * flip,
                                  int(_num(b.get("t"))), _flag(b.get("b")), evs, int(_num(b.get("a"))),
                                  _ease_of(b.get("e"))))
            out.append((_num(gr.get("b")), int(_num(gr.get("g"))), "color" if kind == 1 else "rotation", boxes))
    out.sort(key=lambda c: c[0])
    return out


def _turn_event(e: dict, flip: float, way_key: str, beat: float | None = None) -> tuple:
    """A rotation event as _group_cues gives it (v3: its own beat, its way "o", one the game does not
    know read as the short way; v4: the beat of its place in the box, its way "d" as written). The flip
    turns its degrees, never its loops or way."""
    ease = _ease_of(e.get("e"))
    mode = "hold" if int(_num(e.get("p"))) == 1 else "on" if ease is None else "to"
    way = int(_num(e.get(way_key)))
    if way_key == "o" and way not in (0, 1, 2):
        way = 0
    return (_num(e.get("b")) if beat is None else beat, mode, 0, _num(e.get("r")) * flip, ease,
            int(_num(e.get("l"))), way)


def _colour_type(v) -> int:
    """A colour event's colour as the game reads it: 0 primary, 1 secondary, 2 white; any other the primary."""
    c = int(_num(v))
    return c if c in (0, 1, 2) else 0


def _flag(v) -> int:
    """A yes/no field as the game tests it: set only when it is 1."""
    return 1 if int(_num(v)) == 1 else 0


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


class _NetRandom:
    """.NET's System.Random seeded (the subtractive generator the game's random index filters use):
    next(k) as Random.Next(k)."""

    def __init__(self, seed: int):
        big, mseed = 2147483647, 161803398
        sa = [0] * 56
        mj = _i32(mseed - (big if seed == -2 ** 31 else abs(seed)))
        sa[55], mk = mj, 1
        for i in range(1, 55):
            ii = (21 * i) % 55
            sa[ii] = mk
            mk = _i32(mj - mk)
            if mk < 0:
                mk += big
            mj = sa[ii]
        for _ in range(4):
            for i in range(1, 56):
                sa[i] = _i32(sa[i] - sa[1 + (i + 30) % 55])
                if sa[i] < 0:
                    sa[i] += big
        self.sa, self.i, self.j, self.big = sa, 0, 21, big

    def next(self, k: int) -> int:
        self.i = 1 if self.i + 1 >= 56 else self.i + 1
        self.j = 1 if self.j + 1 >= 56 else self.j + 1
        r = _i32(self.sa[self.i] - self.sa[self.j])
        if r == self.big:
            r -= 1
        if r < 0:
            r += self.big
        self.sa[self.i] = r
        return int(r * (1.0 / self.big) * k)


def _filtered(n: int, fl: dict) -> tuple[list, list]:
    """The elements an index filter reaches in a group of n, as the game picks them (IndexFilter, the
    same keys in v3 and v4): (its units in the order the spreads run through them, the places in that
    list its limit keeps). A unit is a list of elements (a chunk lights as one; a place past the group's
    end has none). Chunks and sections are sized as the game sizes them, rounded up (8 elements in 3
    chunks: 3, 3 and 2; the first of 3 sections of 8: 3); step and offset with no step reaches the one
    unit at the offset, and none when the offset is past the end; a section past the group's end (or,
    reversed, before its start) runs back toward the group, as the game counts it (IndexFilter: its step
    is +1 when its end is at or after its start, else -1); a random filter ("n") shuffles the units (2)
    and/or picks the ones its limit keeps at random (2, 3), with the game's own generator and seed ("s");
    the limit ("l") keeps a share of the places, rounded up (0 or less, or 1 and more: all of them). A
    filter type other than 1 (sections) or 2 (step and offset) reaches nothing (the game drops the box)."""
    import numpy as np
    c = int(_num(fl.get("c")))
    chunk = math.ceil(n / c) if c > 0 else 1
    units = math.ceil(n / chunk)
    rev = bool(int(_num(fl.get("r"))))
    f, p, t = int(_num(fl.get("f"))), int(_num(fl.get("p"))), int(_num(fl.get("t")))
    if f not in (1, 2):
        return [], []
    if f == 2:                                      # step and offset: from the p-th, every t-th
        rem = units - p
        if rem <= 0:
            return [], []
        count = math.ceil(rem / t) if t else 1
        start, step = (units - 1 - p, -t) if rev else (p, t)
    else:                                           # sections: the t-th of p
        size = math.ceil(units / max(1, p))
        start = units - 1 - size * t if rev else size * t
        end = max(0, start - size + 1) if rev else min(units - 1, start + size - 1)
        step, count = (1 if end >= start else -1), abs(end - start) + 1
    vals = [start + i * step for i in range(count)]
    rnd, seed = int(_num(fl.get("n"))), int(_num(fl.get("s")))
    if rnd and not rnd & 1:                         # (shuffled: random, the order not kept)
        r, out = _NetRandom(seed), []
        for v in vals:
            j = r.next(len(out) + 1)
            if j == len(out):
                out.append(v)
            else:
                out.append(out[j])
                out[j] = v
        vals = out
    visible = _visible_count(count, fl)
    if rnd & 2:                                     # (the limit's places picked at random)
        r, kept = _NetRandom(seed), []
        for i in range(count):
            if r.next(count - i) < visible - len(kept):
                kept.append(i)
    else:
        kept = list(range(max(0, min(visible, count))))
    seq = [[e for e in range(v * chunk, min(n, v * chunk + chunk)) if e >= 0] for v in vals]
    return seq, kept


def _visible_count(count: int, fl: dict) -> int:
    """How many places an index filter's limit keeps of count (the game's VisibleCount, float32): all
    of them at a limit of 0 or less, or of 1; a share rounded up; more than count above 1 (its spreads
    are then sized for more places than there are)."""
    import numpy as np
    lim = float(np.float32(_num(fl.get("l"))))
    return count if lim <= 0.0 or lim == 1.0 else math.ceil(float(np.float32(count) * np.float32(lim)))


def _units(n: int, fl: dict) -> list:
    """The elements an index filter lights in a group of n (its limit kept), as _filtered, in its order."""
    seq, kept = _filtered(n, fl)
    return [seq[i] for i in kept]


def _element_events(song, lvl, cues: list, groups: dict, known: bool = False) -> tuple[dict, dict]:
    """Each light group's elements and their events in seconds, as the game plays them
    (BeatmapEventDataBoxGroup): in each group an element follows the first box that reaches it (a turn:
    the first on each axis), a box with no events too (it lights nothing, and ends the events before
    it); the spreads put its events later (by its place among the units, or among those the filter's
    limit keeps; a wave over the beat of the box's last listed event) and add to their brightness or
    turn (a spread of a whole turn or more turns as extra loops); its events of earlier groups end where
    this group's first event reaches it (colour from that beat on, a turn after it). A group the
    environment does not have plays nothing (when its groups are known), nor does a box whose filter
    the game drops (`known`: the environment is known, and the groups it has are `groups`, none
    too). Up to GROUP_REPS elements per group (spread evenly over a bigger one). Returns colour {group: {element: [(s, mode, colour, brightness, easing, strobes
    per beat, strobe brightness, strobe fade, beats per second there, beat)]}} and rotation {group:
    {(element, axis): [(s, mode, 0, degrees, easing, loops, way, beat)]}}."""
    import numpy as np
    to_s = lambda b: song.beat_to_sec(b, lvl.bpm_changes)  # noqa: E731
    out: dict = {"color": {}, "rotation": {}}
    reps_of: dict = {}
    for beat, g, kind, boxes in cues:
        if (groups or known) and g not in groups:
            continue                                # (the game drops a group its environment lacks)
        n = max(1, int(groups.get(g, {}).get("elements", 8) or 8))
        reps = reps_of.get(g)
        if reps is None:
            reps = reps_of[g] = set(range(n)) if n <= GROUP_REPS else \
                {round(i * (n - 1) / (GROUP_REPS - 1)) for i in range(GROUP_REPS)}
        store = out[kind].setdefault(g, {})
        reached: dict = {}
        for fl, w, d, dist, dtype, first, evs, axis, dease in boxes:
            seq, kept = _filtered(n, fl)
            if not kept:                            # (a box reaching no element, or one the game drops)
                continue
            also = int(_num(fl.get("d")))           # (what the limit also counts in: 1 the beat spread, 2 the value's)
            vis = _visible_count(len(seq), fl)
            nb = vis if also & 1 else len(seq)
            nv = vis if also & 2 else len(seq)
            last = evs[-1][0] if evs else 0.0       # (the last listed, as the game reads it)
            # a wave (1) spreads the starts so the last unit's last event ends on its beat spread (the box's
            # own events take their length off it); a step (any other) puts each unit that much later
            step = max(w - last, 0.0) / max(nb - 1, 1) if d == 1 else w
            sub = axis if kind == "rotation" else 0
            for r, i in enumerate(kept):
                ob, ov = (r if also & 1 else i), (r if also & 2 else i)
                if dtype != 1:                      # (a step: its easing over the whole count, times the count)
                    add = dist * float(_ease(np.array([ov / max(nv, 1)]), dease)[0]) * nv
                else:
                    add = dist * float(_ease(np.array([ov / max(nv - 1, 1)]), dease)[0])
                for el in seq[i]:
                    if el in reps and (el, sub) not in reached:
                        reached[(el, sub)] = (step * ob, add, first, evs)
        for (el, sub), (off, add, first, evs) in reached.items():
            lst = store.setdefault(el if kind == "color" else (el, sub), [])
            cut = beat + off
            while lst and (lst[-1][-1] >= cut - 1e-9 if kind == "color" else lst[-1][-1] > cut + 1e-9):
                lst.pop()
            new = []
            for j, ev in enumerate(evs):
                b = beat + off + ev[0]
                spread = add if j or first else 0.0
                if kind == "color":
                    strobe = tuple(ev[5:8]) if len(ev) >= 8 else (0, 0.0, 0)
                    bps = 1e-3 / max(to_s(b + 1e-3) - to_s(b), 1e-12)   # (the tempo there: a strobe's speed)
                    new.append((to_s(b), ev[1], ev[2], ev[3] + spread, ev[4], *strobe, bps, b))
                else:
                    loops, way = (ev[5], ev[6]) if len(ev) >= 7 else (0, 0)
                    new.append((to_s(b), ev[1], 0, ev[3] + math.copysign(abs(spread) % 360.0, spread), ev[4],
                                loops + int(abs(spread) // 360.0), way, b))
            if new and lst and new[0][-1] < lst[-1][-1]:
                lst.extend(new)
                lst.sort(key=lambda e: e[-1])
            else:
                lst.extend(new)
    return out["color"], out["rotation"]


def _out_bounce(u):
    import numpy as np
    return np.where(u < 0.3636364, 7.5625 * u * u,
                    np.where(u < 0.7272727, 7.5625 * (u - 0.5454546) ** 2 + 0.75,
                             np.where(u < 0.9090909, 7.5625 * (u - 0.8181818) ** 2 + 0.9375,
                                      7.5625 * (u - 0.9545454) ** 2 + 0.984375)))


def _ease(u, e: int | None):
    """The game's easings on 0..1 (numpy arrays; Tweening.Easing, by the save files' numbers): None, no
    easing, is linear here (as in a spread: an event with none comes at once, its caller's rule). Back and
    elastic ones swing past 0..1."""
    import numpy as np
    u = np.asarray(u, dtype=float)
    if e is None or e == 0:
        return u
    if e == 1:
        return u * u
    if e == 2:
        return u * (2 - u)
    if e == 3:
        return np.where(u < 0.5, 2 * u * u, -1 + (4 - 2 * u) * u)
    if e in (19, 20, 21):
        sq = lambda x: np.sqrt(np.clip(x, 0.0, None))  # noqa: E731
        if e == 19:
            return 1 - sq(1 - u * u)
        if e == 20:
            return sq(1 - (u - 1) ** 2)
        return np.where(u < 0.5, (1 - sq(1 - (2 * u) ** 2)) / 2, (sq(1 - (2 - 2 * u) ** 2) + 1) / 2)
    if e == 22:
        return 2.70158 * u ** 3 - 1.70158 * u ** 2
    if e == 23:
        return 1 + 2.70158 * (u - 1) ** 3 + 1.70158 * (u - 1) ** 2
    if e == 24:
        return np.where(u < 0.5, (2 * u) ** 2 * (7.189819 * u - 2.5949094) / 2,
                        ((2 * u - 2) ** 2 * (3.5949094 * (2 * u - 2) + 2.5949094) + 2) / 2)
    if e in (25, 26, 27):
        c4, c5 = 2.0943952, 1.3962635
        if e == 25:
            v = -np.power(2.0, 10 * u - 10) * np.sin((10 * u - 10.75) * c4)
        elif e == 26:
            v = np.power(2.0, -10 * u) * np.sin((10 * u - 0.75) * c4) + 1
        else:
            v = np.where(u < 0.5, -np.power(2.0, 20 * u - 10) * np.sin((20 * u - 11.125) * c5) / 2,
                         np.power(2.0, -20 * u + 10) * np.sin((20 * u - 11.125) * c5) / 2 + 1)
        return np.where((u == 0) | (u == 1), u, v)
    if e == 28:
        return 1 - _out_bounce(1 - u)
    if e == 29:
        return _out_bounce(u)
    if e == 30:
        return np.where(u < 0.5, (1 - _out_bounce(1 - 2 * u)) / 2, (1 + _out_bounce(2 * u - 1)) / 2)
    if e == 100:
        w = 1.665 * (u - 0.4) - 1
        return np.where(u < 0.517, 5.014 * u ** 3, 1 + 2.70158 * w ** 3 + 1.70158 * w ** 2)
    if e == 101:
        return np.where(u < 0.3, 37.037 * u ** 3, np.power(2.0, -10 * (u - 0.2)) * np.sin(10 * u * 2.0943952) + 1)
    if e == 102:
        return np.where(u < 0.3636364, 20.796 * u ** 3, _out_bounce(u))
    return u


def _ease_steps(e: int | None) -> int:
    """Points read inside a move with easing e: none in a straight one, more in a wavy one."""
    if e is None or e == 0:
        return 0
    if e in (25, 26, 27, 28, 29, 30, 100, 101, 102):
        return EASED_STEPS * 4
    if e in (22, 23, 24):
        return EASED_STEPS * 2
    return EASED_STEPS


def _moves_into(e: tuple) -> bool:
    """Whether an element moves into this event from the one before it (a fade, a turn): it has an
    easing and does not come at once."""
    return e[1] != "on" and e[4] is not None


def _colour_table(evs: list):
    """An element's colour events resolved as the game holds them: times, brightness, colour shares,
    strobes per beat, strobe brightness, strobe fade, beats per second, and whether each is faded into.
    An extend copies the event before it (its strobe too); one with none before it keeps its own values."""
    import numpy as np
    k = len(evs)
    te = np.array([float(e[0]) for e in evs])
    val, col = np.zeros(k), np.zeros((k, 3))
    col[:, 0] = 1.0
    f, sb, sf = np.zeros(k), np.zeros(k), np.zeros(k, dtype=bool)
    bps = np.array([float(e[8]) if len(e) > 8 else 1.0 for e in evs])
    fade = np.zeros(k, dtype=bool)
    for i, e in enumerate(evs):
        if e[1] == "hold" and i:
            val[i], col[i], f[i], sb[i], sf[i] = val[i - 1], col[i - 1], f[i - 1], sb[i - 1], sf[i - 1]
        else:
            c = int(e[2])
            val[i], col[i] = e[3], (1.0 if c == 0 else 0.0, 1.0 if c == 1 else 0.0, 1.0 if c == 2 else 0.0)
            if len(e) > 7:
                f[i], sb[i], sf[i] = e[5], e[6], bool(e[7])
        fade[i] = i > 0 and _moves_into(e)
    return te, val, col, f, sb, sf, bps, fade


def _strobes(table, end: float):
    """Each stretch of an element where a strobe runs (LightColorEventHandler): (its start s, the event's
    index, the tween's length s, Hz at its start, Hz at its end, strobe brightness at its start and end,
    pulsing (strobe fade), the stretch's end s, cut at end). Its speed is the strobe's per beat at the
    tempo of its event; along a fade the speed and the strobe brightness move to the next event's; with
    no event after it, it runs on (STROBE_HOLD_S)."""
    te, val, col, f, sb, sf, bps, fade = table
    k = len(te)
    out = []
    for i in range(k):
        j = i + 1 if i + 1 < k else None
        faded = j is not None and fade[j]
        hz0 = f[i] * bps[i]
        hz1 = f[j] * bps[i] if faded else hz0
        if hz0 <= 0 and hz1 <= 0:
            continue
        length = te[j] - te[i] if j is not None else STROBE_HOLD_S
        stop = min(te[i] + length, end)
        if length <= 0 or stop <= te[i]:
            continue
        out.append((te[i], i, length, hz0, hz1, sb[i], sb[j] if faded else sb[i], bool(sf[i]), stop))
    return out


def _strobe_phase(x, length: float, hz0: float, hz1: float):
    """A strobe's phase (cycles) x seconds into its stretch: its speed moving straight from hz0 to hz1."""
    return hz0 * x + (hz1 - hz0) * x * x / (2 * length)


def _colour_states(evs: list, at, end: float = 1e9):
    """An element's light at the times `at` (a sorted numpy array), as the game shows it
    (LightColorEventHandler): its brightness and the share of each colour (primary, secondary, white).
    Dark before its first event, which comes at once (its easing unused); from each event on, its own
    value held or, when the next event has an easing, fading to the next one's along it (clamped: no
    overshoot); an extend ("hold") copies the event before it. A strobe blinks to its strobe brightness
    every second half of a cycle, or pulses down to it and back (its strobe fade), from its event on."""
    import numpy as np
    te, val, col, f, sb, sf, bps, fade = table = _colour_table(evs)
    k = len(te)
    idx = np.searchsorted(te, at, side="right") - 1
    lit = idx >= 0
    ci = np.clip(idx, 0, k - 1)
    v_out = np.where(lit, val[ci], 0.0)
    c_out = np.where(lit[:, None], col[ci], np.array([1.0, 0.0, 0.0]))
    nxt = idx + 1
    tr = lit & (nxt < k)
    tr[tr] = fade[nxt[tr]]
    if tr.any():
        a, b = idx[tr], nxt[tr]
        u = np.clip((at[tr] - te[a]) / np.maximum(te[b] - te[a], 1e-9), 0, 1)
        eases = [evs[j][4] for j in b]
        for e in set(eases):
            sel = np.array([x == e for x in eases])
            u[sel] = np.clip(_ease(u[sel], e), 0.0, 1.0)        # (Color.Lerp: never past either end)
        v_out[tr] = val[a] + (val[b] - val[a]) * u
        c_out[tr] = col[a] + (col[b] - col[a]) * u[:, None]
    for t0, i, length, hz0, hz1, sb0, sb1, pulse, stop in _strobes(table, end):
        sel = (idx == i) & (at < stop)
        if not sel.any():
            continue
        x = at[sel] - t0
        ph = np.mod(_strobe_phase(x, length, hz0, hz1), 1.0)
        low = sb0 + (sb1 - sb0) * (x / length)              # (the strobe brightness: as set, not times the light's)
        if pulse:
            q = 1 - np.abs(2 * ph - 1)
            v_out[sel] = low + (v_out[sel] - low) * np.where(q < 0.5, 4 * q ** 3, 1 - (2 - 2 * q) ** 3 / 2)
        else:
            v_out[sel] = np.where(ph <= 0.5, v_out[sel], low)
    return v_out, c_out


def _delta_angle(a: float, b: float) -> float:
    """Mathf.DeltaAngle: the short way from a to b, in (-180, 180]."""
    d = (b - a) % 360.0
    return d - 360.0 if d > 180.0 else d


def _turn_table(evs: list):
    """An element's turns on one axis resolved (LightRotationEventHandler): each event's stretch starts
    at an angle (read whole: a turn's end is the next stretch's start, so a spin runs on past 360 rather
    than wrapping) and turns by so much over it along the next event's easing (0: it holds). The angle
    is 0 before the first event, which comes at once; the next event's way picks the turn: the short way
    (0; a turn of exactly half goes forward), clockwise (1), counter-clockwise (2), each with its loops
    as whole turns more (another way: to 0); an extend ("hold") keeps the angle before it (its own easing
    and loops can still spin it), its own when it is the first."""
    import numpy as np
    k = len(evs)
    te = np.array([float(e[0]) for e in evs])
    ang = np.zeros(k)
    for i, e in enumerate(evs):
        ang[i] = ang[i - 1] if i and e[1] == "hold" else float(e[3])
    start, span = np.zeros(k), np.zeros(k)
    ease: list = [None] * k
    cur = 0.0
    for i in range(k):
        if i and _moves_into(evs[i]):
            cur = start[i - 1] + span[i - 1]
        cur += _delta_angle(cur, ang[i])                    # (at once; after a turn, 0 unless it went another way)
        start[i] = cur
        if i + 1 < k and _moves_into(evs[i + 1]):
            e1 = evs[i + 1]
            frm, to = ang[i] % 360.0, ang[i + 1] % 360.0
            d = _delta_angle(frm, to)
            loops, way = (int(e1[5]), int(e1[6])) if len(e1) > 6 else (0, 0)
            if way == 0:
                end = frm + d + (1 if d >= 0 else -1) * loops * 360.0
            elif way == 1:
                end = frm + (d if d >= 0 else d + 360.0) + loops * 360.0
            elif way == 2:
                end = frm + (d if d <= 0 else d - 360.0) - loops * 360.0
            else:
                end = 0.0
            span[i], ease[i] = end - frm, e1[4]
    return te, start, span, ease


def _turn_states(evs: list, at):
    """An element's turn on one axis at the times `at` (a sorted numpy array), in degrees read whole
    (_turn_table); an easing that swings past its end turns past it (not clamped)."""
    import numpy as np
    te, start, span, ease = _turn_table(evs)
    k = len(te)
    idx = np.searchsorted(te, at, side="right") - 1
    ci = np.clip(idx, 0, k - 1)
    out = np.where(idx >= 0, start[ci], 0.0)
    mv = (idx >= 0) & (ci + 1 < k)
    mv[mv] = np.array([ease[i] is not None for i in ci[mv]], dtype=bool)
    if mv.any():
        a = ci[mv]
        u = np.clip((at[mv] - te[a]) / np.maximum(te[a + 1] - te[a], 1e-9), 0, 1)
        eases = [ease[i] for i in a]
        for e in set(eases):
            sel = np.array([x == e for x in eases])
            u[sel] = _ease(u[sel], e)
        out[mv] = start[a] + span[a] * u
    return out


def _sample_times(evs: list, end: float = 1e9):
    """The times to read a role's elements at (a sorted numpy array), so that straight lines between
    neighbours follow the show: every event, 2 ms before each change made at once (an event with no
    easing, an element's first event: the line up to it is then a jump), points inside each eased move
    (_ease_steps; a linear one is its own straight line), and a strobe's blinks: 1 ms either side of each
    half cycle (a jump), or 16 points a cycle where it pulses."""
    import numpy as np
    out = set()
    for v in evs:
        prev = None
        for i, e in enumerate(v):
            t = float(e[0])                         # (its own time, not rounded: a time rounded down reads the
            out.add(t)                              # state before the event)
            if i == 0 or not _moves_into(e):
                out.add(t - 0.002)
            elif prev is not None and t - prev > 0.02:
                steps = _ease_steps(e[4])
                out.update(prev + (t - prev) * q / steps for q in range(1, steps))
            prev = t
        if v and len(v[0]) >= 10:                   # (colour events: their strobes)
            for t0, _i, length, hz0, hz1, _s0, _s1, pulse, stop in _strobes(_colour_table(v), end):
                total = _strobe_phase(stop - t0, length, hz0, hz1)
                per = 16 if pulse else 2
                marks = np.arange(1, int(min(total * per, STROBE_MAX_MARKS)) + 1) / per
                a_ = (hz1 - hz0) / (2 * length)
                xs = marks / hz0 if abs(a_) < 1e-12 else (-hz0 + np.sqrt(np.maximum(hz0 * hz0 + 4 * a_ * marks, 0.0))) / (2 * a_)
                for x in xs:
                    if pulse:
                        out.add(t0 + float(x))
                    else:
                        out.update((t0 + float(x) - 0.001, t0 + float(x) + 0.001))
    return np.array(sorted(out))


def _simplify(ts, vals, tol: float) -> list:
    """Few points that keep the page's reading of a series within tol: a point is a step (the value
    from its time on) or, marked 1, the end of a straight line from the point before. `vals`: rows of
    values (brightness and colour shares, or a turn) at the sorted times `ts`, read so that the show
    runs straight from each to the next (_sample_times): a step holds only where the values stay and
    then change within JUMP_S."""
    import numpy as np
    n = len(ts)
    if not n:
        return []
    keep = [(0, 0)]
    a = 0
    while a < n - 1:
        best, best_tr = a + 1, 1
        j = a + 1
        while j < n and j - a <= 400:
            mid = slice(a + 1, j)
            flat = j == a + 1 or bool(np.all(np.abs(vals[mid] - vals[a]) <= tol))
            step_ok = flat and (ts[j] - ts[j - 1] <= JUMP_S or bool(np.all(np.abs(vals[j] - vals[j - 1]) <= tol)))
            if j > a + 1:
                u = ((ts[mid] - ts[a]) / max(ts[j] - ts[a], 1e-9))[:, None]
                line_ok = bool(np.all(np.abs(vals[mid] - (vals[a] + (vals[j] - vals[a]) * u)) <= tol))
            else:
                line_ok = True
            if not (step_ok or line_ok):
                break
            best, best_tr = j, 0 if step_ok else 1
            j += 1
        keep.append((best, best_tr))
        a = best
    return keep


def _dark_shares(at, bright, share, tol: float):
    """A role's colour where it is dark (no light: no colour of its own) taken from its lit neighbours,
    so a light that fades out or in keeps its colour: a dark point after a lit one has that one's colour
    (the fade out reaches it), and the next lit colour from there (the fade in leaves it; the dark point
    twice, at the same time, when the two differ). Returns the times and rows [brightness, primary
    share, secondary share]."""
    import numpy as np
    n = len(at)
    dark = bright <= 1e-6
    if not dark.any() or dark.all():
        return at, np.column_stack([bright, share[:, 0], share[:, 1]])
    idx = np.arange(n)
    prev_lit = np.maximum.accumulate(np.where(~dark, idx, -1))
    next_lit = np.minimum.accumulate(np.where(~dark, idx, n)[::-1])[::-1]
    ts, rows = [], []
    for i in range(n):
        if not dark[i]:
            ts.append(at[i])
            rows.append((bright[i], share[i, 0], share[i, 1]))
            continue
        before = share[prev_lit[i]] if prev_lit[i] >= 0 else share[next_lit[i]]
        after = share[next_lit[i]] if next_lit[i] < n else before
        first = i == 0 or not dark[i - 1]
        if first:
            ts.append(at[i])
            rows.append((0.0, before[0], before[1]))
        if not first or np.any(np.abs(after - before) > tol):
            ts.append(at[i])
            rows.append((0.0, after[0], after[1]))
    return np.array(ts), np.array(rows)


def _show_end(song, cues_end: float) -> float:
    """Where a level's show can end: the song's end as the page plays it (sabers.song_duration), or a
    little past its last light event when that is not known."""
    try:
        import sabers as SB
        return max(float(SB.song_duration(song)), cues_end + 1.0)
    except Exception:                           # (a song with no levels or audio here: the show's own end)
        return cues_end + 30.0


def _fit(at, vals, tol: float) -> list:
    """_simplify's points for a role, at most MAX_GROUP_POINTS: a show with more (long fast strobes) is
    read more coarsely rather than cut short."""
    pts = _simplify(at, vals, tol)
    for _ in range(6):
        if len(pts) <= MAX_GROUP_POINTS:
            break
        tol *= 2
        pts = _simplify(at, vals, tol)
    return pts[:MAX_GROUP_POINTS]


def group_lights(song, lvl, env: str) -> tuple[dict, dict]:
    """The light groups' show for the scene: per role, [seconds, brightness, primary share, secondary
    share, 1 when the light moves there from the point before]; and per role the turn of its turning
    groups on the axis most of their turns use, [seconds, degrees, 1 when it turns there]. A role's
    brightness: half the mean over all its elements (those the show never reaches dark) and half the
    brightest (one lit laser of sixteen still shows, dimly), only over groups the show lights. Its turn:
    the mean of its turning elements, each read within half a turn of the first (a spread's whole
    turns look the same)."""
    import numpy as np
    cues = _group_cues(song, lvl)
    if not cues:
        return {}, {}
    rec_ = environment_lights(env)
    rec = rec_ or {}
    groups = {int(g["id"]): g for g in rec.get("groups", [])}
    col_ev, rot_ev = _element_events(song, lvl, cues, groups, known=rec_ is not None)
    last = max((float(e[0]) for d_ in (col_ev, rot_ev) for els in d_.values() for v in els.values() for e in v),
               default=0.0)
    end = _show_end(song, last)
    out_l: dict = {}
    out_t: dict = {}
    by_role: dict = {}
    size: dict = {}                                     # role -> its elements the preview reads (GROUP_REPS a group)
    for g, els in col_ev.items():
        name = groups.get(g, {}).get("name", "")
        lit = {e: v for e, v in els.items() if v}
        if lit:
            role = light_role(name, env) if name else 1
            by_role.setdefault(role, []).append(lit)
            n_ = max(1, int(groups.get(g, {}).get("elements", 8) or 8))
            size[role] = size.get(role, 0) + min(n_, GROUP_REPS)

    def role_light(evs, at, count=None):
        tot = np.zeros(len(at))
        top = np.zeros(len(at))
        cw = np.zeros((len(at), 3))
        for v in evs:
            br, cv = _colour_states(v, at, end)
            br = np.clip(br, 0, None)
            tot += br
            top = np.maximum(top, br)
            cw += cv * br[:, None]
        n_ = max(count or len(evs), len(evs))
        b = 0.5 * tot / n_ + 0.5 * top
        share = cw / np.maximum(cw.sum(axis=1, keepdims=True), 1e-9)
        return np.column_stack([b, share * b[:, None]])     # (brightness, each colour's share of it)

    def light_mid(v0, v1):
        # (what the page draws halfway between two points: the brightness and the colour shares each on
        # a straight line, a dark end taking the other end's colour; two colours fading at different
        # speeds bend the mix even where each colour's light runs straight)
        b0, b1 = v0[:, :1], v1[:, :1]
        s0 = v0[:, 1:] / np.maximum(b0, 1e-9)
        s1 = v1[:, 1:] / np.maximum(b1, 1e-9)
        s0, s1 = np.where(b0 > 1e-9, s0, s1), np.where(b1 > 1e-9, s1, s0)
        b = (b0 + b1) / 2
        return np.column_stack([b[:, 0], (s0 + s1) / 2 * b])

    def role_turn(evs, at):
        ref = _turn_states(evs[0], at)
        return ((ref + sum(((_turn_states(v, at) - ref + 180.0) % 360.0) - 180.0 for v in evs[1:])
                 / len(evs)))[:, None] if len(evs) > 1 else ref[:, None]

    def refined(evs, read, tol, mid_of=None):
        # (the brightest of several elements, turns added up and a mix of colours bend between the
        # events: read halfway where the page's straight line would stray, a few times over)
        at = _sample_times(evs, end)
        val = read(evs, at)
        for _ in range(5):
            wide = np.nonzero(np.diff(at) > 0.01)[0]
            if not len(wide):
                break
            mid = (at[wide] + at[wide + 1]) / 2
            got = read(evs, mid)
            pred = mid_of(val[wide], val[wide + 1]) if mid_of else (val[wide] + val[wide + 1]) / 2
            bad = np.nonzero(np.abs(got - pred).max(axis=1) > tol / 2)[0]
            if not len(bad):
                break
            at = np.concatenate([at, mid[bad]])
            val = np.concatenate([val, got[bad]])
            order = np.argsort(at, kind="stable")
            at, val = at[order], val[order]
        return at, val

    for role, lst in by_role.items():
        evs = [v for els in lst for v in els.values()]
        at, val = refined(evs, lambda e_, t_, n_=size.get(role): role_light(e_, t_, n_), GROUP_TOL, light_mid)
        bright = val[:, 0]
        share = val[:, 1:] / np.maximum(val[:, 1:].sum(axis=1, keepdims=True), 1e-9)
        at, vals = _dark_shares(at, bright, share, GROUP_TOL)
        pts = _fit(at, vals, GROUP_TOL)
        out_l[str(role)] = [[round(float(at[i]), 4), round(float(vals[i, 0]), 3), round(float(vals[i, 1]), 3),
                             round(float(vals[i, 2]), 3), tr] for i, tr in pts]
    turn_role: dict = {}
    for g, els in rot_ev.items():
        name = groups.get(g, {}).get("name", "")
        for (el, axis), v in els.items():
            if v:
                turn_role.setdefault(light_role(name, env) if name else 1, {}).setdefault(axis, []).append(v)
    for role, by_axis in turn_role.items():
        # (the page turns a role one way: the axis most of its turns use)
        axis = max(sorted(by_axis), key=lambda a_: sum(len(v) for v in by_axis[a_]))
        at, val = refined(by_axis[axis], role_turn, TURN_TOL)
        deg = val[:, 0]
        pts = _fit(at, val, TURN_TOL)
        out_t[str(role)] = [[round(float(at[i]), 4), round(float(deg[i]), 1), tr] for i, tr in pts]
    return out_l, out_t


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
        out = {id(lv): timing_findings(song, lv, music, grid, lv.generated and id(lv) not in ht) for lv in levels if lv.notes}
        # (the easiest Standard level built from the audio: where its blocks sit on the music's beat, as check.py
        # judges it; until 1.9.1 not marked)
        first = next((lv for lv in sorted(levels, key=lambda lv: DIFFS.index(lv.difficulty) if lv.difficulty in DIFFS else 99)
                      if lv.characteristic == "Standard" and lv.generated and id(lv) not in ht and lv.notes), None)
        if first is not None:
            out[id(first)]["off_place"] = TM.off_place(TM.cut_times(first.notes), grid)
        return out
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


def tempo_map(song, lvl) -> list[list]:
    """The level's tempo map as the page converts seconds and beats with it: [seconds, beat, BPM] where
    each tempo takes over (the first one also before its beat), the same line as Song.beat_to_sec with
    the level's tempo changes, or the song's v4 / BPMInfo.dat tempo regions; [[0, 0, BPM]] for one
    tempo. (Until 1.9.1 the page counted beats at Info.dat's one BPM: with a tempo change its beat
    numbers, `beat=`, seekBeat and problems() were off, and so were the bars of its lights and loop.)"""
    ch = lvl.bpm_changes
    regions = getattr(song, "regions", None) or []
    out = []
    if not ch and regions:
        rate = lambda r: 60.0 * (r[3] - r[2]) / (r[1] - r[0])  # noqa: E731   (each region's BPM)
        at = lambda r, b: r[0] + (b - r[2]) * (r[1] - r[0]) / (r[3] - r[2])  # noqa: E731
        # (a beat is timed by the first region it is before the end of, past the last by the last region)
        cur, end = regions[0], regions[0][3]
        out.append([cur[0], cur[2], rate(cur)])
        for r in regions[1:]:
            if r[3] > end:
                cur = r
                out.append([at(r, end), end, rate(r)])
                end = r[3]
        if regions[-1] is not cur:
            out.append([at(regions[-1], end), end, rate(regions[-1])])
    else:
        sec, last_b, last_bpm = 0.0, 0.0, song.bpm
        out.append([0.0, 0.0, song.bpm])
        for cb, cbpm in (ch or []):
            if cbpm <= 0 or cb < last_b:
                break                        # (no such tempo, or changes out of order: load_song sorts them)
            sec += (cb - last_b) * 60.0 / last_bpm
            last_b, last_bpm = cb, cbpm
            if [sec, cb, cbpm] != out[-1]:
                out.append([sec, cb, cbpm])
    return [[round(t, 6), round(b, 6), round(m, 6)] for t, b, m in out]


def njs_events_s(song, lvl) -> list:
    """A v4.1 level's NJS events with their times in seconds: [t, p, e, d] (njs_events.py)."""
    if not lvl.raw or not str(lvl.version).startswith("4"):
        return []
    import njs_events as NE
    return [[round(song.beat_to_sec(b, lvl.bpm_changes), 4), p, e, d] for b, p, e, d in NE.read(lvl.raw)]


def audio_length(song) -> float | None:
    """The song's audio length in seconds, as check.py takes it for objects after the audio ends: None
    without the audio file (or the libraries), or with a v2 song time offset."""
    p = song_audio(song)
    if p is None or song.song_offset:
        return None
    try:
        import soundfile as sf
        return float(sf.info(str(p)).duration)
    except Exception:  # noqa: BLE001  (an unreadable file: check.py says so)
        return None


def _lights_of(song, lvl) -> dict:
    """The level's basic light events as the page gets them (thin_lights), and how many it has when they
    were thinned (for the report: build_page takes it out)."""
    ev = light_events(song, lvl, cap=None)
    lights = thin_lights(ev)
    return {"lights": lights, **({"lightsAll": len(ev)} if len(lights) < len(ev) else {})}


def level_data(song, lvl, timing: dict | None = None, blades=None, duration: float | None = None) -> dict:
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
        "tempo": tempo_map(song, lvl),       # [s, beat, BPM] where each tempo starts: the page's beats
        "notes": [[round(n.t, 4), n.x, n.y, n.c, n.d, n.a] for n in lvl.notes],
        "bombs": [[round(o.t, 4), o.x, o.y] for o in lvl.bombs],
        "walls": [[round(w.t, 4), round(w.t_end, 4), w.x, w.y, w.w, w.h] for w in lvl.walls if w.d > 0 and w.w and w.h],
        "arcs": arcs,
        "chains": chains,
        "problems": find_problems(lvl, timing, blades, song.bpm, song=song, duration=duration),
        "rated": rated,
        "move": move,
        "colors": level_colors(song, lvl),
        "environment": environment_of(song, lvl),
        **_lights_of(song, lvl),
        "groupLit": group_lit(song, lvl, environment_of(song, lvl)),
        "show": show_key(song, lvl),
    }


def show_key(song, lvl) -> str:
    """Which of the song's lightshows a level plays: a v4 level its lightshow file (shared by levels) in
    its environment (the same file lights another environment's groups otherwise), an older one its own
    events."""
    if lvl.raw and _version_of(lvl.raw).startswith("4"):
        name = _info_entry(song, lvl).get("lightshowDataFilename")
        if name:
            return "file:" + str(name) + "@" + str(environment_of(song, lvl))
    return "level:" + f"{lvl.characteristic}-{lvl.difficulty}"


def show_data(song, lvl) -> dict:
    """A lightshow as the scene plays it: its basic events in the page's slots ([seconds, slot,
    value, brightness]: light_layout), each light slot's role, colour boost switches, and the light
    groups' show per role (group_lights)."""
    env = environment_of(song, lvl)
    slots, roles = light_layout(env)
    basic, boost = _basic_and_boost(song, lvl)
    ev = [[t, slots[ty], v, round(f, 3)] for t, ty, v, f in basic if ty in slots and slots[ty] != 5]
    boost += [[t, 1 if v == 1 else 0] for t, ty, v, _ in basic if slots.get(ty) == 5 and ty != 5]
    boost.sort(key=lambda e: e[0])
    try:
        grp, turns = group_lights(song, lvl, env)
    except Exception as e:                      # (a nice-to-have: say so, show the rest)
        print(f"light groups not read: {e}", file=sys.stderr)
        grp, turns = {}, {}
    out = {"ev": thin_lights(ev), "roles": {str(k): v for k, v in roles.items()}, "boost": boost,   # (until 1.9.1 cut off)
           "groups": grp, "turns": turns}
    if len(out["ev"]) < len(ev):
        out["evAll"] = len(ev)                  # (for the report: build_page takes it out)
    return out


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


def find_level(levels: list[dict], name: str | None) -> str | None:
    """The id of the level a name asks for, read as the page's findLevel reads one: case, spaces and
    signs left out, "+" as "plus"; a Standard level by its plain name first ("expert+", "Expert Plus"),
    then any level by its id or full name ("OneSaber-Expert", "One Saber Expert"). None when no level
    has that name. (Until 1.9.1 --difficulty had to be the exact id: "Expert+" opened Hard.)"""
    if not name:
        return None
    norm = lambda v: re.sub(r"[^a-z0-9]", "", str(v).lower().replace("+", "plus"))  # noqa: E731
    want = norm(name)
    hit = next((lv for lv in levels if not lv["mode"] and want in (norm(lv["id"]), norm(lv["label"]))), None) \
        or next((lv for lv in levels if want in (norm(lv["id"]), norm(f"{lv['mode']} {lv['label']}"))), None)
    return hit["id"] if hit else None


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
    length = audio_length(song)
    data = {
        "title": song.title or song.folder.name,
        "artist": song.artist,
        "folder": song.folder.name,
        # (names the song in the settings a page keeps over a reload: another song served at the
        # same address later starts afresh, on the first level and at the start)
        "song": f"{zlib.crc32(song.folder.resolve().name.encode('utf-8')):08x}",
        "bpm": song.bpm,
        "levels": [level_data(song, lv, timings.get(id(lv)), blades.get(id(lv)), length) for lv in levels],
        "live": bool(audio_url),
    }
    shows: dict = {}
    for lv in levels:                           # (each lightshow once: a v4 song's levels share theirs)
        key = show_key(song, lv)
        if key not in shows:
            shows[key] = show_data(song, lv)
    data["shows"] = shows
    # (a lightshow too busy for the page, thinned: thin_lights; the report says so)
    thinned = {f"{lv['mode']} {lv['label']}".strip(): (lv.pop("lightsAll"), len(lv["lights"]))
               for lv in data["levels"] if "lightsAll" in lv}
    thinned.update({"lightshow " + k.split(":", 1)[1].split("@")[0]: (sh.pop("evAll"), len(sh["ev"]))
                    for k, sh in shows.items() if "evAll" in sh})
    # (the game's own darkest walls: the review says when a level's walls are darker, as the game then
    # all but hides them; the page still draws them as bright as that, to be read)
    import look as LK
    data["wallFloor"] = LK.game_limits()["walls_darkest"]
    asked = find_level(data["levels"], difficulty)
    data["start"] = asked or start_level(data["levels"])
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
    # the data as script text: no "<", ">" or "&" in it at all (until 1.9.1 only "</" was escaped, and a
    # name holding "<!--<script" kept the page's own </script> from ending the script: a dead page)
    page_json = (json.dumps(data, separators=(",", ":"))
                 .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
    # every placeholder in one pass over the template: text the song brings in (its title, its data) is
    # never read again for a placeholder (until 1.9.1 the title went in first, and a title holding one
    # took the place of what was meant to fill it)
    fills = {"__TITLE__": _esc(f"{data['artist']} - {data['title']}" if data["artist"] else data["title"]),
             "__IMPORTMAP__": import_map(served=bool(audio_url)), "/*__GL__*/": gl_code(),
             "__AUDIO__": audio_b64, "/*__DATA__*/null": page_json}
    html = re.sub("|".join(re.escape(k) for k in fills), lambda m: fills[m.group(0)], html)
    report = {"levels": {(lv["mode"] + " " + lv["label"]).strip(): {"cubes": len(lv["notes"]), "rated": lv["rated"],
                                       "problems": sum(p["sev"] == "error" for p in lv["problems"]),
                                       "style_notes": sum(p["sev"] == "style" for p in lv["problems"])}
                         for lv in data["levels"]},
              "start": data["start"], "audio": data["audio"]}
    if note:
        report["note"] = note
    if thinned:
        report["lights"] = ("busy lightshows read coarser in time on the page (" +
                            ", ".join(f"{k}: {a} events thinned to {b}" for k, (a, b) in thinned.items()) + ")")
    if difficulty and not asked:
        report["difficulty"] = (f"no level {difficulty!r} in this song (its levels: "
                                f"{', '.join(lv['id'] for lv in data['levels'])}): it opens on {data['start']}")
    return html, report


AUDIO_SUFFIXES = {".egg", ".ogg", ".wav", ".mp3", ".flac", ".m4a"}


def song_path(song, name, suffixes=None) -> Path | None:
    """A file the song's Info.dat names, only when it is in the song's own folder (or a folder in it)
    and, with `suffixes`, of one of those types; None otherwise, as if it were missing. (Until 1.9.1 the
    name was joined to the folder as it was: "../" or an absolute path reached any file on the
    computer, packed into the page and served by --serve.)"""
    if not name or not isinstance(name, str):
        return None
    try:
        root = Path(song.folder).resolve()
        p = (Path(song.folder) / name).resolve()
        if root not in p.parents or not p.is_file():
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    return p if suffixes is None or p.suffix.lower() in suffixes else None


def song_audio(song) -> Path | None:
    """The song's audio file (named in Info.dat), if it is there, in the song's folder, and is audio."""
    return song_path(song, getattr(song, "song_file", None), AUDIO_SUFFIXES)


COVER_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}
MAX_COVER_MB = 2


def song_cover(song) -> Path | None:
    """The song's cover image (named in Info.dat), if it is there, in the song's folder, and is an image."""
    name = song.info.get("_coverImageFilename") or song.info.get("coverImageFilename")
    return song_path(song, name, COVER_TYPES)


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
