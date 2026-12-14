"""Fix arcs that end in the air (no block of their colour where they end), in any level; with
--follow-voice also give a level made from the audio the arcs over the singing a new build gives.

Usage:
    python fix_arcs.py <song folder> [<song folder> ...] [--levels Normal,Hard] [--follow-voice] [--strict] [--dry-run] [--undo [--force]]

--follow-voice (levels this plugin made from the audio, v3 and v4 files, with the song's voice separated
already and its timed lyrics in .bsmapper/lyrics.lrc): every held note, hook word and sung line
ending audit.py lists with no arc gets one, as the song builder makes them (voice_arcs.py: one saber
follows the voice, its blocks there taken out, a landing block where the singing stops; the other keeps
the beat), and a hook word's arc that lands before the word stops is made again to where it stops.
A level is changed only if the audit's items drop, the preview's marks, arcs whose two blocks swing
the same way and blocks out of time do not grow, and the song's ladder stays in order. Each item it
leaves as it was is printed, one line each, with each hand's reason (its nearest block too early or
too late for the singing, no sound to land on, no landing cut that turns far enough and swings the
other way, how many landings a preview mark or the audit refused).

An arc that ends with no block reads as broken. (One that runs on into another arc of its colour,
a ribbon of arcs, is fine: the ribbon's last arc needs the block.) For each one, whichever suits:
  1. snap  - a block of its colour sits right there, a hair off (rounding): the arc ends on it (on one at
             another spot only where the way to it is clear).
  2. land  - the hand's next block comes within a beat (0.6 s) after the end and the way to it is
             clear: the arc runs on to it (mappers often let an arc trail off just past the beat).
  3. add   - nothing there, but a block fits: on the map's beat grid (1/4 beat), that hand with no other
             block within a quarter second, the spot free (no block on it or in its swing, no wall),
             the hand's flow still alternating (the block before it and after it swing the other
             way): a block of its colour at the arc's end, cut the way the arc arrives.
  4. drop  - else the arc goes (an arc to nowhere is worse than none).
In a level this plugin made (*.generated.dat), and with --strict in every level, an arc with a block in
its way (on its curve, or a block crowding where it lands, as check.py and the preview judge it) also
goes ("crowd"); its blocks stay.
Works on v3 and v4 level files. Each changed file is first copied to
<song>/.bsmapper/<file>.before-fix_arcs; --undo puts it back, never over a change made after it (by
another tool, or by hand in an editor: until 1.9.1 a hand edit was put back over without a word),
unless --force, which loses that change.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import restore  # noqa: E402
from bsmap import Note, _row, entry_cells, load_song, swing_parity, v3_to_v4, v4_to_v3, wall_covers  # noqa: E402

SUFFIX = ".before-fix_arcs"
SNAP_B = 0.05        # beats: a block this close to the arc's end is its end
LAND_B = 1.0         # beats (and LAND_S seconds): the hand's next block this soon after the end: the arc runs on to it
LAND_S = 0.6
ADD_GAP_S = 0.25     # an added block needs its hand free this long either side
GRID = 4             # an added block sits on 1/GRID beat


def _arcs(raw: dict, v4: bool) -> list[dict]:
    """The arcs as {"c", "tb", "tx", "ty", "tc", "src"} (src: the arc's own JSON object)."""
    out = []
    if v4:
        nd = raw.get("colorNotesData", [])
        for s in raw.get("arcs", []):
            t = _row(nd, s.get("ti", 0))
            h = _row(nd, s.get("hi", 0))
            # (an arc has its first block's colour; its end shape may name another one)
            out.append({"c": h.get("c", 0), "tb": float(s.get("tb", 0)), "tx": t.get("x", 0), "ty": t.get("y", 0),
                        "tc": t.get("d", 0), "src": s})
    else:
        for s in raw.get("sliders", []):
            out.append({"c": s.get("c", 0), "tb": float(s.get("tb", 0)), "tx": s.get("tx", 0), "ty": s.get("ty", 0),
                        "tc": s.get("tc", 0), "src": s})
    return out


def _sec_of(song, lvl):
    """beat -> seconds on the level's own clock (its tempo changes, the song's tempo regions), as its blocks'
    times are; for a stand-in song with only a BPM, that BPM. (Until 1.9.1 always the song's one BPM: in a
    song whose tempo changes, an arc's end was judged at another moment than its own.)"""
    to_sec = getattr(song, "beat_to_sec", None)
    if to_sec is None:
        return lambda b: b * 60.0 / song.bpm
    return lambda b: to_sec(b, lvl.bpm_changes)


def plan(lvl, song) -> list[tuple]:
    """[(arc, action, detail)] for every arc of the level that ends with no block of its colour."""
    raw, v4 = lvl.raw, lvl.version.startswith("4")
    notes = lvl.notes
    sec = _sec_of(song, lvl)
    out = []
    arcs = _arcs(raw, v4)
    heads = [(a_["c"], float(a_["src"].get("hb", a_["src"].get("b", 0)))) for a_ in arcs]
    for arc in arcs:
        c, tb = arc["c"], arc["tb"]
        same = [n for n in notes if n.c == c]
        if any(abs(n.b - tb) < 2e-3 for n in same):
            continue
        if any(hc == c and abs(hb - tb) < 2e-3 for hc, hb in heads):
            continue                                        # (it runs on into the next arc: one ribbon)
        near = min(same, key=lambda n: abs(n.b - tb), default=None)
        # (a block on another spot moves the arc's end there: only with its way there clear, as "land" asks;
        # until 1.9.1 the arc's end went to any block a hair off, its curve unchecked)
        if near is not None and abs(near.b - tb) < SNAP_B \
                and ((near.x, near.y) == (arc["tx"], arc["ty"]) or _clear(arc, near, lvl, sec)):
            out.append((arc, "snap", near))
            continue
        t_end = sec(tb)
        nxt = min((n for n in same if 0 < n.b - tb <= LAND_B and n.t - t_end <= LAND_S), key=lambda n: n.b, default=None)
        if nxt is not None and nxt.d != 8 and _clear(arc, nxt, lvl, sec):
            out.append((arc, "land", nxt))
            continue
        out.append((arc, "add" if _fits(arc, lvl, sec) else "drop", None))
    if lvl.strict:
        # (a level held to the plugin's own rules promises no marks: an arc with a block in its way, on its
        # curve or crowding where it lands, goes; its blocks stay. Judged as check.py judges it)
        from elements import blocked_arcs
        done = {id(a_["src"]) for a_, _, _ in out}
        for i, _, _ in blocked_arcs(notes, raw):
            if i < len(arcs) and id(arcs[i]["src"]) not in done:
                out.append((arcs[i], "crowd", None))
    return out


def _clear(arc, tail, lvl, sec) -> bool:
    """Is the way from the arc's first block to `tail` clear (nothing on the curve, nothing where it lands)?
    sec(b): the seconds of beat b on the level's clock."""
    import elements as E
    s = arc["src"]
    hb = float(s.get("hb", s.get("b", 0)))
    head = E.cube_at(lvl.notes, hb, arc["c"], spot=E.arc_spots(s, (lvl.raw or {}).get("colorNotesData"))[0])
    if head is None:
        # (an arc of a ribbon starts in the air: its own start shape)
        if "hi" in s or lvl.version.startswith("4"):
            nd = lvl.raw.get("colorNotesData", [])
            h = _row(nd, s.get("hi", 0))
            hx, hy, hd = h.get("x", 0), h.get("y", 0), h.get("d", 0)
        else:
            hx, hy, hd = s.get("x", 0), s.get("y", 0), s.get("d", 0)
        head = Note(hb, hx, hy, arc["c"], hd, 0, sec(hb))
    if any(n.c == arc["c"] and head.b < n.b < tail.b for n in lvl.notes):
        return False
    return E.arc_path_clear(head, tail, lvl.notes)


def _fits(arc, lvl, sec) -> bool:
    """Does a block of the arc's colour fit where it ends ("add")? sec(b): the seconds of beat b on the level's clock."""
    c, tb, x, y, d = arc["c"], arc["tb"], arc["tx"], arc["ty"], arc["tc"]
    # (on the map's own grid: a map may sit a little off whole beats, its blocks all shifted alike)
    import numpy as np
    # (the grid there: a passage can sit off it too, its blocks shifted alike)
    local = [n for n in lvl.notes if abs(n.b - tb) <= 8] or lvl.notes
    offs = np.array([n.b * GRID - round(n.b * GRID) for n in local]) if local else np.zeros(1)
    phase = float(np.median(offs))
    g = tb * GRID - phase
    if abs(g - round(g)) > 0.03 or not (0 <= x <= 3 and 0 <= y <= 2):
        return False
    t = sec(tb)
    near = [n for n in lvl.notes if abs(n.t - t) <= ADD_GAP_S]
    if any(n.c == c for n in near):
        return False                                        # (the hand is busy right there)
    if any((n.x, n.y) == (x, y) for n in lvl.notes if abs(n.t - t) <= 0.5):
        return False                                        # (a block on that spot around then)
    if any((n.x, n.y) in entry_cells(x, y, d) for n in near) or any((x, y) in entry_cells(n.x, n.y, n.d) for n in near):
        return False                                        # (in its swing, or it in another's)
    if any(n.c != c and abs(n.t - t) <= 0.2 and ((c == 0 and x >= n.x) or (c == 1 and x <= n.x)) for n in lvl.notes):
        return False                                        # (crossing the other hand)
    if any(w.t <= t <= w.t_end and wall_covers(w, x, y) for w in lvl.walls):
        return False
    par = swing_parity(c, d)
    if par:
        hand = sorted((n for n in lvl.notes if n.c == c and n.d != 8), key=lambda n: n.t)
        before = [n for n in hand if n.t < t]
        after = [n for n in hand if n.t > t]
        if before and t - before[-1].t < 1.0 and swing_parity(c, before[-1].d) == par:
            return False
        if after and after[0].t - t < 1.0 and swing_parity(c, after[0].d) == par:
            return False
    return True


def apply(lvl, steps) -> dict:
    """The level JSON with the steps done."""
    raw = copy.deepcopy(lvl.raw)
    v4 = lvl.version.startswith("4")
    key = "arcs" if v4 else "sliders"
    arcs = raw.get(key, [])
    by_id = {id(s): i for i, s in enumerate(lvl.raw.get(key, []))}
    drop = set()
    for arc, action, n in steps:
        s = arcs[by_id[id(arc["src"])]]
        if action in ("snap", "land"):
            s["tb"] = round(n.b, 4)
            if v4:
                nd = raw["colorNotesData"]
                want = {"x": n.x, "y": n.y, "c": n.c, "d": n.d, "a": n.a}
                ti = next((i for i, o in enumerate(nd) if all(o.get(k, 0) == v for k, v in want.items())), None)
                if ti is None:
                    nd.append(want)
                    ti = len(nd) - 1
                s["ti"] = ti
            else:
                s["tx"], s["ty"], s["tc"] = n.x, n.y, n.d
        elif action == "add":
            if v4:
                nd = raw.setdefault("colorNotesData", [])
                want = {"x": arc["tx"], "y": arc["ty"], "c": arc["c"], "d": arc["tc"], "a": 0}
                ti = next((i for i, o in enumerate(nd) if all(o.get(k, 0) == v for k, v in want.items())), None)
                if ti is None:
                    nd.append(want)
                    ti = len(nd) - 1
                s["ti"] = ti                                # (the end shape in the arc's own colour)
                raw.setdefault("colorNotes", []).append({"b": arc["tb"], "r": 0, "i": ti})
                raw["colorNotes"].sort(key=lambda o: o.get("b", 0))
            else:
                raw.setdefault("colorNotes", []).append({"b": arc["tb"], "x": arc["tx"], "y": arc["ty"], "c": arc["c"],
                                                         "d": arc["tc"], "a": 0})
                raw["colorNotes"].sort(key=lambda o: o.get("b", 0))
        else:
            drop.add(by_id[id(arc["src"])])
    raw[key] = [s for i, s in enumerate(arcs) if i not in drop]
    return raw


def _reparse(song, lvl, data: dict):
    """The level again from changed JSON (its blocks, bombs and walls re-read, times filled in)."""
    from bsmap import Level, parse_beatmap
    ver, notes, bombs, walls, arcs, chains, _ = parse_beatmap(data)
    lv = Level(lvl.difficulty, lvl.characteristic, lvl.filename, ver, lvl.njs, lvl.offset, notes, bombs, walls,
               arcs, chains, data, lvl.bpm_changes)
    song.timeline(lv)
    return lv


ARC_KEYS = ("b", "c", "x", "y", "d", "mu", "tb", "tx", "ty", "tc", "tmu", "m")


def _beat_of(song, lvl):
    """beat at time t on the level's own timeline (tempo changes included)."""
    def f(t: float) -> float:
        lo, hi = -1.0, max(1.0, t * 8.0)
        while song.beat_to_sec(hi, lvl.bpm_changes) < t:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            if song.beat_to_sec(mid, lvl.bpm_changes) < t:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    return f


def follow_voice(song, lvl, ctx, music, grid) -> tuple[dict | None, dict]:
    """The level with arcs over the singing it leaves without one (voice_arcs.py), and hook-word
    arcs that land before the word stops made again; (new JSON or None, stats). stats["missed"]:
    the audit's items left as they were, each with each hand's reason (voice_arcs.try_span)."""
    import voice_arcs as VA
    from bsmap import Level
    raw = copy.deepcopy(lvl.raw)
    arcs = [{k: s.get(k, 1 if k in ("mu", "tmu") else 0) for k in ARC_KEYS} for s in raw.get("sliders", [])]
    chains = [dict(s) for s in raw.get("burstSliders", [])]
    # (copies of the blocks: voice_arcs turns a first block, steps the other hand's blocks aside and takes
    # blocks out in place; until 1.9.1 the caller's level kept the turned and stepped blocks of the spans it
    # kept, and its checks before and after compared against that mix)
    lv = Level(lvl.difficulty, lvl.characteristic, lvl.filename, lvl.version, lvl.njs, lvl.offset, copy.deepcopy(lvl.notes),
               copy.deepcopy(lvl.bombs), copy.deepcopy(lvl.walls), lvl.arcs, lvl.chains, raw, lvl.bpm_changes)
    beat_of = _beat_of(song, lvl)
    sec_of = lambda b: song.beat_to_sec(b, lvl.bpm_changes)  # noqa: E731
    before = VA.level_audit(ctx, lv, arcs, sec_of)
    voice_on = [float(u) for u in ctx.voice.a.onsets]
    refit = 0
    # (off-time blocks judged on check.py's beat, the audit's spb, as voice_arcs.complete judges them: until
    # 1.9.1 a refit hook arc was judged on the tempo at beat 0, another beat on a level with a tempo map)
    spb = getattr(ctx, "spb", None)
    off = VA.off_count(lv, arcs, music, grid, sec_of, spb)
    missed: list = []
    for it in before.get("arcs that do not fit the voice", []):
        if it.get("kind") != "hook" or it.get("end") is None:
            continue
        old = next((s for s in arcs if s["c"] == it["c"] and abs(sec_of(s["b"]) - it["t0"]) < 0.01), None)
        if old is None:
            continue
        arcs.remove(old)
        why: list = []
        e = VA.try_span(lv, arcs, chains, "hook", it["t0"], it["end"], music, grid, beat_of, voice_on, why=why)
        if e is not None and VA.no_worse(VA.off_count(lv, arcs, music, grid, sec_of, spb), off):
            refit += 1
            continue
        if e is not None:                                  # (it left a block out of time: as it was)
            VA.undo(lv, arcs, e)
            why.append("the new arc would leave a block out of time")
        arcs.append(old)
        arcs.sort(key=lambda s: s["b"])
        missed.append({"kind": "refit", "t0": it["t0"], "t1": it["end"], "why": why})
    kept = VA.complete(lv, arcs, chains, ctx, music, grid, beat_of, sec_of, missed)
    after = VA.level_audit(ctx, lv, arcs, sec_of)
    still = set(VA.missing(after))                         # (a stretch a later arc covered is no miss)
    missed = [m for m in missed if m["kind"] == "refit" or (m["kind"], m["t0"], m["t1"]) in still]
    stats = {"audit_before": VA.count(before), "audit_after": VA.count(after), "arcs_added": len(kept),
             "hook_arcs_refit": refit, "cubes_removed": sum(e["removed"] for e in kept),
             "first_cubes_added": sum(1 for e in kept if e.get("head_fix") == "added"),
             "dots_turned": sum(1 for e in kept if e.get("head_fix") == "turned"), "missed": missed}
    if not kept and not refit:
        return None, stats
    # the file: the blocks as they are now, the arcs normalised
    raw["colorNotes"] = cube_entries(raw.get("colorNotes", []), lv.notes)
    raw["sliders"] = sorted(arcs, key=lambda s: s["b"])
    return raw, stats


def miss_line(m: dict) -> str:
    """One audit item --follow-voice left as it was, and why, in words."""
    from voice_arcs import _clock
    what = {"held": "the held note", "hook": "the hook word", "ending": "the sung line ending"}
    reason = "; ".join(sorted(m["why"], key=lambda w: not w.startswith("left"))) or "no reason found"
    if m["kind"] == "refit":
        return (f"the hook word's arc from {_clock(m['t0'])} still lands before the word stops ({_clock(m['t1'])}), "
                f"no new one fits: {reason}")
    return f"no arc over {what.get(m['kind'], m['kind'])} at {_clock(m['t0'])}-{_clock(m['t1'])}: {reason}"


def cube_entries(entries: list[dict], notes: list) -> list[dict]:
    """A v3 level's blocks as file entries, in beat order: a block that was in the file keeps its own
    entry (with all it carries), a new one gets a plain one. An entry is a block's own only with its
    cut too: a landing block can take the spot of a block taken out for it, on the same beat, with
    another cut (written with the old entry, the arc's two blocks would swing the same way). Of two entries
    alike (a block drawn twice) each block takes its own, in file order (until 1.9.1 both took the last)."""
    key = lambda b, c, x, y, d: (round(float(b), 3), int(c), int(x), int(y), int(d))  # noqa: E731
    free: dict = {}
    for o in entries:
        free.setdefault(key(o.get("b", 0), o.get("c", 0), o.get("x", 0), o.get("y", 0), o.get("d", 0)), []).append(o)
    out = []
    for n in sorted(notes, key=lambda n: n.b):
        q = free.get(key(n.b, n.c, n.x, n.y, n.d))
        out.append(q.pop(0) if q else {"b": round(n.b, 4), "x": n.x, "y": n.y, "c": n.c, "d": n.d, "a": 0})
    return out


def _voice_setup(folder: Path, song):
    """(audit context, music, grid, ids of human-timed levels) for --follow-voice, or Nones (said why)."""
    import audit
    import timing as TM
    if not song.song_file or not (folder / song.song_file).exists():
        print(f"{folder.name}: --follow-voice needs the song's audio")
        return None, None, None, set()
    ctx = audit.song_context(folder, song)
    if ctx.voice is None or not ctx.lyr:
        print(f"{folder.name}: --follow-voice needs the song's voice separated already and its timed lyrics "
              "(.bsmapper/lyrics.lrc); nothing changed by it")
        return None, None, None, set()
    # (the music as check.py hears it: the parts' buried hits and where the voice starts a shouted word
    # count as sounds, so an arc check.py takes is never refused here)
    music, grid = ctx.music, ctx.grid
    std = [lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes]
    return ctx, music, grid, TM.human_timed(std)


def _badness(song, lvl, music, grid) -> tuple[int, int, int]:
    """What must not grow: the preview's marks (all of them in a generated level), arcs whose two
    blocks swing the same way (check.py), and blocks out of time (timing.py)."""
    import elements as E
    import timing as TM
    from bsmap import arc_ends as ends_of
    from preview import find_problems
    marks = sum(1 for p in find_problems(lvl) if p["sev"] == "error" or lvl.strict)
    same = len(E.same_way_arcs(lvl.notes, [{"b": hb, "c": c, "tb": tb} for hb, c, tb in ends_of(lvl.raw)]))
    off = len(TM.off_time(TM.cut_times(lvl.notes), music, grid, TM.spb_of(song), TM.arc_tail_times(lvl)))
    return marks, same, off


def _ratings(song, use: dict) -> list[float]:
    from bsmap import DIFF_RANK
    from difficulty import score
    from metrics import level_metrics
    out = []
    for lv in sorted((l for l in song.levels if l.characteristic == "Standard"), key=lambda l: DIFF_RANK.get(l.difficulty, 0)):
        try:
            out.append(score(level_metrics(song, use.get(lv.filename, lv))) or 0.0)
        except Exception:
            out.append(0.0)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--levels", help="comma list of difficulties (default: all)")
    ap.add_argument("--follow-voice", action="store_true",
                    help="levels made from the audio: arcs over the held notes, hook words and sung endings that have none")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back the level files from before fix_arcs (not over a "
                    "change made after it: see --force)")
    ap.add_argument("--force", action="store_true",
                    help="with --undo: put the files back also over a change made after this tool's (by another "
                         "tool, or by hand in an editor): that change is lost")
    ap.add_argument("--strict", action="store_true",
                    help="arcs with a block in their way go in every level, mappers' and official ones too (default: "
                         "only in the levels this plugin made)")
    args = ap.parse_args(argv)
    if args.force and not args.undo:
        sys.exit("--force goes with --undo only.")
    import bsmap
    bsmap.STRICT_ALL = bool(args.strict)                # (each run its own: never left on for a later one)
    want = set(args.levels.split(",")) if args.levels else None
    for folder in map(Path, args.songs):
        if args.undo:
            # (the level's own file: "Expert" must not also undo ExpertPlus)
            files = {l.filename for l in load_song(folder).levels if l.difficulty in want} if want else None
            for line in restore.undo_edits(folder, "fix_arcs", files, force=args.force):
                print(line)
            continue
        song = load_song(folder)
        ctx = music = grid = None
        ht: set = set()
        if args.follow_voice:
            ctx, music, grid, ht = _voice_setup(folder, song)
        followed: dict = {}                                 # (levels given voice arcs: the ladder is judged with them)
        for lvl in song.levels:
            if (want and lvl.difficulty not in want) or not lvl.raw or lvl.version.startswith("2"):
                continue
            lid = id(lvl)                                   # (as _voice_setup knows the level)
            v4_file = lvl.raw if lvl.version.startswith("4") else None
            if v4_file is not None:                         # (a v4 file: worked on as v3 data, written back as v4)
                lvl = _reparse(song, lvl, v4_to_v3(v4_file))
            # (in rounds: an arc dropped from a ribbon's end leaves the one before it loose)
            counts = {"snap": 0, "land": 0, "add": 0, "drop": 0, "crowd": 0}
            cur, data = lvl, None
            if ctx is not None and lvl.generated and lid not in ht and lvl.characteristic == "Standard":
                new, st = follow_voice(song, lvl, ctx, music, grid)
                for m in st["missed"]:                  # (each item it leaves, and why)
                    print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {miss_line(m)}")
                if new is not None:
                    nl = _reparse(song, lvl, new)
                    trial = dict(followed)
                    trial[lvl.filename] = nl
                    r0, r1 = _ratings(song, followed), _ratings(song, trial)
                    order = lambda r: all(a < b for a, b in zip(r, r[1:]))  # noqa: E731
                    b0, b1 = _badness(song, lvl, music, grid), _badness(song, nl, music, grid)
                    worse = [f"{k} {x}->{y}" for k, x, y in zip(("preview marks", "same-way arcs", "blocks out of time"), b0, b1) if y > x]
                    why = ("the audit would not improve" if st["audit_after"] >= st["audit_before"] else
                           "it would add " + ", ".join(worse) if worse else
                           "the ladder would fall out of order" if order(r0) and not order(r1) else None)
                    if why is None:
                        cur, data = nl, new
                        followed[lvl.filename] = nl
                        counts.update({"voice_arcs": st["arcs_added"], "hook_arcs_refit": st["hook_arcs_refit"],
                                       "cubes_removed": st["cubes_removed"], "first_cubes_added": st["first_cubes_added"],
                                       "dots_turned": st["dots_turned"], "audit": f"{st['audit_before']}->{st['audit_after']}"})
                    else:
                        counts["voice_arcs"] = f"not done: {why}"
            for _ in range(12):
                steps = plan(cur, song)
                if not steps:
                    break
                for _, a_, _ in steps:
                    counts[a_] += 1
                data = apply(cur, steps)
                cur = _reparse(song, lvl, data)
            if data is None:
                if "voice_arcs" in counts:                  # (--follow-voice found something but would not make it)
                    print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {json.dumps(counts)}")
                continue
            print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {json.dumps(counts)}")
            if args.dry_run:
                continue
            restore.record_edit(folder, lvl.filename, "fix_arcs", SUFFIX, counts, song.info_path.name)
            if v4_file is not None:
                data = v3_to_v4(data, v4_file)
            (folder / lvl.filename).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            restore.record_left(folder, lvl.filename, "fix_arcs")        # (the file as left: --undo sees a later hand edit)


if __name__ == "__main__":
    sys.exit(main())
