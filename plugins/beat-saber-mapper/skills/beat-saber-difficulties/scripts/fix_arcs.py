"""Fix arcs that end in the air (no cube of their colour where they end), in any level.

Usage:
    python fix_arcs.py <song folder> [<song folder> ...] [--levels Normal,Hard] [--dry-run] [--undo]

An arc that ends with no cube reads as broken. (One that runs on into another arc of its colour,
a ribbon of arcs, is fine: the ribbon's last arc needs the cube.) For each one, whichever suits:
  1. snap  - a cube of its colour sits right there, a hair off (rounding): the arc ends on it.
  2. land  - the hand's next cube comes within a beat (0.6 s) after the end and the way to it is
             clear: the arc runs on to it (mappers often let an arc trail off just past the beat).
  3. add   - nothing there, but a cube fits: on the map's beat grid (1/4 beat), that hand with no other
             cube within a quarter second, the spot free (no cube on it or in its swing, no wall),
             the hand's flow still alternating (the cube before it and after it swing the other
             way): a cube of its colour at the arc's end, cut the way the arc arrives.
  4. drop  - else the arc goes (an arc to nowhere is worse than none).
In a level this plugin made (*.generated.dat), an arc with a cube in its way (on its curve, or the
hand's next cube crowding where it lands, as the preview marks) also goes ("crowd"); its cubes stay.
Works on v3 and v4 level files. Each changed file is first copied to
<song>/.bsmapper/<file>.before-fix_arcs; --undo puts it back.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import Note, entry_cells, load_song, swing_parity, wall_covers  # noqa: E402

BACKUP_DIR = ".bsmapper"
SUFFIX = ".before-fix_arcs"
SNAP_B = 0.05        # beats: a cube this close to the arc's end is its end
LAND_B = 1.0         # beats (and LAND_S seconds): the hand's next cube this soon after the end: the arc runs on to it
LAND_S = 0.6
ADD_GAP_S = 0.25     # an added cube needs its hand free this long either side
GRID = 4             # an added cube sits on 1/GRID beat


def _arcs(raw: dict, v4: bool) -> list[dict]:
    """The arcs as {"c", "tb", "tx", "ty", "tc", "src"} (src: the arc's own JSON object)."""
    out = []
    if v4:
        nd = raw.get("colorNotesData", [])
        for s in raw.get("arcs", []):
            t = nd[s.get("ti", 0)] if nd else {}
            h = nd[s.get("hi", 0)] if nd else {}
            # (an arc has its first cube's colour; its end shape may name another one)
            out.append({"c": h.get("c", 0), "tb": float(s.get("tb", 0)), "tx": t.get("x", 0), "ty": t.get("y", 0),
                        "tc": t.get("d", 0), "src": s})
    else:
        for s in raw.get("sliders", []):
            out.append({"c": s.get("c", 0), "tb": float(s.get("tb", 0)), "tx": s.get("tx", 0), "ty": s.get("ty", 0),
                        "tc": s.get("tc", 0), "src": s})
    return out


def plan(lvl, song) -> list[tuple]:
    """[(arc, action, detail)] for every arc of the level that ends with no cube of its colour."""
    raw, v4 = lvl.raw, lvl.version.startswith("4")
    notes = lvl.notes
    spb = 60.0 / song.bpm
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
        if near is not None and abs(near.b - tb) < SNAP_B:
            out.append((arc, "snap", near))
            continue
        nxt = min((n for n in same if 0 < n.b - tb <= LAND_B and (n.b - tb) * spb <= LAND_S), key=lambda n: n.b, default=None)
        if nxt is not None and nxt.d != 8 and _clear(arc, nxt, lvl, spb):
            out.append((arc, "land", nxt))
            continue
        out.append((arc, "add" if _fits(arc, lvl, spb) else "drop", None))
    if lvl.generated:
        # (a level this plugin made promises no marks: an arc with a cube in its way, on its curve
        # or crowding where it lands, goes; its cubes stay)
        from elements import arc_path_clear
        by_beat = {(round(n.b, 3), n.c): n for n in notes}
        done = {id(a_["src"]) for a_, _, _ in out}
        for arc in arcs:
            hb = float(arc["src"].get("hb", arc["src"].get("b", 0)))
            head, tail = by_beat.get((round(hb, 3), arc["c"])), by_beat.get((round(arc["tb"], 3), arc["c"]))
            if id(arc["src"]) not in done and head is not None and tail is not None and not arc_path_clear(head, tail, notes):
                out.append((arc, "crowd", None))
    return out


def _clear(arc, tail, lvl, spb: float) -> bool:
    """Is the way from the arc's first cube to `tail` clear (nothing on the curve, nothing where it lands)?"""
    import elements as E
    s = arc["src"]
    hb = float(s.get("hb", s.get("b", 0)))
    head = next((n for n in lvl.notes if n.c == arc["c"] and abs(n.b - hb) < 2e-3), None)
    if head is None:
        # (an arc of a ribbon starts in the air: its own start shape)
        if "hi" in s or lvl.version.startswith("4"):
            nd = lvl.raw.get("colorNotesData", [])
            h = nd[s.get("hi", 0)] if nd else {}
            hx, hy, hd = h.get("x", 0), h.get("y", 0), h.get("d", 0)
        else:
            hx, hy, hd = s.get("x", 0), s.get("y", 0), s.get("d", 0)
        head = Note(hb, hx, hy, arc["c"], hd, 0, hb * spb)
    if any(n.c == arc["c"] and head.b < n.b < tail.b for n in lvl.notes):
        return False
    return E.arc_path_clear(head, tail, lvl.notes)


def _fits(arc, lvl, spb: float) -> bool:
    c, tb, x, y, d = arc["c"], arc["tb"], arc["tx"], arc["ty"], arc["tc"]
    # (on the map's own grid: a map may sit a little off whole beats, its cubes all shifted alike)
    import numpy as np
    # (the grid there: a passage can sit off it too, its cubes shifted alike)
    local = [n for n in lvl.notes if abs(n.b - tb) <= 8] or lvl.notes
    offs = np.array([n.b * GRID - round(n.b * GRID) for n in local]) if local else np.zeros(1)
    phase = float(np.median(offs))
    g = tb * GRID - phase
    if abs(g - round(g)) > 0.03 or not (0 <= x <= 3 and 0 <= y <= 2):
        return False
    t = tb * spb
    near = [n for n in lvl.notes if abs(n.t - t) <= ADD_GAP_S]
    if any(n.c == c for n in near):
        return False                                        # (the hand is busy right there)
    if any((n.x, n.y) == (x, y) for n in lvl.notes if abs(n.t - t) <= 0.5):
        return False                                        # (a cube on that spot around then)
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
    """The level again from changed JSON (its cubes, bombs and walls re-read, times filled in)."""
    from bsmap import Level, parse_beatmap
    ver, notes, bombs, walls, arcs, chains, _ = parse_beatmap(data)
    lv = Level(lvl.difficulty, lvl.characteristic, lvl.filename, ver, lvl.njs, lvl.offset, notes, bombs, walls,
               arcs, chains, data, lvl.bpm_changes)
    song.timeline(lv)
    return lv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--levels", help="comma list of difficulties (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back the level files as they were before fix_arcs")
    args = ap.parse_args(argv)
    want = set(args.levels.split(",")) if args.levels else None
    for folder in map(Path, args.songs):
        bdir = folder / BACKUP_DIR
        mpath = bdir / "manifest.json"
        man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        if args.undo:
            keep = []
            # (the level's own file: "Expert" must not also undo ExpertPlus)
            files = {l.filename for l in load_song(folder).levels if l.difficulty in want} if want else None
            for e in man.get("edited", []):
                b = bdir / e["backup"]
                if e.get("what") == "fix_arcs" and b.exists() and (files is None or e["file"] in files):
                    shutil.copy2(b, folder / e["file"])
                    b.unlink()
                    print(f"{folder.name}: put back {e['file']} as it was before fix_arcs")
                else:
                    keep.append(e)
            if man:
                man["edited"] = keep
                mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")
            continue
        song = load_song(folder)
        for lvl in song.levels:
            if (want and lvl.difficulty not in want) or not lvl.raw or lvl.version.startswith("2"):
                continue
            # (in rounds: an arc dropped from a ribbon's end leaves the one before it loose)
            counts = {"snap": 0, "land": 0, "add": 0, "drop": 0, "crowd": 0}
            cur, data = lvl, None
            for _ in range(12):
                steps = plan(cur, song)
                if not steps:
                    break
                for _, a_, _ in steps:
                    counts[a_] += 1
                data = apply(cur, steps)
                cur = _reparse(song, lvl, data)
            if data is None:
                continue
            print(f"{folder.name} {lvl.characteristic}/{lvl.difficulty}: {json.dumps(counts)}")
            if args.dry_run:
                continue
            bdir.mkdir(exist_ok=True)
            backup = bdir / (lvl.filename + SUFFIX)
            if not backup.exists():
                shutil.copy2(folder / lvl.filename, backup)
            (folder / lvl.filename).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {"info_file": song.info_path.name, "generated": []}
            ed = [e for e in man.get("edited", []) if not (e["file"] == lvl.filename and e.get("what") == "fix_arcs")]
            ed.append({"file": lvl.filename, "backup": backup.name, "what": "fix_arcs", "stats": counts,
                       "when": datetime.now().isoformat(timespec="seconds")})
            man["edited"] = ed
            mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
