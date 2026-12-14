"""Fill long stretches without blocks (a spoken intro, a quiet break) with walls on the beat, so
the player dodges and leans instead of waiting.

Usage:
    python idle_walls.py "<song folder>" [--min-gap 8] [--levels Easy,Hard] [--dry-run]
    python idle_walls.py "<song folder>" --undo [--force]

What it does, per Standard level (v2, v3 and v4 files):
  1. Finds stretches of at least --min-gap seconds with no blocks or bombs: the start of the
     song before the first block, and breaks between blocks (not the end of the song).
  2. Counts the bars back from the block that ends the stretch, so the walls fall on the bars
     the level's own beat grid sets, and leaves the last 2 beats before that block clear (at
     least 1 s: a wall hides the blocks in its lanes that long after it passes, as check.py says).
  3. Places walls bar by bar, as the difficulty allows: Easy a side wall every other bar;
     Normal one every bar (sometimes both sides, a corridor); Hard a side wall and a centre
     wall (lean) per bar; Expert and Expert+ also a crouch wall every fourth bar. The walls the
     player moves for come a little after their beat, crouches are short and kept apart, as the
     mapping wiki asks (music_walls.py's LEAN_LAG, DUCK_LAG, DUCK_MAX_S, DUCK_GAP_S). Bars where the
     music is silent stay empty. Stretches the mapper already filled with walls (a quarter of the
     time or more) are left alone, and new walls keep clear of the mapper's own.
  4. Backs up each changed file to .bsmapper/<file>.before-idle_walls (restore.py or --undo puts it
     back). --undo never puts it back over a change made after it, by another tool or by hand in an
     editor (until 1.9.1 a hand edit was put back over without a word), unless --force, which loses
     that change.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import restore  # noqa: E402
from bsmap import load_song, v3_to_v4, v4_to_v3  # noqa: E402

SUFFIX = ".before-idle_walls"   # the level file as it was before this tool (restore.py, --undo)
LEAD_S = 2.5        # no walls in the first seconds of the song
CLEAR_BEATS = 2.0   # beats kept clear before the block that ends the stretch ...
CLEAR_S = 1.05      # ... and at least this long (check.py: a wall hides the blocks in its lanes for 1 s after it)

# per bar: (beat in the bar, kind, lane side, length in beats); "alt" = left/right in turn,
# "opp" = the other side than this bar's side wall
PATTERNS = {
    "Easy": [[(0, "side", "alt", 2)], []],
    "Normal": [[(0, "side", "alt", 2)], [(0, "side", "alt", 2)], [(0, "side", "alt", 2)],
               [(0, "side", "L", 3), (0, "side", "R", 3)]],
    "Hard": [[(0, "side", "alt", 1.5), (2, "centre", "opp", 1.5)]],
    "Expert": [[(0, "side", "alt", 1.5), (2, "centre", "opp", 1.5)]] * 3 + [[(0, "side", "alt", 1.5), (2, "duck", "", 1.5)]],
}
PATTERNS["ExpertPlus"] = PATTERNS["Expert"]


def wall(kind: str, side: str, b: float, d: float, v2: bool) -> dict:
    x, w = {"side": (0 if side == "L" else 3, 1), "centre": (1 if side == "L" else 2, 1), "duck": (0, 4)}[kind]
    if v2:
        return {"_time": round(b, 4), "_lineIndex": x, "_type": 1 if kind == "duck" else 0, "_duration": d, "_width": w}
    y, h = (2, 3) if kind == "duck" else (0, 5)
    return {"b": round(b, 4), "x": x, "y": y, "d": d, "w": w, "h": h}


def plan(song, lvl, a, min_gap: float) -> tuple[list[dict], list[list[float]]]:
    """New walls for one level and the stretches they fill (seconds)."""
    v2 = lvl.version.startswith("2")
    bpm = song.bpm
    spb = 60.0 / bpm
    objs = sorted([(n.t, n.b) for n in lvl.notes] + [(o.t, o.b) for o in lvl.bombs])
    if not objs:
        return [], []
    gaps = [(0.0, None, objs[0])]
    gaps += [(p[0], p, q) for p, q in zip(objs, objs[1:]) if q[0] - p[0] >= min_gap]
    pat = PATTERNS.get(lvl.difficulty, PATTERNS["Hard"])
    out, filled = [], []
    # (the body follows the music a moment later: a lean or crouch wall comes a little after its beat;
    # a crouch is short and DUCK_GAP_S from any other)
    import music_walls as MW
    lag = {"centre": MW.lag_beats(bpm, MW.LEAN_LAG), "duck": MW.lag_beats(bpm, MW.DUCK_LAG)}
    ducks = [w.t for w in lvl.walls if MW._crouch(w)]
    loud_ref = a.loudness(0, a.duration) if a else None
    for g0, prev, (t_end, b_end) in gaps:
        if t_end - g0 < min_gap:
            continue
        # the mapper already filled this stretch with walls (a quarter of it or more): leave it
        covered = sum(max(0.0, min(w.t_end, t_end) - max(w.t, g0)) for w in lvl.walls)
        if covered >= 0.25 * (t_end - g0):
            continue
        start_t = max(LEAD_S, g0 + 1.5 if prev else LEAD_S)
        last_b = b_end - max(CLEAR_BEATS, CLEAR_S / spb)      # walls end by here
        bars = []
        k = 1
        # (the level's own time, as its blocks' and walls' and check.py's hot start; the audio's is that plus
        # the song's time offset. Until 1.9.1 the lead-in was measured on the audio's and the silent bars on
        # the level's: with an offset, walls came in the first seconds, and the bars heard were not their own)
        audio_off = song.song_offset
        while True:
            bb = b_end - 4 * k
            if bb * spb < start_t:
                break
            bars.append(bb)
            k += 1
        bars.reverse()
        side = "L"
        added = 0
        for i, bb in enumerate(bars):
            t0 = bb * spb
            if a and a.loudness(t0 + audio_off, t0 + 4 * spb + audio_off) < 0.1 * loud_ref:    # silence: nothing to move to
                continue
            for off, kind, s, d in pat[i % len(pat)]:
                sd = side if s == "alt" else ("R" if side == "L" else "L") if s == "opp" else s
                b = bb + off + lag.get(kind, 0.0)
                want = min(d, MW.DUCK_MAX_S / spb) if kind == "duck" else d
                d = min(want, last_b - b)
                if d < min(0.5, want):
                    continue
                t0w, t1w = b * spb, (b + d) * spb
                if any(t0w < w.t_end + 0.3 and w.t < t1w + 0.3 for w in lvl.walls):   # clear of the mapper's walls
                    continue
                if kind == "duck" and any(abs(t0w - x) < MW.DUCK_GAP_S for x in ducks):
                    continue
                out.append(wall(kind, sd, b, d, v2))
                ducks += [t0w] if kind == "duck" else []
                added += 1
            if any(s == "alt" for _, _, s, _ in pat[i % len(pat)]):
                side = "R" if side == "L" else "L"
        if added:
            filled.append([round(g0, 1), round(t_end, 1)])
    return out, filled


def level_walls(lvl, bpm: float, a, min_gap: float = 8.0) -> list:
    """For the song builder (create_song.add_elements): the walls plan() gives a level it built, as
    Wall objects (the level is on a plain grid from 0 s). A stretch of min_gap seconds that a new
    level leaves without blocks while the music still sounds (a held chord or a riser, nothing to
    cut) gets walls too."""
    from types import SimpleNamespace as NS
    from bsmap import Wall
    spb = 60.0 / bpm
    lv = NS(version="3.3.0", difficulty=lvl.difficulty,          # times from the beats (whatever .t holds yet)
            notes=[NS(b=n.b, t=n.b * spb) for n in lvl.notes], bombs=[NS(b=o.b, t=o.b * spb) for o in lvl.bombs],
            walls=[NS(t=w.b * spb, t_end=(w.b + max(w.d, 0.0)) * spb, x=w.x, y=w.y, w=w.w, h=w.h, d=w.d)
                   for w in lvl.walls])
    walls, _ = plan(NS(bpm=bpm, song_offset=0.0), lv, a, min_gap)
    return [Wall(w["b"], w["x"], w["y"], w["d"], w["w"], w["h"], w["b"] * spb, (w["b"] + w["d"]) * spb) for w in walls]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--min-gap", type=float, default=8.0, help="seconds without blocks that count as idle (default 8)")
    ap.add_argument("--levels", help="comma list of difficulties (default: every Standard level)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true", help="put back the level files this tool changed (not over a change "
                    "made after it: see --force)")
    ap.add_argument("--force", action="store_true",
                    help="with --undo: put the files back also over a change made after this tool's (by another "
                         "tool, or by hand in an editor): that change is lost")
    args = ap.parse_args(argv)
    if args.force and not args.undo:
        sys.exit("--force goes with --undo only.")
    folder = Path(args.song)
    if args.undo:
        for line in restore.undo_edits(folder, "idle_walls", force=args.force):
            print(line)
        return 0
    song = load_song(folder)
    try:
        import audio as A
        a = A.analyze(folder / song.song_file)
    except Exception:  # noqa: BLE001  (no audio libraries: every bar gets its walls)
        a = None
    want = set(args.levels.split(",")) if args.levels else None
    report = {}
    for lvl in song.levels:
        if lvl.characteristic != "Standard" or not lvl.notes or (want and lvl.difficulty not in want):
            continue
        if lvl.bpm_changes or song.regions:
            report[lvl.difficulty] = "skipped (tempo changes)"
            continue
        walls, filled = plan(song, lvl, a, args.min_gap)
        report[lvl.difficulty] = {"walls_added": len(walls), "stretches_s": filled}
        if args.dry_run or not walls:
            continue
        restore.record_edit(folder, lvl.filename, "idle_walls", SUFFIX, report[lvl.difficulty], song.info_path.name)
        data = json.loads((folder / lvl.filename).read_text(encoding="utf-8-sig"))
        v4 = lvl.version.startswith("4")
        work = v4_to_v3(data) if v4 else data             # (a v4 file: its walls added as v3 data, written back as v4)
        key = "_obstacles" if lvl.version.startswith("2") else "obstacles"
        tk = "_time" if key == "_obstacles" else "b"
        work[key] = sorted(list(work.get(key, [])) + walls, key=lambda o: o.get(tk, 0))
        data = v3_to_v4(work, data) if v4 else work
        (folder / lvl.filename).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        restore.record_left(folder, lvl.filename, "idle_walls")        # (the file as left: --undo sees a later hand edit)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
