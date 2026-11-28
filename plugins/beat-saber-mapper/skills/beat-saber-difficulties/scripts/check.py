"""Check the levels of a Beat Saber song against what human mappers do.

Usage:
    python check.py <song folder> [--levels Easy,Normal] [--no-audio] [--json]

Problems (exit code 1): notes outside the grid, two notes on one spot, notes
inside walls, crossed hands on two-hand hits, missing files.
Warnings: numbers outside the usual range for that difficulty (density,
spacing, flow breaks, reaction time, notes not following the music).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bsmap import DIFF_RANK, DIFFS, load_song  # noqa: E402
from metrics import level_metrics  # noqa: E402

STATS_PATH = Path(__file__).resolve().parent.parent / "references" / "corpus-stats.json"


def check_level(song, lvl, stats, audio) -> dict:
    m = level_metrics(song, lvl, audio)
    d = lvl.difficulty
    st = stats["difficulty"].get(d, {})
    problems, warnings = [], []

    for n in lvl.notes:
        if not (0 <= n.x <= 3 and 0 <= n.y <= 2):
            problems.append(f"note outside the grid at beat {n.b:.2f}")
            break
    seen = {}
    for n in lvl.notes:
        k = (n.x, n.y)
        if k in seen and abs(seen[k] - n.t) < 0.02:
            problems.append(f"two notes on the same spot at beat {n.b:.2f}")
            break
        seen[k] = n.t
    hit_bombs = sum(1 for b in lvl.bombs if any(abs(n.t - b.t) < 0.15 and n.x == b.x and n.y == b.y for n in lvl.notes))
    if hit_bombs:
        problems.append(f"{hit_bombs} bombs on the same spot as a note")
    near = sum(1 for b in lvl.bombs if any(abs(n.t - b.t) < 0.1 and max(abs(n.x - b.x), abs(n.y - b.y)) <= 1 for n in lvl.notes))
    if near and lvl.generated:
        warnings.append(f"{near} bombs right next to a note (hard to avoid)")
    # two hands side by side swinging into each other (the sabers collide)
    clash = 0
    by_t: dict = {}
    for n in lvl.notes:
        by_t.setdefault(round(n.t, 2), []).append(n)
    for grp in by_t.values():
        for r in (n for n in grp if n.c == 0):
            for b in (n for n in grp if n.c == 1):
                if (r.y == b.y and b.x - r.x == 1 and (r.d in (3, 5, 7) or b.d in (2, 4, 6))) or \
                   (r.d in (3, 5, 7) and b.d in (2, 4, 6)):          # side by side, or a handclap
                    clash += 1
    if clash:
        (problems if lvl.generated else warnings).append(f"{clash} two-hand hits side by side swinging into each other")
    # arcs: a cube next to the landing cube on the side the arc arrives from (around landing time)
    from bsmap import arc_ends
    ends = arc_ends(lvl.raw) if lvl.raw else []
    if ends:
        import elements as E
        bad_arcs = 0
        for hb, c, tb in ends:
            head = next((n for n in lvl.notes if abs(n.b - hb) < 2e-3 and n.c == c), None)
            tail = next((n for n in lvl.notes if abs(n.b - tb) < 2e-3 and n.c == c), None)
            if head is not None and tail is not None and E.arc_blocked(head, tail, lvl.notes):
                bad_arcs += 1
        if bad_arcs:
            (problems if lvl.generated else warnings).append(f"{bad_arcs} arcs land next to another cube on the side they arrive from")
    # a cube on the side another cube's swing enters from (blocks the swing)
    from bsmap import blocked_entry, entry_window
    blocked = len(blocked_entry(lvl.notes, entry_window(lvl.njs)))
    if blocked:
        (problems if lvl.generated else warnings).append(
            f"{blocked} cubes with another cube on the side their swing enters from")
    # sharp turns: one hand's next cut turning less than 135 degrees within 0.6 s (or < 90 within 1 s)
    import math
    vec = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}
    sharp = 0
    for c in (0, 1):
        hand = [n for n in lvl.notes if n.c == c and n.d != 8]
        for p, q in zip(hand, hand[1:]):
            dt = q.t - p.t
            if dt <= 0.02 or dt > 1.0:
                continue
            (x0, y0), (x1, y1) = vec[p.d], vec[q.d]
            ang = math.degrees(math.acos(max(-1, min(1, (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1))))))
            if (dt < 0.3 and ang < 135) or ang < 90:
                sharp += 1
    if sharp:
        rate = 100 * sharp / max(len(lvl.notes), 1)
        if rate > 2:
            warnings.append(f"{sharp} sharp turns ({rate:.1f} per 100 notes; one hand turning less than 90 degrees between cuts within 1 s)")
    # notes hidden right behind a wall (in its lanes up to ~1 s after it passes)
    hidden = sum(1 for n in lvl.notes for w in lvl.walls
                 if w.t_end < n.t <= w.t_end + 1.0 and w.y == 0 and w.x <= n.x < w.x + w.w and w.w < 4)
    if hidden:
        (problems if lvl.generated else warnings).append(f"{hidden} notes coming right after a wall in its lane (hidden behind it)")
    # cubes at eye height in the middle / top row on easy levels hide what comes next
    if d in ("Easy", "Normal") and lvl.notes:
        high = sum(n.y == 2 for n in lvl.notes) / len(lvl.notes)
        if high > (0.0 if d == "Easy" else 0.1):
            warnings.append(f"{high:.0%} of notes in the top row (hard to see past on {d})")
    # notes the player can't reach because of a wall: beyond a middle-lane wall, or above a duck wall
    unreachable = 0
    for n in lvl.notes:
        for w in lvl.walls:
            if not (w.t - 0.2 <= n.t <= w.t_end + 0.2):
                continue
            if w.y >= 2 and w.w >= 3 and n.y >= 1:
                unreachable += 1
                break
            if w.y == 0 and w.w == 1 and w.x == 1 and n.x <= 1:
                unreachable += 1
                break
            if w.y == 0 and w.w == 1 and w.x == 2 and n.x >= 2:
                unreachable += 1
                break
    if unreachable:
        (problems if lvl.generated else warnings).append(
            f"{unreachable} notes behind a middle wall or above a duck wall (hard or impossible to reach)")
    if m.get("notes_in_walls", 0):
        problems.append(f"{m['notes_in_walls']} notes inside walls")
    if m.get("crossed_doubles", 0):
        # human Expert+ maps do this on purpose; generated levels never should
        (problems if lvl.generated else warnings).append(
            f"{m['crossed_doubles']} two-hand hits with crossed hands (red right of blue)")

    def rng(key, label, lo="p10", hi="p90", fmt="{:.2f}", higher_is_harder=True):
        v = m.get(key)
        r = st.get(key)
        if v is None or not r:
            return
        if v > r[hi]:
            warnings.append(f"{label} {fmt.format(v)} is above the usual {d} range ({fmt.format(r[lo])}-{fmt.format(r[hi])})"
                            + (" -> feels harder" if higher_is_harder else ""))
        elif v < r[lo]:
            warnings.append(f"{label} {fmt.format(v)} is below the usual {d} range ({fmt.format(r[lo])}-{fmt.format(r[hi])})"
                            + (" -> feels easier" if higher_is_harder else ""))

    rng("sps", "swings per second")
    rng("peak_sps_4s", "busiest 4 s (swings/s)")
    rng("reaction_ms", "reaction time (ms)", fmt="{:.0f}", higher_is_harder=False)
    v, r = m.get("hand_gap_p5_s"), st.get("hand_gap_p5_s")
    if v is not None and r and v < r["p10"]:
        warnings.append(f"fastest same-hand gaps {v:.2f}s are tighter than usual for {d} (>= {r['p10']:.2f}s)")
    v, r = m.get("parity_breaks_per100"), st.get("parity_breaks_per100")
    if v is not None and r and v > max(r["p75"], 2.0):
        warnings.append(f"{v:.1f} flow breaks per 100 swings (same hand swinging the same way twice; usual {d} <= {r['p75']:.1f})")
    v, r = m.get("onset_hit_frac"), st.get("onset_hit_frac")
    if v is not None and r and v < r["p10"]:
        warnings.append(f"only {v:.0%} of swings land on a sound in the music (usual {d} >= {r['p10']:.0%})")

    # which difficulty does it feel like?
    sps = m.get("sps")
    feels = None
    if sps:
        feels = min((dd for dd in DIFFS if dd in stats["difficulty"]),
                    key=lambda dd: abs(stats["difficulty"][dd]["sps"]["median"] - sps))
        if feels != d:
            warnings.append(f"by density it feels like {feels}")
    return {"difficulty": d, "file": lvl.filename, "notes": len(lvl.notes), "metrics": m,
            "feels_like": feels, "problems": problems, "warnings": warnings}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("--levels")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    song = load_song(args.song)
    audio = None
    if not args.no_audio and (song.folder / song.song_file).exists():
        import audio as audio_mod
        audio = audio_mod.analyze(song.folder / song.song_file)

    results, info_problems = [], []
    if song.song_file and not (song.folder / song.song_file).exists():
        info_problems.append(f"audio file {song.song_file} is missing")
    v4_entries = song.info.get("difficultyBeatmaps", []) if song.info_version.startswith("4") else []
    for mode in dict.fromkeys(e.get("characteristic") for e in v4_entries):
        ranks = [DIFF_RANK.get(e.get("difficulty"), 0) for e in v4_entries if e.get("characteristic") == mode]
        if ranks != sorted(ranks):
            info_problems.append(f"{mode} difficulties are not in order in Info.dat")
    for e in v4_entries:
        for key in ("beatmapDataFilename", "lightshowDataFilename"):
            if not e.get(key) or not (song.folder / e[key]).exists():
                info_problems.append(f"{e.get('difficulty')}: missing {key} {e.get(key) or ''}".rstrip())
    for s in song.info.get("_difficultyBeatmapSets", []):
        ranks = [b.get("_difficultyRank", 0) for b in s.get("_difficultyBeatmaps", [])]
        if ranks != sorted(ranks):
            info_problems.append(f"{s.get('_beatmapCharacteristicName')} difficulties are not in order in Info.dat")
        for b in s.get("_difficultyBeatmaps", []):
            if not (song.folder / b.get("_beatmapFilename", "")).exists():
                info_problems.append(f"missing level file {b.get('_beatmapFilename')}")
    wanted = {x.strip() for x in args.levels.split(",")} if args.levels else None
    for lvl in sorted(song.levels, key=lambda lv: DIFF_RANK.get(lv.difficulty, 0)):
        if lvl.characteristic != "Standard" or (wanted and lvl.difficulty not in wanted):
            continue
        results.append(check_level(song, lvl, stats, audio))

    bad = bool(info_problems) or any(r["problems"] for r in results)
    if args.json:
        print(json.dumps({"song": song.folder.name, "info_problems": info_problems, "levels": results}, indent=1, default=str))
    else:
        print(f"{song.folder.name}  (audio {'used' if audio else 'not used'})")
        for p in info_problems:
            print(f"  PROBLEM: {p}")
        for r in results:
            m = r["metrics"]
            print(f"\n  {r['difficulty']:10} {r['notes']:4} notes  {m.get('sps', 0):.2f} swings/s  "
                  f"reaction {m.get('reaction_ms', 0):.0f} ms  NJS {m.get('njs', 0)}  "
                  + (f"on-beat-with-music {m['onset_hit_frac']:.0%}" if 'onset_hit_frac' in m else ""))
            for p in r["problems"]:
                print(f"    PROBLEM: {p}")
            for w in r["warnings"]:
                print(f"    note: {w}")
            if not r["problems"] and not r["warnings"]:
                print("    ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
