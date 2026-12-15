"""Add easier difficulties to a Beat Saber custom song, learned from human maps.

Usage:
    python generate.py <song folder> [--targets Easy,Normal] [--source ExpertPlus]
                       [--no-audio] [--dry-run] [--replace] [--out <folder>]

How it works (numbers come from references/corpus-stats.json):
  1. Take the timing of the song's hardest level (human mappers keep ~75% of
     their easier notes at the same moments as the hardest level).
  2. Score every swing by beat strength (whole beats first), how strong the
     sound is at that moment, and whether it is a two-hand hit.
  3. Keep the best swings section by section, so busy parts stay busier than
     quiet parts but nothing goes empty, while keeping each hand's swings far
     enough apart for the target difficulty.
  4. Re-plan the swing directions so each hand alternates forehand/backhand,
     and simplify directions/positions (no diagonals or crossovers on Easy).
  5. Keep walls only where they never cover a note or stand beside one on the side its swing
     comes from; drop bombs, arcs, chains.
  6. Copy the lighting, write the new level files and add them to Info.dat.

The original files are backed up to <song>/.bsmapper/ first; restore.py undoes.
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
from bsmap import (DIFF_RANK, DIFF_SHOWN, DIFFS, FLIP, GENERATED_LABEL, Level, Note, Song, Wall,  # noqa: E402
                   default_njs, load_song, njs_in_range, offset_for_reaction, reaction_in_range, swing_parity)
from metrics import grid_phase, level_metrics, metrical_weight, swing_dir, swings  # noqa: E402
import restore  # noqa: E402

STATS_PATH = Path(__file__).resolve().parent.parent / "references" / "corpus-stats.json"
BACKUP_DIR = ".bsmapper"
COPY_MARK = ".bsmapper-copy"     # a copy made with --out (only such a folder may be replaced)


def load_stats() -> dict:
    return json.loads(STATS_PATH.read_text(encoding="utf-8"))


def q(stats: dict, diff: str, key: str, which: str = "median", default=None):
    try:
        return stats["difficulty"][diff][key][which]
    except KeyError:
        return default


def lq(stats: dict, diff: str, key: str, which: str = "median", default=None):
    try:
        return stats["ladder_lower_vs_hardest"][diff][key][which]
    except KeyError:
        return default


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------
# note speed climbs a step a level from Easy to Hard (the official maps keep 10 on all three and
# step up at Expert; a gentle climb reads as one ladder), then the human medians on Expert and up
NJS_BASE = {"Easy": 10.0, "Normal": 11.0, "Hard": 12.0}


def njs_of_next_harder(song, diff: str, making=()) -> float | None:
    """The note speed of the nearest harder Standard level the song keeps (not one being made
    now): a new level never flies faster than the level above it (an old map's Expert at 10
    keeps its new Hard and Normal at 10 too). None when there is none."""
    above = [lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and lv.difficulty not in making
             and DIFF_RANK.get(lv.difficulty, -1) > DIFF_RANK.get(diff, 99) and lv.njs]
    return float(min(above, key=lambda lv: DIFF_RANK[lv.difficulty]).njs) if above else None


def njs_of_next_easier(song, diff: str, making=()) -> float | None:
    """The note speed of the nearest easier Standard level the song keeps (not one being made now): a new
    level flies a step faster than it (bsmap.njs_in_range). None when there is none."""
    below = [lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and lv.difficulty not in making
             and -1 < DIFF_RANK.get(lv.difficulty, -1) < DIFF_RANK.get(diff, -1)]
    if not below:
        return None
    lv = max(below, key=lambda lv: DIFF_RANK[lv.difficulty])
    return float(lv.njs) if lv.njs > 0.01 else float(default_njs(lv.difficulty))


def targets_for(stats: dict, diff: str, src_sps: float, src_diff: str) -> dict:
    """Numbers the new level should hit, from the human maps."""
    ratio = lq(stats, diff, "sps_ratio", default=None)
    if ratio is None or src_diff not in ("Expert", "ExpertPlus"):
        # source is not the usual 'hardest': scale by typical density instead
        ratio = q(stats, diff, "sps") / max(q(stats, src_diff, "sps", default=src_sps), 0.1)
    sps = src_sps * ratio
    sps = min(max(sps, q(stats, diff, "sps", "p10")), q(stats, diff, "sps", "p90"))
    tg = {
        "sps": sps,
        "min_hand_gap": q(stats, diff, "hand_gap_p5_s"),           # seconds between swings of one hand
        "min_any_gap": q(stats, diff, "any_gap_p10_s", "p25"),     # seconds between any two swings (not doubles)
        "doubles": q(stats, diff, "doubles_frac"),
        "density_slope": lq(stats, diff, "density_slope", default=0.75),
        "njs": NJS_BASE.get(diff, q(stats, diff, "njs")),
        "reaction_ms": q(stats, diff, "reaction_ms"),
        "diagonals": q(stats, diff, "diag_frac", "p75"),
        "top_layer": q(stats, diff, "layer2_frac", "p75"),
        "lane_cross": q(stats, diff, "lane_cross_frac", "median"),
        "wall_sec_per_min": q(stats, diff, "wall_seconds_per_min", "median"),
    }
    tg["reaction_ms"] = reaction_in_range(tg["njs"], tg["reaction_ms"])      # (the wiki's jump: bsmap)
    return tg


# ---------------------------------------------------------------------------
# step 1-3: choose swings
# ---------------------------------------------------------------------------
def choose_swings(song: Song, src: Level, tg: dict, audio, metric=None) -> list[list[Note]]:
    """metric: optional function(swing) -> beat-strength weight; by default it is
    computed from the map's own beat grid."""
    sws = swings(src.notes)
    phase = grid_phase(src.notes)
    off = song.song_offset
    if metric is None:
        def metric(s):
            return metrical_weight(s[0].b, phase)

    # partner index: swings of the other hand at the same moment
    partner: dict[int, list[Note]] = {}
    for i, s in enumerate(sws):
        for o in sws[max(0, i - 3):i + 4]:
            if o is not s and o[0].c != s[0].c and abs(o[0].t - s[0].t) <= 0.02:
                partner[id(s)] = o

    def score(i, s):
        v = 1.0 * metric(s)
        if audio is not None:
            v += 0.35 * audio.percentile(s[0].t + off)
        if id(s) in partner:
            v += 0.12
        # human mappers drop crowded swings first
        prev_gap = s[0].t - sws[i - 1][0].t if i > 0 else 9
        if prev_gap < 0.25:
            v -= 0.15
        return v

    scores = {id(s): score(i, s) for i, s in enumerate(sws)}
    t0, t1 = src.notes[0].t, src.notes[-1].t
    total = max(int(round(tg["sps"] * max(t1 - t0, 1.0))), 4)

    # section quotas: 8-beat windows, compressed density (busy stays busier, quiet never empty)
    wins: dict[int, list] = {}
    for s in sws:
        wins.setdefault(int((s[0].b - phase) // 8), []).append(s)
    weights = {k: len(v) ** tg["density_slope"] for k, v in wins.items()}
    wsum = sum(weights.values())
    quota = {k: max(1, round(total * w / wsum)) for k, w in weights.items()}

    chosen: list[list[Note]] = []
    last_by_hand: dict[int, list[float]] = {0: [], 1: []}
    all_times: list[float] = []

    def fits(s, allow_double_with=None):
        t = s[0].t
        for u in last_by_hand[s[0].c]:
            if abs(u - t) < tg["min_hand_gap"]:
                return False
        for u in all_times:
            d = abs(u - t)
            if d <= 0.02 and allow_double_with is not None:
                continue
            if d < tg["min_any_gap"]:
                return False
        return True

    doubles_used = 0
    moments = 0
    for k in sorted(wins):
        cands = sorted(wins[k], key=lambda s: -scores[id(s)])
        got = 0
        for s in cands:
            if got >= quota[k]:
                break
            if any(s is c for c in chosen):
                continue
            p = partner.get(id(s))
            # share of two-hand hits among all hit moments, kept near the human median
            want_double = p is not None and doubles_used + 1 <= tg["doubles"] * (moments + 1) + 1
            if want_double and fits(s) and fits(p, allow_double_with=s) and _fits_pair(p, s, last_by_hand, all_times, tg):
                for x in (s, p):
                    chosen.append(x)
                    last_by_hand[x[0].c].append(x[0].t)
                    all_times.append(x[0].t)
                doubles_used += 1
                moments += 1
                got += 1  # a double counts as one moment
            elif fits(s):
                chosen.append(s)
                last_by_hand[s[0].c].append(s[0].t)
                all_times.append(s[0].t)
                moments += 1
                got += 1
            elif p is None:
                # blocked only because this hand is busy? give the hit to the other hand, mirrored
                h = s[0]
                m = [Note(h.b, 3 - h.x, h.y, 1 - h.c, MIRROR_DIR[h.d], 0, h.t)]
                if fits(m):
                    scores[id(m)] = scores[id(s)]
                    chosen.append(m)
                    last_by_hand[m[0].c].append(m[0].t)
                    all_times.append(m[0].t)
                    moments += 1
                    got += 1
    chosen.sort(key=lambda s: (s[0].t, s[0].c))

    # section quotas round up; trim the weakest moments until the total fits
    groups: list[list] = []
    for s in chosen:
        if groups and abs(groups[-1][0][0].t - s[0].t) <= 0.02 and groups[-1][0][0].c != s[0].c:
            groups[-1].append(s)
        else:
            groups.append([s])
    excess = len(groups) - int(round(total * 1.02))
    if excess > 0:
        # never empty a section: only trim groups from sections that keep at least one
        per_win: dict[int, int] = {}
        for g in groups:
            k = int((g[0][0].b - phase) // 8)
            per_win[k] = per_win.get(k, 0) + 1
        order = sorted(range(len(groups)), key=lambda i: max(scores[id(s)] for s in groups[i]))
        drop = set()
        for i in order:
            if len(drop) >= excess:
                break
            k = int((groups[i][0][0].b - phase) // 8)
            if per_win[k] > 1:
                per_win[k] -= 1
                drop.add(i)
        chosen = [s for i, g in enumerate(groups) if i not in drop for s in g]
    return chosen


def tidy_notes(notes: list[Note], diff: str, njs: float) -> list[Note]:
    """The rules every generated level keeps, on a level thinned from a harder one: a block the harder
    level could put close behind or across another (its pace allows it) goes where this level's
    slower pace allows it, with the passes a new build and fix_cubes.py run (vision, crossovers,
    blocked swings, two-hand hits, then the last flow pass). Needs each note's time (n.t). Without
    numpy the notes stay as planned."""
    try:
        from fix_cubes import fix_notes
    except ImportError:
        return notes
    return sorted(fix_notes(notes, diff, njs), key=lambda n: (n.b, n.c))


def _fits_pair(p, s, last_by_hand, all_times, tg) -> bool:
    for u in last_by_hand[p[0].c]:
        if abs(u - p[0].t) < tg["min_hand_gap"]:
            return False
    return True


# ---------------------------------------------------------------------------
# step 4: directions and positions
# ---------------------------------------------------------------------------
TO_VERTICAL = {4: 0, 5: 0, 6: 1, 7: 1}
MIRROR_DIR = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}


def plan_notes(chosen: list[list[Note]], diff: str, tg: dict) -> list[Note]:
    out: list[Note] = []
    easy_like = diff in ("Easy", "Normal")
    for c in (0, 1):
        prev_p, prev_t = None, None
        for sw in (s for s in chosen if s[0].c == c):
            head = sw[0]
            d = swing_dir(sw)
            if prev_p is None or head.t - prev_t > 2.0:
                want = swing_parity(c, d) or "fore"     # fresh start: keep the mapper's idea, dots start downward
            else:
                want = "back" if prev_p == "fore" else "fore"
            if d == 8:
                d = 1 if want == "fore" else 0
            elif swing_parity(c, d) != want:
                d = FLIP[d]
            if d in TO_VERTICAL and diff == "Easy":
                d = TO_VERTICAL[d]
            n = Note(head.b, head.x, head.y, c, d, 0, head.t)
            prev_p, prev_t = swing_parity(c, d), head.t
            out.append(n)
    out.sort(key=lambda n: (n.b, n.c))

    # diagonals budget on Normal: turn the excess into straight swings
    if diff == "Normal":
        diags = [n for n in out if n.d in TO_VERTICAL]
        allow = int(tg["diagonals"] * len(out))
        for n in diags[allow:]:
            n.d = TO_VERTICAL[n.d]

    for n in out:
        # positions: keep hands on their own side on Easy/Normal, no far crossovers on harder levels
        if easy_like:
            if n.c == 0 and n.x >= 2:
                n.x -= 2
            elif n.c == 1 and n.x <= 1:
                n.x += 2
        else:
            if n.c == 0 and n.x == 3:
                n.x = 2
            elif n.c == 1 and n.x == 0:
                n.x = 1
        # top row is rare on easy levels
        if n.y == 2 and diff == "Easy":
            n.y = 1
        # a downward swing from the bottom row / upward from the top row is fine; but
        # an up swing on the top row of Easy feels odd: put it in the middle row
    if diff == "Normal":
        tops = [n for n in out if n.y == 2]
        for n in tops[int(tg["top_layer"] * len(out)):]:
            n.y = 1

    # two hands at once: red left of blue, never on the same spot
    by_time: dict[float, list[Note]] = {}
    for n in out:
        by_time.setdefault(round(n.t, 2), []).append(n)
    for group in by_time.values():
        reds = [n for n in group if n.c == 0]
        blues = [n for n in group if n.c == 1]
        for r in reds:
            for b in blues:
                if r.x >= b.x:
                    r.x, b.x = min(r.x, b.x), max(r.x, b.x)
                    if r.x == b.x:
                        if b.x < 3:
                            b.x += 1
                        else:
                            r.x -= 1
                # side by side in one row: the swings must not run into each other
                if r.y == b.y and b.x - r.x == 1:
                    r.d = {3: 1, 5: 0, 7: 1}.get(r.d, r.d)
                    b.d = {2: 1, 4: 0, 6: 1}.get(b.d, b.d)
    # never a block on the side another block's swing enters from
    from bsmap import clear_entry_sides, entry_window
    clear_entry_sides(out, entry_window(tg["njs"]), diff not in ("Easy", "Normal"))
    # ...and that fix must not create hands swinging into each other: check two-hand hits again
    for group in {round(n.t, 2): None for n in out}:
        grp = [n for n in out if round(n.t, 2) == group]
        for r in (n for n in grp if n.c == 0):
            for b in (n for n in grp if n.c == 1):
                if (r.y == b.y and b.x - r.x == 1) or (r.d in (3, 5, 7) and b.d in (2, 4, 6) and abs(r.y - b.y) < 2):
                    r.d = {3: 1, 5: 0, 7: 1}.get(r.d, r.d)
                    b.d = {2: 1, 4: 0, 6: 1}.get(b.d, b.d)
    return out


# ---------------------------------------------------------------------------
# step 5: walls
# ---------------------------------------------------------------------------
def choose_walls(src: Level, notes: list[Note], diff: str, tg: dict) -> list[Wall]:
    import elements as E
    keep: list[Wall] = []
    budget = tg["wall_sec_per_min"] * (max(src.notes[-1].t - src.notes[0].t, 60) / 60.0)
    used = 0.0
    for w in src.walls:
        if w.d <= 0 or w.w <= 0:
            continue
        dur = w.t_end - w.t
        if diff in ("Easy", "Normal"):
            # only single-lane side walls on the easy levels: no crouching, no dodging into the middle
            if not (w.w == 1 and w.x in (0, 3) and w.y == 0):
                continue
        # keep notes out of the wall's lanes while it passes and for ~1 s after (it hides them),
        # and off the far side of a middle-lane wall / above a crouch wall
        if w.y >= 2:
            lanes, rows = set(range(4)), {1, 2}
        elif w.w == 1 and w.x == 1:
            lanes, rows = {0, 1}, {0, 1, 2}
        elif w.w == 1 and w.x == 2:
            lanes, rows = {2, 3}, {0, 1, 2}
        else:
            lanes, rows = set(range(w.x, w.x + w.w)), {0, 1, 2}
        blocked = any(w.t - 0.4 <= n.t <= w.t_end + 1.0 and n.x in lanes and n.y in rows for n in notes)
        # nor right beside a block on the side its (re-planned) swing comes from (check.py's rule)
        if blocked or E.wall_entry_blocks(notes, [w]):
            continue
        if used + dur > budget:
            continue
        keep.append(w)
        used += dur
    return keep


# ---------------------------------------------------------------------------
# step 6: write files
# ---------------------------------------------------------------------------
GAMEPLAY_V3 = ("colorNotes", "bombNotes", "obstacles", "sliders", "burstSliders")


def build_beatmap(src: Level, notes: list[Note], walls: list[Wall]) -> dict:
    major = src.version.split(".")[0]
    if major == "2":
        out = {k: copy.deepcopy(v) for k, v in src.raw.items() if k not in ("_notes", "_obstacles", "_sliders")}
        out["_version"] = src.raw.get("_version", "2.0.0")
        out["_notes"] = [{"_time": round(n.b, 4), "_lineIndex": n.x, "_lineLayer": n.y, "_type": n.c, "_cutDirection": n.d} for n in notes]
        out["_obstacles"] = [copy.deepcopy(w.src) for w in walls]
        if "_sliders" in src.raw:
            out["_sliders"] = []
        out.setdefault("_events", [])
        return out
    if major == "3":
        out = {k: copy.deepcopy(v) for k, v in src.raw.items() if k not in GAMEPLAY_V3}
        out["version"] = src.raw.get("version", "3.3.0")
        out["colorNotes"] = [{"b": round(n.b, 4), "x": n.x, "y": n.y, "c": n.c, "d": n.d, "a": 0} for n in notes]
        out["bombNotes"] = []
        out["obstacles"] = [copy.deepcopy(w.src) for w in walls]
        out["sliders"] = []
        out["burstSliders"] = []
        return out
    if major == "4":
        import elements as E
        return E.beatmap_v4(notes, walls, [], [], [], src.raw.get("version", "4.0.0"))   # lights stay in the song's lightshow file
    raise ValueError("Only v2, v3 and v4 beatmaps can be used as a source")


def backup(song: Song) -> Path:
    bdir = song.folder / BACKUP_DIR
    bdir.mkdir(exist_ok=True)
    orig = bdir / "Info.dat.original"
    if not orig.exists():
        shutil.copy2(song.info_path, orig)
    return bdir


def write_manifest(bdir: Path, song: Song, files: list[str], report: dict, replaced: bool = False):
    """Record the levels written (replaced: built again over earlier ones, whose fix records go)."""
    mpath = bdir / "manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {"info_file": song.info_path.name, "generated": []}
    if replaced:
        restore.forget_edits(man, bdir, set(files))
    for f in files:
        if f not in [g["file"] for g in man["generated"]]:
            man["generated"].append({"file": f, "created": datetime.now().isoformat(timespec="seconds")})
    man["last_report"] = report
    mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--targets", help="comma list, e.g. Easy,Normal (default: every difficulty below the source that is missing)")
    ap.add_argument("--source", help="difficulty to build from (default: hardest Standard level)")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="show what would be made, change nothing")
    ap.add_argument("--replace", action="store_true", help="overwrite levels this tool generated earlier")
    ap.add_argument("--out", help="write into a copy of the song in this folder instead of the song itself")
    args = ap.parse_args(argv)

    folder = Path(args.song)
    dst = None
    if args.out:
        dst = Path(args.out) / folder.name
        if dst.resolve() == folder.resolve() or folder.resolve() in dst.resolve().parents:
            sys.exit("--out writes a copy of the song: give a folder outside the song (not its own parent folder)")
        if dst.exists() and not (dst / COPY_MARK).exists():
            sys.exit(f"{dst} already exists and is not a copy generate.py made: choose another --out")
        if not args.dry_run:                                # (a dry run reads the song itself: until 1.9.1 it made
            old = None                                      # the copy, an earlier one made again)
            if dst.exists():                                # (an earlier copy of ours: made again, kept aside until
                old = dst.with_name(dst.name + ".before-generate")      # the new one is done)
                if old.exists():
                    shutil.rmtree(old)
                dst.rename(old)
            try:
                shutil.copytree(folder, dst, ignore=shutil.ignore_patterns(BACKUP_DIR))
                (dst / COPY_MARK).write_text("a copy of the song made by generate.py --out\n", encoding="utf-8")
                rc = _generate(args, dst, dst)
            except BaseException:
                # (a run that stops leaves no half-made copy, an earlier one as it was: until 1.9.1 the half-made
                # one stayed, the earlier one gone)
                shutil.rmtree(dst, ignore_errors=True)
                if old is not None:
                    old.rename(dst)
                raise
            if old is not None:
                shutil.rmtree(old, ignore_errors=True)
            return rc
    return _generate(args, folder, dst)


def _generate(args, folder: Path, dst: Path | None) -> int:
    """main's work on the song in `folder` (the song itself, or the copy --out made)."""
    song = load_song(folder)
    std = sorted((lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes), key=lambda lv: DIFF_RANK[lv.difficulty])
    if not std:
        sys.exit("No Standard levels with notes.")
    src = song.level(args.source) if args.source else std[-1]
    if src is None:
        sys.exit(f"No {args.source} level in this song.")
    if not src.notes:                                       # (until 1.9.1 a traceback)
        sys.exit(f"The {args.source} level has no blocks to build easier levels from: give another --source.")
    if src.version.split(".")[0] not in ("2", "3", "4"):
        sys.exit(f"Source level is format v{src.version}; only v2, v3 and v4 are supported.")
    # Tempo changes (v3 bpmEvents) are fine: note times are converted with the
    # tempo map, and the new level files copy the same bpmEvents.

    man_path = folder / BACKUP_DIR / "manifest.json"
    generated_before = set()
    if man_path.exists():
        generated_before = {g["file"] for g in json.loads(man_path.read_text(encoding="utf-8"))["generated"]}

    have = {lv.difficulty for lv in std}
    if args.targets:
        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    else:
        targets = [d for d in DIFFS if DIFF_RANK[d] < DIFF_RANK[src.difficulty] and d not in have]
    for t in targets:
        if t not in DIFFS:
            sys.exit(f"Unknown difficulty {t}")
        if DIFF_RANK[t] >= DIFF_RANK[src.difficulty]:
            sys.exit(f"{t} is not easier than the source level {src.difficulty}")
        existing = song.level(t)
        if existing and existing.generated:
            generated_before.add(existing.filename)          # our own file, e.g. inside a merged song
        if existing and not (args.replace and existing.filename in generated_before):
            sys.exit(f"{t} already exists ({existing.filename}). "
                     + ("It was made by a human mapper; leave it." if existing.filename not in generated_before else "Use --replace to rebuild it."))
    if not targets:
        print("Nothing to do: every easier difficulty already exists.")
        return 0

    stats = load_stats()
    audio = None
    if not args.no_audio and (folder / song.song_file).exists():
        try:
            import audio as audio_mod
            audio = audio_mod.analyze(folder / song.song_file)
        except Exception as e:  # noqa: BLE001
            print(f"(audio not used: {e})")

    src_m = level_metrics(song, src)
    report = {"song": folder.name, "source": src.difficulty, "audio": audio is not None, "levels": {},
              **({"would_write_to": str(dst)} if dst is not None and args.dry_run else {})}
    new_files, built = [], {}
    out_levels: dict = {}                                   # (the levels made in this run, for the next one's speed)
    from bsmap import set_level_entry
    v4 = song.info_version.startswith("4")

    for diff in sorted(targets, key=lambda d: DIFF_RANK[d]):
        tg = targets_for(stats, diff, src_m["sps"], src.difficulty)
        chosen = choose_swings(song, src, tg, audio)
        notes = plan_notes(chosen, diff, tg)
        above = njs_of_next_harder(song, diff, targets)
        made = [lv.njs for d_, lv in out_levels.items() if DIFF_RANK[d_] < DIFF_RANK[diff]]
        below = max(made + [x for x in [njs_of_next_easier(song, diff, targets)] if x is not None], default=None)
        njs = njs_in_range(diff, tg["njs"], below, above)    # (in its range, a step faster than the level below)
        for n in notes:
            n.t = song.beat_to_sec(n.b, src.bpm_changes)
        notes = tidy_notes(notes, diff, njs)
        walls = choose_walls(src, notes, diff, tg)
        offset = offset_for_reaction(song.bpm, njs, reaction_in_range(njs, tg["reaction_ms"]))
        lvl = Level(diff, "Standard", f"{diff}Standard.generated.dat", src.version, njs, offset, notes, [], walls,
                    bpm_changes=src.bpm_changes)   # the new file copies the source's bpmEvents
        song.timeline(lvl)
        out_levels[diff] = lvl
        m = level_metrics(song, lvl, audio)
        report["levels"][diff] = {
            "file": lvl.filename, "notes": len(notes), "swings_per_s": round(m.get("sps", 0), 2),
            "target_swings_per_s": round(tg["sps"], 2), "walls": len(walls), "njs": njs, "offset": offset,
            "reaction_ms": round(m.get("reaction_ms", 0)), "doubles": round(m.get("doubles_frac", 0), 2),
            "min_hand_gap_s": round(m.get("hand_gap_p5_s", 0), 2),
        }
        if args.dry_run:
            continue
        built[lvl.filename] = build_beatmap(src, notes, walls)
        new_files.append(lvl.filename)
        set_level_entry(song, diff, lvl.filename, njs, offset,       # (in Info.dat's data: written below)
                        "beat-saber-mapper (generated)" if v4 else GENERATED_LABEL.format(DIFF_SHOWN[diff]), src.difficulty)

    if not args.dry_run and new_files:
        # the levels, Info.dat and the record written together once every level is made: a stop half way puts the
        # song back as it was (until 1.9.1 each level was written as it was made, and one that failed after it left
        # it in the song with no record and Info.dat not naming it, an earlier one --replace builds again lost)
        with restore.all_or_nothing(folder, [*new_files, song.info_path.name]):
            backup(song)
            for name, data in built.items():
                (folder / name).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
            song.info_path.write_text(json.dumps(song.info, indent=2), encoding="utf-8")
            write_manifest(folder / BACKUP_DIR, song, new_files, report, replaced=args.replace)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
