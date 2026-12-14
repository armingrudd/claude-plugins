"""Compare generated levels with human-made ones, feature by feature.

    python tools/audit.py --ref <folder of human song folders> --gen <CustomLevels> [--json out.json]

For every difficulty it prints each feature's median over the reference levels (with the
10th-90th percentile range) next to the median over the generated levels (*.generated.dat),
and marks features where the generated median falls outside the reference range. This is the
tool to run after changing the generator: it shows where generated levels still play unlike
human ones. Reference folders stay local; only the printed aggregates leave this tool.

--simulate N builds the five levels of the first N songs of --gen in memory instead (nothing is
written), as create_song.py builds a song's levels from its audio and what is saved with it
(simulate). A song with no lyrics saved with it is built without them, as create_song builds a
song given no lyrics: none of its levels has hooks, shouts, sung endings, voice arcs or dances on
the words; the run names such songs. --ref-cache keeps the reference measurements, with the --ref
folders, their level files and this tool's measuring code they were taken with: when any of these
differs, they are measured again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

SCRIPTS = Path(__file__).resolve().parent.parent / "skills" / "beat-saber-difficulties" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from bsmap import DIFFS, DIR_VEC, load_song  # noqa: E402
from metrics import level_metrics, swings, swing_dir  # noqa: E402


def entropy(counter: Counter) -> float:
    tot = sum(counter.values())
    return -sum(v / tot * math.log2(v / tot) for v in counter.values()) if tot else 0.0


def features(song, lvl) -> dict | None:
    if len(lvl.notes) < 40:
        return None
    song.timeline(lvl)
    m = level_metrics(song, lvl)
    notes = lvl.notes
    sws = swings(notes)
    f = {k: m[k] for k in ("sps", "doubles_frac", "diag_frac", "side_frac", "dot_frac", "stack_frac", "parity_breaks_per100",
                           "lane_cross_frac", "far_cross_frac", "layer0_frac", "layer1_frac", "layer2_frac", "sub_1_frac",
                           "sub_1/2_frac", "sub_1/4_frac", "peak_sps_4s", "reaction_ms", "njs") if k in m}
    dur_min = max(notes[-1].t - notes[0].t, 1.0) / 60.0
    f["arcs_per_min"] = lvl.arcs / dur_min
    f["chains_per_min"] = lvl.chains / dur_min
    f["bombs_per_min"] = len(lvl.bombs) / dur_min
    f["wall_s_per_min"] = sum(max(w.t_end - w.t, 0) for w in lvl.walls) / dur_min
    f["first_note_s"] = notes[0].t
    dirs = [swing_dir(s) for s in sws]
    for name, ds in (("down", (1,)), ("up", (0,)), ("left_right", (2, 3))):
        f[f"dir_{name}"] = sum(d in ds for d in dirs) / len(dirs)
    f["centre_mid_frac"] = sum(n.x in (1, 2) and n.y == 1 for n in notes) / len(notes)
    f["outer_lane_frac"] = sum(n.x in (0, 3) for n in notes) / len(notes)
    f["red_share"] = sum(n.c == 0 for n in notes) / len(notes)
    # two-hand hits: same direction / mirrored / other
    by_t: dict = {}
    for s in sws:
        by_t.setdefault(round(s[0].t, 2), []).append(s)
    dbl = [g for g in by_t.values() if len({s[0].c for s in g}) == 2]
    mirror = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}
    if dbl:
        same = mir = 0
        for g in dbl:
            r = next(s for s in g if s[0].c == 0)
            b = next(s for s in g if s[0].c == 1)
            dr, db = swing_dir(r), swing_dir(b)
            same += dr == db
            mir += (mirror[dr] == db and dr != db)
        f["dbl_same_dir"] = same / len(dbl)
        f["dbl_mirrored"] = mir / len(dbl)
        f["dbl_on_whole_beat"] = sum(abs((g[0][0].b - m.get("grid_phase", 0)) % 1.0) < 0.03
                                     or abs((g[0][0].b - m.get("grid_phase", 0)) % 1.0) > 0.97 for g in dbl) / len(dbl)
    # runs of singles by the same hand
    seq = [g[0][0].c if len({s[0].c for s in g}) == 1 else 2 for _, g in sorted(by_t.items())]
    pairs = [(a, b) for a, b in zip(seq, seq[1:]) if a != 2 and b != 2]
    if pairs:
        f["same_hand_next"] = sum(a == b for a, b in pairs) / len(pairs)
    # hand travel between swings, and turn angles
    travel, angles, big = [], [], 0
    for c in (0, 1):
        hand = [s for s in sws if s[0].c == c]
        for p, q in zip(hand, hand[1:]):
            if q[0].t - p[0].t > 2.0:
                continue
            d = math.hypot(q[0].x - p[0].x, q[0].y - p[0].y)
            travel.append(d)
            big += d >= 2.5
            dp, dq = swing_dir(p), swing_dir(q)
            if dp != 8 and dq != 8:
                (x0, y0), (x1, y1) = DIR_VEC[dp], DIR_VEC[dq]
                cos = (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1))
                angles.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    if travel:
        f["hand_travel_mean"] = sum(travel) / len(travel)
        f["hand_jump_frac"] = big / len(travel)
        f["hand_stays_frac"] = sum(d == 0 for d in travel) / len(travel)
    if angles:
        f["turn_180_frac"] = sum(a > 170 for a in angles) / len(angles)
        f["turn_135_frac"] = sum(120 < a <= 170 for a in angles) / len(angles)
        f["turn_90_or_less_frac"] = sum(a <= 100 for a in angles) / len(angles)
    # where the cut starts: e.g. a down cut in the bottom row, an up cut in the top row
    f["down_in_bottom_row"] = sum(n.d == 1 and n.y == 0 for n in notes) / max(sum(n.d == 1 for n in notes), 1)
    f["up_in_bottom_row"] = sum(n.d == 0 and n.y == 0 for n in notes) / max(sum(n.d == 0 for n in notes), 1)
    # variety: how many different (hand, spot, direction) blocks, and how unpredictable the sequence is
    cubes = Counter((n.c, n.x, n.y, n.d) for n in notes)
    f["cube_kinds"] = len(cubes)
    f["cube_entropy_bits"] = entropy(cubes)
    tri = Counter()
    for c in (0, 1):
        hand = [(n.x, n.y, n.d) for n in notes if n.c == c]
        tri.update(zip(hand, hand[1:], hand[2:]))
    f["hand_trigram_entropy_bits"] = entropy(tri)
    # rhythm: gaps between hit moments, in beats
    ts = sorted({round(n.b, 3) for n in notes})
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    if gaps:
        for name, lo, hi in (("quarter", 0.0, 0.3), ("half", 0.3, 0.6), ("one", 0.6, 1.2), ("two", 1.2, 2.4), ("long", 2.4, 1e9)):
            f[f"gap_{name}_beat"] = sum(lo < g <= hi for g in gaps) / len(gaps)
        f["rests_over_4_beats_per_min"] = sum(g > 4 for g in gaps) / dur_min
    # dynamics: how much the density changes through the song (8-beat windows)
    win = Counter(int(n.b // 8) for n in notes)
    counts = [win.get(k, 0) for k in range(min(win), max(win) + 1)]
    mean = sum(counts) / len(counts)
    f["density_variation"] = (sum((c - mean) ** 2 for c in counts) / len(counts)) ** 0.5 / mean if mean else 0
    return f


def collect(folder: Path, generated: bool) -> dict:
    out: dict = {d: [] for d in DIFFS}
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir():
            continue
        try:
            song = load_song(sub)
        except Exception:  # noqa: BLE001
            continue
        for lvl in song.levels:
            if lvl.characteristic != "Standard" or lvl.generated != generated or lvl.difficulty not in out:
                continue
            f = features(song, lvl)
            if f:
                f["_song"] = sub.name
                out[lvl.difficulty].append(f)
    return out


def build_args(sub: Path, song, a) -> dict:
    """What create_song.py builds a song's levels with, from the song's audio analysis `a` and what is saved
    with it (as build_into reads them for --into): the beat grid of its human levels (human_grid), else its
    own grid; its saved moves, lyrics, type of music and instrumental mark; the lyrics moved as its audio
    was. Like a new song's, all five levels are made at once and finished into an even ladder. (Until 1.9.1
    --simulate built every song with no lyrics, type of music, instrumental mark, lyrics move or own grid:
    a change to hooks, shouts, sung endings or voice arcs showed no difference under it.)"""
    import create_song as C
    grid = C.human_grid(song, a)
    own_grid = song if grid is None and abs(song.song_offset) < 1e-6 and \
        (song.regions or not any(lv.bpm_changes for lv in song.levels)) else False
    lyr_shift = C.lyrics_shift(sub, None)
    return dict(bpm=song.bpm, title=song.title, artist=song.artist, a=a,
                choreo=C.shift_moves(C.song_moves(sub, None), C.moves_shift(sub, None)),
                lyrics=C.shift_lyrics(C.song_lyrics(sub, None), lyr_shift),
                saved_lyrics_move=0.0 if lyr_shift else C.audio_prep_shift(sub),
                beats_override=grid, music_type=C.song_music_type(sub, None),
                instrumental=C.song_instrumental(sub, False), on_grid=own_grid, finish_ladder=True, info={})


def simulate(folder: Path, limit: int, seed: int, built: list | None = None) -> dict:
    """Build all five levels for each song in memory (nothing is written) and measure them: built as
    create_song.py builds them (build_args). A song with no saved lyrics is built without them. `built`:
    each song built goes into it as (name, built with lyrics?)."""
    import audio as A
    import create_song as C
    out: dict = {d: [] for d in DIFFS}
    done = 0
    for sub in sorted(folder.iterdir()):
        if done >= limit or not sub.is_dir():
            continue
        try:
            song = load_song(sub)
            if not (sub / song.song_file).exists():          # (any format: a v4 song's tempo regions give its grid)
                continue
            a = A.analyze(sub / song.song_file)
            kw = build_args(sub, song, a)
            _, _, _, gsong, levels = C.build_levels(sub / song.song_file, list(DIFFS), seed=seed, **kw)
        except (Exception, SystemExit) as e:  # noqa: BLE001  (a song's saved file create_song refuses: that song only)
            print(f"skip {sub.name}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        done += 1
        if built is not None:
            built.append((sub.name, kw["lyrics"] is not None))
        for d, lv in levels.items():
            f = features(gsong, lv)
            if f:
                f["_song"] = sub.name
                out[d].append(f)
    return out


def ref_key(refs: list[str]) -> dict:
    """What the reference measurements depend on: the --ref folders, their songs' .dat files (name, size, time
    changed) and the code that measures them (this tool, metrics.py and bsmap.py). A cache made with another
    is measured again (until 1.9.1 a cache was used whatever --ref folders were given and whatever the
    features were by then)."""
    files = hashlib.sha256()
    for r in refs:
        for p in sorted(Path(r).rglob("*.dat")):
            st = p.stat()
            files.update(f"{p.relative_to(r).as_posix()}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    code = hashlib.sha256()
    for p in (Path(__file__).resolve(), SCRIPTS / "metrics.py", SCRIPTS / "bsmap.py"):
        code.update(p.read_bytes())
    return {"refs": [str(Path(r).resolve()) for r in refs], "files": files.hexdigest(), "code": code.hexdigest()}


def cached_ref(cache: Path, key: dict) -> dict | None:
    """The reference measurements kept in `cache` when they were taken with `key` (ref_key); else None, and
    why it is measured again is said."""
    try:
        kept = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = None
    old = kept.get("key") if isinstance(kept, dict) and isinstance(kept.get("ref"), dict) else None
    why = ("it was made before 1.9.1 (it says nothing of what it measured)" if not isinstance(old, dict) else
           "it was made for other --ref folders" if old.get("refs") != key["refs"] else
           "the reference songs changed since" if old.get("files") != key["files"] else
           "the measuring code changed since" if old.get("code") != key["code"] else "")
    if why:
        print(f"reference cache {cache}: {why}: measured again", file=sys.stderr)
        return None
    return kept["ref"]


def pct(vals, p):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(p * (len(vals) - 1) + 0.5))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, action="append", help="folder of human-made song folders (repeatable)")
    ap.add_argument("--gen", required=True, help="folder of song folders holding generated levels")
    ap.add_argument("--json")
    ap.add_argument("--all", action="store_true", help="print every feature, not only the ones outside the range")
    ap.add_argument("--simulate", type=int, metavar="N", help="instead of reading generated levels, build all five "
                    "levels in memory for the first N songs of --gen (nothing is written)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ref-cache", help="file to keep the reference measurements in between runs")
    args = ap.parse_args(argv)
    cache = Path(args.ref_cache) if args.ref_cache else None
    key = ref_key(args.ref) if cache else None
    ref = cached_ref(cache, key) if cache and cache.exists() else None
    if ref is None:
        ref = {d: [] for d in DIFFS}
        for r in args.ref:
            for d, v in collect(Path(r), False).items():
                ref[d] += v
        if cache:
            cache.write_text(json.dumps({"key": key, "ref": ref}), encoding="utf-8")
    built: list = []
    gen = simulate(Path(args.gen), args.simulate, args.seed, built) if args.simulate else collect(Path(args.gen), True)
    unlyriced = [name for name, lyrics in built if not lyrics]
    if unlyriced:
        print(f"--simulate: {len(unlyriced)} of the {len(built)} songs built have no lyrics saved with them "
              "(.bsmapper/lyrics.lrc) and were built without: their levels have no hooks, shouts, sung endings, voice "
              "arcs or dances on the words, as a song create_song builds with no --lyrics")
        print("built without lyrics: " + ", ".join(unlyriced), file=sys.stderr)
    report = {}
    for d in DIFFS:
        if not gen[d] or not ref[d]:
            continue
        print(f"\n== {d}: {len(ref[d])} human levels, {len(gen[d])} generated")
        print(f"   {'feature':28} {'human median (p10-p90)':>30}   generated median (p10-p90)")
        keys = sorted({k for f in ref[d] for k in f if not k.startswith("_")})
        report[d] = {}
        for k in keys:
            rv = [f[k] for f in ref[d] if k in f]
            gv = [f[k] for f in gen[d] if k in f]
            if not rv or not gv:
                continue
            lo, mid, hi = pct(rv, 0.1), median(rv), pct(rv, 0.9)
            g = median(gv)
            span = max(hi - lo, 1e-9)
            off = (g - hi) / span if g > hi else (g - lo) / span if g < lo else 0.0
            report[d][k] = {"human": [lo, mid, hi], "generated": [pct(gv, 0.1), g, pct(gv, 0.9)], "off": round(off, 2)}
            if off or args.all:
                mark = "HIGH" if off > 0 else "LOW " if off < 0 else "    "
                print(f"   {k:28} {mid:10.3f} ({lo:8.3f}-{hi:8.3f})   {g:8.3f} ({pct(gv, 0.1):8.3f}-{pct(gv, 0.9):8.3f})  {mark} {off:+.1f}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
