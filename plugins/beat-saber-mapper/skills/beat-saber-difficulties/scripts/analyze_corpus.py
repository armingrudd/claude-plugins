"""Learn difficulty rules from a folder of custom levels (and their audio).

Usage:
    python analyze_corpus.py <CustomLevels folder> --out <folder> [--no-audio]

Writes:
    <out>/levels.csv          one row per level (local only; names the songs)
    <out>/ladders.csv         each easier level against its song's hardest (local only; names the songs)
    <out>/corpus-stats.json   per-difficulty ranges + how human mappers make
                              easier levels from harder ones (no song names)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import DIFF_RANK, DIFFS, load_song  # noqa: E402
from metrics import grid_phase, level_metrics, metrical_weight, subdivision, swings, swing_dir  # noqa: E402


def quantiles(vals: list[float]) -> dict:
    v = sorted(x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not v:
        return {}

    def q(p):
        i = p * (len(v) - 1)
        lo, hi = math.floor(i), math.ceil(i)
        return v[lo] + (v[hi] - v[lo]) * (i - lo)

    return {"n": len(v), "p10": q(0.1), "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "p90": q(0.9)}


def ladder(song, low, top, audio):
    """Compare a human-made easier level with the same song's hardest level."""
    lo_sw, top_sw = swings(low.notes), swings(top.notes)
    if len(lo_sw) < 10 or len(top_sw) < 10:
        return None
    top_index: dict[tuple[int, int], list] = {}
    for s in top_sw:
        top_index.setdefault((s[0].c, round(s[0].b * 8)), []).append(s)
    matched_top = set()
    same_dir = matched = 0
    for s in lo_sw:
        cand = None
        for db in (0, -1, 1):
            cand = top_index.get((s[0].c, round(s[0].b * 8) + db))
            if cand:
                break
        if cand:
            matched += 1
            matched_top.add(id(cand[0][0]))
            if swing_dir(cand[0]) == swing_dir(s):
                same_dir += 1
    out = {
        "pair": f"{low.difficulty}<-{top.difficulty}",
        "low": low.difficulty,
        "top": top.difficulty,
        "sps_ratio": (len(lo_sw) / max(len(top_sw), 1)),
        "subset_frac": matched / len(lo_sw),
        "same_dir_frac": same_dir / matched if matched else None,
    }
    ph = grid_phase(top.notes)
    kept = [s for s in top_sw if id(s[0]) in matched_top]
    dropped = [s for s in top_sw if id(s[0]) not in matched_top]
    if kept and dropped:
        out["metric_kept"] = sum(metrical_weight(s[0].b, ph) for s in kept) / len(kept)
        out["metric_dropped"] = sum(metrical_weight(s[0].b, ph) for s in dropped) / len(dropped)
        # how often a hardest-level swing survives, depending on its neighbours:
        # isolated swings (far from the previous swing of either hand) vs crowded ones
        gaps = {}
        prev = None
        for s in top_sw:
            gaps[id(s[0])] = (s[0].t - prev) if prev is not None else 9.0
            prev = s[0].t
        iso = [s for s in top_sw if gaps[id(s[0])] >= 0.4]
        crowd = [s for s in top_sw if gaps[id(s[0])] < 0.25]
        if len(iso) >= 5:
            out["keep_rate_isolated"] = sum(id(s[0]) in matched_top for s in iso) / len(iso)
        if len(crowd) >= 5:
            out["keep_rate_crowded"] = sum(id(s[0]) in matched_top for s in crowd) / len(crowd)
        dbl = [s for i, s in enumerate(top_sw)
               if any(o[0].c != s[0].c and abs(o[0].t - s[0].t) <= 0.02 for o in top_sw[max(0, i - 2):i + 3])]
        if len(dbl) >= 5:
            out["keep_rate_double"] = sum(id(s[0]) in matched_top for s in dbl) / len(dbl)
        if audio is not None:
            off = song.song_offset
            out["onset_kept"] = sum(audio.percentile(s[0].t + off) for s in kept) / len(kept)
            out["onset_dropped"] = sum(audio.percentile(s[0].t + off) for s in dropped) / len(dropped)
        # keep rate by beat position
        for sub in ("1", "1/2", "1/4"):
            a = [s for s in top_sw if subdivision(s[0].b, ph) == sub]
            if len(a) >= 5:
                out[f"keep_rate_{sub}"] = sum(id(s[0]) in matched_top for s in a) / len(a)
    # does the easier level follow the harder one's busy/quiet sections? (8-beat windows)
    last = max(top.notes[-1].b, low.notes[-1].b)
    nwin = int(last // 8) + 1
    tc = [0] * nwin
    lc = [0] * nwin
    for s in top_sw:
        tc[int(s[0].b // 8)] += 1
    for s in lo_sw:
        lc[int(s[0].b // 8)] += 1
    xs = [math.log1p(v) for v in tc]
    ys = [math.log1p(v) for v in lc]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    if vx > 0:
        out["density_slope"] = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx
    out["empty_windows_low"] = sum(1 for a, b in zip(tc, lc) if a > 0 and b == 0) / max(sum(1 for a in tc if a > 0), 1)
    return out


MIRROR_DIR = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}


def new_patterns():
    return {"pos": [[[[0] * 3 for _ in range(4)] for _ in range(9)] for _ in range(2)],  # [c][d][x][y]
            "trans": [[0] * 9 for _ in range(9)],     # same hand, mirrored to the left hand: [prev d][d]
            "singles": 0, "same_hand": 0, "doubles": 0, "mirrored_doubles": 0}


def add_patterns(pt, lvl):
    sws = swings(lvl.notes)
    for s in sws:
        n = s[0]
        d = swing_dir(s)
        if 0 <= n.x <= 3 and 0 <= n.y <= 2:
            pt["pos"][n.c][d][n.x][n.y] += 1
    for c in (0, 1):
        hand = [s for s in sws if s[0].c == c]
        for a, b in zip(hand, hand[1:]):
            if b[0].t - a[0].t > 2.0:
                continue
            da, db = swing_dir(a), swing_dir(b)
            if c == 1:
                da, db = MIRROR_DIR[da], MIRROR_DIR[db]
            pt["trans"][da][db] += 1
    prev_single = None
    i = 0
    while i < len(sws):
        s = sws[i]
        if i + 1 < len(sws) and sws[i + 1][0].c != s[0].c and abs(sws[i + 1][0].t - s[0].t) <= 0.02:
            r, b = (s, sws[i + 1]) if s[0].c == 0 else (sws[i + 1], s)
            pt["doubles"] += 1
            if b[0].x == 3 - r[0].x and b[0].y == r[0].y and swing_dir(b) == MIRROR_DIR[swing_dir(r)]:
                pt["mirrored_doubles"] += 1
            prev_single = None
            i += 2
            continue
        if prev_single is not None and s[0].t - prev_single[0].t < 2.0:
            pt["singles"] += 1
            pt["same_hand"] += int(prev_single[0].c == s[0].c)
        prev_single = s
        i += 1


# ---------------------------------------------------------------------------
# idioms: the short patterns and two-hand shapes that many different songs share
# ---------------------------------------------------------------------------
IDIOM_LEN = 4            # hit moments per idiom
IDIOM_MIN_SONGS = 4      # an idiom must appear in this many different songs (so it is common
                         # mapping vocabulary, not one song's sequence)
IDIOMS_KEPT = 80
SHAPES_KEPT = 60


def _mirror_cube(q):
    c, x, y, d = q
    return (1 - c, 3 - x, y, MIRROR_DIR[d])


def moments_of(lvl) -> list[tuple[float, tuple]]:
    """(beat, blocks) per hit moment; blocks = ((c, x, y, d), ...) sorted by hand. Moments with
    dots, stacks or more than one block per hand come out as None (they break a sequence)."""
    out, cur = [], []
    for n in sorted(lvl.notes, key=lambda n: n.t):
        if cur and n.t - cur[0].t > 0.02:
            out.append(cur)
            cur = []
        cur.append(n)
    if cur:
        out.append(cur)
    res = []
    for g in out:
        ok = len(g) <= 2 and len({n.c for n in g}) == len(g) and all(n.d != 8 and 0 <= n.x <= 3 and 0 <= n.y <= 2 for n in g)
        res.append((g[0].b, tuple(sorted((n.c, n.x, n.y, n.d) for n in g)) if ok else None))
    return res


def add_idioms(store: dict, lvl, song_name: str):
    ms = moments_of(lvl)
    for b, m in ms:
        if m is not None and len(m) == 2:
            canon = min(m, tuple(sorted(_mirror_cube(q) for q in m)))
            e = store["shapes"].setdefault(canon, [0, set()])
            e[0] += 1
            e[1].add(song_name)
    for i in range(len(ms) - IDIOM_LEN + 1):
        win = ms[i:i + IDIOM_LEN]
        if any(m is None for _, m in win):
            continue
        if any(not (0.2 <= b1 - b0 <= 2.2) for (b0, _), (b1, _) in zip(win, win[1:])):
            continue
        seq = tuple(m for _, m in win)
        mir = tuple(tuple(sorted(_mirror_cube(q) for q in m)) for m in seq)
        canon = min(seq, mir)
        e = store["idioms"].setdefault(canon, [0, set()])
        e[0] += 1
        e[1].add(song_name)


def top_idioms(store: dict) -> dict:
    """The most common idioms and two-hand shapes, as plain lists (no song names)."""
    def step(m):
        return {("L" if c == 0 else "R"): [x, y, d] for c, x, y, d in m}
    idioms = sorted(((n, len(s), k) for k, (n, s) in store["idioms"].items() if len(s) >= IDIOM_MIN_SONGS), reverse=True)
    shapes = sorted(((n, len(s), k) for k, (n, s) in store["shapes"].items() if len(s) >= IDIOM_MIN_SONGS), reverse=True)
    return {"idioms": [{"n": n, "songs": k, "steps": [step(m) for m in seq]} for n, k, seq in idioms[:IDIOMS_KEPT]],
            "shapes": [{"n": n, "songs": k, **step(m)} for n, k, m in shapes[:SHAPES_KEPT]]}


def numeric_keys(rows: list[dict], skip=()) -> list[str]:
    """The columns of rows that hold numbers (None where a row has none): those given ranges. Until 1.9.1 a
    text column (a level's characteristic) was taken for one and stopped every run."""
    keys = sorted({k for r in rows for k in r} - set(skip))
    return [k for k in keys
            if all(r.get(k) is None or (isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)) for r in rows)]


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("levels_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    audio_mod = None
    if not args.no_audio:
        import audio as audio_mod  # noqa: F401

    rows, ladders = [], []
    patterns = {d: new_patterns() for d in DIFFS}
    idiom_store = {d: {"idioms": {}, "shapes": {}} for d in DIFFS}
    songs = 0
    for folder in sorted(Path(args.levels_dir).iterdir()):
        if not folder.is_dir():
            continue
        try:
            song = load_song(folder)
        except Exception as e:  # noqa: BLE001
            print(f"skip {folder.name}: {e}", file=sys.stderr)
            continue
        std = [lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and not lv.generated]
        if not std:
            continue
        songs += 1
        aud = None
        if audio_mod is not None and (folder / song.song_file).exists():
            try:
                aud = audio_mod.analyze(folder / song.song_file)
            except Exception as e:  # noqa: BLE001
                print(f"no audio for {folder.name}: {e}", file=sys.stderr)
        for lv in std:
            m = level_metrics(song, lv, aud)
            m.update({"song": folder.name, "bpm": song.bpm})
            rows.append(m)
            if lv.difficulty in patterns:
                add_patterns(patterns[lv.difficulty], lv)
                add_idioms(idiom_store[lv.difficulty], lv, folder.name)
        std.sort(key=lambda lv: DIFF_RANK.get(lv.difficulty, 0))
        top = std[-1]
        for lv in std[:-1]:
            r = ladder(song, lv, top, aud)
            if r:
                r["song"] = folder.name
                ladders.append(r)
        print(f"{folder.name}: {', '.join(lv.difficulty for lv in std)}", file=sys.stderr)

    keys = sorted({k for r in rows for k in r})
    with open(out / "levels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(out / "ladders.csv", "w", newline="", encoding="utf-8") as f:
        lk = sorted({k for r in ladders for k in r})
        w = csv.DictWriter(f, fieldnames=lk)
        w.writeheader()
        w.writerows(ladders)

    numeric = numeric_keys(rows, ("song", "difficulty", "version"))
    per_diff = {}
    for d in DIFFS:
        rs = [r for r in rows if r["difficulty"] == d]
        if rs:
            per_diff[d] = {k: quantiles([r.get(k) for r in rs]) for k in numeric}
    per_pair = {}
    for d in DIFFS:
        rs = [r for r in ladders if r["low"] == d]
        if rs:
            lk = numeric_keys(rs, ("pair", "low", "top", "song"))
            per_pair[d] = {k: quantiles([r.get(k) for r in rs]) for k in lk}
    stats = {
        "source": "Hand-made levels: the songs folder given (custom maps, plus any official maps unpacked into it) (aggregate numbers only)",
        "songs": songs,
        "levels": len(rows),
        "levels_per_difficulty": {d: sum(r["difficulty"] == d for r in rows) for d in DIFFS},
        "difficulty": per_diff,
        "ladder_lower_vs_hardest": per_pair,
        # counts over all levels of each difficulty: where notes go, which direction follows which
        "patterns": patterns,
        # short patterns and two-hand shapes shared by many songs (the common mapping vocabulary)
        "idioms": {d: top_idioms(idiom_store[d]) for d in DIFFS},
    }
    # compact: plugin directories hold text files over 256 KiB for a manual review
    (out / "corpus-stats.json").write_text(json.dumps(stats, separators=(",", ":")), encoding="utf-8")
    print(f"{songs} songs, {len(rows)} levels, {len(ladders)} ladder pairs -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
