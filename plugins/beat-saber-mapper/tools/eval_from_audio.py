"""Make levels from audio alone and compare them with the human levels (read-only).

For every song, create_song.build_levels() gets only the audio file. Each
generated level is compared with the human level of the same difficulty:
  - timing: share of generated swings within 50 ms of a human swing (precision)
    and share of human swings matched (recall), any hand
  - density, flow breaks, errors (check.py), and the difficulty model's rating
A naive baseline (strongest onsets, alternating hands, down/up, fixed spots) is
scored the same way.

    python tools/eval_from_audio.py <CustomLevels folder> [--limit N]
"""
import argparse
import sys
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "skills" / "beat-saber-difficulties" / "scripts"))
import audio as A  # noqa: E402
from bsmap import DIFF_RANK, Level, Note, load_song  # noqa: E402
from check import check_level  # noqa: E402
from create_song import build_levels  # noqa: E402
from difficulty import RANK, score  # noqa: E402
from generate import load_stats  # noqa: E402
from metrics import level_metrics, swings  # noqa: E402


def match(a_times, b_times, tol=0.05):
    b = np.sort(np.array(b_times))
    if len(a_times) == 0 or len(b) == 0:
        return 0.0
    a = np.array(a_times)
    i = np.searchsorted(b, a)
    d = np.minimum(np.abs(b[np.clip(i, 0, len(b) - 1)] - a), np.abs(b[np.clip(i - 1, 0, len(b) - 1)] - a))
    return float((d <= tol).mean())


def naive(a: A.Audio, count: int, bpm: float) -> list[Note]:
    on = [t for t in a.onsets if t > 1.5]
    on = sorted(on, key=lambda t: -a.strength(t))[:count]
    out = []
    for i, t in enumerate(sorted(on)):
        c = i % 2
        d = 1 if (i // 2) % 2 == 0 else 0
        out.append(Note(t * bpm / 60, 1 if c == 0 else 2, 0, c, d, 0, t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("levels_dir")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    stats = load_stats()
    rows = []
    folders = sorted(p for p in Path(args.levels_dir).iterdir() if p.is_dir())
    for f in folders[: args.limit] if args.limit else folders:
        try:
            s = load_song(f)
        except Exception:
            continue
        human = {l.difficulty: l for l in s.levels if l.characteristic == "Standard" and l.notes and not l.generated}
        if not human or not (f / s.song_file).exists():
            continue
        a = A.analyze(f / s.song_file)
        _, bpm, beats, gsong, levels = build_levels(f / s.song_file, list(human), stats=stats, a=a)
        for d, h in human.items():
            g = levels[d]
            ht = [sw[0].t + s.song_offset for sw in swings(h.notes)]
            gt = [sw[0].t for sw in swings(g.notes)]
            nv = Level(d, "Standard", "naive", "2.6.0", g.njs, g.offset, naive(a, len(gt), bpm), [], [])
            gsong.timeline(nv)
            row = {"song": f.name, "diff": d}
            hm = level_metrics(s, h, a)
            for name, lv, tt in (("gen", g, gt), ("naive", nv, [sw[0].t for sw in swings(nv.notes)])):
                r = check_level(gsong, lv, stats, a)
                m = r["metrics"]
                row[f"{name}_precision"] = match(tt, ht)
                row[f"{name}_recall"] = match(ht, tt)
                row[f"{name}_sps"] = m.get("sps", 0)
                row[f"{name}_flow"] = m.get("parity_breaks_per100", 0)
                row[f"{name}_problems"] = len(r["problems"])
                row[f"{name}_rating"] = score(m) or 0
            row["human_sps"] = hm["sps"]
            row["human_rating"] = score(hm) or 0
            rows.append(row)
        print(f"{f.name[:40]:40} " + "  ".join(f"{r['diff']}: {r['gen_precision']:.0%}/{r['naive_precision']:.0%}" for r in rows if r["song"] == f.name),
              file=sys.stderr)

    print(f"\n{len(rows)} human levels in {len({r['song'] for r in rows})} songs")
    for d in ("Easy", "Normal", "Hard", "Expert", "ExpertPlus", "all"):
        rs = [r for r in rows if d == "all" or r["diff"] == d]
        if not rs:
            continue
        print(f"\n  {d} ({len(rs)})")
        for k, label in (("precision", "generated swings on a human swing"), ("recall", "human swings matched")):
            print(f"    {label:36} generated {median(r['gen_'+k] for r in rs):5.0%}   naive {median(r['naive_'+k] for r in rs):5.0%}")
        print(f"    {'swings/s':36} generated {median(r['gen_sps'] for r in rs):5.2f}   naive {median(r['naive_sps'] for r in rs):5.2f}   human {median(r['human_sps'] for r in rs):5.2f}")
        print(f"    {'flow breaks /100':36} generated {median(r['gen_flow'] for r in rs):5.1f}   naive {median(r['naive_flow'] for r in rs):5.1f}")
        print(f"    {'levels with errors':36} generated {sum(r['gen_problems']>0 for r in rs):5}   naive {sum(r['naive_problems']>0 for r in rs):5}")
        print(f"    {'difficulty rating (1=Easy..5=E+)':36} generated {median(r['gen_rating'] for r in rs):5.2f}   human {median(r['human_rating'] for r in rs):5.2f}")
    # are the generated levels of each song in the right order?
    ok = tot = 0
    for sname in {r["song"] for r in rows}:
        rs = sorted((r for r in rows if r["song"] == sname), key=lambda r: RANK[r["diff"]])
        for x, y in zip(rs, rs[1:]):
            tot += 1
            ok += int(y["gen_rating"] > x["gen_rating"])
    print(f"\n  generated levels rated in the right order within a song: {ok}/{tot}")


if __name__ == "__main__":
    main()
