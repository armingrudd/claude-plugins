"""Compare generated levels with human-made ones (development tool, read-only).

For every song (v2, v3 or v4) that has a hand-made easier level AND an
Expert/Expert+ level, build that easier level from the hardest one with the
generator (it never sees the human version) and measure how close it gets. A
naive baseline (keep every n-th swing, directions unchanged) is scored the
same way. The easier level is built as generate.py builds it (build_level):
its note speed no faster than a harder level the song keeps, its blocks
tidied by the rules every generated level keeps, its reaction time in range.
(Until 1.9.1 a v4 song was skipped without a word, the build left those three
steps out, and the summary stopped with an error when a measure had no value,
as the onset hits have none with --no-audio: it shows "-" now.)

Usage:
    python tools/evaluate.py <CustomLevels folder> [--no-audio] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "skills" / "beat-saber-difficulties" / "scripts"))
from bsmap import DIFF_RANK, Level, Note, load_song, njs_in_range, offset_for_reaction, reaction_in_range  # noqa: E402
from check import check_level  # noqa: E402
from generate import (choose_swings, choose_walls, load_stats, njs_of_next_easier, njs_of_next_harder, plan_notes,  # noqa: E402
                      targets_for, tidy_notes)
from metrics import level_metrics, swings  # noqa: E402


def timing_match(gen: list[Note], human: list[Note], tol_beats: float = 0.06):
    hs = swings(human)
    gs = swings(gen)
    hset = {}
    for s in hs:
        hset.setdefault(s[0].c, []).append(s[0].b)
    gset = {}
    for s in gs:
        gset.setdefault(s[0].c, []).append(s[0].b)

    def frac(a, b):
        hit = tot = 0
        for c, bs in a.items():
            other = sorted(b.get(c, []))
            for x in bs:
                tot += 1
                if any(abs(x - y) <= tol_beats for y in other):
                    hit += 1
        return hit / tot if tot else 0

    def frac_any(a, b):
        A = [x for v in a.values() for x in v]
        B = [x for v in b.values() for x in v]
        return sum(any(abs(x - y) <= tol_beats for y in B) for x in A) / len(A) if A else 0

    return {"precision": frac(gset, hset), "recall": frac(hset, gset), "precision_any_hand": frac_any(gset, hset)}


def naive(src: Level, count: int) -> list[Note]:
    sws = swings(src.notes)
    step = max(len(sws) / max(count, 1), 1)
    out, i = [], 0.0
    while int(i) < len(sws):
        h = sws[int(i)][0]
        out.append(Note(h.b, h.x, h.y, h.c, h.d, 0, h.t))
        i += step
    return out


def build_level(song, src: Level, d: str, stats: dict, aud, making=()) -> Level:
    """The level generate.py builds for difficulty d from src (generate.main, step for step): `making` are the
    levels it stands in for (the human ones measured), which a harder level's note speed is not taken from."""
    tg = targets_for(stats, d, level_metrics(song, src)["sps"], src.difficulty)
    notes = plan_notes(choose_swings(song, src, tg, aud), d, tg)
    above = njs_of_next_harder(song, d, making)
    njs = njs_in_range(d, tg["njs"], njs_of_next_easier(song, d, making), above)
    for n in notes:
        n.t = song.beat_to_sec(n.b, src.bpm_changes)
    notes = tidy_notes(notes, d, njs)
    walls = choose_walls(src, notes, d, tg)
    gen = Level(d, "Standard", "gen", src.version, njs, offset_for_reaction(song.bpm, njs, reaction_in_range(njs, tg["reaction_ms"])),
                notes, [], walls, bpm_changes=src.bpm_changes)
    song.timeline(gen)
    return gen


def mid(values) -> float | None:
    """The median of the values there are; None when there is none."""
    vs = [v for v in values if v is not None]
    return median(vs) if vs else None


def shown(v, form: str = "6.2f") -> str:
    """A measure as the summary shows it, "-" when there is none."""
    return f"{'-':>{form.split('.')[0]}}" if v is None else format(v, form)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("levels_dir")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--csv")
    args = ap.parse_args(argv)
    stats = load_stats()
    rows = []
    for folder in sorted(Path(args.levels_dir).iterdir()):
        if not folder.is_dir():
            continue
        try:
            song = load_song(folder)
        except Exception:  # noqa: BLE001
            continue
        std = sorted((lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and not lv.generated),
                     key=lambda lv: DIFF_RANK[lv.difficulty])
        if len(std) < 2 or std[-1].difficulty not in ("Expert", "ExpertPlus") \
                or std[-1].version.split(".")[0] not in ("2", "3", "4"):
            continue
        src = std[-1]
        aud = None
        if not args.no_audio and (folder / song.song_file).exists():
            import audio as audio_mod
            aud = audio_mod.analyze(folder / song.song_file)
        making = [lv.difficulty for lv in std[:-1] if lv.difficulty in ("Easy", "Normal", "Hard")]
        for human in std[:-1]:
            if human.difficulty not in ("Easy", "Normal", "Hard"):
                continue
            d = human.difficulty
            gen = build_level(song, src, d, stats, aud, making)
            base = Level(d, "Standard", "naive", src.version, human.njs, human.offset, naive(src, len(swings(gen.notes))), [], [],
                         bpm_changes=src.bpm_changes)
            song.timeline(base)
            hm = level_metrics(song, human, aud)
            row = {"song": folder.name, "difficulty": d, "human_sps": hm["sps"]}
            for name, lv in (("gen", gen), ("naive", base)):
                r = check_level(song, lv, stats, aud)
                m = r["metrics"]
                tm = timing_match(lv.notes, human.notes)
                row.update({
                    f"{name}_sps": m.get("sps"),
                    f"{name}_sps_err": abs(m.get("sps", 0) - hm["sps"]) / hm["sps"],
                    f"{name}_precision": tm["precision"],
                    f"{name}_recall": tm["recall"],
                    f"{name}_precision_any": tm["precision_any_hand"],
                    f"{name}_flow_breaks": m.get("parity_breaks_per100"),
                    f"{name}_onset_hit": m.get("onset_hit_frac"),
                    f"{name}_whole_beat": m.get("sub_1_frac"),
                    f"{name}_feels_like_ok": r["feels_like"] == d,
                    f"{name}_problems": len(r["problems"]),
                    f"{name}_warnings": len([w for w in r["warnings"] if w != r.get("feel_note") and w not in r.get("feel", [])])
                    + len(r.get("feel", [])),                # (each note as check.py listed them before 1.7.1)
                })
            row["human_flow_breaks"] = hm.get("parity_breaks_per100")
            row["human_onset_hit"] = hm.get("onset_hit_frac")
            row["human_whole_beat"] = hm.get("sub_1_frac")
            rows.append(row)
            print(f"{folder.name[:40]:40} {d:7} sps human {hm['sps']:.2f} gen {row['gen_sps']:.2f} | "
                  f"timing match gen {row['gen_precision']:.0%} naive {row['naive_precision']:.0%} | "
                  f"flow breaks gen {shown(row['gen_flow_breaks'], '.1f')} naive {shown(row['naive_flow_breaks'], '.1f')} "
                  f"human {shown(row['human_flow_breaks'], '.1f')} | "
                  f"problems gen {row['gen_problems']} naive {row['naive_problems']}", file=sys.stderr)
    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("\nSummary (median over levels):")
    for d in ("Easy", "Normal", "Hard", "all"):
        rs = [r for r in rows if d == "all" or r["difficulty"] == d]
        if not rs:
            continue
        print(f"\n  {d} ({len(rs)} levels)")
        for k in ("sps_err", "precision", "recall", "precision_any", "flow_breaks", "onset_hit", "whole_beat"):
            g = mid(r[f"gen_{k}"] for r in rs)
            n = mid(r[f"naive_{k}"] for r in rs)
            human = f"   human {shown(mid(r.get(f'human_{k}') for r in rs))}" if f"human_{k}" in rs[0] else ""
            print(f"    {k:15} generated {shown(g)}   naive {shown(n)}" + human)
        for k in ("feels_like_ok",):
            print(f"    {k:15} generated {sum(r['gen_'+k] for r in rs)/len(rs):6.0%}   naive {sum(r['naive_'+k] for r in rs)/len(rs):6.0%}")
        print(f"    {'with problems':15} generated {sum(r['gen_problems']>0 for r in rs):4}      naive {sum(r['naive_problems']>0 for r in rs):4}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
