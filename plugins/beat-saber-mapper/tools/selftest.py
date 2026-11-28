"""Quick self-test: build a whole song from a synthetic drum track and check every level.

    python tools/selftest.py

Makes 70 seconds of a simple beat (bass drum, snare, hi-hat and a held tone) in a temporary
folder, runs create_song.py on it, and checks the result the way check.py does, plus the rules
this tool promises: no problems, hits on the beat, down cuts in the bottom row, no top row on
Easy/Normal, levels in order of difficulty. Uses no real music. Exit code 1 on any failure.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parent.parent / "skills" / "beat-saber-difficulties" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import check  # noqa: E402
import create_song  # noqa: E402
from bsmap import DIFFS, load_song  # noqa: E402

BPM, SECONDS, SR = 120.0, 70, 44100


def drum_track() -> np.ndarray:
    rng = np.random.default_rng(3)
    y = np.zeros(SECONDS * SR, dtype=np.float32)
    beat = 60.0 / BPM

    def add(t, sound):
        i = int(t * SR)
        seg = sound[:max(0, len(y) - i)]
        y[i:i + len(seg)] += seg
    tt = np.arange(int(0.25 * SR)) / SR
    kick = (np.sin(2 * np.pi * (110 * np.exp(-tt * 18) + 45) * tt) * np.exp(-tt * 14)).astype(np.float32)
    snare = (rng.standard_normal(len(tt)) * np.exp(-tt * 22) * 0.5).astype(np.float32)
    hat = (rng.standard_normal(int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / SR * 90) * 0.2).astype(np.float32)
    n_beats = int(SECONDS / beat) - 4
    for b in range(4, n_beats):
        section = (b // 16) % 4                              # quiet, normal, busy, normal
        t = b * beat
        if b % 2 == 0:
            add(t, kick)
        elif section != 0:
            add(t, snare)
        if section == 2:
            add(t + beat / 2, hat)
            if b % 4 == 3:
                add(t + beat / 4, hat)
        if b % 8 == 0:                                       # a tone held for two beats
            n = int(2 * beat * SR)
            env = np.minimum(1.0, np.arange(n) / 500.0) * 0.25
            add(t, (np.sin(2 * np.pi * 440 * np.arange(n) / SR) * env).astype(np.float32))
    return y / max(1.0, float(np.abs(y).max()))


def main() -> int:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return 0
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "Self Test - Drum Loop.wav"
        sf.write(str(wav), drum_track(), SR)
        out = Path(tmp) / "out"
        out.mkdir()
        create_song.main([str(wav), "--out", str(out), "--seed", "1"])
        folder = next(out.iterdir())
        song = load_song(folder)
        if not (min(abs(song.bpm - BPM), abs(song.bpm - BPM * 2), abs(song.bpm - BPM / 2)) < 1.5):
            fails.append(f"tempo {song.bpm} (the track is {BPM})")
        stats = json.loads(check.STATS_PATH.read_text(encoding="utf-8"))
        import audio
        a = audio.analyze(folder / song.song_file)
        prev_sps = 0.0
        for d in DIFFS:
            lv = next((x for x in song.levels if x.difficulty == d), None)
            if lv is None:
                fails.append(f"{d}: missing")
                continue
            r = check.check_level(song, lv, stats, a)
            m = r["metrics"]
            for p in r["problems"]:
                fails.append(f"{d}: {p}")
            notes = lv.notes
            downs = [n for n in notes if n.d == 1]
            if d != "ExpertPlus" and downs and sum(n.y == 0 for n in downs) / len(downs) < (0.7 if d == "Expert" else 0.9):
                fails.append(f"{d}: only {sum(n.y == 0 for n in downs) / len(downs):.0%} of down cuts in the bottom row")
            if d in ("Easy", "Normal") and any(n.y == 2 for n in notes):
                fails.append(f"{d}: cubes in the top row")
            if d in ("Easy", "Normal") and any(n.x == (3 if n.c == 0 else 0) for n in notes):
                fails.append(f"{d}: a hand in the far lane")
            if m.get("onset_hit_frac", 1) < 0.85:
                fails.append(f"{d}: only {m['onset_hit_frac']:.0%} of swings on a sound")
            if m.get("parity_breaks_per100", 0) > 12:
                fails.append(f"{d}: {m['parity_breaks_per100']:.1f} flow breaks per 100 swings")
            import elements as E
            from bsmap import parse_beatmap
            v4 = E.beatmap_v4(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []))
            _, n4, b4, w4, a4, c4, _ = parse_beatmap(json.loads(json.dumps(v4)))
            cube = lambda n: (round(n.b, 3), n.x, n.y, n.c, n.d)  # noqa: E731
            wall = lambda w: (round(w.b, 3), w.x, w.y, round(w.d, 3), w.w, w.h)  # noqa: E731
            if (sorted(map(cube, n4)) != sorted(map(cube, notes)) or sorted(map(wall, w4)) != sorted(map(wall, lv.walls))
                    or len(b4) != len(lv.bombs) or a4 != lv.arcs or c4 != lv.chains):
                fails.append(f"{d}: written as a v4 level file and read back, it is not the same level")
            if m.get("sps", 0) <= prev_sps:
                fails.append(f"{d}: not denser than the level below ({m.get('sps', 0):.2f} swings/s)")
            prev_sps = m.get("sps", 0)
            print(f"{d:10} {len(notes):4} notes  {m.get('sps', 0):.2f} swings/s  on a sound {m.get('onset_hit_frac', 0):.0%}  "
                  f"arcs {lv.arcs} chains {lv.chains} bombs {len(lv.bombs)} walls {len(lv.walls)}")
        # the same song in the other two formats: the same cubes, and nothing for the checker to complain about
        base = {lv.difficulty: sorted((round(n.t, 3), n.x, n.y, n.c, n.d) for n in lv.notes) for lv in song.levels}
        for fmt in ("v2", "v4"):
            out2 = Path(tmp) / fmt
            out2.mkdir()
            create_song.main([str(wav), "--out", str(out2), "--seed", "1", "--format", fmt])
            other = load_song(next(out2.iterdir()))
            got = {lv.difficulty: sorted((round(n.t, 3), n.x, n.y, n.c, n.d) for n in lv.notes) for lv in other.levels}
            if got != base:
                fails.append(f"format {fmt}: the cubes differ from the v3 song")
            want_major = fmt[1]
            if any(not lv.version.startswith(want_major) for lv in other.levels) or other.info_version.startswith("4") != (fmt == "v4"):
                fails.append(f"format {fmt}: files were written in another format")
            if fmt == "v2" and any(lv.arcs or lv.chains for lv in other.levels):
                fails.append("format v2: arcs or chains were written")
            if fmt == "v4" and not (other.regions and (other.folder / "Lightshow.dat").exists()):
                fails.append("format v4: tempo regions or the lightshow file are missing")
            if check.main([str(other.folder), "--json"]) != 0:
                fails.append(f"format {fmt}: check.py reports problems")
            print(f"format {fmt}: {len(other.levels)} levels read back")
        # a song that only has Normal and Expert gets the three missing levels, easier and harder, in order
        part = Path(tmp) / "part"
        part.mkdir()
        create_song.main([str(wav), "--out", str(part), "--seed", "1", "--difficulties", "Normal,Expert"])
        pf = next(part.iterdir())
        create_song.main(["--into", str(pf)])
        import difficulty
        from metrics import level_metrics
        filled = load_song(pf)
        have = {lv.difficulty: difficulty.score(level_metrics(filled, lv)) for lv in filled.levels}
        if sorted(have, key=DIFFS.index) != list(DIFFS):
            fails.append(f"filling a song: it has {sorted(have)} instead of all five levels")
        else:
            rates = [have[d] for d in DIFFS]
            if any(b <= a for a, b in zip(rates, rates[1:])):
                fails.append("filling a song: the levels do not rate in order: " + ", ".join(f"{r:.2f}" for r in rates))
            print("filled song rates:", ", ".join(f"{d} {have[d]:.2f}" for d in DIFFS))
    for f in fails:
        print("FAIL:", f)
    print("self-test", "FAILED" if fails else "passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
