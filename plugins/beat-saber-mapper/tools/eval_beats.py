"""How well does the beat tracker find the grid human mappers used? (read-only)

For each song: estimated BPM vs the map's BPM (allowing x2 / x0.5), and the
share of the hardest human level's swings that land within 35 ms of the
tracked half-beat grid (vs the same for a random grid shift).

    python tools/eval_beats.py <CustomLevels folder>
"""
import sys
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "skills" / "beat-saber-difficulties" / "scripts"))
import audio as A  # noqa: E402
from bsmap import DIFF_RANK, load_song  # noqa: E402
from metrics import swings  # noqa: E402


def grid_fit(times, grid, tol=0.035):
    g = np.sort(grid)
    i = np.searchsorted(g, times)
    d = np.minimum(np.abs(g[np.clip(i, 0, len(g) - 1)] - times), np.abs(g[np.clip(i - 1, 0, len(g) - 1)] - times))
    return float((d <= tol).mean())


def main():
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) == 2 else 1)
    rows = []
    for f in sorted(Path(sys.argv[1]).iterdir()):
        try:
            s = load_song(f)
        except Exception:
            continue
        std = sorted((l for l in s.levels if l.characteristic == "Standard" and l.notes and not l.generated), key=lambda l: DIFF_RANK[l.difficulty])
        if not std or not (f / s.song_file).exists():
            continue
        a = A.analyze(f / s.song_file)
        bpm, beats = A.find_beats(a)
        half = np.sort(np.concatenate([beats, (beats[:-1] + beats[1:]) / 2]))
        t = np.array([sw[0].t + s.song_offset for sw in swings(std[-1].notes)])
        fit = grid_fit(t, half)
        rnd = np.mean([grid_fit(t, half + sh) for sh in np.linspace(0.05, 0.2, 4)])
        ratio = bpm / s.bpm
        cls = min((1, 2, 0.5, 1.5, 2 / 3), key=lambda c: abs(np.log(ratio / c)))
        ok = abs(np.log(ratio / cls)) < 0.02
        # which constant shift of the tracked grid would fit best? (diagnostic)
        p = 60.0 / bpm
        shifts = np.linspace(-p / 2, p / 2, 41)
        fits = [grid_fit(t, half + sh) for sh in shifts]
        best = shifts[int(np.argmax(fits))]
        on = np.mean([a.nearest_onset(x) <= 0.05 for x in t])
        rows.append((f.name, s.bpm, bpm, cls if ok else None, fit, rnd))
        print(f"{f.name[:42]:42} map {s.bpm:7.2f}  found {bpm:7.2f}  {'x'+str(round(cls,2)) if ok else 'MISS':6}  "
              f"on grid {fit:.0%} (shifted {rnd:.0%}) best shift {best*1000:+.0f} ms -> {max(fits):.0%}  notes on onsets {on:.0%}")
    same = sum(r[3] == 1 for r in rows)
    octave = sum(r[3] in (2, 0.5) for r in rows)
    print(f"\n{len(rows)} songs: tempo same as map {same}, double/half {octave}, other {len(rows)-same-octave}")
    print(f"human notes on the tracked half-beat grid: median {median(r[4] for r in rows):.0%} "
          f"(shifted grid {median(r[5] for r in rows):.0%})")


if __name__ == "__main__":
    main()
