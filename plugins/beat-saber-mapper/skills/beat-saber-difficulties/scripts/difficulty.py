"""Rate how hard a level is, on the scale Easy=1 ... Expert+=5.

The score is a linear model on a few measured features (density, the busiest stretch, the
fastest same-hand gap, reaction time, note speed, off-beat, diagonal and crossover shares, and
how far cuts turn away from swinging straight back), fitted on human-made levels whose mappers
labelled them (`fit`). It is used to order levels from
different maps of the same song (merge.py) and to sanity-check generated ones.

    python difficulty.py fit <levels.csv> [--out ../references/difficulty-model.json]
    python difficulty.py rate <song folder>
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import default_njs  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent.parent / "references" / "difficulty-model.json"
RANK = {"Easy": 1, "Normal": 2, "Hard": 3, "Expert": 4, "ExpertPlus": 5}
LABELS = {v: k for k, v in RANK.items()}


def features(m: dict) -> list[float] | None:
    try:
        sps = max(float(m["sps"]), 0.05)
        peak = max(float(m["peak_sps_4s"]), 0.05)
        gap = max(float(m["hand_gap_p5_s"]), 0.05)
        react = max(float(m["reaction_ms"]), 200.0)
        # (NJS 0: the game's default for the difficulty, as level_metrics measures it; until 1.9.1 taken as 10)
        njs = float(m["njs"]) or float(default_njs(m.get("difficulty") or ""))
        offbeat = float(m.get("sub_1/2_frac", 0) or 0) + float(m.get("sub_1/4_frac", 0) or 0)
        diag = float(m.get("diag_frac", 0) or 0)
        cross = float(m.get("lane_cross_frac", 0) or 0)
        turns = float(m.get("turn_deg", 0) or 0) / 90.0     # (wrist work: cuts turning away from straight back)
    except (KeyError, TypeError, ValueError):
        return None
    return [math.log(sps), math.log(peak), -math.log(gap), -math.log(react / 1000.0), njs / 10.0, offbeat, diag, cross, turns]


NAMES = ["log swings/s", "log busiest 4s", "-log fastest hand gap", "-log reaction", "njs/10", "off-beat share", "diagonal share",
         "crossover share", "turn strain"]


_MODEL: dict | None = None


def load_model() -> dict:
    """The rating model (references/difficulty-model.json), read once: the song builder rates
    levels many times while it tunes them."""
    global _MODEL
    if _MODEL is None:
        _MODEL = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    return _MODEL


CROSS = NAMES.index("crossover share")


def score(m: dict, model: dict | None = None) -> float | None:
    """The level's rating (1 = Easy ... 5 = Expert+) from its metrics (metrics.level_metrics). A One
    Saber level is rated without the crossover share (taken as the model's mean, so it adds nothing):
    metrics.py counts a blue block in the left two lanes as crossed arms, and with one saber every
    block is blue, so a third to almost half of a One Saber level would count as crossovers (human
    One Saber levels have 33-45% of their blocks there at every difficulty); one saber cannot cross."""
    model = model or load_model()
    f = features(m)
    if f is None:
        return None
    if m.get("characteristic") == "OneSaber":
        f[CROSS] = model["mean"][CROSS]
    z = [(x - mu) / sd for x, mu, sd in zip(f, model["mean"], model["std"])]
    return model["bias"] + sum(w * x for w, x in zip(model["weights"], z))


def label_for(s: float) -> str:
    return LABELS[min(5, max(1, int(round(s))))]


def _fit(rows):
    import numpy as np
    X = np.array([features(r) for r in rows], dtype=float)
    y = np.array([RANK[r["difficulty"]] for r in rows], dtype=float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    A = np.hstack([Z, np.ones((len(Z), 1))])
    lam = 1.0  # small ridge penalty: features are correlated
    w = np.linalg.solve(A.T @ A + lam * np.diag([1] * Z.shape[1] + [0]), A.T @ y)
    return {"weights": w[:-1].tolist(), "bias": float(w[-1]), "mean": mu.tolist(), "std": sd.tolist()}


def fit(levels_csv: str, out: Path):
    rows = [r for r in csv.DictReader(open(levels_csv, encoding="utf-8")) if r.get("difficulty") in RANK and features(r)]
    model = _fit(rows)
    # leave-one-song-out check: within each song, are the levels put in the right order?
    songs = sorted({r["song"] for r in rows})
    pairs = right = exact = n = 0
    for s in songs:
        train = [r for r in rows if r["song"] != s]
        test = [r for r in rows if r["song"] == s]
        mdl = _fit(train)
        sc = [(score(r, mdl), RANK[r["difficulty"]]) for r in test]
        for i in range(len(sc)):
            n += 1
            exact += int(min(5, max(1, round(sc[i][0]))) == sc[i][1])
            for j in range(i + 1, len(sc)):
                if sc[i][1] != sc[j][1]:
                    pairs += 1
                    right += int((sc[i][0] - sc[j][0]) * (sc[i][1] - sc[j][1]) > 0)
    model["features"] = NAMES
    model["validation"] = {"levels": n, "songs": len(songs), "same_song_order_correct": right / pairs if pairs else None,
                           "exact_label": exact / n if n else None, "method": "leave-one-song-out"}
    out.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(json.dumps(model["validation"], indent=1))
    for nm, w in sorted(zip(NAMES, model["weights"]), key=lambda t: -abs(t[1])):
        print(f"  {nm:24} {w:+.2f}")


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "fit":
        out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else MODEL_PATH
        fit(sys.argv[2], out)
    elif len(sys.argv) >= 3 and sys.argv[1] == "rate":
        from bsmap import DIFF_RANK, load_song
        from metrics import level_metrics
        song = load_song(sys.argv[2])
        for lv in sorted(song.levels, key=lambda l: DIFF_RANK.get(l.difficulty, 0)):
            if lv.characteristic in ("Standard", "OneSaber") and lv.notes:
                s = score(level_metrics(song, lv))
                name = lv.difficulty if lv.characteristic == "Standard" else f"{lv.difficulty} (One Saber)"
                if s is None:                       # (too few blocks for its measures; until 1.9.1 this stopped the run)
                    print(f"{name:21} not rated (too few blocks to measure how it plays)")
                    continue
                print(f"{name:21} rated {s:.2f} (plays like {label_for(s)})")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
