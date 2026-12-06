"""The original's own kick drum, for the remix's heavy beat: the average of the original's kick hits where
it plays alone (no snare or clap with it), taken from the separated drums on the beat grid. The song is
on a click, so its hits average cleanly; the bleed of the band and bass under them cancels out.

    python hits.py "<project>" [--max-hits 96]

Writes work/hits/kick.wav (stereo float, starting 4 ms before the attack) and work/hits/kick.json, and
prints how many hits were averaged, how alike they are, where the kick's low band sits and how fast it
decays. With no clear kick (no drums, or a song without one), it says so; render.py then builds a kick
of its own, tuned to the key.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402

KPRE = 0.004


def band_energy(x, a, b, lo, hi):
    seg = x[max(0, a):max(0, b)]
    if len(seg) < 16:
        return 0.0
    y = C.filt(seg, "band" if lo else "low", [lo, hi] if lo else hi, 2)
    return float(np.mean(y ** 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--max-hits", type=int, default=96)
    a = ap.parse_args(argv)

    P = C.Project(a.project)
    A = C.read_json(P.need(P.analysis, "analyze.py"))
    grid = C.Grid(A["grid"])
    P.hits.mkdir(parents=True, exist_ok=True)
    info_path = P.hits / "kick.json"
    dpath = P.stem("drums")
    if dpath is None:
        C.write_json(info_path, dict(found=False, why="no drums part"))
        print("no separated drums: render.py will build a kick of its own")
        return
    D = C.load_audio(dpath).astype(np.float64)
    dm = D.mean(1)
    SR = C.SR
    beats = [b for bar in A["bars"] if bar.get("drums_on") for b in range(bar["k"], bar["k"] + grid.beats_per_bar)]
    rows = []
    for k in beats:
        t = float(grid.time(k))
        i = int(round(t * SR))
        n60 = int(0.06 * SR)
        if i - int(0.05 * SR) < 0 or i + n60 >= len(dm):
            continue
        lo = band_energy(dm, i, i + n60, 0, 120)
        lo_pre = band_energy(dm, i - int(0.05 * SR), i - int(0.005 * SR), 0, 120)
        sn = band_energy(dm, i, i + n60, 150, 400) + band_energy(dm, i, i + n60, 1500, 6000)
        rows.append((k, t, lo, lo_pre, sn))
    if len(rows) < 8:
        C.write_json(info_path, dict(found=False, why="too few beats with drums"))
        print("too few beats with drums: render.py will build a kick of its own")
        return
    lo = np.array([r[2] for r in rows])
    pre = np.array([r[3] for r in rows])
    sn = np.array([r[4] for r in rows])
    strong = lo > np.percentile(lo, 50)
    rise = lo > 4 * pre                                   # a hit starts here (6 dB over what rings before it)
    alone = sn / (lo + 1e-12)
    ok = strong & rise
    if ok.sum() < 8:
        C.write_json(info_path, dict(found=False, why="no clear kick hits"))
        print("no clear kick hits in the drums: render.py will build a kick of its own")
        return
    order = np.argsort(alone[ok])
    sel = [rows[i] for i in np.where(ok)[0][order[:min(a.max_hits, max(8, int(ok.sum() * 0.6)))]]]

    per = float(grid.period(sel[0][0]))
    L = int(min(per, 0.45) * SR)
    pre_n = int(KPRE * SR)

    def take(t, lag=0):
        i = int(round(t * SR)) - pre_n + lag
        return D[i:i + L]
    hits = [take(r[1]) for r in sel]
    avg = np.mean(hits, 0)
    low_avg = C.filt(avg.mean(1), "low", 200, 4, zero_phase=True)[:int(0.12 * SR)]
    lags = []
    for r in sel:                                         # align each hit to the average by its low band (+-3 ms)
        best, bl = -1e9, 0
        for lag in range(-int(0.003 * SR), int(0.003 * SR) + 1, 4):
            h = C.filt(take(r[1], lag).mean(1), "low", 200, 4, zero_phase=True)[:len(low_avg)]
            c = float(np.dot(h, low_avg))
            if c > best:
                best, bl = c, lag
        lags.append(bl)
    hits = [take(r[1], lg) for r, lg in zip(sel, lags)]
    kick = np.mean(hits, 0)
    n120 = int(0.12 * SR)
    cc = [float(np.corrcoef(h[:n120].mean(1), kick[:n120].mean(1))[0, 1]) for h in hits]
    fo = int(0.3 * L)
    kick[-fo:] *= (np.linspace(1, 0, fo) ** 2)[:, None]
    kick /= np.abs(kick).max() + 1e-12
    C.write_audio(P.hits / "kick.wav", kick)

    m = kick.mean(1)
    f, pxx = ss.welch(m, SR, nperseg=min(len(m), 8192))
    band = (f >= 35) & (f < 130)
    f_low = float(f[band][np.argmax(pxx[band])])
    env = np.abs(ss.hilbert(m))
    pk = int(np.argmax(env))
    t20 = float(np.argmax(env[pk:] < env[pk] * 0.1) / SR)
    info = dict(found=True, hits=len(hits), corr_median=round(float(np.median(cc)), 3), corr_min=round(float(np.min(cc)), 3),
                low_hz=round(f_low, 1), decay_20db_ms=round(1000 * t20, 1), pre_s=KPRE, length_s=round(L / SR, 3),
                beats=[int(r[0]) for r in sel])
    C.write_json(info_path, info)
    print(f"kick: {len(hits)} hits averaged (of {len(rows)} beats with drums); alike to the average: median "
          f"{info['corr_median']:.2f}, lowest {info['corr_min']:.2f}; low band at {f_low:.0f} Hz, 20 dB down after "
          f"{1000 * t20:.0f} ms -> {P.hits / 'kick.wav'}")
    if np.median(cc) < 0.6:
        print("  (the hits differ a lot: a live drummer or a busy part. The kick may sound smeared; render.py's "
              "kit.kick 'synth' builds one instead)")


if __name__ == "__main__":
    main()
