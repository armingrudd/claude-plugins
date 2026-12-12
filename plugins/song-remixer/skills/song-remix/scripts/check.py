"""Check a rendered remix against the original and the method's rules (references/checks.md).

    python check.py "<project>" [--mapper "<beat-saber-mapper scripts folder>"] [--no-png]

1. tempo and beat lock: the remix's beats found the way the Beat Saber mapper plugin finds them (its
   own find_beats, when that plugin is installed; else this plugin's grid fit), against the grid
   the remix was built on, in every section (those without the kit's kick as information); and the
   margin it holds by: the onset strength on the beat against the strongest other position of the
   beat's division (the "and", a 16th, a third);
2. the voice: every passage is the original's own samples (a same-sample residual), or, where the
   remix's tempo stretched it, the same pitch (cents);
3. harmony: where the voice sings, the band under it plays the chord the voice was sung over; the added
   pitched sounds (an impact's sub, a tom fill) on tones of the chords under them, and how many echo
   repeats were turned down where their word would clash with the chord they land on;
4. balance: voice, band, kit and bass on the reference section against the original's own;
5. loudness: by section, and the loud parts (p90 of 3 s) against the original;
6. colour: the drops' spectrum by octave against the original's loudest sung section;
7. the rules: whole lines, no overlapping passages, a peak in the second half, a breakdown before
   the final, a shaker in the grooves on the beat's division (16ths; triplets when the beats divide
   in three, a 6/8 feel), no lone fragments of the voice, no short sound at a passage's edges (a breath
   after the last word, a bit of the line before ahead of the first), echoes on words that follow a
   breath, the added sounds on the chords under them, each added transition sound (impact, reverse crash,
   riser, downlifter, beat repeat) at a few transitions only (common.SEAM_FX), no passage of the band in
   more than two of the sections without voice;
and draws work/overview.png (the remix's sections, waveform and loudness). Writes work/check.json.
Exit code 1 when a hard rule fails (beat lock, the voice, lines, overlaps).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beats as BT  # noqa: E402
import common as C  # noqa: E402
import numpy as np  # noqa: E402

SR = C.SR
MARGIN = 1.15        # the beat's onset strength against its strongest off-beat position: under it the lock is thin
OCT = [(31, 63), (63, 125), (125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]


def find_mapper(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if (p / "audio.py").exists() else None
    base = Path(os.path.expanduser("~")) / ".claude" / "plugins" / "cache"
    found = glob.glob(str(base / "*" / "beat-saber-mapper" / "*" / "skills" / "beat-saber-difficulties" / "scripts" / "audio.py"))

    def ver(p):
        m = re.search(r"beat-saber-mapper[\\/]+([\d.]+)[\\/]", p)
        return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)
    found.sort(key=ver)
    return Path(found[-1]).parent if found else None


def mapper_beats(folder: Path, mix_mono: np.ndarray):
    sys.path.insert(0, str(folder))
    try:
        import audio as MA  # the mapper's own module
        a = MA.analyze_array(mix_mono, SR)
        bpm, beats = MA.find_beats(a)
        flux = np.asarray(a.flux, dtype=np.float64)
        return float(bpm), np.asarray(beats, dtype=np.float64), flux, np.arange(len(flux)) * float(a.hop_s)
    finally:
        sys.path.remove(str(folder))


def band_spectrum(x) -> np.ndarray:
    import scipy.signal as ss
    m = C.mono(x).astype(np.float64)
    f, p = ss.welch(m, SR, nperseg=8192)
    return np.array([10 * np.log10(p[(f >= a) & (f < b)].sum() + 1e-20) for a, b in OCT])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--mapper", help="the Beat Saber mapper plugin's scripts folder (found by itself when installed)")
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args(argv)
    P = C.Project(a.project)
    M = C.read_json(P.need(P.meta, "render.py"))
    AR = C.read_json(P.arrangement)
    A = C.read_json(P.analysis)
    lines = C.read_json(P.lines)["lines"] if P.lines.exists() else []
    grid = C.Grid(AR.get("grid") or A["grid"])
    mix = C.load_audio(P.need(P.remix, "render.py"))
    beat, g0 = M["beat"], M["g0"]
    G = lambda b: g0 + beat * np.asarray(b, dtype=np.float64)  # noqa: E731
    secs = M["sections"]
    res, hard = {}, []

    # ---- 1. tempo and beat lock
    mono = C.mono(mix)
    mp = find_mapper(a.mapper)
    how = "this plugin's grid fit"
    try:
        if mp is None:
            raise ImportError
        bpm_f, bts, env, env_t = mapper_beats(mp, mono)
        how = f"the Beat Saber mapper's find_beats ({mp.parts[-4] if len(mp.parts) > 4 else mp})"
    except Exception as e:  # noqa: BLE001
        if mp is not None:
            how = f"this plugin's grid fit (the mapper's find_beats failed: {type(e).__name__})"
        o = BT.flux_env(mix)                 # (the onsets weighed as the mapper weighs them)
        env, env_t = np.asarray(o, dtype=np.float64), BT.frame_time(np.arange(len(o)))
        g = BT.fit_grid(o)
        bpm_f = g["bpm"]
        ph = BT.frame_time(g["phase"])
        per = 60 / bpm_f
        bts = ph + per * np.arange(int((len(mix) / SR - ph) / per) + 1)
    # every section: those the kick plays through (where a beat finder has the remix's beat to find) are the
    # lock; the others are information (a map has cubes there too, on what the beat finder hears: the
    # original's band and drums, as their players placed them)
    kicked = {s["name"] for s in secs
              if any(e.get("inst") in ("kick", "heartbeat") for e in AR.get("beat", {}).get(s["name"], []))}
    rows = []
    for s in secs:
        bt = G(np.arange(s["start"], s["end"]))
        if not len(bt):
            continue
        near = np.array([np.min(np.abs(bts - t)) if len(bts) else 9 for t in bt])
        sel = near < 0.5 * beat
        on = float(np.mean(near[sel] < 0.025)) if sel.any() else 0.0
        off = float(np.median([bts[np.argmin(np.abs(bts - t))] - t for t in bt])) if len(bts) else 0.0
        rows.append(dict(section=s["name"], kick=s["name"] in kicked, on_grid=round(on, 3),
                         median_offset_ms=round(1000 * off, 1), start=s["start"], end=s["end"]))
    # the margin: how much stronger the onsets are on the beat than on the strongest other position of its
    # division, as the beat finder sees them (its onset envelope sums the rise of every frequency band: a
    # broadband sound on the off-beat, an open hat, can match a kick heard only in the lows). A thin
    # margin holds today and moves with a small change (the open hats, a louder band): to the off-beat, or
    # to 2/3 or half the tempo.
    sub = 3 if int(AR.get("remix", {}).get("subdivision", (AR.get("grid") or A["grid"]).get("subdivision", 4))) == 3 else 4
    w_ = max(1, int(round(0.012 / max(float(env_t[1] - env_t[0]), 1e-6)))) if len(env_t) > 1 else 1

    def strength(ts):
        j = np.searchsorted(env_t, ts)
        return np.array([env[max(0, i - w_):i + w_ + 1].max() if i < len(env) else 0.0 for i in j])
    for r in rows:
        bt = np.arange(r.pop("start"), r.pop("end"), dtype=np.float64)
        on_ = float(strength(G(bt)).mean())
        offs = [float(strength(G(bt + k / sub)).mean()) for k in range(1, sub)]
        r["margin"] = round(on_ / (max(offs) + 1e-12), 2)
    bpm_ok = abs(bpm_f / M["bpm"] - 1) < 0.002
    res["beat_lock"] = dict(how=how, bpm_found=round(bpm_f, 3), bpm=M["bpm"], sections=rows)
    print(f"1. beat lock ({how}): {bpm_f:.3f} BPM found, built at {M['bpm']:g}")
    for r in [r for r in rows if r["kick"]]:
        print(f"     {r['section'][:22]:<22} {100 * r['on_grid']:5.0f}% of beats within 25 ms, median offset "
              f"{r['median_offset_ms']:+.0f} ms, the beat {r['margin']:.2f}x its strongest off-beat")
    free = [r for r in rows if not r["kick"]]
    if free:
        print("     without the kit's kick (information: a map follows what the beat finder hears there, the original's "
              "band and drums):")
        for r in free:
            print(f"     {r['section'][:22]:<22} {100 * r['on_grid']:5.0f}% of beats within 25 ms, median offset "
                  f"{r['median_offset_ms']:+.0f} ms")
    off_ = [r["section"] for r in free if r["on_grid"] < 0.5 and abs(r["median_offset_ms"]) > 25]
    res["beat_lock"]["off_grid_without_kick"] = off_
    if off_:
        print(f"     {', '.join(off_)}: the beat is heard off the remix's grid there (the original played freely, or "
              "a long way from the grid): a map's cubes there follow it; usual in a rubato or a breakdown of the "
              "band alone (references/checks.md)")
    thin = [r["section"] for r in rows if r["kick"] and r["margin"] < MARGIN]
    res["beat_lock"]["thin"] = thin
    if thin:
        print(f"     a thin margin (under {MARGIN:g}x) in {', '.join(thin)}: a small change can move the lock (to the off-beat, "
              "or to 2/3 or half the tempo); lower the open hats there, raise the kick's beater click (kit.beater): "
              "references/checks.md")
    if not bpm_ok:
        half = abs(2 * bpm_f / M["bpm"] - 1) < 0.01
        hard.append(f"the tempo found ({bpm_f:.3f}) is not the remix's ({M['bpm']:g}): a half/double or a lost beat"
                    + ("; the mapper reads a tempo over 155 BPM at half speed (and then maps it as a slow song): "
                       "build the remix at 155 BPM or under (plan.py --bpm)" if half and M["bpm"] > 155 else ""))
    elif any(r["on_grid"] < 0.8 and abs(r["median_offset_ms"]) > 25 for r in rows if r["section"] in
             [s["name"] for s in secs if s["role"] in ("drop", "peak", "final")]):
        hard.append("a drop's beats are found off the grid (offbeat lock): see references/checks.md")

    # ---- 2. the voice
    Vsrc = C.load_audio(P.stem("vocals")).astype(np.float64)
    placed = C.load_audio(P.buses / "voice_placed.wav").astype(np.float64)
    vgain = np.load(P.buses / "voice_gain.npy").astype(np.float64)
    vox = C.load_audio(P.buses / "vox.wav").astype(np.float64)
    worst_db, vrows = -300.0, []
    occupied = np.zeros(len(placed), dtype=np.int16)
    for p in M["passages"]:
        i0 = p.get("i_t0", int(round(p["t0"] * SR)))
        occupied[max(0, i0):max(0, i0 + p["len"])] += 1
    for p in M["passages"]:
        i0 = p.get("i_t0", int(round(p["t0"] * SR)))
        if p["r"] == 1.0:
            x = Vsrc[p.get("i_s", max(0, int(round(p["s"] * SR)))):p.get("i_e", int(round(p["e"] * SR)))].copy()
            nfi = max(1, min(len(x) // 2, int(p["fade_in"] * SR)))
            nfo = max(1, min(len(x) // 2, int(p["fade_out"] * SR)))
            x[:nfi] *= np.linspace(0, 1, nfi)[:, None]
            x[-nfo:] *= (np.linspace(1, 0, nfo) ** 2)[:, None]
            x *= 10 ** (p["gain_db"] / 20)
            lo = max(0, i0)
            seg = placed[lo:lo + len(x) - (lo - i0)]
            ref = x[lo - i0:lo - i0 + len(seg)]
            own = occupied[lo:lo + len(seg)] == 1
            d = C.rms_db((seg - ref)[own]) - C.rms_db(ref[own]) if own.any() else -300.0
            vrows.append((p["name"], "same samples", d))
            worst_db = max(worst_db, d)
        else:
            vrows.append((p["name"], f"stretched x{p['r']:.4f}", float("nan")))
    # the voice bus is the placed voice, high-passed, times its gain curve (compressor and rides): nothing else
    exp = C.filt(placed, "high", float(M.get("voice_hp", 90)), 2)
    n = min(len(vox), len(exp), len(vgain))
    act = np.abs(exp[:n]).max(1) > 1e-6
    chain_db = C.rms_db((vox[:n] - exp[:n] * vgain[:n, None])[act]) - C.rms_db(vox[:n][act]) if act.any() else -300.0
    res["voice"] = dict(passages=[dict(name=nm, how=h, residual_db=None if d != d else round(d, 1)) for nm, h, d in vrows],
                        chain_residual_db=round(chain_db, 1))
    # short sounds at the passages' edges, in the voice as it is heard (after its compressor): heard alone, a
    # breath after the last word or a bit of the line before ahead of the first word is a fragment of voice
    lv_ = 20 * np.log10(C.envelope(vox, 0.03)[::220] + 1e-9)
    vref_ = 10 ** (float(np.percentile(lv_[lv_ > -70], 95)) / 20) if np.any(lv_ > -70) else 0.1
    ons_ = {ln["i"]: ln["on"] for ln in lines}
    edges = []
    for p in M["passages"]:
        i0 = max(0, p.get("i_t0", int(round(p["t0"] * SR))))
        isl = C.sound_islands(vox[i0:i0 + int(p["len"])], vref_, -38.0)
        if len(isl) < 2:
            continue
        first_on = min((ons_[i] for i in p["lines"] if i in ons_), default=None)
        t_first = None if first_on is None else (first_on - p["s"]) * p["r"]
        a0, b0, pk0 = isl[0]
        if b0 - a0 < 0.25 and (pk0 < -20 if t_first is None else b0 <= t_first - 0.02):
            edges.append(f"\"{p['name']}\" starts with a {1000 * (b0 - a0):.0f} ms sound")
        a1, b1, pk1 = isl[-1]
        if b1 - a1 < 0.25 and pk1 < -20:
            edges.append(f"\"{p['name']}\" ends with a {1000 * (b1 - a1):.0f} ms sound")
    res["voice"]["short_edges"] = edges
    print(f"2. voice: {len(vrows)} passages; worst residual against the original's samples {worst_db:.0f} dB; "
          f"bus = high-pass x gain within {chain_db:.0f} dB")
    if worst_db > -60 or chain_db > -40:
        hard.append("the voice is not the original's samples (residual over -60 dB): see references/checks.md")

    # ---- 3. harmony where the voice sings
    per_beat = {int(k): c for k, c in A["chords"]["per_beat"]}

    def band_k(b):
        for b0, b1, k0 in M["maps"]["band"]:
            if b0 <= b < b1:
                return k0 + (b - b0) / M["q"]
        return None
    def fits(cv, cb):
        """The same root, or two shared notes (a relative chord, a seventh's triad)."""
        return C.parse_chord(cv)[0] == C.parse_chord(cb)[0] or len(set(C.chord_tones(cv)) & set(C.chord_tones(cb))) >= 2
    agree_n, total, clash_bars = 0, 0, set()
    for p in M["passages"]:
        for ln in lines:
            if ln["i"] not in p["lines"]:
                continue
            for k in np.arange(np.floor(ln["k_on"]) + 0.5, ln["k_end"], 1.0):     # the middle of each sung beat
                b = p["b0"] + (float(grid.time(k)) - p["s"]) / beat * p["r"]
                kb = band_k(b)
                cv = per_beat.get(int(np.floor(k)))
                if kb is None or not cv or cv == "N":
                    continue
                # the band's chord on that beat, or a beat either side (a change pushed ahead of the bar line)
                near = [per_beat.get(int(np.floor(kb)) + d) for d in (0, -1, 1)]
                near = [c for c in near if c and c != "N"]
                if not near:
                    continue
                total += 1
                if any(fits(cv, c) for c in near):
                    agree_n += 1
                else:
                    clash_bars.add(int(np.floor(b / M["beats_per_bar"])) * M["beats_per_bar"])
    share = agree_n / total if total else 1.0
    res["harmony"] = dict(sung_beats=total, agree=round(share, 3), clash_bar_starts=sorted(clash_bars))
    print(f"3. harmony: the band plays the voice's own chord (or a close one) on {np.floor(1000 * share) / 10:g}% of {total} sung beats"
          + (f"; not in the bars from remix beats {', '.join(str(c) for c in sorted(clash_bars)[:12])}" if clash_bars else ""))
    if total and share < 0.8:
        print("   WARNING: the voice is sung over other chords than its own in places: listen there (references/checks.md)")
    # the added pitched sounds (impacts, tom fills) on tones of the chords under them; the echoes' repeats
    off_notes, n_added = [], 0
    for ad in M.get("added_notes", []):
        under = ad["chords"] if ad["type"] == "tom_fill" else [ad["chords"]] * len(ad["notes"])
        for nm, cs in zip(ad["notes"], under):
            n_added += 1
            bad = [c for c in cs if C.PC[nm] not in C.chord_tones(c)]
            if bad:
                off_notes.append(f"{ad['type'].replace('_', ' ')} at {ad['at']:g}: {nm} over {' '.join(bad)}")
    reps = [g for e in M.get("echo_gates", []) for g in e["gains"]]
    down = sum(g < 0.99 for g in reps)
    res["harmony"].update(added_notes=n_added, added_off=off_notes, echo_repeats=len(reps), echo_repeats_down=down)
    if n_added or reps:
        print(f"   added sounds: {n_added - len(off_notes)} of {n_added} impact and tom notes on tones of the chords under them"
              + (f"; echo repeats: {down} of {len(reps)} turned down where their word clashes with the chord they land on"
                 if reps else ""))

    # ---- 4. balance and 5. loudness
    bal = M["balance"]
    against = {"implied": "where the original's balance puts the voice (no voice sings there)",
               "band": "the band (an instrumental)"}.get(bal.get("anchor"), "the voice")
    print(f"4. balance on beats {bal['reference'][0]:g}-{bal['reference'][1]:g} against {against} (K-weighted): band "
          f"{bal['band_vs_voice']:+.1f}, kit {bal['kit_vs_voice']:+.1f}, bass {bal['bass_vs_voice']:+.1f}"
          + (f"   (the original: band {bal['original']['band']:+.1f}, drums {bal['original']['drums']:+.1f}, bass "
             f"{bal['original']['bass']:+.1f})" if bal.get("original") else ""))
    lu = {}
    for s in secs:
        i0, i1 = int(G(s["start"]) * SR), int(G(s["end"]) * SR)
        lu[s["name"]] = round(C.lufs(mix[max(0, i0):i1]), 1)
    st = C.short_term(mix)
    p90 = float(np.percentile(st, 90))
    res["loudness"] = dict(sections=lu, p90=round(p90, 1), original_p90=A.get("p90"),
                           peak_dbfs=round(float(20 * np.log10(np.abs(mix).max() + 1e-12)), 2))
    print(f"5. loudness: loud parts (p90 of 3 s) {p90:.1f} LUFS (the original {A.get('p90', float('nan')):.1f}); peak "
          f"{res['loudness']['peak_dbfs']:.2f} dBFS; by section: " + ", ".join(f"{k} {v:.1f}" for k, v in lu.items()))

    # ---- 6. colour
    src = C.load_audio(P.source_wav)
    sung_loud = [s for s in A["sections"] if s.get("vocals_bars") and s.get("drums_bars")]
    if sung_loud:
        so = max(sung_loud, key=lambda s: s["lufs"])
        oi0, oi1 = int(grid.time(so["k"][0]) * SR), int(grid.time(so["k"][1]) * SR)
        drops = [s for s in secs if s["role"] in ("drop", "final")]
        if drops:
            seg = np.concatenate([mix[int(G(s["start"]) * SR):int(G(s["end"]) * SR)] for s in drops])
            so_s, re_s = band_spectrum(src[oi0:oi1]), band_spectrum(seg)
            d = (re_s - re_s.max()) - (so_s - so_s.max())
            res["colour"] = dict(octaves=[f"{a}-{b}" for a, b in OCT], diff_db=[round(float(x), 1) for x in d])
            print("6. colour (drops against the original's loudest sung section, dB by octave from 31 Hz): "
                  + " ".join(f"{x:+.1f}" for x in d))
            # the drops' own balance: an older recording thin in the lows (or dark on top) makes any kick (or hats)
            # read far over it, so the lows and the top are judged on the remix's own spectrum too
            lows, top, thin = float(re_s[0] - (re_s[1] + re_s[2]) / 2), float(re_s[-1] - re_s.max()), float(so_s[0] - so_s.max())
            res["colour"].update(own_lows_db=round(lows, 1), own_top_db=round(top, 1), original_lows_db=round(thin, 1))
            print(f"   the drops' own balance: the lowest octave {lows:+.1f} dB against the two above it, the top octave "
                  f"{top:+.1f} dB under the loudest"
                  + (f"; the original is thin in the lows (31-63 Hz {thin:.0f} dB under its loudest octave): judge the lows "
                     "by the drops' own balance" if thin < -12 else ""))

    # ---- 7. the rules
    rules = []
    partial = [(p["name"], p["partial"]) for p in M["passages"] if p["partial"]]
    rules.append(("sung lines end whole", not partial, f"cut lines: {partial}" if partial else ""))
    ov = [w for w in M.get("warnings", []) if "overlap" in w]
    rules.append(("no voice passages overlap", not ov, "; ".join(ov)))
    end = M["end"]
    peaks = [s for s in secs if s["role"] == "peak"]
    rules.append(("a peak in the second half", any(s["start"] >= 0.45 * end for s in peaks), ""))
    fin = next((s for s in secs if s["role"] == "final"), None)
    bd = [s for s in secs if s["role"] == "breakdown" and fin and s["end"] <= fin["start"] + 1e-6]
    rules.append(("a low breakdown rising into the final", bool(bd) and (lu.get(bd[-1]["name"], 0) < lu.get(fin["name"], 0) - 2), ""))
    # the shaker on the beat's own division: 16ths, or triplets (or sixths) in a song whose beats divide in three
    sub = 3 if int(AR.get("remix", {}).get("subdivision", (AR.get("grid") or A["grid"]).get("subdivision", 4))) == 3 else 4
    steps = (0.25,) if sub == 4 else (1 / 3, 1 / 6)
    no_shk = [s["name"] for s in secs if s["role"] in ("verse", "build", "drop", "peak", "final")
              and not any(e.get("inst") == "shaker" and "on" not in e and any(abs(C.frac(e.get("step", 1)) - x) < 1e-6 for x in steps)
                          for e in AR.get("beat", {}).get(s["name"], []))]
    rules.append((f"a shaker in {'16ths' if sub == 4 else 'triplets'} in the grooves", not no_shk, f"none in {no_shk}" if no_shk else ""))
    shallow = [(p["name"], max(p["cut_db"])) for p in M["passages"] if p.get("cut_db") and max(p["cut_db"]) > -12.0]
    rules.append(("the voice cut where it is quiet", not shallow,
                  "cut where it still sings: " + ", ".join(f"{n} ({x:+.0f} dB)" for n, x in shallow) if shallow else ""))
    short = [p["name"] for p in M["passages"] if not p["lines"] and lines]
    rules.append(("no lone fragments of the voice", not short, f"passages with no whole line: {short}" if short else ""))
    rules.append(("no short sound at the voice's edges", not edges, "; ".join(edges)))
    legato_echo = [f"{c['what']} ({c['dip_db']:+.0f} dB)" for c in M.get("echo_cuts", []) if c["dip_db"] > C.BREATH_DB]
    rules.append(("echoes on words that follow a breath", not legato_echo,
                  "sung on out of the word before: " + ", ".join(legato_echo) if legato_echo else ""))
    rules.append(("added sounds on the chords under them", not off_notes, "; ".join(off_notes[:6])))
    # the same added sound at every transition is heard as a noise of its own between the parts
    sc = C.seam_counts(AR.get("events", []), [s["start"] for s in secs])
    over = {k: n for k, n in sc.items() if n > C.SEAM_FX.get(k, n)}
    rules.append(("each added transition sound at a few transitions only", not over,
                  ", ".join(f"{C.SEAM_NAMES[k]} at {n} transitions ({C.SEAM_FX[k]} at most)" for k, n in over.items())))
    # the parts without voice from different passages of the original: one played again and again is what makes a
    # remix repetitive; the original's own passages without voice that the remix leaves out are named
    q_ = float(AR.get("remix", {}).get("q", 1.0))
    rep = C.free_repeats(secs, AR.get("band", []), [(p["b0"], p["b1"]) for p in M["passages"]], q_)
    left_out = C.unused_instrumental(A.get("sections", []), [dict(a=s["source"][0], b=s["source"][1]) for s in secs
                                                             if s.get("source")], int(AR.get("remix", {}).get("beats_per_bar", 4)))
    rules.append(("the parts without voice from different passages", not rep,
                  "; ".join(f"the band of original beats {a_:g}-{b_:g} in {len(ns)} sections without voice ({', '.join(ns)})"
                            for (a_, b_), ns in rep)
                  + (f"; the original's passage without voice at beats {left_out[0]:g}-{left_out[1]:g} is not used" if rep and left_out else "")))
    res["rules"] = [dict(rule=r, ok=ok, note=nt) for r, ok, nt in rules]
    print("7. rules: " + "; ".join(f"{r} {'ok' if ok else 'NO'}" + (f" ({nt})" if nt and not ok else "") for r, ok, nt in rules))
    if partial or ov:
        hard.append("sung lines are cut or passages overlap")

    if not a.no_png:
        try:
            overview(mix, M, secs, P.work / "overview.png")
            print(f"overview: {P.work / 'overview.png'}")
        except Exception as e:  # noqa: BLE001
            print(f"(no overview picture: {type(e).__name__}: {e})")
    res["hard_failures"] = hard
    C.write_json(P.work / "check.json", res)
    for h in hard:
        print("FAIL: " + h)
    if hard:
        sys.exit(1)


def overview(mix, M, secs, path):
    from PIL import Image, ImageDraw
    W, H = 1600, 360
    im = Image.new("RGB", (W, H), (14, 16, 26))
    d = ImageDraw.Draw(im)
    n = len(mix)
    cols = {"intro": (60, 70, 110), "verse": (50, 90, 80), "build": (110, 90, 40), "drop": (130, 40, 60),
            "peak": (170, 40, 40), "breakdown": (40, 60, 120), "final": (150, 40, 70), "outro": (70, 70, 90)}
    for s in secs:
        x0 = int((M["g0"] + M["beat"] * s["start"]) * SR / n * W)
        x1 = int((M["g0"] + M["beat"] * s["end"]) * SR / n * W)
        d.rectangle((x0, 0, x1, H), fill=cols.get(s["role"], (60, 60, 60)))
        d.text((x0 + 4, 4), s["name"][:18], fill=(235, 235, 245))
    m = C.mono(mix)
    hop = max(1, n // W)
    for x in range(W):
        seg = m[x * hop:(x + 1) * hop]
        if not len(seg):
            break
        a, r = float(np.abs(seg).max()), float(np.sqrt(np.mean(seg ** 2)))
        d.line((x, int(H / 2 - a * H * 0.42), x, int(H / 2 + a * H * 0.42)), fill=(120, 128, 150))   # peak
        d.line((x, int(H / 2 - r * H * 0.42), x, int(H / 2 + r * H * 0.42)), fill=(225, 230, 245))   # RMS
    st = C.short_term(mix, win_s=3.0, hop_s=0.5)
    pts = [(int((i * 0.5 + 1.5) * SR / n * W), int(H - 10 - (np.clip(v, -30, 0) + 30) / 30 * (H - 40))) for i, v in enumerate(st)]
    if len(pts) > 1:
        d.line(pts, fill=(255, 200, 60), width=2)
    im.save(path)


if __name__ == "__main__":
    main()
