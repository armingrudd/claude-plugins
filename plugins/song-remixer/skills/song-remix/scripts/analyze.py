"""Analyse the original: its beat grid, key, chords, sections, the balance of its parts and where the
voice sings.

    python analyze.py "<project>" [--bpm N] [--beats-per-bar 3|4] [--feel straight|triplet]
                      [--parts "t1,t2"] [--downbeat SECONDS]

Writes work/analysis.json and prints a report: the grid (tempo, where beat 0 is, how well a steady
grid fits), the feel (whether the beats divide in two and four, or in three), the recording's tuning
(cents against A440: the chroma, key and chords are read on its own semitones, and the kit's tuned
drums follow it), the key and the chord loop, a table of sections (original beat numbers, times, which parts play, loudness, chords) with
labels for sections that sound alike (A, B, ...) and a guess of each one's role, and the voice's
phrases. Everything later refers to the original's beats by these numbers (k): beat 0 is a downbeat
in the song's first bar.

--bpm      search near this tempo (the report lists other tempi the song could be at: half, double)
--beats-per-bar  3 for a song in 3/4 whose bars come out in 4, 4 for the other way round
--feel     how the beats divide, when the report has it wrong: straight (8ths and 16ths) or triplet
           (a song in 6/8 or 12/8, its beat the dotted quarter: three 8ths a beat)
--parts    the recording changes tempo at these times (s): fit each stretch on its own
--downbeat the time (s) of any downbeat (the first beat of a bar), when the report's bars are off
Uses the parts from separate.py when they are there (much better: drums for the grid, the band for
chords, the voice for phrases); without them, the mixed song alone.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beats as BT  # noqa: E402
import common as C  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

SR = C.SR
STEMS = ("vocals", "drums", "bass", "band")


# ================================================================ the grid
def fit_parts(o_main, o_mix, dur: float, cuts: list[float], bpm: float | None):
    """One fitted grid per stretch between the cuts: [dict(bpm, phase_s, period_s, residual_ms, used, ...)]."""
    edges = [0.0] + sorted(cuts) + [dur]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        fa, fb = max(0, int(BT.time_frame(a))), min(len(o_main), int(BT.time_frame(b)))
        g = None
        for o in (o_main, o_mix):
            try:
                g = BT.fit_grid(o, bpm, a=fa, b=fb)
                if g["used"] >= 16:
                    break
            except ValueError:
                g = None
        if g is None:
            raise SystemExit(f"no steady beat found between {a:.1f} and {b:.1f} s")
        g.update(start=a, end=b, phase_s=float(BT.frame_time(g["phase"])), period_s=float(g["period"] / BT.FPS))
        out.append(g)
    return out


def chords_per_beat(cb, bb, key=None, bar_phase=None, bpb=4, change=0.12, bar_change=0.05):
    """Viterbi chord labels per beat from the band's chroma cb (12, n) and the bass's bb (12, n).
    Returns (labels as (root, quality) or None for no chord, emission scores (labels, n))."""
    quals = list(C.QUALITIES)
    labs = [(r, q) for q in quals for r in range(12)]
    T = np.zeros((len(labs), 12))
    wt = (1.0, 0.85, 0.85, 0.6)
    for i, (r, q) in enumerate(labs):
        for j, iv in enumerate(C.QUALITIES[q]):
            T[i, (r + iv) % 12] = wt[j]
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    v = np.maximum(0, cb - np.median(cb, axis=0, keepdims=True))
    nv = np.linalg.norm(v, axis=0)
    energy = cb.sum(0)
    v = v / (nv + 1e-9)
    E = T @ v
    bs = bb / (bb.sum(0, keepdims=True) + 1e-9)
    bshare = np.maximum(0, bs - 1 / 12)
    for i, (r, q) in enumerate(labs):
        E[i] += 0.25 * bshare[r]
        if len(C.QUALITIES[q]) == 4:
            E[i] -= 0.02
    if key is not None:
        pc, minor = key
        dia = diatonic(pc, minor)
        for i, (r, q) in enumerate(labs):
            if (r, q) in dia:
                E[i] += 0.03
    quiet = (energy < 0.05 * np.percentile(energy, 90)) | (nv < 1e-6)
    nlab, n = E.shape
    Ex = np.vstack([E, np.full((1, n), 0.35)])         # the last state: no chord
    Ex[:nlab, quiet] = 0.0
    Ex[nlab, quiet] = 1.0
    states = nlab + 1
    score = Ex[:, 0].copy()
    back = np.zeros((states, n), dtype=np.int32)
    for k in range(1, n):
        cost = bar_change if (bar_phase is not None and (k - bar_phase) % bpb == 0) else change
        best_prev = int(np.argmax(score))
        stay = score
        move = score[best_prev] - cost
        take_move = move > stay
        back[:, k] = np.where(take_move, best_prev, np.arange(states))
        score = np.where(take_move, move, stay) + Ex[:, k]
    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for k in range(n - 1, 0, -1):
        path[k - 1] = back[path[k], k]
    return [None if s == nlab else labs[s] for s in path], E


def diatonic(pc: int, minor: bool) -> set:
    if minor:
        degs = [(0, "m"), (0, "m7"), (3, ""), (3, "maj7"), (5, "m"), (5, "m7"), (7, "m"), (7, "m7"), (7, ""), (7, "7"),
                (8, ""), (8, "maj7"), (10, ""), (10, "7")]
    else:
        degs = [(0, ""), (0, "maj7"), (2, "m"), (2, "m7"), (4, "m"), (4, "m7"), (5, ""), (5, "maj7"), (7, ""), (7, "7"),
                (9, "m"), (9, "m7")]
    return {((pc + d) % 12, q) for d, q in degs}


def meter_and_phase(changes: np.ndarray, kick: np.ndarray, force_bpb: int | None):
    """Beats per bar (3 or 4) and the phase of the downbeat, from where the chords change (and, a
    little, where the kick is strongest)."""
    res = {}
    for m in (3, 4):
        h = np.array([changes[i::m].sum() for i in range(m)], dtype=np.float64)
        kk = np.array([kick[i::m].mean() if len(kick[i::m]) else 0 for i in range(m)])
        tot = h.sum()
        share = h / tot if tot else np.full(m, 1 / m)
        conc = (share.max() - 1 / m) / (1 - 1 / m)
        sc = share + 0.15 * (kk / (kk.max() + 1e-9))
        res[m] = (conc, int(np.argmax(sc)), share)
    if force_bpb:
        m = force_bpb
    else:
        m = 3 if res[3][0] > res[4][0] + 0.15 and res[3][0] > 0.45 else 4
    conc, ph, share = res[m]
    srt = np.sort(share)[::-1]
    return m, ph, float(conc), bool(srt[0] - srt[1] < 0.1)


# ================================================================ sections
def novelty(S: np.ndarray, h: int = 4) -> np.ndarray:
    n = len(S)
    nov = np.zeros(n)
    for i in range(1, n):
        a0, b1 = max(0, i - h), min(n, i + h)
        if i - a0 < 2 or b1 - i < 2:
            continue
        within = 0.5 * (S[a0:i, a0:i].mean() + S[i:b1, i:b1].mean())
        nov[i] = within - S[a0:i, i:b1].mean()
    return nov


def switches(on: np.ndarray, min_run: int = 4) -> list[int]:
    """Bars where a part comes in or stops and stays so for min_run bars on both sides."""
    out = []
    for i in range(min_run, len(on) - min_run + 1):
        if on[i] != on[i - 1] and np.all(on[i:i + min_run] == on[i]) and np.all(on[i - min_run:i] == on[i - 1]):
            out.append(i)
    return out


def ssm(F: np.ndarray) -> np.ndarray:
    X = F - F.mean(0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return X @ X.T


def segment(groups: dict, presence: dict, min_len: int = 4) -> list[int]:
    """Boundaries (bar indices) of sections. Each group of features (the band's chords, the voice's
    melody, the parts' levels) gets its own self-similarity novelty curve, so a change in one is not
    hidden by what the others hold steady; its peaks are candidates, as are the bars where the voice,
    the drums or the bass come in or stop. Candidates within a bar of a stronger one, and boundaries
    that would leave a section shorter than min_len bars, are dropped."""
    n = len(next(iter(groups.values())))
    cand = {}
    for F in groups.values():
        nov = novelty(ssm(F), 4)
        nn = nov / (np.percentile(nov, 95) + 1e-9)
        for i in range(1, n):
            lo, hi = max(1, i - 2), min(n, i + 3)
            if nn[i] >= 0.75 and nn[i] == nn[lo:hi].max():
                cand[i] = max(cand.get(i, 0.0), float(nn[i]))
    for on in presence.values():
        for i in switches(on):
            cand[i] = max(cand.get(i, 0.0), 1.5)
    kept = []
    for i in sorted(cand, key=lambda j: -cand[j]):
        if all(abs(i - j) > 1 for j in kept):
            kept.append(i)
    bounds = sorted(kept)
    while True:
        full = [0] + bounds + [n]
        short = [j for j in range(1, len(full)) if full[j] - full[j - 1] < min_len]
        if not short:
            break
        # a short piece at the song's start or end first: only its inner boundary can go (a change in its
        # last bars, the band ringing out, must not cost a real boundary just before it)
        edge = [j for j in short if full[j - 1] == 0 or full[j] == n]
        j = edge[0] if edge else short[0]
        left, right = full[j - 1], full[j]                 # the short section's two boundaries
        if left == 0:
            bounds.remove(right) if right != n else None
        elif right == n:
            bounds.remove(left)
        else:
            bounds.remove(left if cand[left] < cand[right] else right)
        if right == n and left == 0:
            break
    return [0] + bounds + [n]


def label_segments(segs: list[tuple[int, int]], groups: dict, thr: float = 0.5) -> list[str]:
    """A letter per section; sections whose features are alike (weighted mean cosine over the groups, each
    centred on the song's mean) share it."""
    cent = {g: F - F.mean(0) for g, F in groups.items()}
    means = [{g: X[a:b].mean(0) for g, X in cent.items()} for a, b in segs]

    weight = {"chords": 1.0, "voice": 1.0, "levels": 0.15}    # (a chorus without drums is still the chorus)

    def sim(m1, m2):
        cs = [weight.get(g, 1.0) * float(m1[g] @ m2[g] / (np.linalg.norm(m1[g]) * np.linalg.norm(m2[g]) + 1e-9))
              for g in m1]
        return float(np.sum(cs) / sum(weight.get(g, 1.0) for g in m1))
    labels, used = [], 0
    for i, m in enumerate(means):
        scored = [(sim(m, means[j]), labels[j]) for j in range(i)]       # (the most alike earlier section)
        best = max(scored) if scored else (-1.0, None)
        if best[1] is not None and best[0] >= thr:
            labels.append(best[1])
        else:
            labels.append(chr(ord("A") + used) if used < 26 else f"X{used}")
            used += 1
    return labels


def guess_roles(rows: list[dict]) -> None:
    """A role for each section, as a hint: intro, verse, pre-chorus, chorus, bridge, instrumental, outro.
    In an instrumental (no section sung) the full sections, within 4 dB of the median loudness or over
    it, stand where the voice would sing."""
    n = len(rows)
    count = {}
    for r in rows:
        count[r["label"]] = count.get(r["label"], 0) + 1
    med = float(np.median([x["lufs"] for x in rows]))
    on = [r["voice"] for r in rows] if any(r["voice"] for r in rows) else [r["lufs"] >= med - 4 for r in rows]
    sung = [r for r, o in zip(rows, on) if o]
    rep_sung = {r["label"] for r in sung if count[r["label"]] > 1}
    loud = {lab: np.mean([r["lufs"] for r in rows if r["label"] == lab]) for lab in rep_sung}
    chorus = max(loud, key=loud.get) if loud else None
    first_sung = next((i for i, o in enumerate(on) if o), n)
    for i, r in enumerate(rows):
        if i < first_sung and not on[i]:
            role = "intro"
        elif i == n - 1 and (not on[i] or r["lufs"] < med - 3 or count[r["label"]] == 1) and n > 2:
            role = "outro"                                 # (a last section like no other: the song's ending)
        elif r["label"] == chorus:
            role = "chorus"
        elif on[i] and count[r["label"]] == 1 and i > n * 0.4:
            role = "bridge"
        elif (on[i] and i + 1 < n and rows[i + 1]["label"] == chorus and r["bars"] <= 8 and count[r["label"]] > 1
              and i > 0 and on[i - 1] and rows[i - 1]["label"] not in (chorus, r["label"])):
            role = "pre-chorus"                            # (between a verse and the chorus; else it is the verse)
        elif on[i]:
            role = "verse"
        else:
            role = "instrumental"
        r["role_guess"] = role


# ================================================================ the voice
def phrases(v_mono: np.ndarray, grid: C.Grid, hop_s: float = 0.005):
    """The voice's phrases (sung stretches between breaths) with the quietest point after each, and the
    voice's loud level (dB, 95th percentile)."""
    # one frame every n samples, its time n / SR exactly (5 ms is 220.5 samples: counting 220 as 5 ms
    # would put every time 0.2% late, most of a second by the end of a song)
    n = max(1, int(round(hop_s * SR)))
    hop_s = n / SR
    # (a running mean of squares can dip a hair under 0 in digital silence: no NaN from the root)
    env = np.sqrt(np.maximum(uniform_filter1d(v_mono.astype(np.float64) ** 2, int(0.02 * SR)), 0))[::n]
    db = 20 * np.log10(env + 1e-9)
    act = db[db > -70]
    if len(act) < 100:
        return [], -120.0
    ref = float(np.percentile(act, 95))
    on_th, off_th = ref - 22, ref - 32
    above = db > off_th
    # bridge gaps shorter than 0.3 s
    out, i, n = [], 0, len(db)
    runs = []
    while i < n:
        if above[i]:
            j = i
            while j < n and above[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < int(0.3 / hop_s):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    merged = [(a, b) for a, b in merged if b - a >= int(0.25 / hop_s) and db[a:b].max() > on_th]
    sm = uniform_filter1d(db, 12)
    for idx, (a, b) in enumerate(merged):
        nxt = merged[idx + 1][0] if idx + 1 < len(merged) else min(n, b + int(2 / hop_s))
        q = b + int(np.argmin(sm[b:max(b + 1, nxt)])) if nxt > b else b
        t_on, t_end, t_q = a * hop_s, b * hop_s, q * hop_s
        out.append(dict(on=round(t_on, 3), end=round(t_end, 3), quiet=round(t_q, 3),
                        k_on=round(float(grid.beat(t_on)), 2), k_end=round(float(grid.beat(t_end)), 2),
                        k_quiet=round(float(grid.beat(t_q)), 2), peak_db=round(float(db[a:b].max() - ref), 1),
                        quiet_db=round(float(sm[q] - ref), 1)))
    return out, ref


# ================================================================ main
def cum_kpow(x):
    k = C.kweight(x)
    p = (k ** 2).sum(1) if k.ndim == 2 else k ** 2
    return np.concatenate([[0.0], np.cumsum(p)])


def lufs_between(cp, a: int, b: int) -> float:
    a, b = max(0, a), min(len(cp) - 1, b)
    if b <= a:
        return -120.0
    return float(-0.691 + 10 * np.log10((cp[b] - cp[a]) / (b - a) + 1e-12))


def chord_str(c) -> str:
    return "N" if c is None else c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--bpm", type=float, help="look for the tempo near this")
    ap.add_argument("--beats-per-bar", type=int, choices=(3, 4), help="beats in a bar, when the report has it wrong")
    ap.add_argument("--feel", choices=("straight", "triplet"), help="how the beats divide, when the report has it wrong")
    ap.add_argument("--parts", help="times (s) where the tempo changes, comma-separated")
    ap.add_argument("--downbeat", type=float, help="the time (s) of a downbeat, when the report's bars are off")
    a = ap.parse_args(argv)

    P = C.Project(a.project)
    P.need(P.source_wav, "prepare.py")
    mix = C.load_audio(P.source_wav)
    dur = len(mix) / SR
    st = {n: C.load_audio(P.stem(n)) for n in STEMS if P.stem(n)}
    have_stems = len(st) == len(STEMS)
    if not have_stems:
        print("(no separated parts: analysing the mixed song alone; run separate.py first for a better analysis)")
    full_lufs = C.lufs(mix)

    # ---- grid
    o_mix = BT.onset_env(mix)
    drums_on = have_stems and C.lufs(st["drums"]) > full_lufs - 20
    o_main = BT.onset_env(st["drums"]) if drums_on else o_mix
    cuts = [float(t) for t in a.parts.split(",")] if a.parts else []
    fits = fit_parts(o_main, o_mix, dur, cuts, a.bpm)
    # the attack: where the drums (or the song) start each beat, against where the onsets put it
    att_src = st["drums"] if drums_on else mix
    for g in fits:
        ks = np.arange(np.ceil((g["start"] - g["phase_s"]) / g["period_s"]), np.floor((g["end"] - g["phase_s"]) / g["period_s"]))
        tt = g["phase_s"] + ks * g["period_s"]
        off, used = BT.attack_offset(att_src, tt)
        g["attack_shift_ms"] = round(1000 * off, 1)
        g["attack_beats"] = used
        g["phase_s"] += off

    # beats of the whole song, numbered across parts (numbering fixed below by the downbeat)
    beat_times, part_of = [], []
    for pi, g in enumerate(fits):
        k = np.arange(np.ceil((g["start"] - g["phase_s"]) / g["period_s"] - 1e-6), np.floor((g["end"] - g["phase_s"]) / g["period_s"] - 1e-6) + 1)
        tt = g["phase_s"] + k * g["period_s"]
        tt = tt[(tt >= g["start"] - 1e-9) & (tt < g["end"])]
        beat_times += tt.tolist()
        part_of += [pi] * len(tt)
    bt = np.array(beat_times)
    if bt[0] > 0.02:                                  # beats before the first one, for the song's start
        per0 = fits[0]["period_s"]
        pre = bt[0] - per0 * np.arange(int(bt[0] / per0), 0, -1)
        bt = np.concatenate([pre, bt])
        part_of = [0] * len(pre) + part_of
    n_beats = len(bt)
    edges = np.concatenate([bt, [bt[-1] + fits[-1]["period_s"]]])
    # ---- the feel: do the beats divide in two and four, or in three (6/8, 12/8)? From the rhythm
    # section's onsets, every band alike (the hats and the percussion carry the division)
    rhythm = [st[n] for n in ("drums", "band", "bass") if n in st and C.lufs(st[n]) > full_lufs - 30] or [mix]
    feel = BT.beat_feel([BT.onset_env(x, weights=(1.0, 1.0, 1.0)) for x in rhythm], edges)
    feel["found"] = feel["subdivision"]
    if a.feel:
        feel["subdivision"] = 3 if a.feel == "triplet" else 4
    feel["given"] = bool(a.feel)

    # ---- the recording's tuning, then chroma per beat on its own semitones
    harm = (st["band"] + st["bass"]) if have_stems else mix
    cents, sure = C.estimate_tuning(C.mono(harm))
    hc, ht = C.chroma(C.mono(harm), fmin=80, fmax=2000, cents=cents)
    cb = C.beat_means(hc, ht, edges)
    if have_stems:
        bc, btm = C.chroma(C.mono(st["bass"]), fmin=30, fmax=300, down=8, cents=cents)
    else:
        bc, btm = C.chroma(C.mono(mix), fmin=30, fmax=200, down=8, cents=cents)
    bb = C.beat_means(bc, btm, edges)
    low = C.filt(C.mono(st["drums"] if drums_on else mix), "low", 150, 2)
    kick = np.array([np.sqrt(np.mean(low[int(t * SR):int((t + 0.08) * SR)] ** 2)) if t >= 0 else 0.0 for t in bt])

    # ---- chords (pass 1), meter, downbeat, key, chords (pass 2)
    labs1, _ = chords_per_beat(cb, bb)
    changes = np.array([1.0 if i and labs1[i] != labs1[i - 1] and labs1[i] is not None else 0.0 for i in range(n_beats)])
    bpb, phase, conc, unsure = meter_and_phase(changes, kick, a.beats_per_bar)
    v = np.maximum(0, cb - np.median(cb, axis=0, keepdims=True))
    keys = C.estimate_key(v.sum(1))
    best = keys[0]
    rel = next((k for k in keys[1:4] if k[3] != best[3] and (k[2] - best[2]) % 12 == (9 if not best[3] else 3)), None)
    if rel and best[1] - rel[1] < 0.08:
        def tonic_beats(kk):
            return sum(1 for c in labs1 if c and c[0] == kk[2] and (c[1] in ("m", "m7")) == kk[3])
        if tonic_beats(rel) > tonic_beats(best):
            best, rel = rel, best
    key_pc, key_minor = best[2], best[3]
    flats = C.uses_flats(key_pc, key_minor)

    # number the beats: beat 0 = the first downbeat at or after the song's start
    first_db = phase % bpb
    if a.downbeat is not None:
        first_db = int(np.argmin(np.abs(bt - a.downbeat))) % bpb
    k_of = np.arange(n_beats) - first_db
    labs, E = chords_per_beat(cb, bb, (key_pc, key_minor), first_db, bpb)
    names = [None if c is None else C.chord_name(c[0], c[1], flats) for c in labs]

    # the grid in one numbering: part p's t0 is where its line puts beat 0
    parts = []
    for pi, g in enumerate(fits):
        idx = [i for i in range(n_beats) if part_of[i] == pi]
        k_first = int(k_of[idx[0]])
        parts.append(dict(bpm=60 / g["period_s"], t0=float(bt[idx[0]] - k_first * g["period_s"]),
                          k_start=None if pi == 0 else k_first))
    grid = C.Grid(dict(bpm=parts[0]["bpm"], t0=parts[0]["t0"], beats_per_bar=bpb, subdivision=feel["subdivision"],
                       parts=parts if len(parts) > 1 else None))

    # ---- per bar
    cps = {"mix": cum_kpow(mix)}
    for n in STEMS:
        if n in st:
            cps[n] = cum_kpow(st[n])
    vchroma = None
    if have_stems:
        vc, vt = C.chroma(C.mono(st["vocals"]), fmin=100, fmax=1000, cents=cents)
        vchroma = C.beat_means(vc, vt, edges)
    bars = []
    kb0 = int(np.floor(k_of[0] / bpb))
    kb1 = int(np.ceil((k_of[-1] + 1) / bpb))
    sound = 20 * np.log10(C.envelope(mix, 0.05) + 1e-9)
    loud_ref = np.percentile(sound, 95)
    for bi in range(kb0, kb1):
        ka, kb = bi * bpb, (bi + 1) * bpb
        ia, ib = int(grid.time(ka) * SR), int(grid.time(kb) * SR)
        if ib <= 0 or ia >= len(mix):
            continue
        row = dict(bar=bi, k=ka, t=round(float(grid.time(ka)), 3))
        for n, cp in cps.items():
            row[n] = round(lufs_between(cp, ia, ib), 1)
        sel = [i for i in range(n_beats) if ka <= k_of[i] < kb]
        row["chords"] = [chord_str(names[i]) for i in sel]
        row["has_sound"] = bool(sound[max(0, ia):min(len(sound), ib)].max() > loud_ref - 40)
        bars.append(row)
    bars = [b for b in bars if b["has_sound"]] or bars
    # presence of each part per bar: within 15 dB of its own loud level; the voice: sung on at least
    # half the bar's beats (within 18 dB of its loud level), so a pickup does not start a section early.
    # And within 30 dB of the song there (the voice 25), over -70 LUFS: a part the song does not have (an
    # instrumental's voice) is silence, or what the separator left of the others in it, not a part that plays.
    presence, sung = {}, None
    mix_lv = np.array([b["mix"] for b in bars])
    for n in STEMS:
        if n not in st:
            continue
        lv = np.array([b[n] for b in bars])
        presence[n] = (lv > np.percentile(lv, 90) - 15) & (lv > mix_lv - 30) & (lv > -70)
    if "vocals" in st:
        cpv = cps["vocals"]
        bl = np.array([lufs_between(cpv, int(edges[i] * SR), int(edges[i + 1] * SR)) for i in range(n_beats)])
        ml = np.array([lufs_between(cps["mix"], int(edges[i] * SR), int(edges[i + 1] * SR)) for i in range(n_beats)])
        ref = np.percentile(bl, 90)
        sung = (bl > ref - 18) & (bl > ml - 25) & (bl > -70)
        presence["vocals"] = np.array([sum(sung[j] for j in range(n_beats) if b["k"] <= k_of[j] < b["k"] + bpb) * 2 >= bpb
                                       for b in bars])
    for i, b in enumerate(bars):
        for n in presence:
            b[n + "_on"] = bool(presence[n][i])

    # ---- sections
    g_ch, g_vo, g_lv = [], [], []
    for b in bars:
        sel = [j for j in range(n_beats) if b["k"] <= k_of[j] < b["k"] + bpb]
        c = cb[:, sel].mean(1) if sel else np.zeros(12)
        c = np.maximum(0, c - np.median(c))
        g_ch.append(c / (np.linalg.norm(c) + 1e-9))
        if vchroma is not None:
            vv = vchroma[:, sel].mean(1) if sel else np.zeros(12)
            vv = np.maximum(0, vv - np.median(vv))
            g_vo.append(vv / (np.linalg.norm(vv) + 1e-9) * (1.0 if b.get("vocals_on") else 0.0))
        g_lv.append([np.clip((b[n] - max(x[n] for x in bars)) / 6, -4, 0) for n in STEMS if n in st]
                    or [np.clip((b["mix"] - max(x["mix"] for x in bars)) / 6, -4, 0)])
    groups = {"chords": np.array(g_ch), "levels": np.array(g_lv, dtype=np.float64)}
    if g_vo:
        groups["voice"] = np.array(g_vo)
    bounds = segment(groups, {n: presence[n] for n in ("vocals", "drums", "bass") if n in presence})
    segs = list(zip(bounds[:-1], bounds[1:]))
    labels = label_segments(segs, groups)
    rows = []
    for (s0, s1), lab in zip(segs, labels):
        b0, b1 = bars[s0], bars[s1 - 1]
        ka, kb = b0["k"], b1["k"] + bpb
        ia, ib = int(grid.time(ka) * SR), int(grid.time(kb) * SR)
        r = dict(label=lab, k=[ka, kb], t=[round(float(grid.time(ka)), 2), round(float(grid.time(kb)), 2)],
                 bars=s1 - s0, lufs=round(lufs_between(cps["mix"], ia, ib), 1))
        for n in STEMS:
            if n in cps:
                r[n] = round(lufs_between(cps[n], ia, ib), 1)
                r[n + "_bars"] = int(sum(presence[n][s0:s1]))
        r["voice"] = bool(have_stems and r["vocals_bars"] >= max(1, (s1 - s0) // 3))
        # chords of the section as bars: the most common chord in each bar
        bar_ch = []
        for b in bars[s0:s1]:
            cs = [c for c in b["chords"] if c != "N"]
            bar_ch.append(C.commonest(cs) if cs else "N")
        r["bar_chords"] = bar_ch
        rows.append(r)
    guess_roles(rows)

    # the chord loop: the most common run of 4, 2 or 8 bar chords, counted from the sections' starts
    seq = [C.commonest(b["chords"]) if b["chords"] else "N" for b in bars]
    loop = None
    for L in (4, 2, 8):
        cnt = {}
        for i in [j for s0, s1 in segs for j in range(s0, s1 - L + 1, L)]:
            w = tuple(seq[i:i + L])
            if "N" in w:
                continue
            cnt[w] = cnt.get(w, 0) + 1
        if cnt:
            w, c = max(cnt.items(), key=lambda x: x[1])
            if c >= 3 and (loop is None or c * L > loop[1] * len(loop[0]) * 1.2):
                loop = (list(w), c)

    # ---- the voice (none in an instrumental: no beat is sung)
    voiced = have_stems and sung is not None and bool(sung.any())
    phr, vref = phrases(C.mono(st["vocals"]), grid) if voiced else ([], -120.0)

    # ---- tempo report
    lt = BT.local_tempi(o_main, fits[0]["bpm"]) if len(fits) == 1 else []
    bpm0 = fits[0]["bpm"]
    odd = [(t, b) for t, b, s in lt if abs(b / bpm0 - 1) > 0.01 and s > 0.8]
    st90 = C.short_term(mix)
    out = dict(
        version=1, duration_s=round(dur, 3), lufs=round(full_lufs, 2), p90=round(float(np.percentile(st90, 90)), 2),
        grid=grid.to_json(),
        fit=[dict(start=round(g["start"], 2), end=round(min(g["end"], dur), 2), bpm=round(60 / g["period_s"], 4),
                  residual_ms=round(g["residual_ms"], 1), beats_used=g["used"],
                  drift_ms=[round(d, 1) for d in BT.drift(g["residuals"])], attack_shift_ms=g["attack_shift_ms"],
                  candidates=g["candidates"]) for g in fits],
        tempo_changes=[dict(t=round(t, 1), bpm=round(b, 2)) for t, b in odd],
        meter=dict(beats_per_bar=bpb, concentration=round(conc, 2), uncertain=unsure), feel=feel,
        tuning=dict(cents=cents, a4_hz=round(440.0 * 2 ** (cents / 1200), 2), sure=sure),
        key=dict(name=C.key_name(key_pc, key_minor), pc=key_pc, minor=key_minor, r=round(best[1], 3),
                 alternatives=[(k[0], round(k[1], 3)) for k in keys[:4]]),
        chords=dict(per_beat=[[int(k_of[i]), chord_str(names[i])] for i in range(n_beats)],
                    loop=loop[0] if loop else None, loop_count=loop[1] if loop else 0),
        bars=bars, sections=rows, phrases=phr, voice_ref_db=round(vref, 1),
        stems=sorted(st), drums_for_grid=bool(drums_on))
    C.write_json(P.analysis, out)
    report(out)


def report(A: dict) -> None:
    g = A["grid"]
    print(f"grid      {g['bpm']:.3f} BPM, beat 0 at {g['t0']:.3f} s, {g['beats_per_bar']} beats a bar"
          + (f" ({'uncertain' if A['meter']['uncertain'] else 'clear'} from the chord changes)"))
    for f in A["fit"]:
        dr = " ".join(f"{d:+.0f}" for d in f["drift_ms"])
        print(f"          {f['start']:.0f}-{f['end']:.0f} s: {f['bpm']:.3f} BPM fitted to {f['beats_used']} onsets, "
              f"residual {f['residual_ms']:.0f} ms, by quarter {dr} ms; attacks moved it {f['attack_shift_ms']:+.0f} ms")
        top = max(sc for _, sc in f["candidates"])
        alt = [c for c, sc in f["candidates"] if abs(c / f["bpm"] - 1) > 0.05 and sc >= 0.5 * top]
        if alt:
            print(f"          other tempi the onsets allow: {', '.join('%.1f' % c for c in alt[:3])} (re-run with --bpm N)")
    if A["tempo_changes"]:
        print("          the tempo seems to change near " + ", ".join(f"{c['t']:.0f} s ({c['bpm']:.1f})" for c in A["tempo_changes"][:6])
              + ": a live drummer, or parts at other tempi (--parts)")
    fe = A.get("feel")
    if fe:
        if fe["subdivision"] == 3:
            what = ("triplet: each beat divides in three (a song in 6/8 or 12/8, its beat the dotted quarter); "
                    "the kit plays triplets, the fills and rolls too")
        else:
            what = "straight: the beats divide in two and four (8ths, 16ths)"
        if fe.get("given"):
            how = "as given" + (f" (the onsets said {'triplet' if fe['found'] == 3 else 'straight'})"
                                if fe["found"] != fe["subdivision"] else "")
        else:
            how = f"the onsets' thirds {fe['ratio']:.2f}x their halves and quarters"
            if 0.8 <= fe["ratio"] <= 1.5:
                how += "; unclear: if the song sways in threes, --feel triplet"
        print(f"feel      {what} ({how})")
    tu = A.get("tuning")
    if tu:
        c = tu["cents"]
        what = "at A440" if abs(c) < 3 else f"{abs(c):.0f} cents {'flat' if c < 0 else 'sharp'}"
        print(f"tuning    {what} (A4 = {tu['a4_hz']:.1f} Hz; {100 * tu['sure']:.0f}% of its notes within 15 cents of that)"
              + ("; near a quarter tone: the key and chord names could be a semitone off, the tuning is right"
                 if abs(c) > 40 else ""))
    k = A["key"]
    print(f"key       {k['name']} (fit {k['r']:.2f}; next " + ", ".join(f"{n} {r:.2f}" for n, r in k["alternatives"][1:3]) + ")")
    if A["chords"]["loop"]:
        print(f"chords    loop {' | '.join(A['chords']['loop'])} ({A['chords']['loop_count']} times)")
    print(f"loudness  {A['lufs']:.1f} LUFS ungated, loud parts (p90 of 3 s) {A['p90']:.1f}")
    print("sections  (k = the original's beats; parts' loudness in LUFS, '-' where the part is absent)")
    has = A["stems"]
    head = "  #  lab  role         k          time         bars  LUFS " + "".join(f"{n[:5]:>7}" for n in ("vocals", "drums", "bass", "band") if n in has) + "  chords"
    print(head)
    for i, r in enumerate(A["sections"]):
        cells = "".join((f"{r[n]:7.1f}" if r[n + "_bars"] else "      -") for n in ("vocals", "drums", "bass", "band")
                        if n in has)
        ch = " ".join(r["bar_chords"][:8]) + (" ..." if len(r["bar_chords"]) > 8 else "")
        print(f"  {i + 1:<2} {r['label']:<4} {r['role_guess']:<12} {r['k'][0]:>4}-{r['k'][1]:<5} "
              f"{C.mmss(r['t'][0])}-{C.mmss(r['t'][1]):<6} {r['bars']:>4} {r['lufs']:6.1f}{cells}  {ch}")
    if A["phrases"]:
        ph = A["phrases"]
        print(f"voice     {len(ph)} phrases, from {C.mmss(ph[0]['on'])} to {C.mmss(ph[-1]['end'])} "
              f"(work/analysis.json: phrases, with the quiet point after each)")


if __name__ == "__main__":
    main()
