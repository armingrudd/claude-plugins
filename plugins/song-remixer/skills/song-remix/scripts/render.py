"""Render the remix from the project's arrangement.json (plan.py writes a first one; references/arrangement.md
describes every field).

    python render.py "<project>"

Builds every bus (the original's band, drums and bass where the arrangement places them; the voice's
passages, the original's own samples; the heavy beat; the effects, the impacts and tom fills on notes of the
chords under them and an echo's repeats turned down where its word would clash with the chord they land
on), sets the balance on the reference
section as the original's own (K-weighted, as heard), masters it (a slow 2:1 bus compressor, the
loudness target, a soft clipper at 4x the sample rate, a peak limiter) and writes:
    out/remix.wav            24-bit WAV, the remix
    work/buses/*.wav         each bus, for check.py
    work/buses/voice_*       the placed voice and its gain curve (check.py's same-sample check)
    work/remix_meta.json     what was placed where (check.py, export.py)
It prints each voice passage with the lines it holds, the levels it set and the loudness per section.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import dynamics as DY  # noqa: E402
import kit as KT  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

SR = C.SR
F32 = np.float32
ACC16 = (0.62, 0.3, 0.42, 0.3)   # 16ths: the beat strongest, then its "and": a beat finder must hear the beat
ACC8 = (0.62, 0.42)
ACC3 = (0.62, 0.3, 0.42)          # triplets (a 6/8 feel): the beat, then the third leading into the next
ACC6 = (0.62, 0.26, 0.36, 0.26, 0.42, 0.26)
ACCENTS = {4: ACC16, 2: ACC8, 3: ACC3, 6: ACC6}
frac = C.frac                     # a length in beats: 0.25, or "1/3"
MUSIC = ["band", "odrums", "obass", "kick", "snare", "hats", "ohats", "shaker", "ride", "toms", "roll"]
DRUMS = ["odrums", "kick", "snare", "hats", "ohats", "shaker", "ride", "toms", "roll"]
KIT = ["odrums", "kick", "snare", "hats", "ohats", "shaker", "ride", "crash", "toms", "roll"]
BUSES = ["band", "odrums", "obass", "kick", "snare", "hats", "ohats", "shaker", "ride", "crash", "toms", "impact", "roll",
         "riser", "fx", "vfx"]
GROUPS = {"music": MUSIC, "drums": DRUMS, "kit": KIT, "all": MUSIC + ["crash", "impact", "riser", "fx"]}

DEFAULT_LEVELS = dict(
    balance="original", kit_over_original=3.5, bass_over_original=3.0, kit_vs_voice=-1.5, bass_vs_voice=-8.5,
    odrums_db={"drop": 2.0, "peak": 2.0, "final": 2.0, "intro": 2.0, "outro": 2.0, "verse": 1.0, "build": 1.0},
    sidechain_bass={"intro": 0.5, "drop": 0.5, "peak": 0.5, "final": 0.5, "outro": 0.5},
    sidechain_band={"drop": 0.16, "peak": 0.2, "final": 0.18, "intro": 0.1, "outro": 0.12, "verse": 0.08, "build": 0.08},
    # (the open hats 21 dB under the original's drums: louder, their broadband attack on every "and" leaves a beat
    # finder's beat only about 1.1x its off-beat, a lock one small change from moving; see check.py's margin)
    kit={"kick": 0.5, "snare": -3.0, "hats": -16.0, "ohats": -21.0, "shaker": -19.0, "ride": -16.0},
    fx={"crash": -12.0, "impact": -7.0, "riser": -13.0, "fx": -11.0},
    toms_vs_snare=0.85, roll_vs_snare=0.6, vfx_vs_voice=0.3,
    voice_hp=90.0, voice_compressor="auto",
    reverb_voice={"intro": -14.0, "breakdown": -12.0, "outro": -16.0, "end": -14.0, "default": -24.0},
    band_rides=[], voice_rides=[], drum_bus_drive=0.9, breakdown_under_final=4.0, verse_under_drop=1.0)
DEFAULT_MASTER = dict(bus_comp_ratio=2.0, target=-5.0, clip_ceiling=-0.9, clip_knee=1.5, ceiling=-1.0)
# what the balance was set against (remix_meta's balance.anchor; check.py prints it too)
AGAINST = {"voice": "the voice",
           "implied": "where the original's own balance puts the voice against the band: no voice sings there",
           "band": "the band, as the lead: an instrumental"}


def grid_note(ar_grid: dict | None, an_grid: dict) -> str | None:
    """A warning when the arrangement's grid (plan.py copies the analysis' into it) is not the analysis' grid:
    analyze.py ran again since (a newer plugin's grid, other options). The parts are placed on the
    arrangement's grid, and the original's kick that hits.py takes on the analysis' then lands off the
    original's own hits."""
    if not ar_grid:
        return None
    a, b = C.Grid(ar_grid), C.Grid(an_grid)
    if len(a.parts) == len(b.parts) and all(abs(p["t0"] - q["t0"]) < 0.001 and abs(p["bpm"] - q["bpm"]) < 0.001
                                            for p, q in zip(a.parts, b.parts)):
        return None
    return (f"the arrangement's grid is not the analysis' (its beat 0 {1000 * (b.t0 - a.t0):+.0f} ms from the "
            "arrangement's): analyze.py ran again after plan.py. The parts are placed on the arrangement's grid, the "
            "original's kick (hits.py) was taken on the analysis': copy the analysis' \"grid\" into arrangement.json "
            "(when beat 0 moved less than half a beat the beat numbers stay) or plan again")


class Remix:
    def __init__(self, P: C.Project, AR: dict, A: dict, lines: list):
        self.P, self.AR, self.A, self.lines = P, AR, A, lines
        self.grid = C.Grid(AR.get("grid") or A["grid"])
        R = AR["remix"]
        self.bpm = float(R["bpm"])
        self.beat = 60.0 / self.bpm
        self.q = float(R.get("q", 1))
        self.lead = float(R.get("lead_in", 4))
        self.g0 = 0.05 + self.lead * self.beat
        self.end = float(R["end"])
        self.tail = float(R.get("tail", self.end + 8))
        self.bpb = int(R.get("beats_per_bar", self.grid.beats_per_bar))
        # how a beat divides (4: 16ths; 3: triplets, a 6/8 feel): the heartbeat's pickup, the fills, rolls,
        # echoes and repeats follow it
        self.sub = 3 if int(R.get("subdivision", self.grid.subdivision)) == 3 else 4
        self.key_pc, self.key_minor = C.parse_key(R.get("key") or A["key"]["name"])
        self.flats = C.uses_flats(self.key_pc, self.key_minor)
        self.cents = float(A.get("tuning", {}).get("cents", 0.0))
        # the analysis' chord on each of the original's beats: the band's chord wherever the remix places it
        self.per_beat = {int(k): c for k, c in A.get("chords", {}).get("per_beat", []) if c and c != "N"}
        self.N = int((self.G(self.tail) + 4.0) * SR)
        self.rng = np.random.default_rng(int(R.get("seed", 11)))
        self.sections = AR["sections"]
        self.lv = {**DEFAULT_LEVELS, **AR.get("levels", {})}
        for k in ("odrums_db", "sidechain_bass", "sidechain_band", "kit", "fx", "reverb_voice"):
            if isinstance(DEFAULT_LEVELS[k], dict):
                self.lv[k] = {**DEFAULT_LEVELS[k], **AR.get("levels", {}).get(k, {})}
        self.ms = {**DEFAULT_MASTER, **AR.get("master", {})}
        self.B = {k: np.zeros((self.N, 2), F32) for k in BUSES}
        self.vox = np.zeros((self.N, 2), F32)
        self.kicks = []
        self.warn = [w for w in [grid_note(AR.get("grid"), A["grid"])] if w]
        self.passages = []
        self.ob_cut = {}

    # ---------------------------------------------------------------- time
    def G(self, b):
        """Remix seconds of remix beat b."""
        return self.g0 + self.beat * np.asarray(b, dtype=np.float64)

    def K(self, k):
        """Original seconds of original beat k."""
        return self.grid.time(k)

    def ratio(self, k) -> float:
        """How much longer a stretch of the original sounds in the remix around original beat k."""
        r = self.q * self.beat / float(self.grid.period(k))
        return 1.0 if abs(r - 1) < 2e-4 else r

    def section_at(self, b):
        for s in self.sections:
            if s["start"] <= b < s["end"]:
                return s
        return None

    def role_at(self, b) -> str:
        s = self.section_at(b)
        return s["role"] if s else ("end" if b >= self.end else "lead")

    def by_role(self, table: dict, default=0.0):
        """Per-sample values from {role or section name: value}, stepping at the sections' starts."""
        out = np.full(self.N, table.get("default", default), dtype=np.float64)
        for s in self.sections + [dict(start=self.end, end=self.tail + 16, role="end", name="end")]:
            v = table.get(s["name"], table.get(s["role"], table.get("default", default)))
            a, b = max(0, int(self.G(s["start"]) * SR)), min(self.N, int(self.G(s["end"]) * SR))
            out[a:b] = v
        return out

    def gains(self, pts, ramp=0.004):
        """A gain curve (N, 1) that starts at 0 dB and steps to each [beat, dB] (or [beat, dB, ramp s]) in
        turn, each step ramped over +-ramp s."""
        t_all = np.arange(self.N) / SR
        xs, ys = [-1.0], [1.0]
        for pt in sorted(pts, key=lambda x: x[0]):
            b, dbv = float(pt[0]), float(pt[1])
            rp = float(pt[2]) if len(pt) > 2 else ramp
            tt = float(self.G(b))
            xs += [max(xs[-1] + 1e-6, tt - rp), max(xs[-1] + 2e-6, tt + rp)]
            ys += [ys[-1], 10 ** (dbv / 20)]
        return np.interp(t_all, xs, ys).astype(F32)[:, None]

    def rng_idx(self, a, b):
        return max(0, int(self.G(a) * SR)), min(self.N, int(self.G(b) * SR))

    def rms_db(self, x, b0, b1):
        a, b = self.rng_idx(b0, b1)
        return C.rms_db(x[a:b])

    def lufs(self, x, b0, b1):
        a, b = self.rng_idx(b0, b1)
        pre = min(a, int(0.2 * SR))
        return C.lufs(x[a:b], pre=x[a - pre:a] if pre else None)

    def add(self, buf, smp, t, g=1.0, pan=0.0):
        i = int(round(t * SR))
        if i >= len(buf) or i + len(smp) <= 0:
            return
        s = np.asarray(smp) * g
        if s.ndim == 1:
            s = C.st(s)
        if pan:
            s = s * np.array([np.sqrt(1 - pan), np.sqrt(1 + pan)])
        j = min(len(buf), i + len(s))
        a = max(0, -i)
        buf[i + a:j] += s[a:j - i].astype(buf.dtype)

    # ---------------------------------------------------------------- the original's parts
    @staticmethod
    def read(src, i0, i1):
        """src[i0:i1] as float64, silent where it reaches before the original's start or past its end (a
        pickup bar starts before the recording does)."""
        out = np.zeros((max(0, i1 - i0), 2))
        a, b = max(0, i0), min(len(src), i1)
        if b > a:
            out[a - i0:b - i0] = src[a:b]
        return out

    def place(self, dst, src, b0, b1, k0, xf=0.012):
        """Original beats from k0 of src to remix beats b0..b1. Equal-power fades of xf s end at the block's
        start and end, so adjacent blocks cross-fade just before their shared bar line and the downbeat's
        attack is whole. Stretched by WSOLA where the remix's tempo differs from the original's."""
        d0, d1 = int(round(self.G(b0) * SR)), int(round(self.G(b1) * SR))
        n = d1 - d0
        nx = min(int(xf * SR), max(0, n // 2))           # (a block shorter than two fades: shorter fades)
        r = self.ratio(k0)
        s0 = int(round(self.K(k0) * SR))
        a = max(0, min(nx, s0))                    # (no fade-in before the original's start: silence there)
        if r == 1.0:
            seg = self.read(src, s0 - a, s0 + n)
        else:
            ns = int(np.ceil((a + n) / r)) + 2 * nx
            raw = self.read(src, s0 - int(a / r), s0 - int(a / r) + ns)
            seg = KT.wsola(raw, r)[:a + n]
            if len(seg) < a + n:
                seg = np.concatenate([seg, np.zeros((a + n - len(seg), 2))])
        if a:
            seg[:a] *= np.sin(np.pi / 2 * np.linspace(0, 1, a))[:, None]
        if nx:
            seg[-nx:] *= np.cos(np.pi / 2 * np.linspace(0, 1, nx))[:, None]
        lo = d0 - a
        if lo < 0:
            seg, lo = seg[-lo:], 0
        hi = min(self.N, lo + len(seg))
        dst[lo:hi] += seg[:hi - lo].astype(dst.dtype)

    def blocks(self, name, src, xf):
        for blk in self.AR.get(name, []):
            b0, b1, k0 = float(blk[0]), float(blk[1]), float(blk[2])
            if b1 <= b0:
                continue
            # split where the original changes tempo, so each piece has one stretch ratio
            cuts = [p["k_start"] for p in self.grid.parts[1:] if k0 < p["k_start"] < k0 + (b1 - b0) / self.q]
            edges = [k0] + cuts + [k0 + (b1 - b0) / self.q]
            for ka, kb in zip(edges[:-1], edges[1:]):
                self.place(self.B[name if name == "band" else "o" + name], src, b0 + (ka - k0) * self.q,
                           b0 + (kb - k0) * self.q, ka, xf)

    # ---------------------------------------------------------------- the voice
    def sung_spans(self):
        """Where the voice sings, in original seconds: the lyric lines, or the voice's phrases."""
        if self.lines:
            return [(ln["on"], ln["end"]) for ln in self.lines]
        return [(p["on"], p["end"]) for p in self.A.get("phrases", [])]

    def snap(self, k: float, side: str) -> float:
        """A cut point near original beat k (seconds) where no word is sung: the quiet point between two
        lines nearest k (within 2 beats), else the quietest moment within a beat. Never inside a line."""
        t = float(self.K(k))
        per = float(self.grid.period(k))
        qs = [ln["quiet"] for ln in self.lines] if self.lines else [p["quiet"] for p in self.A.get("phrases", [])]
        spans = self.sung_spans()
        qs = [q for q in qs if abs(q - t) <= 2 * per and not any(on + 0.04 < q < en - 0.04 for on, en in spans)]
        if qs:
            return float(min(qs, key=lambda q: abs(q - t)))
        a, b = int((t - per) * SR), int((t + per) * SR)
        a, b = max(0, a), min(len(self.venv), b)
        if b <= a:
            return t
        c = (a + int(np.argmin(self.venv[a:b]))) / SR
        for on, en in spans:                       # inside a line: move to its edge on this side
            if on < c < en:
                c = on - 0.03 if side == "start" else en + 0.06
        return c

    def cut(self, s, e, fi=0.015, fo=0.08):
        x = self.V[max(0, int(round(s * SR))):int(round(e * SR))].astype(np.float64).copy()
        nfi, nfo = max(1, min(len(x) // 2, int(fi * SR))), max(1, min(len(x) // 2, int(fo * SR)))
        x[:nfi] *= np.linspace(0, 1, nfi)[:, None]
        x[-nfo:] *= (np.linspace(1, 0, nfo) ** 2)[:, None]
        return x

    def place_voice(self):
        for i, p in enumerate(self.AR.get("voice", [])):
            ka, kb, ab = float(p["from"]), float(p["to"]), float(p["at"])
            if p.get("snap", True):
                s, e = self.snap(ka, "start"), self.snap(kb, "end")
            else:
                s, e = float(self.K(ka)), float(self.K(kb))
            # the lines it holds, by its snapped cut points (a breath trimmed off below does not cut a line)
            inside = [ln["i"] for ln in self.lines if ln["on"] >= s - 0.02 and ln["end"] <= e + 0.02]
            partial = [ln["i"] for ln in self.lines if ln["i"] not in inside and ln["on"] < e and ln["end"] > s]
            trimmed = [0.0, 0.0]
            if p.get("trim", True):                # no breath after the last word, no bit of the line before
                ons = [ln["on"] for ln in self.lines if ln["i"] in inside]
                s1, e1 = C.trim_edges(self.V, s, e, 10 ** (self.vref / 20), first_on=min(ons) if ons else None)
                trimmed = [round(s1 - s, 3), round(e - e1, 3)]
                s, e = s1, e1
            r = self.ratio(ka)
            t0 = float(self.G(ab)) + (s - float(self.K(ka))) * r
            x = self.cut(s, e, p.get("fade_in", 0.015), p.get("fade_out", 0.08)) * 10 ** (p.get("gain_db", 0.0) / 20)
            if r != 1.0:
                x = KT.wsola(x, r)
            self.add(self.vox, x, t0)
            b0 = (t0 - self.g0) / self.beat
            b1 = b0 + len(x) / SR / self.beat
            # the voice's level where it is cut (80 ms), against its singing: a cut 12 dB or less under it clips a word
            cut_db = [self.voice_level_at(s), self.voice_level_at(e)]
            for side, lvl_c, tt in (("starts", cut_db[0], s), ("ends", cut_db[1], e)):
                if lvl_c > -12.0:
                    self.warn.append(f"\"{p.get('name', f'passage {i + 1}')}\" {side} where the voice still sings ({lvl_c:+.0f} dB "
                                     f"against its singing, at {C.mmss(tt)} in the original): a word is clipped there; "
                                     "end the passage a line earlier or later")
            self.passages.append(dict(name=p.get("name", f"passage {i + 1}"), s=round(s, 4), e=round(e, 4), k_from=ka, k_to=kb,
                                      at=ab, t0=round(t0, 5), b0=round(b0, 3), b1=round(b1, 3), r=r, lines=inside,
                                      partial=partial, cut_db=[round(x, 1) for x in cut_db], trimmed=trimmed,
                                      gain_db=p.get("gain_db", 0.0), fade_in=p.get("fade_in", 0.015),
                                      fade_out=p.get("fade_out", 0.08), len=len(x),
                                      # exact samples (check.py's same-sample check): source cut and placement
                                      i_s=max(0, int(round(s * SR))), i_e=int(round(e * SR)), i_t0=int(round(t0 * SR))))
        for i, a in enumerate(self.passages):
            for b in self.passages[i + 1:]:
                if not (a["b1"] <= b["b0"] + 0.15 or b["b1"] <= a["b0"] + 0.15):
                    self.warn.append(f"voice passages overlap: \"{a['name']}\" ({a['b0']:.2f}-{a['b1']:.2f}) and "
                                     f"\"{b['name']}\" ({b['b0']:.2f}-{b['b1']:.2f})")
            if a["partial"]:
                self.warn.append(f"\"{a['name']}\" cuts through line(s) {a['partial']}: a sung line should end whole")

    def voice_level_at(self, t: float) -> float:
        """The voice's level over the 80 ms around original second t, in dB against its singing (the 95th
        percentile of its level where it sounds)."""
        i = int(round(t * SR))
        a, b = max(0, i - int(0.04 * SR)), min(len(self.venv), i + int(0.04 * SR))
        if b <= a:
            return -120.0
        return float(10 * np.log10(np.mean(self.venv[a:b] ** 2) + 1e-18) - self.vref)

    def word_onset(self, k_end, back=3.5):
        """Original beat where a line's last word starts, and the voice's dip ahead of it in dB against the
        line (common.last_word)."""
        return C.last_word(self.venv, self.grid, k_end, back)

    def dip_ahead(self, k_on, k_end) -> float:
        """The voice's quietest 30 ms level in the 0.12 s before original beat k_on, in dB against the 90th
        percentile of its level from k_on to k_end: how far it falls ahead of a word given by hand."""
        n = len(self.venv)
        i = int(float(self.K(k_on)) * SR)
        pre = self.venv[max(0, i - int(0.12 * SR)):max(1, i)]
        word = self.venv[min(i, n - 1):max(min(i, n - 1) + 1, min(n, int(float(self.K(k_end)) * SR)))]
        return float(20 * np.log10((pre.min() + 1e-12) / (np.percentile(word, 90) + 1e-12)))

    # ---------------------------------------------------------------- the chords under the remix
    def chord_at(self, b):
        """The band's chord at remix beat b (the chord of the original's beat placed there), None where no band
        plays or no chord is heard."""
        for b0, b1, k0 in self.AR.get("band", []):
            if b0 <= b < b1:
                return self.per_beat.get(int(np.floor(k0 + (b - b0) / self.q + 1e-6)))
        return None

    def chords_over(self, b0, b1, step=0.25) -> list[str]:
        """The chords from remix beat b0 to b1, in order, each once in a row."""
        out = []
        for b in np.arange(b0, max(b1, b0 + 1e-6), step):
            c = self.chord_at(float(b))
            if c and (not out or out[-1] != c):
                out.append(c)
        return out

    def tones_over(self, b0, b1) -> list[int]:
        """The pitch classes every chord from b0 to b1 shares; else the first chord's; the key's own chord where
        no chord is heard."""
        over = self.chords_over(b0, b1)
        if not over:
            return C.chord_tones(C.key_name(self.key_pc, self.key_minor))
        common = set.intersection(*(set(C.chord_tones(c)) for c in over))
        return sorted(common) if common else C.chord_tones(over[0])

    def pitch_classes(self, x) -> np.ndarray:
        """The notes a voice sings in x, as weights per pitch class (its level where it holds a clear note), on
        the recording's own semitones."""
        _, f0, lvl = C.voice_pitch(np.asarray(x, dtype=np.float64))
        w = np.zeros(12)
        okf = np.isfinite(f0)
        if okf.any():
            pcs = np.round(C.midi_of(f0[okf]) - self.cents / 100).astype(int) % 12
            np.add.at(w, pcs, lvl[okf])
        return w

    def remix_beat_of(self, t_orig):
        for p in self.passages:
            if p["s"] <= t_orig < p["e"]:
                return (p["t0"] + (t_orig - p["s"]) * p["r"] - self.g0) / self.beat
        return None

    # ---------------------------------------------------------------- the beat
    def hit(self, inst, p, g):
        K_ = self.kit
        if g <= 0:
            return
        if inst == "kick":
            self.add(self.B["kick"], K_.kick, self.G(p) - KT.KPRE, g)
            self.kicks.append(float(self.G(p)))
        elif inst == "heartbeat":                        # (its "da" a 16th before, a triplet in a 6/8 feel)
            self.add(self.B["kick"], K_.ghost, self.G(p - 1.0 / self.sub) - KT.KPRE, g * 0.42)
            self.hit("kick", p, g)
        elif inst == "back":
            self.add(self.B["snare"], K_.back, self.G(p), g)
        elif inst == "snare":
            self.add(self.B["snare"], K_.snare, self.G(p), g)
        elif inst == "clap":
            self.add(self.B["snare"], K_.clap, self.G(p), g)
        elif inst == "hats":
            self.add(self.B["hats"], K_.chh[self.rng.integers(4)], self.G(p) + self.rng.normal(0, 0.0015),
                     g * 10 ** (self.rng.normal(0, 1.2) / 20))
        elif inst == "ohats":
            self.add(self.B["ohats"], K_.ohh, self.G(p), g)
        elif inst == "shaker":
            self.add(self.B["shaker"], K_.shk[self.rng.integers(4)], self.G(p) - 0.003, g * 10 ** (self.rng.normal(0, 1.0) / 20))
        elif inst == "ride":
            self.add(self.B["ride"], K_.ride, self.G(p), g)
        else:
            self.warn.append(f"unknown instrument {inst!r}")

    def positions(self, e, s0, s1):
        a = s0 + float(e.get("from", 0.0))
        to = e.get("to")
        b = s1 if to is None else (s1 + float(to) if float(to) < 0 else s0 + float(to))
        a, b = max(a, s0), min(b, s1)
        out = []
        if "on" in e:
            bar = np.floor(a / self.bpb) * self.bpb
            while bar < b:
                for o in e["on"]:
                    p = bar + frac(o)
                    if a - 1e-9 <= p < b - 1e-9:
                        out.append(p)
                bar += self.bpb
        else:
            step = frac(e.get("step", 1.0))
            i = int(np.ceil((a - 1e-9) / step))
            while i * step < b - 1e-9:                   # (multiples, not a sum: thirds would drift)
                out.append(float(i * step))
                i += 1
        return sorted(out), a, b

    def render_beat(self):
        for sec in self.sections:
            for e in self.AR.get("beat", {}).get(sec["name"], []):
                pos, a, b = self.positions(e, sec["start"], sec["end"])
                lvl = e.get("level", 1.0)
                step = frac(e.get("step", 1.0)) if "on" not in e else None
                n = round(1 / step) if step else 0
                acc = ACCENTS.get(n) if step and abs(n * step - 1) < 1e-9 and e.get("accent", True) else None
                for p in pos:
                    g = lvl if not isinstance(lvl, (list, tuple)) else lvl[0] + (lvl[1] - lvl[0]) * (p - a) / max(1e-9, b - a)
                    if acc:
                        g *= acc[int(round(p / step)) % len(acc)]
                    self.hit(e["inst"], p, g)

    # ---------------------------------------------------------------- events
    def events(self):
        K_ = self.kit
        for ev in self.AR.get("events", []):
            ty = ev["type"]
            g = ev.get("level", 1.0)
            if ty == "crash":
                self.add(self.B["crash"], K_.crash, self.G(ev["at"]), g)
            elif ty == "impact":                         # its sub on a note of every chord its tail rings over
                over = self.chords_over(ev["at"], ev["at"] + 1.6 / self.beat)
                pc = C.PC[ev["note"]] if ev.get("note") in C.PC else KT.note_over(over, self.key_pc)
                self.add(self.B["impact"], K_.impact(pc), self.G(ev["at"]), g)
                self.added.append(dict(type="impact", at=round(float(ev["at"]), 2), notes=[C.note_name(pc, self.flats)],
                                       chords=over, given="note" in ev))
            elif ty == "reverse_crash":
                self.add(self.B["fx"], K_.rcrash, self.G(ev["at"]) - 2 * self.beat, ev.get("level", 0.7))
            elif ty == "tom_fill":                       # n hits a step apart (16ths; triplets in a 6/8 feel)
                n = int(ev.get("n", ev.get("n16", 2 * self.sub)))
                stp = frac(ev.get("step", 1.0 / self.sub))
                names, over = [], []
                for i in range(n):                       # down the tones of the chord under each hit
                    x = ev["at"] - (n - i) * stp
                    lad = KT.tom_ladder(self.tones_over(x, x + 0.5), self.key_pc)
                    m = lad[min(len(lad) - 1, i * len(lad) // n)]
                    self.add(self.B["toms"], K_.tom(m), self.G(x), ev.get("level", 0.9) * (0.75 + 0.25 * i / max(1, n - 1)))
                    names.append(C.note_name(m % 12, self.flats))
                    over.append(self.chords_over(x, x + 0.5))
                self.added.append(dict(type="tom_fill", at=round(float(ev["at"]), 2), notes=names, chords=over))
            elif ty == "snare_roll":                     # quarters, 8ths, 16ths, 32nds (beats, 3rds, 6ths, 12ths)
                b0, end, g0 = ev["from"], ev["to"], ev.get("level", 0.25)
                stg = (1.0, 0.5, 0.25, 0.125) if self.sub == 4 else (1.0, 1 / 3, 1 / 6, 1 / 12)
                x = b0
                while x < end - 1e-6:
                    u = (x - b0) / (end - b0)
                    self.add(self.B["roll"], K_.snare, self.G(x), g0 + (1 - g0) * u ** 1.4)
                    x += stg[0] if u < 0.25 else stg[1] if u < 0.5 else stg[2] if u < 0.85 else stg[3]
            elif ty == "snare_fill":                     # a beat of 16ths (of triplets in a 6/8 feel)
                lv = ev.get("levels", (0.35, 0.45, 0.6, 0.8) if self.sub == 4 else (0.4, 0.6, 0.8))
                stp = frac(ev.get("step", 1.0 / self.sub))
                for i, gg in enumerate(lv):
                    self.add(self.B["snare"], K_.snare, self.G(ev["at"] + i * stp), gg)
            elif ty == "riser":
                t0, t1 = float(self.G(ev["from"])), float(self.G(ev["to"]))
                self.add(self.B["riser"], K_.noise_riser(t1 - t0), t0, g)
            elif ty == "downlifter":
                t0 = float(self.G(ev["at"]))
                self.add(self.B["riser"], K_.downlifter(float(ev.get("beats", 4)) * self.beat), t0, ev.get("level", 0.5))
            elif ty in ("kick", "heartbeat"):
                self.hit(ty, float(ev["at"]), ev.get("level", 0.8))
            elif ty in ("gap", "beat_repeat", "echo", "reverse_swell"):
                continue                                  # (later: they work on the placed buses)
            else:
                self.warn.append(f"unknown event type {ty!r}")

    def echo_throws(self):
        for ev in self.AR.get("events", []):
            if ev["type"] != "echo":
                continue
            if "line" in ev or "phrase" in ev:
                key, items = ("line", self.lines) if "line" in ev else ("phrase", self.A.get("phrases", []))
                i = int(ev[key])
                if not 0 <= i < len(items):
                    self.warn.append(f"echo on {key} {i}: there is no such {key} (" + (
                        f"0-{len(items) - 1} in {'work/lines.json' if key == 'line' else 'the analysis'})" if items
                        else "none; give \"word\": [k_on, k_end])"))
                    continue
                k_end = items[i]["k_end"]
            elif "word" in ev:
                k_end = ev["word"][1]
            else:
                self.warn.append(f"echo event needs line, phrase or word: {ev}")
                continue
            if "word" in ev:
                on = float(ev["word"][0])
                dip = self.dip_ahead(on, k_end)
            else:
                on, dip = self.word_onset(k_end)
            s, e = float(self.K(on)), float(self.K(k_end + 0.4))
            b = ev.get("at") if ev.get("at") is not None else self.remix_beat_of(s + 0.02)
            if b is None:
                self.warn.append(f"echo on {ev}: that word is in no voice passage (give \"at\")")
                continue
            what = (f"line {ev['line']}" if "line" in ev else f"phrase {ev['phrase']}" if "phrase" in ev
                    else f"the word at beat {on:g}")
            if dip > C.BREATH_DB:              # sung on out of the word before: the echo would repeat its end too
                self.warn.append(f"echo on {what}: its word is sung on out of the one before it (the voice only "
                                 f"{-dip:.0f} dB down ahead of it, at {C.mmss(s)} in the original), so every repeat "
                                 "starts with a cut-off bit of the line; echo a line whose last word follows a breath, "
                                 "or give \"word\": [k_on, k_end] with the voice quiet before k_on")
            self.echo_cuts.append(dict(at=round(float(b), 2), what=what, dip_db=round(dip, 1)))
            x = self.cut(s - 0.01, e, 0.005, 0.12).mean(1)
            beats = frac(ev.get("beats", 0.75 if self.sub == 4 else 2 / 3))   # (a dotted 8th; two triplets)
            fb, taps = ev.get("fb", 0.48), int(ev.get("taps", 5))
            # each repeat in harmony with the chords it lands on: turned down where the word clashes with them
            pcw = self.pitch_classes(x) if ev.get("gate", True) else None
            word_b = len(x) / SR / self.beat
            gains = []
            for n in range(1, taps + 1):
                land = float(b) + n * beats
                gg = 1.0 if pcw is None else C.harmony_gate(pcw, self.chords_over(land, land + word_b))
                gains.append(round(gg, 2))
                y = C.filt(C.filt(x, "high", 450, 2), "low", 5200 / (1 + 0.35 * n), 2) * ev.get("level", 1.0) * fb ** (n - 1)
                self.add(self.B["vfx"], y, self.G(b) - 0.01 + n * beats * self.beat, gg, pan=0.6 if n % 2 else -0.6)
            self.echoes.append(round(float(b), 2))
            self.echo_gates.append(dict(at=round(float(b), 2), what=what, gains=gains))

    def reverse_swells(self):
        for ev in self.AR.get("events", []):
            if ev["type"] != "reverse_swell":
                continue
            bus = ev.get("bus", "band")
            src = self.vox if bus == "voice" else self.B.get(bus)
            if src is None:
                self.warn.append(f"reverse_swell from unknown bus {bus!r}")
                continue
            i0 = int(self.G(ev["src"]) * SR)
            x = src[max(0, i0):i0 + int(float(ev.get("beats", 2)) * self.beat * SR)].astype(np.float64)
            if not len(x) or np.abs(x).max() < 1e-7:
                continue
            w = np.stack([ss.fftconvolve(x[:, c], self.hall[:, c]) for c in range(2)], 1)[::-1]
            if ev.get("lp"):
                w = C.filt(w, "low", ev["lp"], 2)
            w = w / (np.abs(w).max() + 1e-9)
            w *= np.linspace(0, 1, len(w))[:, None] ** 1.5
            self.add(self.B["fx"], w, self.G(ev["into"]) - len(w) / SR, ev.get("level", 0.5))

    def tvf_part(self, x, b0, b1, cut, kind, order=2, xf=0.01):
        i0, i1 = self.rng_idx(b0, b1)
        if i1 - i0 < 64:
            return
        t0 = i0 / SR
        y = C.tvf(x[i0:i1].astype(np.float64), lambda tf: cut(tf + t0), kind, order)
        n = min(int(xf * SR), (i1 - i0) // 2)
        w = np.ones(i1 - i0)
        w[:n] = np.linspace(0, 1, n)
        w[-n:] = np.linspace(1, 0, n)
        x[i0:i1] = (w[:, None] * y + (1 - w[:, None]) * x[i0:i1]).astype(x.dtype)

    def curve(self, pts):
        xs = np.array([float(self.G(b)) for b, _ in pts])
        ys = np.log(np.maximum(np.array([v for _, v in pts], dtype=float), 1.0))
        return lambda t: np.exp(np.interp(t, xs, ys))

    def filters(self):
        for f in self.AR.get("filters", []):
            buses = []
            for name in f.get("buses", ["band"]):
                buses += GROUPS.get(name, [name])
            cut = self.curve(f["points"])
            for name in dict.fromkeys(buses):
                x = self.vox if name == "voice" else self.B.get(name)
                if x is None:
                    self.warn.append(f"filter on unknown bus {name!r}")
                    continue
                self.tvf_part(x, f["from"], f["to"], cut, f.get("type", "lp"), int(f.get("order", 2)))

    def gaps_and_repeats(self):
        pts = []
        for ev in sorted((e for e in self.AR.get("events", []) if e["type"] == "gap"), key=lambda e: e["from"]):
            pts += [(ev["from"], -80.0), (ev["to"], 0.0)]
        if pts:
            gap = self.gains(pts, 0.003)
            for k in MUSIC:
                self.B[k] *= gap
        for ev in self.AR.get("events", []):
            if ev["type"] != "beat_repeat":
                continue
            buses = []
            for name in ev.get("buses", ["odrums", "kick", "snare", "hats", "ohats", "shaker", "ride"]):
                buses += GROUPS.get(name, [name])
            for k in dict.fromkeys(buses):
                x = self.B.get(k)
                if x is None:
                    self.warn.append(f"beat_repeat on unknown bus {k!r}")
                    continue
                i0 = int(self.G(ev["from"]) * SR)
                n = int((self.G(ev["to"]) - self.G(ev["from"])) * SR)
                if i0 < 0:
                    i0, n = 0, n + i0
                sl = int(frac(ev.get("slice", 0.5 if self.sub == 4 else 1 / 3)) * self.beat * SR)
                if sl < 64 or i0 + sl > len(x):
                    continue
                src = x[i0:i0 + sl].copy()
                w = np.ones(sl, F32)
                f = int(0.002 * SR)
                w[:f] = np.linspace(0, 1, f)
                w[-f:] = np.linspace(1, 0, f)
                for r in range(min(n, len(x) - i0) // sl):
                    x[i0 + r * sl:i0 + (r + 1) * sl] = src * w[:, None]

    # ---------------------------------------------------------------- levels
    def sung_share(self, s) -> float:
        """The share of section s's beats where a voice passage is placed."""
        n = sum(max(0.0, min(p["b1"], s["end"]) - max(p["b0"], s["start"])) for p in self.passages)
        return n / max(1e-9, s["end"] - s["start"])

    def reference(self):
        """The section the balance and the loudness target are set on: levels.reference, else the first sung
        drop (or final), else the first drop, final or peak, else the whole remix."""
        ref = self.lv.get("reference")
        if ref:
            return float(ref[0]), float(ref[1])
        drops = [s for s in self.sections if s["role"] in ("drop", "final", "peak")]
        for s in drops:
            if self.sung_share(s) >= 0.25:
                return float(s["start"]), float(s["end"])
        if drops:
            return float(drops[0]["start"]), float(drops[0]["end"])
        return float(self.sections[0]["start"]), float(self.sections[-1]["end"])

    def balance_section(self, lead="vocals"):
        """The loudest section of the analysis where the lead (the voice; the band in an instrumental), the
        drums and the bass all play."""
        best = None
        for s in self.A["sections"]:
            if s.get(lead + "_bars", 0) and s.get("drums_bars", 0) and s.get("bass_bars", 0):
                if best is None or s["lufs"] > best["lufs"]:
                    best = s
        return best

    def original_balance(self, lead="vocals"):
        """The original's own balance in balance_section(): K-weighted levels of the drums, the bass and the
        band against the lead (dB). Against the voice, measured where it sings (its 400 ms blocks within 15 dB
        of its loudest), as the remix's balance is."""
        best = self.balance_section(lead)
        if best is None:
            return None
        cut = self.ob_cut
        if lead == "vocals" and cut.get("k") == best["k"] and all(n in cut for n in ("vocals", "drums", "bass", "band")):
            sel = self.sung_blocks(cut["vocals"])
            if sel is not None and sel.mean() >= 0.2:
                L = {n: self.lufs_on(cut[n], sel) for n in ("vocals", "drums", "bass", "band")}
                return dict(section=best["k"], drums=round(L["drums"] - L["vocals"], 2),
                            bass=round(L["bass"] - L["vocals"], 2), band=round(L["band"] - L["vocals"], 2), sung=True)
        return dict(section=best["k"], drums=best["drums"] - best[lead], bass=best["bass"] - best[lead],
                    band=best["band"] - best[lead])

    @staticmethod
    def blocks_ms(x, blk=0.4):
        """K-weighted mean square of each 400 ms block of x."""
        n = int(blk * SR)
        m = len(x) // n
        if m < 1:
            return np.zeros(0)
        k = C.kweight(np.asarray(x[:m * n], dtype=np.float64))
        p = (k ** 2).sum(1) if k.ndim == 2 else k ** 2
        return p.reshape(m, n).mean(1)

    def sung_blocks(self, v):
        """Which 400 ms blocks of v the voice sings in: within 15 dB of its loudest (its 90th percentile)."""
        e = 10 * np.log10(self.blocks_ms(v) + 1e-20)
        if not len(e):
            return None
        return e > max(float(np.percentile(e, 90)) - 15.0, -70.0)

    def lufs_on(self, x, sel) -> float:
        """K-weighted level of x over the blocks sel marks (LUFS)."""
        e = self.blocks_ms(x)
        n = min(len(e), len(sel))
        s = sel[:n]
        return float(-0.691 + 10 * np.log10(e[:n][s].mean() + 1e-12)) if s.any() else -240.0

    def levels(self):
        B, lv = self.B, self.lv
        r0, r1 = self.reference()
        self.ref = (r0, r1)
        # the original drums louder in the drops: the beat of a dance remix
        odb = self.by_role(lv["odrums_db"], 0.0)
        B["odrums"] *= (10 ** (ss.sosfiltfilt(C.sos("low", 30), odb) / 20)).astype(F32)[:, None]
        # sidechain: the kick ducks the bass and the band
        rel = 0.55 * self.beat
        B["obass"] *= DY.duck(self.kicks, self.N, self.by_role(lv["sidechain_bass"]), rel)[:, None]
        B["band"] *= DY.duck(self.kicks, self.N, self.by_role(lv["sidechain_band"]), rel)[:, None]
        if lv["band_rides"]:
            B["band"] *= self.gains(lv["band_rides"], 0.01)

        # the voice: high-pass, its own compressor where its syllables jump out, rides
        vox = C.filt(self.vox.astype(np.float64), "high", float(lv["voice_hp"]), 2)
        vk0 = self.lufs(vox, r0, r1)
        vg = np.ones(self.N)
        sl = DY.sung_level(vox)
        crest = 20 * np.log10(np.abs(vox).max() + 1e-12) - sl
        use_comp = lv["voice_compressor"] is True or (lv["voice_compressor"] == "auto" and crest > 13.0)
        self.voice_comp = dict(crest_db=round(float(crest), 1), used=bool(use_comp))
        if use_comp:
            gc = DY.comp_gain(vox, sl + 2.0, 3.0, att=0.002, rel=0.08)
            sl1 = DY.sung_level(vox * gc[:, None])
            gl = DY.limiter_gain(np.abs(vox * gc[:, None]).max(1), 10 ** ((sl1 + 9.0) / 20))
            vg = gc * gl
            vg *= 10 ** ((vk0 - self.lufs(vox * vg[:, None], r0, r1)) / 20)   # its level in the reference as before
            self.voice_comp.update(crest_after_db=round(float(20 * np.log10(np.abs(vox * vg[:, None]).max() + 1e-12)
                                                              - DY.sung_level(vox * vg[:, None])), 1))
        if lv["voice_rides"]:
            vg = vg * self.gains(lv["voice_rides"], 0.05)[:, 0]
        self.vgain = vg.astype(F32)
        vox_bus = (vox * vg[:, None]).astype(F32)

        VREF = self.rms_db(vox_bus, r0, r1)
        DREF = self.rms_db(B["odrums"], r0, r1)
        if DREF < VREF - 40:
            DREF = VREF - 3.0
        if DREF < -100:                              # (no drums and no voice in the reference: from the band)
            DREF = self.rms_db(B["band"], r0, r1) - 3.0
        kit = lv["kit"]
        for k in ("kick", "snare", "hats", "ohats", "shaker"):
            if np.abs(B[k]).max() > 0:
                lvl = self.rms_db(B[k], r0, r1)
                if lvl < -150:                       # (nothing of it in the reference: set it where it plays)
                    lvl = C.rms_db(B[k][np.abs(B[k]).max(1) > 0])
                B[k] *= 10 ** ((DREF + kit[k] - lvl) / 20)
        if np.abs(B["ride"]).max() > 0:
            act = np.abs(B["ride"]).max(1) > 1e-6
            B["ride"] *= 10 ** ((DREF + kit["ride"] - C.rms_db(B["ride"][act])) / 20)
        spk = np.abs(B["snare"]).max() or 1.0
        B["toms"] *= lv["toms_vs_snare"] * spk / (np.abs(B["toms"]).max() + 1e-9)
        B["roll"] *= lv["roll_vs_snare"] * spk / (np.abs(B["roll"]).max() + 1e-9)
        for k in ("crash", "impact", "riser", "fx"):
            B[k] *= 10 ** (lv["fx"][k] / 20) / (np.abs(B[k]).max() + 1e-9)
        B["vfx"] *= lv["vfx_vs_voice"] * np.abs(vox_bus).max() / (np.abs(B["vfx"]).max() + 1e-9)

        # the balance of the reference, K-weighted: the original's own, the kit a little heavier. Measured where
        # the voice sings: a drop with a stretch of no voice (an interlude, a held breath) would otherwise read the
        # voice too low, and the beat set against it would come out lighter than meant
        ob = self.original_balance()
        a, b = self.rng_idx(r0, r1)
        VK, BK = self.lufs(vox_bus, r0, r1), self.lufs(B["band"], r0, r1)
        sel = self.sung_blocks(vox_bus[a:b]) if VK > BK - 20 else None
        sung = sel is not None and sel.mean() >= 0.2
        L = (lambda x: self.lufs_on(x[a:b], sel)) if sung else (lambda x: self.lufs(x, r0, r1))
        if sung:
            VK, BK = L(vox_bus), L(B["band"])
        anchor = "voice"
        if VK < -70 and BK < -70:
            self.warn.append(f"neither the voice nor the band plays in the reference (beats {r0:g}-{r1:g}): the balance "
                             "is set on silence; give levels.reference a sung drop")
        elif VK < BK - 20:
            # no voice sings in the reference: where the original's own balance puts it against the band, or,
            # in an instrumental (no voice in the original, or only what the separator left of the band in
            # it), the band leads as the voice would
            if ob and ob["band"] < 15:
                VK, anchor = BK - ob["band"], "implied"
            else:
                VK, anchor, ob = BK, "band", self.original_balance("band")
        if lv["balance"] == "original" and ob:
            # heavier than the original's own: the kit 3.5 dB and the bass 3 dB up against the voice, which
            # stays on top (no voice to keep on top in an instrumental: the original's balance, heavier)
            kit_vs = ob["drums"] + float(lv["kit_over_original"])
            bass_vs = ob["bass"] + float(lv["bass_over_original"])
            if anchor != "band":
                kit_vs, bass_vs = float(np.clip(kit_vs, -3.0, 0.0)), float(np.clip(bass_vs, -10.0, -5.0))
        else:
            kit_vs, bass_vs = float(lv["kit_vs_voice"]), float(lv["bass_vs_voice"])
        kit_k = L(sum(B[k] for k in KIT))
        if kit_k > -100:
            gk = 10 ** ((VK + kit_vs - kit_k) / 20)
            for k in KIT:
                B[k] *= gk
        else:
            self.warn.append(f"no beat plays in the reference (beats {r0:g}-{r1:g}): the kit is left as set; give "
                             "levels.reference a section with the beat")
        bk = L(B["obass"])
        gb = 10 ** ((VK + bass_vs - bk) / 20) if bk > -100 else 1.0
        B["obass"] *= gb
        self.balance = dict(reference=[r0, r1], original=ob, anchor=anchor, voice_lufs=round(VK, 1),
                            kit_vs_voice=round(kit_vs, 1), bass_vs_voice=round(bass_vs, 1),
                            band_vs_voice=round(L(B["band"]) - VK, 1),
                            sung_share=round(float(sel.mean()), 2) if sung else None)
        # the drum bus: the original's drums and the new hits saturated together (one kit, not layers)
        dsum = B["odrums"] + B["kick"] + B["snare"] + B["toms"]
        a, b = self.rng_idx(r0, r1)
        kpk = float(lv["drum_bus_drive"]) * np.percentile(np.abs(dsum[a:b]), 99.9)
        if kpk > 1e-6:
            scale = np.where(np.abs(dsum) > 1e-9, kpk * np.tanh(dsum / kpk) / np.where(np.abs(dsum) > 1e-9, dsum, 1), 1.0).astype(F32)
            for k in ("odrums", "kick", "snare", "toms"):
                B[k] *= scale
        del dsum
        # reverbs: a hall on the voice (more in the roomy parts) and the effects, a room on the snare
        rv = self.by_role(self.lv["reverb_voice"], -24.0)
        rv = 10 ** (ss.sosfiltfilt(C.sos("low", 2), rv) / 20)
        hall_in = rv[:, None] * vox_bus + 0.5 * B["vfx"] + 0.25 * B["impact"] + 0.15 * B["crash"] + 0.12 * B["toms"]
        room_in = 0.45 * B["snare"] + 0.3 * B["roll"] + 0.15 * B["toms"] + 0.05 * B["ohats"]
        wet = np.zeros((self.N, 2))
        for src, irr, g in ((hall_in, self.hall, 0.45), (room_in, self.room, 0.5)):
            w = np.stack([ss.fftconvolve(src[:, c], irr[:, c])[:self.N] for c in range(2)], 1)
            wet += g * C.filt(w, "high", 220, 2)
        B["wet"] = wet.astype(F32)
        B["vox"] = vox_bus

    # ---------------------------------------------------------------- master
    def breakdown_ride(self, mix):
        """The breakdown low before the final: where the band and the voice alone are not
        levels.breakdown_under_final LU under the final (a song whose voice carries its loudness: dropping the
        beat hardly lowers it), the whole mix rides down there by the difference, rising back through the build
        that follows. Returns (the gain curve, the dB per breakdown) or None."""
        want = float(self.lv.get("breakdown_under_final") or 0.0)
        secs = self.sections
        fin = next((s for s in secs if s["role"] == "final"), None)
        if want <= 0 or fin is None:
            return None
        F = self.lufs(mix, fin["start"], fin["end"])
        pts, rides = [], []
        for i, s in enumerate(secs):
            if s["role"] != "breakdown" or s["end"] > fin["start"] + 1e-6:
                continue
            d = self.lufs(mix, s["start"], s["end"]) - (F - want)
            if d <= 0.25:
                continue
            nxt = secs[i + 1] if i + 1 < len(secs) else None
            pts.append([s["start"], -d, 0.6])
            if nxt is not None and nxt["role"] == "build":     # rising back through the build
                pts.append([(nxt["start"] + nxt["end"]) / 2, 0.0, (nxt["end"] - nxt["start"]) / 2 * self.beat])
            elif nxt is not None:
                pts.append([nxt["start"], 0.0, 0.05])
            rides.append(round(-d, 1))
        return (self.gains(pts)[:, 0], rides) if pts else None

    def verse_ride(self, mix):
        """The verses under the drops: where a verse is not levels.verse_under_drop LU under the drops and the
        final (a voice that carries the song's loudness keeps a verse as loud as a chorus, and the drop then
        does not lift), the whole mix rides down there by the difference, back up over half a beat into what
        follows. Returns (the gain curve, the dB per verse) or None."""
        want = float(self.lv.get("verse_under_drop") or 0.0)
        secs = self.sections
        drops = [self.lufs(mix, s["start"], s["end"]) for s in secs if s["role"] in ("drop", "final")]
        if want <= 0 or not drops:
            return None
        top = float(np.median(drops))
        pts, rides = [], []
        for i, s in enumerate(secs):
            if s["role"] != "verse":
                continue
            d = self.lufs(mix, s["start"], s["end"]) - (top - want)
            if d <= 0.25:
                continue
            nxt = secs[i + 1] if i + 1 < len(secs) else None
            pts.append([s["start"], -d, 0.3])
            pts.append([nxt["start"] if nxt else s["end"], 0.0, self.beat / 2])
            rides.append(round(-d, 1))
        return (self.gains(pts)[:, 0], rides) if pts else None

    def master(self):
        r0, r1 = self.ref
        mix = np.zeros((self.N, 2))
        for v in self.B.values():
            mix += v
        mix = C.filt(mix, "high", 28, 2)
        end = min(self.N, int((self.G(self.tail) + 2.5) * SR))
        fe = int(2.0 * SR)
        mix[end:] = 0
        mix[end - fe:end] *= np.linspace(1, 0, fe)[:, None] ** 2
        mix = mix[:end + int(0.2 * SR)]
        a, b = self.rng_idx(r0, r1)
        st = {}
        ms = self.ms
        ride = self.breakdown_ride(mix)
        if ride is not None:
            mix *= ride[0][:len(mix), None]
            st["breakdown_ride_db"] = ride[1]
        ride = self.verse_ride(mix)
        if ride is not None:
            mix *= ride[0][:len(mix), None]
            st["verse_ride_db"] = ride[1]
        if ms["bus_comp_ratio"] and ms["bus_comp_ratio"] > 1:
            lv_d = 10 * np.log10(np.mean((mix[a:b] ** 2).mean(1)) + 1e-20)
            gc = DY.comp_gain(mix, lv_d + 1.0, float(ms["bus_comp_ratio"]))
            mix *= gc[:, None]
            st["bus_comp_db"] = round(float(-20 * np.log10(np.median(gc[a:b]))), 1)
        mix *= 10 ** ((float(ms["target"]) - self.lufs(mix, r0, r1)) / 20)
        ceil_c, knee = 10 ** (float(ms["clip_ceiling"]) / 20), float(ms["clip_knee"])
        st["clipped_pct"] = round(float(100 * np.mean(np.abs(mix[a:b]) > ceil_c * 10 ** (-knee / 20))), 1)
        mix = DY.os_clip(mix, ceil_c, knee)
        ceil = 10 ** (float(ms["ceiling"]) / 20)
        g = DY.limiter_gain(np.abs(mix).max(1), ceil)
        mix = np.clip(mix * g[:, None], -ceil, ceil)
        st["limiter_db_median"] = round(float(-20 * np.log10(np.median(g[a:b]))), 1)
        st["limiter_db_max"] = round(float(-20 * np.log10(g.min())), 1)
        self.master_stats = st
        return mix

    # ---------------------------------------------------------------- run
    def run(self):
        P = self.P
        print(f"remix: {self.bpm:g} BPM, {self.bpb} beats a bar, {len(self.sections)} sections, beats -{self.lead:g}..{self.tail:g} "
              f"({(self.N / SR):.0f} s)", flush=True)
        self.V = C.load_audio(P.need(P.stem("vocals") or P.stems / "vocals.wav", "separate.py"))
        self.venv = np.sqrt(np.maximum(uniform_filter1d(self.V.mean(1).astype(np.float64) ** 2, int(0.03 * SR)), 0))
        lv_ = 20 * np.log10(self.venv[::220] + 1e-9)
        self.vref = float(np.percentile(lv_[lv_ > -70], 95)) if np.any(lv_ > -70) else -20.0
        bs = self.balance_section()                  # (the original's own balance is measured on its parts there)
        if bs:
            ia, ib = max(0, int(self.K(bs["k"][0]) * SR)), int(self.K(bs["k"][1]) * SR)
            self.ob_cut = dict(k=bs["k"], vocals=self.V[ia:ib])
        for name, stem, xf in (("band", "band", 0.03), ("drums", "drums", 0.012), ("bass", "bass", 0.02)):
            src = C.load_audio(P.need(P.stem(stem) or P.stems / f"{stem}.wav", "separate.py"))
            self.blocks(name, src, xf)
            if bs:
                self.ob_cut[name] = src[ia:ib].copy()
            del src
        self.place_voice()
        ki = C.read_json(P.hits / "kick.json") if (P.hits / "kick.json").exists() else {}
        orig = None
        kit_cfg = self.AR.get("kit", {})
        if ki.get("found") and kit_cfg.get("kick", "original") == "original":
            orig = C.load_audio(P.hits / "kick.wav").mean(1)
        self.kit = KT.Kit(self.key_pc, self.key_minor, self.beat, orig, seed=int(self.AR["remix"].get("seed", 11)),
                          cents=float(self.A.get("tuning", {}).get("cents", 0.0)),
                          beater=float(kit_cfg.get("beater", KT.BEATER)))
        print(f"kick: {self.kit.kick_how}", flush=True)
        self.hall = KT.ir(2.6)
        self.room = KT.ir(0.9, pre=0.008, lp=9000, seed=6)
        self.echoes = []
        self.echo_cuts = []                       # each echo's word and the dip ahead of it (check.py's rules)
        self.echo_gates = []                      # each echo's repeats: their gains, in harmony with where they land
        self.added = []                           # the added pitched sounds: their notes and the chords under them
        self.render_beat()
        self.events()
        self.echo_throws()
        self.reverse_swells()
        self.filters()
        self.gaps_and_repeats()
        self.levels()
        mix = self.master()

        P.out.mkdir(parents=True, exist_ok=True)
        P.buses.mkdir(parents=True, exist_ok=True)
        C.write_audio(P.remix, mix, subtype="PCM_24")
        n = len(mix)
        for k, v in self.B.items():
            C.write_audio(P.buses / f"{k}.wav", v[:n])
        C.write_audio(P.buses / "voice_placed.wav", self.vox[:n])
        np.save(P.buses / "voice_gain.npy", self.vgain[:n])
        meta = dict(version=1, bpm=self.bpm, beat=self.beat, g0=self.g0, lead_in=self.lead, q=self.q, end=self.end,
                    tail=self.tail, beats_per_bar=self.bpb, key=C.key_name(self.key_pc, self.key_minor),
                    sections=self.sections, passages=self.passages, maps={k: self.AR.get(k, []) for k in ("band", "drums", "bass")},
                    echoes=self.echoes, echo_cuts=self.echo_cuts, echo_gates=self.echo_gates, added_notes=self.added,
                    kicks=len(self.kicks), voice_hp=self.lv["voice_hp"],
                    voice_comp=self.voice_comp,
                    balance=self.balance, master=self.master_stats, length_s=round(n / SR, 2), warnings=self.warn,
                    title=self.AR.get("title"))
        C.write_json(P.meta, meta)
        self.report(mix)

    def report(self, mix):
        print("voice passages (original beats -> remix beats; the lines each holds):")
        for p in self.passages:
            k0, k1 = float(self.grid.beat(p["s"])), float(self.grid.beat(p["e"]))
            ln = f"lines {p['lines'][0]}-{p['lines'][-1]}" if p["lines"] else "no whole line"
            tr = p.get("trimmed") or [0.0, 0.0]
            cutoff = [f"{1000 * tr[0]:.0f} ms before the first word" if tr[0] > 0 else "",
                      f"{1000 * tr[1]:.0f} ms after the last word" if tr[1] > 0 else ""]
            print(f"  {p['name'][:44]:<44} {k0:7.2f}-{k1:<7.2f} -> {p['b0']:7.2f}-{p['b1']:<7.2f} {ln}"
                  + (f" (stretched x{p['r']:.4f})" if p["r"] != 1.0 else "")
                  + (f"; a short sound cut off: {', '.join(x for x in cutoff if x)}" if any(cutoff) else ""))
        vc = self.voice_comp
        print(f"voice compressor: {'on' if vc['used'] else 'off'} (loudest syllable {vc['crest_db']:.1f} dB over the sung level"
              + (f", {vc['crest_after_db']:.1f} after)" if vc.get("crest_after_db") is not None else ")"))
        b = self.balance
        ob = b["original"]
        print(f"balance on beats {b['reference'][0]:g}-{b['reference'][1]:g} (K-weighted, against {AGAINST[b['anchor']]}): band "
              f"{b['band_vs_voice']:+.1f}, kit {b['kit_vs_voice']:+.1f}, bass {b['bass_vs_voice']:+.1f}"
              + (f"; the original's own: drums {ob['drums']:+.1f}, bass {ob['bass']:+.1f}, band {ob['band']:+.1f}" if ob else ""))
        m = self.master_stats
        print(f"master: bus compressor {m.get('bus_comp_db', 0):.1f} dB, {m['clipped_pct']:.1f}% of the reference over the "
              f"clipper's knee, limiter {m['limiter_db_median']:.1f} dB median / {m['limiter_db_max']:.1f} max"
              + (f"; the breakdown ridden {', '.join(f'{d:+.1f}' for d in m['breakdown_ride_db'])} dB (the band and the voice "
                 "alone sat too close to the final)" if m.get("breakdown_ride_db") else "")
              + (f"; the verses ridden {', '.join(f'{d:+.1f}' for d in m['verse_ride_db'])} dB (they sat as loud as the drops)"
                 if m.get("verse_ride_db") else ""))
        if self.added:
            print("added sounds on the chords under them: " + "; ".join(
                f"{a['type'].replace('_', ' ')} at {a['at']:g} on {' '.join(dict.fromkeys(a['notes']))}"
                f" ({' '.join(dict.fromkeys(c for cs in (a['chords'] if a['type'] == 'tom_fill' else [a['chords']]) for c in cs)) or 'no chord'})"
                for a in self.added))
        low = [(e, [i + 1 for i, g_ in enumerate(e["gains"]) if g_ < 0.99]) for e in self.echo_gates]
        if any(r for _, r in low):
            print("echo repeats turned down where their word clashes with the chord they land on: " + "; ".join(
                f"{e['what']} at {e['at']:g}: repeat{'s' if len(r) > 1 else ''} {', '.join(map(str, r))}" for e, r in low if r))
        rows = []
        for s in self.sections:
            rows.append(f"{s['name']} {self.lufs(mix, s['start'], s['end']):.1f}")
        print("loudness by section (LUFS, ungated): " + ", ".join(rows))
        st = C.short_term(mix)
        print(f"remix: {len(mix) / SR:.1f} s, loud parts (p90 of 3 s) {np.percentile(st, 90):.1f} LUFS, peak "
              f"{20 * np.log10(np.abs(mix).max() + 1e-12):.2f} dBFS -> {self.P.remix}")
        for w in self.warn:
            print("WARNING: " + w)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    a = ap.parse_args(argv)
    P = C.Project(a.project)
    AR = C.read_json(P.need(P.arrangement, "plan.py"))
    A = C.read_json(P.need(P.analysis, "analyze.py"))
    lines = C.read_json(P.lines)["lines"] if P.lines.exists() else []
    Remix(P, AR, A, lines).run()


if __name__ == "__main__":
    main()
