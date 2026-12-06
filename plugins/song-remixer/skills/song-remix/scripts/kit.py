"""The remix's instruments: a heavy kick made from the original's own kick (or built, tuned to the key),
snare, clap, hats, a shaker, ride, crash, toms and an impact tuned to the chords under them, risers and
downlifters, two reverbs. Drums only: no synth melody and no synth bass (the remix's music is the original's own).
All sounds are float64 arrays at 44.1 kHz, stereo (n, 2) unless noted, peak 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402

SR = C.SR
KPRE = 0.004                  # kick files start 4 ms before the attack


def filt(x, kind, f, order=2):
    return C.filt(x, kind, f, order)


def env_ad(n, att, dec):
    t = np.arange(n) / SR
    return (1 - np.exp(-t / max(att, 1e-4))) * np.exp(-t / dec)


def norm(y):
    return y / (np.abs(y).max() + 1e-12)


def metal(n, scale=1.0, seed=0):
    """Six square waves at inharmonic ratios (the classic drum machine's cymbal and hat source)."""
    r = np.random.default_rng(seed)
    t = np.arange(n) / SR
    return sum(np.sign(np.sin(2 * np.pi * f * scale * t + r.random() * 6.28)) for f in (205.3, 304.4, 369.6, 522.7, 540.0, 800.0))


def kick_tail_note(key_pc: int, cents: float = 0.0) -> float:
    """Where the kick's tail sinks to: the key's root in octave 1 (41-62 Hz), or its fifth when the root
    sits lower than that; in the recording's tuning (cents against A440)."""
    m = 24 + key_pc
    if C.hz(m, cents) < 41.0:
        m = 24 + (key_pc + 7) % 12
        if C.hz(m, cents) < 41.0:
            m += 12
    return float(C.hz(m, cents))


def note_over(chords: list[str], key_pc: int) -> int:
    """The pitch class for a sound that rings on over these chords (an impact's tail): the key's root when
    every one of them has it, else the key's fifth, else a tone they all share (the first chord's root, fifth,
    third, seventh), else the first chord's root; the key's root where no chord is heard."""
    if not chords:
        return key_pc % 12
    sets = [set(C.chord_tones(c)) for c in chords]
    first = C.chord_tones(chords[0])                  # root, third, fifth (, seventh)
    for pc in (key_pc % 12, (key_pc + 7) % 12, first[0], first[2], first[1], *first[3:]):
        if all(pc in x for x in sets):
            return pc
    return first[0]


def tom_ladder(pcs, key_pc: int) -> list[int]:
    """MIDI notes for a tom fill over these pitch classes (a chord's tones): those from the fifth below the
    key's root (in octave 3) to the fifth above it, about 98-370 Hz, high to low. Over the key's own chord
    that is its fifth, third, root and fifth below."""
    lo = 48 + key_pc % 12 - 5
    want = {int(p) % 12 for p in pcs}
    return sorted((m for m in range(lo, lo + 13) if m % 12 in want), reverse=True)


def impact_midi(pc: int, cents: float = 0.0) -> int:
    """Where an impact's sub falls to: pitch class pc between 29 and 58 Hz."""
    m = 24 + pc % 12
    return m - 12 if C.hz(m, cents) >= 58.0 else m


BEATER = 0.126            # the kick's beater click against the kick's peak (-18 dB): arrangement kit.beater


def heavy_kick(orig: np.ndarray | None, f_end: float, tail=0.30, hold=0.065, drive=1.5, click=1.25, beater=BEATER,
               seed=3) -> tuple[np.ndarray, str]:
    """The original kick (mono, starting KPRE before its attack) with its body held longer: from `hold`
    after the attack its low band is continued by a sine in the same phase (so the two sum, not cancel),
    gliding down to f_end and decaying with `tail`; then a soft saturation for weight on small speakers.
    Its click (the band over 160 Hz) is the original's, with a 3 ms beater click 18 dB under the kick
    (`beater`): broadband, so the beat stands out to a beat finder as it does to the ear. A beat finder sums
    the rise of every frequency band, so a kick heard only in the lows loses to a broadband sound on the
    off-beat (an open hat); a louder beater click puts the beat in the high bands too. With no original
    kick, a built one: a sine falling from 150 Hz to f_end with a click."""
    n = int(0.75 * SR)
    t_ = np.arange(n) / SR - KPRE
    if orig is None:
        f = f_end + (150 - f_end) * np.exp(-np.maximum(t_, 0) / 0.035)
        ph = 2 * np.pi * np.cumsum(f) / SR
        body = np.sin(ph) * np.exp(-np.maximum(t_, 0) / tail) * (t_ >= 0)
        body = np.tanh(drive * body) / np.tanh(drive)
        clk = filt(np.random.default_rng(seed).standard_normal(n), "band", [1200, 6000]) * np.exp(-np.maximum(t_, 0) / 0.004) * (t_ >= 0)
        y = body + 0.25 * clk / (np.abs(clk).max() + 1e-12)
        how = f"built: a sine falling from 150 Hz to {f_end:.0f} Hz"
    else:
        ko = np.asarray(orig, dtype=np.float64)
        low = ss.sosfiltfilt(C.sos("low", 160, 4), ko)
        high = ko - low
        an = ss.hilbert(low)
        ph = np.unwrap(np.angle(an))
        ic = min(int((KPRE + hold) * SR), len(low) - int(0.005 * SR))
        w = int(0.004 * SR)
        f_c = (ph[ic + w] - ph[ic - w]) / (2 * w / SR) / (2 * np.pi)
        f_c = float(np.clip(f_c, 30, 200))
        t = (np.arange(n) - ic) / SR
        f = f_end + (f_c - f_end) * np.exp(-np.maximum(t, 0) / 0.07)
        phase = ph[ic] + 2 * np.pi * np.cumsum(np.where(t >= 0, f, 0.0)) / SR
        phase[:ic] = ph[ic] + 2 * np.pi * f_c * t[:ic]
        cont = np.abs(an[ic]) * np.exp(-np.maximum(t, 0) / tail) * np.cos(phase)
        lo = np.zeros(n)
        lo[:min(n, len(low))] = low[:n]
        xw = np.clip((t + 0.008) / 0.016, 0, 1)
        body = (1 - xw) * lo + xw * cont
        pk = np.abs(body).max() + 1e-12
        body = np.tanh(drive * body / pk) / np.tanh(drive) * pk
        hi = np.zeros(n)
        hi[:min(n, len(high))] = high[:n]
        y = body + click * hi
        how = f"the original's kick, its low band ({f_c:.0f} Hz {1000 * hold:.0f} ms after the attack) held and sunk to {f_end:.0f} Hz"
    if beater:
        bz = filt(np.random.default_rng(seed).standard_normal(n), "high", 2500, 2) * np.exp(-np.maximum(t_, 0) / 0.003) * (t_ >= 0)
        y = y + beater * np.abs(y).max() * bz / (np.abs(bz).max() + 1e-12)
    y[-int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR)) ** 2
    return norm(y), how


def ghost_kick(kick: np.ndarray) -> np.ndarray:
    """The heartbeat's soft first beat ("da"): the kick's first 200 ms, darker and shorter."""
    g = filt(kick, "low", 900, 2)[:int(0.2 * SR)]
    g = g * np.linspace(1, 0, len(g)) ** 0.5
    return norm(g)


class Kit:
    def __init__(self, key_pc: int, key_minor: bool, beat_s: float, orig_kick=None, seed: int = 11, cents: float = 0.0,
                 beater: float = BEATER):
        self.rng = np.random.default_rng(seed)
        self.cents = cents
        self._toms, self._impacts = {}, {}         # (made when first used: each note a fill or an impact needs)
        self.f_end = kick_tail_note(key_pc, cents)
        self.kick, self.kick_how = heavy_kick(orig_kick, self.f_end, beater=beater)
        if abs(beater - BEATER) > 1e-9:
            self.kick_how += f", its beater click {20 * np.log10(max(beater, 1e-6)):+.0f} dB against it"
        self.ghost = ghost_kick(self.kick)
        self.snare = self.snare_big()
        self.clap = self.clap_big()
        back = self.snare.copy()
        back[:len(self.clap)] += 0.75 * self.clap
        self.back = norm(back)
        self.chh = [self.hat_s(0.024, 0.15, s, i) for i, s in enumerate((1.0, 1.015, 0.985, 1.007))]
        self.ohh = self.hat_s(0.21, 0.7, 1.0, 9, lo=6000)
        self.shk = [self.shaker_s(i) for i in range(4)]
        self.ride = self.ride_s()
        self.crash = self.crash_s()
        n2 = int(2 * beat_s * SR)
        self.rcrash = self.crash[:n2][::-1] * np.linspace(0, 1, n2)[:, None] ** 2

    def tom(self, m: int):
        """A tom on MIDI note m, in the recording's tuning."""
        if m not in self._toms:
            self._toms[m] = self.tom_s(float(C.hz(m, self.cents)))
        return self._toms[m]

    def impact(self, pc: int):
        """The impact, its sub falling onto pitch class pc (29-58 Hz), in the recording's tuning."""
        pc %= 12
        if pc not in self._impacts:
            self._impacts[pc] = self.impact_s(float(C.hz(impact_midi(pc, self.cents), self.cents)))
        return self._impacts[pc]

    def snare_big(self):
        n = int(0.7 * SR)
        t = np.arange(n) / SR
        f1 = 185 + 70 * np.exp(-t / 0.012)
        f2 = 330 + 90 * np.exp(-t / 0.010)
        shell = np.sin(2 * np.pi * np.cumsum(f1) / SR) * np.exp(-t / 0.075) + 0.45 * np.sin(2 * np.pi * np.cumsum(f2) / SR) * np.exp(-t / 0.04)
        out = []
        for _ in range(2):
            wires = filt(self.rng.standard_normal(n), "band", [1700, 9000]) * env_ad(n, 0.0015, 0.17)
            stick = filt(self.rng.standard_normal(n), "high", 3500) * np.exp(-t / 0.0025)
            out.append(np.tanh(1.7 * (0.8 * shell + 1.0 * wires + 0.55 * stick)))
        return norm(np.stack(out, 1))

    def clap_big(self):
        n = int(0.5 * SR)
        t = np.arange(n) / SR
        e = np.zeros(n)
        for d in (0.0, 0.010, 0.019, 0.029):
            i = int(d * SR)
            e[i:] += np.exp(-t[:n - i] / 0.0065)
        e += 0.6 * np.exp(-np.maximum(t - 0.029, 0) / 0.14) * (t > 0.029)
        return norm(np.stack([filt(self.rng.standard_normal(n), "band", [850, 5200]) * e for _ in range(2)], 1))

    def hat_s(self, dec, dur, scale=1.0, seed=0, lo=7000):
        n = int(dur * SR)
        m = metal(n, scale, seed)
        out = []
        for _ in range(2):
            x = 0.7 * filt(m, "band", [lo, 13000], 2) + 0.5 * filt(self.rng.standard_normal(n), "high", 8000, 2)
            out.append(x * env_ad(n, 0.0006, dec))
        return norm(np.stack(out, 1))

    def shaker_s(self, seed):
        n = int(0.12 * SR)
        r = np.random.default_rng(100 + seed)
        return norm(np.stack([filt(r.standard_normal(n), "band", [5200, 11000], 2) * env_ad(n, 0.005, 0.03) for _ in range(2)], 1))

    def ride_s(self):
        n = int(1.2 * SR)
        t = np.arange(n) / SR
        m = metal(n, 1.73, 21)
        bell = sum(np.sin(2 * np.pi * f * t + self.rng.random() * 6) for f in (2870, 4150, 5390)) * np.exp(-t / 0.33)
        out = []
        for _ in range(2):
            x = 0.6 * filt(m, "band", [3000, 10000], 2) * np.exp(-t / 0.55) + 0.25 * bell \
                + 0.35 * filt(self.rng.standard_normal(n), "high", 6500, 2) * np.exp(-t / 0.3)
            out.append(x * (1 - np.exp(-t / 0.0008)))
        return norm(np.stack(out, 1))

    def crash_s(self):
        n = int(3.2 * SR)
        t = np.arange(n) / SR
        out = []
        for c in range(2):
            m = metal(n, 2.35 + 0.04 * c, 40 + c) + metal(n, 3.1 + 0.05 * c, 50 + c)
            x = 0.55 * filt(m, "band", [2600, 12000], 2) * np.exp(-t / 1.0) \
                + 0.8 * filt(self.rng.standard_normal(n), "band", [3000, 14000], 2) * np.exp(-t / 0.85)
            out.append(x * (1 - np.exp(-t / 0.001)))
        return norm(np.stack(out, 1))

    def tom_s(self, f0):
        n = int(0.7 * SR)
        t = np.arange(n) / SR
        f = f0 * (1 + 0.5 * np.exp(-t / 0.022))
        body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.24)
        att = filt(self.rng.standard_normal(n), "band", [900, 5000]) * np.exp(-t / 0.006)
        return C.st(norm(np.tanh(1.5 * (body + 0.3 * att))))

    def impact_s(self, f_end: float):
        n = int(2.6 * SR)
        t = np.arange(n) / SR
        f = f_end + 50 * np.exp(-t / 0.12)
        sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.95)
        boom = np.stack([filt(self.rng.standard_normal(n), "low", 450, 2) * np.exp(-t / 0.28) for _ in range(2)], 1)
        return norm(np.tanh(1.3 * (C.st(sub) + 0.6 * boom / (np.abs(boom).max() + 1e-12))))

    def noise_riser(self, dur_s, f0=300, f1=9000):
        nn = int(dur_s * SR)
        u = np.linspace(0, 1, nn)
        nz = C.tvf(self.rng.standard_normal((nn, 2)), lambda tf: f0 * (f1 / f0) ** np.clip(tf / dur_s, 0, 1), "hp", 2)
        return filt(nz, "low", 12000) * (u ** 2.2)[:, None]

    def downlifter(self, dur_s):
        nn = int(dur_s * SR)
        u = np.linspace(0, 1, nn)
        return C.tvf(self.rng.standard_normal((nn, 2)), lambda tf: 7000 * (150 / 7000) ** np.clip(tf / dur_s, 0, 1), "lp", 2) \
            * ((1 - u) ** 2)[:, None]


def ir(rt, pre=0.02, lp=7000, seed=5):
    """A reverb's impulse response: decaying low-passed noise, stereo, unit energy per channel."""
    r = np.random.default_rng(seed)
    n = int(rt * SR)
    t = np.arange(n) / SR
    x = C.filt(r.standard_normal((n, 2)), "low", lp) * np.exp(-6.9 * t / rt)[:, None]
    x = np.concatenate([np.zeros((int(pre * SR), 2)), x])
    return x / np.sqrt((x ** 2).sum(0))


def wsola(x, r, n_win=1536, hs=768, tol=384):
    """Time-scale x (n, 2) by r (r < 1: shorter) with WSOLA: each 35 ms frame is taken from the input where
    its waveform best continues the output (searched within +-8.7 ms), so pitch and tone stay as they are."""
    n = len(x)
    nout = int(round(n * r))
    win = np.hanning(n_win + 1)[:-1]
    pad = n_win + tol
    xp = np.concatenate([np.zeros((pad, 2)), x, np.zeros((2 * pad + int(n_win / max(r, 0.25)), 2))])
    mp = xp.mean(1)
    y = np.zeros((nout + 2 * n_win, 2))
    ws = np.zeros(nout + 2 * n_win)
    prev = None
    for m in range(nout // hs + 1):
        nom = int(round(m * hs / r)) + pad
        if prev is None:
            pos = nom
        else:
            target = mp[prev + hs:prev + hs + n_win]
            lo = nom - tol
            seg = mp[lo:lo + n_win + 2 * tol]
            if len(seg) < n_win + 2 * tol or len(target) < n_win:
                pos = nom
            else:
                cc = np.correlate(seg, target, mode="valid")
                pos = lo + int(np.argmax(cc))
        y[m * hs:m * hs + n_win] += xp[pos:pos + n_win] * win[:, None]
        ws[m * hs:m * hs + n_win] += win
        prev = pos
    return y[:nout] / np.maximum(ws[:nout], 1e-3)[:, None]
