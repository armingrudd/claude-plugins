"""A made-up 40 s track for the README demo: drums, bass, chords and a lead that sings phrases
with held ends (so the generator has held notes for arcs)."""
import sys
import numpy as np
import soundfile as sf

SR = 44100
BPM = 128.0
BEAT = 60.0 / BPM
BARS = 21
N = int(SR * (BARS * 4 * BEAT + 2.0))
rng = np.random.default_rng(3)
out = np.zeros(N)


def add(sig, t, gain=1.0):
    i = int(t * SR)
    j = min(N, i + len(sig))
    if i < N:
        out[i:j] += gain * sig[:j - i]


def env(n, a=0.005, r=0.2):
    t = np.arange(n) / SR
    return np.minimum(1.0, t / a) * np.exp(-t / r)


def kick():
    n = int(0.35 * SR); t = np.arange(n) / SR
    f = 50 + 110 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.18)


def snare():
    n = int(0.25 * SR); t = np.arange(n) / SR
    return (0.7 * rng.standard_normal(n) + 0.4 * np.sin(2 * np.pi * 190 * t)) * env(n, 0.001, 0.07)


def hat(open_=False):
    n = int((0.18 if open_ else 0.05) * SR)
    x = rng.standard_normal(n)
    x = np.diff(np.concatenate([[0], x]))          # brighter
    return x * env(n, 0.001, 0.06 if open_ else 0.015)


def tone(freq, dur, kind="saw", vib=0.0, a=0.01, r=None):
    n = int(dur * SR); t = np.arange(n) / SR
    f = freq * (1 + vib * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3))
    ph = 2 * np.pi * np.cumsum(f) / SR
    if kind == "saw":
        x = sum(np.sin(k * ph) / k for k in range(1, 9))
    elif kind == "square":
        x = sum(np.sin(k * ph) / k for k in range(1, 9, 2))
    else:
        x = np.sin(ph) + 0.3 * np.sin(2 * ph)
    e = np.minimum(1, t / a) * np.minimum(1, (dur - t) / 0.04).clip(0)
    if r:
        e *= np.exp(-t / r)
    return x * e


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# A minor: Am F C G
chords = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]
roots = [45, 41, 48, 43]
# lead phrases (beat offset in the bar, midi, length in beats); last note of each phrase held
phrase_a = [(0, 76, .5), (.5, 74, .5), (1, 72, .5), (1.5, 74, .5), (2, 76, 2.0)]
phrase_b = [(0, 72, .5), (.5, 74, .5), (1, 76, 1), (2, 79, .5), (2.5, 77, .5), (3, 76, 1)]
phrase_c = [(0, 77, .75), (.75, 76, .25), (1, 74, 1), (2, 72, 2.0)]
phrase_d = [(0, 71, .5), (.5, 72, .5), (1, 74, .5), (1.5, 76, .5), (2, 74, .5), (2.5, 72, .5), (3, 71, 1)]
lead = [phrase_a, phrase_b, phrase_c, phrase_d]

for bar in range(BARS):
    t0 = 1.0 + bar * 4 * BEAT
    sec = "intro" if bar < 4 else "verse" if bar < 12 else "drop" if bar < 20 else "end"
    ch, root = chords[bar % 4], roots[bar % 4]
    if sec == "end":
        add(kick(), t0, 1.0)
        for m in ch:
            add(tone(hz(m), 4 * BEAT, "saw", a=0.02, r=1.2), t0, 0.06)
        continue
    # pad chords
    for m in ch:
        add(tone(hz(m), 4 * BEAT, "saw", a=0.3), t0, 0.035 if sec != "drop" else 0.05)
    for b in range(4):
        tb = t0 + b * BEAT
        if sec != "intro" or bar >= 2:
            add(kick(), tb, 1.0)
        if b in (1, 3) and sec != "intro":
            add(snare(), tb, 0.55)
        for h in (0, 0.5) if sec == "verse" else (0, 0.25, 0.5, 0.75) if sec == "drop" else (0.5,):
            add(hat(open_=(h == 0.5 and sec == "drop")), tb + h * BEAT, 0.18)
        if sec != "intro":
            for h in (0, 0.5):                                          # bass on eighths
                add(tone(hz(root - 12 if h == 0 else root), 0.45 * BEAT, "square", r=0.15), tb + h * BEAT, 0.22)
    if sec in ("verse", "drop"):
        for off, m, ln in lead[bar % 4]:
            add(tone(hz(m + (12 if sec == "drop" and bar % 2 else 0)), ln * BEAT * 0.95, "saw", vib=0.012 if ln >= 1 else 0.0),
                t0 + off * BEAT, 0.12)
    if sec == "drop" and bar % 4 == 3:                                   # a snare roll into the next bar
        for k in range(8):
            add(snare(), t0 + 3 * BEAT + k * BEAT / 8, 0.2 + 0.05 * k)

out = np.tanh(out * 0.9)
out /= np.abs(out).max() * 1.05
st = np.stack([out, np.roll(out, 40)], axis=1)
sf.write(sys.argv[1], st, SR)
print("wrote", sys.argv[1], f"{len(out) / SR:.1f} s")
