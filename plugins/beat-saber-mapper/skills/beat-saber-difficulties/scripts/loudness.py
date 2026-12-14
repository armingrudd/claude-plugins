"""How loud a song is, measured the way Beat Saber measures its own songs, and setting a song to the
loudness the game plays its own songs at.

Beat Saber turns each of its own songs down to -11 LUFS (ITU-R BS.1770 integrated loudness, its own
measurement of every song file; songs quieter than that stay as they are). A custom song it does not
measure: it takes every one as -6 LUFS and turns it down 5 dB. So a custom song plays as loud as the
game's own songs only when its file is -6 LUFS; a quieter file plays that much quieter, a louder one
louder (the difference the player hears from song to song).

to_game_level() sets a song to -6 LUFS. Its peaks may reach +3 dBTP (the game's own song files peak
at +2 dB typically and up to +5; the game turns custom songs down 5 dB and plays them in floating
point, so nothing clips); a quick, clean limiter shaves what would go over, at most MAX_LIMIT_DB: a
song that would need more stays that much quieter. Inside the song nothing changes: its quiet and
loud parts keep their difference, as the game's own songs do. A song set before is left as it is
(within SKIP_DB of the target, or quieter with its peaks at the ceiling already: the limiter's
part done), so a second run neither encodes it again nor limits it twice.

    python loudness.py "<song folder or audio file>" [...]      -> each one's loudness (read-only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np  # noqa: E402

TARGET_LUFS = -6.0          # the loudness the game takes every custom song to have
GAME_TURN_DOWN_DB = 5.0     # ... so it plays it this much quieter: at -11 LUFS, as its own songs
CEILING_DBTP = 3.0          # the highest true peak left in the file (the game's own files: +2 typically, +5 at most)
MAX_LIMIT_DB = 3.0          # the most the limiter may take off a peak; a song that needs more stays quieter
SKIP_DB = 0.5               # a song this close to the target (and not over the ceiling) is left as it is
AT_CEILING_DB = 0.3         # a quieter song whose true peak is this close to the ceiling was limited before: left
LIMIT_ATTACK_S = 0.005      # the limiter's gain moves this fast before a peak ...
LIMIT_HOLD_S = 0.02         # ... and back over this long after it (both sides, offline: no pumping, no distortion)


# ---------------------------------------------------------------------------
# measuring
# ---------------------------------------------------------------------------
def _biquads(sr: float):
    """BS.1770 K-weighting: a high shelf (+4 dB above ~1.7 kHz) and a high pass (~38 Hz), designed for
    any sample rate (Brecht De Man's coefficients)."""
    G, Q, fc = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    K = np.tan(np.pi * fc / sr)
    Vh, Vb = 10 ** (G / 20.0), (10 ** (G / 20.0)) ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = [(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0]
    a1 = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0]
    Q2, fc2 = 0.5003270373238773, 38.13547087602444
    K = np.tan(np.pi * fc2 / sr)
    d = 1.0 + K / Q2 + K * K
    a2 = [1.0, 2.0 * (K * K - 1.0) / d, (1.0 - K / Q2 + K * K) / d]
    b2 = [1.0, -2.0, 1.0]
    return (b1, a1), (b2, a2)


def _impulse(b, a, n: int) -> np.ndarray:
    """The first n samples of a biquad's impulse response."""
    h = np.zeros(n)
    x1 = x2 = y1 = y2 = 0.0
    for i in range(n):
        x0 = 1.0 if i == 0 else 0.0
        y0 = b[0] * x0 + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        h[i] = y0
        x2, x1, y2, y1 = x1, x0, y1, y0
    return h


def _fft_filter(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """y (samples, channels) through the FIR h, by FFT in pieces (overlap-add)."""
    n = len(y)
    block = 1 << 18
    size = 1 << int(np.ceil(np.log2(block + len(h) - 1)))
    H = np.fft.rfft(h, size)
    out = np.zeros((n + len(h) - 1, y.shape[1]))
    for i in range(0, n, block):
        seg = y[i:i + block]
        r = np.fft.irfft(np.fft.rfft(seg, size, axis=0) * H[:, None], size, axis=0)[:len(seg) + len(h) - 1]
        out[i:i + len(r)] += r
    return out[:n]


def kweight(y: np.ndarray, sr: float) -> np.ndarray:
    (b1, a1), (b2, a2) = _biquads(sr)
    try:
        from scipy.signal import lfilter
        return lfilter(b2, a2, lfilter(b1, a1, y, axis=0), axis=0)
    except ImportError:                                     # (numpy only: the same filters as an FIR)
        n = int(sr * 0.5)
        h = np.convolve(_impulse(b1, a1, n), _impulse(b2, a2, n))[:n]
        return _fft_filter(y.astype(np.float64), h)


def _block_power(z: np.ndarray, sr: float, win: float = 0.4, step: float = 0.1) -> np.ndarray:
    n, hop = int(round(win * sr)), int(round(step * sr))
    if len(z) < n:
        return np.zeros(0)
    c = np.cumsum(np.concatenate([np.zeros((1, z.shape[1])), z * z]), axis=0)
    starts = np.arange(0, len(z) - n + 1, hop)
    return ((c[starts + n] - c[starts]) / n).sum(axis=1)


def _lufs(p):
    return -0.691 + 10.0 * np.log10(np.maximum(p, 1e-12))


def integrated(y: np.ndarray, sr: float) -> float:
    """BS.1770 integrated loudness (LUFS): 400 ms blocks every 100 ms, gated at -70 LUFS and at 10 LU
    under the ungated loudness. y: (samples, channels)."""
    p = _block_power(kweight(np.asarray(y, dtype=np.float64), sr), sr)
    p = p[_lufs(p) > -70.0]
    if not len(p):
        return -70.0
    p = p[_lufs(p) > _lufs(p.mean()) - 10.0]
    return float(_lufs(p.mean())) if len(p) else -70.0


_TAPS = 16                  # (each side of a sample, for the true peak: a windowed sinc)


def _phase_kernel(frac: float) -> np.ndarray:
    m = np.arange(-_TAPS, _TAPS + 1) + frac
    w = np.kaiser(len(m), 8.0)
    return (np.sinc(m) * w).astype(np.float32)


def peak_envelope(y: np.ndarray) -> np.ndarray:
    """The highest absolute value of each sample and the three points between it and the next (4x
    oversampling: the peaks a decoder and a DAC produce), over all channels."""
    y = np.asarray(y, dtype=np.float32)
    env = np.abs(y).max(axis=1)
    for frac in (0.25, 0.5, 0.75):
        k = _phase_kernel(frac)[::-1]
        for c in range(y.shape[1]):
            v = np.convolve(y[:, c], k)[_TAPS:_TAPS + len(y)]
            np.maximum(env, np.abs(v), out=env)
    return env


def true_peak_db(y: np.ndarray) -> float:
    return float(20 * np.log10(max(float(peak_envelope(y).max()) if len(y) else 0.0, 1e-9)))


def measure(y: np.ndarray, sr: float) -> dict:
    y = np.asarray(y)
    return {"lufs": round(integrated(y, sr), 2), "true_peak_db": round(true_peak_db(y), 2),
            "sample_peak_db": round(float(20 * np.log10(max(float(np.abs(y).max()) if len(y) else 0.0, 1e-9))), 2)}


# ---------------------------------------------------------------------------
# setting the level
# ---------------------------------------------------------------------------
def _max_filter(x: np.ndarray, w: int) -> np.ndarray:
    """The largest value within w samples either side of each (van Herk / Gil-Werman)."""
    if w <= 0 or not len(x):
        return x.copy()
    k = 2 * w + 1
    pad = np.concatenate([np.full(w, -np.inf), x, np.full(w, -np.inf)])
    m = -(-len(pad) // k) * k
    pad = np.concatenate([pad, np.full(m - len(pad) + k, -np.inf)])
    blocks = pad.reshape(-1, k)
    pre = np.maximum.accumulate(blocks, axis=1).ravel()
    suf = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
    i = np.arange(len(x))
    return np.maximum(suf[i], pre[i + k - 1])


def _box(x: np.ndarray, w: int) -> np.ndarray:
    """The mean within w samples either side of each."""
    if w <= 0:
        return x.copy()
    c = np.concatenate([[0.0], np.cumsum(np.concatenate([np.full(w, x[0]), x, np.full(w, x[-1])]))])
    k = 2 * w + 1
    return (c[k:] - c[:-k]) / k


def limit(y: np.ndarray, sr: float, ceiling_db: float = CEILING_DBTP) -> tuple[np.ndarray, float]:
    """y with its true peaks brought under ceiling_db by a smooth gain that dips only around them
    (each dip reaches its full depth LIMIT_ATTACK_S before the peak and comes back over LIMIT_HOLD_S).
    Returns (y, the deepest dip in dB)."""
    ceil = 10 ** (ceiling_db / 20.0)
    out = np.asarray(y, dtype=np.float32).copy()
    deepest = 0.0
    for _ in range(4):                                      # (a dip changes the points between samples a little)
        env = peak_envelope(out)
        over = env > ceil * 0.999
        if not over.any():
            break
        need = np.zeros(len(out))
        need[over] = 20 * np.log10(env[over] / (ceil * 0.995))
        a, h = max(1, int(LIMIT_ATTACK_S * sr)), max(1, int(LIMIT_HOLD_S * sr))
        depth = _box(_max_filter(need, a + h), h)        # (the box never falls under a peak's own need)
        depth = np.maximum(depth, need)
        deepest = max(deepest, float(depth.max()))
        out *= (10 ** (-depth / 20.0)).astype(np.float32)[:, None]
    return out, round(deepest, 2)


def to_game_level(y: np.ndarray, sr: float, target_lufs: float = TARGET_LUFS) -> tuple[np.ndarray, dict]:
    """y at the loudness the game plays its own songs at (see the top of this file). Returns (y, what
    was done: the loudness before and after, the gain, the limiter's deepest dip, the true peak)."""
    y = np.asarray(y, dtype=np.float32)
    before = integrated(y, sr)
    info = {"lufs_before": round(before, 2)}
    if before <= -60.0:
        return y, {**info, "left": "silent"}
    gain = target_lufs - before
    peak0 = true_peak_db(y)
    peak = peak0 + gain
    if abs(gain) < SKIP_DB and peak0 <= CEILING_DBTP + 0.05:
        return y, {**info, "lufs": round(before, 2), "gain_db": 0.0, "limited_db": 0.0, "true_peak_db": round(peak0, 2),
                   "left": "already at the game's level"}
    if gain > 0 and peak0 >= CEILING_DBTP - AT_CEILING_DB:
        return y, {**info, "lufs": round(before, 2), "gain_db": 0.0, "limited_db": 0.0, "true_peak_db": round(peak0, 2),
                   "quieter_by_db": round(gain, 2), "left": "as loud as its peaks let it be (set before)"}
    if peak - CEILING_DBTP > MAX_LIMIT_DB:                  # (no more than MAX_LIMIT_DB off the highest peak)
        gain -= peak - CEILING_DBTP - MAX_LIMIT_DB
    out = y * np.float32(10 ** (gain / 20.0))
    out, dipped = limit(out, sr)
    after = integrated(out, sr)
    info.update({"lufs": round(after, 2), "gain_db": round(gain, 2), "limited_db": dipped,
                 "true_peak_db": round(true_peak_db(out), 2)})
    if after < target_lufs - 0.5:
        info["quieter_by_db"] = round(target_lufs - after, 2)   # (it would need more than MAX_LIMIT_DB of limiting)
    return out, info


def song_audio(path: Path) -> Path:
    """A song folder's audio file (from its Info.dat), or the path itself."""
    path = Path(path)
    if not path.is_dir():
        return path
    info = next((p for p in path.iterdir() if p.name.lower() == "info.dat"), None)
    if info is None:
        raise FileNotFoundError(f"No Info.dat in {path}")
    d = json.loads(info.read_text(encoding="utf-8-sig"))
    from bsmap import folder_file           # (a name leading out of the folder is refused: until 1.9.1 any path)
    return folder_file(path, d.get("_songFilename") or d.get("audio", {}).get("songFilename") or "song.egg", "the audio file name")


def main(argv=None) -> int:
    import soundfile as sf
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(__doc__)
        return 1
    for a in args:
        try:
            p = song_audio(Path(a))
            y, sr = sf.read(str(p), dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"song": Path(a).name, "error": str(e)}))
            continue
        m = measure(y, sr)
        m["in_game_lufs"] = round(m["lufs"] - GAME_TURN_DOWN_DB, 2)
        m["vs_game_songs_db"] = round(m["in_game_lufs"] - (TARGET_LUFS - GAME_TURN_DOWN_DB), 2)
        print(json.dumps({"song": Path(a).name, **m}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
