"""Shared helpers of the song-remix scripts: the remix project's folders, audio in and out, beat grids,
filters, K-weighted loudness, notes, keys and chords, chroma and a pitch tracker.

Needs numpy, scipy and soundfile (Pillow only for pictures). Every script puts its own folder on the
path and imports this module first, so it also runs under `python -I`.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402
import soundfile as sf  # noqa: E402

SR = 44100
F32 = np.float32
PLUGIN = "song-remixer"


# ================================================================ the remix project
class Project:
    """One remix's folder. `src/` holds the copied source (read-only data), `work/` everything derived
    from it, `out/` the remix. The arrangement (`arrangement.json`) sits at the top: it is the file the
    agent writes and edits."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.src = self.root / "src"
        self.work = self.root / "work"
        self.stems = self.work / "stems"
        self.hits = self.work / "hits"
        self.lyrics = self.work / "lyrics"
        self.buses = self.work / "buses"
        self.out = self.root / "out"

    source_wav = property(lambda self: self.work / "source.wav")
    tags = property(lambda self: self.work / "source_tags.json")
    analysis = property(lambda self: self.work / "analysis.json")
    lines = property(lambda self: self.work / "lines.json")
    arrangement = property(lambda self: self.root / "arrangement.json")
    meta = property(lambda self: self.work / "remix_meta.json")
    remix = property(lambda self: self.out / "remix.wav")

    def stem(self, name: str) -> Path | None:
        p = self.stems / f"{name}.wav"
        return p if p.exists() else None

    def need(self, path: Path, step: str) -> Path:
        if not Path(path).exists():
            sys.exit(f"{path} is missing: run {step} first")
        return Path(path)


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def commonest(xs: list):
    """The most common item, a tie going to the one that comes first (never to a set's order, which
    changes from run to run with Python's string hashing)."""
    return max(xs, key=lambda x: (xs.count(x), -xs.index(x))) if xs else None


def frac(v) -> float:
    """A length in beats: a number, or a fraction such as "1/3" (a third has no exact decimal); a number
    within 0.002 of a third, a sixth or a twelfth is taken as one (0.333 is a third)."""
    if isinstance(v, str):
        n, _, d = v.partition("/")
        return float(n) / float(d) if d else float(n)
    v = float(v)
    for d in (3, 6, 12):
        if round(v * d) > 0 and abs(v * d - round(v * d)) < 2e-3:
            return round(v * d) / d
    return v


def write_json(path, data, indent=1) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=indent, ensure_ascii=False), encoding="utf-8")


# ================================================================ audio
def load_audio(path, sr: int = SR) -> np.ndarray:
    """A file as float32 (samples, 2) at sr: mono is doubled, other rates resampled."""
    x, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    if rate != sr:
        g = math.gcd(int(rate), int(sr))
        x = ss.resample_poly(x, sr // g, int(rate) // g, axis=0).astype(F32)
    return np.ascontiguousarray(x, dtype=F32)


def write_audio(path, x, sr: int = SR, subtype: str = "FLOAT") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=F32), sr, subtype=subtype)


# the formats a remix is delivered in (export.py writes the original's): kind -> (name, file extensions,
# the usual one first)
FORMATS = {"mp3": ("MP3", (".mp3",)), "wav": ("WAV", (".wav", ".wave")), "flac": ("FLAC", (".flac",)),
           "vorbis": ("Ogg Vorbis", (".ogg", ".oga")), "opus": ("Ogg Opus", (".opus", ".ogg", ".oga"))}


def audio_kind(path) -> tuple:
    """(kind, description) of a song file, by its content: kind is a FORMATS key, or None for a format
    not delivered here. E.g. ("mp3", "MP3, about 256 kbps, 44.1 kHz"), (None, "AIFF (Signed 16 bit PCM)")."""
    try:
        i = sf.info(str(path))
    except Exception as e:  # noqa: BLE001
        return None, f"unreadable ({type(e).__name__})"
    kind = {"MP3": "mp3", "WAV": "wav", "WAVEX": "wav", "RF64": "wav", "FLAC": "flac"}.get(i.format)
    if i.format == "OGG":
        kind = {"VORBIS": "vorbis", "OPUS": "opus"}.get(i.subtype)
    if not kind:
        return None, f"{i.format_info} ({i.subtype_info})"
    bits = {"PCM_U8": "8-bit", "PCM_S8": "8-bit", "PCM_16": "16-bit", "PCM_24": "24-bit", "PCM_32": "32-bit",
            "FLOAT": "32-bit float", "DOUBLE": "64-bit float"}.get(i.subtype)
    if kind in ("wav", "flac"):
        size = bits or i.subtype_info
    else:                                             # (an MP3's ID3 tag left out; an Ogg's cover counted in)
        n = Path(path).stat().st_size
        with open(path, "rb") as f:
            h = f.read(10)
        if kind == "mp3" and h[:3] == b"ID3" and len(h) == 10:
            n -= 10 + ((h[6] & 0x7F) << 21 | (h[7] & 0x7F) << 14 | (h[8] & 0x7F) << 7 | h[9] & 0x7F)
        size = f"about {max(n, 0) * 8 / max(i.duration, 1e-3) / 1000:.0f} kbps"
    return kind, f"{FORMATS[kind][0]}, {size}, {i.samplerate / 1000:g} kHz"


def mono(x) -> np.ndarray:
    x = np.asarray(x)
    return x.mean(axis=1) if x.ndim == 2 else x


def st(y) -> np.ndarray:
    """Mono to (n, 2)."""
    return np.stack([y, y], 1)


def db(v, floor=1e-12):
    return 20 * np.log10(np.maximum(np.abs(v), floor))


def rms_db(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)) if x.size else -240.0


def mmss(t: float) -> str:
    t = max(0.0, float(t))
    return "%d:%02d" % (int(t) // 60, int(t) % 60)


# ================================================================ filters
def sos(kind: str, f, order: int = 2, sr: int = SR):
    return ss.butter(order, f, kind, fs=sr, output="sos")


def filt(x, kind: str, f, order: int = 2, sr: int = SR, zero_phase: bool = False):
    s = sos(kind, f, order, sr)
    return ss.sosfiltfilt(s, x, axis=0) if zero_phase else ss.sosfilt(s, x, axis=0)


def tvf(x, cut, kind: str, order: int = 2, sr: int = SR) -> np.ndarray:
    """A time-varying low-pass ("lp") or high-pass ("hp") filter: cut(t) gives the corner in Hz at
    times t (seconds from the start of x). Butterworth-shaped magnitude on an STFT."""
    x = np.asarray(x, dtype=np.float64)
    two = x.ndim == 2
    xs = x if two else x[:, None]
    nfft, hop = 2048, 512
    out = np.empty_like(xs)
    for c in range(xs.shape[1]):
        f, t, S = ss.stft(xs[:, c].astype(np.float32), fs=sr, nperseg=nfft, noverlap=nfft - hop, boundary="even",
                          padded=True)
        fc = np.maximum(np.asarray(cut(t), dtype=np.float64), 1.0)[None, :]
        ff = np.maximum(f, 1.0)[:, None]
        m = 1 / np.sqrt(1 + ((fc / ff) if kind == "hp" else (ff / fc)) ** (2 * order))
        _, y = ss.istft(S * m, fs=sr, nperseg=nfft, noverlap=nfft - hop, boundary=True)
        n = min(len(y), len(xs))
        out[:n, c] = y[:n]
        out[n:, c] = 0
    return out if two else out[:, 0]


def envelope(x, win_s: float, sr: int = SR) -> np.ndarray:
    """RMS envelope of the mono sum, one value per sample."""
    from scipy.ndimage import uniform_filter1d
    m = mono(x).astype(np.float64)
    return np.sqrt(np.maximum(uniform_filter1d(m * m, max(1, int(win_s * sr))), 0))


def _islands(on, sr: int, gap_s: float) -> list[tuple[int, int]]:
    ed = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(on, dtype=np.int8), [0]])))
    out: list[tuple[int, int]] = []
    for i in range(0, len(ed), 2):
        if out and ed[i] - out[-1][1] < int(gap_s * sr):
            out[-1] = (out[-1][0], int(ed[i + 1]))
        else:
            out.append((int(ed[i]), int(ed[i + 1])))
    return out


def sound_islands(x, ref: float, thr_db: float = -38.0, win_s: float = 0.02, gap_s: float = 0.12,
                  sr: int = SR) -> list[tuple[float, float, float]]:
    """The separate sounds of x: (start, end, peak dB against ref), seconds from x's start, where x is over
    thr_db against ref (its loud level, linear) on a win_s-second level, gaps shorter than gap_s closed (what
    a listener hears as separate sounds)."""
    env = envelope(x, win_s, sr)
    return [(a / sr, b / sr, float(20 * np.log10(env[a:b].max() / ref + 1e-12)))
            for a, b in _islands(env > ref * 10 ** (thr_db / 20), sr, gap_s)]


def trim_edges(v, s: float, e: float, ref: float, first_on: float | None = None, min_len: float = 0.25,
               thr_db: float = -44.0, quiet_db: float = -20.0, pad: float = 0.05, sr: int = SR) -> tuple[float, float]:
    """A voice passage's cut points (seconds in v) moved past a short sound at either edge, which heard alone
    is a fragment of voice: a breath or a click after the last word, the previous line's tail (or a
    breath) ahead of the first word. A short sound is shorter than min_len, with a gap before it (a closing
    sound) or after it (an opening one). Closing, only a quiet one goes (its peak under quiet_db against
    ref: a sung word, even a short one, peaks near the singing, and the line ends whole); opening, any that
    ends before the first line's onset first_on (it is not that line's), or with no first_on a quiet one.
    The cut moves into the gap, pad seconds from the sound kept (at most halfway). thr_db is under a
    listener's -38 dB: the remix's voice compressor brings quiet sounds up against the loud ones."""
    a, b = max(0, int(round(s * sr))), min(len(v), int(round(e * sr)))
    if b - a < int(0.05 * sr):
        return s, e
    isl = [(a / sr + x, a / sr + y, pk) for x, y, pk in sound_islands(v[a:b], ref, thr_db, sr=sr)]
    while len(isl) >= 2 and isl[-1][1] - isl[-1][0] < min_len and isl[-1][2] < quiet_db:
        e = isl[-2][1] + min(pad, (isl[-1][0] - isl[-2][1]) / 2)
        isl.pop()
    while len(isl) >= 2 and isl[0][1] - isl[0][0] < min_len and (
            isl[0][2] < quiet_db if first_on is None else isl[0][1] <= first_on - 0.02):
        s = isl[1][0] - min(pad, (isl[1][0] - isl[0][1]) / 2)
        isl.pop(0)
    return s, e


def edge_sounds(x, ref: float, t_first: float | None = None, min_len: float = 0.25, thr_db: float = -44.0,
                heard_db: float = -38.0, quiet_db: float = -20.0, sr: int = SR) -> tuple:
    """The short sounds at a voice passage's edges that a listener hears alone, for check.py's rule: (opening,
    closing), each (start, end, peak dB against ref) in seconds of x, or None. A short sound is one trim_edges cuts
    off: a sound of its own where the voice falls under thr_db for 0.12 s or more, shorter than min_len; closing, a
    quiet one (its peak under quiet_db); opening, one that ends before t_first (the first line's onset, seconds in
    x), or with none a quiet one. Heard: its peak over heard_db, a listener's threshold. A word's fading end that
    dips under heard_db and flickers over it again, but stays over thr_db, is the word's: the trim keeps it, and
    sounds told apart at heard_db took the flicker for one of its own."""
    isl = sound_islands(x, ref, thr_db, sr=sr)
    if len(isl) < 2:
        return None, None
    (a0, b0, pk0), (a1, b1, pk1) = isl[0], isl[-1]
    opening = isl[0] if b0 - a0 < min_len and pk0 >= heard_db and (
        pk0 < quiet_db if t_first is None else b0 <= t_first - 0.02) else None
    closing = isl[-1] if b1 - a1 < min_len and heard_db <= pk1 < quiet_db else None
    return opening, closing


BREATH_DB = -20.0     # a word follows a breath when the voice is this far (or more) under the line ahead of it


def last_word(venv, grid, k_end: float, back: float = 3.5, sr: int = SR) -> tuple[float, float]:
    """Where a sung line ending at original beat k_end starts its last word, as an original beat: after the
    deepest dip in its last beats (from back beats before its end to 0.6 beat before it), the first point
    over half the line's level (the 90th percentile there). And that dip's level, in dB against the line's
    level: a word that follows a breath has a dip of BREATH_DB or deeper; a word sung on out of the one
    before it (legato) has none, and a cut ahead of it starts in the end of that word, which an echo then
    repeats as a fragment. venv: the voice's level (RMS over 30 ms), one value per sample of the original;
    grid: the original's Grid."""
    n = len(venv)
    a, b = max(0, int(float(grid.time(k_end - back)) * sr)), min(n, int(float(grid.time(k_end - 0.6)) * sr))
    if b - a < 2:                              # (a line's end outside the voice: its last beat)
        return float(k_end) - 1.0, 0.0
    i = a + int(np.argmin(venv[a:b]))
    lvl = float(np.percentile(venv[a:min(n, max(b, int(float(grid.time(k_end)) * sr)))], 90))
    j = i + int(np.argmax(venv[i:b] > 0.5 * lvl))
    return float(grid.beat(j / sr)), float(20 * np.log10((venv[i] + 1e-12) / (lvl + 1e-12)))


# ================================================================ loudness (BS.1770 K-weighting, ungated)
def _kw(sr: int):
    Gs, Q, fc = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    A, w0 = 10 ** (Gs / 40), 2 * np.pi * fc / sr
    al, c = np.sin(w0) / (2 * Q), np.cos(w0)
    b1 = [A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * c),
          A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al)]
    a1 = [(A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * c),
          (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al]
    Q2, fc2 = 0.5003270373238773, 38.13547087602444
    w0 = 2 * np.pi * fc2 / sr
    al, c = np.sin(w0) / (2 * Q2), np.cos(w0)
    b2, a2 = [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al]
    return (np.array(b1) / a1[0], np.array(a1) / a1[0]), (np.array(b2) / a2[0], np.array(a2) / a2[0])


_KW = {}


def kweight(x, sr: int = SR) -> np.ndarray:
    if sr not in _KW:
        _KW[sr] = _kw(sr)
    (b1, a1), (b2, a2) = _KW[sr]
    return ss.lfilter(b2, a2, ss.lfilter(b1, a1, np.asarray(x, dtype=np.float64), axis=0), axis=0)


def lufs(x, sr: int = SR, pre=None) -> float:
    """K-weighted level, ungated, as LUFS: -0.691 + 10 log10 of the channels' summed mean square.
    `pre` (samples before x, same channels) settles the filters first."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -240.0
    if pre is not None and len(pre):
        k = kweight(np.concatenate([np.asarray(pre, dtype=np.float64), x]), sr)[len(pre):]
    else:
        k = kweight(x, sr)
    k2 = k if k.ndim == 2 else k[:, None]
    return float(-0.691 + 10 * np.log10(np.sum(np.mean(k2 ** 2, 0)) + 1e-12))


def short_term(x, sr: int = SR, win_s: float = 3.0, hop_s: float = 1.0) -> np.ndarray:
    """K-weighted loudness of win_s windows every hop_s (ungated), as LUFS."""
    k = kweight(x, sr)
    p = np.sum(k ** 2, 1) if k.ndim == 2 else k ** 2
    c = np.concatenate([[0.0], np.cumsum(p)])
    w, h = int(win_s * sr), int(hop_s * sr)
    if len(p) <= w:
        return np.array([10 * np.log10(c[-1] / max(1, len(p)) + 1e-20) - 0.691])
    return np.array([10 * np.log10((c[i + w] - c[i]) / w + 1e-20) - 0.691 for i in range(0, len(p) - w, h)])


# ================================================================ beat grids
class Grid:
    """The original's beat grid, one beat numbering for the whole song. Most recordings have one part
    (one steady tempo): beat k is at t0 + k * 60 / bpm. A recording whose tempo changes has one part per
    stretch of steady tempo, each with its own tempo and its own t0 (the time its line gives beat 0),
    the numbering going on across them: part p holds the beats from its k_start on."""

    def __init__(self, g: dict):
        parts = g.get("parts") or [dict(bpm=g["bpm"], t0=g["t0"])]
        self.parts = []
        for i, p in enumerate(parts):
            self.parts.append(dict(bpm=float(p["bpm"]), t0=float(p["t0"]),
                                   k_start=-1e12 if i == 0 or p.get("k_start") is None else float(p["k_start"])))
        for i, p in enumerate(self.parts):          # where each part starts in time: at its first beat
            p["start"] = -1e12 if i == 0 else p["t0"] + p["k_start"] * 60.0 / p["bpm"]
        self.bpm, self.t0 = self.parts[0]["bpm"], self.parts[0]["t0"]
        self.beats_per_bar = int(g.get("beats_per_bar", 4))
        # how a beat divides: 4 (straight 8ths and 16ths) or 3 (a triplet feel: 6/8, 12/8, a shuffle)
        self.subdivision = 3 if int(g.get("subdivision", 4)) == 3 else 4
        self._ks = np.array([p["k_start"] for p in self.parts])
        self._ts = np.array([p["start"] for p in self.parts])
        self._t0 = np.array([p["t0"] for p in self.parts])
        self._per = np.array([60.0 / p["bpm"] for p in self.parts])

    def to_json(self) -> dict:
        out = dict(bpm=round(self.bpm, 4), t0=round(self.t0, 4), beats_per_bar=self.beats_per_bar, subdivision=self.subdivision)
        if len(self.parts) > 1:
            out["parts"] = [dict(bpm=round(p["bpm"], 4), t0=round(p["t0"], 4),
                                 k_start=None if i == 0 else int(round(p["k_start"]))) for i, p in enumerate(self.parts)]
        return out

    def part_of_beat(self, k):
        return np.clip(np.searchsorted(self._ks, np.asarray(k, dtype=np.float64), side="right") - 1, 0, len(self.parts) - 1)

    def part_of_time(self, t):
        return np.clip(np.searchsorted(self._ts, np.asarray(t, dtype=np.float64), side="right") - 1, 0, len(self.parts) - 1)

    def time(self, k):
        k = np.asarray(k, dtype=np.float64)
        p = self.part_of_beat(k)
        return self._t0[p] + k * self._per[p]

    def beat(self, t):
        t = np.asarray(t, dtype=np.float64)
        p = self.part_of_time(t)
        return (t - self._t0[p]) / self._per[p]

    def period(self, k=0.0):
        return self._per[self.part_of_beat(k)]


# ================================================================ notes, keys and chords
SHARPS = "C C# D D# E F F# G G# A A# B".split()
FLATS = "C Db D Eb E F Gb G Ab A Bb B".split()
PC = {n: i for i, n in enumerate(SHARPS)} | {n: i for i, n in enumerate(FLATS)} | {"Cb": 11, "Fb": 4, "E#": 5, "B#": 0}
QUALITIES = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11)}
# keys written with flats: F and the flat majors, and their relative minors
FLAT_MAJORS = {5, 10, 3, 8, 1, 6}


def hz(midi_note, cents: float = 0.0):
    """Frequency of a MIDI note; cents: the recording's tuning against A440 (analysis.json's tuning)."""
    return 440.0 * 2 ** ((np.asarray(midi_note, dtype=np.float64) - 69 + cents / 100) / 12)


def midi_of(f):
    return 69 + 12 * np.log2(np.maximum(np.asarray(f, dtype=np.float64), 1e-6) / 440.0)


def uses_flats(pc: int, minor: bool) -> bool:
    return ((pc + 3) % 12 if minor else pc) in FLAT_MAJORS


def note_name(pc: int, flats: bool = False) -> str:
    return (FLATS if flats else SHARPS)[pc % 12]


def key_name(pc: int, minor: bool) -> str:
    return note_name(pc, uses_flats(pc, minor)) + ("m" if minor else "")


def parse_key(name: str) -> tuple[int, bool]:
    """"Am" -> (9, True), "F#" -> (6, False), "A minor" -> (9, True), "Cmaj" -> (0, False)."""
    name = name.strip()
    root = name[:2] if len(name) > 1 and name[1] in "#b" else name[:1]
    rest = name[len(root):].strip().lower()
    if root.capitalize() not in PC:
        raise ValueError(f"not a key: {name!r} (e.g. \"Am\", \"F#\", \"Bb minor\")")
    return PC[root.capitalize()], rest.startswith("m") and not rest.startswith("maj")


def parse_chord(name: str) -> tuple[int, str]:
    root = name[:2] if len(name) > 1 and name[1] in "#b" else name[:1]
    q = name[len(root):]
    if root not in PC or q not in QUALITIES:
        raise ValueError(f"not a chord this knows: {name!r}")
    return PC[root], q


def chord_tones(name: str) -> list[int]:
    r, q = parse_chord(name)
    return [(r + i) % 12 for i in QUALITIES[q]]


def chord_name(root: int, quality: str, flats: bool) -> str:
    return note_name(root, flats) + quality


def avoid_share(pcw, chord: str) -> float:
    """The share of a sound's pitch-class weights pcw (12) on the chord's 'avoid' notes: a semitone above one
    of its tones and no tone itself (a minor ninth against it: the clash a sung note makes over another
    chord than its own)."""
    pcw = np.asarray(pcw, dtype=np.float64)
    tot = float(pcw.sum())
    if tot <= 0:
        return 0.0
    tones = set(chord_tones(chord))
    return float(sum(pcw[(t + 1) % 12] for t in tones if (t + 1) % 12 not in tones) / tot)


def harmony_gate(pcw, chords: list[str]) -> float:
    """The gain for a repeat of a sound (an echo of a sung word) that lands over these chords: 1 while 15 %
    or less of its notes clash with one of them, falling to 0.15 at 43 % (references/method.md)."""
    share = max((avoid_share(pcw, c) for c in chords), default=0.0)
    return float(np.clip(1.0 - 3.0 * (share - 0.15), 0.15, 1.0))


# Krumhansl-Kessler key profiles
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(chroma_sum) -> list[tuple[str, float, int, bool]]:
    """Keys by fit to the chroma: [(name, correlation, pc, minor)], best first."""
    c = np.asarray(chroma_sum, dtype=np.float64)
    out = []
    for minor, prof in ((False, KK_MAJOR), (True, KK_MINOR)):
        for pc in range(12):
            r = float(np.corrcoef(c, np.roll(prof, pc))[0, 1])
            out.append((key_name(pc, minor), r, pc, minor))
    return sorted(out, key=lambda x: -x[1])


def estimate_tuning(x_mono, sr: int = SR, fmin: float = 150.0, fmax: float = 2000.0) -> tuple[float, float]:
    """The recording's tuning against A440 in cents (-50..+50): the weighted circular mean of where its
    spectral peaks (fmin-fmax, 0.37 s frames, parabolic interpolation) sit between the equal-tempered
    semitones, refined on the peaks within 30 cents of it. Returns (cents, share of the peaks' weight
    within 15 cents of it). Old recordings are often far from A440 (tape speed): a third of a semitone is common,
    and a chroma on A440's semitones then smears every note over two pitch classes. Near +-50 the
    recording reads as either semitone: its key's name may be a semitone off, its tuning is right."""
    y = np.asarray(x_mono, dtype=np.float64)
    n = 16384
    offs, ws = [], []
    for a in range(0, len(y) - n, n):
        col = np.abs(np.fft.rfft(y[a:a + n] * np.hanning(n)))
        top = col.max()
        if top < 1e-4:
            continue
        pk, _ = ss.find_peaks(col, height=top * 0.1, distance=4)
        f = pk * sr / n
        pk = pk[(f > fmin) & (f < fmax) & (pk > 0) & (pk < len(col) - 1)]
        if not len(pk):
            continue
        l0, l1, l2 = (np.log(col[pk + d] + 1e-12) for d in (-1, 0, 1))
        den = l0 - 2 * l1 + l2
        d = np.where(np.abs(den) > 1e-12, 0.5 * (l0 - l2) / np.where(np.abs(den) > 1e-12, den, 1), 0.0)
        offs.append(1200 * np.log2((pk + d) * sr / n / 440.0))
        ws.append(col[pk])
    if not offs:
        return 0.0, 0.0
    o, w = np.concatenate(offs), np.concatenate(ws)
    m0 = float(np.angle(np.sum(w * np.exp(2j * np.pi * o / 100))) / (2 * np.pi) * 100)
    dev = (o - m0 + 50) % 100 - 50
    sel = np.abs(dev) < 30
    c = m0 + float(np.sum(w[sel] * dev[sel]) / np.sum(w[sel])) if sel.any() else m0
    c = (c + 50) % 100 - 50
    sure = float(np.sum(w[np.abs((o - c + 50) % 100 - 50) < 15]) / np.sum(w))
    return round(c, 1), round(sure, 2)


def chroma(x_mono, sr: int = SR, hop_s: float = 0.0232, fmin: float = 80.0, fmax: float = 2000.0,
           down: int = 4, nfft: int = 2048, cents: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Pitch-class energy (12, frames) and the frames' centre times: an STFT of the signal at sr/down,
    each bin shared between its two nearest semitones (of the recording's tuning, cents against A440),
    magnitudes log-compressed. For bass notes use down=8 (2.7 Hz bins at 44.1 kHz with nfft 2048)."""
    y = np.asarray(x_mono, dtype=np.float32)
    if down > 1:
        y = ss.resample_poly(y, 1, down).astype(np.float32)
    r = sr / down
    hop = max(1, int(round(hop_s * r)))
    f, t, S = ss.stft(y, fs=r, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    sel = (f >= fmin) & (f <= fmax)
    mag = np.log1p(100 * np.abs(S[sel])).astype(np.float32)
    m = midi_of(f[sel]) - cents / 100
    lo = np.floor(m).astype(int)
    w_hi = m - lo
    W = np.zeros((12, sel.sum()), dtype=np.float32)
    W[lo % 12, np.arange(sel.sum())] += 1 - w_hi
    W[(lo + 1) % 12, np.arange(sel.sum())] += w_hi
    return W @ mag, t


def beat_means(frames, times, edges) -> np.ndarray:
    """Means of frame columns (d, n) over the intervals [edges[i], edges[i+1]) of time: (d, len(edges)-1).
    An interval with no frame centre in it takes the nearest frame."""
    frames = np.asarray(frames)
    idx = np.searchsorted(times, edges)
    out = np.zeros((frames.shape[0], len(edges) - 1), dtype=np.float64)
    c = np.concatenate([np.zeros((frames.shape[0], 1)), np.cumsum(frames, axis=1)], axis=1)
    for i in range(len(edges) - 1):
        a, b = idx[i], idx[i + 1]
        if b > a:
            out[:, i] = (c[:, b] - c[:, a]) / (b - a)
        else:
            j = min(max(0, a), frames.shape[1] - 1)
            out[:, i] = frames[:, j]
    return out


# ================================================================ pitch (YIN)
def yin(y, sr: int, hop: int, fmin: float = 70.0, fmax: float = 1000.0, n: int = 2048):
    """Per frame (frame i centred at i * hop): pitch in Hz and YIN's aperiodicity (0 = a clean tone)."""
    y = np.pad(np.asarray(y, dtype=np.float32), (n // 2, n // 2 + n))
    frames = max(0, 1 + (len(y) - 2 * n) // hop)
    lo, hi = int(sr / fmax), int(sr / fmin)
    f0 = np.zeros(frames, dtype=np.float32)
    ap = np.ones(frames, dtype=np.float32)
    for s in range(0, frames, 512):
        idx = np.arange(n * 2)[None, :] + hop * np.arange(s, min(frames, s + 512))[:, None]
        x = y[idx]
        X = np.fft.rfft(x, axis=1)
        ac = np.fft.irfft(X * np.conj(np.fft.rfft(x[:, :n], n * 2, axis=1)), axis=1)[:, :n]
        e = np.cumsum(x ** 2, axis=1)
        e0 = e[:, n - 1:n]
        en = e[:, n - 1:2 * n - 1] - np.concatenate([np.zeros((len(x), 1), np.float32), e[:, :n - 1]], axis=1)
        d = e0 + en - 2 * ac
        d[:, 0] = 0
        cm = d[:, 1:] * np.arange(1, n)[None, :] / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-9)
        cm = np.concatenate([np.ones((len(x), 1), np.float32), cm], axis=1)
        seg = cm[:, lo:hi]
        k = np.argmin(seg, axis=1)
        val = seg[np.arange(len(seg)), k]
        f0[s:s + len(x)] = sr / (k + lo).astype(np.float32)
        ap[s:s + len(x)] = val
    return f0, ap


def voice_pitch(v_mono, sr: int = SR, hop_s: float = 0.01):
    """The voice's pitch track at 16 kHz: times, f0 (Hz, NaN where it does not sing a clear note),
    level (frame RMS)."""
    y = ss.resample_poly(np.asarray(v_mono, dtype=np.float64), 160, sr // 100) if sr % 100 == 0 else \
        ss.resample(np.asarray(v_mono, dtype=np.float64), int(len(v_mono) * 16000 / sr))
    r = 16000
    hop = int(hop_s * r)
    f0, ap = yin(y.astype(np.float32), r, hop, 70.0, 1000.0, 1024)
    n = len(f0)
    lvl = np.array([np.sqrt(np.mean(y[i * hop:i * hop + 1024] ** 2)) if i * hop < len(y) else 0.0 for i in range(n)])
    loud = np.percentile(lvl[lvl > 0], 95) if np.any(lvl > 0) else 1.0
    f = np.where((ap < 0.3) & (lvl > 0.12 * loud), f0, np.nan)
    return np.arange(n) * hop / r, f, lvl


def section_at(sections, b: float):
    """The section (dict with start, end, name, role) a remix beat falls in, or None."""
    for s in sections:
        if s["start"] <= b < s["end"]:
            return s
    return None


# ---- the added sounds between the parts
# each kind of added transition sound at this many transitions at most: the same whoosh, boom or fall at every seam
# becomes a sound of its own, heard again and again between the parts (a beat repeat's two halves count once). The
# other transitions are made of the song's own parts and the kit: the original's fills, a gap, a filter, a snare
# roll, a tom fill, a crash.
SEAM_FX = {"impact": 2, "reverse_crash": 2, "riser": 2, "downlifter": 1, "beat_repeat": 1}
SEAM_NAMES = {"impact": "impacts", "reverse_crash": "reverse crashes", "riser": "risers", "downlifter": "downlifters",
              "beat_repeat": "beat repeats"}


def seam_of(ev: dict, starts: list) -> float | None:
    """The transition (a section's first beat) an added sound belongs to: the one it lands on or leads into (an impact
    or a reverse crash at it, a riser or a beat repeat ending at it, a downlifter falling into it, or out of it when it
    starts there); its own beat when no section starts within a beat of it. None for other events."""
    t = ev.get("type")
    if t in ("impact", "reverse_crash"):
        x = float(ev["at"])
    elif t in ("riser", "beat_repeat"):
        x = float(ev["to"])
    elif t == "downlifter":
        x = float(ev["at"]) if any(abs(float(ev["at"]) - s) < 1e-6 for s in starts) else float(ev["at"]) + float(ev.get("beats", 4))
    else:
        return None
    near = min(starts, key=lambda s: abs(s - x)) if starts else x
    return round(float(near if abs(near - x) <= 1.0 else x), 3)


def seam_counts(events: list, starts: list) -> dict:
    """At how many transitions each kind of added sound comes."""
    seen = {}
    for ev in events:
        sm = seam_of(ev, starts)
        if sm is not None:
            seen.setdefault(ev["type"], set()).add(sm)
    return {k: len(v) for k, v in seen.items()}


def seam_budget(events: list, starts: list, first: list) -> tuple[list, dict]:
    """The events with each kind of added transition sound kept at SEAM_FX transitions at most: those at the seams in
    `first` (in their order: the final's first beat, the first drop's, ...), then the earliest. Returns the events
    kept and {kind: [the seams left out]}."""
    seams = {}
    for ev in events:
        sm = seam_of(ev, starts)
        if sm is not None:
            seams.setdefault(ev["type"], set()).add(sm)
    rank = {round(float(f), 3): i for i, f in reversed(list(enumerate(first)))}
    keep = {t: set(sorted(v, key=lambda s: (rank.get(s, len(first)), s))[:SEAM_FX.get(t, len(v))]) for t, v in seams.items()}
    out, left = [], {}
    for ev in events:
        sm = seam_of(ev, starts)
        if sm is None or sm in keep[ev["type"]]:
            out.append(ev)
        else:
            left.setdefault(ev["type"], set()).add(sm)
    return out, {k: sorted(v) for k, v in left.items()}


def unused_instrumental(sections: list, form: list, bpb: int) -> tuple[float, float] | None:
    """The original's longest passage without voice (an analysis section with "voice" false, at least 4 bars, not its
    last) that no section of the form plays half of: its first 8 bars at most. Its own melody (a solo, an interlude,
    the rest of a long intro) is what the remix otherwise leaves out. form: dicts with the original beats a, b."""
    best = None
    for i, s in enumerate(sections):
        if s.get("voice", True) or i == len(sections) - 1:
            continue
        a, b = float(s["k"][0]), float(s["k"][1])
        if b - a < 4 * bpb or any(min(b, f["b"]) - max(a, f["a"]) > 0.5 * (b - a) for f in form):
            continue
        if best is None or b - a > best[1] - best[0]:
            best = (a, b)
    return (best[0], min(best[1], best[0] + 8 * bpb)) if best else None


def free_repeats(sections: list, band: list, voiced: list, q: float, most: int = 2) -> list:
    """The band passages the remix plays in more than `most` sections where no voice sings (under a beat of it):
    [([k0, k1], [section names])]. sections: dicts with name, start, end (remix beats); band: [[b0, b1, k0]] (the
    original's beat k0 at remix beat b0); voiced: [(b0, b1)] remix beats; q: remix beats an original beat."""
    free = []
    for s in sections:
        if sum(max(0.0, min(s["end"], v1) - max(s["start"], v0)) for v0, v1 in voiced) > 1.0:
            continue
        for b0, b1, k0 in band:
            x0, x1 = max(b0, s["start"]), min(b1, s["end"])
            if x1 - x0 >= 1.0:
                free.append((s["name"], k0 + (x0 - b0) / q, k0 + (x1 - b0) / q))
    groups = []
    for name, k0, k1 in free:
        for g in groups:
            a, b = g[0]
            if min(b, k1) - max(a, k0) >= 0.5 * min(b - a, k1 - k0):
                g[0] = [min(a, k0), max(b, k1)]
                if name not in g[1]:
                    g[1].append(name)
                break
        else:
            groups.append([[k0, k1], [name]])
    return [(g[0], g[1]) for g in groups if len(g[1]) > most]


# ================================================================ the song's phrases, from its sung lines
PHRASE_SAME = 0.6         # two lines this alike (the share of their words in common) are one line sung again


def chords_agree(x: list, y: list) -> float:
    """How alike two chord sequences are, chord by chord: the same chord counts 1, the same root with three tones in
    common (Am and Am7) 0.75; places without a chord ("N") left out (1.0 when none are left)."""
    pairs = [(a, b) for a, b in zip(x, y) if a and b and a != "N" and b != "N"]
    if not pairs:
        return 1.0
    ok = 0.0
    for a, b in pairs:
        if a == b:
            ok += 1
            continue
        try:
            if parse_chord(a)[0] == parse_chord(b)[0] and len(set(chord_tones(a)) & set(chord_tones(b))) >= 3:
                ok += 0.75
        except ValueError:
            pass
    return ok / len(pairs)


def line_kinds(lines: list) -> list[int]:
    """A number per sung line: lines with (nearly) the same words share it (a chorus sung again, a line repeated)."""
    words = [set(re.findall(r"\w+", (ln.get("text") or "").lower())) for ln in lines]
    kinds, n = [], 0
    for i, w in enumerate(words):
        k = next((kinds[j] for j in range(i) if w and words[j]
                  and len(w & words[j]) >= PHRASE_SAME * len(w | words[j])), None)
        if k is None:
            k, n = n, n + 1
        kinds.append(k)
    return kinds


def phrase_breaks(lines: list, kinds: list, bpb: int) -> list[int]:
    """The lines phrases start with: the first; one after a pause of two bars or more (an interlude); one where a run
    of lines sung again elsewhere starts (the line before it is not the one before its repeat: a chorus coming in);
    and the line after such a run where its repeat goes on with other lines (the verse after a chorus). A run holds
    two different lines at least: one line sung again and again (a refrain line, "la la la") starts no phrases."""
    n = len(lines)
    out = {0} if n else set()
    for i in range(1, n):
        if lines[i]["k_on"] - max(ln["k_end"] for ln in lines[:i]) >= 2 * bpb:
            out.add(i)
    for i in range(n - 1):
        longest = None
        for j in range(n - 1):
            if j == i or kinds[i] != kinds[j] or kinds[i + 1] != kinds[j + 1] or (i and j and kinds[i - 1] == kinds[j - 1]):
                continue
            m = 2
            while i + m < n and j + m < n and kinds[i + m] == kinds[j + m]:
                m += 1
            if len(set(kinds[i:i + m])) < 2:
                continue
            out.add(i)
            # (a repeat that runs into the song's end says nothing of where this run ends when the two overlap: a
            # couplet sung three times over is one phrase)
            end = i + m if i + m < n and (j + m < n or j >= i + m) else None
            if longest is None or m > longest[0]:
                longest = (m, end)
        if longest and longest[1] is not None:
            out.add(longest[1])                  # (where its longest repeat ends: a shorter one may end inside it)
    return sorted(out)


def phrase_sections(A: dict, lines: list) -> list[dict] | None:
    """The song's sections where its phrases start, from its sung lines and its chords. None for a song with no words,
    whose lyrics sing no run of lines twice, or whose lines come again and again in short runs (a quarter of its
    phrases under three bars: a refrain line sung over and over): then the analysis' sections stand.

    The lines are cut into phrases (phrase_breaks; one sung twice or more over is one); the phrase sung most often
    (then the longest) is the chorus. Each phrase starts on a downbeat. The first time it is sung: the bar line at or
    after its first line (a pickup, up to a bar minus half a beat before it) or the one before it (a line coming in up
    to two beats late), whichever gives the phrase an even number of bars (to the next phrase's start, or to the bar
    line its last line ends by when an interlude follows), else the late one when it is a beat late at most, else the
    pickup. Each time it is sung again: where its chords repeat the first time's best, within a bar of where its lines
    say; another phase than the bars before it only when its chords say so clearly (0.8 of them agreeing, 0.15 over
    the best on that phase: the song's bars shift there by half a bar, after a bar of two beats, which the analysis'
    one grid of bars cannot show); where its chords agree under 0.6 on that phase, its first line where the first
    time's was against its downbeat. The bar lines after a phrase follow its phase. Between the phrases, the
    analysis' sections there (an intro, an interlude, the outro), clipped to the stretch; a stretch under four bars is
    the tail of the phrase before it (the band's answer to its lines). Each section: k [start, end] in the original's
    beats (two phrases may overlap by a beat or two where the song's bars shift back: both whole bars), label (the
    analysis' letter where its first time is, another where that one is taken), role_guess ("chorus" or "verse" for a
    phrase, the analysis' for a stretch without voice), voice, lines [first, last], pickup (beats its first line
    starts before its downbeat), repeats (the k of its first time, when its chords placed it), shifted (half a bar
    off the analysis' bars)."""
    if not lines or not any((ln.get("text") or "").strip() for ln in lines):
        return None
    secs = A.get("sections") or []
    if not secs:
        return None
    bpb = int(A["grid"]["beats_per_bar"])
    per = {int(k): c for k, c in A.get("chords", {}).get("per_beat", [])}
    kinds = line_kinds(lines)
    blocks, units = [], []
    br = phrase_breaks(lines, kinds, bpb)
    for a, b in zip(br, br[1:] + [len(lines)]):
        bl = list(range(a, b))
        if blocks and units[-1] == [kinds[i] for i in bl] and lines[a]["k_on"] - lines[blocks[-1][-1]]["k_end"] < 2 * bpb:
            blocks[-1] += bl                         # (a phrase sung twice or more over: one)
        else:
            blocks.append(bl)
            units.append([kinds[i] for i in bl])
    keys = [tuple(kinds[i] for i in bl[:2]) for bl in blocks]
    count = {k: keys.count(k) for k in keys}
    if max(count.values()) < 2:
        return None
    # lyrics whose lines come again and again in short runs (a refrain line sung over and over through the verses)
    # cut the song into phrases of a few bars: no sections; the analysis' stand
    spans = [lines[bl[-1]]["k_end"] - lines[bl[0]]["k_on"] for bl in blocks]
    if sum(x < 3 * bpb for x in spans) > 0.25 * len(spans):
        return None
    chorus = max(count, key=lambda k: (count[k], max(len(bl) for bl, kk in zip(blocks, keys) if kk == k)))
    ons = [float(lines[bl[0]]["k_on"]) for bl in blocks]
    ends = [float(lines[bl[-1]]["k_end"]) for bl in blocks]

    def after(x, t):                                 # the first bar line of x's phase at or after t
        return x + max(1, math.ceil((t - x) / bpb)) * bpb

    def place(nxt):
        """Each phrase's downbeat, given where the phrases after them start (None: not known yet)."""
        anchors, reps, first, phase = [], [], {}, 0
        for i, (on, end, key) in enumerate(zip(ons, ends, keys)):
            anchor, rep = None, None
            if key in first:                         # sung again: where its chords repeat the first time's
                a0, on0, n0 = first[key]
                guess = int(round(a0 + on - on0))
                n = int(min(n0, 8 * bpb))
                want = [per.get(int(a0) + x, "N") for x in range(n)]
                sc = {c: chords_agree(want, [per.get(c + x, "N") for x in range(n)]) for c in range(guess - bpb, guess + bpb + 1)}
                same = max((c for c in sc if (c - a0) % bpb == 0), key=lambda c: (sc[c], -abs(c - guess)))
                best = max(sc, key=lambda c: (sc[c], -abs(c - guess)))
                if sc[best] >= 0.8 and sc[best] >= sc[same] + 0.15:
                    anchor, rep = float(best), float(a0)       # (the bars shift: only on a clear repeat)
                elif sc[same] >= 0.6:
                    anchor, rep = float(same), float(a0)
                else:                                # (its first line where the first time's was against its downbeat)
                    anchor = float(phase + round((on - (on0 - a0) - phase) / bpb) * bpb)
            if anchor is None:
                late = phase + math.floor((on - phase) / bpb) * bpb
                pick = late + bpb
                cands = [x for x in (late, pick) if (x <= on and on - x <= 2.0) or (x > on and x - on <= bpb - 0.5)]
                if not cands:
                    cands = [late if on - late <= bpb / 2 else pick]

                def bars(x):
                    stop = after(x, end - 0.25)
                    if nxt and nxt[i] is not None and nxt[i] < stop:
                        stop = nxt[i]
                    return (stop - x) / bpb
                even = [x for x in cands if abs(bars(x) - round(bars(x))) < 1e-6 and round(bars(x)) % 2 == 0]
                anchor = float(even[0] if len(even) == 1 else late if late in cands and on - late <= 1.0 else max(cands))
            anchors.append(anchor)
            reps.append(rep)
            phase = int(round(anchor)) % bpb
            if key not in first:
                first[key] = (anchor, on, after(anchor, end - 0.25) - anchor)
        return anchors, reps
    anchors, reps = place(None)
    for _ in range(3):                               # the phrases' ends from where the next ones start, until it holds
        nxt = [anchors[i + 1] if i + 1 < len(anchors) and anchors[i + 1] - ends[i] < bpb else None
               for i in range(len(anchors))]
        new = place(nxt)
        if new[0] == anchors:
            break
        anchors, reps = new

    def overlap(a, b, s):
        return min(b, float(s["k"][1])) - max(a, float(s["k"][0]))
    out, lab = [], {}
    spare = (chr(c) for c in range(ord(max(str(s.get("label", "A"))[:1] or "A" for s in secs)) + 1, ord("Z") + 1))
    for i, (bl, key, anchor, rep) in enumerate(zip(blocks, keys, anchors, reps)):
        stop = after(anchor, ends[i] - 0.25)
        if i + 1 < len(anchors) and anchors[i] < anchors[i + 1] < stop:
            stop = max(anchors[i + 1], stop - bpb) if anchors[i + 1] % bpb == anchor % bpb else stop
        if key not in lab:                           # (the analysis' letter where it is first sung, unless another has it)
            home = max(secs, key=lambda s: overlap(anchor, stop, s)).get("label", "?")
            lab[key] = home if home not in lab.values() else next(spare, "?")
        out.append(dict(k=[anchor, stop], label=lab[key],
                        role_guess="chorus" if key == chorus else "verse", voice=True, lines=[bl[0], bl[-1]],
                        pickup=round(max(0.0, anchor - ons[i]), 2), repeats=rep, shifted=bool(anchor % bpb)))

    def stretch(a, b, where):
        pieces = []
        for s in secs:
            x0, x1 = max(a, float(s["k"][0])), min(b, float(s["k"][1]))
            if x1 - x0 <= 0:
                continue
            role = s.get("role_guess", "instrumental") if not s.get("voice") else "intro" if where == 0 else \
                "outro" if where == 2 else "instrumental"
            if pieces and pieces[-1]["k"][1] - pieces[-1]["k"][0] < bpb:
                x0 = pieces.pop()["k"][0]            # (less than a bar: part of its neighbour)
            elif pieces and x1 - x0 < bpb:
                pieces[-1]["k"][1] = x1
                continue
            pieces.append(dict(k=[x0, x1], label=s.get("label", "?"), role_guess=role, voice=False, lines=None,
                               pickup=0.0, repeats=None, shifted=bool(x0 % bpb)))
        return pieces
    res, t = [], float(secs[0]["k"][0])
    for s in out:
        a = s["k"][0]
        if a - t >= 4 * bpb or (not res and a - t >= bpb):
            res += stretch(t, a, 0 if not res else 1)
        elif res and a > t:
            res[-1]["k"][1] = a                      # (under four bars between two phrases: the tail of the one before)
        elif not res and a > t:
            s["k"][0] = t
        res.append(s)
        t = max(t, s["k"][1])
    k_end = float(secs[-1]["k"][1])
    if k_end - t >= 4 * bpb:
        res += stretch(t, k_end, 2)
    elif k_end > t:
        res[-1]["k"][1] = k_end
    return res
