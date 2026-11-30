"""The song's voice on its own: what the singer does, for the levels to follow.

Optional: needs the Demucs vocal separator (pip install demucs; with PyTorch, on a CUDA GPU when
there is one). Without it every function here returns None and the generator works from the
mixed song as before.

    python vocals.py "<song folder or audio file>"      # separate and print what the voice does

The separated voice is kept in a cache (cache_dir(), one file per recording) and reused. From it:
  - notes: each sung note (start, end, pitch), from the voice's onsets and its pitch;
  - holds: notes the singer holds or glides on (an arc fits: the saber follows the voice);
  - runs: one syllable sung again and again quickly ("to-o-o-o", "na-na-na"): an arced burst
    fits (one saber, a cube per syllable, linked by arcs).
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np
import soundfile as sf

import audio as A  # noqa: E402

SR = 44100
HOP = 512                      # the same frames as audio.analyze at 44.1 kHz
VOICED_LOUD = 0.12             # the voice is singing where it is at least this share of its loud level
VOICED_YIN = 0.3               # ... and periodic (YIN aperiodicity below this)
RASP_LOUD = 0.3                # a raspy or shouted voice is less periodic: where it is this loud ...
RASP_YIN = 0.5                 # ... aperiodicity below this still counts as singing (its pitch is kept
RASP_PITCH = 1.5               # only within this many semitones of the clearly sung pitch next to it)
HOLD_MIN_S = 0.45              # a note held this long (or a glide) is a hold
SCOOP_S = 0.15                 # a note this short sung straight on into the next is a slide into it (one held note)
SYLLABLE_DIP = 0.4             # ... unless the voice dips this much around it (a new syllable sung on the drum)
BLEED_S = 0.03                 # a voice onset this close to a hit in the mix may be the drum bleeding into the voice
RUN_MIN = 3                    # a run: at least this many notes ...
RUN_GAP_S = (0.1, 0.45)        # ... starting this far apart ...
RUN_PITCH = 0.8                # ... on one pitch (semitones between neighbours), sung on without a breath
RUN_MAX_S = 1.0                # a longer run is cut into pieces this long at most
ORNAMENT_S = 0.16              # a shorter note on another pitch between two of them is an ornament: skipped
NOTE_DIP = 0.25                # a syllable sung again: the voice dips at least this much between the two


def available() -> bool:
    try:
        import demucs  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _crc(path: Path) -> str:
    c = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return f"{c:08x}"


def cache_dir() -> Path:
    """Where separated voices are kept (one file per recording, by its checksum)."""
    import os
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".cache")
    return Path(base) / "beat-saber-mapper" / "vocals"


def cached_stem(src: Path) -> Path | None:
    """The voice already separated from `src` (or from the recording it was converted from:
    alias), without separating anything. None when there is none."""
    try:
        key = _crc(Path(src))
    except OSError:
        return None
    meta = cache_dir() / f"{key}.json"
    if not meta.exists():
        return None
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
    except Exception:
        return None
    out = cache_dir() / f"{m.get('same_as') or key}.flac"
    return out if out.exists() else None


def alias(converted: Path, original: Path) -> bool:
    """Record that `converted` (a song's song.egg) is the same recording as `original`, whose
    voice is separated already, so checking the song later finds that voice."""
    stem = cached_stem(original)
    if stem is None:
        return False
    (cache_dir() / f"{_crc(Path(converted))}.json").write_text(
        json.dumps({"audio_crc": _crc(Path(converted)), "same_as": stem.stem}), encoding="utf-8")
    return True


def stem_path(src: Path, folder: Path | None = None) -> Path | None:
    """The voice separated from `src`, kept in cache_dir() and reused while the recording is
    the same. None when Demucs is not installed."""
    src = Path(src)
    key = _crc(src)
    cache = cache_dir()
    out, meta = cache / f"{key}.flac", cache / f"{key}.json"
    if out.exists() and meta.exists():
        try:
            if json.loads(meta.read_text(encoding="utf-8")).get("audio_crc") == key:
                return out
        except Exception:
            pass
    if not available():
        return None
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    wav = torch.from_numpy(y.T.copy())
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    model = get_model("htdemucs")
    model.eval()
    if sr != model.samplerate:
        import julius
        wav = julius.resample_frac(wav, sr, model.samplerate)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ref = wav.mean(0)
    mean, std = float(ref.mean()), float(ref.std()) or 1.0
    with torch.no_grad():
        srcs = apply_model(model, ((wav - mean) / std)[None], device=dev, shifts=0, split=True, overlap=0.25, progress=False)[0]
    voc = (srcs[model.sources.index("vocals")] * std + mean).mean(0).cpu().numpy()
    if model.samplerate != SR:
        import julius
        voc = julius.resample_frac(torch.from_numpy(voc), model.samplerate, SR).numpy()
    cache.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), voc, SR, format="FLAC")
    meta.write_text(json.dumps({"audio_crc": key, "model": "htdemucs"}), encoding="utf-8")
    return out


def _yin(y: np.ndarray, sr: int, hop: int, fmin: float = 80.0, fmax: float = 1000.0, n: int = 2048):
    """Per frame (centred like audio.analyze): pitch in Hz (0 = none) and how periodic it is
    (YIN's aperiodicity, 0 = a clean tone)."""
    y = np.pad(y.astype(np.float32), (n // 2, n // 2 + n))
    frames = 1 + (len(y) - 2 * n) // hop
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
        lag = (k + lo).astype(np.float32)
        f0[s:s + len(x)] = sr / lag
        ap[s:s + len(x)] = val
    return f0, ap


class Voice:
    """What the singer does (times in seconds)."""

    def __init__(self, path: Path):
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        self.a = A.analyze(path)                      # onsets, loudness, flux of the voice alone
        f0, ap = _yin(y, sr, HOP)
        nf = len(self.a.rms)
        f0, ap = np.resize(f0, nf), np.resize(ap, nf)
        loud = float(np.percentile(self.a.rms, 95)) or 1.0
        clear = (self.a.rms >= VOICED_LOUD * loud) & (ap < VOICED_YIN)
        rasp = (self.a.rms >= RASP_LOUD * loud) & (ap < RASP_YIN) & ~clear
        midi = 69 + 12 * np.log2(np.maximum(f0, 1) / 440.0)
        self.midi = np.where(clear, midi, np.nan)
        # a raspy frame between clearly sung ones: sung, on the clear pitch near it (folded by
        # octaves, which YIN often jumps by on a rough voice), its own pitch when it agrees
        near = int(0.15 / self.a.hop_s)
        last, last_f = np.nan, -10 ** 9
        nxt = np.full(nf, np.nan)
        nxt_f = np.full(nf, 10 ** 9)
        cur, cur_f = np.nan, 10 ** 9
        for f in range(nf - 1, -1, -1):
            if clear[f]:
                cur, cur_f = midi[f], f
            nxt[f], nxt_f[f] = cur, cur_f
        self.voiced = clear.copy()
        for f in range(nf):
            if clear[f]:
                last, last_f = midi[f], f
                continue
            if not rasp[f]:
                continue
            ref = last if f - last_f <= near else nxt[f] if nxt_f[f] - f <= near else np.nan
            if np.isnan(ref):
                continue
            m = midi[f] - 12 * round((midi[f] - ref) / 12)
            self.voiced[f] = True
            self.midi[f] = m if abs(m - ref) <= RASP_PITCH else ref
        self.hop_s = self.a.hop_s
        # the sung notes, their starts and the runs: the clearly sung voice. The held notes: the
        # voice with its raspy stretches too (a shouted "Go!", a rough "to-mor-row" held out)
        rough_voiced, rough_midi = self.voiced, self.midi
        self.voiced, self.midi = clear, np.where(clear, midi, np.nan)
        self.notes = self._notes()
        self.runs = self._runs()
        self.voiced, self.midi = rough_voiced, rough_midi
        rough = self._notes()
        self.rough = rough                            # (where the voice sings at all, rasp included)
        self.holds = self._holds(rough, self._runs(rough))
        self.voiced, self.midi = clear, np.where(clear, midi, np.nan)

    def _notes(self) -> list[dict]:
        """Sung notes. The voice sings in stretches (voiced, at least a moment long); a stretch is
        split where the loudness clearly dips and comes back (a syllable sung again) or where the
        pitch steps to another note and stays there."""
        v, hop = self.voiced, self.hop_s
        k = max(1, int(0.04 / hop))
        env = np.convolve(self.a.rms, np.ones(k) / k, mode="same")
        notes = []
        f, nf = 0, len(v)
        while f < nf:
            if not v[f]:
                f += 1
                continue
            g = f
            while g < nf and (v[g] or (g + 1 < nf and v[g + 1]) or (g + 2 < nf and v[g + 2])):
                g += 1                                       # a stretch (gaps under ~3 frames bridged)
            if (g - f) * hop >= 0.08:
                notes += self._split(f, g, env)
            f = g + 1
        return notes

    def _split(self, f0: int, f1: int, env: np.ndarray) -> list[dict]:
        hop = self.hop_s
        w = max(1, int(0.05 / hop))
        cuts = [f0]
        # loudness dips: a valley at least NOTE_DIP below the peaks on both sides
        peaks = [x for x in range(f0 + 1, f1 - 1) if env[x] >= env[max(f0, x - w):x + w + 1].max()]
        for p, q in zip(peaks, peaks[1:]):
            valley = p + int(np.argmin(env[p:q + 1]))
            if env[valley] <= (1 - NOTE_DIP) * min(env[p], env[q]) and valley - cuts[-1] >= int(0.08 / hop):
                cuts.append(valley)
        # pitch steps: the median pitch before and after differs by a semitone or more
        m = self.midi
        x = cuts[-1] + int(0.08 / hop)
        step = int(0.06 / hop)
        out_cuts = []
        for c in range(f0 + step, f1 - step):
            a_, b_ = m[c - step:c], m[c:c + step]
            if np.isnan(a_).all() or np.isnan(b_).all():
                continue
            if abs(np.nanmedian(b_) - np.nanmedian(a_)) >= 1.0 and all(abs(c - y) >= int(0.08 / hop) for y in cuts + out_cuts):
                out_cuts.append(c)
        cuts = sorted(cuts + out_cuts) + [f1]
        notes = []
        for a_, b_ in zip(cuts, cuts[1:]):
            if (b_ - a_) * hop < 0.06:
                continue
            seg = m[a_:b_]
            if np.isnan(seg).all():
                continue
            lo, hi = np.nanpercentile(seg, 10), np.nanpercentile(seg, 90)
            notes.append({"t": a_ * hop, "end": b_ * hop, "pitch": float(np.nanmedian(seg)), "glide": float(hi - lo),
                          "strength": float(env[a_:b_].max() / (np.percentile(self.a.rms, 95) or 1.0)),
                          "joined": a_ != f0})              # sung on from the note before, no breath between
        return notes

    def _holds(self, notes: list[dict], runs: list[list[dict]]) -> list[dict]:
        """Notes held at least HOLD_MIN_S. A held note the voice wobbles on (a rasp, a tremolo) is
        split by its loudness dips into notes sung on one from the other on one pitch; those not
        in a run ("o-o-o") are one held note again."""
        in_run = {id(n) for r in runs for n in r}
        out, cur = [], None
        for n in notes:
            scoop = cur is not None and cur["end"] - cur["t"] <= SCOOP_S       # (a short slide up into the note)
            if cur is not None and n["joined"] and id(n) not in in_run and not cur["run"] \
                    and n["t"] - cur["end"] <= 0.03 and (abs(n["pitch"] - cur["pitch"]) <= RUN_PITCH or scoop):
                if scoop:
                    cur["pitch"] = n["pitch"]
                cur["end"] = n["end"]
                cur["glide"] = max(cur["glide"], n["glide"])
                cur["strength"] = max(cur["strength"], n["strength"])
                continue
            if cur is not None:
                out.append(cur)
            cur = {**n, "run": id(n) in in_run}
        if cur is not None:
            out.append(cur)
        raw = [{k: v for k, v in h.items() if k != "run"} for h in out]
        if self is not None:
            self.held_raw = raw                        # (split at syllable attacks later: split_holds)
        return [h for h in raw if h["end"] - h["t"] >= HOLD_MIN_S]

    def split_holds(self, mix_onsets) -> list[dict]:
        """A held note ends where the voice attacks a new syllable ("ti-red of the": a line sung on
        one note is no held note): the voice's own onsets inside it split it, except one that is
        a hit in the mix too (a drum bleeding into the separated voice). Sets and returns
        self.holds (the pieces still HOLD_MIN_S long)."""
        mix = np.asarray(mix_onsets if mix_onsets is not None else [], dtype=float)
        k = max(1, int(0.04 / self.a.hop_s))
        env = np.convolve(self.a.rms, np.ones(k) / k, mode="same")

        def dips(t):
            # a new syllable: the voice dips (between the two) around its attack; a drum bleeding
            # into a held vowel does not make the voice dip
            near = env[self.a.frame(t - 0.1):self.a.frame(t + 0.1) + 1]
            wide = env[self.a.frame(t - 0.25):self.a.frame(t + 0.25) + 1]
            return len(near) and len(wide) and float(near.min()) <= (1 - SYLLABLE_DIP) * float(wide.max())
        att = [t for t in self.a.onsets if not len(mix) or float(np.min(np.abs(mix - t))) > BLEED_S or dips(t)]
        out = []
        for h in getattr(self, "held_raw", self.holds):
            cuts = [h["t"]] + [t for t in att if h["t"] + 0.12 < t < h["end"] - 0.08] + [h["end"]]
            for a_, b_ in zip(cuts, cuts[1:]):
                if b_ - a_ >= HOLD_MIN_S:
                    out.append({**h, "t": a_, "end": b_})
        self.holds = out
        return out

    def _runs(self, notes: list[dict] | None = None) -> list[list[dict]]:
        """One syllable sung again and again quickly ("to-o-o-o"): notes on one pitch, each sung on
        from the one before without a breath. A breath, or RUN_MAX_S, starts the next run; a quick
        ornament between two of them is skipped."""
        runs, cur = [], []
        for n in (self.notes if notes is None else notes):
            if cur and n["end"] - n["t"] < ORNAMENT_S and abs(n["pitch"] - cur[-1]["pitch"]) > RUN_PITCH:
                continue
            if cur:
                p = cur[-1]
                gap = n["t"] - p["t"]
                if not (n["joined"] and RUN_GAP_S[0] <= gap <= RUN_GAP_S[1] and abs(n["pitch"] - p["pitch"]) <= RUN_PITCH
                        and n["t"] - cur[0]["t"] <= RUN_MAX_S):
                    if len(cur) >= RUN_MIN:
                        runs.append(cur)
                    cur = []
            cur.append(n)
        if len(cur) >= RUN_MIN:
            runs.append(cur)
        return runs

    def onset_strength(self) -> np.ndarray:
        """Per frame, 0..1: a sung note starting (the voice's own onsets where it is voiced)."""
        s = np.zeros(len(self.a.flux), dtype=np.float32)
        for n in self.notes:
            f = int(round(n["t"] / self.hop_s))
            s[max(0, f - 2):f + 3] = np.maximum(s[max(0, f - 2):f + 3], min(1.0, 0.4 + n["strength"]))
        return s


def voice(src: Path, folder: Path | None = None) -> Voice | None:
    p = stem_path(src, folder)
    return Voice(p) if p is not None else None


if __name__ == "__main__":
    import bsmap
    arg = Path(sys.argv[1])
    if arg.is_dir():
        song = bsmap.load_song(arg)
        src, folder = arg / song.song_file, arg
    else:
        src, folder = arg, None
    v = voice(src, folder)
    if v is None:
        sys.exit("Demucs is not installed (pip install demucs): no separated voice.")
    fmt = lambda t: f"{int(t // 60)}:{t % 60:05.2f}"
    print(f"{len(v.notes)} sung notes, {len(v.holds)} holds, {len(v.runs)} runs")
    for h in v.holds:
        print(f"hold {fmt(h['t'])}-{fmt(h['end'])} pitch {h['pitch']:.1f} glide {h['glide']:.1f}")
    for r in v.runs:
        print(f"run  {fmt(r[0]['t'])}-{fmt(r[-1]['t'])} {len(r)} notes, pitch {r[0]['pitch']:.1f}")
