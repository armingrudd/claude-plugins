"""The song's voice on its own: what the singer does, for the levels to follow; and its other
parts (drums, bass, the other instruments) on their own, for the part that leads (lead.py).

Optional: needs a separator, with PyTorch (on a CUDA GPU when there is one):
  - the voice: the MelBand-RoFormer vocal model (pip install "audio-separator[gpu]", or
    audio-separator without a GPU; its model, ~0.9 GB, is downloaded once into
    cache_dir()/../models), the cleanest voice; else Demucs (pip install demucs);
  - the drums, bass and other instruments: Demucs (htdemucs; its model ~80 MB).
Without them every function here returns None and the generator works from the mixed song.

    python vocals.py "<song folder or audio file>"      # separate and print what the voice does

The separated voice is kept in a cache (cache_dir(), one file per recording) and reused, the
other parts as a small file of their sound features (no audio). A voice an older model separated
(Demucs) is separated again once the RoFormer model is installed. From the voice:
  - notes: each sung note (start, end, pitch), from the voice's onsets and its pitch;
  - holds: notes the singer holds or glides on (an arc fits: the saber follows the voice);
  - runs: one syllable sung again and again quickly ("ku-u-u-u", "na-na-na"): an arced burst
    fits (one saber, a block per syllable, linked by arcs).
"""
from __future__ import annotations

import itertools
import json
import shutil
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
SINGER_TOP_P = 99              # the singer's highest pitch: this percentile of the clearly sung frames in the lines,
SINGER_TOP_ABOVE = 9.0         # ... at least this many semitones over their median,
SINGER_TOP_SLACK = 1.0         # ... and this many more: the voice stem higher is an instrument left in it
SINGER_TOP_MIN_S = 10.0        # (measured from at least this much singing)


ROFORMER = "vocals_mel_band_roformer.ckpt"    # audio-separator's MelBand-RoFormer vocal model
ROFORMER_NAME = "mel_band_roformer"           # (the model a cached voice was separated by, as its note says)
PARTS = ("drums", "bass", "other")
# A lead instrument's pitch (lead.py) is kept with the parts: the "other" part's, and Demucs' voice
# part's (it takes much of a solo violin), where one clear tone plays
LEAD_FMIN, LEAD_FMAX = 150.0, 2500.0   # (a violin from its open G, 196 Hz, up; a sax, a flute, a synth lead)
LEAD_YIN = 0.25                        # one clear tone: YIN aperiodicity below this (chords and pads are far above)
PITCHED = ("other", "vocals")


def demucs_available() -> bool:
    try:
        import demucs  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def roformer_available() -> bool:
    try:
        import audio_separator  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def available() -> bool:
    """A voice separator is installed (RoFormer or Demucs)."""
    return roformer_available() or demucs_available()


def model_dir() -> Path:
    """Where the separator models are kept (the RoFormer model is downloaded there once)."""
    return cache_dir().parent / "models"


def _peak_chunk(f) -> tuple[int, int] | None:
    """Where a WAV file's PEAK chunk is (from, to), or None (not a WAV, or none in it)."""
    head = f.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    pos = 12
    while True:
        f.seek(pos)
        h = f.read(8)
        if len(h) < 8:
            return None
        n = int.from_bytes(h[4:8], "little")
        if h[:4] == b"PEAK":
            return pos, pos + 8 + n + (n & 1)
        pos += 8 + n + (n & 1)


def _crc(path: Path) -> str:
    """The recording's checksum, the key of its cached voice. A WAV file's PEAK chunk is left out:
    libsndfile writes the time of writing into it, so the same audio written again (create_song's
    prepared audio, on every build) would never find the voice separated before. Any other file,
    and a WAV without one, is read whole (the keys already in the cache are unchanged)."""
    c = 0
    with open(path, "rb") as f:
        skip = _peak_chunk(f)
        f.seek(0)
        if skip is not None:
            left = skip[0]
            while left > 0:
                chunk = f.read(min(left, 1 << 20))
                if not chunk:
                    break
                c = zlib.crc32(chunk, c)
                left -= len(chunk)
            f.seek(skip[1])
        for chunk in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return f"{c:08x}"


def cache_dir() -> Path:
    """Where separated voices are kept (one file per recording, by its checksum)."""
    import os
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".cache")
    return Path(base) / "beat-saber-mapper" / "vocals"


WHOLE_WAIT_S = 3.0     # how long a cache file another run holds open is waited for (write_whole)
_TMP_IDS = itertools.count()


def write_whole(path: Path, write) -> bool:
    """Write a file of the cache whole or not at all: write(tmp) makes it beside the old one under a
    name of its own, then it is moved into place, so another run (a second build, a check, the
    preview) never reads it half written and two runs separating the same recording at once cannot
    mix their writes (a voice read while another run was writing it stopped libsndfile in a seek).
    A write that fails leaves the file as it was. False, and the file as it was, when another run
    holds it open longer than WHOLE_WAIT_S (Windows cannot replace a file that is open)."""
    import os
    import time
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}-{next(_TMP_IDS)}.tmp{path.suffix}")
    try:
        write(tmp)
        end = time.monotonic() + WHOLE_WAIT_S
        while True:
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                if time.monotonic() >= end:
                    return False
                time.sleep(0.1)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def cached_stem(src: Path) -> Path | None:
    """The voice already separated from `src` (or from the recording it was converted from:
    alias), without separating anything, whatever model separated it (stem_model). None when there
    is none."""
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


def stem_model(stem: Path | None) -> str | None:
    """The model that separated a cached voice (ROFORMER_NAME, "htdemucs"), from its note in the
    cache; None when the note does not say."""
    if stem is None:
        return None
    try:
        return json.loads(Path(stem).with_suffix(".json").read_text(encoding="utf-8")).get("model")
    except Exception:
        return None


def alias(converted: Path, original: Path) -> bool:
    """Record that `converted` (a song's song.egg) is the same recording as `original`, whose
    voice is separated already, so checking the song later finds that voice. The beat model's beats
    found in `original` are kept for it too, with or without a voice (carry_beats). False when
    `original` has no voice cached."""
    carry_beats(original, converted, 0.0, float("inf"))
    stem = cached_stem(original)
    if stem is None:
        return False
    note = json.dumps({"audio_crc": _crc(Path(converted)), "same_as": stem.stem})
    write_whole(cache_dir() / f"{_crc(Path(converted))}.json", lambda p: p.write_text(note, encoding="utf-8"))
    return True


def carry_beats(old: Path, new: Path, shift_s: float, duration_s: float) -> bool:
    """Keep the beat model's beats found in `old` for `new`, the same recording (converted, or with silence
    added or cut at its start): moved shift_s later, those before its start or past duration_s left out, so
    the checks judge `new` on the beats its levels were built on. Until 1.9.0 they were kept only through a
    separated voice: a song built with the beat model and no separator, or moved by swap_audio.py or
    upgrade_song.py, was checked on the plain tracker's beat (a false "built on a beat half a beat off").
    False when `old` has none."""
    key = _key_of(Path(old))
    p = cache_dir() / f"{key}.beats.npz" if key is not None else None
    if p is None or not p.exists():
        return False
    try:
        with np.load(p) as z:
            bt, db, model = np.asarray(z["beats"], float), np.asarray(z["downbeats"], float), str(z["model"])
    except Exception:
        return False

    def moved(x):
        x = x + shift_s
        return x[(x >= 0.0) & (x <= duration_s)]
    return write_whole(cache_dir() / f"{_crc(Path(new))}.beats.npz",
                       lambda t: np.savez(t, beats=moved(bt), downbeats=moved(db), model=model))


def carry_parts(old: Path, new: Path, shift_s: float, duration_s: float, gain_db: float = 0.0) -> bool:
    """Keep the other parts' sound features kept for `old` (parts()) for `new`, the same recording with
    silence added or cut at its start, or its loudness set: each frame moved shift_s later (earlier when
    < 0), cut or padded with silence to duration_s, the onsets moved with them (those before its start or
    past duration_s left out), the plain loudness made gain_db louder as `new` was (onset strength and held
    tone are each part's own, the pitch is the same). Until 1.9.1 they were left behind: a song moved by
    swap_audio.py or upgrade_song.py was checked without the hits its mix buries, and its next build
    separated them again. False when `old` has none."""
    key = _key_of(Path(old))
    p = cache_dir() / f"{key}.parts.npz" if key is not None else None
    if p is None or not p.exists():
        return False
    try:
        with np.load(p) as z:
            hop = float(z["hop_s"])
            feats = {k: np.asarray(z[k]) for k in z.files if k != "hop_s"}
        new_key = _crc(Path(new))
    except Exception:
        return False
    if not hop > 0:
        return False
    if new_key == key and abs(shift_s) < 1e-9 and not gain_db:
        return True                                         # (the same file: its parts are there)
    k = int(round(shift_s / hop))
    n = 1 + int(duration_s / hop + 1e-6) if np.isfinite(duration_s) else None   # (frames as audio.analyze counts them)
    out = {}
    for name, x in feats.items():
        if name.endswith("_onsets"):
            t = x.astype(np.float64) + shift_s
            out[name] = t[(t >= 0.0) & (t <= duration_s)].astype(x.dtype)
            continue
        fill = np.array(np.nan if name.endswith("_midi") else 0, dtype=x.dtype)
        y = np.concatenate([np.full(k, fill, dtype=x.dtype), x]) if k >= 0 else x[-k:]
        if n is not None:
            y = y[:n] if len(y) >= n else np.concatenate([y, np.full(n - len(y), fill, dtype=x.dtype)])
        if name.endswith("_level") and gain_db:
            y = (y.astype(np.float32) * np.float32(10 ** (gain_db / 20.0))).astype(x.dtype)
        out[name] = y
    return write_whole(cache_dir() / f"{new_key}.parts.npz",
                       lambda t: np.savez_compressed(t, hop_s=np.float32(hop), **out))


def carry_over(old: Path, new: Path, shift_s: float, duration_s: float, gain_db: float = 0.0) -> bool:
    """Keep the voice separated from `old` for `new`, the same recording with silence added or cut
    at its start (swap_audio.py --lead-in), so it is not separated again: the voice moved shift_s
    later (earlier when < 0), cut or padded to duration_s, and made gain_db louder as `new` was (its
    loudness set to the game's). The beat model's beats move with it (carry_beats), and the other
    parts' sound features (carry_parts; until 1.9.1 left behind), with or without a voice. False when
    `old` has no voice cached."""
    carry_beats(old, new, shift_s, duration_s)
    carry_parts(old, new, shift_s, duration_s, gain_db)
    stem = cached_stem(old)
    if stem is None:
        return False
    x, sr = sf.read(str(stem), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = _resample(x, sr, SR)
    k = int(round(shift_s * SR))
    x = np.concatenate([np.zeros(k, dtype=np.float32), x]) if k >= 0 else x[-k:]
    n = int(round(duration_s * SR))
    x = x[:n] if len(x) >= n else np.concatenate([x, np.zeros(n - len(x), dtype=np.float32)])
    if gain_db:
        x = x * np.float32(10 ** (gain_db / 20.0))
    key = _crc(Path(new))
    if not _write_flac(cache_dir() / f"{key}.flac", x):
        return cached_stem(new) is not None                 # (another run has it open: its voice is there)
    note = json.dumps({"audio_crc": key, "model": stem_model(stem), "moved_from": stem.stem, "shift_s": round(shift_s, 6)})
    write_whole(cache_dir() / f"{key}.json", lambda p: p.write_text(note, encoding="utf-8"))
    return True


def _resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    import julius
    import torch
    return julius.resample_frac(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), sr_from, sr_to).numpy()


def _roformer_voice(y: np.ndarray, sr: int) -> np.ndarray:
    """The voice (mono, SR) by the MelBand-RoFormer vocal model (audio-separator). y: (samples, channels)."""
    import contextlib
    import logging
    # (its libraries print notes about GPU libraries on stdout, where the scripts print their reports)
    with contextlib.redirect_stdout(sys.stderr):
        from audio_separator.separator import Separator
        Separator.check_ffmpeg_installed = lambda self: None   # (only its file reading needs ffmpeg: not used here)
        model_dir().mkdir(parents=True, exist_ok=True)
        sep = Separator(model_file_dir=str(model_dir()), log_level=logging.ERROR, output_single_stem="Vocals",
                        use_soundfile=True)
        sep.load_model(model_filename=ROFORMER)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        out = sep.separate_numpy(y, sr)
    voc = next((v for k, v in out.items() if "vocal" in str(k).lower()), None)
    if voc is None:
        voc = next(iter(out.values()))
    voc = np.asarray(voc, dtype=np.float32)
    voc = voc.mean(axis=1) if voc.ndim == 2 else voc
    rate = int(getattr(sep, "sample_rate", SR) or SR)
    del sep
    _free_gpu()
    return _resample(voc, rate, SR)


def _demucs_model(name: str = "htdemucs"):
    """Demucs' model from the local caches, with no network call (Demucs 4.1 asks the
    HuggingFace hub for it on every load); downloaded once only."""
    import os
    from demucs.pretrained import get_model
    try:
        import huggingface_hub.constants as hc
    except Exception:
        hc = None
    old_env, old_c = os.environ.get("HF_HUB_OFFLINE"), getattr(hc, "HF_HUB_OFFLINE", None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    if hc is not None:
        hc.HF_HUB_OFFLINE = True
    try:
        return get_model(name)
    except Exception:
        pass
    finally:
        if old_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old_env
        if hc is not None:
            hc.HF_HUB_OFFLINE = old_c
    return get_model(name)                                  # (not downloaded yet: once)


def _demucs_stems(y: np.ndarray, sr: int) -> dict:
    """{vocals, drums, bass, other}: each mono at SR, by Demucs (htdemucs). y: (samples, channels)."""
    import torch
    from demucs.apply import apply_model
    wav = torch.from_numpy(y.T.copy())
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    model = _demucs_model("htdemucs")
    model.eval()
    if sr != model.samplerate:
        import julius
        wav = julius.resample_frac(wav, sr, model.samplerate)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ref = wav.mean(0)
    mean, std = float(ref.mean()), float(ref.std()) or 1.0
    with torch.no_grad():
        srcs = apply_model(model, ((wav - mean) / std)[None], device=dev, shifts=0, split=True, overlap=0.25, progress=False)[0]
    out = {name: _resample((srcs[i] * std + mean).mean(0).cpu().numpy(), model.samplerate, SR)
           for i, name in enumerate(model.sources)}
    del model, srcs
    _free_gpu()
    return out


def _free_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _write_flac(path: Path, x: np.ndarray) -> bool:
    """A voice into the cache, whole (write_whole: False when another run holds the old one open)."""
    def write(p: Path) -> None:
        with sf.SoundFile(str(p), "w", samplerate=SR, channels=1, format="FLAC") as f:
            for i in range(0, len(x), 65536):              # (in blocks: libsndfile and a whole song at once)
                f.write(x[i:i + 65536])
    return write_whole(path, write)


def _key_of(src: Path) -> str | None:
    """The cache key of the recording `src` is (its own, or the one it was converted from: alias)."""
    try:
        key = _crc(Path(src))
    except OSError:
        return None
    meta = cache_dir() / f"{key}.json"
    if meta.exists():
        try:
            return json.loads(meta.read_text(encoding="utf-8")).get("same_as") or key
        except Exception:
            pass
    return key


def stem_path(src: Path, folder: Path | None = None) -> Path | None:
    """The voice separated from `src`, kept in cache_dir() and reused while the recording is the
    same. A voice separated earlier by an older model (Demucs, or a note that names no model) is
    separated again by RoFormer once that is installed (the recording's note then points to the new
    voice; if RoFormer fails, the earlier voice is kept). None when no separator is installed and no
    voice was separated. Separating also keeps the other parts' sound features (parts()) when Demucs
    is installed and they are not kept yet."""
    src = Path(src)
    key = _crc(src)
    cache = cache_dir()
    out, meta = cache / f"{key}.flac", cache / f"{key}.json"
    have = cached_stem(src)                                 # (its own, or the recording it was converted from)
    if have is not None and (stem_model(have) == ROFORMER_NAME or not roformer_available()):
        return have
    if not available():
        return have
    kept_parts = cache / f"{_key_of(src)}.parts.npz"       # (read before a converted file's note is replaced)
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    voc, model, stems = None, None, None
    if roformer_available():
        try:
            voc, model = _roformer_voice(y, sr), ROFORMER_NAME
        except Exception as e:                              # (a missing model download, an old version...)
            print(f"RoFormer voice separation failed ({e}); "
                  + ("keeping the voice separated earlier" if have is not None else "using Demucs"), file=sys.stderr)
            if have is not None:
                return have
    if demucs_available() and (voc is None or not kept_parts.exists()):
        try:
            stems = _demucs_stems(y, sr)
        except Exception as e:
            print(f"Demucs separation failed: {e}", file=sys.stderr)
        if voc is None and stems is not None:
            voc, model = stems["vocals"], "htdemucs"
    if voc is None:
        return have
    if not _write_flac(out, voc):                           # (another run holds the voice there open: that one)
        print(f"the voice of {src.name} is open in another run: using the one separated there", file=sys.stderr)
        return out if out.exists() else have
    note = json.dumps({"audio_crc": key, "model": model})
    write_whole(meta, lambda p: p.write_text(note, encoding="utf-8"))
    if stems is not None:
        _save_parts(key, stems)
    elif kept_parts.exists() and kept_parts.name != f"{key}.parts.npz":
        write_whole(cache / f"{key}.parts.npz", lambda p: shutil.copy2(kept_parts, p))   # (the same recording: its parts as kept)
    return out


def _frame_rms(x: np.ndarray, hop: int, n: int) -> np.ndarray:
    """Plain loudness per frame (not normalised: the parts are compared with each other)."""
    x = np.pad(np.asarray(x, dtype=np.float32), (0, max(0, n * hop - len(x))))[:n * hop]
    return np.sqrt((x.reshape(n, hop) ** 2).mean(axis=1) + 1e-12).astype(np.float32)


def _pitch_track(x: np.ndarray, n: int) -> np.ndarray:
    """A part's pitch (MIDI) per frame where it plays one clear tone loud enough, NaN elsewhere."""
    x = np.asarray(x, dtype=np.float32)
    f0_, ap_ = _yin(x, SR, A.HOP, fmin=LEAD_FMIN, fmax=LEAD_FMAX)
    f0, ap = np.zeros(n, dtype=np.float32), np.ones(n, dtype=np.float32)
    f0[:min(n, len(f0_))], ap[:min(n, len(ap_))] = f0_[:n], ap_[:n]
    rms = _frame_rms(x, A.HOP, n)
    clear = (ap < LEAD_YIN) & (rms >= VOICED_LOUD * (float(np.percentile(rms, 95)) or 1.0)) & (f0 > 0)
    return np.where(clear, 69 + 12 * np.log2(np.maximum(f0, 1.0) / 440.0), np.nan).astype(np.float16)


def _save_parts(key: str, stems: dict) -> Path:
    """Each part's sound features (audio.analyze of the part alone: onset strength, onsets, held
    tone; and its plain loudness; the pitch of the parts a lead instrument plays in), small enough
    to keep for every song."""
    feats = {}
    for name in PARTS + ("vocals",):
        x = stems.get(name)
        if x is None:
            continue
        au = A.analyze_array(x, SR)
        n = len(au.rms)
        feats[f"{name}_flux"] = au.flux.astype(np.float16)
        feats[f"{name}_tonal"] = au.tonal.astype(np.float16)
        feats[f"{name}_level"] = _frame_rms(x, A.HOP, n)
        feats[f"{name}_onsets"] = au.onsets.astype(np.float32)
        if name in PITCHED:
            mono = x.mean(axis=1) if x.ndim == 2 else x
            feats[f"{name}_midi"] = _pitch_track(mono, n)
    p = cache_dir() / f"{key}.parts.npz"
    write_whole(p, lambda t: np.savez_compressed(t, hop_s=np.float32(A.HOP / SR), **feats))
    return p


class Part:
    """One separated part of the song (its drums, bass, other instruments, or Demucs' voice):
    onset strength (flux, 0..1 of its own loudest), held tone (tonal), plain loudness (level,
    comparable between the parts) per frame, and its onset times."""

    def __init__(self, name: str, hop_s: float, flux, tonal, level, onsets, midi=None):
        self.name, self.hop_s = name, float(hop_s)
        self.flux = np.asarray(flux, dtype=np.float32)
        self.tonal = np.asarray(tonal, dtype=np.float32)
        self.level = np.asarray(level, dtype=np.float32)
        self.onsets = np.asarray(onsets, dtype=np.float32)
        self.midi = None if midi is None else np.asarray(midi, dtype=np.float32)   # (one clear tone's pitch, NaN elsewhere)

    def frame(self, t: float) -> int:
        return int(np.clip(round(t / self.hop_s), 0, len(self.flux) - 1))

    def strength(self, t: float, win: float = 0.035) -> float:
        return float(self.flux[self.frame(t - win):self.frame(t + win) + 1].max())

    def loud(self, t0: float, t1: float) -> float:
        return float(self.level[self.frame(t0):max(self.frame(t1), self.frame(t0) + 1)].mean())


def cached_parts(src: Path) -> dict | None:
    """parts() of the recording `src` when they were separated already, without separating anything
    (None when they were not): for the checks, which separate nothing."""
    key = _key_of(src)
    if key is None or not (cache_dir() / f"{key}.parts.npz").exists():
        return None
    return parts(src)


def parts_file(src: Path) -> Path | None:
    """Where the parts of `src` are kept, when they are (cached_parts)."""
    key = _key_of(src)
    p = cache_dir() / f"{key}.parts.npz" if key is not None else None
    return p if p is not None and p.exists() else None


def parts(src: Path, pitch: bool = False) -> dict | None:
    """{"drums", "bass", "other" (and "vocals", Demucs' voice): Part} of the recording `src`
    (or the one it was converted from), separated by Demucs and kept as sound features in
    cache_dir(). None when Demucs is not installed and they were never separated. pitch: the
    parts kept before their pitch was (lead.py) are separated again for it, when Demucs is installed."""
    key = _key_of(src)
    if key is None:
        return None
    p = cache_dir() / f"{key}.parts.npz"
    stale = False
    if p.exists() and pitch and demucs_available():
        try:
            with np.load(p) as z_:
                stale = "other_midi" not in z_.files
        except Exception:
            stale = True
    if not p.exists() or stale:
        if not demucs_available():
            return None
        try:
            y, sr = sf.read(str(src), dtype="float32", always_2d=True)
            cache_dir().mkdir(parents=True, exist_ok=True)
            p = _save_parts(key, _demucs_stems(y, sr))
        except Exception as e:
            print(f"part separation skipped: {e}", file=sys.stderr)
            if not p.exists():
                return None                                 # (else the parts kept before, without their pitch)
    try:
        z = np.load(p)
        hop = float(z["hop_s"])
        return {name: Part(name, hop, z[f"{name}_flux"], z[f"{name}_tonal"], z[f"{name}_level"], z[f"{name}_onsets"],
                           z[f"{name}_midi"] if f"{name}_midi" in z.files else None)
                for name in PARTS + ("vocals",) if f"{name}_flux" in z}
    except Exception as e:
        print(f"part features unreadable ({e})", file=sys.stderr)
        return None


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


def _fit(x: np.ndarray, n: int, fill: float) -> np.ndarray:
    """x cut or padded with `fill` to n values."""
    x = np.asarray(x)
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.full(n - len(x), fill, dtype=x.dtype)])


class Voice:
    """What the singer does (times in seconds)."""

    def __init__(self, path: Path):
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        self.a = A.analyze(path)                      # onsets, loudness, flux of the voice alone
        f0, ap = _yin(y, sr, HOP)
        nf = len(self.a.rms)
        # (to the analysis' frames: frames past the pitch track's end unvoiced, as _pitch_track pads; until
        # 1.9.1 np.resize filled them with the track's start over again)
        f0, ap = _fit(f0, nf, 0.0), _fit(ap, nf, 1.0)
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
        # voice with its raspy stretches too (a shouted "Go!", a rough "ka-lin-door" held out)
        rough_voiced, rough_midi = self.voiced, self.midi
        self.voiced, self.midi = clear, np.where(clear, midi, np.nan)
        self.notes = self._notes()
        self.runs = self._runs()
        self.voiced, self.midi = rough_voiced, rough_midi
        rough = self._notes()
        self.rough = rough                            # (where the voice sings at all, rasp included)
        self.holds = self._holds(rough, self._runs(rough))
        self.voiced, self.midi = clear, np.where(clear, midi, np.nan)

    @classmethod
    def from_track(cls, midi, level, onsets, hop_s: float) -> "Voice":
        """Another part's line by the voice's rules (a lead instrument: lead.py): its notes, runs and
        held notes from its pitch (MIDI per frame, NaN where it plays no clear tone) and loudness."""
        from types import SimpleNamespace
        v = cls.__new__(cls)
        rms = np.asarray(level, dtype=np.float64)
        v.hop_s = float(hop_s)
        v.a = SimpleNamespace(rms=rms, onsets=np.asarray(onsets, dtype=np.float64), hop_s=v.hop_s,
                              frame=lambda t: int(np.clip(round(t / v.hop_s), 0, len(rms) - 1)))
        v.midi = np.asarray(midi, dtype=np.float64)
        v.voiced = np.isfinite(v.midi)
        v.notes = v._notes()
        v.runs = v._runs()
        v.rough = v.notes
        v.holds = v._holds(v.notes, v.runs)
        return v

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
        split by its loudness dips into notes sung on, each after another, on one pitch; those not
        in a run ("u-u-u") are one held note again."""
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
        """A held note ends where the voice attacks a new syllable ("ve-lo sa mi": a line sung on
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
        """One syllable sung again and again quickly ("ku-u-u-u"): notes on one pitch, each sung on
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

    def top_pitch(self, lines) -> float | None:
        """The singer's highest pitch (MIDI): the voice stem above it is an instrument the separator
        left in (a flute's or a synth lead's run between the lines), not the singer. From the
        clearly sung frames inside the sung lines [(t0, t1)]: their SINGER_TOP_P percentile, at
        least SINGER_TOP_ABOVE semitones over their median, and SINGER_TOP_SLACK more. None with
        less than SINGER_TOP_MIN_S of them."""
        got = [self.midi[int(t0 / self.hop_s):int(max(t1, t0 + 0.5) / self.hop_s)] for t0, t1 in lines]
        ps = np.concatenate(got) if got else np.zeros(0)
        ps = ps[np.isfinite(ps)]
        if len(ps) * self.hop_s < SINGER_TOP_MIN_S:
            return None
        med, top = np.percentile(ps, [50, SINGER_TOP_P])
        return float(max(top, med + SINGER_TOP_ABOVE) + SINGER_TOP_SLACK)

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


def mmss(t: float) -> str:
    """m:ss.xx, rounded first (until 1.9.1 59.996 s read 0:60.00)."""
    t = round(t, 2)
    return f"{int(t // 60)}:{t % 60:05.2f}"


def main(argv: list[str] | None = None) -> int:
    """python vocals.py "<song folder or audio file>": the voice separated (once: it is kept) and what it does,
    each sung note (start-end, pitch), the held notes split at the voice's own attacks as the build and the
    audit split them (Voice.split_holds, at the song's onsets), and the runs. Until 1.9.1 the notes were only
    counted, and the holds listed unsplit, not the ones the levels follow."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv in (["-h"], ["--help"]) else 2
    import bsmap
    arg = Path(argv[0])
    if arg.is_dir():
        song = bsmap.load_song(arg)
        src, folder = arg / song.song_file, arg
    else:
        src, folder = arg, None
    v = voice(src, folder)
    if v is None:
        sys.exit("No voice separator is installed (pip install audio-separator, or demucs): no separated voice.")
    v.split_holds(A.analyze(src).onsets)
    print(f"{len(v.notes)} sung notes, {len(v.holds)} holds, {len(v.runs)} runs")
    for n in v.notes:
        print(f"note {mmss(n['t'])}-{mmss(n['end'])} pitch {n['pitch']:.1f}")
    for h in v.holds:
        print(f"hold {mmss(h['t'])}-{mmss(h['end'])} pitch {h['pitch']:.1f} glide {h['glide']:.1f}")
    for r in v.runs:
        print(f"run  {mmss(r[0]['t'])}-{mmss(r[-1]['t'])} {len(r)} notes, pitch {r[0]['pitch']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
