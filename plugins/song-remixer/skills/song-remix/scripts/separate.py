"""Split the original into the parts a remix is built from.

    python separate.py "<project>" [--shifts N] [--cpu] [--force]
    python separate.py "<project>" --stems-from "<folder>"     (parts separated elsewhere)

Writes work/stems/ (44.1 kHz stereo float WAVs) that add up to the original sample for sample:
    vocals        the voice: MelBand-RoFormer (audio-separator) when installed, else Demucs
    instrumental  the original minus the voice
    drums, bass   Demucs (htdemucs)
    band          the instrumental minus Demucs' drums and bass: everything else (keys, guitars, pads)
and work/stems/stems.json (which models made them).

Both separators are optional installs (PyTorch): `pip install demucs` and `pip install
"audio-separator[gpu]"` (or [cpu]). Demucs is needed for drums and bass; RoFormer gives a much cleaner
voice. Their models are downloaded once (Demucs ~80 MB, RoFormer ~0.9 GB) into their caches; the
RoFormer model goes to %LOCALAPPDATA%/song-remixer/models (~/.cache/song-remixer/models), or is used
from the Beat Saber mapper plugin's model folder when it is already there. With an NVIDIA GPU this
takes well under a minute; on the CPU several minutes.

--stems-from takes vocals.wav, drums.wav and bass.wav (any rate, any length close to the song's)
from a folder, e.g. made by another separator, and derives the rest the same way.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402

ROFORMER = "vocals_mel_band_roformer.ckpt"


def have(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def cache_base() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".cache")
    return Path(base)


def model_dir() -> Path:
    shared = cache_base() / "beat-saber-mapper" / "models"
    if (shared / ROFORMER).exists():
        return shared
    return cache_base() / C.PLUGIN / "models"


def free_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def roformer_voice(y: np.ndarray) -> np.ndarray:
    """The voice (stereo, SR) by MelBand-RoFormer, at its true level. audio-separator scales each output
    it writes down to a 0.9 peak (normalization), the voice and the instrumental each by its own factor,
    so: the song goes in at a 0.5 peak (its outputs stay under 0.9), and the two outputs' scales are
    then solved exactly from song = a * voice + b * instrumental (the model's instrumental is the song
    minus its voice)."""
    s = min(1.0, 0.5 / (float(np.abs(y).max()) + 1e-12))
    with contextlib.redirect_stdout(sys.stderr):           # (its libraries print GPU notes on stdout)
        from audio_separator.separator import Separator
        Separator.check_ffmpeg_installed = lambda self: None  # (only its file reading needs ffmpeg)
        model_dir().mkdir(parents=True, exist_ok=True)
        sep = Separator(model_file_dir=str(model_dir()), log_level=logging.ERROR, use_soundfile=True)
        sep.load_model(model_filename=ROFORMER)
        out = sep.separate_numpy((y * s).astype(np.float32), C.SR)
    rate = int(getattr(sep, "sample_rate", C.SR) or C.SR)
    del sep
    free_gpu()

    def stereo(v):
        v = np.asarray(v, dtype=np.float64)
        if v.ndim == 1:
            v = C.st(v)
        if v.shape[0] == 2 and v.shape[1] != 2:
            v = v.T
        if rate != C.SR:
            import scipy.signal as ss
            v = ss.resample_poly(v, C.SR, rate, axis=0)
        return fit_len(v, len(y)).astype(np.float64)
    voc = next((v for k, v in out.items() if "vocal" in str(k).lower() and "instrument" not in str(k).lower()), None)
    ins = next((v for k, v in out.items() if "instrument" in str(k).lower() or "other" in str(k).lower()), None)
    if voc is None:
        raise RuntimeError(f"no voice among the outputs {list(out)}")
    V = stereo(voc)
    if ins is not None:
        I_ = stereo(ins)
        X = np.stack([V.ravel(), I_.ravel()], 1)
        (av, ai), *_ = np.linalg.lstsq(X, y.astype(np.float64).ravel(), rcond=None)
        res = C.rms_db(y - av * V - ai * I_) - C.rms_db(y)
        if res < -50 and av > 0:
            print(f"  voice level restored exactly (x{av:.4f}; the outputs sum to the song within {res:.0f} dB)")
            return (av * V).astype(np.float32)
        print(f"  (the model's two outputs do not sum to the song: {res:.0f} dB; using the input scale)")
    if np.abs(V).max() >= 0.899:
        print("  WARNING: the voice model normalized its output: the voice's level may be off")
    return (V / s).astype(np.float32)


def demucs_model(name: str = "htdemucs"):
    """Demucs' model from the local caches with no network call (Demucs asks the HuggingFace hub on
    every load otherwise); downloaded once."""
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
    return get_model(name)


def demucs_stems(y: np.ndarray, shifts: int, cpu: bool) -> tuple[dict, str]:
    """{vocals, drums, bass, other}, each stereo at SR, and the device used."""
    import torch
    from demucs.apply import apply_model
    model = demucs_model("htdemucs")
    model.eval()
    wav = torch.from_numpy(np.ascontiguousarray(y.T))
    if model.samplerate != C.SR:
        raise SystemExit(f"htdemucs runs at {model.samplerate} Hz, expected {C.SR}")
    dev = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
    ref = wav.mean(0)
    mean, std = float(ref.mean()), float(ref.std()) or 1.0
    with torch.no_grad():
        srcs = apply_model(model, ((wav - mean) / std)[None], device=dev, shifts=shifts, split=True, overlap=0.25,
                           progress=False)[0]
    srcs = srcs * std + mean
    out = {name: srcs[i].cpu().numpy().T.astype(np.float32) for i, name in enumerate(model.sources)}
    del model, srcs
    free_gpu()
    return out, dev


def fit_len(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = C.st(x)
    return x[:n] if len(x) >= n else np.concatenate([x, np.zeros((n - len(x), x.shape[1]), np.float32)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--stems-from", help="a folder with vocals.wav, drums.wav and bass.wav made elsewhere")
    ap.add_argument("--shifts", type=int, default=1, help="Demucs' random shifts (more: a little cleaner, slower)")
    ap.add_argument("--cpu", action="store_true", help="run Demucs on the CPU even with a GPU")
    ap.add_argument("--force", action="store_true", help="separate again although the parts exist")
    a = ap.parse_args(argv)

    P = C.Project(a.project)
    P.need(P.source_wav, "prepare.py")
    names = ("vocals", "instrumental", "drums", "bass", "band")
    if all(P.stem(n) for n in names) and not a.force and not a.stems_from:
        print("the parts are there already (work/stems): pass --force to separate again")
        return
    y = C.load_audio(P.source_wav)
    n = len(y)
    info = {}
    t_start = time.time()
    if a.stems_from:
        d = Path(a.stems_from)
        parts = {}
        for name in ("vocals", "drums", "bass"):
            f = next((p for p in d.glob(f"{name}.*") if p.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg")), None)
            if f is None:
                sys.exit(f"{d} has no {name}.wav")
            parts[name] = fit_len(C.load_audio(f), n)
        voc = parts["vocals"]
        info = dict(vocals=f"from {d.name}", drums=f"from {d.name}", bass=f"from {d.name}")
    else:
        has_rof, has_dem = have("audio_separator") and have("torch"), have("demucs") and have("torch")
        if not has_dem:
            sys.exit("Demucs is not installed (it gives the drums and bass parts): ask the user before installing it "
                     "(`pip install demucs`, PyTorch included). `python -m pip show demucs torch` checks; the scripts "
                     "find packages in the user's own folder themselves, also under `python -I`.")
        print("separating with Demucs (drums, bass) ...", flush=True)
        dem, dev = demucs_stems(y, a.shifts, a.cpu)
        info.update(drums=f"htdemucs ({dev}, shifts {a.shifts})", bass=f"htdemucs ({dev}, shifts {a.shifts})")
        voc = None
        if has_rof:
            print("separating the voice with MelBand-RoFormer ...", flush=True)
            try:
                voc = fit_len(roformer_voice(y), n)
                info["vocals"] = "mel_band_roformer"
            except Exception as e:  # noqa: BLE001
                print(f"  RoFormer failed ({type(e).__name__}: {e}); using Demucs' voice", flush=True)
        if voc is None:
            voc = fit_len(dem["vocals"], n)
            info["vocals"] = f"htdemucs ({dev})"
            if not has_rof:
                print("  (audio-separator is not installed: the voice is Demucs', less clean. MelBand-RoFormer, "
                      "`pip install \"audio-separator[gpu]\"`, gives a much cleaner voice: ask the user first)")
        parts = dict(vocals=voc, drums=fit_len(dem["drums"], n), bass=fit_len(dem["bass"], n))

    inst = y - parts["vocals"]
    band = inst - parts["drums"] - parts["bass"]
    out = dict(vocals=parts["vocals"], instrumental=inst, drums=parts["drums"], bass=parts["bass"], band=band)
    P.stems.mkdir(parents=True, exist_ok=True)
    for name, x in out.items():
        C.write_audio(P.stems / f"{name}.wav", x)
    info["instrumental"] = "original - vocals"
    info["band"] = "instrumental - drums - bass"
    info["seconds"] = round(time.time() - t_start, 1)
    C.write_json(P.stems / "stems.json", info)
    full = C.lufs(y)
    print(f"parts written to {P.stems} in {info['seconds']} s")
    for name, x in out.items():
        print(f"  {name:<13} {C.lufs(x) - full:+6.1f} LU against the whole song   ({info.get(name, '')})")


if __name__ == "__main__":
    main()
