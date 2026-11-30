"""When each lyric word is sung: the song's timed lyrics aligned to its separated voice.

Optional: needs PyTorch with torchaudio (as for vocals.py) and downloads Meta's MMS forced-
alignment model once (about 1.2 GB). Without them word_times() returns None and the generator
places the hook by its sound alone.

    python align.py "<song folder>"        # print every lyric word with the time it is sung

Timed lyrics give each line's start, often half a second or more off; the aligner finds each
word inside its line from the voice itself. Lyrics in other scripts are romanized first (the
aligner reads a-z): Persian/Arabic, Cyrillic and Greek letters have a simple letter map here.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np
import soundfile as sf


PAD_S = 1.0          # a line is searched this far before its time tag and past the next one
MIN_LINE_SCORE = 0.25  # a line the aligner fits worse than this (not sung as written there) is left out
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")

# a simple romanization (sounds the aligner can match, not a spelling)
ROMAN = {
    # Persian / Arabic
    "ا": "a", "آ": "a", "أ": "a", "إ": "e", "ب": "b", "پ": "p", "ت": "t", "ث": "s", "ج": "j", "چ": "ch",
    "ح": "h", "خ": "kh", "د": "d", "ذ": "z", "ر": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "gh", "ک": "k", "ك": "k", "گ": "g",
    "ل": "l", "م": "m", "ن": "n", "و": "o", "ه": "e", "ة": "e", "ی": "i", "ي": "i", "ى": "a", "ئ": "i", "ؤ": "o",
    # Cyrillic
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch", "ы": "y", "э": "e",
    "ю": "yu", "я": "ya", "ь": "", "ъ": "", "і": "i", "ї": "yi", "є": "ye",
    # Greek
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i", "θ": "th", "ι": "i", "κ": "k",
    "λ": "l", "μ": "m", "ν": "n", "ξ": "x", "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t",
    "υ": "i", "φ": "f", "χ": "ch", "ψ": "ps", "ω": "o",
}
ACCENTS = str.maketrans("àáâãäåèéêëìíîïòóôõöùúûüýÿñçß", "aaaaaaeeeeiiiiooooouuuuyyncs")


def available() -> bool:
    try:
        import torch  # noqa: F401
        import torchaudio  # noqa: F401
        from torchaudio.pipelines import MMS_FA  # noqa: F401
        return True
    except Exception:
        return False


def romanize(word: str) -> str:
    w = word.lower().translate(ACCENTS)
    out = "".join(ROMAN.get(ch, ch) for ch in w)
    out = re.sub(r"[^a-z']", "", out)
    if out and len(out) > 1 and out[-1] == "e" and word[-1] == "ه" and out[-2] in "aeiou":
        out = out[:-1]                                      # a silent final he
    return out


def _cache_file(voice_path: Path, lyrics: list) -> Path:
    import vocals
    h = hashlib.sha1(json.dumps([str(Path(voice_path).name), lyrics], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return vocals.cache_dir() / f"words-{h}.json"


def word_times(voice_path: Path, lyrics: list) -> list[dict] | None:
    """[{"t": start s, "end": end s, "word": the lyric word, "line": line index, "k": word index in
    the line, "score": 0..1}] for every word of the timed lyrics, from the separated voice (lines
    the aligner cannot fit, MIN_LINE_SCORE, are left out; a word's own score says how sure it is).
    None when the aligner is not available."""
    if not lyrics or not available():
        return None
    cache = _cache_file(voice_path, lyrics)
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    import torch
    import torchaudio
    from torchaudio.pipelines import MMS_FA as bundle
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    y, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(y.mean(axis=1).copy())[None]
    wav = torchaudio.functional.resample(wav, sr, bundle.sample_rate)
    sr = bundle.sample_rate
    model = bundle.get_model(with_star=False).to(dev).eval()
    tokenizer, aligner = bundle.get_tokenizer(), bundle.get_aligner()
    # line by line, in order: each line is searched from where the line before it started its
    # last word (so it cannot take its neighbour's words) to a little past the next time tag
    # (time tags are often early or late)
    out = []
    cursor = 0.0
    for i, (t0, text, t1) in enumerate(lyrics):
        items = [(k, w, romanize(w)) for k, w in enumerate(WORD.findall(text))]
        items = [x for x in items if x[2]]
        if not items:
            continue
        nxt = lyrics[i + 1][0] if i + 1 < len(lyrics) else t1
        a0 = max(cursor, t0 - PAD_S)
        a1 = min(wav.shape[1] / sr, max(nxt, t0 + 0.5) + PAD_S)
        seg = wav[:, int(a0 * sr):int(a1 * sr)]
        if seg.shape[1] < sr * 0.3:
            continue
        with torch.inference_mode():
            emission, _ = model(seg.to(dev))
        try:
            spans = aligner(emission[0], tokenizer([r for *_, r in items]))
        except Exception:
            continue
        ratio = seg.shape[1] / emission.shape[1] / sr
        line = []
        for (k, w, _), sp in zip(items, spans):
            if sp:
                line.append({"t": round(a0 + sp[0].start * ratio, 3), "end": round(a0 + sp[-1].end * ratio, 3), "word": w,
                             "line": i, "k": k, "score": round(float(np.mean([x.score for x in sp])), 3)})
        if line and float(np.mean([x["score"] for x in line])) >= MIN_LINE_SCORE:
            out += line
            cursor = line[-1]["t"] + 0.05
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    import bsmap
    import create_song
    import vocals
    folder = Path(sys.argv[1])
    song = bsmap.load_song(folder)
    lyr = create_song.song_lyrics(folder)
    vp = vocals.stem_path(folder / song.song_file)
    if lyr is None or vp is None:
        sys.exit("needs the song's timed lyrics (.bsmapper/lyrics.lrc) and Demucs for its voice")
    ws = word_times(vp, lyr)
    if ws is None:
        sys.exit("the aligner is not available (needs torchaudio)")
    for w in ws:
        print(f"{int(w['t'] // 60)}:{w['t'] % 60:05.2f}  line {w['line']:2d}  {w['word']}  ({w['score']:.2f})")
