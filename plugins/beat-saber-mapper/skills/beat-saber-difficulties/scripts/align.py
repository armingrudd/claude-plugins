"""When each lyric word is sung: the song's timed lyrics aligned to its separated voice.

Optional: needs PyTorch with torchaudio (as for vocals.py) and downloads Meta's MMS forced-
alignment model once (about 1.2 GB). Without them word_times() returns None and the generator
places the hook by its sound alone.

    python align.py "<song folder>"        # print every lyric word with the time it is sung
    python align.py "<song folder or audio file>" --lyrics <file.lrc> [<file.lrc> ...] [--shift S | --find-shift] [--summary] [--save out.lrc]
        # other timed lyrics files (search results to compare): for each, how many of its words the
        # aligner is sure of and notes on badly timed lines (crammed or squeezed times), and with
        # several, which one has the most sure words; --find-shift first looks for the constant
        # shift that lines its lines up with the voice (a version a few seconds longer): the aligner
        # tries the few shifts the voice's loudness scores best (where the voice never stops, rap or
        # a singer who sings on through the bars, the loudness alone often points a bar or two off),
        # moves the surest a little while it gets surer, and keeps it only when it is clearly surer
        # of the words with it; --save writes the file
        # (the best of several) with the shift kept applied. Lyrics given with --lyrics are timed to
        # the recording the song was made from (as lrclib times them): on a song folder they are
        # moved by its audio prep (create_song's lead-in, swap_audio.py --lead-in) as its own
        # lyrics were. A file given with --lyrics that has no time tags (plain lyrics) is timed from the
        # voice first (time_plain); with --save its timed lines are written.

Timed lyrics give each line's start, often half a second or more off; the aligner finds each
word inside its line from the voice itself. Plain lyrics (lines with no times) are timed from the
voice as a whole first (time_plain): the aligner hears the whole voice in 5 s pieces and places every
line in order, a token for any sound taking up what the text leaves out between lines; a line it fits
badly, that the voice hardly sings over or that is crammed is left out. Lyrics in other scripts are romanized first (the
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
SURE = 0.45          # a word aligned this surely counts as sure (as the build report counts them)
SHIFT_SPAN_S = 8.0   # find_shift looks this far either way
SHIFT_PEAKS = 3      # the aligner tries this many of the shifts the voice's loudness scores best ...
SHIFT_TIE = 0.1      # ... that score this close to the best (of 0..2) ...
SHIFT_SEP_S = 1.0    # ... and lie this far apart (a bar or two: where the voice never pauses, they repeat with the bars)
SHIFT_STEP_S = 0.3   # the surest of them is moved this far either way ...
SHIFT_STEPS = 3      # ... up to this many times, while the aligner gets surer of the words
SHIFT_GAIN = 1.1     # ... and that shift is kept when the aligner is sure of this many times the words with it ...
SHIFT_MORE = 5       # ... and this many more
GRID_STEP_S = 0.5    # where none of those shifts is kept and the aligner is sure of under GRID_BELOW of the words as
GRID_BELOW = 0.35    # they are, it tries every GRID_STEP_S within SHIFT_SPAN_S too (where the voice never pauses the
#                      loudness can miss the right shift altogether), the surest moved as above
MIN_LINE_SCORE = 0.25  # a line the aligner fits worse than this (not sung as written there) is left out
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
# plain lyrics (no times: time_plain)
FRAME_S = 0.02          # the aligner's frame (320 samples at 16 kHz)
PLAIN_CHUNK_S = 5.0     # the whole voice is heard in pieces this long (heard as one, a 30 s piece of a loud chorus
#                        drowns a quiet line in it: the verse lands in the intro) ...
PLAIN_CONTEXT_S = 1.0   # ... each with this much more on either side, heard and left out again
PLAIN_MIN_FIT = 0.1     # a line the aligner fits worse than this is left out (of 583 lines of 12 songs with timed lyrics,
#                        timed again with their times taken out, 93.5% of those kept start where their time tags do) ...
PLAIN_MIN_VOICED = 0.3  # ... and one the voice sings over less than this share of (placed over the intro: no singing) ...
PLAIN_SYLLABLE_S = 0.08  # ... and one timed faster than a syllable in this long (crammed in where it is not sung)
PLAIN_PAUSE_S = 2.0     # the voice quiet this long before the next line: the line ends where it stops (a pause tag)
PLAIN_QUIET_S = 0.3     # ... where it stays quiet at least this long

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
    # Kurdish (Sorani) and Urdu letters of the same script
    "ە": "e", "ێ": "e", "ۆ": "o", "ڕ": "r", "ڵ": "l", "ڤ": "v", "ھ": "h", "ہ": "h", "ۀ": "e", "ے": "e",
    "ں": "n", "ٹ": "t", "ڈ": "d", "ڑ": "r", "ۇ": "u", "ۈ": "u", "ۋ": "v",
    # Greek
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i", "θ": "th", "ι": "i", "κ": "k",
    "λ": "l", "μ": "m", "ν": "n", "ξ": "x", "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t",
    "υ": "i", "φ": "f", "χ": "ch", "ψ": "ps", "ω": "o",
}
ACCENTS = str.maketrans("àáâãäåèéêëìíîïòóôõöùúûüýÿñçß", "aaaaaaeeeeiiiiooooouuuuyyncs")
# (in the caches' keys: word times found with another letter table are found again)
ROMAN_TAG = hashlib.sha1(json.dumps(sorted(ROMAN.items()), ensure_ascii=False).encode("utf-8")).hexdigest()[:8]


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
    """Where the word times of this voice and these lyrics are kept. The key holds the voice file's
    own checksum: a voice separated again (by another model) keeps its file name, and its words are
    aligned again."""
    import vocals
    p = Path(voice_path)
    try:
        crc = vocals._crc(p)
    except OSError:
        crc = ""
    h = hashlib.sha1(json.dumps([p.name, crc, lyrics, ROMAN_TAG], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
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


def syllables(r: str) -> int:
    """Syllables of a romanized word: its vowel groups (at least one)."""
    return max(1, len(re.findall(r"[aeiouy]+", r)))


def voiced_frames(voice_path: Path, hop_s: float = 0.01) -> tuple[np.ndarray, float]:
    """Where the separated voice sings, every hop_s: (sings?, hop_s), by its loudness (as find_shift
    hears it: within 6 dB of its median loudness where it sounds at all)."""
    y, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    v = y.mean(axis=1)
    hop = max(1, int(sr * hop_s))
    n = len(v) // hop
    if n < 1:
        return np.zeros(0, dtype=bool), hop_s
    db = 20 * np.log10(np.sqrt((v[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-6)
    return (db > (np.median(db[db > -80]) - 6) if (db > -80).any() else np.zeros(n, dtype=bool)), hop_s


def plain_timed(lines: list[str], words: list[dict], sings: np.ndarray | None = None, hop_s: float = 0.01) -> dict:
    """The lines of plain lyrics as the whole-song pass placed their words (time_plain), checked:
    {"lines": [(start s, line, end s)], "pauses": [s], "left_out": [(line, why)], "words": words kept}.
    words: [{"t", "end", "word", "r" (romanized), "line", "k", "score"}] in order. A line is left out
    where the aligner fits it worse than PLAIN_MIN_FIT, the voice (sings: voiced_frames) sings over less
    than PLAIN_MIN_VOICED of it, or it is crammed into less than PLAIN_SYLLABLE_S a syllable (it is not
    sung there as written: another version's verse, a line the singer leaves out, one the backing
    singers sing); one that starts before the line kept before it ends, too. A line ends where the next
    one starts, or, where the voice goes quiet for PLAIN_PAUSE_S or more before it, where it stops
    after the line's last word (a pause tag)."""
    by_line: dict[int, list[dict]] = {}
    for w in words:
        by_line.setdefault(w["line"], []).append(w)
    kept, left = [], []
    for i, text in enumerate(lines):
        ws = by_line.get(i)
        if not ws:
            if WORD.search(text):
                left.append((text, "no word the aligner can read"))
            continue
        score = float(np.mean([w["score"] for w in ws]))
        t0, t1 = ws[0]["t"], ws[-1]["end"]
        syl = sum(syllables(w.get("r") or romanize(w["word"])) for w in ws)
        voiced = (float(np.mean(sings[int(t0 / hop_s):max(int(t1 / hop_s), int(t0 / hop_s) + 1)]))
                  if sings is not None and len(sings) else 1.0)
        if score < PLAIN_MIN_FIT:
            left.append((text, f"the voice does not sing it there as written (fit {score:.2f})"))
        elif voiced < PLAIN_MIN_VOICED:
            left.append((text, f"placed where the voice hardly sings ({voiced:.0%} of it)"))
        elif t1 - t0 < syl * PLAIN_SYLLABLE_S:
            left.append((text, f"crammed into {t1 - t0:.2f} s for {syl} syllables (not sung there)"))
        elif kept and t0 < kept[-1]["end"] - 0.05:
            left.append((text, "overlaps the line before it"))
        else:
            kept.append({"t": t0, "end": t1, "text": text, "words": ws})
    out, pauses = [], []
    for j, ln in enumerate(kept):
        nxt = kept[j + 1]["t"] if j + 1 < len(kept) else None
        end = ln["end"]
        if sings is not None and len(sings):
            # (the voice sings on after the last word's attack: a held note)
            k, quiet, stop = int(end / hop_s), 0, None
            lim = int((nxt if nxt is not None else end + 10.0) / hop_s)
            while k < min(lim, len(sings)):
                quiet = 0 if sings[k] else quiet + 1
                if quiet * hop_s >= PLAIN_QUIET_S:
                    stop = (k - quiet + 1) * hop_s
                    break
                k += 1
            end = max(end, stop if stop is not None else min(lim, len(sings)) * hop_s)
        t1 = min(nxt if nxt is not None else ln["t"] + 10.0, ln["t"] + 10.0)
        if nxt is None or nxt - end >= PLAIN_PAUSE_S:
            stop = round(min(end + 0.25, t1), 2)        # (the last line: where its voice stops too)
            if stop < t1 - 0.05 or nxt is None:
                pauses.append(stop)
            t1 = stop
        out.append((round(ln["t"], 2), ln["text"], round(t1, 2)))
    return {"lines": out, "pauses": pauses, "left_out": left, "words": [w for ln in kept for w in ln["words"]]}


def plain_lrc(timed: dict) -> str:
    """timed lines (plain_timed) as an .lrc file: each line at its start, an empty tag at each pause."""
    rows = [(t0, text) for t0, text, _ in timed["lines"]] + [(t, "") for t in timed["pauses"]]
    rows.sort(key=lambda r: (r[0], r[1] == ""))
    return "".join(f"[{int(t // 60):02d}:{t - 60 * int(t // 60):05.2f}]{text}\n" for t, text in rows)


def _emission(model, wav, sr: int, dev: str):
    """The model's log-probabilities for every FRAME_S frame of `wav` (1 x samples at sr), heard in
    PLAIN_CHUNK_S pieces with PLAIN_CONTEXT_S more on either side: frame i starts at i * FRAME_S."""
    import torch
    hop, ctx, fr = int(PLAIN_CHUNK_S * sr), int(PLAIN_CONTEXT_S * sr), int(round(FRAME_S * sr))
    n = wav.shape[1]
    out = []
    for s in range(0, n, hop):
        a0, a1 = max(0, s - ctx), min(n, s + hop + ctx)
        if a1 - a0 < 2 * fr:
            break
        with torch.inference_mode():
            em, _ = model(wav[:, a0:a1].to(dev))
        j0 = (s - a0) // fr
        out.append(em[0, j0:j0 + (min(n, s + hop) - s) // fr].float().cpu())
    return torch.cat(out) if out else None


def time_plain(voice_path: Path, lines: list[str]) -> dict | None:
    """Plain lyrics (lines of words with no times, in the order they are sung) timed from the
    separated voice: the aligner hears the whole voice and places every line in order, a token that
    stands for any sound between lines (the model's <star>) taking up what the text leaves out (an
    intro, ad-libs, a chorus sung more often than it is written). plain_timed then leaves out the
    lines it cannot fit and finds where each line ends. Returns plain_timed's dict, None without the
    aligner. Kept in the cache like word_times."""
    if not lines or not available():
        return None
    import vocals
    try:
        crc = vocals._crc(Path(voice_path))
    except OSError:
        crc = ""
    key = hashlib.sha1(json.dumps(["plain", Path(voice_path).name, crc, lines, ROMAN_TAG, PLAIN_CHUNK_S, PLAIN_CONTEXT_S],
                                  ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    cache = vocals.cache_dir() / f"plain-{key}.json"            # (the aligner's word spans: plain_timed runs every time)
    words = None
    if cache.exists():
        try:
            words = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            words = None
    if words is None:
        words = _plain_words(voice_path, lines)
        if words is None:
            return None
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    sings, hop_s = voiced_frames(Path(voice_path))
    return plain_timed(lines, words, sings, hop_s)


def _plain_words(voice_path: Path, lines: list[str]) -> list[dict] | None:
    """time_plain's pass of the aligner over the whole voice: every word's span, as plain_timed takes them."""
    import torch
    import torchaudio
    import torchaudio.functional as F
    from torchaudio.pipelines import MMS_FA as bundle
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    y, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    wav = torchaudio.functional.resample(torch.from_numpy(y.mean(axis=1).copy())[None], sr, bundle.sample_rate)
    model = bundle.get_model(with_star=True).to(dev).eval()
    em = _emission(model, wav, bundle.sample_rate, dev)
    if em is None:
        return None
    labels = bundle.get_dict()
    star = labels["*"]
    targets, words = [star], []
    for i, text in enumerate(lines):
        for k, w in enumerate(WORD.findall(text)):
            ids = [labels[ch] for ch in romanize(w) if ch in labels]
            if ids:
                words.append({"word": w, "r": romanize(w), "line": i, "k": k, "at": len(targets), "n": len(ids)})
                targets += ids
        if targets[-1] != star:
            targets.append(star)
    if not words or len(targets) * 2 > em.shape[0]:
        return None
    ali, scores = F.forced_align(em[None].to(dev), torch.tensor(targets, dtype=torch.int32, device=dev)[None], blank=0)
    spans = F.merge_tokens(ali[0].cpu(), scores[0].exp().cpu())
    if len(spans) != len(targets):
        return None
    for w in words:
        sp = spans[w.pop("at"):][:w.pop("n")]
        w.update(t=round(sp[0].start * FRAME_S, 3), end=round(sp[-1].end * FRAME_S, 3),
                 score=round(float(np.mean([x.score for x in sp])), 3))
    return words


def _shift_scores(voice_path: Path, lyrics: list, span: float, step: float) -> list[tuple[float, float]]:
    """Each constant shift (s, -span..+span, in steps) and its loudness score (find_shift)."""
    y, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    v = y.mean(axis=1)
    hop = max(1, int(sr * 0.01))
    n = len(v) // hop
    if n < 100 or not lyrics:
        return []
    db = 20 * np.log10(np.sqrt((v[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-6)
    sings = db > (np.median(db[db > -80]) - 6) if (db > -80).any() else np.zeros(n, dtype=bool)
    starts = [t0 for t0, _, _ in lyrics]
    ends = [lyrics[i + 1][0] if i + 1 < len(lyrics) else t1 for i, (_, _, t1) in enumerate(lyrics)]
    out = []
    for off in np.arange(-span, span + 1e-9, step):
        hits = over = 0
        for t, e in zip(starts, ends):
            k = int(round((t + off) / 0.01))
            if k < 30 or k + 60 >= n:
                continue
            if db[k:k + 25].max() - db[k - 30:k - 5].mean() > 6 or (sings[k:k + 25].any() and not sings[k - 30:k - 5].any()):
                hits += 1
            over += sings[k:max(k + 1, min(int(round((e + off) / 0.01)), n))].mean() > 0.4
        out.append((round(float(off), 2), (hits + over) / len(starts)))
    return out


def shift_peaks(voice_path: Path, lyrics: list, span: float = SHIFT_SPAN_S, step: float = 0.02,
                count: int = SHIFT_PEAKS, tie: float = SHIFT_TIE) -> list[tuple[float, float]]:
    """The constant shifts the voice's loudness scores best (find_shift's score), best first: the
    scan's peaks, at least SHIFT_SEP_S apart, scoring within tie of the best, at most count. Where
    the voice never pauses (rap, a singer who sings on through the bars) the score comes back every
    bar or two, and the best of it can be a bar off: compare lets the aligner judge them."""
    rows = _shift_scores(voice_path, lyrics, span, step)
    if not rows:
        return []
    sc = [s for _, s in rows]
    tops = [r for i, r in enumerate(rows)
            if (i == 0 or sc[i] >= sc[i - 1] - 1e-9) and (i + 1 == len(rows) or sc[i] >= sc[i + 1] - 1e-9)]
    tops.sort(key=lambda r: (-r[1], abs(r[0])))
    peaks: list[tuple[float, float]] = []
    for off, score in tops:
        if len(peaks) >= count or score < tops[0][1] - tie - 1e-9:
            break
        if all(abs(off - p) >= SHIFT_SEP_S for p, _ in peaks):
            peaks.append((off, score))
    return peaks


def find_shift(voice_path: Path, lyrics: list, span: float = SHIFT_SPAN_S, step: float = 0.02) -> tuple[float, float]:
    """The constant shift (s, -span..+span) that lines the lyrics up best with the separated voice,
    and its score (0..2): the share of line starts where the voice comes in (louder within a quarter
    second after the start than just before it) plus the share of lines the voice sings over. Cheap
    (no aligner), for a lyrics file timed to another edit of the song (a longer intro): check the
    shift it finds with word_times (compare tries the few best: shift_peaks)."""
    peaks = shift_peaks(voice_path, lyrics, span, step, count=1, tie=0.0)
    return peaks[0] if peaks else (0.0, 0.0)


def shifted(lyrics: list, s: float) -> list:
    """The lines moved s seconds later (< 0: earlier); a line that would start before 0 goes."""
    return [(t0 + s, text, t1 + s) for t0, text, t1 in lyrics if t0 + s >= 0] if s else list(lyrics)


def sure_count(words: list | None) -> int:
    return sum(1 for w in words or [] if w["score"] >= SURE)


def compare(voice_path: Path, cands: list, find: bool = False, align=None) -> list[dict] | None:
    """Timed lyrics candidates (search results) against the separated voice: cands [(name, lines)].
    For each {"name", "lines" (as aligned), "shift" (the constant shift kept), "words" (word_times),
    "sure", "total" (words the aligner can read)}; with find, also "found"/"score" (find_shift's
    shift, by the voice's loudness, and its score), "score0" (the score unshifted), "peaks" (the
    shifts the loudness scores about as well: shift_peaks), "tried" [(shift, sure words)] (each
    peak, then the surest of them moved by SHIFT_STEP_S while the aligner gets surer: the loudness
    finds the bar, the aligner the words in it), "sure0" (the sure words unshifted) and
    "found_best"/"sure_found" (the surest shift tried and its sure words). That shift is kept only
    when the aligner is sure of SHIFT_GAIN times the words with it, and SHIFT_MORE more: where the
    voice never stops (rap) its loudness can point anywhere. When none is kept and the aligner is
    sure of under GRID_BELOW of the words unshifted, it also tries every GRID_STEP_S within
    SHIFT_SPAN_S ("grid": how many, "grid_at": where they start in "tried") and moves the surest of
    all the same way.
    Returns them best first (most sure words), None without the aligner. align(voice_path, lines):
    the aligner (word_times; a stand-in in the self-test)."""
    align = align or word_times
    out = []
    for name, lines in cands:
        ws = align(voice_path, lines)
        if ws is None:
            return None
        row = {"name": name, "lines": lines, "shift": 0.0, "words": ws, "sure": sure_count(ws),
               "total": sum(1 for _, text, _ in lines for w in WORD.findall(text) if romanize(w))}
        if find:
            peaks = shift_peaks(voice_path, lines)
            f, score = peaks[0] if peaks else (0.0, 0.0)
            row.update(found=f, score=score, score0=find_shift(voice_path, lines, span=0.0)[1], sure0=row["sure"],
                       peaks=peaks, tried=[])

            def attempt(off):
                moved = shifted(lines, off)
                ws2 = align(voice_path, moved)
                n = sure_count(ws2)
                row["tried"].append((off, n))
                return n, off, ws2, moved
            def walk(best):
                """The surest shift moved SHIFT_STEP_S either way while the aligner gets surer."""
                if best is None or best[0] <= row["sure"]:
                    return best
                for step in (SHIFT_STEP_S, -SHIFT_STEP_S):
                    moved_on = False
                    for _ in range(SHIFT_STEPS):
                        off = round(best[1] + step, 2)
                        if abs(off) < 0.05 or any(abs(off - o) < 0.01 for o, _ in row["tried"]):
                            break
                        got = attempt(off)
                        if got[0] <= best[0]:
                            break
                        best, moved_on = got, True
                    if moved_on:
                        break
                return best
            best = None
            for off, _ in peaks:
                if abs(off) >= 0.05:
                    got = attempt(off)
                    if best is None or got[0] > best[0]:
                        best = got
            best = walk(best)
            if (best is None or best[0] < SHIFT_GAIN * row["sure"] + SHIFT_MORE) and row["sure"] < GRID_BELOW * row["total"]:
                n0 = len(row["tried"])
                for off in np.arange(-SHIFT_SPAN_S, SHIFT_SPAN_S + 1e-9, GRID_STEP_S):
                    off = round(float(off), 2)
                    if abs(off) < 0.05 or any(abs(off - o) < GRID_STEP_S / 2 - 1e-9 for o, _ in row["tried"]):
                        continue
                    got = attempt(off)
                    if best is None or got[0] > best[0]:
                        best = got
                row.update(grid=len(row["tried"]) - n0, grid_at=n0)
                best = walk(best)
            if best is not None:
                row.update(found_best=best[1], sure_found=best[0])
                if best[0] >= SHIFT_GAIN * row["sure"] + SHIFT_MORE:
                    row.update(lines=best[3], shift=best[1], words=best[2], sure=best[0])
        out.append(row)
    return sorted(out, key=lambda r: -r["sure"])


if __name__ == "__main__":
    import argparse
    import bsmap
    import create_song
    import vocals
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", help="a song folder, or an audio file (then give --lyrics)")
    ap.add_argument("--lyrics", nargs="+", help="timed lyrics (.lrc) to align instead of the song's own: a search result, "
                    "or several to compare (the one with the most sure words is named). On a song made by create_song "
                    "they are moved as its own lyrics were (its lead-in). A file with no time tags (plain lyrics, "
                    "lrclib's plainLyrics) is timed from the voice first (time_plain)")
    ap.add_argument("--shift", type=float, default=0.0, help="move the lyrics this many seconds later (< 0: earlier) first")
    ap.add_argument("--find-shift", action="store_true", help="first look for the constant shift that lines the lyrics up "
                    "with the voice: the aligner tries the few the voice's loudness scores best (shift_peaks) and the "
                    "surest moved a little, and the surest is kept when the aligner is clearly surer of the words with it")
    ap.add_argument("--summary", action="store_true", help="print only the counts and the notes, not every word")
    ap.add_argument("--save", help="with --lyrics: write them (the one with the most sure words, of several) to this file "
                    "with the shift (--shift, and the one --find-shift kept) applied, timed to the recording the song was "
                    "made from like any file given to create_song.py --lyrics (from the song's own lyrics too: build with "
                    "it, do not copy it over them)")
    args = ap.parse_args()
    arg = Path(args.song)
    to_source = 0.0       # (the song's audio -> the recording it was made from: how --save times the file)
    if args.save and not args.lyrics:
        sys.exit("--save needs --lyrics")
    if arg.is_dir():
        audio = arg / bsmap.load_song(arg).song_file
        to_source = create_song.audio_prep_shift(arg)
    elif not args.lyrics:
        sys.exit("give --lyrics <file.lrc> with an audio file")
    else:
        audio = arg
    files = args.lyrics or [None]
    cands, base, timed_text = [], {}, {}
    vp = None
    for f in files:
        lyr = create_song.song_lyrics(arg if f is None else None, f)
        if lyr is None:
            print(f"{f or arg.name}: no timed lines")
            continue
        if getattr(lyr, "plain", None):
            # plain lyrics (no time tags): timed from the voice first (time_plain), on the audio's own timeline
            vp = vp or (vocals.stem_path(audio) if available() else None)
            got = time_plain(vp, lyr.plain) if vp is not None else None
            if not got or not got["lines"]:
                print(f"{Path(f).name}: plain lyrics (no times): " + ("none of their lines is sung there as written" if got
                      else "not timed (needs the separated voice and the aligner, torchaudio)"))
                continue
            print(f"{Path(f).name}: plain lyrics (no times): {len(got['lines'])} of {len(lyr.plain)} lines timed from the voice"
                  + (f", {len(got['left_out'])} left out (not sung there as written)" if got["left_out"] else ""))
            for text, why in got["left_out"]:
                print(f"  left out: \"{text[:50]}\": {why}")
            base[f] = 0.0
            timed_text[f] = plain_lrc(got)
            cands.append((f, got["lines"]))
            continue
        base[f] = args.shift + (create_song.lyrics_shift(arg, f) if arg.is_dir() else 0.0)
        cands.append((f, shifted(lyr, base[f])))
    if not cands:
        sys.exit("needs timed lyrics (the song's .bsmapper/lyrics.lrc, or --lyrics)")
    duration = sf.info(str(audio)).duration
    vp = vp or (vocals.stem_path(audio) if available() else None)
    rows = compare(vp, cands, args.find_shift) if vp is not None else None
    if rows is None:
        # (no aligner or no voice: the timing notes alone, which need neither)
        for f, lines in cands:
            notes = create_song.lyrics_timing_notes(lines, duration)
            print(f"{Path(f).name if f else arg.name}: " + ("; ".join(notes) if notes else "no timing notes"))
        sys.exit("the aligner is not available (needs torchaudio)" if vp is not None or not available()
                 else "needs a voice separator for the song's voice")
    for r in sorted(rows, key=lambda r: files.index(r["name"])):
        label = f"{Path(r['name']).name}: " if len(cands) > 1 else ""
        if not args.summary and len(cands) == 1:
            for w in r["words"]:
                print(f"{int(w['t'] // 60)}:{w['t'] % 60:05.2f}  line {w['line']:2d}  {w['word']}  ({w['score']:.2f})")
        if "found" in r:
            print(f"{label}constant shifts the voice's loudness lines them up with: "
                  + (", ".join(f"{s:+.2f} s (score {sc:.2f} of 2)" for s, sc in r["peaks"]) or "none")
                  + f"; unshifted {r['score0']:.2f}")
            if r["tried"]:
                tried = r["tried"]
                if r.get("grid"):           # (the grid's shifts: only its surest named)
                    i0, i1 = r["grid_at"], r["grid_at"] + r["grid"]
                    top = max(tried[i0:i1], key=lambda x: x[1])
                    tried = tried[:i0] + [("grid", f"{r['grid']} shifts every {GRID_STEP_S} s within {SHIFT_SPAN_S:.0f} s "
                                                   f"(none of those helped): best {top[1]} at {top[0]:+.2f} s")] + tried[i1:]
                print(f"{label}words the aligner is sure of: {r['sure0']} unshifted, "
                      + ", ".join(n if s == "grid" else f"{n} at {s:+.2f} s" for s, n in tried) + ": "
                      + (f"{r['shift']:+.2f} s kept" if r["shift"] else "none kept (the aligner is not clearly surer with any)"))
            else:
                print(f"{label}no other shift to try: they line up with the voice as they are")
        print(f"{label}{r['sure']} words sure, {len(r['words'])} aligned, of {r['total']} words in {len(r['lines'])} lines "
              f"(shift {base[r['name']] + r['shift']:+.2f} s)")
        for note in create_song.lyrics_timing_notes(r["lines"], duration):
            print(f"{label}note: {note}")
    best = rows[0]
    if len(rows) > 1:
        print(f"most sure words: {Path(best['name']).name} ({best['sure']} of {best['total']})"
              + ("; its notes say where its times are wrong there: leave those lines out"
                 if create_song.lyrics_timing_notes(best["lines"], duration) else ""))
    if args.save:
        own = base[best["name"]] + best["shift"] - to_source
        text = timed_text.get(best["name"]) or Path(best["name"]).read_text(encoding="utf-8-sig")
        Path(args.save).write_text(create_song.move_lrc(text, lambda t: None if t + own < 0 else t + own), encoding="utf-8")
        print(f"saved {args.save}" + (f" from {Path(best['name']).name}" if len(rows) > 1 else "")
              + f" (times moved {own:+.2f} s)")
