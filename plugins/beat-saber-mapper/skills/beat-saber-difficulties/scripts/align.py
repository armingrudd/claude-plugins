"""When each lyric word is sung: the song's timed lyrics aligned to its separated voice.

Optional: needs PyTorch with torchaudio (as for vocals.py) and downloads Meta's MMS forced-
alignment model once (about 1.2 GB). Without them word_times() returns None and the generator
places the hook by its sound alone.

    python align.py "<song folder>"        # print every lyric word with the time it is sung
    python align.py "<song folder or audio file>" --lyrics <file.lrc> [<file.lrc> ...] [--shift S | --find-shift] [--summary] [--save out.lrc]
        # other timed lyrics files (search results to compare): for each, how many of its words the
        # aligner is sure of and notes on badly timed lines (crammed or squeezed times), and with
        # several, which one is best (the most sure words, less a little for each word it leaves out
        # that another has: a chorus or a chant left out); --find-shift first looks for the constant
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
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np
import soundfile as sf

import words as LW  # noqa: E402


PAD_S = 1.0          # a line is searched this far before its time tag and past the next one
SURE = 0.45          # a word aligned this surely counts as sure (as the build report counts them)
LEFT_OUT_W = 0.15    # comparing lyrics files: each is charged this many sure words for every word the fullest of
#                      them sings more (sung_total; lines and chants it leaves out: the aligner is seldom sure of a sung "oh oh
#                      oh", so on sure words alone a file without them won: 5 of 44 library songs whose surest
#                      file was another than the one built with, 2026-12-14, left out chants, a chorus or 28 s)
ONSET_NEAR_S = 1.5   # comparing lyrics files: a line's tag this close to where the voice comes in after a pause is timed
#                      by it (onsets: the median distance, over ONSET_MIN_LINES lines at least); of the files ranked within
ONSET_CLOSE = 0.05   # this share of the best's sure words, or ONSET_CLOSE_W of its words (ONSET_CLOSE_MIN at least),
ONSET_CLOSE_W = 0.03   # one whose tags sit clearly closer (onset_better: ONSET_BETTER_S closer and at most ONSET_RATIO
ONSET_CLOSE_MIN = 3    # as far) is taken, and a shift that puts them clearly further is not kept: the aligner is often a
ONSET_BETTER_S = 0.05  # few words surer of lyrics timed early (2026-12-14: of the 44 files the compare chose again, 6 sat
ONSET_RATIO = 0.6      # 0.08-0.74 s further from the voice's entrances than the file before, by 3-12 words of 150-460)
ONSET_MIN_LINES = 8
LEAD_S = 0.09        # comparing lyrics files, first by where the aligner puts the lines' first words: in a file timed on
#                      the voice a first word the aligner is sure of starts this long after its line's tag (2026-12-14, 160
#                      library songs' 1564 candidate files: the median over the 301 files whose tags sit within 0.16 s of
#                      where the voice comes in, 0.08 s, their middle half of lines within 0.14 s); a file's lead (leads: the
LEAD_MIN = 8         # median over the lines whose first word it is sure of, this many at least) tells how early or late
LEAD_BETTER_S = 0.15  # it is timed: one LEAD_BETTER_S closer to LEAD_S and at most LEAD_RATIO as far is timed clearly
LEAD_RATIO = 0.6     # better (timed_better), else by the voice's entrances (onsets, onset_better) when either has fewer.
#                      By the entrances alone 2 of the 6 shifts the 2026-12-12 compare kept that put the tags 0.5-0.8 s
#                      after the voice were refused; by the first words all 6 (the 15 others it kept stay kept)
TIMED_LEFT_OUT = 3   # a file taken for its timing over the best leaves out no more than this many words more than it
#                      (TIMED_LEFT_OUT_W of its sung words, if more): a file whose lines are timed better but leave out the
TIMED_LEFT_OUT_W = 0.01  # "ooh" between them is no better (the best ranks the left-out words low: the aligner is seldom
#                          sure of them)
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
# where the lyrics' lines start, by the voice (on_voice): of 125 songs whose lyrics came with time tags, 33 had them
# 0.3-1.2 s off where the aligner was sure of the lines' first words, nearly the same all through a song
FIRST_SURE = 0.6       # a line's first word aligned this surely is where the line starts by itself (a less sure one
#                        starts it only by the line's later words aligned this surely: own_bounds, OWN_WORDS_MIN
#                        below, SURE enough right before them) ...
OWN_AGREE_S = 0.5      # ... unless it lies this much further from its tag than the lines near it do (a slip)
NEAR_S = 30.0          # a line with no such word moves as the lines within this far that have one ...
NEAR_MIN = 3           # ... when at least this many ...
NEAR_SPREAD_S = 0.15   # ... agree this well (their median distance from their median); else as the song's lines, when
#                        at least SONG_MIN of them agree as well; else it stays
SONG_MIN = 4
MOVE_MIN_S = 0.05      # a move under this is left out
MOVE_MAX_S = 3.0       # lyrics further off are timed to another version of the song (find_shift's work): left as they are
#                        (a line whose own first word starts it further off goes there when the lines near it agree
#                        where they are sung: its own time alone is wrong, a line timed in the pause before it; else
#                        as far toward it as any line moves)
OWN_WORDS_MIN = 2      # a line not moved by its first word still keeps to its own words, when the aligner placed this
#                        many of them surely after its first (FIRST_SURE; a chant's repeats left out). It starts at its
#                        first word where the aligner placed that surely (SURE) up to FIRST_GAP_S a word before the
#                        first of them, or at least FIRST_VOUCHED surely right before it when that is the very next
#                        word: a first word taken for a slip because the lines near it moved the other way, or sung
#                        over a beat (the aligner is often unsure of those), its next sure words right after it, is
#                        where the line is sung ...
FIRST_GAP_S = 0.6
FIRST_VOUCHED = 0.15
HELD_S = 2.0           # ... else no later than the first of them and no earlier than this before it (a first word can
PER_WORD_S = 0.8       # be held that long), this a word more between them (a chorus line whose first word is sung 1.4 s
#                        after its tag was moved 0.5 s earlier with the lines near it, its next four words sure;
#                        library, 2026-12-14) ...
OWN_AT_SURE = 0.3      # ... and a line outside those starts at its first word where the aligner placed it this surely
#                        within them, else at the nearer of them (a line whose tag was 1.3 s before its first word,
#                        which the aligner placed 0.04 s from where it is sung, 0.39 sure, had been put at the earliest)
# a line started in the middle of its singing whose first word the aligner placed (however unsurely) where the voice
# comes in after a pause starts there (on_voice, `pauses`): the voice PAUSE_QUIET_DB or more under its sung level in the
# PAUSE_BEFORE_S before, then rising PAUSE_RISE_DB; the word up to PAUSE_FIRST_S before where the line would start, the
# line before it over by then. On the library 81 lines had it so (a pickup the aligner is unsure of: "ka" sung 0.7 s
# before a sure "lo-mi", a first word after silence 0.26 s before where its line was put)
PAUSE_QUIET_DB = 15.0
PAUSE_RISE_DB = 12.0
PAUSE_BEFORE_S = (0.25, 0.03)  # (the stretch before a time it judges: from 0.25 s to 0.03 s before it; after: 0.2 s)
PAUSE_AFTER_S = 0.2
PAUSE_NEAR_S = 0.08            # the word this near where the voice comes in
PAUSE_MIN_S = 0.15
PAUSE_FIRST_S = 1.6
SILENT_MIN_S = 1.0      # a line whose tag lies this far or more before its first word, in a silence of the voice ...
SILENT_MAX_S = 15.0     # ... up to this far, the voice singing under SILENT_SHARE of the time from the tag to where
SILENT_SHARE = 0.05     # it comes in at the first word: the line starts there (timed early into an intro or a solo)
# the second look (voice_words): the lines moved where they are sung are searched again in tighter windows, from
# SECOND_BEFORE_S before each to just before the next line's words (the first look's windows reach a second into the
# next line, which costs the aligner words where the time tags are right); each line keeps the look the aligner fits
# better. On 12 library songs: more sure words in every one (61 -> 110, 105 -> 139, 113 -> 134...)
SECOND_BEFORE_S = 0.5
SECOND_AFTER_S = -0.05
SECOND_PER_WORD_S = 0.3
SECOND_TAG = f"second look {SECOND_BEFORE_S}/{SECOND_AFTER_S}/{SECOND_PER_WORD_S}"   # (the cached looks it names)
WORD = re.compile(LW.WORD_PAT)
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
STOP_RUN_S = 0.2        # a timed line's voice: its last stretch this long, mostly sung (STOP_RUN_SHARE), before a pause
STOP_RUN_SHARE = 0.8
STOP_QUIET_DB = 12.0    # ... the pause after it: its median this far under the line's sung level (90th percentile),
STOP_PEAK_DB = 6.0      # and its loud moments this far (a violin or a soft held note in the voice stem is no pause)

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
_ACCENTED = set("àáâãäåèéêëìíîïòóôõöùúûüýÿñçß")
# letters neither table has and that are no accented letter, and the typographic apostrophes (the aligner reads
# "'"); any other letter is read as its base letters (č as c, έ as ε: e). Until 1.9.1 such letters were dropped:
# a Turkish, Polish, Czech, Nordic or accented Greek word reached the aligner with letters missing
EXTRA = {"ı": "i", "ł": "l", "ø": "o", "æ": "ae", "œ": "oe", "đ": "d", "ð": "d", "þ": "th", "ħ": "h",
         "’": "'", "ʼ": "'"}
# (in the caches' keys: word times found with another letter table are found again)
ROMAN_TAG = hashlib.sha1(json.dumps(sorted(ROMAN.items()), ensure_ascii=False).encode("utf-8")).hexdigest()[:8]
WORDS_TAG = "w2"   # how lines are cut into words (words.py) and counted (k): word times found before 1.9.0
#                   cut a word at its marks and counted words the aligner cannot read
READ_TAG = "r1"    # in the keys of lyrics only that 1.9.1 reads otherwise (reads_otherwise): their word times
#                   are found again, every other song's kept


def available() -> bool:
    try:
        import torch  # noqa: F401
        import torchaudio  # noqa: F401
        from torchaudio.pipelines import MMS_FA  # noqa: F401
        return True
    except Exception:
        return False


def _letter(ch: str) -> str:
    """One lowercase character as the aligner reads it (before only a-z and ' are kept): the tables',
    else its base letters (NFKD without its marks)."""
    if ch in ROMAN:
        return ROMAN[ch]
    if ch in EXTRA:
        return EXTRA[ch]
    if ch.isascii() or ch in _ACCENTED:
        return ch.translate(ACCENTS)
    base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
    if base == ch:
        return ch
    return "".join(ROMAN.get(c) or EXTRA.get(c) or c.translate(ACCENTS) for c in base)


def reads_otherwise(lyrics) -> bool:
    """Whether these lyrics (any text, or lists of it) hold a character 1.9.1 reads and 1.9.0 did not (EXTRA,
    a letter read by its base letters, a typographic apostrophe, which also no longer cuts a word in two:
    words.py): their cached word times are of other words (READ_TAG)."""
    text = lyrics if isinstance(lyrics, str) else json.dumps(lyrics, ensure_ascii=False)
    return any(not ch.isascii() and ch not in ROMAN and ch not in _ACCENTED and re.search(r"[a-z']", _letter(ch))
               for ch in set(text.lower()))


def romanize(word: str) -> str:
    out = "".join(_letter(ch) for ch in word.lower())
    out = re.sub(r"[^a-z']", "", out)
    if out and len(out) > 1 and out[-1] == "e" and word[-1] == "ه" and out[-2] in "aeiou":
        out = out[:-1]                                      # a silent final he
    return out


def line_words(text: str) -> list[tuple[int, str, str]]:
    """The words of a lyric line the aligner reads: (k, the word, its letters as the aligner reads them), k counting
    only these. A word keeps its marks and joiners (words.py: until 1.9.0 a vowel mark or a joiner cut a word in two),
    and until 1.9.0 k counted every word: in a line starting with one that has no letters the aligner reads ("2 ...")
    no word was the line's first (k == 0), which the line's own timing looks for."""
    read = [(w, romanize(w)) for w in WORD.findall(text)]
    return [(k, w, r) for k, (w, r) in enumerate([x for x in read if x[1]])]


def _cache_file(voice_path: Path, lyrics: list, tag: str | None = None) -> Path:
    """Where the word times of this voice and these lyrics are kept. The key holds the voice file's
    own checksum: a voice separated again (by another model) keeps its file name, and its words are
    aligned again. tag: which look (the second look's own: SECOND_TAG)."""
    import vocals
    p = Path(voice_path)
    try:
        crc = vocals._crc(p)
    except OSError:
        crc = ""
    key = [p.name, crc, lyrics, ROMAN_TAG, WORDS_TAG] + ([tag] if tag else []) + ([READ_TAG] if reads_otherwise(lyrics) else [])
    h = hashlib.sha1(json.dumps(key, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return vocals.cache_dir() / f"words-{h}.json"


def word_times(voice_path: Path, lyrics: list) -> list[dict] | None:
    """[{"t": start s, "end": end s, "word": the lyric word, "line": line index, "k": word index in
    the line, "score": 0..1}] for every word of the timed lyrics, from the separated voice (lines
    the aligner cannot fit, MIN_LINE_SCORE, are left out; a word's own score says how sure it is).
    None when the aligner is not available."""
    if not lyrics or not available():
        return None
    return _aligned(voice_path, lyrics, PAD_S, PAD_S, None, None)


_FA: dict = {}
_VOICE: dict = {}


def _fa():
    """(device, the MMS aligner's model, tokenizer, aligner), loaded once (comparing lyrics aligns many times)."""
    if not _FA:
        import torch
        from torchaudio.pipelines import MMS_FA as bundle
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _FA["fa"] = (dev, bundle.get_model(with_star=False).to(dev).eval(), bundle.get_tokenizer(), bundle.get_aligner())
    return _FA["fa"]


def _voice_16k(voice_path: Path):
    """The voice as the aligner hears it (mono, its rate), kept for the last voice read."""
    import torch
    import torchaudio
    from torchaudio.pipelines import MMS_FA as bundle
    key = (str(voice_path), Path(voice_path).stat().st_mtime)
    if _VOICE.get("key") != key:
        y, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(y.mean(axis=1).copy())[None]
        _VOICE.clear()
        _VOICE.update(key=key, wav=torchaudio.functional.resample(wav, sr, bundle.sample_rate))
    return _VOICE["wav"]


def _aligned(voice_path: Path, lyrics: list, before: float, after: float, per_word: float | None,
             tag: str | None) -> list[dict]:
    """word_times' work, kept in the cache: each line searched from `before` s before its time tag
    (or where the line before it left off) to `after` s past the next line's start; per_word: the
    second look's window, which ends there (after < 0: just before the next line's words) but lasts
    at least 0.5 s and this much a word (None: the first look's, max(next start, start + 0.5) + after)."""
    cache = _cache_file(voice_path, lyrics, tag)
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    import torch
    from torchaudio.pipelines import MMS_FA as bundle
    import vocals
    dev, model, tokenizer, aligner = _fa()
    wav = _voice_16k(voice_path)
    sr = bundle.sample_rate
    # line by line, in order: each line is searched from where the line before it started its
    # last word (so it cannot take its neighbour's words) to a little past the next time tag
    # (time tags are often early or late)
    out = []
    cursor = 0.0
    for i, (t0, text, t1) in enumerate(lyrics):
        items = line_words(text)
        if not items:
            continue
        nxt = lyrics[i + 1][0] if i + 1 < len(lyrics) else t1
        a0 = max(cursor, t0 - before)
        end = max(nxt, t0 + 0.5) + after if per_word is None else max(nxt + after, t0 + 0.5 + per_word * len(items))
        a1 = min(wav.shape[1] / sr, end)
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
    vocals.write_whole(cache, lambda p: p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8"))
    return out


def syllables(r: str) -> int:
    """Syllables of a romanized word: its vowel groups (at least one)."""
    return max(1, len(re.findall(r"[aeiouy]+", r)))


def voice_db(voice_path: Path, hop_s: float = 0.01) -> tuple[np.ndarray, float]:
    """The separated voice's loudness every hop_s (dB): (dB, hop_s)."""
    y, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    v = y.mean(axis=1)
    hop = max(1, int(sr * hop_s))
    n = len(v) // hop
    if n < 1:
        return np.zeros(0), hop_s
    return 20 * np.log10(np.sqrt((v[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-6), hop_s


def voiced_frames(voice_path: Path, hop_s: float = 0.01) -> tuple[np.ndarray, float]:
    """Where the separated voice sings, every hop_s: (sings?, hop_s), by its loudness (as find_shift
    hears it: within 6 dB of its median loudness where it sounds at all)."""
    db, hop_s = voice_db(voice_path, hop_s)
    if not len(db):
        return np.zeros(0, dtype=bool), hop_s
    return (db > (np.median(db[db > -80]) - 6) if (db > -80).any() else np.zeros(len(db), dtype=bool)), hop_s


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


def voice_stops(voice_path: Path, lines: list, words: list | None = None) -> tuple[list, int]:
    """Timed lines that run on over a pause in the singing to the next line's tag (an .lrc with no
    empty tag before an instrumental: the line lasts the instrumental's length, up to 10 s), each
    ended where the voice stops, as plain lyrics' lines are (plain_timed): its last sung stretch
    (STOP_RUN_S, mostly sung: voiced_frames), read back from the next line's tag so a breath inside
    the line never ends it, and not before the aligner's last word of the line (`words`), PLAIN_PAUSE_S
    or more before the next line, with the voice quiet after it (STOP_QUIET_DB and STOP_PEAK_DB under
    the line's sung level: an instrument the separator left in the voice, or a soft held note, keeps
    the line as it is). Returns (the lines, the indices of the lines ended so)."""
    try:
        db, hop_s = voice_db(Path(voice_path))
    except Exception:                                       # (no voice file: as they are)
        return lines, []
    if not len(db) or not (db > -80).any():
        return lines, []
    sings = db > np.median(db[db > -80]) - 6
    w = max(1, int(round(STOP_RUN_S / hop_s)))
    run = np.convolve(sings.astype(float), np.ones(w) / w, mode="full")[:len(sings)]   # (the share sung up to each frame)
    last_word = {}
    for wd in words or []:
        if 0 <= wd.get("line", -1) < len(lines):
            last_word[wd["line"]] = max(last_word.get(wd["line"], 0.0), float(wd.get("end", wd["t"])))
    out, ended = [], []
    for i, (t0, text, t1) in enumerate(lines):
        t0, t1 = float(t0), float(t1)
        nxt = float(lines[i + 1][0]) if i + 1 < len(lines) else None
        runs_on = (nxt is None or abs(t1 - nxt) < 0.05 or t1 >= t0 + 10.0 - 0.05) and WORD.search(text)
        if not runs_on or t1 - t0 < PLAIN_PAUSE_S + 0.5:
            out.append((t0, text, t1))
            continue
        k0, k1 = int(t0 / hop_s), min(int(t1 / hop_s), len(run))
        sung = np.flatnonzero(run[k0:k1] >= STOP_RUN_SHARE)
        stop = None
        if len(sung):
            j = k0 + int(sung[-1])
            while j > k0 and not sings[j]:                  # (the stretch's last sung frame)
                j -= 1
            stop = (j + 1) * hop_s
        if stop is not None and i in last_word:
            stop = max(stop, last_word[i])
        ks = int(stop / hop_s) if stop is not None else k0
        after = db[ks + 5:k1]
        level = float(np.percentile(db[k0:ks], 90)) if ks > k0 else None
        quiet = (level is not None and len(after) > 0 and float(np.median(after)) <= level - STOP_QUIET_DB
                 and float(np.percentile(after, 90)) <= level - STOP_PEAK_DB)
        if stop is not None and stop > t0 + 0.5 and t1 - stop >= PLAIN_PAUSE_S and quiet:
            out.append((t0, text, round(min(stop + 0.25, t1), 2)))
            ended.append(i)
        else:
            out.append((t0, text, t1))
    return out, ended


def lrc_tag(t: float) -> str:
    """An .lrc time tag, [mm:ss.xx], rounded to the hundredth before the minute is split off (until 1.9.1
    59.996 s was written [00:60.00])."""
    m, cs = divmod(int(round(t * 100)), 6000)
    return f"[{m:02d}:{cs // 100:02d}.{cs % 100:02d}]"


def mmss(t: float) -> str:
    """m:ss.xx, rounded first as lrc_tag (until 1.9.1 59.996 s read 0:60.00)."""
    t = round(t, 2)
    return f"{int(t // 60)}:{t % 60:05.2f}"


def plain_lrc(timed: dict) -> str:
    """timed lines (plain_timed) as an .lrc file: each line at its start, an empty tag at each pause."""
    rows = [(t0, text) for t0, text, _ in timed["lines"]] + [(t, "") for t in timed["pauses"]]
    rows.sort(key=lambda r: (r[0], r[1] == ""))
    return "".join(f"{lrc_tag(t)}{text}\n" for t, text in rows)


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
    key = hashlib.sha1(json.dumps(["plain", Path(voice_path).name, crc, lines, ROMAN_TAG, WORDS_TAG, PLAIN_CHUNK_S, PLAIN_CONTEXT_S]
                                  + ([READ_TAG] if reads_otherwise(lines) else []), ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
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
        vocals.write_whole(cache, lambda p: p.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8"))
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
        for k, w, r in line_words(text):                    # (the words the aligner reads, counted as word_times does)
            ids = [labels[ch] for ch in r if ch in labels]
            if ids:
                words.append({"word": w, "r": r, "line": i, "k": k, "at": len(targets), "n": len(ids)})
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


def own_bounds(ws: list[dict]) -> tuple[float, float, float | None] | None:
    """Where a line may start by its own words the aligner placed surely after its first (on_voice: a line
    not moved by its first word): (earliest, latest, where it starts when outside them or None: the
    nearer of them), or None when fewer than OWN_WORDS_MIN are (a word sung again right after itself, a
    chant's "oh oh", is left out: those are placed loosely). Its first word, aligned surely (SURE) up to
    FIRST_GAP_S a word before the first of them, or FIRST_VOUCHED surely right before the very next
    word, is where it starts (all three): a first word on_voice took for a slip (the lines near it moved
    the other way) or sung over a beat, that its next words follow. Else its first word where the
    aligner placed it OWN_AT_SURE surely between them."""
    ws = sorted(ws, key=lambda w: w.get("k", 0))
    good = [w for j, w in enumerate(ws) if int(w.get("k", 0)) > 0 and float(w.get("score", 0.0)) >= FIRST_SURE
            and not (j and romanize(w["word"]) == romanize(ws[j - 1]["word"]))]
    w0 = ws[0] if ws and ws[0].get("k") == 0 else None
    if good and w0 is not None:                         # (its first word right before its next sure word: there)
        k, t0, sc = int(good[0].get("k", 1)), float(w0["t"]), float(w0.get("score", 0.0))
        if 0.0 <= float(good[0]["t"]) - t0 <= FIRST_GAP_S * k and (sc >= SURE or (k == 1 and sc >= FIRST_VOUCHED)):
            return t0, t0, t0
    if len(good) < OWN_WORDS_MIN:
        return None
    g = good[0]
    hi, k = float(g["t"]), int(g.get("k", 1))
    lo = hi - HELD_S - PER_WORD_S * (k - 1)
    if w0 is None:
        return lo, hi, None
    t0, sc = float(w0["t"]), float(w0.get("score", 0.0))
    return lo, hi, (t0 if lo <= t0 <= hi and sc >= OWN_AT_SURE else None)


def pause_ends(voice_path: Path) -> np.ndarray:
    """Where the separated voice comes in after a pause (on_voice's `pauses`): each time it is
    PAUSE_QUIET_DB or more under its sung level (the 75th percentile of its 10 ms frames that are not
    silent) from PAUSE_BEFORE_S before, rising PAUSE_RISE_DB over that in the PAUSE_AFTER_S after; the
    first 10 ms frame of each such stretch whose own level is 10 dB over the quiet before it."""
    try:
        y, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    except Exception:
        return np.zeros(0)
    y = y.mean(axis=1)
    hop = max(1, int(0.01 * sr))
    n = len(y) // hop
    if n < 50:
        return np.zeros(0)
    e = np.mean(y[:n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1)
    lv = 10 * np.log10(e + 1e-12)
    loud = lv[lv > -60]
    sung = float(np.percentile(loud, 75)) if len(loud) else -20.0
    cs = np.concatenate([[0.0], np.cumsum(e)])
    i = np.arange(n)
    a0, a1 = np.clip(i - int(PAUSE_BEFORE_S[0] * 100), 0, n), np.clip(i - int(PAUSE_BEFORE_S[1] * 100), 0, n)
    b1 = np.clip(i + int(PAUSE_AFTER_S * 100), 0, n)
    before = 10 * np.log10((cs[a1] - cs[a0]) / np.maximum(a1 - a0, 1) + 1e-12)
    after = 10 * np.log10((cs[b1] - cs[i]) / np.maximum(b1 - i, 1) + 1e-12)
    ok = (a1 - a0 > 5) & (before <= sung - PAUSE_QUIET_DB) & (after - before >= PAUSE_RISE_DB)
    out, j = [], 0
    while j < n:
        if not ok[j]:
            j += 1
            continue
        k = j
        while k + 1 < n and ok[k + 1]:
            k += 1
        q = before[j]
        hit = next((m for m in range(j, min(n, k + int(PAUSE_AFTER_S * 100)) + 1) if lv[m] >= q + 10.0), None)
        if hit is not None:
            out.append(hit * hop / sr)
        j = k + 1
    return np.asarray(out, dtype=float)


def on_voice(lyrics: list, words: list | None, pauses=None, sings=None) -> tuple[list, list[float], dict]:
    """Where the lyrics' lines start, by the voice: each line whose first word the aligner placed surely
    (FIRST_SURE) starts there; a line without one moves as the lines near it that have one, or as the
    song's, where those agree (lyrics timed early or late all through, or in a part). The words the
    aligner was not sure of, the hook words and the sung entrances estimated from the lines are then
    looked for where they are sung. Returns (the lines [(start, text, end)], each line's move in s
    (0: left), {"own", "near", "song": how many lines moved each way, "median": the median move of
    those moved}). An end that was the next line's start stays it; a pause's end moves with its line.
    A line not moved by its own first word is then kept within what its own sure words allow
    (own_bounds: "words", how many moved so; a first word further than MOVE_MAX_S from the line's tag:
    there when the lines near it agree where they are sung and it comes before the next line's tag,
    the line before it then ending where it did, as a pause; else as far toward it as any line
    moves). A line whose start falls in the middle of its singing while its first word, however unsure,
    lies where the voice comes in after a pause (`pauses`: pause_ends) up to PAUSE_FIRST_S before it, the
    line before it over by then, starts there instead ("pause": how many). A line whose tag lies in a
    silence of the voice SILENT_MIN_S to SILENT_MAX_S before its first word, however unsure, where the
    voice comes in after a pause, the voice singing (`sings`: voiced_frames' (frames, hop)) under
    SILENT_SHARE of the time between, starts there too ("silence": how many; the line before it then
    ends where it did): a line timed seconds early into an intro or a solo, which no other rule moves
    when the aligner is not sure of its first word."""
    lines = [tuple(x) for x in lyrics or []]
    if not lines or not words:
        return lines, [0.0] * len(lines), {"own": 0, "near": 0, "song": 0, "words": 0, "pause": 0, "silence": 0,
                                           "median": 0.0}
    first = {}
    for w in words:
        if w.get("k") == 0 and float(w.get("score", 0.0)) >= FIRST_SURE and 0 <= w["line"] < len(lines):
            first[w["line"]] = float(w["t"]) - float(lines[w["line"]][0])
    pts = [(float(lines[i][0]), d) for i, d in first.items() if abs(d) <= MOVE_MAX_S]

    def agreed(vals):
        if not len(vals):
            return None
        m = float(np.median(vals))
        return m if float(np.median(np.abs(np.asarray(vals) - m))) <= NEAR_SPREAD_S else None
    song = agreed([d for _, d in pts]) if len(pts) >= SONG_MIN else None
    moves, kinds, nears = [], [], []
    at_own = set()                                          # (lines already where their own sure first word is)
    for i, (t0, text, t1) in enumerate(lines):
        near_vals = [d for t, d in pts if abs(t - float(t0)) <= NEAR_S and not (i in first and t == float(t0))]
        near = agreed(near_vals) if len(near_vals) >= NEAR_MIN else None
        nears.append(near)
        own = first.get(i)
        if own is not None and abs(own) <= MOVE_MAX_S and (near is None or abs(own - near) <= OWN_AGREE_S):
            d, kind = own, "own"
        elif near is not None:
            d, kind = near, "near"
        elif song is not None:
            d, kind = song, "song"
        else:
            d, kind = 0.0, None
        if abs(d) < MOVE_MIN_S or abs(d) > MOVE_MAX_S or not WORD.search(text):
            if kind == "own" and abs(d) < MOVE_MIN_S and WORD.search(text):
                at_own.add(i)                               # (its own first word says it is right: kept as "own" is;
            d, kind = 0.0, None                             # until 1.9.0 its later words could push it seconds late)
        moves.append(d)
        kinds.append(kind)
    by_line: dict[int, list] = {}
    for w in words:
        by_line.setdefault(w["line"], []).append(w)
    paused = set()                                          # (lines moved past the pause their time was in)
    for i, (t0, text, t1) in enumerate(lines):
        b = own_bounds(by_line.get(i, [])) if kinds[i] != "own" and i not in at_own and WORD.search(text) else None
        if b is None:
            continue
        s0 = float(t0) + moves[i]
        c = min(max(s0, b[0]), b[1])
        alone = False
        if c != s0 and b[2] is not None:                    # (outside them: where its first word is, within them,
            alone = nears[i] is not None and (i + 1 >= len(lines) or b[2] < float(lines[i + 1][0]))
            c = b[2] if alone else min(max(b[2], float(t0) - MOVE_MAX_S), float(t0) + MOVE_MAX_S)   # as far as a
        if abs(c - s0) >= MOVE_MIN_S and (alone or abs(c - float(t0)) <= MOVE_MAX_S + 1e-6):   # line moves toward it)
            moves[i], kinds[i] = (c - float(t0), "words") if abs(c - float(t0)) >= MOVE_MIN_S else (0.0, None)
            if alone and moves[i] > MOVE_MAX_S:
                paused.add(i)
    ps = np.asarray(pauses if pauses is not None else [], dtype=float)
    for i, (t0, text, t1) in enumerate(lines if len(ps) else []):
        ws = sorted(by_line.get(i, []), key=lambda w: w.get("k", 0))
        if not ws or ws[0].get("k") != 0 or not WORD.search(text):
            continue
        s0, tw = float(t0) + moves[i], float(ws[0]["t"])
        if not PAUSE_MIN_S <= s0 - tw <= PAUSE_FIRST_S:
            continue
        p = float(ps[int(np.argmin(np.abs(ps - tw)))])
        if abs(p - tw) > PAUSE_NEAR_S or float(np.min(np.abs(ps - s0))) <= PAUSE_NEAR_S \
                or abs(p - float(t0)) > MOVE_MAX_S + 1e-6:
            continue                                        # (no pause there, or the line starts on one already)
        prev = [float(w.get("end", w["t"])) for w in by_line.get(i - 1, [])]
        if prev and max(prev) > p - 0.05:
            continue                                        # (the line before it still sung there)
        moves[i], kinds[i] = p - float(t0), "pause"
    if sings is not None and len(ps) and len(sings[0]):
        sv, hop = sings
        for i, (t0, text, t1) in enumerate(lines):
            ws = sorted(by_line.get(i, []), key=lambda w: w.get("k", 0))
            if not ws or ws[0].get("k") != 0 or not WORD.search(text) or kinds[i] == "own" or i in at_own:
                continue
            s0, tw = float(t0) + moves[i], float(ws[0]["t"])
            if not SILENT_MIN_S <= tw - s0 or tw - float(t0) > SILENT_MAX_S:
                continue
            p = float(ps[int(np.argmin(np.abs(ps - tw)))])
            nxt = float(lines[i + 1][0]) + moves[i + 1] if i + 1 < len(lines) else None
            if abs(p - tw) > PAUSE_NEAR_S or (nxt is not None and p >= nxt - 0.05):
                continue                                    # (the voice does not come in there, or after the next line)
            seg = sv[max(0, int(s0 / hop)):max(0, int((p - 0.1) / hop))]
            if not len(seg) or float(np.mean(seg)) > SILENT_SHARE:
                continue                                    # (the voice sings between: the line may start there)
            prev = [float(w.get("end", w["t"])) for w in by_line.get(i - 1, [])]
            if prev and max(prev) > p - 0.05:
                continue                                    # (the line before it still sung there)
            moves[i], kinds[i] = p - float(t0), "silence"
            paused.add(i)
    starts = []
    for i, (t0, text, t1) in enumerate(lines):
        t = max(0.0, float(t0) + moves[i])
        if starts and t <= starts[-1] + 0.05:               # (never before the line before it)
            t = starts[-1] + 0.05
            moves[i] = t - float(t0)
        starts.append(t)
    out = []
    for i, (t0, text, t1) in enumerate(lines):
        nxt = lines[i + 1][0] if i + 1 < len(lines) else None
        if nxt is not None and float(t1) >= float(nxt) - 1e-6 and i + 1 not in paused:
            end = starts[i + 1]                             # (it ran to the next line: it still does)
        else:
            end = float(t1) + moves[i]
            if nxt is not None:
                end = min(end, starts[i + 1])
        out.append((starts[i], text, max(end, starts[i] + 0.1)))
    moved = [m for m in moves if m]
    return out, moves, {"own": kinds.count("own"), "near": kinds.count("near"), "song": kinds.count("song"),
                        "words": kinds.count("words"), "pause": kinds.count("pause"), "silence": kinds.count("silence"),
                        "median": round(float(np.median(moved)), 2) if moved else 0.0}


def better_lines(first: list, second: list, n: int) -> list[dict]:
    """The words of each of n lines from the look the aligner fits better (the higher mean score), in
    order: a line whose words would start before the last word of the line before it does takes the
    other look, or none; one that starts before that word ends cuts it short there (the aligner stretches
    a line's last word over a held note or the pause after it: judged by those ends, a fifth of one
    song's lines lost their words)."""
    by = ({}, {})
    for k, ws in enumerate((first, second)):
        for w in ws or []:
            by[k].setdefault(w["line"], []).append(w)
    mean = lambda ws: float(np.mean([w["score"] for w in ws])) if ws else -1.0   # noqa: E731
    out, last = [], -1.0
    for i in range(n):
        looks = sorted((ws for ws in (by[0].get(i), by[1].get(i)) if ws), key=lambda ws: -mean(ws))
        pick = next((ws for ws in looks if ws[0]["t"] >= last + 0.05), None)
        if pick:
            if out and float(out[-1].get("end", out[-1]["t"])) > float(pick[0]["t"]):
                out[-1] = {**out[-1], "end": float(pick[0]["t"])}
            out += pick
            last = float(pick[-1]["t"])
    return out


def sung_after_pause(lyrics: list, words: list | None) -> list[tuple[int, float, float]]:
    """Lines the lyrics end with a pause (an empty time tag before the next line) whose own sure words
    (OWN_WORDS_MIN or more after its first, FIRST_SURE, a chant's repeats left out, as own_bounds takes
    them) all come after that pause starts, and no sure word of it before: the line is sung after the
    pause (a file with the line and the pause swapped: a line timed in a howl 7.6 s before it is sung,
    which no move reaches), before the next line's time (its words, not the next line's: a chant line
    whose words the aligner found in the next one's). [(line, its time tag, its first sure word)]."""
    lines = [tuple(x) for x in lyrics or []]
    by_line: dict[int, list] = {}
    for w in words or []:
        by_line.setdefault(w["line"], []).append(w)
    out = []
    for i, (t0, text, t1) in enumerate(lines[:-1]):
        if t1 is None or float(t1) >= float(lines[i + 1][0]) - 1e-6 or not WORD.search(text):
            continue                                        # (no pause after it)
        ws = sorted(by_line.get(i, []), key=lambda w: w.get("k", 0))
        sure = [w for j, w in enumerate(ws) if float(w.get("score", 0.0)) >= FIRST_SURE
                and not (j and romanize(w["word"]) == romanize(ws[j - 1]["word"]))]
        if len([w for w in sure if int(w.get("k", 0)) > 0]) >= OWN_WORDS_MIN \
                and float(t1) < min(float(w["t"]) for w in sure) < float(lines[i + 1][0]):
            out.append((i, float(t0), min(float(w["t"]) for w in sure)))      # (not the next line's words)
    return out


def voice_words(voice_path: Path, lyrics: list) -> tuple[list, list, list[float], dict] | None:
    """The lyrics' words where they are sung, and their lines where they start: (words as
    word_times gives them, the lines [(start, text, end)], each line's move, on_voice's counts).
    The words are found twice: as the time tags place the lines (word_times), and again with the
    lines moved where that first look found them sung (on_voice), each line searched from
    SECOND_BEFORE_S before it to just before the next line's words; each line keeps the look the
    aligner fits better (better_lines), and the lines are moved by those words. None when the
    aligner is not available."""
    first = word_times(voice_path, lyrics)
    if first is None:
        return None
    lines = [tuple(x) for x in lyrics]
    if not first:
        return first, lines, [0.0] * len(lines), {"own": 0, "near": 0, "song": 0, "words": 0, "pause": 0, "median": 0.0}
    pauses = pause_ends(voice_path)
    try:
        sings = voiced_frames(Path(voice_path))
    except Exception:                                       # (no voice file: no line moved by its silences)
        sings = None
    moved, _, _ = on_voice(lines, first, pauses, sings)
    second = _aligned(voice_path, moved, SECOND_BEFORE_S, SECOND_AFTER_S, SECOND_PER_WORD_S, SECOND_TAG)
    words = better_lines(first, second, len(lines))
    out, moves, how = on_voice(lines, words, pauses, sings)
    out, how["stopped"] = voice_stops(voice_path, out, words)
    return words, out, moves, how


def voice_word_times(voice_path: Path, lyrics: list) -> list[dict] | None:
    """voice_words' words alone (compare's aligner)."""
    got = voice_words(voice_path, lyrics)
    return None if got is None else got[0]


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
    Returns them best first (most sure words, less LEFT_OUT_W for each word the fullest file sings more,
    and of those about as sure the one timed on the voice: ranked; "lead", "lead_n": leads; "onset",
    "onset_n": onsets), None without the aligner. A shift whose lines are timed clearly further off the
    voice than unshifted (timed_better) is not kept ("shift_refused": (the shift, the timing unshifted,
    shifted)). align(voice_path, lines):
    the aligner (voice_word_times: both looks, so lyrics timed a second early, whose first look's
    windows happen to end before the next line's words, are not taken for better ones; a stand-in in
    the self-test)."""
    align = align or voice_word_times
    try:
        ends = pause_ends(voice_path)
    except Exception:                                       # (no voice to read: no timing compared)
        ends = None
    out = []
    for name, lines in cands:
        ws = align(voice_path, lines)
        if ws is None:
            return None
        row = {"name": name, "lines": lines, "shift": 0.0, "words": ws, "sure": sure_count(ws),
               "total": sum(len(line_words(text)) for _, text, _ in lines)}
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
                    t0, t1 = timing(lines, row["words"], ends), timing(best[3], best[2], ends)
                    if timed_better(t0, t1):                        # (surer, but timed off the voice)
                        row["shift_refused"] = (best[1], t0, t1)
                    else:
                        row.update(lines=best[3], shift=best[1], words=best[2], sure=best[0])
        row.update(timing(row["lines"], row["words"], ends))
        out.append(row)
    return ranked(out)


def leads(lines: list, words: list | None) -> tuple[float | None, int]:
    """How early lyrics' time tags are: the median (s) of where the aligner put each line's first word less the
    line's tag, over the first words it is sure of (SURE), and how many those are; (None, 0) with none. On
    the voice about LEAD_S."""
    d = [float(w["t"]) - float(lines[w["line"]][0]) for w in words or []
         if w.get("k") == 0 and float(w.get("score", 0.0)) >= SURE and isinstance(w.get("line"), int)
         and 0 <= w["line"] < len(lines)]
    return (round(float(np.median(d)), 3), len(d)) if d else (None, 0)


def timing(lines: list, words: list | None, ends) -> dict:
    """How lyrics timed `lines` sit on the voice: {"lead", "lead_n"} (leads) and {"onset", "onset_n"} (onsets)."""
    (lead, lead_n), (onset, onset_n) = leads(lines, words), onsets(lines, ends)
    return {"lead": lead, "lead_n": lead_n, "onset": onset, "onset_n": onset_n}


def timed_better(a: dict, b: dict) -> bool:
    """Whether lyrics timed as `a` sit clearly closer to the voice than `b` (timing's or compare rows' "lead",
    "lead_n", "onset", "onset_n"): by their first words' lead, LEAD_BETTER_S closer to LEAD_S and at most
    LEAD_RATIO as far, where each has LEAD_MIN of them; else by where the voice comes in (onset_better)."""
    la, lb = a.get("lead"), b.get("lead")
    if la is None or lb is None or min(a.get("lead_n", 0), b.get("lead_n", 0)) < LEAD_MIN:
        return onset_better((a.get("onset"), a.get("onset_n", 0)), (b.get("onset"), b.get("onset_n", 0)))
    ea, eb = abs(la - LEAD_S), abs(lb - LEAD_S)
    return ea <= eb - LEAD_BETTER_S and ea <= LEAD_RATIO * eb


def timing_error(r: dict) -> float:
    """How far (s) a compare row's tags sit off the voice: its lead's distance from LEAD_S, or with fewer than
    LEAD_MIN sure first words its entrances' median distance; 9 with neither."""
    if r.get("lead") is not None and r.get("lead_n", 0) >= LEAD_MIN:
        return abs(r["lead"] - LEAD_S)
    return float(r["onset"]) if r.get("onset") is not None else 9.0


def timing_words(t: dict) -> str:
    """timing(...) in words, as timed_better judges it."""
    if t.get("lead") is not None and t.get("lead_n", 0) >= LEAD_MIN:
        return f"its lines' first words a median {t['lead']:+.2f} s from their tags ({t['lead_n']} lines; on the voice {LEAD_S:+.2f})"
    if t.get("onset") is not None:
        return f"its tags a median {t['onset']:.2f} s from where the voice comes in ({t['onset_n']} lines)"
    return "no timing measured"


def onsets(lines: list, ends) -> tuple[float | None, int]:
    """How well lyrics' time tags sit on the voice: the median distance (s) from each line's tag to where
    the voice comes in after a pause (`ends`: pause_ends), over the lines with words that have one within
    ONSET_NEAR_S, and how many those are; (None, 0) with none (or no `ends`)."""
    e = np.asarray(ends if ends is not None else [], dtype=float)
    if not len(e):
        return None, 0
    d = []
    for t0, text, _ in lines:
        if WORD.search(text):
            k = float(np.min(np.abs(e - float(t0))))
            if k <= ONSET_NEAR_S:
                d.append(k)
    return (round(float(np.median(d)), 3), len(d)) if d else (None, 0)


def onset_better(a: tuple, b: tuple) -> bool:
    """Whether lyrics timed `a` (onsets: median distance, lines) sit clearly closer to where the voice
    comes in than `b`: ONSET_BETTER_S closer and at most ONSET_RATIO as far, over ONSET_MIN_LINES lines
    in each."""
    if a[0] is None or b[0] is None or min(a[1], b[1]) < ONSET_MIN_LINES:
        return False
    return a[0] <= b[0] - ONSET_BETTER_S and a[0] <= ONSET_RATIO * b[0]


def sung_total(row: dict) -> int:
    """The words of a compare row's lines from the first to the last line the aligner placed words in
    ("sung": lines before or after those, a credit or an outro the voice never sings, are no words
    another file leaves out); all of them when it placed none."""
    placed = [w["line"] for w in row.get("words") or [] if isinstance(w.get("line"), int)]
    if not placed:
        return row["total"]
    lo, hi = min(placed), max(placed)
    return sum(len(line_words(text)) for i, (_, text, _) in enumerate(row["lines"]) if lo <= i <= hi)


def ranked(rows: list[dict]) -> list[dict]:
    """compare's rows best first: by sure words, each charged LEFT_OUT_W for every word the fullest
    file sings more ("sung": sung_total; "rank": what it is ranked by; "left_out": those words), so a
    file that leaves out a chorus or the "oh oh oh" chants wins only when it is clearly surer of the
    words it has, and one that adds lines nobody sings (credits, an outro) gains nothing by them; of
    two that rank the same, the one with fewer words never placed. Of the files ranked within ONSET_CLOSE
    of the best's sure words or ONSET_CLOSE_W of its words (ONSET_CLOSE_MIN at least), that leave out at most
    TIMED_LEFT_OUT words more than it (TIMED_LEFT_OUT_W of its sung words, if more), the one timed clearly
    closer to the voice (timed_better; of several the closest, timing_error) goes first ("timed_better": the
    file it went before): the aligner is often a few words surer of lyrics timed early."""
    for r in rows:
        r["sung"] = sung_total(r)
    most = max((r["sung"] for r in rows), default=0)
    for r in rows:
        r["left_out"] = most - r["sung"]
        r["rank"] = r["sure"] - LEFT_OUT_W * r["left_out"]
    out = sorted(rows, key=lambda r: (-r["rank"], -r["sure"], r["total"] - r["sung"]))
    top = out[0] if out else None
    if top is not None:
        close = max(ONSET_CLOSE_MIN, ONSET_CLOSE * top["sure"], ONSET_CLOSE_W * top["total"])
        more = max(TIMED_LEFT_OUT, TIMED_LEFT_OUT_W * top["sung"])
        near = [r for r in out[1:] if top["rank"] - r["rank"] <= close and r["left_out"] - top["left_out"] <= more
                and timed_better(r, top)]
        alt = min(near, key=timing_error, default=None)
        if alt is not None:
            alt["timed_better"] = top["name"]
            out.remove(alt)
            out.insert(0, alt)
    return out


if __name__ == "__main__":
    import argparse
    import bsmap
    import create_song
    import vocals
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", help="a song folder, or an audio file (then give --lyrics)")
    ap.add_argument("--lyrics", nargs="+", help="timed lyrics (.lrc) to align instead of the song's own: a search result, "
                    "or several to compare (the best is named: the most sure words, less a little for words it leaves out "
                    "that another has). On a song made by create_song "
                    "they are moved as its own lyrics were (its lead-in). A file with no time tags (plain lyrics, "
                    "lrclib's plainLyrics) is timed from the voice first (time_plain)")
    ap.add_argument("--shift", type=float, default=0.0, help="move the lyrics this many seconds later (< 0: earlier) first")
    ap.add_argument("--find-shift", action="store_true", help="first look for the constant shift that lines the lyrics up "
                    "with the voice: the aligner tries the few the voice's loudness scores best (shift_peaks) and the "
                    "surest moved a little, and the surest is kept when the aligner is clearly surer of the words with it")
    ap.add_argument("--summary", action="store_true", help="print only the counts and the notes, not every word")
    ap.add_argument("--save", help="with --lyrics: write them (the best of several) to this file "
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
                print(f"{mmss(w['t'])}  line {w['line']:2d}  {w['word']}  ({w['score']:.2f})")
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
                      + (f"{r['shift']:+.2f} s kept" if r["shift"] else
                         f"none kept ({r['shift_refused'][0]:+.2f} s makes the aligner surer but is timed off the voice: "
                         f"shifted {timing_words(r['shift_refused'][2])}, unshifted {timing_words(r['shift_refused'][1])})"
                         if r.get("shift_refused") else
                         "none kept (the aligner is not clearly surer with any)"))
            else:
                print(f"{label}no other shift to try: they line up with the voice as they are")
        print(f"{label}{r['sure']} words sure, {len(r['words'])} aligned, of {r['total']} words in {len(r['lines'])} lines "
              f"(shift {base[r['name']] + r['shift']:+.2f} s)"
              + (f"; {timing_words(r)}" if r.get("lead") is not None or r.get("onset") is not None else ""))
        for note in create_song.lyrics_timing_notes(r["lines"], duration):
            print(f"{label}note: {note}")
    best = rows[0]
    if len(rows) > 1:
        surest = max(rows, key=lambda r: r["sure"])
        # (only when that is why: a file put first for its timing (timed_better) can go before the surest one
        # leaving out nothing; until 1.9.0 this line then said it left out 0 words)
        if surest is not best and surest["name"] != best.get("timed_better") and surest["left_out"] > best["left_out"]:
            print(f"{Path(surest['name']).name} has the most sure words ({surest['sure']}) but leaves out "
                  f"{surest['left_out']} words the fullest file sings (lines or chants): not taken")
        if best.get("timed_better"):
            other = next(r for r in rows if r["name"] == best["timed_better"])
            print(f"{Path(other['name']).name} has {other['sure']} words sure, about as many, but is timed off the voice "
                  f"({timing_words(other)}; this one {timing_words(best)}): not taken")
        print(f"best: {Path(best['name']).name} ({best['sure']} words sure of {best['total']})"
              + ("; its notes say where its times are wrong there: leave those lines out"
                 if create_song.lyrics_timing_notes(best["lines"], duration) else ""))
    if args.save:
        own = base[best["name"]] + best["shift"] - to_source
        text = timed_text.get(best["name"]) or Path(best["name"]).read_text(encoding="utf-8-sig")
        Path(args.save).write_text(create_song.move_lrc(text, lambda t: None if t + own < 0 else t + own), encoding="utf-8")
        print(f"saved {args.save}" + (f" from {Path(best['name']).name}" if len(rows) > 1 else "")
              + f" (times moved {own:+.2f} s)")
