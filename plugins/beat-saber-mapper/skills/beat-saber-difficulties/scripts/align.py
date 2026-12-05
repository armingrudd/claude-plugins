"""When each lyric word is sung: the song's timed lyrics aligned to its separated voice.

Optional: needs PyTorch with torchaudio (as for vocals.py) and downloads Meta's MMS forced-
alignment model once (about 1.2 GB). Without them word_times() returns None and the generator
places the hook by its sound alone.

    python align.py "<song folder>"        # print every lyric word with the time it is sung
    python align.py "<song folder or audio file>" --lyrics <file.lrc> [<file.lrc> ...] [--shift S | --find-shift] [--summary] [--save out.lrc]
        # other timed lyrics files (search results to compare): for each, how many of its words the
        # aligner is sure of and notes on badly timed lines (crammed or squeezed times), and with
        # several, which one has the most sure words; --find-shift first looks for the constant
        # shift that lines its lines up with the voice (a version a few seconds longer) and keeps it
        # only when the aligner is clearly surer of the words with it (on rap, where the voice never
        # stops, the voice's loudness alone often points to a wrong shift); --save writes the file
        # (the best of several) with the shift kept applied. Lyrics given with --lyrics are timed to
        # the recording the song was made from (as lrclib times them): on a song folder they are
        # moved by its audio prep (create_song's lead-in, swap_audio.py --lead-in) as its own
        # lyrics were.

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
SURE = 0.45          # a word aligned this surely counts as sure (as the build report counts them)
SHIFT_SPAN_S = 8.0   # find_shift looks this far either way
SHIFT_GAIN = 1.1     # ... and its shift is kept when the aligner is sure of this many times the words with it ...
SHIFT_MORE = 5       # ... and this many more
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
    """Where the word times of this voice and these lyrics are kept. The key holds the voice file's
    own checksum: a voice separated again (by another model) keeps its file name, and its words are
    aligned again."""
    import vocals
    p = Path(voice_path)
    try:
        crc = vocals._crc(p)
    except OSError:
        crc = ""
    h = hashlib.sha1(json.dumps([p.name, crc, lyrics], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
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


def find_shift(voice_path: Path, lyrics: list, span: float = SHIFT_SPAN_S, step: float = 0.02) -> tuple[float, float]:
    """The constant shift (s, -span..+span) that lines the lyrics up best with the separated voice,
    and its score (0..2): the share of line starts where the voice comes in (louder within a quarter
    second after the start than just before it) plus the share of lines the voice sings over. Cheap
    (no aligner), for a lyrics file timed to another edit of the song (a longer intro): check the
    shift it finds with word_times."""
    y, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    v = y.mean(axis=1)
    hop = max(1, int(sr * 0.01))
    n = len(v) // hop
    if n < 100 or not lyrics:
        return 0.0, 0.0
    db = 20 * np.log10(np.sqrt((v[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-6)
    sings = db > (np.median(db[db > -80]) - 6) if (db > -80).any() else np.zeros(n, dtype=bool)
    starts = [t0 for t0, _, _ in lyrics]
    ends = [lyrics[i + 1][0] if i + 1 < len(lyrics) else t1 for i, (_, _, t1) in enumerate(lyrics)]
    best = (0.0, -1.0)
    for off in np.arange(-span, span + 1e-9, step):
        hits = over = 0
        for t, e in zip(starts, ends):
            k = int(round((t + off) / 0.01))
            if k < 30 or k + 60 >= n:
                continue
            if db[k:k + 25].max() - db[k - 30:k - 5].mean() > 6 or (sings[k:k + 25].any() and not sings[k - 30:k - 5].any()):
                hits += 1
            over += sings[k:max(k + 1, min(int(round((e + off) / 0.01)), n))].mean() > 0.4
        score = (hits + over) / len(starts)
        if score > best[1] + 1e-9 or (abs(score - best[1]) <= 1e-9 and abs(off) < abs(best[0])):
            best = (round(float(off), 2), score)
    return best


def shifted(lyrics: list, s: float) -> list:
    """The lines moved s seconds later (< 0: earlier); a line that would start before 0 goes."""
    return [(t0 + s, text, t1 + s) for t0, text, t1 in lyrics if t0 + s >= 0] if s else list(lyrics)


def sure_count(words: list | None) -> int:
    return sum(1 for w in words or [] if w["score"] >= SURE)


def compare(voice_path: Path, cands: list, find: bool = False, align=None) -> list[dict] | None:
    """Timed lyrics candidates (search results) against the separated voice: cands [(name, lines)].
    For each {"name", "lines" (as aligned), "shift" (the constant shift kept), "words" (word_times),
    "sure", "total" (words the aligner can read)}; with find, also "found" (find_shift's shift, by
    the voice's loudness), "score"/"score0" (its loudness score with and without it), "sure0" and
    "sure_found" (the sure words without and with it). A found shift is kept only when the aligner
    is sure of SHIFT_GAIN times the words with it, and SHIFT_MORE more: where the voice never stops
    (rap) its loudness can point anywhere. Returns them best first (most sure words), None without
    the aligner. align(voice_path, lines): the aligner (word_times; a stand-in in the self-test)."""
    align = align or word_times
    out = []
    for name, lines in cands:
        ws = align(voice_path, lines)
        if ws is None:
            return None
        row = {"name": name, "lines": lines, "shift": 0.0, "words": ws, "sure": sure_count(ws),
               "total": sum(1 for _, text, _ in lines for w in WORD.findall(text) if romanize(w))}
        if find:
            f, score = find_shift(voice_path, lines)
            row.update(found=f, score=score, score0=find_shift(voice_path, lines, span=0.0)[1], sure0=row["sure"])
            if abs(f) >= 0.05:
                moved = shifted(lines, f)
                ws2 = align(voice_path, moved)
                row["sure_found"] = sure_count(ws2)
                if row["sure_found"] >= SHIFT_GAIN * row["sure"] + SHIFT_MORE:
                    row.update(lines=moved, shift=f, words=ws2, sure=row["sure_found"])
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
                    "they are moved as its own lyrics were (its lead-in)")
    ap.add_argument("--shift", type=float, default=0.0, help="move the lyrics this many seconds later (< 0: earlier) first")
    ap.add_argument("--find-shift", action="store_true", help="first look for the constant shift that lines the lyrics up "
                    "with the voice (find_shift, by the voice's loudness), and keep it when the aligner is clearly surer of "
                    "the words with it")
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
    cands, base = [], {}
    for f in files:
        lyr = create_song.song_lyrics(arg if f is None else None, f)
        if lyr is None:
            print(f"{f or arg.name}: no timed lines")
            continue
        base[f] = args.shift + (create_song.lyrics_shift(arg, f) if arg.is_dir() else 0.0)
        cands.append((f, shifted(lyr, base[f])))
    if not cands:
        sys.exit("needs timed lyrics (the song's .bsmapper/lyrics.lrc, or --lyrics)")
    duration = sf.info(str(audio)).duration
    vp = vocals.stem_path(audio) if available() else None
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
            line = (f"{label}best constant shift by the voice's loudness {r['found']:+.2f} s (score {r['score']:.2f} of 2; "
                    f"unshifted {r['score0']:.2f})")
            if "sure_found" in r:
                line += (f": {r['sure_found']} words sure with it, {r['sure0']} without, "
                         + ("kept" if r["shift"] else "not kept (the aligner is not clearly surer with it)"))
            print(line)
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
        Path(args.save).write_text(create_song.move_lrc(Path(best["name"]).read_text(encoding="utf-8-sig"),
                                                        lambda t: None if t + own < 0 else t + own), encoding="utf-8")
        print(f"saved {args.save}" + (f" from {Path(best['name']).name}" if len(rows) > 1 else "")
              + f" (times moved {own:+.2f} s)")
