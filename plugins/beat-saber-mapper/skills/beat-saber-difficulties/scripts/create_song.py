"""Make a complete Beat Saber custom song from an audio file alone, or add audio-based
levels to a song that already exists.

Usage:
    python create_song.py <audio file> --out <CustomLevels folder>
        [--difficulties Easy,Normal,Hard,Expert,ExpertPlus] [--title T] [--artist A]
        [--bpm 120] [--seed 1] [--dry-run]
    python create_song.py --into "<existing song folder>" [--difficulties Easy,Normal] [--dry-run]

Steps:
  1. Read the audio (ogg/egg, mp3, wav, flac). Find the tempo, every beat and where the
     bars start (with --into: the beat grid the human mapper already set is used).
  2. Build every requested level on its own from the audio (placement.py): a steady rhythm
     that follows the bars and the loud/quiet parts, the song's own moves (a moves file kept
     with the song, see --moves; else general moves for its type of music) mixed with
     idioms from human maps, two-hand hits on the strongest beats.
  3. Add arcs, chains, bombs and walls where they fit (elements.py), a lightshow for the song's environment,
     a cover image (the art embedded in the audio file, else a gradient), and write Info.dat + song.egg.

Output folder: "<Artist> - <Title> (generated)"; with --into the new levels are added to
the song (restore.py undoes it). Nothing else is touched.

File format (--format): a new song's default is the newest the installed Beat Saber reads (game.py):
v4 from 1.34.5 (Info.dat v4, AudioData.dat, one shared lightshow file; the song list shows its
length), v3 from 1.20 (Info.dat v2 + v3 level files: arcs and chains), v2 before (no arcs or
chains: the format has none). When the game's version cannot be found the script stops with exit
code 3: ask the user, then pass --format (or --game). Levels added with --into follow the song:
a v4 song takes v4 levels, an older song v3 (or v2 if asked).
"""
from __future__ import annotations

import argparse
import bisect
import json
import random
import re
import shutil
import struct
import sys
import unicodedata
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np
import soundfile as sf

import audio as A  # noqa: E402
import look as LK  # noqa: E402
import words as LW  # noqa: E402
from bsmap import (DIFF_RANK, DIFF_SHOWN, DIFFS, GENERATED_LABEL, NJS_RANGE, Level, Note, Song,  # noqa: E402
                   jump_for_speed, njs_in_range, offset_for_reaction, reaction_in_range)
from generate import (choose_swings, load_stats, njs_of_next_easier, njs_of_next_harder, plan_notes, q,  # noqa: E402
                      targets_for, tidy_notes)
from metrics import level_metrics  # noqa: E402
from placement import bar_phase, beat_division, build_level, load_library, mmss, music_bar  # noqa: E402


MOVES_FILE = "moves.json"      # a song's own moves live with the song: <song folder>/.bsmapper/moves.json
MUSIC_TYPE_FILE = "music_type.txt"   # the type of music the song's levels were built as, kept with the song
INSTRUMENTAL_FILE = "instrumental"   # (its being there) the song was made with --instrumental
MUSIC_TYPES = ("pop", "rock", "hiphop", "four_on_floor", "ballad")


def song_music_type(folder: Path | None, given: str | None = None) -> str | None:
    """The type of music a song's levels are built as: the one given (--music-type), else the one
    its levels were built as before (kept in .bsmapper: set then, or measured), else None: measured
    from the audio."""
    if given:
        return given
    p = Path(folder) / ".bsmapper" / MUSIC_TYPE_FILE if folder else None
    try:
        t = p.read_text(encoding="utf-8").strip() if p is not None and p.exists() else ""
    except OSError:
        t = ""
    return t if t in MUSIC_TYPES else None


def song_instrumental(folder: Path | None, given: bool = False) -> bool:
    """Is the song an instrumental (--instrumental now, or when its levels were made before)?"""
    return bool(given) or bool(folder and (Path(folder) / ".bsmapper" / INSTRUMENTAL_FILE).exists())


def save_song_instrumental(folder: Path) -> None:
    """Keep --instrumental with the song, so levels made later follow its lead the same way."""
    (Path(folder) / ".bsmapper").mkdir(exist_ok=True)
    (Path(folder) / ".bsmapper" / INSTRUMENTAL_FILE).write_text("no singing: the separated voice is an instrument\n",
                                                                encoding="utf-8")


def keep_given_marks(folder: Path, args) -> str:
    """--into with no level to build (every difficulty exists): the type of music (--music-type) and
    --instrumental given are kept with the song all the same, as SKILL.md has --into --music-type set it
    for a song already in the library; what was kept, "" when nothing (or with --dry-run). Until 1.9.1
    they were kept only with levels built, and such a song kept nothing."""
    if getattr(args, "dry_run", False):
        return ""
    kept = []
    if getattr(args, "music_type", None) in MUSIC_TYPES:
        save_song_music_type(folder, args.music_type)
        kept.append(f"the music type {args.music_type}")
    if getattr(args, "instrumental", False):
        save_song_instrumental(folder)
        kept.append("instrumental")
    return " and ".join(kept)


def save_song_music_type(folder: Path, music_type: str | None) -> None:
    """Keep the type of music the song's levels were built as with the song (set with --music-type,
    or measured), so levels made later (--into, ladder.py, swap_audio.py) are built as the same type,
    whatever a later version of the plugin would measure."""
    if music_type not in MUSIC_TYPES:
        return
    (Path(folder) / ".bsmapper").mkdir(exist_ok=True)
    (Path(folder) / ".bsmapper" / MUSIC_TYPE_FILE).write_text(music_type + "\n", encoding="utf-8")


PICKUP_FLIP = 0.1   # a first word sung this near the middle between two beats (a share of the beat) is marked '^'


def words_report(choreo: dict | None, sections: list, beats=None) -> list[str] | None:
    """The report's moves_on_words: for each section of the moves file danced on its words, where the
    lyrics sing them (m:ss, '~' where the word aligner did not place the first word and the line's
    time tags did; '^' where it is sung about half a beat from a beat, PICKUP_FLIP: a pickup, whose
    dance starts on the nearer beat as the word's exact time decides, a beat early or late at one place
    and not the next), or that they are never sung (the moves are then danced nowhere: song-moves.md,
    Sections). beats: the level's beat times."""
    bts = [float(b) for b in beats] if beats is not None else []

    def mark(t: float) -> str:
        i = bisect.bisect_left(bts, t)
        if not 0 < i < len(bts) or bts[i] <= bts[i - 1]:
            return ""
        return "^" if abs((t - bts[i - 1]) / (bts[i] - bts[i - 1]) - 0.5) <= PICKUP_FLIP else ""
    out = []
    for sid, sec in enumerate((choreo or {}).get("sections") or []):
        if not isinstance(sec, dict) or not sec.get("words"):
            continue
        at = [s_ for s_ in sections if s_.get("sid") == sid]
        where = ", ".join(("" if s_["sure"] else "~") + mark(float(s_["anchor"]))
                          + f"{int(s_['anchor'] // 60)}:{s_['anchor'] % 60:05.2f}" for s_ in at)
        left = ", ".join(str(v) for v in sec.get("except") or []) if isinstance(sec.get("except"), list) else ""
        out.append(f'"{sec["words"]}" ({"+".join(sec.get("figures") or [])}): '
                   + (f"danced at {where}" if at else "not found in the lyrics: not danced")
                   + (f" (left out near {left})" if left else ""))
    return out or None


def song_moves(folder: Path | None, path: str | None = None) -> dict | None:
    """The song's own moves: the file given with --moves, else the one saved with the song.
    Moves belong to one song, so they are kept in that song's folder; the skill itself ships
    none (see references/song-moves.md for how to write them). None = use general moves."""
    p = Path(path) if path else (Path(folder) / ".bsmapper" / MOVES_FILE if folder else None)
    if p is None or not p.exists():
        if path:
            sys.exit(f"No moves file at {path}")
        return None
    import figures as FG
    try:
        c = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(c, dict):
            raise ValueError("the file is not an object of figures and sections (or of move_defs)")
        if c.get("figures"):
            # (version 2: figures of poses on counts, and the parts of the song they are danced in)
            found = FG.check_moves(c)
            errs = [e for e in found if not FG.is_note(e)]
            assert not errs, "; ".join(errs)
            notes = [e for e in found if FG.is_note(e)]
        else:
            defs = c["move_defs"]
            assert isinstance(defs, dict) and defs, "move_defs is empty"
            for name, mv in defs.items():
                assert mv.get("steps"), f"move {name!r} has no steps"
                for step in mv["steps"]:
                    assert step and set(step) <= {"L", "R"}, f"move {name!r}: a step needs L and/or R"
                    for x, y, d in step.values():
                        assert 0 <= x <= 3 and 0 <= y <= 2 and 0 <= d <= 7, f"move {name!r}: lane 0-3, row 0-2, direction 0-7"
            notes = move_flow_notes(defs)
    except (KeyError, ValueError, TypeError, AttributeError, AssertionError) as e:
        # (until 1.9.1 a file of the wrong shape, a list for the whole file or an old-style move or step that is
        # no object, stopped with a Python error)
        sys.exit(f"{p} is not a usable moves file ({e}). See references/song-moves.md for the format.")
    c["file"] = "this song's own moves"
    c["notes"] = notes
    return c


def move_flow_notes(defs: dict) -> list[str]:
    """What keeps a move from flowing: within one move a hand should swing back and forth
    (forehand, backhand, forehand...). The generator bends such steps anyway; these notes say
    which moves to redesign. (A hand going down and up on one spot is fine: it flows.)"""
    from bsmap import swing_parity
    notes = []
    for name, mv in defs.items():
        for hand, c in (("L", 0), ("R", 1)):
            seq = [st[hand] for st in mv["steps"] if hand in st]
            for (x0, y0, d0), (x1, y1, d1) in zip(seq, seq[1:]):
                if swing_parity(c, d0) == swing_parity(c, d1):
                    notes.append(f"{name}: the {'left' if c == 0 else 'right'} hand swings the same way twice in a row")
                    break
    return notes


LYRICS_FILE = "lyrics.lrc"
LYRIC_MOVES_FILE = "lyrics_on_voice.json"   # where the build found the lyrics' lines are sung (align.on_voice)
# a timed line: its time tags (one or more: "[00:12.00][00:45.50]" is that line sung at both) and its words;
# a tag is [mm:ss], [mm:ss.xx], [mm:ss:xx] or [h:mm:ss.xx]; an enhanced lrc's word times ("<00:12.40>") inside
# the line are no words (until 1.9.0 only a line's first tag was read, the others left in its words, and
# [mm:ss:xx] not at all; until 1.9.1 a line tagged with hours was left out)
_LRC_TIME = r"(?:(?P<h>\d+):(?=\d+:\d+\.\d))?(?P<m>\d+):(?P<s>\d+)(?:[.:](?P<f>\d+))?"
LRC_LINE = re.compile(r"((?:\[(?:\d+:(?=\d+:\d+\.\d))?\d+:\d+(?:[.:]\d+)?\]\s*)+)(.*)")
LRC_TAG = re.compile(r"\[" + _LRC_TIME + r"\]")
LRC_WORD_TAG = re.compile(r"<" + _LRC_TIME + r">")
# the file's [offset:+/-ms]: every time in it that many milliseconds earlier (later when below 0)
LRC_OFFSET = re.compile(r"^\s*\[offset:\s*([+-]?\d+)\s*\]\s*$", re.I)


def lrc_seconds(m) -> float:
    """A time tag's time (LRC_TAG's or LRC_WORD_TAG's match) in seconds."""
    h, frac = m.group("h"), m.group("f")
    return (int(h) * 3600 if h else 0) + int(m.group("m")) * 60 + int(m.group("s")) + (int(frac) / 10 ** len(frac) if frac else 0.0)


def lrc_offset(rows: list[str]) -> float:
    """How much earlier than its tags an lrc file's lines are sung (its [offset:ms] row, in seconds; 0 without)."""
    for raw in rows:
        m = LRC_OFFSET.match(raw)
        if m:
            return int(m.group(1)) / 1000.0
    return 0.0


def lrc_rows(rows: list[str]) -> list[tuple[float, str]]:
    """The timed lines of an lrc file's rows: (time s, words), one for each of a line's time tags (its
    [offset:] taken off them: until 1.9.1 it was left out), its word times taken out (the words as
    plain_letters reads them)."""
    off = lrc_offset(rows)
    out = []
    for raw in rows:
        m = LRC_LINE.match(raw.strip())
        if m:
            text = plain_letters(LRC_WORD_TAG.sub("", m.group(2))).strip()
            out += [(max(0.0, lrc_seconds(tm) - off), text) for tm in LRC_TAG.finditer(m.group(1))]
    return out
# letters written as their presentation forms (the shape a letter takes at the start, middle or end
# of a word, or a ligature, kept as a character of its own by some lyric files) and full-width
# Latin: the word aligner and the hook search know the letters themselves, so they are read as those
PRESENTATION_FORMS = re.compile("[\ufb00-\ufdff\ufe70-\ufefe\uff01-\uff5e]+")


def plain_letters(text: str) -> str:
    """A lyric line with its presentation forms read as the letters they show (NFKC on them only)."""
    return PRESENTATION_FORMS.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)


class Lyrics(list):
    """Timed lyric lines [(start s, line, end s), ...], with the section labels the file had
    (`labels`: [(time s, label)]; the lines pause there, unwritten_singing reads them). Plain lyrics
    (a file with no time tags) have no lines yet: `plain` holds their sung lines, in order, for
    build_levels to time from the separated voice (time_plain_lyrics)."""

    def __init__(self, lines=(), labels=(), plain: list[str] | None = None):
        super().__init__(lines)
        self.labels = list(labels)
        self.plain = plain


# a repeat mark at a plain line's end ("x2", "(x3)", "×2"): the line is sung that many times
REPEAT_MARK = re.compile(r"(?:\s+|\s*[(\[]\s*)(?:[x×]\s*(\d{1,2})|(\d{1,2})\s*[x×])\s*[)\]]?\s*$", re.I)
REPEAT_MAX = 8


def plain_lyrics(rows: list[str]) -> list[str]:
    """The sung lines of plain lyrics (lines of words with no time tags), in order: a section label
    ("Chorus x2"), a note wholly in square brackets ("[Verse 1]", "[ar:...]") and an empty line are no
    lines, translations in brackets go as in clean_lyrics, and a line ending in a repeat mark ("x2")
    is sung that many times."""
    out = []
    for raw in rows:
        text = plain_letters(raw).strip()
        if not text or SECTION_LABEL.match(text) or BRACKET_NOTE.fullmatch(text):
            continue
        m = REPEAT_MARK.search(text)
        n = 1
        if m and text[:m.start()].strip() and re.search(r"[^\W\d_]", text[:m.start()]):
            n, text = max(1, min(REPEAT_MAX, int(m.group(1) or m.group(2)))), text[:m.start()].strip()
        out += [text] * n
    return [text for _, text in clean_lyrics([(0.0, t) for t in out]) if text and WORDS.search(text)]


WORDS = re.compile(r"[^\W\d_]")


def is_plain(path: str | Path | None) -> bool:
    """A lyrics file with words and no time tag (lrclib's plainLyrics): timed from the voice."""
    if not path or not Path(path).exists():
        return False
    rows = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return not any(LRC_LINE.match(r.strip()) for r in rows) and bool(plain_lyrics(rows))


def song_lyrics(folder: Path | None, path: str | None = None, on_voice: bool = False) -> Lyrics | None:
    """The song's timed lyrics: the .lrc file given with --lyrics, else the one saved with the
    song. [(start s, line, end s), ...] of the lines that have words; a line ends where the next
    time tag starts (an empty one marks a pause), at most 10 s on. None when there are none. A
    file given with --lyrics with no time tags at all is plain lyrics: Lyrics with no lines and its
    sung lines in `plain` (plain_lyrics), timed later from the separated voice. on_voice: the saved
    lyrics with their lines where the build found them sung (lyric_moves_of; the tools that judge a
    level by the lyrics read them so)."""
    p = Path(path) if path else (Path(folder) / ".bsmapper" / LYRICS_FILE if folder else None)
    if p is None or not p.exists():
        if path:
            sys.exit(f"No lyrics file at {path}")
        return None
    rows = p.read_text(encoding="utf-8-sig").splitlines()
    tags = lrc_rows(rows)
    if not tags and path:
        plain = plain_lyrics(rows)
        return Lyrics([], [], plain) if plain else None
    tags.sort(key=lambda x: x[0])                          # (in the file's order at one time)
    labels = [(t, text) for t, text in tags if text and SECTION_LABEL.match(text)]
    tags = one_per_tag(clean_lyrics(tags))
    lines = [(t, text, min(tags[i + 1][0] if i + 1 < len(tags) else t + 10.0, t + 10.0))
             for i, (t, text) in enumerate(tags) if text]
    if lines and on_voice and folder and not path:
        lines = lyric_moves_of(Path(folder), lines)
    return Lyrics(lines, labels) if lines else None


def one_per_tag(tags: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Of the rows an lrc file has at one time, the first that is sung (a bilingual file's line, before its
    translation under the same tag), else a pause: tags sorted by time, in the file's order at each. Until
    1.9.1 every one was kept, sorted by its words, and all but the last were lines of no length."""
    out: list[tuple[float, str]] = []
    for t, text in tags:
        if out and abs(out[-1][0] - t) < 1e-6:
            if text and not out[-1][1]:
                out[-1] = (t, text)
            continue
        out.append((t, text))
    return out


def lyric_moves_of(folder: Path, lines: list) -> list:
    """The song's saved lyric lines moved where its last build found them sung (.bsmapper's
    LYRIC_MOVES_FILE, written by save_lyric_moves): a line moves when the file names it (its time
    tag and its words), so a file left from other lyrics moves nothing."""
    p = Path(folder) / ".bsmapper" / LYRIC_MOVES_FILE
    try:
        got = json.loads(p.read_text(encoding="utf-8")).get("lines") or [] if p.exists() else []
    except Exception:
        got = []
    if not got:
        return lines
    by = {(round(float(x["t"]), 2), x["text"]): float(x["to"]) for x in got if "t" in x and "to" in x and "text" in x}
    ends = {(round(float(x["t"]), 2), x["text"]): float(x["end"]) for x in got if "t" in x and "end" in x and "text" in x}
    starts = [by.get((round(float(t0), 2), text), float(t0)) for t0, text, _ in lines]
    for i in range(1, len(starts)):                        # (never before the line before it)
        starts[i] = max(starts[i], starts[i - 1] + 0.05)
    out = []
    for i, (t0, text, t1) in enumerate(lines):
        nxt = lines[i + 1][0] if i + 1 < len(lines) else None
        if (round(float(t0), 2), text) in ends:             # (ended where the voice stops: align.voice_stops)
            end = ends[(round(float(t0), 2), text)]
            if nxt is not None:
                end = min(end, starts[i + 1])
        elif nxt is not None and float(t1) >= float(nxt) - 1e-6:
            end = starts[i + 1]
        else:
            end = float(t1) + starts[i] - float(t0)
            if nxt is not None:
                end = min(end, starts[i + 1])
        out.append((starts[i], text, max(end, starts[i] + 0.1)))
    return out


def save_lyric_moves(folder: Path, a) -> None:
    """Where the build found the lyrics' lines sung (a.lyric_moves: [(the line's time as given, its
    words, where it is sung)], from align.on_voice), kept with the song for the tools that judge its
    levels by the lyrics (song_lyrics(on_voice=True)), each line by its time tag in the song's saved
    lyrics (lyrics the build moved by its audio's lead-in, fix_saved_lyrics_timing: every line, moved
    by that too). When the words were not aligned, only that move; with neither, no file (one left by
    an earlier build is taken away: the levels were not built on its lines)."""
    moves = getattr(a, "lyric_moves", None)
    back = float(getattr(a, "lyrics_moved_by", 0.0) or 0.0)
    if moves is None and back and getattr(a, "lyrics", None):
        moves = [(t0, text, t0) for t0, text, _ in a.lyrics]
    p = Path(folder) / ".bsmapper" / LYRIC_MOVES_FILE
    if moves is None:
        if p.exists():
            p.unlink()
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"about": "where the build found the lyrics' lines sung (by the word aligner); "
                                      "lyrics.lrc stays as given",
                             "lines": [{"t": round(float(t) - back, 2), "text": text, "to": round(float(to), 3),
                                        **({"end": round(float(rest[0]), 3)} if rest else {})}
                                       for t, text, to, *rest in moves]}, indent=1, ensure_ascii=False), encoding="utf-8")


# a label word followed only by a number, "x2", "part 2" or a ": who sings" note, never a sung line
SECTION_LABEL = re.compile(r"(?i)^\W*(?:chorus|chrous|verse|pre-?chorus|bridge|intro|outro|hook|refrain|repeat|instrumental)\b"
                           r"(?:\W*(?:\d+|[ivx]+|part\s*\d+|[x×]\s*\d+)\b)*\s*(?::.*)?\W*$|^\W*[x×]\s*\d+\W*$")
# a level built busier (density catch-up, an even ladder, --pace) gets faster notes too, but at
# most the next level's base speed (generate.NJS_BASE), so a busier level may match the level
# above but never pass it; Easy stays at 10 like every official Easy map, Expert+ up to 20 (the
# 90th percentile of human maps)
NJS_CAP = {d: hi for d, (_, hi) in NJS_RANGE.items()}   # (the top of each difficulty's range: bsmap.NJS_RANGE)
TRANSLATED_SHARE = 0.25  # this share of the lines ending in a bracketed phrase of 3+ words: those are translations
BRACKET_NOTE = re.compile(r"\[[^\[\]]*\]")    # a line that is only this is a note about the song, not sung


def clean_lyrics(tags: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """What is sung, not notes about it: a section label ("Chorus x2") and a note wholly in square
    brackets ("[Music]", as captions write it in any language) become a pause (the singing a
    label stands for is found from the voice: unwritten_singing), and when
    most lines end in a bracketed phrase of three words or more, those are translations (a sung
    echo, "(oh, yeah)", is short and comes now and then) and go. The time tags stay.
    A line that is nothing but a bracketed phrase is a backing vocal sung on its own (a chorus
    answering the lead), and one word sung over and over ("(go, go, go, go)") is an echo:
    neither is a translation, they stay and do not count towards the share."""
    out = [(t, "" if SECTION_LABEL.match(text) or BRACKET_NOTE.fullmatch(text.strip()) else text) for t, text in tags]
    sung = [text for _, text in out if text]
    tail = re.compile(r"\s*\(([^()]*)\)\s*$")

    def translated(text: str) -> bool:
        m = tail.search(text)
        if not m or not text[:m.start()].strip():
            return False
        return len({w.lower() for w in re.findall(LW.WORD_PLAIN_PAT, m.group(1))}) >= 3

    long_tail = [x for x in sung if translated(x)]
    lead = [x for x in sung if (m := tail.search(x)) is None or x[:m.start()].strip()]   # (not wholly in brackets)
    if lead and len(long_tail) >= TRANSLATED_SHARE * len(lead):
        out = [(t, tail.sub("", text).strip() if translated(text) else text) for t, text in out]
    return out


def save_song_lyrics(folder: Path, path: str, shift_s: float = 0.0, a=None) -> None:
    """Keep the lyrics given with --lyrics in the song's folder; with shift_s (the song's audio was
    padded or cut at the start: prepare_audio), every time tag moved by it, so they fit song.egg.
    Plain lyrics (no time tags) are kept as build_levels timed them from the voice of the song's
    audio (a.plain_timed: on song.egg already), or not at all when they could not be timed."""
    dst = Path(folder) / ".bsmapper" / LYRICS_FILE
    if is_plain(path):
        got = getattr(a, "plain_timed", None)
        if got and got.get("lines"):
            import align
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(align.plain_lrc(got), encoding="utf-8")
        return
    if Path(path).resolve() == dst.resolve() and not shift_s:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not shift_s:
        shutil.copy2(path, dst)
        return
    dst.write_text(move_lrc(Path(path).read_text(encoding="utf-8-sig"), lambda t: t + shift_s), encoding="utf-8")


def move_lrc(text: str, f) -> str:
    """LRC text with every time tag moved to f(the time it is sung at, in seconds: its [offset:] taken off) (at 0
    at the earliest), written [mm:ss.xx], its word times (<mm:ss.xx>) too, and no [offset:] row (the times are
    the sung ones now); a tag f gives None for goes, and a line whose tags all went goes with it. (Until 1.9.1
    the offset was neither taken off nor dropped.)"""
    rows = text.splitlines()
    off = lrc_offset(rows)

    def at(m, o: str, c: str):
        t = f(lrc_seconds(m) - off)
        if t is None:
            return ""
        t = round(max(0.0, t), 2)
        return f"{o}{int(t // 60):02d}:{t - 60 * int(t // 60):05.2f}{c}"
    out = []
    for ln in rows:
        if LRC_OFFSET.match(ln):
            continue
        moved = LRC_WORD_TAG.sub(lambda m: at(m, "<", ">"), LRC_TAG.sub(lambda m: at(m, "[", "]"), ln))
        if not LRC_TAG.search(ln) or LRC_TAG.search(moved):
            out.append(moved)
    return "\n".join(out) + "\n"


def audio_prep_shift(folder: Path) -> float:
    """How much later everything sounds in a song's audio than in the recording it was made from:
    its audio prep's shift_s (create_song's lead-in or trim, swap_audio.py --lead-in); 0 without one."""
    p = Path(folder) / ".bsmapper" / "audio_prep.json"
    try:
        return float(json.loads(p.read_text(encoding="utf-8")).get("shift_s", 0.0) or 0.0) if p.exists() else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def lyrics_shift(folder: Path, path: str | None) -> float:
    """How far lyrics given with --lyrics move onto a song's audio: they are timed to the recording
    the song was made from (lrclib's timing), so by audio_prep_shift; the song's own saved lyrics are
    on its audio already, and another song's saved lyrics on that song's (saved_on_audio)."""
    if not path or Path(path).resolve() == (Path(folder) / ".bsmapper" / LYRICS_FILE).resolve():
        return 0.0
    return audio_prep_shift(folder) - saved_on_audio(path)


def saved_on_audio(path: str | None) -> float:
    """How much later than the recording a file given with --moves or --lyrics is timed: a song's saved
    copy (its folder's .bsmapper, as save_song_moves and save_song_lyrics keep them) is on that song's
    audio, its audio_prep_shift later; any other file is timed to the recording (0). Until 1.9.1 a song's
    saved copy given again was moved by the whole shift a second time."""
    if not path:
        return 0.0
    p = Path(path).resolve()
    if p.parent.name != ".bsmapper" or p.name not in (MOVES_FILE, LYRICS_FILE):
        return 0.0
    return audio_prep_shift(p.parent.parent)


def keep_given(work: Path, *paths: str | None) -> list[str | None]:
    """The files given with --moves, --lyrics and --look copied into the work folder as they are now, for
    the new song to keep: --force replaces the song's folder, its .bsmapper too, before they are kept, and
    a file given from there is gone by then (until 1.9.1 the build stopped there, or kept none of it)."""
    out = []
    for n, path in enumerate(paths):
        if path and Path(path).is_file():
            d = Path(work) / "given" / str(n)
            d.mkdir(parents=True, exist_ok=True)
            out.append(str(shutil.copy2(path, d / Path(path).name)))
        else:
            out.append(path)
    return out


# ---------------------------------------------------------------------------
# the audio as the game should play it
# ---------------------------------------------------------------------------
LEAD_IN_S = 2.0          # the music starts this far into the song: the first block never comes as the song starts
                         # (official songs put their first block ~2 s in, padding the start of a song that starts at once)
SILENCE_DB = 50.0        # this far under the song's loud level: silence
HEAD_CUT_SLACK_S = 0.5   # silence at the start longer than the lead-in by more than this is cut down to it
TAIL_KEEP_S = 1.5        # the song ends this long after its music is last heard (HEARD_DB), fading out over it
                         # (official songs end ~1 s after it, at most ~2.6 s; their last block 1.4-6 s before the end)
HEARD_DB = 30.0          # the music is heard while its level over a second lies within this of its body (the level
                         # it holds three quarters of the time): a fade-out, a long ring or a quiet noise after the
                         # last note is cut there, not kept to where it dies away
TAIL_AFTER_LAST_S = 2.0  # a song with levels: its end is never cut closer than this after its last object
END_AFTER_LAST_S = 3.0   # a new song whose levels' last object would come within TAIL_AFTER_LAST_S of its end gets
                         # silence after the music up to this (the ranking criteria ask more than 2 s, the mapping
                         # wiki plans 3-4 s, official levels end ~3.2 s after their last object)
EDGE_DB = -55.0          # a recording whose first or last sample is louder than this (dBFS) starts or stops mid-sound:
FADE_IN_S = 0.002        # ... it fades in this fast (no click after the silent lead-in; the attack stays as it is)
FADE_OUT_S = (1.5, 0.5)  # ... and out over its last 1.5 s when it is cut off loud (CUT_LOUD_DB), else 0.5 s
CUT_LOUD_DB = -40.0
SHORT_TAIL_S = 0.3       # with less silence than this after the music, silence is added up to TAIL_KEEP_S
GRID_LEAD_MIN_S = 0.004  # a new song's beats this close to its levels' grid are on it (grid_lead moves nothing) ...
GRID_CUT_MAX_S = 0.25    # ... and its lead-in loses at most this much to put them on it (the ranking criteria ask 1.5 s
                         # before the first object, the wiki about 2 s: LEAD_IN_S), else it gains
SNAP_S = 0.012           # a tracked beat this close to the grid's beat is put on it (grid_beats)
GRID_BEAT_SOUND_S = 0.03 # the sound a beat's block goes on: the onset this close to the tracked beat (grid_lead
                         # puts the grid's lines where those sounds are, a frame or so off the tracker's beats)
GRID_BEAT_PEAK_S = 0.008 # (beat_sound_phase: the densest place of those sounds in the beat, each counted this wide,
GRID_BEAT_CORE_S = 0.02  # and the mean place of those within this of it: a stretch where the tracker followed another
                         # layer, a bass swelling 60 ms after each kick, pulled a mean of all of them off the kicks)
GRID_ONSET_R = 0.5       # a song's sounds keep to one place in a sixteenth (or a third) of its beat this clearly
GRID_ONSET_WINDOW_S = 15.0   # (1 = every onset there; onset_grid, in each stretch this long): a studio band's, and
                         # fit_tempo_map makes no map where they keep one place (the tracker's wander no drift);
STUDIO_TEMPO_TOL = 0.03  # 16 tracked beats whose spacing (their median) is off the song's beat by more than this
                         # share: at a tempo of their own (studio_beats). In a song whose sounds keep one grid only
                         # an intro or an ending can be (played freely, slowing down): kept as tracked where they
                         # gain or lose STUDIO_DRIFT_BEATS on the grid and land on the music's hits better than its
                         # beats; elsewhere a tracker that rushed or dragged and came back, put on the grid (until
                         # 1.9.0 12 of the library's 132 studio songs kept every tracked beat for one such stretch)
STUDIO_DRIFT_BEATS = 0.5 # (a free intro 0.5-1.8 beats over the part, an ending 1.7; a tracker wavering at the start
                         # 0.0-0.3), and
STUDIO_KEEP = 1.4        # 16 tracked beats whose beats and half beats land on the music's hits this much better
                         # than the grid's there (beat_model.onset_fit): a part off the rest's grid, kept as
                         # tracked (intros recorded 45 ms off it, 1.5-2 times); where the tracker took a drop's
                         # bass swelling after each kick or an outro's hits on the half beats for its beat,
                         # 0.5-0.8 times: those are on the grid (on its beats alone, 1.6-2 times for the outro)
STUDIO_KEEP_FIT = 0.3    # and on clear hits (their mean onset strength there; an ending's few loose notes, 0.18)
STUDIO_PART_S = 0.02     # with the 16 beside them that sit as far off the grid (to this) and land on the hits at
                         # least as well as its: one part (an intro's quieter 16 beats, 1.1-1.3 times)
# A new song whose band drifts from one tempo (no click) gets a tempo map (fit_tempo_map): the music's beat is
# measured over windows of TEMPO_WINDOW beats (TEMPO_HOP apart), each at its own steady tempo, trusted where
# the tracked beats keep to it (TEMPO_JITTER_S) and, where a kick drum is heard (TEMPO_KICK_R), the kick
# keeps to them (TEMPO_KICK_S) ...
TEMPO_WINDOW, TEMPO_HOP = 32, 16
TEMPO_JITTER_S = 0.010
TEMPO_KICK_R = 0.05
TEMPO_KICK_S = 0.030
TEMPO_DRIFT_S = 0.030    # ... where it moves this far against the one tempo's grid, regions of steady tempo keep
TEMPO_TOL_S = 0.008      # ... it this close, each at least TEMPO_MIN_BEATS long (four bars) and changing on a
TEMPO_MIN_BEATS = 16     # bar line, at most TEMPO_STEP faster or slower than the song's tempo; kept when it
TEMPO_STEP = 0.3         # puts TEMPO_GAIN more of the song's sounds (its onsets: where its blocks go) within
TEMPO_GAIN = 0.05        # SNAP_S of the grid's lines than the one tempo (a tracker wandering around a studio
                         # band's steady beat makes a map that follows the tracker, the sounds off its lines)
# (TEMPO_TOL_S: a block goes on a line within ON_LINE_S, and 8 ms leaves room for the analysis's own frame: at 12 ms
# four drifting songs had 57-80% of their sounds on the map's lines, at 8 ms 61-87%, for a region or two more)
# Past the last window music_phase trusts, the tracked beats' tempo there (searched TAIL_NEAR around their own, from
# a bar line up to TAIL_BARS bars on, among the grids that count their clear gaps as counted_regions has it) goes on
# only where the song's onsets stand out at its beats at least TAIL_CLEAR times their mean there and TAIL_GAIN more
# than at the running tempo's beats: the music keeps it. Where nothing does (a fade-out, a quiet outro, a drumless
# coda, the tracked beats off the music's beat) the running tempo goes on. (Ten songs' tails: the three followed came
# to 1.30-2.11 times, 1.34-1.77 times the running tempo's, the drums part agreeing; the seven kept to at most 1.17
# times the running tempo's.)
TAIL_NEAR = 0.04
TAIL_BARS = 4
TAIL_CLEAR = 1.3
TAIL_GAIN = 0.25
# The tempo map's tail and inner stretches are judged on the separated drums part (vocals.parts, a.parts) where the
# song has one and its drums are heard there: louder than DRUMS_HEARD of their usual (their 75th percentile), and that
# at least DRUMS_SONG of the other parts' (the bass's or the other instruments', whichever is louder); else on the
# full mix. (A band's own beat stands out on its drums 1.35-1.6 times where the full mix's voice and synths blur it
# to 0.9-1.25: two songs' stretches that changed tempo were not followed on the mix alone.)
DRUMS_HEARD = 0.3
DRUMS_SONG = 0.2


def silence_edges(y: np.ndarray, sr: int) -> tuple[float, float] | None:
    """Seconds of silence at a recording's start and at its end (y: samples, or samples x
    channels): quieter than SILENCE_DB under its loud level. None when it is too short or silent."""
    mono = y.mean(axis=1) if y.ndim > 1 else y
    hop = max(1, int(0.02 * sr))
    n = len(mono) // hop
    if n < 50:
        return None
    db = 10 * np.log10((mono[:n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    heard = np.nonzero(db > np.percentile(db, 95) - SILENCE_DB)[0]
    if not len(heard):
        return None
    return heard[0] * hop / sr, (len(mono) - (heard[-1] + 1) * hop) / sr


def heard_end(y: np.ndarray, sr: int) -> float | None:
    """Where a recording's music is last heard (seconds): the end of its last second whose level
    lies within HEARD_DB of its body (the 75th percentile of its levels over a second, silence left
    out). A fade-out has faded out of hearing there; a ring or a noise after it is too quiet to
    tell. None when it is too short or silent."""
    mono = y.mean(axis=1) if y.ndim > 1 else y
    hop = max(1, int(0.05 * sr))
    n = len(mono) // hop
    if n < 40:
        return None
    pw = (mono[:n * hop].astype(np.float64).reshape(n, hop) ** 2).mean(axis=1)
    db = 10 * np.log10(np.convolve(pw, np.ones(20) / 20, mode="same") + 1e-12)
    sounding = db[db > db.max() - 60.0]
    if not len(sounding):
        return None
    heard = np.nonzero(db >= float(np.percentile(sounding, 75)) - HEARD_DB)[0]
    return (heard[-1] + 1) * hop / sr if len(heard) else None


def prepare_audio(src: Path, workdir: Path, keep: tuple[float, float] | None = None,
                  beat_s: float | None = None, extra: float = 0.0) -> tuple[Path, dict]:
    """The song's audio as the game should play it: the silence at its start cut down or padded so the
    music begins LEAD_IN_S in, and its end TAIL_KEEP_S after its music is last heard (heard_end): the
    silence after it cut, a quiet tail (a fade-out past hearing, a long ring) cut and faded out over
    those TAIL_KEEP_S, silence added up to them when the recording stops at once; a recording that
    starts or stops mid-sound faded in (FADE_IN_S) or out (FADE_OUT_S) there, so it does not click on
    or stop dead. Returns (the file to build
    from: src itself when nothing changes, else a float WAV in workdir; what was done, with shift_s:
    how much later everything sounds than in src, which the lyrics move by).
    For a song that already has levels (swap_audio.py --lead-in): keep = (its first object, where its
    last one ends) in seconds, which no cut reaches (the first object stays LEAD_IN_S in or more,
    the last ends TAIL_AFTER_LAST_S before the end or more); beat_s = one beat: the start is padded
    or cut by whole beats, so the levels keep their beat grid. extra: seconds of silence put before
    all that, or cut from the silence before the music when below 0 (grid_lead: a new song's beats onto
    its levels' whole beats; its info's grid_lead_s)."""
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    edges = silence_edges(y, sr)
    if edges is None:
        return src, {}
    head, tail = edges
    total = len(y) / sr
    heard = heard_end(y, sr)
    quiet = max(tail, total - heard) if heard is not None else tail     # (after the music is last heard)
    pad = max(0.0, LEAD_IN_S - head)
    cut = head - LEAD_IN_S if head > LEAD_IN_S + HEAD_CUT_SLACK_S else 0.0
    tail_cut = quiet - TAIL_KEEP_S if quiet > TAIL_KEEP_S + 0.5 else 0.0
    if keep is not None:
        cut = min(cut, max(0.0, keep[0] - LEAD_IN_S))
        tail_cut = min(tail_cut, max(0.0, total - keep[1] - TAIL_AFTER_LAST_S))
    if beat_s:
        import math
        pad = math.ceil(pad / beat_s - 1e-6) * beat_s if pad >= 0.05 else 0.0
        cut = math.floor(cut / beat_s + 1e-6) * beat_s
    info = {"head_silence_s": round(head, 2), "tail_silence_s": round(tail, 2), "quiet_tail_s": round(quiet, 2), "pad_s": round(pad, 2),
            "cut_start_s": round(cut, 2), "cut_end_s": round(tail_cut, 2), "shift_s": round(pad - cut, 6)}
    if beat_s:
        info["shift_beats"] = round((pad - cut) / beat_s)
    # a recording that starts or stops mid-sound (its first or last sample heard: cut from a longer
    # one, or a song that ends on a hit): faded there, and silence after it
    i0, i1 = int(round(cut * sr)), len(y) - int(round(tail_cut * sr))
    first_db, last_db = (20 * np.log10(max(float(np.abs(y[i]).max()), 1e-9)) for i in (i0, i1 - 1))
    fade_in = FADE_IN_S if first_db > EDGE_DB else 0.0
    fade_out = (FADE_OUT_S[0] if last_db > CUT_LOUD_DB else FADE_OUT_S[1]) if last_db > EDGE_DB else 0.0
    if tail_cut > tail + 0.05:                              # cut in a quiet tail, not in the silence after it:
        fade_out = max(fade_out, TAIL_KEEP_S)               # faded out over what is kept after the music
    tail_add = TAIL_KEEP_S - tail if tail < SHORT_TAIL_S and tail_cut <= 0 else 0.0
    for k, v in (("fade_in_s", fade_in), ("fade_out_s", fade_out), ("tail_added_s", round(tail_add, 2))):
        if v:
            info[k] = v
    if pad < 0.05 and cut <= 0 and tail_cut <= 0 and not (fade_in or fade_out or tail_add):
        if not extra:
            info["shift_s"] = 0.0
            return src, info
        pad = 0.0                                           # (as without it: grid_lead measured the beats there)
    if extra:
        pad += extra
        if pad < 0:                                         # (less of the silence before the music: cut)
            cut, pad = cut - pad, 0.0
            i0 = int(round(cut * sr))
        info.update(pad_s=round(pad, 4), cut_start_s=round(cut, 4), shift_s=round(pad - cut, 6), grid_lead_s=round(extra, 4))
    body = y[i0:i1].copy()
    k = min(len(body), int(0.05 * sr))
    if tail_cut > 0 and k:
        body[-k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)[:, None]     # (a cut never clicks)

    def half_cosine(n: int, rising: bool) -> np.ndarray:
        w = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))).astype(np.float32)
        return (w if rising else w[::-1])[:, None]
    if fade_in:
        n = min(len(body), max(2, int(round(fade_in * sr))))
        body[:n] *= half_cosine(n, True)
    if fade_out:
        n = min(len(body), int(round(fade_out * sr)))
        body[len(body) - n:] *= half_cosine(n, False)
    out = np.concatenate([np.zeros((int(round(pad * sr)), y.shape[1]), dtype=np.float32), body,
                          np.zeros((int(round(tail_add * sr)), y.shape[1]), dtype=np.float32)])
    dst = Path(workdir) / (re.sub(r"[^\w.-]+", "_", src.stem)[:40] + ".prepared.wav")
    with sf.SoundFile(str(dst), "w", samplerate=sr, channels=y.shape[1], format="WAV", subtype="FLOAT") as f:
        for i in range(0, len(out), 65536):                  # (in blocks: libsndfile and a whole song at once)
            f.write(out[i:i + 65536])
    return dst, info


def onset_grid(a, bpm: float) -> tuple[int, float, float, list]:
    """Where a song's sounds (a.onsets) sit in its beat, no beat tracker asked: (div, R, place, windows), the
    division of the beat they keep to more clearly (4: sixteenths, 3: thirds), how clearly over the song
    (R: 1 = every onset on one place, 0 = none), that place (seconds into a step of 60 / bpm / div,
    -step/2 to step/2), and each GRID_ONSET_WINDOW_S stretch's [(its middle, its place, its R)]. A studio
    band's sounds keep one place (a sequencer's grid); a band without a click moves it as it drifts."""
    ons = getattr(a, "onsets", None)
    ons = np.asarray(ons if ons is not None else [], dtype=float)
    if len(ons) < 32 or bpm <= 0:
        return 4, 0.0, 0.0, []
    spb = 60.0 / bpm
    best = None
    for div in (4, 3):
        z = np.exp(2j * np.pi * ons / (spb / div)).mean()
        if best is None or abs(z) > best[1]:
            best = (div, float(abs(z)), float(np.angle(z)) / (2 * np.pi) * (spb / div))
    div, r, place = best
    per = spb / div
    wins = []
    for t0 in np.arange(0.0, float(ons.max()), GRID_ONSET_WINDOW_S):
        o = ons[(ons >= t0) & (ons < t0 + GRID_ONSET_WINDOW_S)]
        if len(o) >= 10:
            z = np.exp(2j * np.pi * o / per).mean()
            wins.append((float(t0 + GRID_ONSET_WINDOW_S / 2), float(np.angle(z)) / (2 * np.pi) * per, float(abs(z))))
    return div, r, place, wins


def beat_sound_phase(a, beats, spb: float) -> float:
    """Where a song's beat sounds in its one tempo's beat (seconds after the grid's whole beats, 0 to spb):
    the onsets within GRID_BEAT_SOUND_S of the tracked beats, the sounds the blocks on the beats go on (the
    tracker can sit a frame off them), the beats themselves where fewer than 8 have one; the circular mean
    of those within GRID_BEAT_CORE_S of their densest place (GRID_BEAT_PEAK_S), all of them where fewer than
    8 are there."""
    import math
    beats = np.asarray(beats, dtype=float)
    if not len(beats) or spb <= 0:
        return 0.0
    ons = getattr(a, "onsets", None)
    ons = np.sort(np.asarray(ons if ons is not None else [], dtype=float))
    at = beats
    if len(ons) >= 2:
        i = np.clip(np.searchsorted(ons, beats), 1, len(ons) - 1)
        near = np.where(np.abs(ons[i - 1] - beats) <= np.abs(ons[i] - beats), ons[i - 1], ons[i])
        on = np.abs(near - beats) <= GRID_BEAT_SOUND_S
        if on.sum() >= 8:
            at = near[on]
    grid = np.linspace(0.0, spb, 400, endpoint=False)
    dens = np.exp(-0.5 * (((at[None, :] - grid[:, None]) + spb / 2) % spb - spb / 2) ** 2 / GRID_BEAT_PEAK_S ** 2)
    peak = float(grid[int(np.argmax(dens.sum(axis=1)))])
    core = at[np.abs(((at - peak) + spb / 2) % spb - spb / 2) <= GRID_BEAT_CORE_S]
    use = core if len(core) >= 8 else at
    ang = 2.0 * np.pi * (use % spb) / spb
    return (math.atan2(float(np.sin(ang).sum()), float(np.cos(ang).sum())) / (2.0 * np.pi) * spb) % spb


def studio_grid(a, bpm: float) -> bool:
    """Whether a song's sounds keep one place in its beat (onset_grid): half of its GRID_ONSET_WINDOW_S
    stretches or more (4 at least) clear (GRID_ONSET_R) and their places within TEMPO_DRIFT_S of each other:
    a studio band on a sequencer's grid, whose beat is that grid from start to end (no tempo map; its beats
    on it: studio_beats)."""
    div, _, _, wins = onset_grid(a, bpm)
    strong = [p for _, p, r_ in wins if r_ >= GRID_ONSET_R]
    if bpm <= 0 or len(strong) < max(4, len(wins) // 2):
        return False
    per, u = 60.0 / bpm / div, [strong[0]]
    for p_ in strong[1:]:
        u.append(u[-1] + (p_ - u[-1] + per / 2) % per - per / 2)
    return max(u) - min(u) <= TEMPO_DRIFT_S


def off_grid_parts(a, beats, grid, spb: float, own=()) -> list[tuple[int, int]]:
    """Of a studio song's tracked beats, the runs (first and last index) in a part off the rest of its one
    grid, which studio_beats keeps as tracked: 16 beats at a time, those whose beats and half beats land on
    the music's clear hits (beat_model.onset_fit, STUDIO_KEEP_FIT) STUDIO_KEEP times better than the grid's
    there (hits on the grid's half beats are on it: an outro whose tracker took them for its beat), the 16
    beside them that sit as far off the grid as those (STUDIO_PART_S) and land on the hits at least as well,
    and the beats at the part's edges that sit as far off it too; and an intro or an ending at a tempo of its
    own: the runs of 16 beats from each index in `own` (STUDIO_TEMPO_TOL) among the song's first or last 16
    beats that gain or lose STUDIO_DRIFT_BEATS on the grid and whose beats and half beats land on the hits
    better than the grid's."""
    from beat_model import onset_fit
    beats = np.asarray(beats, dtype=float)
    n = len(beats)
    if n < 8 or len(grid) < 2:
        return []
    j = np.clip(np.searchsorted(grid, beats), 1, len(grid) - 1)
    near = np.where(np.abs(grid[j - 1] - beats) <= np.abs(grid[j] - beats), grid[j - 1], grid[j])
    off = (beats - near + spb / 2) % spb - spb / 2         # (each beat's place against the grid's nearest)

    def wrap(x):
        return (x + spb / 2) % spb - spb / 2

    def mean_off(o):                                        # (their place in the beat, round the circle)
        return float(np.angle(np.mean(np.exp(2j * np.pi * np.asarray(o) / spb)))) / (2 * np.pi) * spb
    blocks = []
    for i in range(0, n, 16):
        tb = beats[i:i + 16]
        lo, hi = float(tb[0]) - spb / 2, float(tb[-1]) + spb / 2
        gb = grid[(grid >= lo) & (grid < hi)]
        th = np.concatenate([tb, (tb[:-1] + tb[1:]) / 2])
        ft, fg = onset_fit(a, th, lo, hi), (onset_fit(a, np.concatenate([gb, gb + spb / 2]), lo, hi) if len(gb) else 0.0)
        o = mean_off(off[i:i + 16])
        kept = len(tb) >= 8 and len(gb) > 0 and ft >= STUDIO_KEEP_FIT and ft >= STUDIO_KEEP * fg
        blocks.append({"i": i, "n": len(tb), "ft": ft, "fg": fg, "off": o, "keep": kept, "part": o if kept else None})
    grown = True
    while grown:                                            # (the part's 16 beats beside it, as far off the grid
        grown = False                                       # as the 16 that found it: never a chain drifting back)
        for k, b in enumerate(blocks):
            if b["keep"] or b["ft"] < b["fg"]:
                continue
            for k2 in (k - 1, k + 1):
                if 0 <= k2 < len(blocks) and blocks[k2]["keep"] and abs(wrap(b["off"] - blocks[k2]["part"])) <= STUDIO_PART_S:
                    b["keep"], b["part"], grown = True, blocks[k2]["part"], True
                    break
    keep = np.zeros(n, dtype=bool)
    edge = np.zeros(n)
    for b in blocks:
        if b["keep"]:
            keep[b["i"]:b["i"] + b["n"]] = True
            edge[b["i"]:b["i"] + b["n"]] = b["part"]
    runs, i = [], 0
    while i < n:
        if not keep[i]:
            i += 1
            continue
        e = i
        while e + 1 < n and keep[e + 1]:
            e += 1
        s0 = i                                              # (its edges: the beats beside it as far off)
        while s0 > 0 and not keep[s0 - 1] and abs(wrap(off[s0 - 1] - edge[i])) <= STUDIO_PART_S:
            s0 -= 1
        e1 = e
        while e1 + 1 < n and not keep[e1 + 1] and abs(wrap(off[e1 + 1] - edge[e])) <= STUDIO_PART_S:
            e1 += 1
        if runs and s0 <= runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], e1)
        else:
            runs.append((s0, e1))
        i = e + 1
    tempo = []
    for i in sorted(own):                                   # (a part at a tempo of its own: the grid's beats
        i0, i1 = i, min(i + 16, n - 1)                      # drift across it, unless the tracker wavered)
        if tempo and i0 <= tempo[-1][1]:
            tempo[-1] = (tempo[-1][0], max(tempo[-1][1], i1))
        else:
            tempo.append((i0, i1))
    for i0, i1 in tempo:
        tb = beats[i0:i1 + 1]
        if i0 >= 16 and i1 < n - 17 or abs(float(tb[-1] - tb[0]) / spb - (len(tb) - 1)) < STUDIO_DRIFT_BEATS:
            continue                                        # (the music on the grid round it, or come back to it)
        lo, hi = float(tb[0]) - spb / 2, float(tb[-1]) + spb / 2
        gb = grid[(grid >= lo) & (grid < hi)]
        ft = onset_fit(a, np.concatenate([tb, (tb[:-1] + tb[1:]) / 2]), lo, hi)
        if ft > (onset_fit(a, np.concatenate([gb, gb + spb / 2]), lo, hi) if len(gb) else 0.0):
            runs.append((i0, i1))
    out = []
    for r in sorted(runs):
        if out and r[0] <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], r[1]))
        else:
            out.append(r)
    return out


def studio_beats(a, bpm: float, beats, info: dict | None = None) -> np.ndarray:
    """A studio song's beats (studio_grid) as its one grid's: every whole beat of the song's tempo at the place
    its beats sound (beat_sound_phase), from the first tracked beat to the last. The tracker follows the
    loudest layer near the beat, and in a stretch where another one is louder it leaves the grid: a drop
    whose bass swells 60 ms after each kick had its beats there 65 ms late, every block on the beat with
    them; an outro's last hits, on the grid's half beats, taken for its beat; a tracker that rushed a beat
    ahead over 16 and came back. As tracked where the song is no studio band's, and in a part off the rest's
    grid or an intro or ending at a tempo of its own (off_grid_parts: an intro recorded 45 ms off it, an
    ending slowing down); without the music's onset strength (a.flux) to tell those from a tracker's
    wavering, all of them where the tracked beat changes tempo anywhere. info gets
    "studio_grid" when beats moved more than SNAP_S onto it or a part kept its own. a._tracked_beat (the
    beat the checks judge the blocks on: timing.for_build) is the grid's too."""
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 17 or bpm <= 0 or not studio_grid(a, bpm):
        return beats
    spb = 60.0 / bpm
    sp = np.diff(beats)
    own = [i for i in range(0, len(sp) - 15, 4) if abs(float(np.median(sp[i:i + 16])) / spb - 1) > STUDIO_TEMPO_TOL]
    heard = getattr(a, "flux", None) is not None
    if own and not heard:
        return beats
    ph = beat_sound_phase(a, beats, spb)
    k0, k1 = int(round((beats[0] - ph) / spb)), int(round((beats[-1] - ph) / spb))
    grid = ph + spb * np.arange(k0, k1 + 1, dtype=float)
    parts = off_grid_parts(a, beats, grid, spb, own) if heard else []
    for i0, i1 in parts:                                    # (a part off the rest's grid: its beats as tracked)
        lo, hi = beats[i0] - 0.6 * spb, beats[i1] + 0.6 * spb
        grid = np.sort(np.concatenate([grid[(grid <= lo) | (grid >= hi)], beats[i0:i1 + 1]]))
    off = np.abs(beats[:, None] - grid[None, :]).min(axis=1)
    moved = off > SNAP_S
    if info is not None and (moved.any() or parts):
        at = sorted({int(t // 20) * 20 for t in beats[moved]})
        info["studio_grid"] = (f"the music keeps one grid (a studio band's): {int(moved.sum())} of {len(beats)} tracked "
                               f"beats were more than {SNAP_S * 1000:.0f} ms off it (up to {off.max() * 1000:.0f} ms; in "
                               f"the 20 s from {', '.join(mmss(x) for x in at) or '-'}): put on it" +
                               ("; as tracked in " + ", ".join(f"{mmss(beats[i0])}-{mmss(beats[i1])}" for i0, i1 in parts) +
                                " (off the rest's grid or at a tempo of its own: the tracked beats land on the music's "
                                "hits there)" if parts else ""))
    if getattr(a, "_tracked_beat", None) is not None:
        a._tracked_beat = (bpm, grid)
    return grid


def grid_lead(a: A.Audio, src: Path, bpm: float | None = None, lines=(), tempo_map: bool = False,
              plan: dict | None = None) -> float:
    """Seconds of silence to put before a new song's audio (below 0: to cut from the silence before its
    music) so that its beats fall on its levels' whole beats (beat k of the grid at k * 60 / bpm s): the
    beat as build_levels finds it (tracked at bpm when given, pulled onto the beat model's beat), its
    place in the grid's beat averaged over the song, and the nearer way onto the grid's beat, the lead-in
    shortened by GRID_CUT_MAX_S at most. The beat's place is where its sounds are (beat_sound_phase: a
    frame, 11.6 ms, is as much as a block may be off the grid's line). An editor's grid then sits on the
    music, its lines on the beats, and grid_beats puts the beats the blocks are built on there (the wiki's
    audio set-up: the first beat on a known place, the grid on the music). Until 1.9.0 the music's beats
    fell at an odd share of the grid's (0.4 of a beat, say) in nearly every new song, every block off the
    editor's lines. 0 when they are on them. With `tempo_map` (a format that keeps one) and a band that
    drifts from one tempo (fit_tempo_map, the music's bar lines from `lines` as build_levels finds them),
    the grid's beats are the map's: the lead puts a whole beat of the music's first tempo, carried back
    to the song's start, at 0 s, and the map starts with that tempo (no lead-in at a tempo of its own,
    two beats squeezed into 0.68 s, say). `plan` gets "tempo_map": whether the song gets a map, decided
    here on the audio before the lead; build_levels then makes it (fit_tempo_map's keep), as the lead
    moves the music against 0 s and the fit's own answer could change with it."""
    if plan is not None:
        plan["tempo_map"] = False
    if bpm:
        beats = A.track_beats(a, bpm)
    else:
        bpm, beats = A.find_beats(a)
    bpm = round(float(bpm), 3)
    if bpm <= 0:
        return 0.0
    beats = np.asarray(on_model_beat(a, src, bpm, beats, None), dtype=float)
    if len(beats) < 8:
        return 0.0
    spb = 60.0 / bpm
    lead = (spb - beat_sound_phase(a, beats, spb)) % spb
    if tempo_map:
        first: dict = {}
        bar0, _, _ = music_bar(a, beats, lines, downbeats=getattr(a, "model_downbeats", None))
        if fit_tempo_map(beats, bpm, a, a.duration, bar0, first):
            if plan is not None:
                plan["tempo_map"] = True
            if first.get("line"):
                s1, c1 = first["line"]                      # (the music's first tempo: its beat k at c1 + s1 * k s)
                spb, lead = s1, (-c1) % s1
    if lead > spb / 2 and lead - spb >= -GRID_CUT_MAX_S:
        lead -= spb
    return 0.0 if abs(lead) < GRID_LEAD_MIN_S else round(lead, 6)


class TempoMap:
    """A new song's tempo regions (sec0, sec1, beat0, beat1), counted as bsmap.Song counts a song's."""

    def __init__(self, regions):
        self.regions = sorted(regions)

    def sec_to_beat(self, sec: float) -> float:
        r = next((r for r in self.regions if sec < r[1]), self.regions[-1])
        return r[2] + (sec - r[0]) * (r[3] - r[2]) / (r[1] - r[0])

    def beat_to_sec(self, beat: float) -> float:
        r = next((r for r in self.regions if beat < r[3]), self.regions[-1])
        return r[0] + (beat - r[2]) * (r[1] - r[0]) / (r[3] - r[2])


BEAT_CLEAR = 0.25        # a gap between two tracked beats this near a whole number of the music's beats is that many


def beat_count(beats, spb: float) -> np.ndarray:
    """The music's beat number of each tracked beat (0 at the first): each gap counted in the music's own beats
    there (the median of the gaps near it, 8 each way, that are one beat at a tempo within TEMPO_STEP of the song's;
    the song's beat where none are), a gap within BEAT_CLEAR of a whole number of them as that many, what any other
    gap leaves over carried on (the tracker taking a beat half a beat late, then early again, gains and loses none).
    Until 1.9.0 the beats were numbered by the music's place against the song's one tempo, unwrapped from window to
    window: a part 3% or more faster or slower (a 120 -> 124 step, a 96 BPM chorus) gained or lost a beat every 16,
    and its map's grid lines went off the music. Until 1.9.1 what every gap left over was carried on: the tracked
    beats lie on the analysis's frames (11.6 ms), so a steady beat's gaps are two whole numbers of frames by turns
    and their median is one of the two, up to a frame off the music's beat; that 0.5-2% of a beat, carried on, made
    a beat of its own every 50-200 beats (a song at a steady 118.2 BPM lost five), and the tempo map gave each a
    region that counted 16 beats where the music has 17 (112 BPM in a 118 BPM song), its grid lines up to half a
    beat off the music until the next region caught up."""
    d = np.diff(np.asarray(beats, dtype=float))
    one = (d > spb / (1 + TEMPO_STEP)) & (d < spb * (1 + TEMPO_STEP))
    out, cum = [0], 0.0
    for k in range(len(d)):
        near = d[max(0, k - 8):k + 9][one[max(0, k - 8):k + 9]]
        x = float(d[k]) / (float(np.median(near)) if len(near) else spb)
        whole = round(x)
        cum += whole if whole >= 1 and abs(x - whole) < BEAT_CLEAR else x
        out.append(int(np.floor(cum + 0.5)))
    return np.asarray(out, dtype=float)


def music_phase(beats, bpm: float, a: A.Audio, span: tuple[float, float]) -> list[tuple[int, float]]:
    """Where the music's beat is against a song's one tempo, window by window (TEMPO_WINDOW tracked beats,
    TEMPO_HOP apart, from span[0] to span[1]): [(K, sec)], the grid's beat K (at K * 60 / bpm s on the
    plain grid) and the moment the music plays it. Each window's beats are taken at its own steady tempo
    (a straight line through them), and only windows whose beats keep to it and, where the kick drum is
    heard, whose kick keeps to them: a beat tracker can slip half a beat in a break with no drums, or
    follow an offbeat synth for a few bars, and a tempo map must not follow it there. The beats are
    numbered by counting the music's own beats (beat_count), from the grid's beat the first window kept
    lies on. A window next to one left out (and the first and the last) also gives its outer beat there,
    where its own tempo puts it: up to the music's first beat, past its last one, and where a tempo changes
    inside a window (left out: its beats keep to no one tempo) the music keeps to those, not to a tempo
    guessed across."""
    spb = 60.0 / bpm
    b = np.asarray(beats, dtype=float)
    b = b[(b >= span[0] - 4 * spb) & (b <= span[1] + 4 * spb)]
    if len(b) < TEMPO_WINDOW:
        return []
    fl = np.asarray(a.flux_low, dtype=float)
    ft = np.arange(len(fl)) * a.hop_s
    count = beat_count(b, spb)
    rows = []
    for i in range(0, len(b) - TEMPO_WINDOW + 1, TEMPO_HOP):
        w = b[i:i + TEMPO_WINDOW]
        j = count[i:i + TEMPO_WINDOW] - count[i]
        if len(np.unique(j)) < 2:
            continue
        s_, c_ = np.polyfit(j, w, 1)                        # (the window's own beat: c_ + s_ * j)
        if not spb / (1 + TEMPO_STEP) < s_ < spb * (1 + TEMPO_STEP):
            continue
        jitter = float(np.median(np.abs(w - (c_ + s_ * j))))
        sel = (ft >= w[0] - s_ / 2) & (ft < w[-1] + s_ / 2)
        zk = (fl[sel] * np.exp(2j * np.pi * (ft[sel] - c_) / s_)).sum() / (fl[sel].sum() + 1e-9)
        jc = float(j[len(j) // 2])
        rows.append((c_ + s_ * jc, jitter, float(np.angle(zk)) / (2 * np.pi), float(abs(zk)), s_, jc, float(j[-1]),
                     float(count[i + len(j) // 2])))
    # (the kick's attack and the tracked beat sit a steady few ms apart: that gap, where both are clear, as a share
    # of the beat: around where most are, and wrapped, so a kick half a beat off the tracked beats is one gap;
    # until 1.9.0 their plain median fell between -0.5 and +0.5 and every window with a clear kick was left out)
    both = np.asarray([r[2] for r in rows if r[1] <= TEMPO_JITTER_S and r[3] >= TEMPO_KICK_R], dtype=float)

    def turn(x):
        return (x + 0.5) % 1.0 - 0.5
    if len(both):
        mid = float(np.angle(np.exp(2j * np.pi * both).mean())) / (2 * np.pi)
        gap = mid + float(np.median(turn(both - mid)))
    else:
        gap = 0.0
    k0, kept = None, []
    for w_, (tc, jit, pk, rk, s_, jc, je, nc) in enumerate(rows):
        if jit > TEMPO_JITTER_S or (rk >= TEMPO_KICK_R and abs(turn(pk - gap)) * s_ > TEMPO_KICK_S):
            continue
        if k0 is None:                                      # (the grid's beat the first window kept lies on)
            k0 = int(round((tc - ((tc + spb / 2) % spb - spb / 2)) / spb)) - int(nc)
        k = k0 + int(nc)
        kept.append((w_, k, tc, s_, jc, je))
    got: dict = {}
    for n_, (w_, k, t, s_, jc, je) in enumerate(kept):
        got.setdefault(k, []).append(t)
        if n_ == 0 or kept[n_ - 1][0] != w_ - 1:            # (the window before it left out: its first beat)
            got.setdefault(k - int(round(jc)), []).append(t - s_ * jc)
        if n_ == len(kept) - 1 or kept[n_ + 1][0] != w_ + 1:   # (the window after it left out: its last beat)
            got.setdefault(k + int(round(je - jc)), []).append(t + s_ * (je - jc))
    return [(k, float(np.mean(ts))) for k, ts in sorted(got.items())]


def fit_tempo_map(beats, bpm: float, a: A.Audio, end_s: float, bar: int = 0,
                  first: dict | None = None, keep: bool = False, inner: bool = True) -> list[tuple[float, float, float, float]]:
    """A tempo map for a new song whose band drifts from its one tempo (recorded without a click): regions
    (sec0, sec1, beat0, beat1), the first from the song's start (beat 0 at 0 s: one tempo from there when it
    keeps the music's first TEMPO_MIN_BEATS, else a lead-in up to the bar line at or before the music's first
    beat, ending on the music's beat there, and from there the tempo the music starts at, the line through its
    first windows), each a steady tempo that
    keeps the music's beat (music_phase) within TEMPO_TOL_S of its grid, at least TEMPO_MIN_BEATS long and
    changing on a bar line (beat 1 of a bar: the tracked beats whose index is `bar` + 4n), each ending on
    the music: as few as do that (the wiki: BPM changes at downbeats, few and far apart, jumps not ramps;
    a stretch that one tempo cannot follow keeps the nearest and its blocks off the lines). No region counts
    a beat more or fewer than the music between its first and last windows (counted_regions: merged, else no
    map). Past the last window, the tracked beats' tempo where the music keeps it, else the running tempo
    (followed_tail); between two windows with windows left out in between, the left-out windows' own beat where
    the music keeps it (inner_samples), unless that makes a region count the music wrong (then, inner False,
    the map runs straight there as before). [] when the
    music keeps within TEMPO_DRIFT_S of the one tempo's grid (grid_lead put it there), when the song's own
    sounds keep one place in the beat that close (onset_grid: a studio band; the tracker wanders), and when the map
    would not put TEMPO_GAIN more of the song's sounds (a.onsets, where its blocks go; the tracked beats when
    it has too few) on the grid's lines than the one tempo does, its grid where grid_lead would put it
    (beat_sound_phase: so the answer is the same before the lead and after it). keep (grid_lead decided
    on a map): none of these, the map is made. The
    map times nothing: every object is written at the map's beat of its moment and read back at that
    moment; it puts the grid's lines on the music, and grid_beats the beats the levels are built on.
    The music's beats are counted from its first beat, the beat its place puts it on at its first tempo
    from 0 s: where that tempo, carried back, puts a whole beat at the song's start, the map counts its
    beats from there (the first tempo from 0 s, no lead-in); `first` gets the line of the music's first
    tempo ("line": seconds a beat, and the moment of beat 0), for grid_lead to put it there.
    Until 1.9.0 such a song's grid drifted off the music, half a beat at times."""
    spb = 60.0 / bpm
    bt = np.sort(np.asarray(beats, dtype=float))
    if len(bt) < 2 * TEMPO_WINDOW or end_s <= 0:
        return []
    samples = music_phase(bt, bpm, a, (float(bt[0]), float(bt[-1])))
    if len(samples) < 2:
        return []
    K = np.array([k for k, _ in samples], dtype=float)
    T = np.array([t for _, t in samples], dtype=float)
    # (the tracked beats numbered as the samples count them, all from the music's first beat, the beat its place
    # puts it on at the music's first tempo from 0 s; until 1.9.1 the beats were numbered by the one tempo's grid
    # where the first window that keeps one tempo lies, or where the line through the first windows, carried back,
    # put a whole beat at 0 s, and a song whose intro wavers at another tempo for half a minute or more had its
    # first region count a beat or two more or fewer than the music there)
    cnt = beat_count(bt, spb)
    kt = K[0] + cnt - cnt[int(np.argmin(np.abs(bt - T[0])))]
    d0 = np.diff(bt[:TEMPO_MIN_BEATS + 1])
    d0 = d0[(d0 > spb / (1 + TEMPO_STEP)) & (d0 < spb * (1 + TEMPO_STEP))]
    shift = int(round(float(bt[0]) / (float(np.median(d0)) if len(d0) else spb))) - int(kt[0])
    K, kt = K + shift, kt + shift
    extra = inner_samples(bt, kt, K, T, a, spb) if inner else []
    if extra:
        got_ = dict(zip(K.tolist(), T.tolist()))
        for k_, t_ in extra:
            got_.setdefault(float(k_), float(t_))
        K = np.array(sorted(got_), dtype=float)
        T = np.array([got_[k_] for k_ in K], dtype=float)
    P = T - K * spb
    if not keep and float(P.max() - P.min()) <= TEMPO_DRIFT_S:
        return []
    if not keep and studio_grid(a, bpm):                   # (the song's own sounds keep one place in the beat: a
        return []                                          # studio band, the tracker's wander around them no drift)
    # (beat 1 of a bar on the grid: the tracked beats the build counts as beat 1, on the music's beat there)
    downs = [int(round((bt[i] - float(np.interp(bt[i], T, P))) / spb)) % 4 for i in range(int(bar) % 4, len(bt), 4)]
    m = int(np.bincount(downs, minlength=4).argmax()) if downs else 0

    def at(kk: float) -> float:
        """The music's moment of the grid's beat kk (straight on at the one tempo past the samples)."""
        if kk <= K[0]:
            return float(T[0] - (K[0] - kk) * spb)
        if kk >= K[-1]:
            return float(T[-1] + (kk - K[-1]) * spb)
        return float(np.interp(kk, K, T))
    lo_b, hi_b = spb / (1 + TEMPO_STEP), spb * (1 + TEMPO_STEP)
    regions: list = []
    k0, t0, i, n = 0, 0.0, 0, len(K)

    def reach_of() -> int:
        """How far one tempo from beat 0 at 0 s keeps the music (the bar line it reaches; 0 when it keeps
        only the first sample, which any tempo does)."""
        lo, hi, r, kept = lo_b, hi_b, 0, 0
        for j in range(n):
            if K[j] <= 0:
                continue
            lo, hi = max(lo, (T[j] - TEMPO_TOL_S) / K[j]), min(hi, (T[j] + TEMPO_TOL_S) / K[j])
            if lo > hi:
                break
            r, kept = int(K[j]) - ((int(K[j]) - m) % 4), kept + 1
        return r if kept >= 2 else 0
    reach = reach_of()
    line = None
    if reach < TEMPO_MIN_BEATS or first is not None:
        # (the music's first tempo, the line through as many of its first windows as one tempo keeps; one
        # tempo from 0 s not far enough: a lead-in to the bar line at or before the music's first beat, and
        # that tempo from there)
        for j in range(1, n):
            s_, c_ = np.polyfit(K[:j + 1], T[:j + 1], 1)
            if not lo_b <= s_ <= hi_b or float(np.max(np.abs(T[:j + 1] - (c_ + s_ * K[:j + 1])))) > TEMPO_TOL_S:
                break
            line = (float(s_), float(c_))
        if first is not None and line is not None:
            first["line"] = line
    if reach < TEMPO_MIN_BEATS:
        # (the lead-in ends on the music's own beat: the tracked beat the bar line's number gives, or before the
        # music's first beat the first tempo carried back from that beat; until 1.9.1 the first tempo's line was
        # carried back from the first windows that keep one tempo, half a minute and more into a song whose intro
        # wavers, and the lead-in ended up to a beat off the music, it and the next region each counting most of a
        # beat the music does not have there)
        kb = int(kt[0])
        ka = kb - ((kb - m) % 4)
        while ka < 1:
            ka += 4
        ku, iu = np.unique(kt, return_index=True)
        if line is None:
            ta = 0.0
        elif ka < kb:
            ta = float(bt[0]) - (kb - ka) * line[0]
        elif ka <= ku[-1]:
            ta = float(np.interp(ka, ku, bt[iu]))
        else:
            ta = line[1] + line[0] * ka
        if line is not None and ka < K[0] and 0.0 < ta and spb / 2 <= ta / ka <= 2 * spb:
            regions.append((0.0, float(ta), 0.0, float(ka)))
            k0, t0 = ka, float(ta)
            i = int(np.searchsorted(K, k0, side="right"))
    while True:
        lo, hi, j, ok = lo_b, hi_b, i, None
        while j < n:                                        # (the seconds a beat may last to keep each sample)
            dk = K[j] - k0
            if dk > 0:
                nlo, nhi = max(lo, (T[j] - TEMPO_TOL_S - t0) / dk), min(hi, (T[j] + TEMPO_TOL_S - t0) / dk)
                if nlo > nhi:
                    break
                lo, hi, ok = nlo, nhi, (j, nlo, nhi)
            j += 1
        if j >= n:                                          # (the rest at one tempo: to the song's end)
            want = (T[-1] - t0) / (K[-1] - k0) if K[-1] > k0 else spb
            beta = min(hi, max(lo, want))
            regions.append((t0, float(end_s), float(k0), k0 + (float(end_s) - t0) / beta))
            break
        ke = None
        if ok is not None:                                  # (on the last bar line the fitting samples reach)
            kl = int(K[ok[0]])
            ke = kl - ((kl - m) % 4)
            if ke - k0 < TEMPO_MIN_BEATS:
                ke = None
        if ke is not None:
            beta = min(ok[2], max(ok[1], (at(ke) - t0) / (ke - k0)))
        else:
            # (none fits that long: four bars on, or from the song's start a lead-in to the bar line at or
            # before the first sample, ending on the music)
            if regions or K[i] - k0 > 2 * TEMPO_MIN_BEATS:
                ke = k0 + TEMPO_MIN_BEATS + ((m - k0 - TEMPO_MIN_BEATS) % 4)
            else:
                ke = int(K[i]) - ((int(K[i]) - m) % 4)
                if ke < 4:
                    ke += 4
            beta = (at(ke) - t0) / (ke - k0)
            if regions:
                beta = min(hi_b, max(lo_b, beta))
        te = t0 + beta * (ke - k0)
        if te >= end_s - 1.0:
            regions.append((t0, float(end_s), float(k0), k0 + (float(end_s) - t0) / beta))
            break
        regions.append((t0, te, float(k0), float(ke)))
        k0, t0 = ke, te
        i = int(np.searchsorted(K, k0, side="right"))
        if i >= n:
            regions.append((t0, float(end_s), float(k0), k0 + (float(end_s) - t0) / beta))
            break
    if extra and any(abs(x) >= 0.5 for x in map_count_off(regions, bt, (float(T[0]), float(T[-1])))):
        return fit_tempo_map(beats, bpm, a, end_s, bar, first, keep, inner=False)
    regions = counted_regions(regions, bt, K, T)
    if not regions:
        return []
    regions = followed_tail(regions, bt, a, spb, m, (float(T[0]), float(T[-1])), float(end_s))
    regions = [tuple(round(float(v), 6) for v in r) for r in regions]
    tm = TempoMap(regions)
    ons = getattr(a, "onsets", None)
    ons = np.asarray(ons if ons is not None else [], dtype=float)
    pts, parts = (ons, (4, 3)) if len(ons) >= 2 * TEMPO_WINDOW else (bt, (1,))
    ph = beat_sound_phase(a, bt, spb)                       # (the one tempo's grid where grid_lead puts it)
    if not keep and on_grid_share(pts, tm.sec_to_beat, spb, parts) \
            < on_grid_share(pts, lambda t: (t - ph) / spb, spb, parts) + TEMPO_GAIN:
        return []
    return regions


def onset_top(a: A.Audio, flux=None, hop_s: float | None = None) -> np.ndarray:
    """The song's onset strength (a.flux, or `flux` at hop_s a frame) at each frame as Audio.strength reads it: the
    strongest within 35 ms."""
    fl = np.asarray(a.flux if flux is None else flux, dtype=float)
    w = max(1, int(round(0.035 / (hop_s or a.hop_s))))
    pad = np.concatenate([np.zeros(w), fl, np.zeros(w)])
    return np.max(np.stack([pad[i:i + len(fl)] for i in range(2 * w + 1)]), axis=0)


def pulse_top(a: A.Audio, span: tuple[float, float]):
    """What a grid's beats over span are judged on (onset_standout): (onset_top, seconds a frame) of the separated
    drums part where the song has one and its drums are heard there (DRUMS_HEARD, DRUMS_SONG), else of the full
    mix. Until 1.9.3 always the full mix."""
    got = getattr(a, "_pulse_tops", None)
    parts = getattr(a, "parts", None)
    if got is None or got[0] is not parts:
        dr = None
        p = (parts or {}).get("drums") if isinstance(parts, dict) else None
        if p is not None and len(p.flux) and p.hop_s > 0:
            lev = np.asarray(p.level, dtype=float)
            usual = float(np.percentile(lev, 75))
            others = max([float(np.percentile(np.asarray(q.level, dtype=float), 75))
                          for k, q in parts.items() if k in ("bass", "other") and q is not None and len(q.level)] or [0.0])
            if usual > 0 and usual >= DRUMS_SONG * others:
                dr = (onset_top(a, p.flux, p.hop_s), float(p.hop_s), lev, usual)
        got = a._pulse_tops = (parts, onset_top(a), dr)
    _, mix, dr = got
    if dr is not None:
        top, hop, lev, usual = dr
        lo, hi = int(span[0] / hop), int(span[1] / hop) + 1
        if hi > lo and float(np.mean(lev[lo:hi])) >= DRUMS_HEARD * usual:
            return top, hop
    return mix, float(a.hop_s)


def onset_standout(a: A.Audio, grid, span: tuple[float, float], top) -> float | None:
    """How the song's onsets stand out at a grid's beats: the mean of their strength there (top: onset_top, or
    pulse_top's (strength, seconds a frame)) over its mean over span, the stretch every grid compared is measured
    over. None for fewer than 4 beats or a silent stretch. (Not against the points half a beat off: a grid half a
    beat or a tempo off finds quiet places between a band's eighth notes there, and stood out more than the band's
    own beat.)"""
    top, hop = top if isinstance(top, tuple) else (top, a.hop_s)
    g = np.asarray(grid, dtype=float)
    lo, hi = int(span[0] / hop), int(span[1] / hop) + 1
    base = float(np.mean(top[lo:hi])) if hi > lo else 0.0
    if len(g) < 4 or base <= 0:
        return None
    return float(np.mean(top[np.clip(np.round(g / hop).astype(int), 0, len(top) - 1)]) / base)


def followed_tail(regions: list, beats, a: A.Audio, spb: float, m: int, span: tuple[float, float],
                  end_s: float) -> list:
    """fit_tempo_map's regions with the tail past the last window music_phase trusts (span: its first and last
    samples' seconds) on the tracked beats' tempo there, where the music keeps it: a region from a bar line (the
    running grid's last at or before span[1], or one up to TAIL_BARS bars on) to the song's end, at a tempo near the
    tracked beats' (TAIL_NEAR): of those that count the tracked beats' clear gaps as counted_regions has it (no
    region half a beat or more over or under them from span[0] to the last tracked beat: map_count_off), the one
    the song's onsets stand out most at (onset_standout, from that first bar line to the last tracked beat).
    Followed when they stand out there at least TAIL_CLEAR times and TAIL_GAIN more than at the running tempo's
    beats; else the regions as they are, the running tempo on to the end (a fade-out, a quiet outro, a drumless
    coda; the tracked beats off the music's beat there, at another level of it or wandering). Until 1.9.1 the
    running tempo always went on, and a song whose band slowed down or sped up after its last trusted window
    drifted off the grid, a beat or more by its end."""
    if not regions or getattr(a, "flux", None) is None:     # (no onset strength to measure it by: as it is)
        return regions
    bt = np.sort(np.asarray(beats, dtype=float))
    t0, t1, k0, k1 = regions[-1]
    if k1 <= k0 or t1 <= t0 or not len(bt):
        return regions
    s_run = (t1 - t0) / (k1 - k0)
    tm = TempoMap(regions)
    kb0 = int(np.floor(tm.sec_to_beat(span[1]) + 1e-6))
    kb0 -= (kb0 - m) % 4
    while kb0 < k0 + TEMPO_MIN_BEATS:
        kb0 += 4
    t_b0, t_end = tm.beat_to_sec(kb0), float(bt[-1])
    lo_b, hi_b = spb / (1 + TEMPO_STEP), spb * (1 + TEMPO_STEP)
    gaps = np.diff(bt[bt >= t_b0 - 1e-6])
    gaps = gaps[(gaps > lo_b) & (gaps < hi_b)]
    if len(gaps) < TEMPO_MIN_BEATS or t_end - t_b0 < TEMPO_MIN_BEATS * s_run:
        return regions
    tail = (t_b0, t_end)
    top = pulse_top(a, tail)
    run = onset_standout(a, [tm.beat_to_sec(k) for k in range(kb0, int(np.floor(tm.sec_to_beat(t_end))) + 1)],
                         tail, top)
    if run is None:
        return regions
    need = max(TAIL_CLEAR, run * (1 + TAIL_GAIN))
    s_t = float(np.median(gaps))                            # (the tracked beats' own tempo there)
    tries = []
    for kb in range(kb0, kb0 + 4 * TAIL_BARS + 1, 4):
        t_b = tm.beat_to_sec(kb)
        head = [tm.beat_to_sec(k) for k in range(kb0, kb)]
        for s_c in s_t * np.linspace(1 - TAIL_NEAR, 1 + TAIL_NEAR, 161):
            if not lo_b <= s_c <= hi_b or t_end - t_b < TEMPO_MIN_BEATS * s_c:
                continue
            got = onset_standout(a, head + list(t_b + s_c * np.arange(0, int((t_end - t_b) / s_c) + 1)), tail, top)
            if got is not None and got >= need:
                tries.append((got, kb, t_b, float(s_c)))
    for _, kb, t_b, s_c in sorted(tries, reverse=True):
        new = regions[:-1] + [(t0, t_b, k0, float(kb)), (t_b, float(end_s), float(kb), kb + (float(end_s) - t_b) / s_c)]
        if all(abs(x) < 0.5 for x in map_count_off(new, bt, (span[0], t_end))):
            return new
    return regions


def inner_samples(bt, kt, K, T, a: A.Audio, spb: float) -> list[tuple[float, float]]:
    """Samples (K, sec) for the stretches between two of music_phase's samples with windows left out in between
    (the tracked beats too uneven there, or the kick off them), where the map would run straight: each window of
    TEMPO_MIN_BEATS tracked beats there (half that apart: a stretch may hold two tempos; kt: their music's beat
    numbers, as K counts them) whose own
    steady beat (the line through them) the song's onsets stand out at as followed_tail asks a tail's (at least
    TAIL_CLEAR times their mean over the window, and TAIL_GAIN more than at the straight line's beats between the
    two samples) gives its middle beat. Until 1.9.1 the map always ran straight there, and a band that changed
    tempo in such a stretch (a bridge, a medley's next song) was 80-200 ms off the grid's lines."""
    if getattr(a, "flux", None) is None or len(K) < 2:
        return []
    top, out = None, []
    lo_b, hi_b = spb / (1 + TEMPO_STEP), spb * (1 + TEMPO_STEP)
    for j in range(len(K) - 1):
        if K[j + 1] - K[j] < 2 * TEMPO_HOP:
            continue
        idx = np.where((bt > T[j]) & (bt < T[j + 1]))[0]
        for i in range(int(idx[0]) if len(idx) else 0, (int(idx[-1]) if len(idx) else -1) - TEMPO_MIN_BEATS + 2,
                       TEMPO_MIN_BEATS // 2):
            w, kk = bt[i:i + TEMPO_MIN_BEATS], kt[i:i + TEMPO_MIN_BEATS]
            if len(np.unique(kk)) < 2:
                continue
            s_, c_ = np.polyfit(kk, w, 1)
            if not lo_b < s_ < hi_b:
                continue
            ks = np.arange(int(kk[0]), int(kk[-1]) + 1, dtype=float)
            span = (float(w[0]), float(w[-1]))
            top = pulse_top(a, span)
            got = onset_standout(a, c_ + s_ * ks, span, top)
            run = onset_standout(a, np.interp(ks, K, T), span, top)
            if got is not None and run is not None and got >= max(TAIL_CLEAR, run * (1 + TAIL_GAIN)):
                kc = float(kk[len(kk) // 2])
                out.append((kc, float(c_ + s_ * kc)))
    return out


def map_count_off(regions, beats, span: tuple[float, float]) -> list[float]:
    """How many beats each tempo region counts over the music's (below 0: fewer) from span[0] to span[1]: each gap
    between two tracked beats there taken as the whole number of the map's beats it is near (within BEAT_CLEAR; a
    gap near none, the tracker off the beat or at another level of it for a while, counts as the map counts it),
    the map's beats across it less that number, summed in the region the gap's middle is in."""
    tm = TempoMap(regions)
    bt = np.sort(np.asarray(beats, dtype=float))
    bt = bt[(bt >= span[0] - 1e-6) & (bt <= span[1] + 1e-6)]
    mb = [tm.sec_to_beat(float(t)) for t in bt]
    off = [0.0] * len(tm.regions)
    for n in range(len(bt) - 1):
        x = mb[n + 1] - mb[n]
        whole = round(x)
        if whole >= 1 and abs(x - whole) < BEAT_CLEAR:
            mid = (bt[n] + bt[n + 1]) / 2
            off[next((j for j, r in enumerate(tm.regions) if mid < r[1]), len(tm.regions) - 1)] += x - whole
    return off


def counted_regions(regions: list, beats, K, T) -> list:
    """fit_tempo_map's regions with none counting half a beat or more over or under the music between the first
    and the last of its samples (K, T: the music's beat K at T s; map_count_off): such a region merged with the
    neighbour that leaves the merged region least off, from the one's start to the other's end (the last region
    then at the tempo that keeps the music's last sample, on to the song's end); [] when one region is left and
    it still is off: no map, a song's grid on one tempo rather than a beat lost. Until 1.9.1 nothing checked a
    region's count, and a map gave a region 16 beats where the music had 17 (beat_count)."""
    regions = [tuple(float(v) for v in r) for r in sorted(regions)]
    span = (float(T[0]), float(T[-1]))

    def merged(a_: int) -> list:
        r, s = regions[a_], regions[a_ + 1]
        b1 = s[3]
        if a_ + 2 == len(regions) and r[0] < span[1] and K[-1] > r[2]:
            b1 = r[2] + (float(K[-1]) - r[2]) * (s[1] - r[0]) / (span[1] - r[0])
        return regions[:a_] + [(r[0], s[1], r[2], b1)] + regions[a_ + 2:]
    while True:
        off = map_count_off(regions, beats, span)
        bad = [n for n, x in enumerate(off) if abs(x) >= 0.5]
        if not bad:
            return regions
        if len(regions) == 1:
            return []
        n = bad[0]
        tries = [(abs(map_count_off(rs, beats, span)[a_]), a_, rs)
                 for a_ in (n - 1, n) if 0 <= a_ < len(regions) - 1 for rs in [merged(a_)]]
        regions = min(tries)[2]


def on_grid_share(times, to_beat, spb: float, parts=(4, 3)) -> float:
    """The share of moments within SNAP_S of a grid's lines (to_beat: seconds to its beats): its quarter
    and third beats by default, (1,) its whole beats."""
    if not len(times):
        return 1.0
    on = 0
    for t in times:
        b = to_beat(float(t))
        on += min(abs(b - round(b * k) / k) for k in parts) * spb <= SNAP_S
    return on / len(times)


def grid_beats(beats, bpm: float, tm: "TempoMap | None" = None) -> np.ndarray:
    """A new song's tracked beats within SNAP_S of its grid's whole beats (the plain grid, which grid_lead
    put on the music, or the song's tempo map) put on them, before its levels are built on them: every
    block on a beat or a share of one is then on the grid's lines, as an editor shows them and a mapper
    snaps them, and every rule of the build is kept on the moments it is written at. A beat further off
    (a tracker that slipped in a break) stays, in time with the music. Until 1.9.0 the beats were the
    tracker's, a frame or two off the grid, and the grid off the music: nearly every block off the lines."""
    spb = 60.0 / bpm
    to_b = tm.sec_to_beat if tm is not None else (lambda t_: t_ / spb)
    to_s = tm.beat_to_sec if tm is not None else (lambda b_: b_ * spb)
    out = []
    for t in np.asarray(beats, dtype=float):
        g = to_s(round(to_b(float(t))))
        out.append(g if abs(g - t) <= SNAP_S else float(t))
    return np.asarray(out, dtype=float)


def shift_lyrics(lines: list | None, s: float) -> list | None:
    """Timed lyric lines [(start, text, end)] moved s seconds later (prepare_audio's shift), their
    section labels too."""
    if not lines or not s:
        return lines
    return Lyrics([(max(0.0, t0 + s), text, max(0.0, t1 + s)) for t0, text, t1 in lines],
                  [(max(0.0, t + s), x) for t, x in getattr(lines, "labels", [])])


# A song's saved lyrics are on its audio (save_song_lyrics moves them by the audio's lead-in or
# trim). Lyrics saved by other tools can be left in the recording's timing: then they come a lead-in
# early, and every sung entrance, hook and arc with them. Each line starting on a sung note (one
# starting LYRIC_FIT_BEFORE_S before to LYRIC_FIT_AFTER_S after its time tag) is a line that fits:
LYRIC_FIT_BEFORE_S = 0.15
LYRIC_FIT_AFTER_S = 0.35
LYRIC_FIT_MIN = 0.8      # moved by the audio's shift, at least this share of the lines fit ...
LYRIC_FIT_GAIN = 0.12    # ... and this much more of them than where they are: they are moved


def lyrics_fit(lines: list, onsets, off: float = 0.0) -> float:
    """The share of the sung lines (with words) that start on a sung note when moved off seconds."""
    on = np.asarray(onsets, dtype=float)
    starts = [t0 + off for t0, text, _ in lines if text.strip() and text != UNWRITTEN]
    if not starts or not len(on):
        return 0.0
    i0 = np.searchsorted(on, np.asarray(starts) - LYRIC_FIT_BEFORE_S)
    i1 = np.searchsorted(on, np.asarray(starts) + LYRIC_FIT_AFTER_S, side="right")
    return float(np.mean(i1 > i0))


def fix_saved_lyrics_timing(a: A.Audio, src: Path, move: float, info: dict | None) -> None:
    """The song's saved lyrics moved by `move` (its audio's lead-in or trim) when the separated voice
    says they were left in the recording's timing: moved, they fit the singing clearly better
    (a.lyrics_moved_by: the move, which save_lyric_moves keeps for the tools)."""
    a.lyrics_moved_by = 0.0
    if not a.lyrics or not move:
        return
    try:
        import vocals
        v = vocals.voice(Path(src)) if vocals.available() else None
    except Exception:                                       # (never let the check stop a build)
        v = None
    if v is None or not v.notes:
        return
    on = sorted(n["t"] for n in v.notes)
    now, moved = lyrics_fit(a.lyrics, on), lyrics_fit(a.lyrics, on, move)
    if moved >= LYRIC_FIT_MIN and moved - now >= LYRIC_FIT_GAIN:
        a.lyrics = shift_lyrics(a.lyrics, move)
        a.lyrics_moved_by = float(move)
        note = (f"the song's saved lyrics were in the recording's timing ({now:.0%} of the lines start on the singing): "
                f"used {move:+.2f} s later, where {moved:.0%} do; the saved file is left as it is")
        if info is not None:
            info["lyrics_moved"] = note
        print("lyrics timing: " + note, file=sys.stderr)


def save_voice_record(folder: Path, levels, audio: Path) -> None:
    """What each new level's build left without an arc on purpose (placement.build_level's voice_record:
    held notes past its budget of voice arcs, singing a dance danced on its words keeps the hands off, arcs
    it cut short on a count of such a dance, held notes, sung endings and hook words sung into a powerful double,
    the singing voice_arcs.complete found no arc for (with why: follow_voice's "no_arc"), the hooks it found), for
    audit.py: .bsmapper/voice_record.json, by "<characteristic>/<difficulty>",
    with the level's file (a mapper's level put in its place later is judged without it) and the size of
    the audio it was built on (after swap_audio.py the song is judged without it). levels: (characteristic,
    difficulty, file name, Level); the song's other levels keep theirs. A level written with no record of its
    own (derived from another: --derived) drops the one an earlier build of its place left; until 1.9.1 that
    was kept, and audit.py listed the new level's singing with no arc as left so by design."""
    import audit
    recs = {f"{ch}/{d}": {"file": fn, **lv.voice_record} for ch, d, fn, lv in levels if getattr(lv, "voice_record", None)}
    p = Path(folder) / ".bsmapper" / audit.RECORD_FILE
    if not recs and not p.exists():
        return
    size = Path(audio).stat().st_size
    try:
        old = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    if old.get("audio_size") != size:
        old = {}                                            # (built on other audio: nothing of it holds)
    written = {f"{ch}/{d}" for ch, d, _, _ in levels}
    keep = {k: v for k, v in (old.get("levels") or {}).items() if k not in written}
    keep.update(recs)
    if not recs and keep == (old.get("levels") or {}):
        return
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps({"about": "what each level's build left without an arc on purpose (audit.py lists it "
                                      "by design): held notes past its budget of voice arcs, singing a dance danced on "
                                      "its words keeps the hands off, arcs cut short on a count of such a dance, held "
                                      "notes, sung endings and hook words sung into a powerful double, the singing no "
                                      "arc could follow (with why), and the hooks it found (times in seconds)",
                             "audio_size": size, "levels": keep}, indent=1), encoding="utf-8")


def save_song_moves(folder: Path, path: str, shift_s: float = 0.0) -> None:
    """Keep the moves given with --moves in the song's folder, so later rebuilds find them; with
    shift_s (the song's audio was padded or cut at the start) their sections moved by it, so they
    fit song.egg, as the saved lyrics do."""
    dst = Path(folder) / ".bsmapper" / MOVES_FILE
    if Path(path).resolve() == dst.resolve() and not shift_s:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    if not shift_s or not (c.get("sections") or c.get("bar_line") is not None or c.get("bar_changes")):
        if Path(path).resolve() != dst.resolve():
            shutil.copy2(path, dst)
        return
    dropped: list = []
    dst.write_text(json.dumps(shift_moves(c, shift_s, dropped), indent=1, ensure_ascii=False), encoding="utf-8")
    if dropped:
        print(f"moves: {', '.join(dropped)} of {Path(path).name} lie in the audio cut from the song's start: left "
              f"out of its saved moves", file=sys.stderr)


def on_model_beat(a: A.Audio, src, bpm: float, beats, info: dict | None = None):
    """The song's beat (tracked at bpm) pulled onto the beats a trained beat tracker hears in it
    (beat_model.on_beat, when installed): where the song's strongest onsets are its off-beats (hi-hats,
    an off-beat bass) the tracker's beat sits half a beat off the music's, and every strong place and
    dance count with it. Used when the model's beat is the grid's, or twice or half as fast. The
    report's beat_model says how many of the model's beats sit on the beat, before and after; the
    blocks' timing is judged on it (a._tracked_beat: timing.for_build; check.py's grid, from the
    model's beats kept in the cache, timing.tracked_beat)."""
    import beat_model as BM
    a.model_downbeats = None
    a.model_fit = None
    new, how = BM.on_beat(a, Path(src), bpm, beats) if src is not None else (beats, {"status": "failed"})
    st = how["status"]
    if st != "used":
        if info is not None:
            info["beat_model"] = {"not installed": "not installed (pip install beat-this): the beat from the song's "
                                                   "strongest onsets",
                                  "another beat": f"not used: it hears another beat ({how.get('ratio', 0):.2f} of the "
                                                  "song's)"}.get(st, "not used (it failed on this recording)")
        return beats
    a.model_downbeats = how["downbeats"]                    # (the bars' beat 1: placement.music_bar)
    a.model_fit = how.get("fit")                            # (it counts half the beat: build_levels' slow_note)
    if info is not None:
        info["beat_model"] = {"model": BM.MODEL, "on_its_beats_before": round(how["on0"], 2),
                              "on_its_beats": round(how["on1"], 2)}
        if how.get("by") == "downbeats":
            info["beat_model"]["by"] = (f"its downbeats (its beat wavers between levels of the song's, {how['ratio']:.2f} "
                                        "of it): the shares are of its downbeats")
        if how.get("fit") == 1.5:
            info["beat_model"]["counts"] = ("two eighths of the song's dotted beat (a 6/8 feel): its bars' first beats and "
                                            "the beats a beat and a half after them")
        elif how["ratio"] > 1.5 and how.get("by") != "downbeats":
            info["beat_model"]["counts"] = "twice as fast as the song's beat: its every other beat from its bars' first"
        if how.get("fit") == 1.5 and how["on1"] >= how["on0"] + BM.DOWNBEATS_BETTER:
            note = (f"the beat tracked from the song's strongest onsets sat off the music's dotted beat (only {how['on0']:.0%} "
                    f"of the model's beats on it, the rest on its thirds): moved onto it ({how['on1']:.0%} on it)")
            info["beat_model"]["note"] = note
            print("beat: " + note, file=sys.stderr)
        elif how["half0"] > BM.MOVED and how["on1"] > how["half1"] and how.get("by") == "downbeats":
            note = (f"the beat tracked from the song's strongest onsets sat off the music's ({how['half0']:.0%} of the beat "
                    f"model's downbeats between its beats): moved onto them ({how['on1']:.0%} on the beat)")
            info["beat_model"]["note"] = note
            print("beat: " + note, file=sys.stderr)
        elif how["half0"] > BM.MOVED and how["on1"] > how["half1"]:
            note = (f"the beat tracked from the song's strongest onsets sat half a beat off the music's ({how['half0']:.0%} of "
                    f"the beat model's beats on its half beats): moved onto the model's beat ({how['on1']:.0%} on it)")
            info["beat_model"]["note"] = note
            print("beat: " + note, file=sys.stderr)
        if how.get("left_out"):
            lo = [f"{mmss(t0)}-{mmss(t1)}" for t0, t1 in how["left_out"]]
            info["beat_model"]["left_out"] = (f"{', '.join(lo)}: its beat there sat off the beat on both sides of it (it "
                                              "followed another layer of the music): the beat carried across")
        if how.get("not_followed"):
            nf = [f"{mmss(t0)}-{mmss(t1)}" for t0, t1 in how["not_followed"]]
            info["beat_model"]["not_followed"] = (f"{', '.join(nf)}: its beats there pulled the beat off the drums and "
                                                  "the kick (the beat tracked from the onsets stands out more): the "
                                                  "beat as tracked there")
        if how.get("tempo_changes"):
            # (the level keeps one BPM in its file: its blocks sit on the music's beat there all the same)
            ch = [f"{mmss(t0)}-{mmss(t1)} at {60.0 / b:.1f} BPM" for t0, t1, b in how["tempo_changes"]]
            info["beat_model"]["tempo_changes"] = ch
            print(f"beat: the song changes tempo ({'; '.join(ch)}; {bpm:g} BPM elsewhere): the beat is tracked at that "
                  "tempo there", file=sys.stderr)
    if getattr(a, "_tracked_beat", None) is not None:
        a._tracked_beat = (bpm, new)
    return new


def moves_bar_lines(choreo: dict | None) -> list[float]:
    """The music's bar lines the song's moves file gives (figures.bar_lines), none when it has none
    or they cannot be read (check_moves says why)."""
    import figures as FG
    try:
        return FG.bar_lines(choreo)
    except (TypeError, ValueError):
        return []


def shift_moves(c: dict | None, s: float, dropped: list | None = None) -> dict | None:
    """A moves file's sections and bar lines moved s seconds later (prepare_audio's shift): their
    times are the recording's, as its video plays it, like the lyrics' time tags. What the shift puts
    before the song's start (an intro cut from the audio) is left out and named in `dropped`: a section
    that ends there (one that only starts there starts at 0:00.00), a words section's place left out
    there, a bar change there, and the bar line (the first bar change after the cut becomes it, else the
    build finds the bars). Until 1.9.1 each was set to 0:00.00, a section to 0:00.00-0:00.00, which every
    later build stopped on (it ends before it starts), and the bar line to a beat 1 the music does not have."""
    if not c or not s or not (c.get("sections") or c.get("bar_line") is not None or c.get("bar_changes")):
        return c
    import figures as FG

    def text(t: float) -> str:
        t = round(max(0.0, t), 2)
        return f"{int(t // 60)}:{t % 60:05.2f}"

    def kept(v) -> bool:                                    # (still in the song once moved)
        return round(FG.parse_time(v) + s, 2) > 0.0

    def gone(what: str) -> None:
        if dropped is not None:
            dropped.append(what)
    out = dict(c)

    def moved(sec):
        if not isinstance(sec, dict):
            return sec
        if "from" in sec and "to" in sec:
            t0, t1 = FG.parse_time(sec["from"]) + s, FG.parse_time(sec["to"]) + s
            if text(t1) == text(t0) and t1 > t0:
                gone(f"section {sec['from']}-{sec['to']}")
                return None
            return {**sec, "from": text(t0), "to": text(t1)}
        if isinstance(sec.get("except"), list):             # (a words section's places left out)
            try:
                ex = [v for v in sec["except"] if kept(v)]
            except (TypeError, ValueError):
                return sec                                  # (check_moves says what is wrong with them)
            for v in sec["except"]:
                if v not in ex:
                    gone(f"the place {v} a words section leaves out")
            return {**sec, "except": [text(FG.parse_time(v) + s) for v in ex]}
        return sec
    if c.get("sections"):
        out["sections"] = [m for m in (moved(sec) for sec in c["sections"]) if m is not None]
    try:
        changes = c.get("bar_changes")
        if isinstance(changes, list):
            for v in changes:
                if not kept(v):
                    gone(f"the bar change {v}")
            changes = [v for v in changes if kept(v)]
            out["bar_changes"] = [text(FG.parse_time(v) + s) for v in changes]
        if c.get("bar_line") is not None:
            if kept(c["bar_line"]):
                out["bar_line"] = text(FG.parse_time(c["bar_line"]) + s)
            else:
                gone(f"the bar line {c['bar_line']}")
                ch = out.get("bar_changes") if isinstance(changes, list) else None
                if ch:                                      # (a bar change is a beat 1 of the bars too)
                    out["bar_line"] = min(ch, key=FG.parse_time)
                    out["bar_changes"] = [v for v in ch if v != out["bar_line"]]
                else:
                    out.pop("bar_line")
                    if "bar_changes" in out and not out["bar_changes"]:
                        out.pop("bar_changes")
    except (TypeError, ValueError):
        pass                                                # (check_moves says what is wrong with them)
    return out


def moves_shift(folder: Path, path: str | None) -> float:
    """How far the sections of a moves file given with --moves move onto a song's audio (as
    lyrics_shift: by audio_prep_shift); the song's own saved moves are on its audio already, and
    another song's saved moves on that song's (saved_on_audio)."""
    if not path or Path(path).resolve() == (Path(folder) / ".bsmapper" / MOVES_FILE).resolve():
        return 0.0
    return audio_prep_shift(folder) - saved_on_audio(path)


# ---------------------------------------------------------------------------
# lights
# ---------------------------------------------------------------------------
def light_show(notes: list[Note], beats, a: A.Audio, bpm: float, env: str | None = None, fmt: str = "v3", bombs=(),
               bar: int | None = None):
    """The song's lights for its environment `env` (lightshow.py): planned from the music (the audio and
    its beats, in seconds), lit from where it comes in to the last cut of `notes` (the final hit, which
    every light flashes and fades out of), a drop's dark beat only dim while one of `bombs` is in view;
    lightshow's writers put it into the file format. Its bars start on the beat `bar` of `beats` (0-3):
    by default the one the blocks count from (the audio's `bar_starts_on_beat`, as build_levels found
    it), else the music's own (placement.music_bar: the beat model's downbeats, else the bass drum).
    (Until 1.9.1 the lights counted their bars from the grid's first beat, whatever the music's.)
    (How hard a cut is swung follows the lights' strikes, which never depend on the bombs: make_lights.)"""
    import lightshow as LS
    if bar is None:
        bar = getattr(a, "bar_starts_on_beat", None)
    if bar is None:
        bar = music_bar(a, beats, (), downbeats=getattr(a, "model_downbeats", None))[0]
    return LS.make(notes, beats, a, bpm, env, fmt, bombs=bombs, bar=int(bar))


def make_lights(notes: list[Note], beats, a: A.Audio, bpm: float, env: str | None = None, fmt: str = "v3") -> list[dict]:
    """The show's basic light events (v2-style dicts on a plain grid): what the preview's sabers read."""
    import lightshow as LS
    return light_show(notes, beats, a, bpm, env, fmt).basic_events(LS.plain_beats(bpm))


FORMATS = ("v2", "v3", "v4")
LADDER_STEP = 0.2        # a new level should rate at least this far from its neighbours (1 = one whole difficulty)
LADDER_STEP_ONE_SIDE = 0.6   # a new level next to a kept one on one side only: this far per difficulty
LADDER_DENSITY_GAP = 0.95    # ... and plays at most this share of a kept harder level's swings a second (at least 1/this of an easier one's)


SPEED_REACH = 5         # pushes of note speed a level built between the song's levels may take to reach its room


def room_miss(r: float, want: tuple) -> float:
    """How far a rating is outside the room (lowest, highest) a level built between the song's own
    levels is given; 0 inside it."""
    return max(want[0] - r, r - want[1], 0.0)


def density_step_ok(r: float, r2: float, want: tuple, tol: float, s0: float, below, above) -> bool:
    """Whether a build tried for its density (rated r2) may replace the one in hand (rated r, s0 swings a
    second): not when that one's density is already between the song's easier and harder levels' (below,
    above: their swings a second, or None) and the new one rates further from the room (a busier build can
    rate lower): the ladder is judged by rating, and only the density's margin was at stake."""
    in_order = (below is None or s0 > below) and (above is None or s0 < above)
    return not (in_order and room_miss(r2, want) > max(room_miss(r, want), tol))


def by_speed(r: float, want: tuple, tol: float, bounds: tuple, try_speed, reach: int = SPEED_REACH):
    """A level whose blocks cannot reach its room by rating (the song has no more clear sounds for a
    busier one, or no calmer build plays fewer) moved there by its speed. try_speed(k) builds the same
    blocks with the note speed and reaction time of k pushes busier (k > 0) or calmer, never faster than
    the song's level above (level_targets), and returns (level, rating). Steps 1..reach the way the room
    is, keeps the one nearest it that still rates strictly between the song's levels beside it (bounds:
    their ratings, either None), and stops inside it. Returns (level, steps, rating), or None when none
    comes nearer."""
    miss = room_miss(r, want)
    if miss <= tol:
        return None
    way = 1 if r < want[0] else -1
    best = None
    for k in range(1, reach + 1):
        lv, r2 = try_speed(way * k)
        if (bounds[0] is not None and r2 <= bounds[0]) or (bounds[1] is not None and r2 >= bounds[1]):
            continue
        m2 = room_miss(r2, want)
        if m2 < (best[0] if best else miss) - 1e-9:
            best = (m2, lv, way * k, r2)
        if m2 <= tol:
            break
    return best[1:] if best else None


def body_walls_entry(lv: Level) -> dict:
    """The report's body_walls for a level (the walls that make the player lean and crouch with the
    song's dance), when its moves file gives the body moves."""
    note = getattr(lv, "body_note", None)
    if not note:
        return {}
    left = ", ".join(f"{k} {v}" for k, v in sorted(note["left_out"].items(), key=lambda kv: -kv[1]))
    return {"body_walls": f"{note['walls']} of the dance's {note['moves']} leans and crouches"
                          + (f" (no wall: {left})" if left else "")}


def multi_hits_entry(lv: Level) -> dict:
    """A level's report: its stacks, windows and towers (multihits.py), in v2 its sliders, in v4.1
    its NJS dips (njs_events.py)."""
    out = {}
    if getattr(lv, "multihits", None):
        out["multi_hits"] = lv.multihits
    if getattr(lv, "sliders", 0):
        out["sliders"] = lv.sliders
    dips = sum(1 for x in getattr(lv, "njs_events", None) or [] if x["d"] < 0 and not x["p"])
    if dips:
        out["njs_dips"] = dips
    return out


NJS_NOTE = ("levels with njs_dips ease the note speed down in their calm passages (NJS events, level files v4.1): "
            "ScoreSaber ranks only levels with one NJS throughout")


def njs_for_format(levels: dict, fmt: str, version: str, a, bpm: float) -> bool:
    """Levels written as v4.1 files (the first format with NJS events) get the NJS eased lower in
    their calm passages (njs_events.py): lv.njs_events, {b, p, e, d} on the plain beat grid
    (remap_beats moves them with the rest onto a song's tempo map). True when any level got some."""
    if fmt != "v4" or version.split(".")[:2] < ["4", "1"]:
        return False
    import njs_events as NE
    import timing as TM
    from bsmap import half_jump_beats
    got = False
    for lv in levels.values():
        hj_s = half_jump_beats(bpm, lv.njs, lv.offset) * 60.0 / bpm
        ev = NE.plan(lv, a, bpm, hj_s, TM.cut_times(lv.notes))
        lv.njs_events = NE.as_beats(ev, lambda t: t * bpm / 60.0)
        got = got or bool(ev)
        view_in_dips(lv, bpm)
    return got


def view_in_dips(lv: Level, bpm: float) -> int:
    """A One Saber level with NJS events (lv.njs_events, on the plain grid): the view pass again
    (view.clear_view) with its blocks moving as the events move them (view.Motion), as check.py and the
    preview judge it, and kept out of its walls. one_saber.py's pass ran at the base NJS, before the dips were
    planned; until 1.9.1 a block hidden only in a dip stayed hidden, and check.py reported it. An arc's or a
    chain's block that moves takes that end along (directions never change); a chain whose slices then leave
    the grid or meet another block goes, its block staying, and an arc then crowded goes (as
    add_one_saber_elements). Returns how many blocks moved."""
    import elements as E
    import view as VW
    ev = getattr(lv, "njs_events", None) or []
    if lv.characteristic != "OneSaber" or not ev or not lv.notes or lv.njs <= 0.01:
        return 0
    hj, far = VW.jump(bpm, lv.njs, lv.offset)
    motion = VW.Motion(lv.njs, far, [(e["b"] * 60.0 / bpm, e["p"], e["e"], e["d"]) for e in ev], max(n.t for n in lv.notes))
    was = {id(n): (n.x, n.y) for n in lv.notes}
    moved = VW.clear_view(lv.notes, lv.difficulty, lv.njs, hj, far, walls=lv.walls, motion=motion)
    if not moved:
        return 0
    went = [(n, was[id(n)]) for n in lv.notes if (n.x, n.y) != was[id(n)]]

    def new_spot(b, c, x, y):
        return next(((n.x, n.y) for n, (ox, oy) in went if n.c == c and (ox, oy) == (x, y) and abs(n.b - float(b)) < 1e-3),
                    None)
    raw = lv.raw if lv.raw is not None else {}
    arcs, chains = list(raw.get("sliders", [])), []
    for s in arcs:
        for kb, kx, ky in (("b", "x", "y"), ("tb", "tx", "ty")):
            to = new_spot(s[kb], s.get("c", 0), s.get(kx, 0), s.get(ky, 0))
            if to is not None:
                s[kx], s[ky] = to
    beat = 60.0 / bpm
    for ch in raw.get("burstSliders", []):
        to = new_spot(ch["b"], ch.get("c", 0), ch.get("x", 0), ch.get("y", 0))
        if to is not None:
            dx, dy = to[0] - ch["x"], to[1] - ch["y"]
            ch = {**ch, "x": to[0], "y": to[1], "tx": ch["tx"] + dx, "ty": ch["ty"] + dy}
            head = E.cube_at(lv.notes, float(ch["b"]), ch.get("c", 0), spot=to)
            cells, _ = E.chain_cells(ch)
            if head is None or not (0 <= ch["tx"] <= 3 and 0 <= ch["ty"] <= 2) or \
                    any(m is not head and abs(m.t - head.t) < 0.5 * beat and (m.x, m.y) in cells for m in lv.notes):
                continue
        chains.append(ch)
    crowded = {id(s) for s in E.crowded_arcs(lv.notes, arcs)}
    crowded |= E.run_orphans(lv.notes, arcs, crowded)
    arcs = [s for s in arcs if id(s) not in crowded]
    lv.raw = {**raw, "sliders": arcs, "burstSliders": chains}
    lv.arcs, lv.chains = len(arcs), len(chains)
    return moved


def drop_v2_extras(levels: dict, bpm: float | None = None) -> None:
    """The v2 format has no chains and (before its last revision) no arcs: leave both out. With
    `bpm`, each chain is written as a slider instead (its head block, then dots along its cut a hair
    apart, as maps made before chains did: multihits.chains_as_sliders)."""
    import multihits
    for lv in levels.values():
        if bpm:
            lv.sliders = multihits.chains_as_sliders(lv, bpm)
        lv.raw = {"sliders": [], "burstSliders": []}
        lv.arcs = lv.chains = 0


def level_data(lv: Level, fmt: str, beats, a, bpm: float, v4_version: str = "4.0.0", env: str | None = None,
               tm: TempoMap | None = None) -> dict:
    """The level file's content in the asked format, lit for the environment `env` (None: the
    default one). v4 keeps its lights in the song's lightshow file. tm: a new song's tempo map
    (fit_tempo_map), the level's objects counted by it already: the lights too, and a v3 file
    carries its tempos as BPM events."""
    import elements as E
    import lightshow as LS
    to_beat = tm.sec_to_beat if tm is not None else LS.plain_beats(bpm)
    if fmt == "v2":
        return E.beatmap_v2(lv.notes, lv.walls, lv.bombs,
                            LS.v2_events(light_show(lv.notes, beats, a, bpm, env, "v2", lv.bombs), to_beat))
    if fmt == "v4":
        return E.beatmap_v4(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []), v4_version,
                            getattr(lv, "njs_events", None))
    data = level_json(lv, beats, a, bpm, env, to_beat)
    if tm is not None:
        data["bpmEvents"] = [{"b": round(r[2], 4), "m": round((r[3] - r[2]) / (r[1] - r[0]) * 60.0, 6)} for r in tm.regions]
    return data


def write_song_v4(folder: Path, title: str, artist: str, bpm: float, a, beats, levels: dict, subtitle: str = "",
                  cover: str = "cover.png", one_saber: dict | None = None, info_version: str = "4.0.1",
                  level_version: str = "4.1.0", lufs: float = 0.0, env: str | None = None,
                  tm: TempoMap | None = None) -> None:
    """Info.dat v4, AudioData.dat (tempo), one lightshow file and the v4 level files of a new song
    (Info.dat 4.0.1 and level files 4.1.0 for Beat Saber 1.40 and later, 4.0.0 for 1.34.5 to 1.39).
    The lightshow is lit for the environment `env` from the hardest level. song.egg and the cover
    must already be in the folder. tm: the song's tempo map (fit_tempo_map), the levels' objects
    counted by it already: AudioData.dat holds its regions, the lights are counted by it too."""
    import elements as E
    import lightshow as LS
    info_a = sf.info(str(folder / "song.egg"))
    seconds = info_a.frames / info_a.samplerate
    sr_ = info_a.samplerate
    if tm is not None:
        regs = tm.regions
        bpm_data = [{"si": int(round(s0 * sr_)), "ei": int(round(s1 * sr_)) if i_ < len(regs) - 1 else info_a.frames,
                     "sb": round(b0, 6), "eb": round(b1 if i_ < len(regs) - 1 else tm.sec_to_beat(seconds), 6)}
                    for i_, (s0, s1, b0, b1) in enumerate(regs)]
    else:
        bpm_data = [{"si": 0, "ei": info_a.frames, "sb": 0, "eb": round(seconds * bpm / 60.0, 6)}]
    audio_data = {"version": "4.0.0", "songChecksum": "", "songSampleCount": info_a.frames, "songFrequency": info_a.samplerate,
                  "bpmData": bpm_data, "lufsData": []}
    (folder / "AudioData.dat").write_text(json.dumps(audio_data), encoding="utf-8")
    hardest = levels[max(levels, key=lambda d: DIFF_RANK[d])]
    every_bomb = [b for lv in list(levels.values()) + list((one_saber or {}).values()) for b in lv.bombs]
    (folder / "Lightshow.dat").write_text(                  # (one lightshow for every level: dim where any has bombs)
        json.dumps(LS.v4_lightshow(light_show(hardest.notes, beats, a, bpm, env, "v4", every_bomb),
                                   tm.sec_to_beat if tm is not None else LS.plain_beats(bpm)),
                   separators=(",", ":")), encoding="utf-8")
    entries = []
    for d, lv in sorted(levels.items(), key=lambda kv: DIFF_RANK[kv[0]]) + sorted((one_saber or {}).items(),
                                                                                key=lambda kv: DIFF_RANK[kv[0]]):
        (folder / lv.filename).write_text(json.dumps(level_data(lv, "v4", beats, a, bpm, level_version), separators=(",", ":")),
                                          encoding="utf-8")
        entries.append({"characteristic": lv.characteristic, "difficulty": d,
                        "beatmapAuthors": {"mappers": [GENERATOR], "lighters": [GENERATOR]},
                        "environmentNameIdx": 0, "beatmapColorSchemeIdx": 0,
                        "noteJumpMovementSpeed": lv.njs, "noteJumpStartBeatOffset": lv.offset,
                        "beatmapDataFilename": lv.filename, "lightshowDataFilename": "Lightshow.dat"})
    info = {"version": info_version,
            "song": {"title": title, "subTitle": subtitle, "author": artist},
            "audio": {"songFilename": "song.egg", "songDuration": round(seconds, 3), "audioDataFilename": "AudioData.dat",
                      "bpm": bpm, "lufs": round(float(lufs), 2), "previewStartTime": preview_start(a), "previewDuration": 10.0},
            "songPreviewFilename": "song.egg", "coverImageFilename": cover,
            "environmentNames": ["DefaultEnvironment"], "colorSchemes": [], "difficultyBeatmaps": entries}
    (folder / "Info.dat").write_text(json.dumps(info, indent=2), encoding="utf-8")


def level_json(lv: Level, beats, a, bpm: float, env: str | None = None, to_beat=None) -> dict:
    """v3 beatmap (arcs and chains need v3; every game version since 1.20 reads it), lit for `env`
    (to_beat: seconds to the level's beats, the plain grid by default)."""
    import elements as E
    import lightshow as LS
    return E.beatmap_v3(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []),
                        LS.v3_parts(light_show(lv.notes, beats, a, bpm, env, "v3", lv.bombs), to_beat or LS.plain_beats(bpm)))


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def write_song_cover(folder: Path, src: Path, title: str) -> str:
    """The song's cover: the art embedded in its audio file (cover_art.py: mp3, flac, m4a) when it
    has some, made square and 256-512 px as the mapping wiki wants (cover_art.fit_cover, with Pillow),
    else a 256 px gradient made from the title. Returns the file name written."""
    try:
        import cover_art
        got = cover_art.embedded_cover(src)
    except Exception:
        got = None
    if got:
        try:
            got = cover_art.fit_cover(*got)
        except Exception:  # noqa: BLE001  (the art as it is: check.py's note says what it lacks)
            pass
        img, ext = got
        (folder / ("cover" + ext)).write_bytes(img)
        return "cover" + ext
    write_cover(folder / "cover.png", title)
    return "cover.png"


def write_cover(path: Path, title: str):
    """A simple 256x256 gradient PNG, coloured from the title (no external libraries)."""
    h = zlib.crc32(title.encode("utf-8"))
    c1 = ((h >> 16) & 255, (h >> 8) & 255, h & 255)
    c2 = (255 - c1[1] // 2, c1[2] // 2, 255 - c1[0] // 3)
    rows = []
    for y in range(256):
        row = bytearray([0])
        for x in range(256):
            f = (x + y) / 510.0
            row += bytes(int(c1[i] * (1 - f) + c2[i] * f) for i in range(3))
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows), 9)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    path.write_bytes(png)


OGG_COMPRESSION = 0.3    # libsndfile's Vorbis compression level: 0.3 is quality ~0.7
OGG_COMPRESSION_AGAIN = 0.1   # ... for a song already in Vorbis encoded again (its loudness set): quality ~0.9


def level_audio(src: Path, workdir: Path) -> tuple[Path, dict]:
    """src at the loudness the game plays its own songs at (loudness.py: -6 LUFS, which the game turns
    down to their -11): a float WAV in workdir, or src itself when it is there already. Returns (the
    file, what was done)."""
    import loudness as LD
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    out, info = LD.to_game_level(y, sr)
    if "left" in info:
        return src, info
    dst = Path(workdir) / (re.sub(r"[^\w.-]+", "_", Path(src).stem)[:40] + ".level.wav")
    sf.write(str(dst), out, sr, subtype="FLOAT")
    return dst, info


def encode_ogg(data, sr: int, dst: Path, compression: float = OGG_COMPRESSION) -> None:
    """data (samples, channels) as an Ogg Vorbis file. In small blocks: libsndfile overflows the stack
    when a whole song is encoded in one call. At quality ~0.7 by default (about 190-220 kbps;
    libsndfile's own default, ~0.4, is about 120 kbps). Peaks over full scale stay (the game plays the
    file in floating point)."""
    with sf.SoundFile(str(dst), "w", samplerate=sr, channels=data.shape[1], format="OGG", subtype="VORBIS",
                      compression_level=compression) as f:
        for i in range(0, len(data), 4096):
            f.write(data[i:i + 4096])


def write_audio(src: Path, dst: Path, level: bool = True) -> dict:
    """src as the song's audio file dst (Ogg Vorbis, the game's own format), at the game's loudness
    (level_audio) unless level=False (already done). Returns what was done."""
    import tempfile
    done: dict = {}
    with tempfile.TemporaryDirectory() as td:
        if level:
            src2, done["loudness"] = level_audio(Path(src), Path(td))
        else:
            src2 = Path(src)
        info = sf.info(str(src2))
        if src2.suffix.lower() in (".ogg", ".egg") and info.subtype == "VORBIS":
            shutil.copy2(src2, dst)       # already what Beat Saber wants
            done["file"] = "copied"
            return done
        data, sr = sf.read(str(src2), dtype="float32", always_2d=True)
        again = sf.info(str(src)).subtype == "VORBIS"     # (a Vorbis song encoded again: a higher quality)
        encode_ogg(data, sr, dst, OGG_COMPRESSION_AGAIN if again else OGG_COMPRESSION)
        src_info = sf.info(str(src))
        done["file"] = f"converted from {src_info.format}/{src_info.subtype}"
    return done


def last_object_end(*groups: dict) -> float:
    """Where the last thing to hit or dodge in these levels ({difficulty: Level}) is (s): a block, a bomb, or
    the end of a wall to move for, as check.py counts them."""
    import music_walls as MW
    ends = [0.0]
    for group in groups:
        for lv in group.values():
            ends += [n.t for n in lv.notes] + [b.t for b in lv.bombs] + [w.t_end for w in lv.walls if MW._moving(w)]
    return max(ends)


def end_silence(duration: float, last: float) -> float:
    """Seconds of silence to add after a song of `duration` s whose levels' last object is at `last` s: none
    while it ends more than TAIL_AFTER_LAST_S after it, else up to END_AFTER_LAST_S after it."""
    return round(END_AFTER_LAST_S - (duration - last), 3) if last > 0 and duration - last <= TAIL_AFTER_LAST_S else 0.0


def pad_end(src: Path, workdir: Path, seconds: float) -> Path:
    """src (a WAV) with `seconds` of silence after it, as a float WAV in workdir."""
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    dst = Path(workdir) / (Path(src).stem[:40] + ".end.wav")
    with sf.SoundFile(str(dst), "w", samplerate=sr, channels=y.shape[1], format="WAV", subtype="FLOAT") as f:
        f.write(np.concatenate([y, np.zeros((int(round(seconds * sr)), y.shape[1]), dtype=np.float32)]))
    return dst


def tags(src: Path) -> tuple[str, str]:
    """(title, artist) from the audio file's tags, else from its name ("Artist - Title"), the artist "Unknown"
    when neither has one. A tag of spaces only is none (until 1.9.1 it was taken: an empty title or artist,
    and a song folder named "-  (generated)")."""
    title = artist = ""
    try:
        with sf.SoundFile(str(src)) as f:
            md = f.copy_metadata()
            title, artist = md.get("title", ""), md.get("artist", "")
    except Exception:  # noqa: BLE001
        pass
    title, artist = str(title or "").strip(), str(artist or "").strip()
    if not title:
        stem = src.stem.strip()
        if " - " in stem:
            artist2, title = (x.strip() for x in stem.split(" - ", 1))
            artist = artist or artist2
        title = title or stem
    return title, artist or "Unknown"


def preview_start(a: A.Audio) -> float:
    w = int(10 / a.hop_s)
    if len(a.rms) <= w:
        return 0.0
    c = np.convolve(a.rms, np.ones(w), mode="valid")
    return round(float(np.argmax(c) * a.hop_s), 2)


TITLE_NOTE = re.compile(r"\s*[\(\[]([^\)\]]*\b(?:edit|version|remaster(?:ed)?|mix|feat\.?|ft\.|featuring|explicit|clean|"
                        r"from|soundtrack|live|acoustic|remix)\b[^\)\]]*)[\)\]]", re.I)


def split_title(title: str) -> tuple[str, str]:
    """A store's track title into (song name, subtitle): notes in brackets about the version,
    a featured artist or the source ("(Radio Edit)", "(feat. X)", "(2012 Remaster)", "(From X
    Soundtrack)") go to the subtitle the game shows under the name; "[Explicit]" / "[Clean]" are
    dropped. Brackets that are part of the name ("Mira Tolu (Vela Suni)") stay."""
    notes = []

    def take(m):
        note = m.group(1).strip()
        if not re.fullmatch(r"(explicit|clean)", note, re.I):
            notes.append(note)
        return ""
    name = TITLE_NOTE.sub(take, title).strip(" -")
    return (name or title.strip()), "; ".join(notes)


def safe_name(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "", s).strip()


def info_names(folder: Path) -> tuple[str, str, str] | None:
    """(title, subtitle, artist) from a song folder's Info.dat (v2 or v4), or None."""
    try:
        info = json.loads((Path(folder) / "Info.dat").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    s = info.get("song")
    if isinstance(s, dict):
        return str(s.get("title") or ""), str(s.get("subTitle") or ""), str(s.get("author") or "")
    return str(info.get("_songName") or ""), str(info.get("_songSubName") or ""), str(info.get("_songAuthorName") or "")


def _plain(s: str) -> str:
    """Letters and digits only, in any script, letter case aside: names written differently compare."""
    return re.sub(r"[\W_]+", "", (s or "").casefold())


SAME_RECORDING_S = 0.1    # a song's audio further than this from the length its prep record gives a file: not made from it


def other_recording(folder: Path, src: Path, prep: dict) -> bool:
    """Is the song in `folder` made from another audio file than `src`, though its prep record `prep` names a
    file of that name (two albums' "01.mp3")? Its song.egg is not as long as `src` comes out the way the
    record says it was made (its start and end cut, silence added), within SAME_RECORDING_S. False when a
    length cannot be read (the name then decides)."""
    try:
        made = sf.info(str(Path(folder) / "song.egg")).duration
        given = sf.info(str(src)).duration
        want = (given - float(prep.get("cut_start_s", 0.0) or 0.0) - float(prep.get("cut_end_s", 0.0) or 0.0)
                + float(prep.get("pad_s", 0.0) or 0.0) + float(prep.get("tail_added_s", 0.0) or 0.0)
                + float(prep.get("end_silence_added_s", 0.0) or 0.0))
    except Exception:  # noqa: BLE001  (no audio, or one that cannot be read)
        return False
    return abs(made - want) > SAME_RECORDING_S


def built_before(places, src: Path, title: str, subtitle: str, artist: str) -> list[Path]:
    """The song folders this tool made (.bsmapper-created) in `places` that hold this song as built
    before: the same artist, and the same audio file (named in the folder's .bsmapper/audio_prep.json, and
    the song's audio not made from another: other_recording) or the same title with its subtitle (letter case, spaces
    and punctuation aside, without a [Custom] mark: a version note an older build kept in the title,
    "(... Remix)", is in the subtitle now). Until 1.9.1 a file's name was enough: another song of the artist's
    whose file had the same name ("01.mp3") was taken for it, its folder's name kept, and --force replaced it."""
    from upgrade_song import unmarked
    want = _plain(title) + _plain(unmarked(subtitle))
    out = []
    for place in places:
        try:
            subs = sorted(p for p in Path(place).iterdir() if p.is_dir() and (p / ".bsmapper-created").is_file())
        except OSError:
            continue
        for p in subs:
            names = info_names(p)
            if names is None or _plain(names[2]) != _plain(artist):
                continue
            try:
                prep = json.loads((p / ".bsmapper" / "audio_prep.json").read_text(encoding="utf-8"))
                source = prep.get("source")
            except (OSError, ValueError, AttributeError):
                prep, source = {}, None
            if (source == src.name and not other_recording(p, src, prep)) or _plain(names[0]) + _plain(unmarked(names[1])) == want:
                out.append(p)
    return out


def song_folder(out: Path, src: Path, title: str, subtitle: str, artist: str, name: str | None = None,
                game: str | None = None) -> tuple[Path, dict]:
    """Where a new song goes: <out>/<name> (--folder-name), else <out>/"<artist> - <title> (generated)".
    When no folder of that name is in `out` but this tool built the song before (built_before) in
    `out` or in the game's CustomLevels under another name (its title written otherwise then), that
    name: the game keeps a custom song's play counts, scores and favourites by its folder name. Returns
    (the folder, what the report says about its name: {} when nothing)."""
    out = Path(out)
    if name:
        return out / safe_name(name), {}
    folder = out / safe_name(f"{artist} - {title} (generated)")
    if folder.exists():
        return folder, {}
    places = [out]
    try:
        import game as G
        g = G.find_game(out, game)
        cl = g / G.DATA_DIR / "CustomLevels" if g else None
        if cl is not None and cl.is_dir() and cl.resolve() != out.resolve():
            places.append(cl)
    except Exception:  # noqa: BLE001  (no game found: only the output folder is looked in)
        pass
    found = built_before(places, src, title, subtitle, artist)
    names = sorted({p.name for p in found})
    if len(names) == 1 and names[0] != folder.name:
        here = [p for p in found if p.parent.resolve() == out.resolve()]
        return out / names[0], {"folder_kept": (
            f"named as this song's folder built before ({here[0] if here else found[0]}): the game keeps a custom "
            "song's play counts, scores and favourites by its folder name" + ("" if here else
            "; install it in place of that folder") + " (--folder-name sets another name)")}
    if len(names) > 1:
        return folder, {"built_before_as": [str(p) for p in found]}
    return folder, {}


def time_plain_lyrics(a: A.Audio, plain: list[str], info: dict | None = None) -> Lyrics:
    """Plain lyrics (sung lines with no times) timed from the song's separated voice (align.time_plain:
    the aligner places every line in order over the whole voice, and leaves out the lines it cannot
    fit). a.plain_timed keeps what it found (save_song_lyrics writes it as the song's lyrics);
    the report's lyrics_timed says how many lines were placed and why the others were left out.
    Without the separated voice or the aligner the song is built with no lyrics, and it says so."""
    a.plain_timed = None
    got, why = None, None
    if getattr(a, "voice", None) is None or not getattr(a, "voice_src", None):
        why = "the voice is not separated (install a separator)"
    else:
        try:
            import align
            import vocals
            got = align.time_plain(vocals.stem_path(Path(a.voice_src)), plain)
            why = None if got is not None else "the word aligner is not installed (torchaudio)"
        except Exception as e:                              # never let the extra stop a build
            why = f"the aligner failed: {e}"
    if got is None or not got.get("lines"):
        note = (f"plain lyrics ({len(plain)} lines with no times) not timed: {why}; built with no lyrics" if why else
                f"plain lyrics: none of their {len(plain)} lines is sung as written in this recording; built with no lyrics")
        print("lyrics: " + note, file=sys.stderr)
        if info is not None:
            info["lyrics_timed"] = note
        return Lyrics()
    a.plain_timed = got
    left = got.get("left_out", [])
    if info is not None:
        info["lyrics_timed"] = {
            "placed": f"{len(got['lines'])} of {len(plain)} lines, timed from the voice (they had no times)",
            **({"left_out": [f'"{text[:40]}": {why_}' for text, why_ in left[:6]]
                + ([f"... {len(left) - 6} more"] if len(left) > 6 else [])} if left else {})}
    if left:
        print(f"lyrics: {len(left)} of the {len(plain)} plain lines left out (not sung there as written)", file=sys.stderr)
    return Lyrics(got["lines"])


def attach_words(a: A.Audio, info: dict | None = None) -> None:
    """When each lyric word is sung (align.py, with the separated voice and torchaudio): the hook
    and the echo words are then placed on their own words, not estimated from the line's time. The
    lines then start where the voice sings them (align.on_voice: a.lyric_moves, kept by save_lyric_moves)."""
    a.words = None
    a.lyric_moves = None
    if not getattr(a, "lyrics", None) or getattr(a, "voice", None) is None:
        return
    got = None
    try:
        import align
        import vocals
        got = align.voice_words(vocals.stem_path(Path(a.voice_src)), a.lyrics) if getattr(a, "voice_src", None) else None
    except Exception as e:
        print(f"word alignment skipped: {e}", file=sys.stderr)
        got = None
    a.words = got[0] if got else None
    if info is not None:
        info["words"] = (f"aligned: {sum(1 for w in a.words if w['score'] >= 0.45)} of {len(a.words)} words sure"
                         if a.words else "not aligned (the lyrics' line times are used)")
    if a.words:
        # (the lines where the voice sings them: lyrics timed early or late all through, or in a part)
        given = list(a.lyrics)
        lines, moves, how = got[1], got[2], got[3]
        moved = [(t0, text, new[0]) for (t0, text, _), new, m in zip(given, lines, moves) if m]
        ended = set(how.get("stopped") or [])               # (lines ended where the voice stops: align.voice_stops)
        # (lyrics the build moved by the audio's lead-in: every line kept, so the tools read them moved too;
        # a line ended where the voice stops carries its end)
        a.lyric_moves = [(t0, text, new[0]) + ((new[2],) if i in ended else ())
                         for i, ((t0, text, _), new) in enumerate(zip(given, lines))
                         if getattr(a, "lyrics_moved_by", 0.0) or moves[i] or i in ended]
        stops = len(ended)
        if moved or stops:
            a.lyrics = Lyrics(lines, getattr(a.lyrics, "labels", []))
        if stops and info is not None:
            info["lyrics_stops"] = (f"{stops} line{'s' if stops != 1 else ''} ran on to the next line's time over a pause "
                                    "in the singing (no empty time tag where the voice stops): ended where the voice stops")
        if moved:
            n = len(moved)
            ways = ", ".join(f"{how[k]} {w}" for k, w in (("own", "by their own first word"),
                                                         ("near", "as the lines near them"),
                                                         ("song", "as the song's lines"),
                                                         ("words", "within their own sure words"),
                                                         ("pause", "where the voice comes in after a pause"),
                                                         ("silence", "from a silence before them to where the voice "
                                                                     "comes in")) if how.get(k))
            note = (f"{n} of {len(given)} lines moved where the voice sings them ({ways}; median {how['median']:+.2f} s: "
                    f"the lyrics' times were {'early' if how['median'] > 0 else 'late'})")
            if info is not None:
                info["lyrics_on_voice"] = note
            if abs(how["median"]) >= 0.3:
                print("lyrics timing: " + note, file=sys.stderr)
        mm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"                                        # noqa: E731
        for i, t0, t in align.sung_after_pause(given, a.words):              # (the words by the lines as given)
            note = (f"the line \"{str(given[i][1])[:40]}\" ({mm(t0)}) is sung after the pause the lyrics end it with "
                    f"({mm(float(given[i][2]))}), from {mm(t)}: the lyrics may have the line and the pause swapped "
                    "(look at the lyrics there)")
            if info is not None:
                info.setdefault("lyrics_timing", []).append(note)
            print("lyrics timing: " + note, file=sys.stderr)


def attach_singing(a: A.Audio, src: Path, lyrics, saved_lyrics_move: float = 0.0, instrumental: bool = False,
                   title: str = "", hook_offset: float = 0.0, info: dict | None = None) -> None:
    """build_levels' first steps, the singing: the lyric lines as the build sings them (song_lines), the
    separated voice and parts (attach_voice), plain lyrics timed from the voice (time_plain_lyrics), the hook's
    words, the lines moved to where the voice sings them (attach_words), and then what is read off the final
    lines: the voice's syllable attacks and the lines' gaps (voice_lines), a lead instrument's line where nobody
    sings (attach_lead). Until 1.9.1 the attacks and the lead line were read before plain lyrics were timed and
    before attach_words moved the lines (plain lyrics had no attacks; a moved line kept those of where it had been)."""
    song_lines(a, lyrics, src, saved_lyrics_move, info)
    attach_voice(a, src, info)
    if getattr(lyrics, "plain", None):
        a.lyrics = time_plain_lyrics(a, lyrics.plain, info)
    a.instrumental = bool(instrumental)                     # (no singing: the separated voice is an instrument)
    a.hook_words = hook_words(title, a.lyrics)
    a.hook_offset = hook_offset
    attach_words(a, info)
    voice_lines(a, info)
    attach_lead(a, info)


DENSITY_CATCH_UP = 3      # at most this many steps busier (each about 10% more hits) ...
DENSITY_AIM = 0.95        # ... towards this share of the human maps' median density of the difficulty
PACE_REACH = 2            # --pace: up to this many steps more where its own land on the same hits
LADDER_EVEN = 0.65        # a level whose step up from the level below is under this share of its
LADDER_EVEN_MAX = 3       # step to the level above is built up to this many steps busier
EASY_RATING_MAX = 1.6     # an Easy never rates above this (as in ladder.py)
LADDER_FIX_STEPS = 3      # a finished level about as hard as the one under it: built up to this many steps
                          # busier (or the one under it this many calmer) to part them
LADDER_BUSY_SHARE = 0.95  # ... and never as busy as the level above it: at most this share of its swings


def even_finished_ladder(levels: dict, finished, measure, pushes: dict, info: dict | None = None) -> None:
    """A new song's neighbouring levels less than ladder.MIN_STEP apart as its report rates them
    (finished: with their arcs, chains, stacks, bombs and walls) play about the same, and check.py
    says so. From the easiest pair up, the harder of the two is built up to LADDER_FIX_STEPS steps
    busier (and faster) while it stays MIN_STEP under the level above it and sparser than it
    (LADDER_BUSY_SHARE of its swings at most, as the even step keeps them); where that does not part
    them (a song with no more sounds for it, a level already nearly as busy as the next), the easier
    one up to that many steps calmer while it stays MIN_STEP over the level below it and busier than
    it. The build that parts them most is kept (the report's ladder_evened: {level: its steps}); a
    pair still closer than MIN_STEP goes in ladder_uneven. `finished(d, steps)`: level d built that
    many steps busier, its elements added; `measure(level)`: (its rating, its swings a second);
    `pushes`: {level: the steps it was built with}, kept up to date."""
    from ladder import MIN_STEP
    order = sorted(levels, key=lambda x: DIFF_RANK[x])
    m = {d: measure(levels[d]) for d in order}
    for i in range(1, len(order)):
        lo, hi = order[i - 1], order[i]
        gap = m[hi][0] - m[lo][0]
        if gap >= MIN_STEP:
            continue
        above = m[order[i + 1]] if i + 1 < len(order) else None     # (hi stays a step under it, and sparser)
        below = m[order[i - 2]] if i >= 2 else None                 # (lo stays a step over it, and busier)
        best = None                                         # (gap, level, its new build, its steps, (rating, swings/s))
        for d, way in ((hi, 1), (lo, -1)):
            for k in range(1, LADDER_FIX_STEPS + 1):
                steps = pushes.get(d, 0) + way * k
                lv = finished(d, steps)
                r, sps = measure(lv)
                if d == hi and above is not None and (r > above[0] - MIN_STEP or sps >= LADDER_BUSY_SHARE * above[1]):
                    break
                if d == lo and below is not None and (r < below[0] + MIN_STEP or below[1] >= LADDER_BUSY_SHARE * sps):
                    break
                g = r - m[lo][0] if d == hi else m[hi][0] - r
                if g > (best[0] if best else gap) + 1e-6:
                    best = (g, d, lv, steps, (r, sps))
                if g >= MIN_STEP:
                    break
            if best and best[0] >= MIN_STEP:
                break
        if best:
            _, d, lv, steps, m[d] = best
            levels[d], pushes[d] = lv, steps
            if info is not None:
                info.setdefault("ladder_evened", {})[d] = steps
        if m[hi][0] - m[lo][0] < MIN_STEP and info is not None:
            info.setdefault("ladder_uneven", {})[hi] = (
                f"rated {m[hi][0]:.2f}, {m[hi][0] - m[lo][0]:.2f} over the {lo} ({m[lo][0]:.2f}): built busier, and the "
                f"{lo} calmer, up to {LADDER_FIX_STEPS} steps, they stay about the same level")


WORD = re.compile(LW.WORD_PAT)              # a word in any script (Latin, Persian, Cyrillic...)


HOOK_STOPWORDS = {"the", "and", "you", "your", "for", "with", "that", "this", "are", "was", "but", "not",
                  "all", "from", "into", "its", "his", "her", "our", "out", "off", "can", "get", "got", "she",
                  "him", "they", "them", "who", "what", "when", "where", "how", "feat"}
HOOK_COMMON = 2.0   # a title word sung in more than this many times as many lines as the rarest one: an everyday word


def hook_words(title: str, lyrics: list | None) -> set:
    """The song's hook: the title's words (3+ letters), not counting little words ("the", "you")
    nor a word the song sings in far more lines than the other title words (HOOK_COMMON): when
    a title word is in nearly every line ("the one I see ..."), it is an everyday word there and
    the hook is the title's other words.
    When the lyrics never sing them (the lyrics are in another script than the title, or the
    title is not sung), the word that opens the most lines, if it opens at least three (a chorus
    that starts every line with it)."""
    words = {w for w in WORD.findall(title.lower()) if len(w) >= 3} - HOOK_STOPWORDS \
            or {w for w in WORD.findall(title.lower()) if len(w) >= 3}
    lines = [text for _, text, _ in (lyrics or [])]
    sung = lambda ws: any(any(v.startswith(h) or h.startswith(v) for v in WORD.findall(x.lower()) if len(v) >= 3
                              for h in ws) for x in lines)
    if len(words) > 1 and lines:
        n = {w: sum(1 for x in lines if w in WORD.findall(x.lower())) for w in words}
        rare = min((c for c in n.values() if c), default=0)
        if rare:
            words = {w for w in words if n[w] <= HOOK_COMMON * rare} or words
    if len(words) >= 3 and lines:
        # a title phrase of three words or more ("a road full of lights") is one hook, carried by
        # its last word: every one of them a powerful double would make a whole line of them
        order = [w for w in WORD.findall(title.lower()) if w in words]
        last = next((w for w in reversed(order) if sung({w})), None)
        if last:
            words = {last}
    if not lines or (words and sung(words)):
        return words
    first = {}
    for x in lines:
        ws = [w for w in WORD.findall(x.lower()) if len(w) >= 3]
        if ws:
            first[ws[0]] = first.get(ws[0], 0) + 1
    best = max(first.items(), key=lambda kv: kv[1], default=(None, 0))
    return {best[0]} if best[1] >= 3 else words


UNLYRICED_MIN_S = 4.0     # the voice singing this long with no lyric line over it: the lyrics leave something out
UNLYRICED_LOUD = 0.3      # (singing: the separated voice at least this share of its loud level)
UNLYRICED_GAP_S = 1.0     # (a breath this short does not split a stretch)


def unlyriced_singing(a: A.Audio) -> list[tuple[float, float]]:
    """Where the separated voice sings for UNLYRICED_MIN_S or more with no timed lyric line over
    it. Timed lyrics often write a repeated chorus as one label line ("Chorus x2"), skip a
    repeat, or have wrong times in a stretch; there the generator treats the singing as an
    instrument (no vocal entrances, no hook, no arcs). Each stretch is worth a look at the
    lyrics. (A separated "voice" can also be a lead instrument: listen before adding lines.)"""
    v, lyr = getattr(a, "voice", None), getattr(a, "lyrics", None) or []
    if v is None or not lyr:
        return []
    hop = v.a.hop_s
    loud = float(np.percentile(v.a.rms, 95)) or 1.0
    k = max(1, int(0.2 / hop))
    sung = np.convolve(v.a.rms, np.ones(k) / k, mode="same") >= UNLYRICED_LOUD * loud
    covered = np.zeros(len(sung), dtype=bool)
    for i, (t0, _, t1) in enumerate(lyr):
        nxt = lyr[i + 1][0] if i + 1 < len(lyr) else (t1 or t0 + 4.0)
        end = max(t1 or 0.0, min(nxt, t0 + 8.0))          # (a line runs to the next one, 8 s at most)
        covered[max(0, int((t0 - 1.0) / hop)):int((end + 0.5) / hop) + 1] = True
    free = sung & ~covered
    out: list[tuple[float, float]] = []
    f = 0
    while f < len(free):
        if not free[f]:
            f += 1
            continue
        g = f
        while g < len(free) and (free[g] or free[g:g + int(UNLYRICED_GAP_S / hop)].any()):
            g += 1
        out.append((f * hop, g * hop))
        f = g + 1
    return [(round(s, 1), round(e, 1)) for s, e in out if e - s >= UNLYRICED_MIN_S]


CRAMMED_WPS = 8.0         # lines in a row whose words come faster than this many a second (nobody sings that
CRAMMED_WORDS = 10        # fast; at least this many words): their time tags are wrong there
RUSHED_LINE_S = 1.0       # a line of 3 words or more lasting under this is rushed; when RUSHED_SHARE of the
RUSHED_SHARE = 0.25       # lines are, the times look squeezed (made for a shorter or faster version)
EARLY_END = 0.7           # (then also said: the last line comes before this share of the song)
UNWRITTEN = "\u2026"     # the text of a sung line whose words the lyrics leave out (it has no words)
# a label for a sung part (not an intro, outro or instrumental part)
SUNG_LABEL = re.compile(r"(?i)^\W*(?:chorus|chrous|verse|pre-?chorus|bridge|hook|refrain|repeat)\b")


LABEL_PART_S = 30.0       # a part a label stands for is sung within this long after it, each time it is sung ("x2")


def unwritten_singing(a: A.Audio) -> list[tuple[float, float]]:
    """Where a section label in the timed lyrics ("Chorus x2", "Chorus 2 x") stands for singing
    the lyrics do not write out: the voice's stretches with no line over them (unlyriced_singing)
    that start after such a label, before the next written line and within LABEL_PART_S for each
    time the label says the part is sung. Each becomes a sung line with no words (UNWRITTEN) in
    a.lyrics, so the singing there is mapped as singing (vocal entrances, held notes), not as an
    instrument; nothing in it is placed by its words (a hook word, a shout). Returns those
    stretches."""
    lyr = getattr(a, "lyrics", None) or []
    if getattr(a, "voice", None) is None:
        return []
    starts = sorted(t0 for t0, text, _ in lyr if text != UNWRITTEN)
    spans = []
    for tl, text in getattr(lyr, "labels", []):
        if SUNG_LABEL.match(text):
            m = re.search(r"(\d+)\s*[x×]|[x×]\s*(\d+)", text.lower())
            times = max(1, min(4, int(m.group(1) or m.group(2)))) if m else 1
            nxt = next((t for t in starts if t > tl + 0.05), float("inf"))
            spans.append((tl, min(nxt, tl + LABEL_PART_S * times)))
    if not spans:
        return []
    out = []
    for s, e in unlyriced_singing(a):
        for l0, l1 in spans:
            if l0 - 1.0 <= s < l1:
                out.append((s, min(e, l1)))
                break
    if out:
        a.lyrics = Lyrics(sorted(list(lyr) + [(s, UNWRITTEN, e) for s, e in out]), lyr.labels)
    return out


TAIL_SINGING_S = 8.0      # the voice singing this long after the last lyric line: the lyrics stop early


LYRICS_END_S = 1.0      # a line starting this close to the song's end, or after it, is not sung in it


def after_the_end(lyrics, duration: float | None, info: dict | None = None):
    """The timed lyrics without the lines that start in the song's last LYRICS_END_S or after its end (lyrics
    of a longer version: the repeats sung on after this recording fades out), each line ending by the song's
    end; said in the report's lyrics_timing. Lyrics with no lines (plain) are as they are."""
    if not lyrics or not duration or not len(lyrics):
        return lyrics
    cut = float(duration) - LYRICS_END_S
    kept = [(t0, text, min(float(t1), float(duration))) for t0, text, t1 in lyrics if float(t0) < cut]
    late = len(lyrics) - len(kept)
    if not kept:
        return lyrics
    if not late:                                            # (the last line's end by the song's end, also when no
        if all(float(t1) <= float(duration) for _, _, t1 in lyrics):     # line is cut: until 1.9.0 only then)
            return lyrics
        return Lyrics(kept, getattr(lyrics, "labels", []), getattr(lyrics, "plain", None))
    mm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"  # noqa: E731
    note = (f"{late} line{'s' if late != 1 else ''} of the lyrics start{'s' if late == 1 else ''} after the song "
            f"ends ({mm(float(duration))}): lyrics of a longer version, left out")
    if info is not None:
        info.setdefault("lyrics_timing", []).append(note)
    print("lyrics timing: " + note, file=sys.stderr)
    return Lyrics(kept, getattr(lyrics, "labels", []), getattr(lyrics, "plain", None))


def song_lines(a, lyrics, src: Path, move: float, info: dict | None) -> None:
    """a.lyrics: the timed lyrics as the build sings them: the song's saved ones moved by its audio's prep when
    the voice says they were left in the recording's timing (fix_saved_lyrics_timing), then without the lines
    after the song's end (after_the_end), on the times they are sung at (until 1.9.0 the end was cut first: moved
    later, a line cut at the end could start after it, moved earlier, a line sung before the end was gone), and the
    notes on badly timed lyrics (lyrics_timing_notes)."""
    a.lyrics = lyrics or []
    fix_saved_lyrics_timing(a, src, move, info)
    a.lyrics = after_the_end(a.lyrics, getattr(a, "duration", None), info)
    if info is not None and a.lyrics:
        notes = lyrics_timing_notes(a.lyrics, a.duration)
        if notes:
            info["lyrics_timing"] = info.get("lyrics_timing", []) + notes
            for n in notes:
                print("lyrics timing: " + n + " (compare other search results: align.py --lyrics)", file=sys.stderr)


def lyrics_timing_notes(lines: list | None, duration: float | None = None) -> list[str]:
    """Signs that synced lyrics are badly timed (the search result closest in length can be): lines
    in a row whose words come faster than anyone sings (a verse squeezed into a few seconds, the last
    lines stacked in the last seconds), or a quarter of the lines or more lasting under a second (the times
    of a shorter or faster version; the lyrics then also end early). One note per finding, saying
    where; an empty list when nothing looks wrong."""
    if not lines:
        return []
    mm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"  # noqa: E731
    words = [len(WORD.findall(text)) for _, text, _ in lines]
    notes = []
    crammed = [False] * len(lines)
    for i in range(len(lines)):
        for j in range(i + 1, min(len(lines), i + 8)):
            w = sum(words[i:j + 1])
            if w >= CRAMMED_WORDS and w > CRAMMED_WPS * max(lines[j][2] - lines[i][0], 1e-3):
                crammed[i:j + 1] = [True] * (j - i + 1)
    i = 0
    while i < len(lines):
        if not crammed[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(lines) and crammed[j + 1]:
            j += 1
        notes.append(f"{j - i + 1} lines ({sum(words[i:j + 1])} words) in {lines[j][2] - lines[i][0]:.1f} s at "
                     f"{mm(lines[i][0])}: faster than anyone sings, so their times are wrong there")
        i = j + 1
    rushed = sum(1 for (t0, _, t1), w in zip(lines, words) if w >= 3 and t1 - t0 < RUSHED_LINE_S)
    if len(lines) >= 8 and rushed >= RUSHED_SHARE * len(lines):
        n = (f"{rushed} of {len(lines)} lines last under {RUSHED_LINE_S:.0f} s: the times look squeezed "
             "(made for a shorter or faster version of the song)")
        if duration and lines[-1][0] < EARLY_END * duration:
            n += f", and the last line comes at {mm(lines[-1][0])} of {mm(duration)}"
        notes.append(n)
    return notes


def attach_lead(a: A.Audio, info: dict | None = None) -> None:
    """A lead instrument's line where nobody sings (lead.py: a violin, a sax...), followed with arcs
    like the voice: `a.lead`, None when the song has none (or its parts were not separated)."""
    a.lead = None
    try:
        import lead as LD
        a.lead = LD.lead_line(a)
    except Exception as e:                                  # never let the extra stop a build
        print(f"lead line skipped: {e}", file=sys.stderr)
    if info is not None and getattr(a, "parts", None):
        ld = a.lead
        info["lead"] = (f"a lead instrument plays {ld.minutes * 60:.0f} s where nobody sings ({ld.share:.0%} of the song): "
                        f"{len(ld.notes)} notes, {len(ld.holds)} held" if ld is not None
                        else "no lead instrument line where nobody sings")


def attach_voice(a: A.Audio, src: Path, info: dict | None = None) -> None:
    """The song's voice on its own (vocals.py, when the Demucs separator is installed): where
    each sung note starts becomes the generator's "sung note" signal (instead of a guess from the
    mixed song), and its held notes and runs of re-sung syllables become arcs and chains. Its
    syllables' attacks inside the lyric lines are read once the lines are final (voice_lines)."""
    if hasattr(a, "voice"):
        return
    a.voice = None
    a.parts = None
    model = None
    try:
        import vocals
        if vocals.available():
            a.voice = vocals.voice(Path(src))
            a.voice_src = str(src)
            model = vocals.stem_model(vocals.cached_stem(Path(src)))
        # the drums, bass and other instruments on their own (Demucs): held lead notes and bass hits,
        # with the pitch of a lead instrument's line (lead.py)
        a.parts = vocals.parts(Path(src), pitch=True)
    except Exception as e:                                  # never let the extra stop a build
        print(f"vocal separation skipped: {e}", file=sys.stderr)
        a.voice = None
    if info is not None:
        info["voice"] = (f"separated ({model or 'cached'}): {len(a.voice.notes)} sung notes, {len(a.voice.holds)} held, "
                         f"{len(a.voice.runs)} runs" if a.voice
                         else "not separated (install audio-separator or demucs to follow the voice closely)")
        info["parts"] = "separated: drums, bass, other" if a.parts else "not separated (install demucs)"
    if a.voice is None:
        return
    a.voice.split_holds(a.onsets)                          # (a held note ends at the next syllable's attack)
    unwritten = unwritten_singing(a)                       # (lines with no words in a.lyrics)
    if unwritten and info is not None:
        mm_ = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"  # noqa: E731
        info["lyrics_unwritten"] = [f"{mm_(s)}-{mm_(e)}" for s, e in unwritten]
        print("sung where a section label stands for lines the lyrics do not write out, at "
              + ", ".join(info["lyrics_unwritten"]) + ": mapped as singing with no words (write the lines in to "
              "place their hook words and shouts too)", file=sys.stderr)
    sing = np.zeros_like(a.flux)
    for n in a.voice.notes:
        f = a.frame(n["t"])
        # a phrase's first note (after a breath): up to a strong vocal entrance (a two-hand hit), but
        # not the powerful same-way kind, which is kept for the hook and the finale; a note sung on
        # from the one before: a plain sung note
        v = 0.45 + 0.3 * min(n["strength"], 1.2) if not n["joined"] else min(0.6, 0.45 * n["strength"])
        sing[max(0, f - 2):f + 3] = np.maximum(sing[max(0, f - 2):f + 3], v)
    a.sing_mix, a.sing = getattr(a, "sing", None), sing


def voice_lines(a: A.Audio, info: dict | None = None) -> None:
    """What the separated voice sings inside the lyric lines as the build sings them: its syllables'
    attacks (a.syll, a.voice_attacks) and where it sings with no line over it (the report's lyrics_gaps).
    Read once the lines are final: plain lyrics timed from the voice (time_plain_lyrics) and lines moved
    to where the voice sings them (attach_words). Until 1.9.1 attach_voice read them off the lines as given:
    plain lyrics, not timed yet, had no attacks at all (no sung tag to end on, no hook entrance, no landing
    block for an arc), and a line moved onto the voice kept the attacks of where the lyrics had put it."""
    if getattr(a, "voice", None) is None:
        return
    # where the voice starts a syllable at all, raspy or shouted ones too (a block between the
    # beats may go on one; nothing else reads this)
    syll = np.zeros_like(a.flux)
    # where the voice attacks a syllable (its own onsets, raspy ones too; sharp, unlike where a
    # note's pitch settles), only inside the timed lyrics' lines: without them, or between them,
    # a "voice" separated from an instrument (a synth line, a guitar) is no singing
    lines = [(t0 - 0.5, (t1 or t0 + 4.0) + 0.5) for t0, _, t1 in (getattr(a, "lyrics", None) or [])]
    for t_ in getattr(a.voice.a, "onsets", []):
        if any(l0 <= t_ <= l1 for l0, l1 in lines):
            syll[a.frame(t_)] = 1.0
    a.syll = syll
    a.voice_attacks = np.array([t_ for t_ in getattr(a.voice.a, "onsets", []) if any(l0 <= t_ <= l1 for l0, l1 in lines)])
    gaps = unlyriced_singing(a)
    if gaps and info is not None:
        mm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
        info["lyrics_gaps"] = [f"{mm(s)}-{mm(e)}" for s, e in gaps]
        print("the voice sings with no lyric line at " + ", ".join(info["lyrics_gaps"])
              + " (a repeated chorus left out or written as a label, or wrong times): look at the lyrics there",
              file=sys.stderr)
        last = max(t1 for _, _, t1 in a.lyrics)
        tail = [(s_, e_) for s_, e_ in gaps if s_ >= last - 1.0]
        if sum(e_ - s_ for s_, e_ in tail) >= TAIL_SINGING_S:
            note = (f"the voice sings on after the last lyric line ({mm(tail[0][0])}-{mm(tail[-1][1])}): the lyrics "
                    "stop early (squeezed times or a shorter version), or those are ad-libs")
            info.setdefault("lyrics_timing", []).append(note)
            print("lyrics timing: " + note, file=sys.stderr)


def follow_voice(lv: Level, a: A.Audio, beats, bpm: float, arcs: list[dict], chains: list[dict]) -> int:
    """Arcs over the singing the level leaves without one (voice_arcs.complete: needs the separated
    voice and the timed lyrics). lv.notes and arcs change in place; returns how many were added."""
    if getattr(a, "voice", None) is None or not getattr(a, "lyrics", None) or len(beats) < 2:
        return 0
    import audit
    import timing as TM
    import voice_arcs as VA
    music, grid = TM.for_build(a, beats)
    ctx = getattr(a, "_audit_ctx", None)
    if ctx is None or ctx.voice is not a.voice or ctx.grid is not grid:
        ctx = a._audit_ctx = audit.Context(a, a.voice, a.lyrics, music, grid, 60.0 / bpm)
    missed: list = []
    kept = VA.complete(lv, arcs, chains, ctx, music, grid, lambda t: t * bpm / 60.0, lambda b: b * 60.0 / bpm, missed)
    if hasattr(lv, "stats_note"):
        lv.stats_note["voice_arcs_added"] = len(kept)
    # (what it found no arc for, and why, in the level's build record: the audit lists it by design with the reason.
    # Until 1.9.0 it was listed as an item to fix, though every hand, first block and landing had been tried)
    rec = getattr(lv, "voice_record", None)
    if rec is not None and missed:
        rec.setdefault("no_arc", []).extend([round(m["t0"], 3), round(m["t1"], 3), m["kind"],
                                             "; ".join(m.get("why") or [])[:300]] for m in missed)
    return len(kept)


def level_blades(lv: Level, a: A.Audio, beats, bpm: float, arcs: list, walls=(), light_notes=None,
                 env: str | None = None, fmt: str = "v3", events: list | None = None, beat_map=None):
    """The level's sabers as the preview will move them (sabers.Blades): its blocks, arcs, walls and
    lights (as make_lights will write them for the environment `env` in the format `fmt`, from
    light_notes when the song shows another level's lights; `events`: lights it has already, as
    make_lights gives them), with the strength of the music it is made from. Every time is the one check.py and the
    page read from the file (a block's beat is written to 4 decimals): how hard each cut is swung is
    ranked against all the level's cuts, and a ten-thousandth of a second can change that rank, and
    with it where a blade swings. beat_map: the tempo map the level's file will count its beats by (a new
    song's TempoMap, or the song --into builds for, with regions): each object at the beat remap_beats or
    on_tempo_map writes, read back in seconds by the map, and the sabers judge the beats a cut is on by it,
    as the page does (preview.tempo_map). Until 1.9.1 the plain grid was used on a tempo map too, and the
    lights past MAX_LIGHT_EVENTS were cut off where the page thins them (preview.thin_lights). A v2 or v3 level
    --into writes for a song with a tempo map is written on the plain grid first (its blocks' beats, and a v2
    file's walls, to 4 decimals) and then moved onto the map (on_tempo_map): those beats are rounded twice, as the
    file has them (until 1.9.3 once, a ten-thousandth of a beat off now and then)."""
    import types
    import preview as PV
    import sabers as SB
    # (in seconds as check.py reads the file: Python floats, never numpy's rounding). fb: the beat the file
    # holds for a beat on the plain grid; fs: the seconds a reader takes from a beat of the file
    mapped = beat_map is not None and bool(getattr(beat_map, "regions", None))
    if mapped:
        fb = lambda b: round(float(beat_map.sec_to_beat(float(b) * 60.0 / float(bpm))), 4)  # noqa: E731
        fs = lambda b: round(float(beat_map.beat_to_sec(b)), 4)  # noqa: E731
        sec = lambda b: fs(fb(b))  # noqa: E731   (an arc's ends: moved to the map's beats, 4 decimals)
    else:
        fb = lambda b: round(float(b), 4)  # noqa: E731
        fs = sec = lambda b: round(float(b) * 60.0 / float(bpm), 4)  # noqa: E731   (an arc's beats are written as they are)

    fn = fb                                                 # (a block's beat as the file holds it)
    twice = mapped and fmt in ("v2", "v3") and not isinstance(beat_map, TempoMap)
    changes = None
    if twice:
        fn = lambda b: fb(round(float(b), 4))  # noqa: E731
        s0_, s1_, b0_, b1_ = beat_map.regions[0]
        if fmt == "v3" and abs(s0_ - b0_ * (s1_ - s0_) / (b1_ - b0_)) < 1e-3:
            # (the file's own BPM events, as on_tempo_map writes them: check.py and the page read its beats by those)
            changes = [(round(r[2], 4), round((r[3] - r[2]) / (r[1] - r[0]) * 60.0, 6)) for r in beat_map.regions]
            fs = lambda b: round(float(beat_map.beat_to_sec(b, changes)), 4)  # noqa: E731
            sec = lambda b: fs(fb(b))  # noqa: E731

    def wall_s(w):
        if twice and fmt == "v2":                           # (a v2 wall's beat and length to 4 decimals, then moved)
            wb, wd = round(w.b, 4), round(w.d, 4)
            b0 = fb(wb)
            return fs(b0), fs(b0 + round(fb(wb + wd) - b0, 4))
        b0 = fb(w.b)
        d = round(fb(w.b + w.d) - b0, 4) if mapped else round(max(w.d, 0), 4)
        return fs(b0), fs(b0 + d)
    lights = [[fs(fb(e["_time"])), e["_type"], e["_value"], e.get("_floatValue", 1)]
              for e in (events if events is not None else
                        make_lights(lv.notes if light_notes is None else light_notes, beats, a, bpm, env, fmt))
              if e["_type"] in PV.LIGHT_TYPES]
    lights.sort(key=lambda e: e[0])
    end = max([n.t for n in lv.notes] + [w.t_end for w in walls] + [0.0]) + 2
    return SB.Blades([(fs(b), x, y, c, d) for b, c, x, y, d in sorted((fn(n.b), n.c, n.x, n.y, n.d) for n in lv.notes)],
                     bpm=bpm, njs=round(lv.njs, 2) if lv.njs > 0.01 else 16.0,
                     arcs=[{**s, "t": sec(s["b"]), "tt": sec(s["tb"])} for s in arcs],
                     walls=[(*wall_s(w), w.x, w.y, w.w, w.h)
                            for w in walls if w.d > 0 and w.w and w.h],      # (a wall's beat and length as written: 4 decimals)
                     lights=PV.thin_lights(lights), onset=SB.page_onset(a.path) if getattr(a, "path", None) else None,
                     duration=max(end, float(getattr(a, "duration", 0) or 0)),
                     tempo=PV.tempo_map(beat_map, types.SimpleNamespace(bpm_changes=changes)) if mapped else None)


def settle_bombs(lv: Level, a: A.Audio, beats, bpm: float, arcs: list, light_notes=None, env: str | None = None,
                 fmt: str = "v3", events: list | None = None, beat_map=None) -> int:
    """Each bomb of the level kept clear of its sabers as the preview will move them
    (elements.clear_bomb_paths): one they swing within reach of moves to the nearest free cell at that
    moment, or goes. Returns how many moved or went."""
    import elements as E
    if not lv.bombs:
        return 0
    moved = E.clear_bomb_paths(lv.notes, lv.bombs, bpm, lv.difficulty, arcs,
                               level_blades(lv, a, beats, bpm, arcs, lv.walls, light_notes, env, fmt, events, beat_map),
                               lv.walls)
    lv.bombs = [new for _, new in moved if new is not None]
    return sum(1 for old, new in moved if new is not old)


def bombs_for_format(levels: dict, fmt: str, a: A.Audio, beats, bpm: float, env: str | None = None,
                     light_notes=None, events: list | None = None, beat_map=None) -> None:
    """The bombs checked again for the levels as they are written: how hard a cut is swung follows the
    lights too, and those are made for the song's environment `env` (from `light_notes` when every
    level shows one show, as a v4 song's lightshow file; `events`: a lightshow of the song's own, as
    make_lights gives them), and v2 has no arcs for a hand to follow. beat_map: the tempo map the files
    count their beats by (level_blades)."""
    for lv in levels.values():
        if lv.bombs:
            settle_bombs(lv, a, beats, bpm, (lv.raw or {}).get("sliders", []), light_notes, env, fmt, events, beat_map)


def move_walls(lv: Level, a: A.Audio, beats, bpm: float, seed: int, arcs, chains, character: dict) -> list:
    """The walls to lean and crouch with (music_walls.move_walls), around everything the level has."""
    import music_walls as MW
    return MW.move_walls(lv.notes, lv.bombs, arcs, chains, lv.walls, a, bpm, beats, lv.difficulty,
                         character.get("walls", 0.8), seed * 43 + DIFF_RANK[lv.difficulty],
                         getattr(lv, "beatless_spans", None) or [])


def body_walls(lv: Level, a: A.Audio, beats, bpm: float, arcs, chains, character: dict) -> list:
    """The walls that make the player lean and crouch with the song's dance (music_walls.body_walls:
    the body marks of the moves file's figures, as the level dances them); what they did goes in
    lv.body_note (the report's body_walls)."""
    import music_walls as MW
    out, dropped, note = MW.body_walls(getattr(lv, "body_moves", None) or [], lv.notes, lv.bombs, arcs, chains,
                                       lv.walls, a, bpm, beats, lv.difficulty, character.get("walls", 0.8),
                                       getattr(lv, "beatless_spans", None) or [])
    lv.body_note = note if note["moves"] else None
    if dropped:                                             # (the accent walls in the dance's way)
        lv.walls = [w for w in lv.walls if not any(w is d_ for d_ in dropped)]
    return out


def music_walls(lv: Level, a: A.Audio, beats, bpm: float, seed: int) -> list:
    """The walls that follow the music (music_walls.py): in the stretches with no beat (the level
    has no blocks there), and the beat beside the track in the song's loudest part and before its
    biggest entrances. In time order with the rest once added."""
    import music_walls as MW
    spans = getattr(lv, "beatless_spans", None) or []
    bar = (getattr(lv, "stats_note", None) or {}).get("bar_phase", 0)
    return (MW.span_walls(lv.notes, a, bpm, lv.difficulty, spans, seed * 41 + DIFF_RANK[lv.difficulty])
            + MW.show_walls(lv.notes, a, bpm, beats, bar, spans))


def add_elements(lv: Level, a: A.Audio, beats, bpm: float, stats: dict, seed: int, with_elements: bool = True,
                 beat_map=None):
    """Arcs, chains, bombs and walls for a finished level (see elements.py); beat_map: the tempo map its file
    will count its beats by (the sabers the bombs keep clear of: level_blades)."""
    import elements as E
    rng = random.Random(seed * 31 + DIFF_RANK[lv.difficulty])
    d = lv.difficulty
    character = getattr(a, "character", None) or {}
    # arcs and chains first (a voice chain may move its first block): bombs and walls then keep
    # off their paths and blocks
    spans = getattr(lv, "vocal_spans", None) or []
    arcs = E.make_arcs(lv.notes, a, bpm, d, rng, spans) if with_elements else []
    ends = {(s["b"], s["c"]) for s in arcs} | {(s["tb"], s["c"]) for s in arcs}
    # (given the arcs: no chain's slices on the other hand's arc as it runs there; until 1.9.1 the arcs were not
    # given, and a chain could lie on one)
    chains = [ch for ch in (E.make_chains(lv.notes, a, bpm, d, rng, spans, ends, character, arcs=arcs)
                            if with_elements else [])
              if (ch["b"], ch["c"]) not in ends]
    # the held notes, hook words and sung line endings the arcs above leave without one (as audit.py
    # lists them): one saber follows the voice on an arc, the other keeps the beat (voice_arcs.py)
    if with_elements:
        follow_voice(lv, a, beats, bpm, arcs, chains)
        # then the flow arcs over legato singing or a held lead, up to what the song's kind gets (none
        # on a chain's first block, none over a chain: connector_arcs is given the chains; until 1.9.1 the
        # arcs on one were dropped here, after blocks had stepped aside for them)
        arcs += E.connector_arcs(lv.notes, arcs, a, bpm, d, rng, character, chains)
    # an arc left with a block in its way (a chain or a later pass moved one): it goes, its blocks
    # stay, as fix_arcs.py does to older songs (a generated level promises no preview marks)
    crowded = {id(s) for s in E.crowded_arcs(lv.notes, arcs)}
    crowded |= E.run_orphans(lv.notes, arcs, crowded)     # (a burst's link left alone goes with them)
    arcs = [s for s in arcs if id(s) not in crowded]
    # stacks, windows and towers (blocks of one hand one swing cuts at once) on the hardest
    # single-hand hits, where they break none of the level's rules (multihits.py); before bombs and
    # walls, which keep off the blocks
    import multihits
    lv.multihits = multihits.add_multi_hits(lv, a, beats, bpm, arcs, chains)
    # bombs off where the sabers swing, as the preview will move them (sabers.py): the wind-up before
    # a cut, the follow-through after it, where a blade waits in between; checked again once the
    # walls are there (the body leans out of a wall's way, the hands with it)
    lv.bombs = E.make_bombs(lv.notes, a, bpm, d, rng, beats, arcs, level_blades(lv, a, beats, bpm, arcs, beat_map=beat_map),
                            character) if with_elements else []
    lv.walls = E.make_walls(lv.notes, lv.bombs, a, bpm, d, q(stats, d, "wall_seconds_per_min"), rng, arcs,
                            character, beats)
    lv.walls = sorted(lv.walls + music_walls(lv, a, beats, bpm, seed), key=lambda w: w.b)
    # a stretch of 8 s or more still left with no blocks while the music sounds (a held chord, a
    # riser: nothing to cut and no beat to put walls on) gets idle_walls.py's walls on its bars
    import idle_walls
    lv.walls = sorted(lv.walls + idle_walls.level_walls(lv, bpm, a), key=lambda w: w.b)
    # the dance's own leans and crouches (the moves file's body marks: music_walls.body_walls), then
    # walls to lean and crouch with where the blocks allow it (music_walls.move_walls)
    extra = body_walls(lv, a, beats, bpm, arcs, chains, character)     # (first: it takes out the accent walls
    lv.walls = sorted(lv.walls + extra, key=lambda w: w.b)              # in the dance's way from lv.walls)
    lv.walls = sorted(lv.walls + move_walls(lv, a, beats, bpm, seed, arcs, chains, character), key=lambda w: w.b)
    if lv.walls:
        settle_bombs(lv, a, beats, bpm, arcs, beat_map=beat_map)
    lv.raw = {"sliders": arcs, "burstSliders": chains}
    lv.arcs, lv.chains = len(arcs), len(chains)
    lv.version = "3.3.0"


def level_targets(stats: dict, d: str, push: float = 0.0, njs_max: float | None = None,
                  njs_min: float | None = None) -> dict:
    """A level's targets from human maps of its difficulty; push steps busier (> 0) or calmer. Its note speed
    stays in the difficulty's range (bsmap.NJS_RANGE), faster than the song's level below (njs_min: its
    NJS) and slower than the one above (njs_max) by bsmap.NJS_STEP: until 1.9.4 a Normal built busier
    flew as fast as its Hard (12 and 12), and one built calmer as slow as its Easy."""
    tg = targets_for(stats, d, q(stats, d, "sps"), d)
    tg["push"] = float(push)                                # (placement: a busier build follows fewer lead phrases)
    if push:
        f = 1.1 ** push
        tg["sps"] *= f
        tg["min_any_gap"] = max(0.09, tg["min_any_gap"] / f)
        tg["min_hand_gap"] = max(0.14, tg["min_hand_gap"] / f)
        tg["njs"] = float(round(tg["njs"] + 0.6 * push))
        tg["reaction_ms"] = min(1500.0, max(450.0, tg["reaction_ms"] * 0.97 ** push))
    # (in the difficulty's range, a step faster than the level below and slower than the one above)
    tg["njs"] = njs_in_range(d, tg["njs"], njs_min, njs_max)
    tg["reaction_ms"] = reaction_in_range(tg["njs"], tg["reaction_ms"])      # (the wiki's jump: bsmap)
    return tg


OS_LADDER_STEPS = 2       # a One Saber level too close to a neighbour is built up to this many steps busier or calmer


def build_one_saber_levels(a: A.Audio, beats, bpm: float, wanted: list[str], stats: dict | None = None, seed: int = 1,
                           choreo: dict | None = None, mapper_grid: bool = False, pace: float = 0.0,
                           with_elements: bool = True, info: dict | None = None, fixed: dict | None = None,
                           beat_map=None) -> dict:
    """One Saber levels (one_saber.py) on the song as build_levels analysed it (its voice, lyrics
    and beat grid): {difficulty: Level}, with their arcs, chains and walls. A level the song's
    sounds left sparse is built a step or two busier, up to the lighter human maps' density; --pace
    comes on top of those steps (found as the level is without it), so a calmer pace makes a level
    calmer than that floor. Without a pace the levels are then evened out (rated as difficulty.py
    rates One Saber levels): one less than ladder.MIN_STEP above the level below it, or below a
    level of the song's own above it (`fixed`: {difficulty: rating} of the One Saber levels that
    stay), is built up to OS_LADDER_STEPS steps busier or calmer (the report's ladder_evened), rated as
    their files will count their beats (beat_map: the tempo map they go on; metrics_on_map)."""
    import difficulty
    import figures as FG
    import one_saber as OS
    from ladder import MIN_STEP
    stats = stats or load_stats()
    bar, _, _ = music_bar(a, beats, moves_bar_lines(choreo), mapper_grid=mapper_grid,
                          downbeats=getattr(a, "model_downbeats", None))
    figs, sections = FG.song_figures(choreo, getattr(a, "lyrics", None), getattr(a, "words", None))
    figset = {"figs": figs, "sections": sections} if figs else None
    gsong = Song(Path("."), Path("Info.dat"), {}, "2.0.0", "", "", bpm, "song.egg", 0.0)

    def make(d, steps):
        tg = level_targets(stats, d, steps)
        lv_ = OS.build_one_saber_level(a, beats, stats, d, random.Random(seed * 100 + DIFF_RANK[d] + 50), bpm, tg,
                                       bar, whole_share=q(stats, d, "sub_1_frac", default=0.6), figset=figset)
        gsong.timeline(lv_)
        return lv_

    def sps(lv_):
        return level_metrics(gsong, lv_).get("sps", 0.0)

    def rating(lv_):
        return difficulty.score(metrics_on_map(gsong, lv_, beat_map)) or 0.0

    out, steps_of = {}, {}
    for d in sorted(wanted, key=lambda x: DIFF_RANK[x]):
        lv = make(d, 0)
        low = OS.SHARE[d] * (q(stats, d, "sps", "p25") or 0.0)
        kept = 0
        while low and sps(lv) < low and kept < DENSITY_CATCH_UP:
            lv2 = make(d, kept + 1)
            if sps(lv2) <= sps(lv):
                break
            lv, kept = lv2, kept + 1
        if pace:
            lv = make(d, kept + pace)
        out[d], steps_of[d] = lv, kept + pace
    evened = {}
    if not pace:
        rated = {d: rating(lv) for d, lv in out.items()}
        for d in sorted(out, key=lambda x: DIFF_RANK[x]):
            lower = [r for x, r in {**(fixed or {}), **rated}.items() if DIFF_RANK[x] < DIFF_RANK[d]]
            upper = [r for x, r in (fixed or {}).items() if DIFF_RANK[x] > DIFF_RANK[d]]
            lo, hi = (max(lower) if lower else None), (min(upper) if upper else None)

            def short(r):                                   # how far r is from MIN_STEP off both neighbours
                return max(0.0, (MIN_STEP - (r - lo)) if lo is not None else 0.0) + \
                    max(0.0, (MIN_STEP - (hi - r)) if hi is not None else 0.0)
            if not short(rated[d]):
                continue
            way = 1 if lo is not None and rated[d] - lo < MIN_STEP else -1
            for k in range(1, OS_LADDER_STEPS + 1):
                lv2 = make(d, steps_of[d] + way * k)
                r2 = rating(lv2)
                if short(r2) < short(rated[d]) - 0.01:
                    out[d], rated[d] = lv2, r2
                    evened[d] = way * k
                if not short(rated[d]):
                    break
    prev = None                                             # (each a step faster than the one below: bsmap.NJS_RANGE)
    for d in sorted(out, key=lambda x: DIFF_RANK[x]):
        lv = out[d]
        new = njs_in_range(d, lv.njs, prev)
        if abs(new - lv.njs) > 1e-6:
            lv.offset, lv.njs = jump_for_speed(bpm, lv.njs, lv.offset, new), new
        prev = lv.njs
    for d, lv in out.items():
        add_one_saber_elements(lv, a, beats, bpm, stats, seed, with_elements)
    if info is not None:
        info["one_saber"] = {"moves": "the song's own figures" if figset else
                             ("the melody (the separated voice's pitch)" if getattr(a, "voice", None) is not None
                              else "sweeps across the grid")}
        if evened:
            info["one_saber"]["ladder_evened"] = {d: (f"{k} step{'s' if abs(k) > 1 else ''} "
                                                      f"{'busier' if k > 0 else 'calmer'}").lstrip("-")
                                                  for d, k in evened.items()}
    return out


def one_saber_report(gsong, levels: dict, a: A.Audio, info: dict) -> dict:
    """What the One Saber levels came out as, for the build's report."""
    import difficulty
    out = {"moves": (info.get("one_saber") or {}).get("moves")}
    if (info.get("one_saber") or {}).get("ladder_evened"):
        out["ladder_evened"] = info["one_saber"]["ladder_evened"]
    for d, lv in sorted(levels.items(), key=lambda kv: DIFF_RANK[kv[0]]):
        m = level_metrics(gsong, lv, a)
        st = getattr(lv, "stats_note", {}) or {}
        out[d] = {"notes": len(lv.notes), "rated": round(difficulty.score(m) or 0.0, 2),
                  "swings_per_s": round(m.get("sps", 0), 2), "njs": lv.njs,
                  "reaction_ms": round(m.get("reaction_ms", 0)), "cuts": st.get("kinds"), "arcs": lv.arcs,
                  "chains": lv.chains, "walls": len(lv.walls), "on_sounds": round(m.get("onset_hit_frac", 0), 2),
                  **multi_hits_entry(lv), **body_walls_entry(lv)}
    return out


def add_one_saber_elements(lv: Level, a: A.Audio, beats, bpm: float, stats: dict, seed: int, with_elements: bool = True):
    """Arcs (the voice's held notes, then flow arcs as the song's kind gets them), chains and walls
    for a One Saber level; no bombs (the free hand has nothing to dodge with)."""
    import elements as E
    rng = random.Random(seed * 37 + DIFF_RANK[lv.difficulty])
    d = lv.difficulty
    character = getattr(a, "character", None) or {}
    spans = getattr(lv, "vocal_spans", None) or []
    arcs = E.make_arcs(lv.notes, a, bpm, d, rng, spans) if with_elements else []
    ends = {(s["b"], s["c"]) for s in arcs} | {(s["tb"], s["c"]) for s in arcs}
    chains = [ch for ch in (E.make_chains(lv.notes, a, bpm, d, rng, spans, ends, character, arcs=arcs)
                            if with_elements else [])
              if (ch["b"], ch["c"]) not in ends]                # (arcs: as in add_elements)
    if with_elements:
        arcs += E.connector_arcs(lv.notes, arcs, a, bpm, d, rng, character, chains)    # (chains: as in add_elements)
    crowded = {id(s) for s in E.crowded_arcs(lv.notes, arcs)}
    crowded |= E.run_orphans(lv.notes, arcs, crowded)     # (a burst's link left alone goes with them)
    arcs = [s for s in arcs if id(s) not in crowded]
    lv.bombs = []
    lv.walls = E.make_walls(lv.notes, lv.bombs, a, bpm, d, q(stats, d, "wall_seconds_per_min"), rng, arcs,
                            character, beats)
    lv.walls = sorted(lv.walls + music_walls(lv, a, beats, bpm, seed), key=lambda w: w.b)
    import idle_walls                                       # as add_elements: a long stretch left empty
    lv.walls = sorted(lv.walls + idle_walls.level_walls(lv, bpm, a), key=lambda w: w.b)
    extra = body_walls(lv, a, beats, bpm, arcs, chains, character)     # (first: it takes accent walls out of lv.walls)
    lv.walls = sorted(lv.walls + extra, key=lambda w: w.b)
    lv.walls = sorted(lv.walls + move_walls(lv, a, beats, bpm, seed, arcs, chains, character), key=lambda w: w.b)
    lv.raw = {"sliders": arcs, "burstSliders": chains}
    lv.arcs, lv.chains = len(arcs), len(chains)
    lv.version = "3.3.0"


FAST_BPM = 180.0          # a tempo found above this gets the report's tempo_note (felt at half?)


def tempo_note(bpm: float) -> str | None:
    """The report's note for a tempo found faster than FAST_BPM: the audio cannot tell a song felt at half
    (a dance song in double time) from one played that fast (a 182 BPM rock song); its dance can."""
    if bpm <= FAST_BPM:
        return None
    return (f"{bpm:g} BPM is faster than mappers map at (80-{FAST_BPM:g}): if the song is felt at half "
            f"({bpm / 2:g} BPM: its dance and its video's counts go at that), build it with --bpm {bpm / 2:g}")


def slow_note(bpm: float) -> str:
    """The report's note for a tempo found whose half the beat model counts, under the ballad line
    (audio.BALLAD_BPM): a ballad's beat and its eighths sound alike to the tracker, and at the tempo found
    every level comes twice as busy as the song moves (a 72 BPM ballad counted at 144 had 4.6 blocks a
    second on Expert+)."""
    half = round(bpm / 2, 3)
    return (f"the beat model counts the beat at {half:g} BPM, half the {bpm:g} found: if the song is felt there (a "
            f"ballad, its sung lines a bar of {half:g} each; at {bpm:g} its levels come twice as busy as it moves), "
            f"build it with --bpm {half:g}; a song felt at {bpm:g} over a half-time beat stays as it is")


def build_levels(src: Path, wanted: list[str], bpm: float | None = None, seed: int = 1, title: str = "", artist: str = "",
                 stats: dict | None = None, a: A.Audio | None = None, independent: bool = True,
                 with_elements: bool = True, style: str = "dance", choreo: dict | None = None,
                 beats_override=None, info: dict | None = None, neighbours: dict | None = None,
                 lyrics: list | None = None, pace: float = 0.0, hook_offset: float = 0.0,
                 njs_above: dict | None = None, saved_lyrics_move: float = 0.0, neighbour_sps: dict | None = None,
                 music_type: str | None = None, instrumental: bool = False, finish_ladder: bool = False,
                 on_grid=False, tempo_map: bool = False, beat_map=None, njs_below: dict | None = None):
    """Audio file -> (audio, bpm, beats, song, {difficulty: Level}). Writes nothing.

    independent=True (default): every level is built directly from the audio with that
    difficulty's own targets, moves and random seed. independent=False: build Expert+ from
    the audio and derive the easier levels from it (like generate.py does for human maps).
    style "dance": the song's own moves or its music type's; "standard": idioms from human maps only.
    beats_override: beat times to use instead of tracking them (e.g. the beat grid a human
    mapper already set for this song). info: filled with what was decided.
    neighbours: {difficulty: rating} of the levels the song already has and keeps. Each new
    level is then tuned (denser and faster, or sparser and slower) until the rating model
    puts it above every easier level and below every harder one, so the song's ladder stays
    in order whatever the human mapper's idea of "Hard" or "Expert" was.
    neighbour_sps: {difficulty: swings a second} of those levels: a new level is then also no
    busier than a harder one of them and busier than an easier one, while its rating keeps it in order.
    njs_above: {difficulty: note speed of the song's next harder level}, njs_below: {difficulty: of its next
    easier one}: a new level flies a step slower than the one, faster than the other and than the new levels
    below it, in its difficulty's range (bsmap.njs_in_range).
    finish_ladder (a new song's levels, not levels built to fill others): once finished, two
    neighbouring levels about the same as rated are parted (even_finished_ladder).
    on_grid: True (a new song): the tracked beats onto the levels' grid (grid_beats), on a tempo map with
    tempo_map (grid_lead's plan: the band drifts; fit_tempo_map, keep: info["_tempo_map"], its regions, for
    the files; never in v2, whose levels would carry the map as BPM events not every game version and tool
    reads, so its grid stays the one tempo); a song (bsmap.Song, --into): onto that song's grid (its tempo
    map, or its one tempo).
    saved_lyrics_move: the lyrics are the song's saved ones and its audio was moved this much by
    its prep: they are moved by it too when the voice says they were left in the recording's timing.
    beat_map: the tempo map the levels' files will count their beats by (--into a song with one: the song;
    a new song's own map, fitted here, and a song given as on_grid are taken without it): every level is
    rated on it (metrics_on_map), as its report and check.py rate it."""
    stats = stats or load_stats()
    a = a or A.analyze(src)
    a.src = str(src)                                        # (the beat its blocks are judged on: timing.tracked_beat)
    # timed lyrics: where each sung line starts, and which lines carry the hook (the title's words)
    attach_singing(a, src, lyrics, saved_lyrics_move, instrumental, title, hook_offset, info)
    found = beats_override is None and not bpm
    if beats_override is not None:
        beats = np.asarray(beats_override, dtype=float)
    elif bpm:
        beats = A.track_beats(a, bpm)
    else:
        bpm, beats = A.find_beats(a)
        a._tracked_beat = (bpm, beats)                     # (timing.for_build judges the blocks on it)
    bpm = round(float(bpm), 3)
    if beats_override is None:
        beats = on_model_beat(a, src, bpm, beats, info)
    if on_grid is True and beats_override is None:
        # (a new song: its beats onto its levels' grid, which grid_lead put on the music, and where the
        # band drifts from one tempo a tempo map that keeps it there, changing on the music's bar lines;
        # a studio band's on its one grid)
        if not tempo_map:
            beats = studio_beats(a, bpm, beats, info)
        bar0, _, _ = music_bar(a, beats, moves_bar_lines(choreo), downbeats=getattr(a, "model_downbeats", None))
        regions = fit_tempo_map(beats, bpm, a, a.duration, bar0, keep=True) if tempo_map else []
        beats = grid_beats(beats, bpm, TempoMap(regions) if regions else None)
        beat_map = TempoMap(regions) if regions else beat_map
        if info is not None:
            info["_tempo_map"] = regions
    elif on_grid and beats_override is None:
        if not getattr(on_grid, "regions", None):
            beats = studio_beats(a, bpm, beats, info)
        beats = grid_beats(beats, bpm, on_grid)             # (a song's own grid: its levels' lines, --into)
        beat_map = on_grid if getattr(on_grid, "regions", None) else beat_map
    if found and tempo_note(bpm) and info is not None:
        info["tempo_note"] = tempo_note(bpm)
    elif found and info is not None and getattr(a, "model_fit", None) == 0.5 and bpm / 2 < A.BALLAD_BPM:
        info["tempo_note"] = slow_note(bpm)
        print("tempo: " + info["tempo_note"], file=sys.stderr)
    profile = A.music_profile(a, beats, bpm)
    if music_type:                       # the type the user set (--music-type) over the measured guess
        profile = {**profile, "measured_family": profile.get("family"), "family": music_type}
    family = profile["family"]
    import elements as E
    a.character = E.song_character(a, profile)              # which elements suit the song
    own = None
    figset = None
    if style == "dance":
        lib = load_library()
        own = choreo["move_defs"] if choreo and choreo.get("move_defs") else lib.get(family, lib["pop"])["moves"]
        # the song's own moves as figures, played as written (a song with none: the general moves
        # of its kind of music, mixed with patterns from human maps)
        import figures as FG
        # (a part danced on its words: from where the lyrics sing them, by the word aligner's times)
        figs, sections = FG.song_figures(choreo, getattr(a, "lyrics", None), getattr(a, "words", None))
        if figs:
            figset = {"figs": figs, "sections": sections}
            if info is not None:
                info["moves_on_words"] = words_report(choreo, sections, beats)
    bar, bar_notes, bars_from = music_bar(a, beats, moves_bar_lines(choreo), mapper_grid=beats_override is not None,
                                          downbeats=getattr(a, "model_downbeats", None))
    # (the lights count their bars from the blocks' bar: light_show; until 1.9.1 only the report had it, and the
    # lights guessed a bar line of their own)
    a.bar_starts_on_beat = bar
    if info is not None:
        if music_type:
            info["music_type_measured"] = profile.get("measured_family")
        info["bars_from"] = bars_from
        if bar_notes:
            info["bar_notes"] = bar_notes
            for n_ in bar_notes:
                print("bars: " + n_, file=sys.stderr)
        info.update({"music_type": family, "music_profile": profile, "elements": a.character,
                     "moves": (((choreo or {}).get("file") if choreo and (choreo.get("move_defs") or choreo.get("figures"))
                                else f"general {family} moves") if style == "dance" else "idioms from human maps only"),
                     "move_notes": (choreo or {}).get("notes") or [],
                     "beat_grid": "from the existing map" if beats_override is not None else "tracked from the audio",
                     "bar_starts_on_beat": bar,
                     "feel": ("a triplet feel: blocks on the thirds of the beat" if beat_division(a, beats) == 3
                              else "straight: blocks on the sixteenths of the beat")})
    song = Song(Path("."), Path("Info.dat"), {}, "2.0.0", title, artist, bpm, "song.egg", 0.0)

    def rated_metrics(lv_: Level, audio=None) -> dict:
        """A level's metrics as its file counts its beats (metrics_on_map: on the tempo map it goes on)."""
        return metrics_on_map(song, lv_, beat_map, audio)

    def njs_floor(d: str) -> float | None:
        """The note speed a new level flies faster than: the fastest level below it, the song's own
        (njs_below) and those built in this run."""
        got = [lv_.njs for k, lv_ in levels.items() if DIFF_RANK[k] < DIFF_RANK[d]]
        if (njs_below or {}).get(d):
            got.append(njs_below[d])
        return max(got) if got else None

    def build(d: str, push: float = 0.0, speed: float | None = None):
        """push > 0: harder than this difficulty's usual targets (denser, faster); < 0: easier.
        The song's pace (--pace) is added: every level of a song that feels fast (or slow) is a
        step busier (or calmer). speed: the note speed and reaction time of that push instead."""
        tg = level_targets(stats, d, push + pace, (njs_above or {}).get(d), njs_floor(d))
        if speed is not None:
            at = level_targets(stats, d, speed + pace, (njs_above or {}).get(d), njs_floor(d))
            tg["njs"], tg["reaction_ms"] = at["njs"], at["reaction_ms"]
        return build_level(a, beats, stats, d, random.Random(seed * 100 + DIFF_RANK[d]), bpm, tg, own, bar,
                           whole_share=q(stats, d, "sub_1_frac", default=0.6), figset=figset)

    levels = {}
    if independent:
        import difficulty
        rated = {DIFF_RANK[k]: v for k, v in (neighbours or {}).items()}
        fitted = {}
        built_sps = (0.0, "")                               # (density, name) of the densest easier level built in this run
        unpushed: dict = {}                                 # level -> (as first built, its density), when caught up
        pushes: dict = {}                                   # level -> how many steps busier it was built
        for d in sorted(wanted, key=lambda x: DIFF_RANK[x]):
            lv, _ = build(d)
            song.timeline(lv)
            if neighbours is not None:
                rank = DIFF_RANK[d]
                lo = max((r for k, r in rated.items() if k < rank), default=None)
                hi = min((r for k, r in rated.items() if k > rank), default=None)
                want_lo = lo + LADDER_STEP if lo is not None else -9.0
                want_hi = hi - LADDER_STEP if hi is not None else 9.0
                # with a kept level on one side only, keep a whole step's distance from it (about
                # LADDER_STEP_ONE_SIDE per difficulty), not just the minimum, so the ladder stays even
                if lo is not None and hi is None:
                    lo_rank = max(k for k in rated if k < rank)
                    want_lo = lo + max(LADDER_STEP, LADDER_STEP_ONE_SIDE * (rank - lo_rank) / 2)
                if hi is not None and lo is None:
                    hi_rank = min(k for k in rated if k > rank)
                    want_hi = hi - max(LADDER_STEP, LADDER_STEP_ONE_SIDE * (hi_rank - rank) / 2)
                # between two levels: near the even point (as far up the gap as the difficulty is
                # up the ranks), not just anywhere between them
                if lo is not None and hi is not None and want_lo <= want_hi:
                    lo_rank = max(k for k in rated if k < rank)
                    hi_rank = min(k for k in rated if k > rank)
                    mid = lo + (hi - lo) * (rank - lo_rank) / (hi_rank - lo_rank)
                    half = max(LADDER_STEP / 2, 0.3 * (hi - lo) / ((hi_rank - lo_rank) / 2))
                    want_lo, want_hi = max(want_lo, mid - half), min(want_hi, mid + half)
                tol = 0.02
                if want_lo > want_hi:                       # the neighbours are close: aim between them
                    want_lo = want_hi = (lo + hi) / 2.0
                    tol = max(0.05, (hi - lo) / 4.0)
                push, best = 0.0, None
                for _ in range(10):
                    m = rated_metrics(lv)
                    r = difficulty.score(m) or 0.0
                    miss = max(want_lo - r, r - want_hi, 0.0)
                    if miss <= tol and m.get("sps", 0) < built_sps[0] * 1.05 and r + 0.1 < want_hi:
                        miss, r_low = tol + 0.1, True       # in order by rating, but sparser than the level below
                    else:
                        r_low = r < want_lo
                    if best is None or miss < best[0]:
                        best = (miss, lv, push, r)
                    if miss <= tol:
                        break
                    push += (1.0 if r_low else -1.0) * (2.0 if miss > 0.6 else 1.0)
                    if not -8.0 <= push <= 10.0:
                        break
                    lv, _ = build(d, push)
                    song.timeline(lv)
                _, lv, push, r = best
                # the rating weighs a level's awkward spots too (a mapper's Expert full of resets can
                # rate above a smooth level that plays more blocks): a player feels the density first,
                # so the new level is also no busier than the song's own harder level and busier than
                # its easier one, a step at a time while the rating keeps it in order
                dens = {DIFF_RANK[k]: (v, k) for k, v in (neighbour_sps or {}).items()}
                above = min((v for k, v in dens.items() if k > rank), default=None)
                below = max((v for k, v in dens.items() if k < rank), default=None)
                cap = above[0] * LADDER_DENSITY_GAP if above else None
                floor = below[0] / LADDER_DENSITY_GAP if below else None
                if cap and floor and floor > cap:
                    cap = floor = None                      # (no room between the two: the rating alone decides)
                why = {}
                for step, bad in ((-1.0, lambda s_: cap is not None and s_ > cap),
                                  (1.0, lambda s_: floor is not None and s_ < floor)):
                    while bad(s0 := level_metrics(song, lv).get("sps", 0.0)):
                        if not -8.0 <= push + step <= 10.0:
                            why[step] = "it is tuned to the limit"
                            break
                        lv2, _ = build(d, push + step)
                        song.timeline(lv2)
                        m2 = rated_metrics(lv2)
                        r2, s2 = difficulty.score(m2) or 0.0, m2.get("sps", 0.0)
                        if (s2 - s0) * step <= 0:
                            why[step] = ("a busier build finds no more clear sounds for blocks" if step > 0
                                         else "a calmer build plays no fewer blocks")
                            break
                        if (step < 0 and lo is not None and r2 <= lo) or (step > 0 and hi is not None and r2 >= hi):
                            why[step] = "it would fall out of order with the song's levels by rating"
                            break
                        if not density_step_ok(r, r2, (want_lo, want_hi), tol, s0, below and below[0], above and above[0]):
                            why[step] = "it would rate further from its room between the song's levels"
                            break
                        if step > 0 and cap is not None and s2 > cap:
                            why[step] = "it would be busier than the song's harder level"
                            break                           # (keep the last: past the other bound)
                        lv, push, r = lv2, push + step, r2
                # blocks that cannot reach the room: moved there by their speed
                def try_speed(k, d=d, push=push):
                    lv2, _ = build(d, push, speed=push + k)
                    song.timeline(lv2)
                    return lv2, difficulty.score(rated_metrics(lv2)) or 0.0
                r_blocks = r
                moved = by_speed(r, (want_lo, want_hi), tol, (lo, hi), try_speed)
                if moved:
                    lv, speed_steps, r = moved
                rated[rank] = r
                s_end = level_metrics(song, lv).get("sps", 0.0)
                fitted[d] = {"rated": round(r, 2), "tuned": push,
                             "in_order": (lo is None or r > lo) and (hi is None or r < hi)}
                if moved:
                    fitted[d]["speed"] = (f"its blocks rated {r_blocks:.2f}, {'under' if speed_steps > 0 else 'over'} its room "
                                          f"between the song's levels ({want_lo:.2f}-{want_hi:.2f}): "
                                          f"{'faster' if speed_steps > 0 else 'slower'} by {abs(speed_steps)} step"
                                          f"{'s' if abs(speed_steps) > 1 else ''} (note speed {lv.njs:g})")
                # a new level still sparser than (or hardly busier than) the song's easier level, busier
                # than (or nearly as busy as) its harder one, or sparser than the new level below it (the
                # song has no more sounds for it, or the rating holds it): the report says so
                if floor is not None and s_end < floor:
                    fitted[d]["density"] = (f"{s_end:.2f} swings/s, {'sparser' if s_end < below[0] else 'hardly busier'} "
                                            f"than the song's own {below[1]} ({below[0]:.2f}): "
                                            f"{why.get(1.0, 'the rating holds it')}; it is harder by its speed")
                elif cap is not None and s_end > cap:
                    fitted[d]["density"] = (f"{s_end:.2f} swings/s, {'busier than' if s_end > above[0] else 'nearly as busy as'} "
                                            f"the song's own {above[1]} ({above[0]:.2f}): {why.get(-1.0, 'the rating holds it')}")
                elif s_end < built_sps[0]:
                    fitted[d]["density"] = (f"{s_end:.2f} swings/s, sparser than the new {built_sps[1]} ({built_sps[0]:.2f}): "
                                            "the song has no more clear sounds for a busier one; it is harder by its speed")
                built_sps = max(built_sps, (s_end, d))
            else:
                # a level the song's strong moments thinned out (breaths before powerful doubles, a
                # saber resting through an arced burst) is built a little busier again, towards what
                # the human maps of its difficulty have (their median: a level below it plays like the
                # difficulty under it, and check.py warns of it). Its steps are found as the level is
                # without --pace, and the pace's steps come on top of them (a catch-up started from
                # the paced level can stop on the same level as an unpaced one, and the pace would
                # change nothing)
                low = DENSITY_AIM * (q(stats, d, "sps") or 0.0)
                sps = level_metrics(song, lv).get("sps", 0.0)
                unpushed[d] = (lv, sps)
                if pace:
                    base, _ = build(d, -pace)
                    song.timeline(base)
                    sps = level_metrics(song, base).get("sps", 0.0)
                push = kept = 0
                while low and sps < low and push < DENSITY_CATCH_UP:
                    push += 1
                    lv2, _ = build(d, push - pace)
                    song.timeline(lv2)
                    sps2 = level_metrics(song, lv2).get("sps", 0.0)
                    if sps2 <= sps:
                        break
                    sps, kept = sps2, push
                    if pace:
                        base = lv2
                    else:
                        lv = lv2
                if kept:
                    pushes[d] = kept
                    if info is not None:
                        info.setdefault("density_catch_up", {})[d] = kept
                if pace:
                    # the first level busier (calmer) than the unpaced level, by its swings or, as
                    # many swings, by its hits: the pace's own steps, or up to PACE_REACH more where
                    # they land on the same hits. Where none is, the song's sounds or the
                    # difficulty's rules leave no room (the report's pace_no_room): the unpaced
                    # level's blocks at the pace's note speed. Never a level calmer (busier) than
                    # without the pace: near its rules' limit a paced build can trade two-hand hits
                    # for single ones and come out with fewer swings
                    way = 1 if pace > 0 else -1

                    def busy(lv_):
                        return level_metrics(song, lv_).get("sps", 0.0), len({round(n.b, 3) for n in lv_.notes})
                    was = busy(base)
                    found = None
                    for extra in range(PACE_REACH + 1):
                        k = kept + way * extra
                        cand = unpushed[d][0] if k == 0 else build(d, k)[0]
                        song.timeline(cand)
                        now = busy(cand)
                        if way * (now[0] - was[0]) > 1e-9 or (abs(now[0] - was[0]) <= 1e-9 and way * (now[1] - was[1]) > 0):
                            found = (cand, k)
                            break
                    if found is None:
                        if info is not None:
                            info.setdefault("pace_no_room", []).append(d)
                        cand = build(d, kept - pace, speed=kept)[0]
                        song.timeline(cand)
                        found = (cand if way * (busy(cand)[0] - was[0]) >= -1e-9 else base, kept)
                    lv, k = found
                    if k:
                        pushes[d] = k
                    else:
                        pushes.pop(d, None)
            levels[d] = lv
        # the catch-up never breaks the ladder: a level made busier that is now about as busy as
        # the next one up (a short or saturated track), or an Easy pushed past what Easy may rate,
        # goes back to how it was built
        if unpushed:
            import difficulty
            order = [d for d in sorted(levels, key=lambda x: DIFF_RANK[x])]
            for d, nxt in zip(order, order[1:] + [None]):
                if d not in unpushed or levels[d] is unpushed[d][0]:
                    continue
                m = rated_metrics(levels[d])
                too_busy = nxt is not None and m.get("sps", 0.0) >= 0.95 * level_metrics(song, levels[nxt]).get("sps", 0.0)
                too_hard = d == "Easy" and (difficulty.score(m) or 0.0) > EASY_RATING_MAX
                if too_busy or too_hard:
                    levels[d] = unpushed[d][0]
                    pushes[d] = 0
                    if info is not None:
                        info.get("density_catch_up", {}).pop(d, None)
        # an even ladder: a level the build left much nearer the level below than the one above
        # (a sparse song thins one difficulty more than its neighbours: few sounds between the
        # beats to put its blocks on) is built busier, a step at a time, until it sits near the
        # middle, never as busy as the next level up
        if neighbours is None and len(levels) >= 3:
            import difficulty

            def rate(lv_):
                return difficulty.score(rated_metrics(lv_)) or 0.0
            order = sorted(levels, key=lambda x: DIFF_RANK[x])
            for _round in range(2):                         # (a level made busier can leave the one below it low)
                changed = False
                for lo_d, d, hi_d in zip(order, order[1:], order[2:]):
                    r_lo, r, r_hi = rate(levels[lo_d]), rate(levels[d]), rate(levels[hi_d])
                    if r_hi <= r_lo or r - r_lo >= LADDER_EVEN * (r_hi - r):
                        continue
                    mid = (r_lo + r_hi) / 2.0
                    hi_sps = level_metrics(song, levels[hi_d]).get("sps", 0.0)
                    base = pushes.get(d, 0)
                    best = (abs(r - mid), levels[d], base)
                    for k in range(1, LADDER_EVEN_MAX + 1):
                        lv2, _ = build(d, base + k)
                        song.timeline(lv2)
                        m2 = rated_metrics(lv2)
                        r2 = difficulty.score(m2) or 0.0
                        if m2.get("sps", 0.0) >= 0.95 * hi_sps or r2 >= r_hi - LADDER_STEP:
                            break
                        if abs(r2 - mid) < best[0]:
                            best = (abs(r2 - mid), lv2, base + k)
                        if r2 >= mid:
                            break
                    if best[1] is not levels[d]:
                        levels[d] = best[1]
                        pushes[d] = best[2]
                        changed = True
                        if info is not None:
                            info.setdefault("ladder_evened", {})[d] = best[2]
                if not changed:
                    break
        if info is not None and fitted:
            info["ladder"] = fitted
    else:
        top_diff = "ExpertPlus"
        top, pos_of = build(top_diff)
        song.timeline(top)

        # beat strength for deriving easier levels comes from the beat grid, not the map
        def metric(s):
            p = pos_of.get(id(s[0]), 0.0)
            return 1.0 if abs(p - round(p)) < 1e-6 else 0.55 if abs(p * 2 - round(p * 2)) < 1e-6 else 0.25

        top_sps = level_metrics(song, top)["sps"]
        for d in sorted(wanted, key=lambda x: DIFF_RANK[x]):
            if d == top_diff:
                lv = top
            else:
                tg = targets_for(stats, d, top_sps, top_diff)
                notes = tidy_notes(plan_notes(choose_swings(song, top, tg, a, metric=metric), d, tg), d, tg["njs"])
                lv = Level(d, "Standard", f"{d}Standard.generated.dat", "2.6.0", tg["njs"],
                           offset_for_reaction(bpm, tg["njs"], tg["reaction_ms"]), notes, [], [])
                song.timeline(lv)
            levels[d] = lv
    for lv in levels.values():   # after deriving, so the easier levels are built from the plain Expert+
        add_elements(lv, a, beats, bpm, stats, seed, with_elements, beat_map)
        song.timeline(lv)
    if finish_ladder and independent and neighbours is None and len(levels) >= 2:
        import difficulty

        def finished(d: str, steps: float) -> Level:
            lv_, _ = build(d, steps)
            song.timeline(lv_)
            add_elements(lv_, a, beats, bpm, stats, seed, with_elements, beat_map)
            return song.timeline(lv_)
        def measure(lv_: Level) -> tuple[float, float]:
            m_ = rated_metrics(lv_, a)
            return difficulty.score(m_) or 0.0, m_.get("sps", 0.0)
        even_finished_ladder(levels, finished, measure, pushes, info)
    # each level a step faster than the one below, in its range (a level built again after the one above it,
    # as the ladder is evened, can come out faster): its reaction time kept (bsmap.jump_for_speed)
    for d in sorted(levels, key=lambda x: DIFF_RANK[x]):
        lv = levels[d]
        new = njs_in_range(d, lv.njs, njs_floor(d), (njs_above or {}).get(d))
        if abs(new - lv.njs) > 1e-6:
            lv.offset = jump_for_speed(bpm, lv.njs, lv.offset, new)
            if info is not None:
                info.setdefault("speed_evened", {})[d] = [lv.njs, new]
            lv.njs = new
    return a, bpm, beats, song, levels


def human_grid(song, a: A.Audio):
    """The beat grid a human mapper already set for this song by hand (BPM + where the beats
    fall), as beat times, where it lands on this recording's hits clearly more often than the
    beat tracked from it (keep_mapper_grid); None otherwise, and when the song has tempo changes
    or no human level: then the levels are built on the tracked beat, as a new song is. Only the
    grid is used, none of the mapper's notes. Levels of any mode count (e.g. One Saber)."""
    human = sorted((lv for lv in song.levels if lv.notes and not lv.generated),
                   key=lambda lv: (lv.characteristic == "Standard", DIFF_RANK.get(lv.difficulty, 0)))
    if not human or human[-1].bpm_changes or abs(song.song_offset) > 1e-6:
        return None
    from metrics import grid_phase
    phase = grid_phase(human[-1].notes)
    if song.regions:                                        # v4: the tempo regions of AudioData.dat (also follow tempo changes)
        n = int(song.sec_to_beat(a.duration)) + 2
        grid = np.array([song.beat_to_sec(k + phase) for k in range(n)])
    else:
        n = int(a.duration * song.bpm / 60.0) + 2
        grid = (np.arange(n) + phase) * 60.0 / song.bpm
    # A mapper's grid fits the recording they mapped. On a longer recording (or one whose
    # real tempo is a hair off the BPM they typed) it can slowly drift off the beat: then it is
    # bent back onto this recording's beat.
    grid = corrected_grid(grid, a)
    return grid if keep_mapper_grid(grid, song.bpm, a) else None


GRID_FIT_MARGIN = 0.07   # a mapper's grid is built on where it puts this much more of the song's clear hits on the beat


def keep_mapper_grid(grid, bpm: float, a: A.Audio) -> bool:
    """Whether to build a song's new levels on its mapper's grid rather than the beat tracked from
    the recording. check.py judges every block's timing on the tracked beat (timing.Grid: the share
    of the song's clearest hits on a quarter or third of the beat), so the levels are built on it
    too, unless the mapper's grid puts clearly more of those hits on the beat (both split as finely)
    or the tracked beat fits the song too poorly to judge by. A mapper's grid sits where their blocks
    sit, often 10-25 ms after the hits (on one human map both grids catch every clear hit, 20 ms
    apart: enough to put a block on a faint sound off the beat as check.py hears it); of 39 human
    maps with their own audio and one tempo, 11 trail the tracked beat by 0.08 to 0.66 (a BPM typed
    a hair off, a whole beat adrift by the end, or a grid set for another edit) and none leads it by
    more than 0.04. Where a song changes tempo (a v4 song's tempo regions) the mapper's grid follows
    it and the steady tracked beat cannot."""
    import timing as TM
    music = TM.Music(a)
    music.src = getattr(a, "src", None)                     # (the beat as check.py tracks it: timing.tracked_beat)
    tracked = TM.Grid(music, bpm)
    a._tracked_beat = (tracked.bpm, tracked.beats)      # (timing.for_build judges on it: found once)
    if not tracked.trusted:
        return True
    mine = TM.Grid(music, tracked.bpm, bpm, grid)      # (split as finely as the tracked beat)
    return mine.fit > tracked.fit + GRID_FIT_MARGIN


GRID_DRIFT_S = 0.03      # a grid whose fit to the beat changes more than this along the song drifts


def grid_offsets(grid, a: A.Audio, win_s: float = 30.0) -> list[tuple[float, float]]:
    """Where the beat really is against the grid, stretch by stretch: (each stretch's middle,
    offset in seconds that puts the grid on the strongest sounds, within a quarter beat)."""
    grid = np.asarray(grid, dtype=float)
    if len(grid) < 8:
        return []
    spb = float(np.median(np.diff(grid)))
    ft = np.arange(len(a.flux)) * a.hop_s
    out = []
    for t0 in np.arange(0.0, a.duration, win_s):
        g = grid[(grid >= t0) & (grid < t0 + win_s)]
        if len(g) < 8:
            continue
        ds = np.arange(-0.25 * spb, 0.25 * spb, 0.004)
        sc = [float(np.interp(g + d, ft, a.flux).mean()) for d in ds]
        if max(sc) <= 1.15 * float(np.median(sc)):           # no clear beat here (a quiet part)
            continue
        out.append((t0 + win_s / 2, float(ds[int(np.argmax(sc))])))
    return out


def corrected_grid(grid, a: A.Audio):
    """The grid as it is when its offset from the beat holds along the song; else, when the
    offset drifts steadily (the stretches lie on a straight line), moved by that line (a phase
    and tempo correction). Offsets that jump about (busy music) leave the grid as it is."""
    grid = np.asarray(grid, dtype=float)
    offs = grid_offsets(grid, a)
    if len(offs) < 3 or max(d for _, d in offs) - min(d for _, d in offs) <= GRID_DRIFT_S:
        return grid
    t, d = np.array(offs).T
    slope, icpt = np.polyfit(t, d, 1)
    if np.abs(d - (icpt + slope * t)).max() > 0.02:          # no steady drift, just busy music: keep it
        return grid
    return grid + icpt + slope * grid


def metrics_on_map(song, lv: Level, beat_map=None, audio=None) -> dict:
    """level_metrics of a level built on the plain grid (beat = seconds * bpm / 60, `song` the generator's)
    as its file will count its beats: on `beat_map` (a tempo map the levels go on: a new song's, TempoMap, or
    that of the song --into adds them to, its regions), its blocks' beats moved there on a copy; on the plain
    grid without one. What the build rates its levels by (the ladder, the catch-up, the tuning between the
    song's own levels) is then what its report, check.py and ladder.py rate. Until 1.9.1 the build rated
    them on the plain grid, where a drifting band's blocks fall off every subdivision."""
    if beat_map is None or not getattr(beat_map, "regions", None):
        return level_metrics(song, lv, audio)
    import copy
    lv2 = copy.copy(lv)
    lv2.notes = [copy.copy(n) for n in lv.notes]
    for n in lv2.notes:
        n.b = round(beat_map.sec_to_beat(n.b * 60.0 / song.bpm), 4)
    return level_metrics(song, lv2, audio)


def remap_beats(lv: Level, song, bpm: float) -> None:
    """Levels are built on a plain grid (beat = seconds * bpm / 60). A v4 song counts beats by
    the tempo regions in its AudioData.dat instead: move every object to those beat numbers."""
    def f(b):
        return round(song.sec_to_beat(b * 60.0 / bpm), 4)
    for n in lv.notes:
        n.b = f(n.b)
    for o in lv.bombs:
        o.b = f(o.b)
    for w in lv.walls:
        b0, b1 = f(w.b), f(w.b + w.d)
        w.b, w.d = b0, round(b1 - b0, 4)
    for s in lv.raw.get("sliders", []) + lv.raw.get("burstSliders", []):
        s["b"], s["tb"] = f(s["b"]), f(s["tb"])
    for x in getattr(lv, "njs_events", None) or []:
        x["b"] = f(x["b"])


def on_tempo_map(data: dict, song, bpm: float) -> dict:
    """A v2/v3 level file built on a plain grid (beat = seconds * bpm / 60) for a song whose
    BPMInfo.dat holds a tempo map (song.regions): every object and light moves to the map's beat
    numbers, and a v3 file gets the map's tempos as its own BPM events, as the official editor
    writes them into every level from the map. The level is then in time whether a reader goes by
    the map or by the level's own events (a v2 file has no BPM events: it goes by the map)."""
    import copy
    data = copy.deepcopy(data)                              # (its arcs are the level's own)
    def f(b):
        return round(song.sec_to_beat(float(b) * 60.0 / bpm), 4)
    if "_notes" in data:                                    # v2
        for o in data.get("_notes", []) + data.get("_events", []):
            o["_time"] = f(o.get("_time", 0))
        for w in data.get("_obstacles", []):
            b0, b1 = f(w.get("_time", 0)), f(w.get("_time", 0) + w.get("_duration", 0))
            w["_time"], w["_duration"] = b0, round(b1 - b0, 4)
        return data
    for key in ("colorNotes", "bombNotes", "basicBeatmapEvents", "colorBoostBeatmapEvents", "lightColorEventBoxGroups",
                "lightRotationEventBoxGroups"):
        for o in data.get(key, []):
            o["b"] = f(o.get("b", 0))
    for w in data.get("obstacles", []):
        b0, b1 = f(w.get("b", 0)), f(w.get("b", 0) + w.get("d", 0))
        w["b"], w["d"] = b0, round(b1 - b0, 4)
    for sl in data.get("sliders", []) + data.get("burstSliders", []):
        sl["b"], sl["tb"] = f(sl.get("b", 0)), f(sl.get("tb", 0))
    s0, s1, b0, b1 = song.regions[0]
    if abs(s0 - b0 * (s1 - s0) / (b1 - b0)) < 1e-3:         # (the map starts with the song, as BPM events do)
        data["bpmEvents"] = [{"b": round(rb0, 4), "m": round((rb1 - rb0) / (rs1 - rs0) * 60.0, 6)}
                             for rs0, rs1, rb0, rb1 in song.regions]
    return data


def build_into(folder: Path, song, args, wanted: list[str], a: A.Audio | None = None):
    """The levels `wanted` made from an existing song's own audio as --into makes them: on the beat
    grid of its levels, with its moves and lyrics (args.moves / args.lyrics, else the song's saved
    ones), each tuned to rate between the levels that stay (none staying: the ladder evened and finished as
    a new song's). Writes nothing. Returns (analysis, bpm,
    beats, generator song, {difficulty: Level}, build info, how far given lyrics moved)."""
    a = a or A.analyze(folder / song.song_file)
    a.src = str(folder / song.song_file)                    # (the beat its blocks are judged on: timing.tracked_beat)
    grid = human_grid(song, a)
    # (with no mapper's grid to build on, the tracked beats onto the song's own grid where the music is
    # there, as a new song's are: its tempo map, or its one tempo; not where its levels keep tempo changes
    # of their own, which no one grid gives, nor with an audio offset)
    own_grid = song if grid is None and abs(song.song_offset) < 1e-6 and \
        (song.regions or not any(lv.bpm_changes for lv in song.levels)) else False
    lyr_shift = lyrics_shift(folder, getattr(args, "lyrics", None))
    info: dict = {}
    # the levels that stay, rated on one scale: the new ones are tuned to fit between them
    import difficulty
    kept = [lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and lv.difficulty not in wanted]
    stay = {lv.difficulty: difficulty.score(level_metrics(song, lv)) or 0.0 for lv in kept}
    stay_sps = {lv.difficulty: level_metrics(song, lv).get("sps", 0.0) for lv in kept}
    _, bpm, beats, gsong, levels = build_levels(folder / song.song_file, wanted, bpm=song.bpm, seed=args.seed,
                                                title=song.title, artist=song.artist,
                                                a=a, independent=not args.derived, with_elements=not args.no_elements,
                                                style=args.style, choreo=shift_moves(song_moves(folder, args.moves), moves_shift(folder, args.moves)),
                                                lyrics=shift_lyrics(song_lyrics(folder, getattr(args, "lyrics", None)), lyr_shift),
                                                saved_lyrics_move=0.0 if lyr_shift else audio_prep_shift(folder),
                                                pace=getattr(args, "pace", 0.0),
                                                hook_offset=getattr(args, "hook_offset", 0.0),
                                                beats_override=grid, info=info,
                                                music_type=song_music_type(folder, getattr(args, "music_type", None)),
                                                instrumental=song_instrumental(folder, getattr(args, "instrumental", False)),
                                                # (with none of its own that stay, the ladder is evened and
                                                # finished as a new song's; until 1.9.1 an empty {} skipped both)
                                                neighbours=None if args.derived or not stay else stay,
                                                neighbour_sps=None if args.derived or not stay else stay_sps,
                                                finish_ladder=not stay,
                                                njs_above={d: njs_of_next_harder(song, d, wanted) for d in wanted},
                                                njs_below={d: njs_of_next_easier(song, d, wanted) for d in wanted},
                                                on_grid=own_grid, beat_map=song if song.regions else None)
    return a, bpm, beats, gsong, levels, info, lyr_shift


def v4_level_version(song) -> str:
    """The version a v4 level added to the song is written in: that of its own v4 level files (the
    newest of them), else the newest the game reads (4.1.0 for Beat Saber 1.40 and later), else 4.0.0."""
    own = sorted({lv.version for lv in song.levels if lv.version.startswith("4")},
                 key=lambda v: tuple(int(x) if x.isdigit() else 0 for x in v.split(".")))
    if own:
        return own[-1]
    try:
        import game as G
        g = G.find_game(song.folder, None)
        v = G.read_version(g) if g else None
        newest = G.newest_format(v) if v else None
        return newest["level_version"] if newest and newest["format"] == "v4" else "4.0.0"
    except Exception:  # noqa: BLE001  (no game found: the first v4 level version)
        return "4.0.0"


def into_format(song, asked: str | None) -> tuple[str, bool, bool]:
    """(format of the new level files, are they v4, is the song's Info.dat v4). New levels follow the
    song's own level files: v4 levels for a v4 song, v3 (or v2 if asked) for an older one, also when
    its Info.dat was made v4 over them (upgrade_song.py --length)."""
    from bsmap import level_format
    own = level_format(song)
    fmt = asked or own
    if (fmt == "v4") != (own == "v4"):
        sys.exit("This song's levels are v4 files, so new levels must be v4 too." if own == "v4" else
                 "This song's levels are older files (v2/v3): it takes v2 or v3 levels, not v4.")
    return fmt, fmt == "v4", song.info_version.startswith("4")


def into_environment(song, like: str | None, lk: dict | None) -> str:
    """The environment levels added to a song are played in: its look file's where the song's Info.dat
    gives each level its own (v4 and 2.1.0, as look.apply_look sets it), else that of the level whose
    entry they copy (set_level_entry's `like`), else the song's."""
    import preview as PV
    own = song.info_version.startswith("4") or str(song.info.get("_version", "")).startswith("2.1")
    if lk and own:
        return lk["environment"]
    lv = next((x for x in song.levels if x.characteristic == "Standard" and x.difficulty == like), None) \
        or next(iter(song.levels), None)
    return PV.environment_of(song, lv) if lv is not None else str(song.info.get("_environmentName") or "DefaultEnvironment")


def lightshow_events(song, folder: Path, name: str, bpm: float) -> list[dict]:
    """A v4 lightshow file's basic light events as make_lights gives them (v2-style, on a plain grid at
    `bpm`), for the sabers of the levels that show it. A row with no brightness has brightness 0, as official
    files leave out every field that is 0 (until 1.9.1 it was read as 1: lights off read as lit)."""
    d = json.loads((folder / name).read_text(encoding="utf-8-sig"))
    data = d.get("basicEventsData", [])
    out = []
    for e in d.get("basicEvents", []):
        i = e.get("i", 0)
        x = data[i] if isinstance(i, int) and 0 <= i < len(data) else {}
        out.append({"_time": round(song.beat_to_sec(float(e.get("b", 0))) * bpm / 60.0, 4), "_type": x.get("t", 0),
                    "_value": x.get("i", 0), "_floatValue": x.get("f", 0)})
    return out


def lights_report(levels: dict, beats, a, bpm: float, env: str, fmt: str, also: dict | None = None) -> dict:
    """What the hardest level's show uses in the environment, for the report (v4: the one lightshow
    the levels share, `also` One Saber's, dim where any of them has bombs)."""
    import lightshow as LS
    if not levels:
        return {}
    hardest = levels[max(levels, key=lambda d: DIFF_RANK[d])]
    bombs = ([b for lv in list(levels.values()) + list((also or {}).values()) for b in lv.bombs] if fmt == "v4"
             else hardest.bombs)
    return LS.summary(light_show(hardest.notes, beats, a, bpm, env, fmt, bombs))


GENERATOR = "beat-saber-mapper (generated)"


def lit_lightshow(song, folder: Path) -> str | None:
    """The lightshow file a level added to a v4 song shows: of the files its Info.dat names that exist and
    have lights in them, one the song's generated levels already show (the plugin's lights for the song,
    or a mapper's that earlier levels made here share), else the one most of its levels share, else the
    first. A file only a mapper's own level shows is never taken before the song's shared one."""
    ents = song.info.get("difficultyBeatmaps", [])
    names = [e.get("lightshowDataFilename") for e in ents]
    ours = [e.get("lightshowDataFilename") for e in ents if str(e.get("beatmapDataFilename", "")).endswith(".generated.dat")]
    shared = sorted(dict.fromkeys(names), key=lambda n: -names.count(n))

    def lit(n) -> bool:
        if not n or not (folder / n).is_file():
            return False
        try:
            d = json.loads((folder / n).read_text(encoding="utf-8-sig"))
        except (ValueError, OSError):
            return False
        return any(d.get(k) for k in ("basicEvents", "colorBoostEvents", "eventBoxGroups"))
    return next((n for n in ours + shared if lit(n)), None)


def lighters_of(song, name: str | None, but: dict | None = None) -> list[str]:
    """Who made the lights in lightshow file `name`: the lighters of another level of the song that shows
    it, else this plugin (a lightshow file it makes)."""
    for x in song.info.get("difficultyBeatmaps", []):
        if x is not but and name and x.get("lightshowDataFilename") == name and (x.get("beatmapAuthors") or {}).get("lighters"):
            return list(x["beatmapAuthors"]["lighters"])
    return [GENERATOR]


def lightshow_for_entry(song, folder: Path, fn: str, new_files: list[str], need_lights: bool) -> None:
    """A v4 Info.dat names a lightshow file for every level. The game reads it only for v4 level files
    (older ones carry their own lights), but every entry gets one that exists, and a v4 level one
    with lights (the caller makes Lightshow.generated.dat first when the song has none). The entry's
    lighters are whoever made the lights it shows (lighters_of)."""
    e = next(e for e in song.info["difficultyBeatmaps"] if e.get("beatmapDataFilename") == fn)
    if need_lights:
        lit = lit_lightshow(song, folder)
        if e.get("lightshowDataFilename") != lit:
            e["lightshowDataFilename"] = lit or "Lightshow.generated.dat"
    elif not (e.get("lightshowDataFilename") and (folder / e["lightshowDataFilename"]).is_file()):
        have = [x.get("lightshowDataFilename") for x in song.info["difficultyBeatmaps"]
                if x.get("lightshowDataFilename") and (folder / x["lightshowDataFilename"]).is_file()]
        if not have:
            import elements as E
            (folder / "Lightshow.generated.dat").write_text(json.dumps(E.lightshow_v4([]), separators=(",", ":")), encoding="utf-8")
            new_files.append("Lightshow.generated.dat")
            have = ["Lightshow.generated.dat"]
        e["lightshowDataFilename"] = have[0]
    # (an older level file carries the plugin's own lights: the game shows those, not the file named here)
    e.setdefault("beatmapAuthors", {})["lighters"] = (lighters_of(song, e.get("lightshowDataFilename"), but=e)
                                                      if need_lights else [GENERATOR])


def refuse_time_offset(song) -> None:
    """create_song.py --into stops on a song with a time offset (a v2 Info.dat's _songTimeOffset): the game plays
    its levels that much off its audio, as this plugin's tools read them (metrics, swap_audio.py, merge.py), and
    levels built from the audio would be off its own levels by as much. Until 1.9.1 they were written so, and
    neither the report's on_sounds nor check.py (which leave the offset out) showed it. (Checked before add_into,
    not in it: ladder.py calls add_into after it has moved levels aside, and refuses such a song itself.) The
    message names the swap onto the song's own audio that works the offset in (swap_audio.offset_fix; until
    1.9.1 it asked the user for audio)."""
    off = float(getattr(song, "song_offset", 0.0) or 0.0)
    if abs(off) > 1e-6:
        from swap_audio import offset_fix
        sys.exit(f"{Path(song.folder).name}: the song has a time offset (_songTimeOffset {off:+.3f} s): levels built from "
                 f"its audio would be {abs(off):.3f} s off its own levels in the game, so none are added. "
                 f"{offset_fix(song.folder, song.song_file)}.")


def _all_or_nothing(run):
    """add_into all or nothing (restore.all_or_nothing): when it stops half way (an error, an exit), the song's
    files and records go back as they were (until 1.9.1 the levels and Info.dat written so far stayed, with no
    record for restore.py)."""
    import functools

    @functools.wraps(run)
    def go(folder, *a, **k):
        import restore
        with restore.all_or_nothing(folder, restore.song_files(folder), made_go=True):
            return run(folder, *a, **k)
    return go


@_all_or_nothing
def add_into(folder: Path, args, wanted: list[str] | None) -> int:
    """Add audio-based levels to an existing song (its own audio and BPM), with the
    same backup/manifest as generate.py, so restore.py undoes it."""
    from bsmap import load_song
    from generate import backup, write_manifest
    song = load_song(folder)
    ours = {lv.difficulty for lv in song.levels if lv.characteristic == "Standard" and lv.filename.endswith(".audio.generated.dat")}
    have = {lv.difficulty for lv in song.levels if lv.characteristic == "Standard"}
    if args.replace:
        have -= ours                    # levels this tool made from the audio earlier are built again
    if wanted is None:
        wanted = [d for d in DIFFS if d not in have]       # every missing level, easier and harder ones
    clash = [d for d in wanted if d in have]
    if clash:
        sys.exit(f"{', '.join(clash)} already exist in this song; leave them or remove them first.")
    if not wanted:
        kept = keep_given_marks(folder, args)
        print("Nothing to do: every difficulty exists." + (f" Kept with the song: {kept}." if kept else ""))
        return 0
    fmt, v4, info_v4 = into_format(song, args.format)
    if not (folder / song.song_file).is_file():
        sys.exit(f"This song has no audio file ({song.song_file}), and levels built from the audio need it. "
                 "To make easier levels from the song's own map instead, use generate.py --no-audio.")
    readable_audio(folder / song.song_file)
    a, bpm, beats, gsong, levels, info, lyr_shift = build_into(folder, song, args, wanted)
    edges = silence_edges(*sf.read(str(folder / song.song_file), dtype="float32", always_2d=True))
    human = sorted((lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and not lv.generated),
                   key=lambda lv: DIFF_RANK[lv.difficulty])
    if fmt == "v2":
        drop_v2_extras(levels, bpm)
    like = human[-1].difficulty if human else None          # colours, environment and lightshow come from here
    lk = LK.load_look(folder, args.look)
    if lk:                                                  # (a v2 song stays in its own older environment)
        lk = LK.for_format(lk, fmt, lambda: LK.song_vibe(folder / song.song_file, info.get("music_profile") or {}),
                           into_environment(song, like, None))
    env = into_environment(song, like, lk)
    lit = lit_lightshow(song, folder) if v4 else None
    first = levels[min(levels, key=lambda d: DIFF_RANK[d])]
    # the bombs checked against the lights the new levels show: a v4 song's own lightshow when it has
    # one with lights, else one made for the environment (from the easiest new level in a v4 song)
    bombs_for_format(levels, fmt, a, beats, bpm, env, first.notes if v4 else None,
                     lightshow_events(song, folder, lit, bpm) if lit else None, song if song.regions else None)
    vnjs = njs_for_format(levels, fmt, v4_level_version(song) if v4 else "", a, bpm)
    report = {"song": folder.name, "method": "audio, Expert+ then derived" if args.derived else "audio, each level on its own",
              "format": fmt, "bpm": bpm, **{k: v for k, v in info.items() if k not in ("music_profile", "ladder")},
              "lights": (f"the song's own lightshow ({lit})" if lit else lights_report(levels, beats, a, bpm, env, fmt)),
              "levels": {}, **({"njs_events": NJS_NOTE} if vnjs else {})}
    if edges and edges[0] < LEAD_IN_S - 0.05:
        from placement import FIRST_CUBE_S
        report["lead_in"] = (f"the music starts {edges[0]:.1f} s in, with no lead-in: the new levels leave out what comes "
                             f"before {FIRST_CUBE_S} s. swap_audio.py --lead-in adds one: it moves every level of the song "
                             "(ask the user) and gives the generated ones their opening")
    # the song's own levels off their labels (a "Normal" that plays like a Hard, two levels the same):
    # the new levels still fit between them as they are labelled, squeezed; ladder.py relabels or
    # sets those aside and makes the rest evenly (the user's call)
    import ladder
    lp = ladder.plan(song)
    if lp["relabel"] or lp["set_aside"]:
        report["ladder_advice"] = lp["notes"] + [
            "the new levels fit between the song's own levels as they are labelled; ladder.py relabels or sets "
            "those aside and makes the rest evenly from the audio instead (ask the user)"]
    for d, lv in levels.items():
        m = level_metrics(gsong, lv, a)
        report["levels"][d] = {**info.get("ladder", {}).get(d, {}),
                               "notes": len(lv.notes), "swings_per_s": round(m.get("sps", 0), 2), "njs": lv.njs,
                               "reaction_ms": round(m.get("reaction_ms", 0)), "arcs": lv.arcs, "chains": lv.chains,
                               "bombs": len(lv.bombs), "walls": len(lv.walls), "on_sounds": round(m.get("onset_hit_frac", 0), 2),
                               **multi_hits_entry(lv), **body_walls_entry(lv)}
    if args.dry_run:
        print(json.dumps(report, indent=1))
        return 0
    import elements as E
    from bsmap import set_level_entry
    import lightshow as LS
    bdir = backup(song)
    new_files = []
    if v4 and not lit:
        # a v4 level needs a lightshow file; the song has none with lights, so make one for its environment
        new_bombs = [b for lv in levels.values() for b in lv.bombs]     # (the new levels share it: dim where any has bombs)
        (folder / "Lightshow.generated.dat").write_text(
            json.dumps(LS.v4_lightshow(light_show(first.notes, beats, a, bpm, env, "v4", new_bombs), song.sec_to_beat),
                       separators=(",", ":")), encoding="utf-8")
        new_files.append("Lightshow.generated.dat")
    for d, lv in sorted(levels.items(), key=lambda kv: DIFF_RANK[kv[0]]):
        fn = f"{d}Standard.audio.generated.dat"
        if v4:
            # v4 keeps tempo in AudioData.dat and lights in the song's lightshow file
            remap_beats(lv, song, bpm)
            ver = v4_level_version(song)
            data = E.beatmap_v4(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []), ver,
                                getattr(lv, "njs_events", None))
        else:
            data = level_data(lv, fmt, beats, a, bpm, env=env)
            if song.regions:                                # the song's tempo map (BPMInfo.dat): the levels follow it
                data = on_tempo_map(data, song, bpm)
        # (a v4 Info.dat names the level's mappers; an older one shows the label)
        label = GENERATOR if info_v4 else GENERATED_LABEL.format(DIFF_SHOWN[d])
        (folder / fn).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        set_level_entry(song, d, fn, lv.njs, lv.offset, label, like)
        if info_v4:
            lightshow_for_entry(song, folder, fn, new_files, need_lights=v4)
        new_files.append(fn)
    if lk:                                                  # the song's look file styles the new levels
        report["look"] = {"applied": LK.apply_look(song.info, lk, new_files), **{k: v for k, v in lk.items() if k != "file"}}
    else:
        report["look"] = "the song's own (no look file for it)"
    song.info_path.write_text(json.dumps(song.info, indent=2), encoding="utf-8")
    save_voice_record(folder, [("Standard", d, f"{d}Standard.audio.generated.dat", lv) for d, lv in levels.items()],
                      folder / song.song_file)
    if args.moves:
        save_song_moves(folder, args.moves, moves_shift(folder, args.moves))
    if getattr(args, "lyrics", None):
        save_song_lyrics(folder, args.lyrics, lyr_shift, a)
    save_lyric_moves(folder, a)
    if args.look:
        LK.save_look(folder, args.look, lk)
    save_song_music_type(folder, getattr(args, "music_type", None) or info.get("music_type"))
    if getattr(args, "instrumental", False):
        save_song_instrumental(folder)
    write_manifest(bdir, song, new_files, report, replaced=bool(getattr(args, "replace", False)))
    print(json.dumps(report, indent=1))
    return 0


def add_one_saber_into(folder: Path, args, wanted: list[str] | None) -> int:
    """Add One Saber levels to an existing song, built from its own audio on the beat grid of its
    levels (its two-hand levels stay as they are), with the same backup and manifest as add_into,
    so restore.py undoes it."""
    from bsmap import load_song, set_level_entry
    from generate import backup, write_manifest
    song = load_song(folder)
    ours = {lv.difficulty for lv in song.levels if lv.characteristic == "OneSaber" and lv.filename.endswith(".generated.dat")}
    have = {lv.difficulty for lv in song.levels if lv.characteristic == "OneSaber"}
    if args.replace:
        have -= ours                                        # One Saber levels this tool made are built again
    wanted = wanted if wanted is not None else [d for d in DIFFS if d not in have]
    clash = [d for d in wanted if d in have]
    if clash:
        sys.exit(f"One Saber {', '.join(clash)} already exist in this song; leave them or remove them first.")
    if not wanted:
        kept = keep_given_marks(folder, args)
        print("Nothing to do: every One Saber difficulty exists." + (f" Kept with the song: {kept}." if kept else ""))
        return 0
    fmt, v4, info_v4 = into_format(song, args.format)
    if not (folder / song.song_file).is_file():
        sys.exit(f"This song has no audio file ({song.song_file}), and levels built from the audio need it.")
    readable_audio(folder / song.song_file)
    a = A.analyze(folder / song.song_file)
    a.src = str(folder / song.song_file)                    # (the beat its blocks are judged on: timing.tracked_beat)
    grid = human_grid(song, a)
    lyr_shift = lyrics_shift(folder, getattr(args, "lyrics", None))
    info: dict = {}
    choreo = shift_moves(song_moves(folder, args.moves), moves_shift(folder, args.moves))
    # (the song's analysis as its two-hand levels get it: voice, lyrics, beat grid; no level built)
    a, bpm, beats, gsong, _ = build_levels(folder / song.song_file, [], bpm=song.bpm, seed=args.seed,
                                           title=song.title, artist=song.artist, a=a, style=args.style, choreo=choreo,
                                           lyrics=shift_lyrics(song_lyrics(folder, getattr(args, "lyrics", None)), lyr_shift),
                                           saved_lyrics_move=0.0 if lyr_shift else audio_prep_shift(folder),
                                           hook_offset=getattr(args, "hook_offset", 0.0), beats_override=grid, info=info,
                                           music_type=song_music_type(folder, getattr(args, "music_type", None)),
                                           instrumental=song_instrumental(folder, getattr(args, "instrumental", False)))
    import difficulty
    fixed = {lv.difficulty: difficulty.score(level_metrics(song, lv)) or 0.0 for lv in song.levels   # (One Saber levels that stay)
             if lv.characteristic == "OneSaber" and lv.notes and lv.difficulty not in wanted}
    one = build_one_saber_levels(a, beats, bpm, wanted, seed=args.seed, choreo=choreo, mapper_grid=grid is not None,
                                 pace=getattr(args, "pace", 0.0), with_elements=not args.no_elements, info=info,
                                 fixed=fixed, beat_map=song if song.regions else None)
    if fmt == "v2":
        drop_v2_extras(one)
    human = sorted((lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes and not lv.generated),
                   key=lambda lv: DIFF_RANK[lv.difficulty])
    like = human[-1].difficulty if human else None
    lk = LK.load_look(folder, args.look)
    if lk:                                                  # (as add_into)
        lk = LK.for_format(lk, fmt, lambda: LK.song_vibe(folder / song.song_file, info.get("music_profile") or {}),
                           into_environment(song, like, None))
    env = into_environment(song, like, lk)
    lit = lit_lightshow(song, folder) if v4 else None
    first = one[min(one, key=lambda d: DIFF_RANK[d])]
    bombs_for_format(one, fmt, a, beats, bpm, env, first.notes if v4 else None,     # (as add_into)
                     lightshow_events(song, folder, lit, bpm) if lit else None, song if song.regions else None)
    vnjs = njs_for_format(one, fmt, v4_level_version(song) if v4 else "", a, bpm)
    report = {"song": folder.name, "method": "audio, One Saber", "format": fmt, "bpm": bpm,
              **{k: v for k, v in info.items() if k not in ("music_profile", "ladder", "one_saber")},
              "lights": (f"the song's own lightshow ({lit})" if lit else lights_report(one, beats, a, bpm, env, fmt)),
              "one_saber": one_saber_report(gsong, one, a, info), **({"njs_events": NJS_NOTE} if vnjs else {})}
    if args.dry_run:
        print(json.dumps(report, indent=1))
        return 0
    import elements as E
    import lightshow as LS
    bdir = backup(song)
    new_files = []
    if v4 and not lit:
        new_bombs = [b for lv in one.values() for b in lv.bombs]     # (the new levels share it: dim where any has bombs)
        (folder / "Lightshow.generated.dat").write_text(
            json.dumps(LS.v4_lightshow(light_show(first.notes, beats, a, bpm, env, "v4", new_bombs), song.sec_to_beat),
                       separators=(",", ":")), encoding="utf-8")
        new_files.append("Lightshow.generated.dat")
    for d, lv in sorted(one.items(), key=lambda kv: DIFF_RANK[kv[0]]):
        fn = f"{d}OneSaber.audio.generated.dat"
        if v4:
            remap_beats(lv, song, bpm)
            ver = v4_level_version(song)
            data = E.beatmap_v4(lv.notes, lv.walls, lv.bombs, lv.raw.get("sliders", []), lv.raw.get("burstSliders", []), ver,
                                getattr(lv, "njs_events", None))
        else:
            data = level_data(lv, fmt, beats, a, bpm, env=env)
            if song.regions:                                # (as add_into)
                data = on_tempo_map(data, song, bpm)
        label = GENERATOR if info_v4 else GENERATED_LABEL.format(DIFF_SHOWN[d])
        (folder / fn).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        set_level_entry(song, d, fn, lv.njs, lv.offset, label, like, characteristic="OneSaber")
        if info_v4:
            lightshow_for_entry(song, folder, fn, new_files, need_lights=v4)
        new_files.append(fn)
    if lk:
        report["look"] = {"applied": LK.apply_look(song.info, lk, new_files), **{k: v for k, v in lk.items() if k != "file"}}
    song.info_path.write_text(json.dumps(song.info, indent=2), encoding="utf-8")
    if args.moves:
        save_song_moves(folder, args.moves, moves_shift(folder, args.moves))
    if getattr(args, "lyrics", None):
        save_song_lyrics(folder, args.lyrics, lyr_shift, a)
    save_lyric_moves(folder, a)
    if args.look:
        LK.save_look(folder, args.look, lk)
    save_song_music_type(folder, getattr(args, "music_type", None) or info.get("music_type"))
    if getattr(args, "instrumental", False):
        save_song_instrumental(folder)
    write_manifest(bdir, song, new_files, report, replaced=bool(getattr(args, "replace", False)))
    print(json.dumps(report, indent=1))
    return 0


def readable_audio(src: Path) -> None:
    """Stop with a plain message when the audio file is missing or in a format this tool cannot
    read (an .m4a/.aac from a music store, a .wma, a damaged download), instead of a traceback."""
    if not src.is_file():
        sys.exit(f"No audio file at {src}")
    try:
        import soundfile as sf
        sf.info(str(src))
    except ImportError:
        sys.exit("This needs the Python packages numpy and soundfile: pip install numpy soundfile")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Cannot read {src.name} as audio ({e.__class__.__name__}). Supported: mp3, ogg/egg, wav, flac. "
                 "Convert other formats (m4a/aac, wma...) to one of those first, or check that the file is "
                 "not damaged.")


def make_parser() -> argparse.ArgumentParser:
    """The command line (swap_audio.py builds levels with its defaults too)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="?", help="audio file (not needed with --into)")
    ap.add_argument("--out", help="folder to create the song folder in (e.g. CustomLevels)")
    ap.add_argument("--into", help="add audio-based levels to this existing song folder instead (uses its audio and BPM)")
    ap.add_argument("--derived", action="store_true",
                    help="build Expert+ and derive the easier levels from it (default: every level built on its own, so each is unique)")
    ap.add_argument("--no-elements", action="store_true", help="notes and walls only: no arcs, chains or bombs")
    ap.add_argument("--one-saber", action="store_true",
                    help="One Saber levels too (a new song), or with --into: add One Saber levels to the song (its "
                         "two-hand levels stay as they are)")
    ap.add_argument("--replace", action="store_true",
                    help="with --into: build the levels this tool made from the audio earlier again (human-made levels are never touched)")
    ap.add_argument("--style", choices=["dance", "standard"], default="dance",
                    help="dance: the song's own moves or its music type's, mixed with idioms from human maps (default); "
                         "standard: idioms only")
    ap.add_argument("--moves", "--choreo", dest="moves",
                    help="a moves file written for this song (format: references/song-moves.md). It is saved with the "
                         "song, so later runs find it by themselves. Without one, general moves for the song's type of music are used")
    ap.add_argument("--pace", type=float, default=0.0,
                    help="make every level this many steps busier (> 0, about 10%% more hits each) or calmer (< 0): "
                         "for a song that feels faster or slower than its density says (the user's ear decides)")
    ap.add_argument("--hook-offset", type=float, default=0.0,
                    help="seconds to move the hook (and the words placed after it) when the user hears its "
                         "doubles land early (> 0 moves them later) or late (< 0)")
    ap.add_argument("--instrumental", action="store_true",
                    help="the song has no singing (lrclib marks it instrumental): what the voice separator finds is an "
                         "instrument (a violin, a sax), followed as the song's lead line all through; kept with the song")
    ap.add_argument("--lyrics", help="the song's timed lyrics (.lrc): each sung line's start becomes a vocal entrance, "
                    "lines with the title's words the hook's double hits; saved with the song")
    ap.add_argument("--look", help="a look file written for this song: its environment and colours (format: "
                                   "references/song-look.md). Saved with the song like --moves. Without one, a new song's "
                                   "look is picked from the music's mood, and levels added with --into keep the song's own")
    ap.add_argument("--difficulties", help="comma list (default: all five; with --into: every missing one, easier and "
                                           "harder, each tuned to rate between the levels the song already has)")
    ap.add_argument("--format", choices=FORMATS,
                    help="file format to write. A new song's default: the newest the installed Beat Saber reads (game.py): "
                         "v4 from 1.34.5 (Info.dat v4: the song list shows its length; AudioData.dat, a lightshow file), "
                         "v3 from 1.20 (arcs and chains, no length shown), v2 before (no arcs or chains). When the game's "
                         "version cannot be found the script stops with exit code 3: ask the user. With --into the "
                         "default follows the song's level files")
    ap.add_argument("--game", help="the Beat Saber folder, when it is not where Steam or the Oculus app installs it and "
                                   "--out is not inside it (its version picks the format)")
    ap.add_argument("--mark-custom", action="store_true",
                    help="end the song's subtitle with [Custom]: for a song that is also one of the game's own songs, "
                         "so the two are told apart in the song list and in a search (upgrade_song.py does it for a "
                         "song made already)")
    ap.add_argument("--title")
    ap.add_argument("--artist")
    ap.add_argument("--bpm", type=float, help="override the detected tempo")
    ap.add_argument("--music-type", choices=MUSIC_TYPES,
                    help="the type of music, when the measured one is wrong (a metal song typed a ballad or pop): it "
                         "sets the general moves of a song with no moves file, the look, and how many chains, walls "
                         "and bombs the levels get; kept with the song for the levels made later")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an existing generated folder of the same name")
    ap.add_argument("--folder-name", help="the new song folder's name (default: '<artist> - <title> (generated)', or "
                    "the name of this song's folder built before, so the game keeps its play history)")
    return ap


def main(argv=None):
    ap = make_parser()
    args = ap.parse_args(argv)

    wanted = [d.strip() for d in args.difficulties.split(",") if d.strip()] if args.difficulties else None
    for d in wanted or []:
        if d not in DIFFS:
            sys.exit(f"Unknown difficulty {d}; use {', '.join(DIFFS)}")
    if args.into:
        if (Path(args.into) / ".bsmapper" / "audio-swap-pending").exists():   # (swap_audio.py --remake builds in it itself)
            sys.exit(f"{Path(args.into).name}: an audio swap or lead-in is waiting (swap_audio.py): check it, then "
                     "--finish it (or --undo it) before building levels on it.")
        from bsmap import load_song
        refuse_time_offset(load_song(Path(args.into)))
        if args.one_saber:
            return add_one_saber_into(Path(args.into), args, wanted)
        return add_into(Path(args.into), args, wanted)
    wanted = wanted or list(DIFFS)
    if not args.audio or not args.out:
        sys.exit("Give an audio file and --out <folder> (or --into <song folder>).")
    import game as G
    chosen = G.choose_format(args.format, near=args.out, given=args.game)   # (stops here when it must be asked)
    src = Path(args.audio)
    readable_audio(src)
    title, artist = tags(src)
    title, artist = args.title or title, args.artist or artist
    title, subtitle = (title, "") if args.title else split_title(title)
    if getattr(args, "mark_custom", False):
        from upgrade_song import marked
        subtitle = marked(subtitle)
    binfo: dict = {}
    # the audio as the game will play it (silence cut, a lead-in before the music): every analysis,
    # the lyrics and song.egg use it, so they line up
    import atexit
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="bsmapper-"))
    atexit.register(shutil.rmtree, work, True)
    # (a song's saved moves or lyrics given again are on its audio: moved onto the new one by what is left of
    # the shift; the given files kept as they are now, for --force replaces that folder before they are kept)
    moves_back, lyrics_back = saved_on_audio(args.moves), saved_on_audio(args.lyrics)
    kept_moves, kept_lyrics, kept_look = keep_given(work, args.moves, args.lyrics, args.look)
    play, prep = prepare_audio(src, work)
    play, loud = level_audio(play, work)                    # (at the game's loudness: the voice is separated from it)
    # ... and the levels are built on song.egg itself, encoded once here: check.py, audit.py and the
    # preview judge every block against that file, and the encoding can drop a faint hit the source
    # has (a block put there would sit on no sound). The voice is separated from `play` as before.
    egg = work / "song.egg"
    encoded = write_audio(play, egg, level=False)
    a0 = A.analyze(egg)
    # (its beats onto the levels' whole beats: a little more lead-in, and the audio made and heard again;
    # a band that drifts, its tempo map's first tempo onto them, in a format that keeps a map)
    plan: dict = {}
    lead = grid_lead(a0, egg, args.bpm, moves_bar_lines(shift_moves(song_moves(None, args.moves), prep.get("shift_s", 0.0) - moves_back)),
                     tempo_map=chosen["format"] != "v2", plan=plan)
    if lead:
        play, prep = prepare_audio(src, work, extra=lead)
        play, loud = level_audio(play, work)
        encoded = write_audio(play, egg, level=False)
        a0 = A.analyze(egg)
    encoded["loudness"] = loud
    a, bpm, beats, song, levels = build_levels(play, wanted, a=a0, bpm=args.bpm, seed=args.seed, title=title, artist=artist,
                                               independent=not args.derived, with_elements=not args.no_elements,
                                               style=args.style, choreo=shift_moves(song_moves(None, args.moves), prep.get("shift_s", 0.0) - moves_back), info=binfo,
                                               lyrics=shift_lyrics(song_lyrics(None, args.lyrics), prep.get("shift_s", 0.0) - lyrics_back),
                                               pace=args.pace, hook_offset=args.hook_offset, music_type=args.music_type,
                                               instrumental=args.instrumental, finish_ladder=True, on_grid=True,
                                               tempo_map=plan["tempo_map"])
    regions = binfo.pop("_tempo_map", None) or []
    binfo["audio_prep"] = prep
    one = build_one_saber_levels(a, beats, bpm, wanted, seed=args.seed, choreo=shift_moves(song_moves(None, args.moves), prep.get("shift_s", 0.0) - moves_back),
                                 pace=args.pace, with_elements=not args.no_elements, info=binfo,
                                 beat_map=TempoMap(regions) if regions else None) if args.one_saber else {}
    # the song ends more than 2 s after its last thing to hit or dodge (the ranking criteria): where a level's
    # last object comes closer to its end (a song that stops on its last hit), silence after the music, and
    # song.egg encoded again (nothing before it moves; the voice separated from `play` is still the song's)
    extra = end_silence(a.duration, last_object_end(levels, one))
    if extra > 0:
        encoded = {**write_audio(pad_end(play, work, extra), egg, level=False), "loudness": loud}
        prep["end_silence_added_s"] = extra

    fmt = chosen["format"]
    if fmt == "v2":
        drop_v2_extras(levels, bpm)
        drop_v2_extras(one)
    vibe = LK.song_vibe(play, binfo.get("music_profile") or {})
    lk = LK.for_format(LK.load_look(None, args.look) or LK.auto_look(vibe), fmt, vibe)
    env = lk["environment"]
    # (a new v4 song lights every level with one show, made from its hardest level)
    show_notes = levels[max(levels, key=lambda d: DIFF_RANK[d])].notes if fmt == "v4" and levels else None
    # (a song whose band drifts from its one tempo: its tempo map, the last tempo on to the song's end, and
    # every object counted by it, none moved: the levels were built on its beats, grid_beats; the bombs are
    # judged on the sabers as the map times them)
    if regions:
        s0_, s1_, b0_, b1_ = regions[-1]
        end_ = a.duration + extra
        regions[-1] = (s0_, round(end_, 6), b0_, round(b0_ + (end_ - s0_) * (b1_ - b0_) / (s1_ - s0_), 6))
    tm = TempoMap(regions) if regions else None
    bombs_for_format(levels, fmt, a, beats, bpm, env, show_notes, beat_map=tm)
    bombs_for_format(one, fmt, a, beats, bpm, env, show_notes, beat_map=tm)
    vnjs = [njs_for_format(group, fmt, chosen["level_version"], a, bpm) for group in (levels, one)]
    if tm is not None:
        for group in (levels, one):
            for lv in group.values():
                remap_beats(lv, tm, bpm)
    top_ = levels[max(levels, key=lambda d: DIFF_RANK[d])] if levels else None
    on_grid = on_grid_share([n.t for n in top_.notes] if top_ else [],
                            tm.sec_to_beat if tm is not None else (lambda t_: t_ * bpm / 60.0), 60.0 / bpm)
    report = {"title": title, "artist": artist, "format": fmt, "format_why": chosen["why"], "bpm": bpm,
              "grid": {"lead_in_change_s": prep.get("grid_lead_s", 0.0), "blocks_on_grid": round(on_grid, 3),
                       **({"tempo_map": [f"{mmss(r[0])} {(r[3] - r[2]) / (r[1] - r[0]) * 60.0:.2f} BPM" for r in regions]}
                          if regions else {})},
              **({"njs_events": NJS_NOTE} if any(vnjs) else {}),
              "duration_s": round(a.duration + extra, 1),
              "style": args.style, "music_type": binfo.get("music_type"), "moves": binfo.get("moves"),
              "look": {k: v for k, v in lk.items() if k != "file"}, "mood": vibe,
              "lights": lights_report(levels, beats, a, bpm, env, fmt, one),
              # what the build decided (voice, lyrics gaps, words, hook...), as --into reports it
              **{k: v for k, v in binfo.items() if k not in ("music_profile", "ladder", "music_type", "moves")},
              "levels": {}}
    import difficulty
    for d, lv in levels.items():
        m = level_metrics(song, lv, a)
        rated = difficulty.score(m)
        report["levels"][d] = {"rated": round(rated, 2) if rated is not None else None,
                               **binfo.get("ladder", {}).get(d, {}), "notes": len(lv.notes), "swings_per_s": round(m.get("sps", 0), 2),
                               "njs": lv.njs, "reaction_ms": round(m.get("reaction_ms", 0)),
                               "arcs": lv.arcs, "chains": lv.chains, "bombs": len(lv.bombs),
                               "walls": len(lv.walls), "on_sounds": round(m.get("onset_hit_frac", 0), 2),
                               **multi_hits_entry(lv), **body_walls_entry(lv)}
    if one:
        report["one_saber"] = one_saber_report(song, one, a, binfo)
    from check import intro_note
    if intro_note(levels.values()):
        report["long_intro"] = intro_note(levels.values())
    folder, named = song_folder(Path(args.out), src, title, subtitle, artist, getattr(args, "folder_name", None),
                                getattr(args, "game", None))
    report["folder"] = str(folder)
    report.update(named)
    # the names the song list shows, in letters the game's font has (bsmap.game_text: Cyrillic and Greek in Latin
    # letters; until 1.9.4 they showed as "?"); the folder keeps its name (the song's play history goes by it)
    from bsmap import game_text, undrawn
    for what, old in (("title", title), ("subtitle", subtitle), ("artist", artist)):
        new = game_text(old)
        if new != old:
            report.setdefault("names", []).append(f"the {what} in Latin letters for the game: {old} -> {new}")
        if undrawn(new):
            report.setdefault("names", []).append(f"the game shows \"?\" for {undrawn(new)} in the {what} ({new}): pass it "
                                                  "in Latin letters (--title, --artist)")
    title, subtitle, artist = game_text(title), game_text(subtitle), game_text(artist)
    if args.dry_run:
        print(json.dumps(report, indent=1))
        return 0
    if folder.exists():
        if not args.force or not (folder / ".bsmapper-created").exists():
            sys.exit(f"{folder} already exists" + ("" if (folder / ".bsmapper-created").exists() else " and was not made by this tool")
                     + (" (this song as built before: the game keeps its play history by the folder's name; --folder-name "
                        "sets another)" if named.get("folder_kept") else "")
                     + ". Use --force to replace a folder this tool made.")
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(egg, folder / "song.egg")
    report["audio"] = encoded
    try:                                                    # (the check then hears the voice too)
        import vocals
        vocals.alias(folder / "song.egg", play)
    except Exception:
        pass
    cover = write_song_cover(folder, src, f"{artist}{title}")
    if fmt == "v4":
        write_song_v4(folder, title, artist, bpm, a, beats, levels, subtitle, cover, one_saber=one,
                      info_version=chosen["info_version"], level_version=chosen["level_version"],
                      lufs=loud.get("lufs", loud.get("lufs_before", 0.0)), env=env, tm=tm)
    entries, entries_one = [], []
    for group, out_ in ((levels, entries), (one, entries_one)):
        for d, lv in group.items() if fmt != "v4" else ():
            (folder / lv.filename).write_text(json.dumps(level_data(lv, fmt, beats, a, bpm, env=env, tm=tm),
                                                         separators=(",", ":")), encoding="utf-8")
            out_.append({"_difficulty": d, "_difficultyRank": DIFF_RANK[d], "_beatmapFilename": lv.filename,
                         "_noteJumpMovementSpeed": lv.njs, "_noteJumpStartBeatOffset": lv.offset,
                         "_customData": {"_difficultyLabel": GENERATED_LABEL.format(DIFF_SHOWN[d])}})
    info = {"_version": "2.0.0", "_songName": title, "_songSubName": subtitle, "_songAuthorName": artist,
            "_levelAuthorName": "beat-saber-mapper", "_beatsPerMinute": bpm, "_songTimeOffset": 0, "_shuffle": 0,
            "_shufflePeriod": 0.5, "_previewStartTime": preview_start(a), "_previewDuration": 10,
            "_songFilename": "song.egg", "_coverImageFilename": cover, "_environmentName": "DefaultEnvironment",
            "_allDirectionsEnvironmentName": "GlassDesertEnvironment",
            "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": entries}]
            + ([{"_beatmapCharacteristicName": "OneSaber", "_difficultyBeatmaps": entries_one}] if entries_one else [])}
    if fmt != "v4":
        (folder / "Info.dat").write_text(json.dumps(info, indent=2), encoding="utf-8")
        if tm is not None:                                  # (the tempo map as the official editor keeps a v3 song's;
                                                            # its levels' own bpmEvents time them in the game)
            ia = sf.info(str(folder / "song.egg"))
            (folder / "BPMInfo.dat").write_text(json.dumps({
                "_version": "2.0.0", "_songSampleCount": ia.frames, "_songFrequency": ia.samplerate,
                "_regions": [{"_startSampleIndex": int(round(s0 * ia.samplerate)),
                              "_endSampleIndex": int(round(s1 * ia.samplerate)) if i_ < len(tm.regions) - 1 else ia.frames,
                              "_startBeat": round(b0, 6),
                              "_endBeat": round(b1 if i_ < len(tm.regions) - 1 else tm.sec_to_beat(ia.frames / ia.samplerate), 6)}
                             for i_, (s0, s1, b0, b1) in enumerate(tm.regions)]}, indent=1), encoding="utf-8")
    ip = folder / "Info.dat"                               # the song's environment and colours
    info_now = json.loads(ip.read_text(encoding="utf-8"))
    LK.apply_look(info_now, lk)
    ip.write_text(json.dumps(info_now, indent=2), encoding="utf-8")
    (folder / ".bsmapper-created").write_text("made by beat-saber-mapper create_song.py\n", encoding="utf-8")
    save_voice_record(folder, [(lv.characteristic, d, lv.filename, lv) for d, lv in levels.items()], folder / "song.egg")
    if prep:                                                # (audit.py: the recording is not on the song's timeline)
        (folder / ".bsmapper").mkdir(exist_ok=True)
        (folder / ".bsmapper" / "audio_prep.json").write_text(json.dumps({"source": src.name, **prep}, indent=1),
                                                              encoding="utf-8")
    if args.moves:
        save_song_moves(folder, kept_moves, prep.get("shift_s", 0.0) - moves_back)
    if args.lyrics:
        save_song_lyrics(folder, kept_lyrics, prep.get("shift_s", 0.0) - lyrics_back, a)
    save_lyric_moves(folder, a)
    if args.look:
        LK.save_look(folder, kept_look, lk)
    save_song_music_type(folder, args.music_type or binfo.get("music_type"))
    if args.instrumental:
        save_song_instrumental(folder)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
