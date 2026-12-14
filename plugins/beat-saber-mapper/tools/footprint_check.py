"""Check that the repository holds no footprint of the user's own song library before it is pushed:
no song title, artist (featured artists and a soundtrack's film included), mapper (a guest mapper a level's
label names too), lighter or line of lyrics from the songs in their CustomLevels folder, and no piece of a
lyric line quoted as an example or used as test data: three words in a row, two words that are the whole
quote, or one word that is the whole quote, written as sung (split into its syllables or held: "ab-cd-ef",
"abcdeee"). A quote is what stands in quote marks (double or single ones, or backticks) and a value in a
YAML file; in Python and JSON, every string but a docstring (the code's own prose: a quote inside one still
counts). The game's own name is no one's: a subtitle "Beat Saber Remix" (how song-remixer names its
remixes) names no remixer. A piece of a line made only of everyday words, sung fillers such as "oh" or
"na" and words the repository uses in its own prose ("the end of", "it feels like") is the plugins' own
speech, not a quote.

    python tools/footprint_check.py "<Beat Saber>/Beat Saber_Data/CustomLevels"

Reads the library at run time (nothing of it is written anywhere) and searches every text file of the
repository that git would push (the plugin, the marketplace's README and manifest, the GitHub workflows;
not what .gitignore keeps local, such as levels.csv), and the names of its files and folders, except the
vendored three.js and the game's own names: its environments, and their lights and light groups in
references/environment-lights.json (a light group named like a song is the game's, not the library's). A
file is read by its byte-order mark (UTF-8, UTF-16 or UTF-32), else as UTF-8, else as Windows-1252 (what
Windows PowerShell 5.1 writes). A name with a word that is neither everyday nor the repository's own is
found in any case and in an identifier or a file name ("vexil_quarn", "VEXIL-QUARN.json"): an artist's, a
mapper's, and a title's of two words or more; any other as written, capitals and all (in lower case it is
those words in a sentence). A line of lyrics is found in any case. A name or a line of lyrics broken over
two lines of a docstring, a comment or a paragraph, or written in Python strings one after the other, is
found too, and so is one written with escapes in a Python or JSON string ("Caf\\u00e9"), and a quote that
runs over a line break.
Exit code 1 when anything is found, with the file, line and what matched, or when a text file cannot be
read (each is listed); 2 when the folder holds no songs (a wrong path must not pass).
"""
from __future__ import annotations

import ast
import codecs
import functools
import io
import json
import re
import subprocess
import sys
import tokenize
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKET = ROOT.parent.parent
SKIP_DIRS = {"vendor", "__pycache__", ".git"}
BINARY = {".png", ".webp", ".jpg", ".jpeg", ".gif", ".ico", ".ogg", ".egg", ".mp3", ".wav", ".flac", ".pyc", ".zip"}
# a timed line of lyrics as create_song.py reads it (its LRC_LINE and LRC_WORD_TAG): one or more time tags
# ([mm:ss], [mm:ss.xx] or [mm:ss:xx]) and its words; an enhanced file's word times ("<00:12.40>") are no words
# (until 1.9.1 only a line with one [mm:ss.xx] tag was read: a line with two tags kept the second one's numbers
# among its words, so it never became a term, and a [mm:ss:xx] or word-timed line gave none at all)
LRC_LINE = re.compile(r"((?:\[\d+:\d+(?:[.:]\d+)?\]\s*)+)(.*)")
LRC_WORD_TAG = re.compile(r"<(\d+):(\d+)(?:[.:](\d+))?>")
BRACKET_NOTE = re.compile(r"\s*\[[^\]]*\]\s*")      # an untimed line wholly in brackets ("[ar:...]", "[Chorus]")
# letters written as their presentation forms, or full-width (create_song.PRESENTATION_FORMS): read as the letters
PRESENTATION_FORMS = re.compile("[\ufb00-\ufdff\ufe70-\ufefe\uff01-\uff5e]+")
QUOTED = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
# outside Python also single quotes, straight or curly (an apostrophe is none: a quote opens where no letter or
# digit stands just before it and closes where none stands just after it; an apostrophe between two letters
# inside it stays in it), and backticks (until 1.9.1 only double quotes made a quote there)
QUOTED_MORE = re.compile(r"(?<![^\W_])'((?:[^'\n]|(?<=[^\W_])'(?=[^\W_]))+)'(?![^\W_])"
                         r"|‘((?:[^’\n]|(?<=[^\W_])’(?=[^\W_]))+)’(?![^\W_])|`([^`\n]+)`")
LRC_TAGS = re.compile(r"\[\d+:\d+(?:[.:]\d+)?\]|<\d+:\d+(?:[.:]\d+)?>")   # (a quoted lyric line's time tags: no code)
JSON_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"')
YAML_KEY = re.compile(r"""^\s*(?:-\s+)?(?:[\w.\-]+|"[^"\n]*"|'[^'\n]*')[ \t]*:(?:[ \t]+|$)""")
# a space in a name as a file may write it: on one line, or the line break the name is broken over (the break,
# the next line's indentation and the mark a comment or a quoted block starts its lines with)
GAP = r"(?:[ \t]*\r?\n[ \t]*(?:(?:#+|//+|\*+|>+)[ \t]*)?|[ \t]+)"
# ... and as an identifier or a file name may write it too: "_", "-", "." or "/" (or nothing) between its words
LOOSE_GAP = r"(?:(?:[^\w\n]|_)*(?:\n[ \t]*(?:(?:#+|//+|\*+|>+)[ \t]*)?)?)"
FRAGMENT_WORDS = 3       # this many words of a lyric line in a row, inside quotes: a quote from the song
CODE_CHARS = set("=[]{}#<>|\\")   # (a "quote" with these in it is two strings of code paired up wrongly)
GAME_WORDS = {"beat saber", "beat games"}   # the game and its maker: the plugin names them everywhere
# a piece of a lyric line of only these words and the repository's own (own_words) is everyday speech ("in front
# of", "tell me what"), not a quote; a letter alone is no word (a pattern's \s, an initial)
EVERYDAY = set("""the a an and or but if of in on at to for from with by as is are was were be been being am i
you he she it we they me him her us them my your his its our their this that these those there here what who when
where why how not no yes so do does did done have has had will would can could should just all one more most some
any up down out over back now then than too very only own same also again ever never front way time tell say said
get got go going come make know see look want like let oh ooh yeah la na hey whoa uh ah into onto upon through
i'm i've i'll i'd you're you've you'll you'd he's she's it's we're we've we'll they're they've they'll that's
there's what's let's don't doesn't didn't can't won't isn't aren't wasn't ain't
bar bars beat beats note notes song songs line lines""".split()) | set("bcdefghjklmnopqrstuvwxyz")
# the syllables a singer fills a line with: a word sung of only these ("oh-ooh", "na-na-na") is no one's
FILLER = set("""oh ooh ah aah uh huh eh ay aye ey hey ho hoo whoa woah wo woo yeah yea ya yo na nah la da di du doo
ba bum dum pa ra sha ha hah mm mmm hm hmm""".split())
OWN_FILES = 2            # a word the repository's own prose uses in this many files is one of its own words
# a word as sung: letters, an apostrophe inside, its syllables joined by "-" ("zo-ra-vin-del"); sung, as a quote
# writes one, when split so or held (a letter three times or more: "zooorn")
SUNG_WORD = re.compile(r"[^\W\d_]+(?:['\u2019\-][^\W\d_]+)*")
SUNG_LOOKING = re.compile(r"-|([^\W\d_])\1\1", re.I)
SUNG_MIN = 3             # letters a sung word needs, joined and its held letters as one, to be the song's
# names in a subtitle: "(feat. A and B)", "ft. A, B", "(A Remix)", 'From "Film"' (store notes such as
# "Radio Edit" or "Remastered" are not names)
FEAT = re.compile(r"\b(?:feat\.?|ft\.?|featuring|with)\s+([^()\[\]]+)", re.I)
SOURCE = re.compile(r"\bfrom\s+[\"“']?([^\"”'()\[\]]+)", re.I)
REMIX = re.compile(r"([^()\[\],]+?)\s+remix\b", re.I)
NAME_SPLIT = re.compile(r",|&| and | x ", re.I)
LABEL_MAPPER = "mapper (in a level's label)"
LYRIC_WORD, LYRIC_PAIR = "lyric word", "two-word lyric piece"


def plain_letters(s: str) -> str:
    """Text with its presentation forms read as the letters they show (create_song.plain_letters)."""
    return PRESENTATION_FORMS.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), s)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", plain_letters(s).lower().replace("\u2019", "'"))).strip()


def sung(word: str) -> str:
    """A word as it is sung, the way a quote and a lyric line may write it: lower case, its syllables joined and
    each held letter once ("ve-e-e-el" and "vel" are one word, "Zooorn" and "zorn" another)."""
    return re.sub(r"(.)\1+", r"\1", plain_letters(word).lower().replace("\u2019", "'").replace("-", ""))


def subtitle_names(sub: str) -> list[str]:
    """Featured artists, a remixer and a soundtrack's film named in a song's subtitle."""
    found = []
    for m in FEAT.finditer(sub):
        found += NAME_SPLIT.split(m.group(1))
    for rx in (SOURCE, REMIX):
        found += [m.group(1) for m in rx.finditer(sub)]
    return [x for x in (y.strip(" .-\"'“”") for y in found) if len(x) >= 4]


def label_names(label: str) -> list[str]:
    """Who a level's label names in brackets: merge.py labels a merged level "Expert (A)", "Expert (A +
    generated)", and downloaded maps name a guest mapper the same way; "generated" is the plugin, no one."""
    out = []
    for inner in re.findall(r"\(([^()]*)\)", label or ""):
        out += [x.strip(" .-\"'“”") for x in re.split(r"\+|,|&", inner)]
    return [x for x in out if len(x) >= 4 and x.lower() != "generated"]


def lyric_rows(text: str) -> list[str]:
    """The sung lines of a lyrics file as create_song.py reads them (lrc_rows: every form of time tag, no word
    times, presentation forms as letters), and a line with no time tag that is not a note in brackets."""
    out = []
    for raw in text.splitlines():
        m = LRC_LINE.match(raw.strip())
        if m:
            out.append(plain_letters(LRC_WORD_TAG.sub("", m.group(2))))
        elif raw.strip() and not BRACKET_NOTE.fullmatch(raw):
            out.append(plain_letters(LRC_WORD_TAG.sub("", raw)))
    return out


def library_terms(lib: Path) -> tuple[list[tuple[str, str, bool]], int]:
    """(term, what it is, case-sensitive) for every song in the library, and how many songs."""
    terms: set[tuple[str, str, bool]] = set()
    songs = 0
    for folder in lib.iterdir():
        info_p = next((p for p in (folder / "Info.dat", folder / "info.dat") if p.exists()), None)
        if info_p is None:
            continue
        try:
            info = json.loads(info_p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        songs += 1
        song = info.get("song", {})
        title = info.get("_songName") or song.get("title") or ""
        artist = info.get("_songAuthorName") or song.get("author") or ""
        subtitle = info.get("_songSubName") or song.get("subTitle") or ""
        people = [info.get("_levelAuthorName") or ""]
        labels = []
        for b in info.get("difficultyBeatmaps", []):
            authors = b.get("beatmapAuthors", {})
            people += authors.get("mappers", []) + authors.get("lighters", [])
            labels.append((b.get("customData") or {}).get("difficultyLabel"))
        for s in info.get("_difficultyBeatmapSets", []) or []:
            labels += [(b.get("_customData") or {}).get("_difficultyLabel") for b in s.get("_difficultyBeatmaps", []) or []]
        people += [c.get("_name", "") for c in (info.get("_customData") or {}).get("_contributors", []) or []
                   if isinstance(c, dict)]
        title = re.sub(r"\s*[\(\[].*?[\)\]]", "", title).strip()
        # (the game's own name is not a footprint, though one of its songs is named after it)
        if len(title) >= 4 and title.lower() not in GAME_WORDS:
            # (as the title writes it, capitals and all: a title of everyday words is not those words in a sentence)
            terms.add((title, "title", True))
        for a in re.split(r",|&| feat\.? | ft\.? | x ", artist) + subtitle_names(subtitle):
            # (the game's name is no one's: "Beat Saber Remix" is how song-remixer subtitles its remixes)
            if len(a.strip()) >= 4 and a.strip().lower() not in GAME_WORDS:
                terms.add((a.strip(), "artist", True))
        for m in people:
            for x in re.split(r",|&", m or ""):
                x = x.strip()
                if len(x) >= 4 and "beat-saber-mapper" not in x and x.lower() not in GAME_WORDS:
                    terms.add((x, "mapper", True))
        # (a mapper a level's label names: a merged song's other maps, a guest mapper; until 1.9.1 not looked for)
        for x in {x for lab in labels if isinstance(lab, str) for x in label_names(lab)}:
            if "beat-saber-mapper" not in x and x.lower() not in GAME_WORDS and (x, "mapper", True) not in terms:
                terms.add((x, LABEL_MAPPER, True))
        lrc = folder / ".bsmapper" / "lyrics.lrc"
        if lrc.exists():
            for line in lyric_rows(lrc.read_text(encoding="utf-8-sig", errors="replace")):
                words = norm(line).split()
                if len(words) >= 4:
                    terms.add((" ".join(words), "lyrics", False))
                for k in range(len(words) - FRAGMENT_WORDS + 1):
                    terms.add((" ".join(words[k:k + FRAGMENT_WORDS]), "quoted lyrics", False))
                # (its words and pairs of words as sung, for a quote of one sung word or of two words)
                said = [sung(w) for w in SUNG_WORD.findall(line)]
                terms.update((w, LYRIC_WORD, False) for w in said if len(w) >= SUNG_MIN)
                terms.update((f"{a} {b}", LYRIC_PAIR, False) for a, b in zip(said, said[1:]))
    return sorted(terms), songs


def quotes(text: str, python: bool, kind: str = "") -> list[str]:
    """The quoted text of a file: its examples and test data. In Python, the strings the parser reads, but
    not a docstring, which is the code's own prose (a quote inside one counts, as one in a comment does): a
    pattern pairing up quote marks would take a docstring's three marks, or the end of one string and the
    start of the next, for one long "quote" of prose or code. In JSON, its strings as the parser reads them
    (escapes and all); in YAML, its values, in quote marks or not (until 1.9.1 a YAML file's test data
    counted only in double quotes). Elsewhere, what stands in quote marks (a quote may run over a line break
    inside a paragraph); a "quote" with code in it is two strings paired up wrongly (a lyric line's time tags
    are no code)."""
    if python:
        parsed = py_parse(text)
        if parsed is not None:
            strings, comments = parsed
            out = []
            for _, value, doc in strings:
                if doc:
                    out += quotes(" ".join(value.split()), False)
                else:
                    out.append(value)
            # (comments on lines one after the other are one text: a quote may run on into the next one)
            block, last = [], -2
            for line, comment in comments:
                if line != last + 1 and block:
                    out += quotes(" ".join(block), False)
                    block = []
                block.append(comment.lstrip("#").strip())
                last = line
            if block:
                out += quotes(" ".join(block), False)
            return out
        text = text.replace('"' * 3, " ")       # (a file the parser cannot read: no docstring's marks)
    out = []
    if kind == ".json":
        got = [s for _, s in json_strings(text)]
        if got:
            return got
    if kind in (".yaml", ".yml"):
        out += yaml_values(text)
    # (a line break inside a paragraph is a space: a quote may run over one, indented or not)
    joined = re.sub(r"[ \t]*\r?\n[ \t]*(?=\S)", " ", text)
    for rx in (QUOTED, QUOTED_MORE):
        for q in rx.finditer(joined):
            raw = next(g for g in q.groups() if g is not None)
            if not CODE_CHARS & set(LRC_TAGS.sub(" ", raw)):
                out.append(raw)
    return out


def yaml_values(text: str) -> list[str]:
    """A YAML file's values, quoted or not (an eval's prompt and fixture are test data): each key's value, each
    list item, and a block (| or >) as one text."""
    out, block, indent = [], None, 0
    for ln in text.splitlines():
        lead = len(ln) - len(ln.lstrip())
        if block is not None:
            if not ln.strip() or lead > indent:
                block.append(ln.strip())
                continue
            out.append(" ".join(x for x in block if x))
            block = None
        m = YAML_KEY.match(ln)
        val = ln[m.end():] if m else re.sub(r"^\s*-\s+", "", ln)
        val = val.strip()
        if re.fullmatch(r"[|>][+-]?\d*", val):
            block, indent = [], lead
        elif val and not val.startswith("#"):
            out.append(val.strip("\"'"))
    if block:
        out.append(" ".join(x for x in block if x))
    return out


def json_strings(text: str) -> list[tuple[int, str]]:
    """A JSON file's strings (keys and values) as the parser reads them, escapes and all ("\\u00e9" is an
    "e" with its accent), with the line each is on."""
    out, line, pos = [], 1, 0
    for m in JSON_STRING.finditer(text):
        try:
            s = json.loads(m.group(0))
        except ValueError:
            continue
        line += text.count("\n", pos, m.start())
        pos = m.start()
        out.append((line, s))
    return out


@functools.lru_cache(maxsize=1024)
def py_parse(text: str) -> tuple[list[tuple[int, str, bool]], list[tuple[int, str]]] | None:
    """A Python file as its parser reads it: its strings as (line, text, a docstring?), with the line each starts
    on (strings written one after the other, over several lines, are one), and its comments as (line, text);
    None when the parser cannot read it. (Kept for the file's other readers: each file is parsed once.)"""
    try:
        tree = ast.parse(text)
        comments = [(t.start[0], t.string) for t in tokenize.generate_tokens(io.StringIO(text).readline)
                    if t.type == tokenize.COMMENT]
    except (SyntaxError, ValueError, tokenize.TokenError):
        return None
    docs = {id(d) for d in docstrings(tree)}
    return [(n.lineno, n.value, id(n) in docs) for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)], comments


def docstrings(tree: ast.AST) -> list[ast.Constant]:
    """A parsed Python file's docstrings: the first statement of the module, a class or a function, when it
    is a string."""
    out = []
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body \
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            out.append(body[0].value)
    return out


def unquoted(text: str) -> str:
    """Text with what stands in quote marks of every kind taken out (until 1.9.1 only double quotes): a word
    only a quote uses is not the repository's own."""
    return QUOTED_MORE.sub(" ", QUOTED.sub(" ", text))


def own_words(files: list[tuple[Path, str]]) -> set[str]:
    """The words the repository uses in its own prose, in OWN_FILES files or more: a Python file's docstrings
    and comments, another file's text outside quote marks (a YAML file's values are test data, no prose). A
    piece of a lyric line made of these and everyday words is the plugins' own speech ("the end of", "it feels
    like"), not a quote; a word only a quote uses (a song's) is not one of them."""
    count = Counter()
    for f, text in files:
        parts = [text]
        kind = Path(f).suffix.lower()
        if kind == ".py" and (parsed := py_parse(text)) is not None:
            parts = [c for _, c in parsed[1]] + [" ".join(v.split()) for _, v, doc in parsed[0] if doc]
        elif kind in (".yaml", ".yml"):
            parts = [ln[:m.end()] if (m := YAML_KEY.match(ln)) else "" for ln in text.splitlines()]
        count.update({w for p in parts for w in norm(unquoted(p)).split()})
    return {w for w, n in count.items() if n >= OWN_FILES}


@functools.lru_cache(maxsize=8)
def everyday_of(own: frozenset) -> tuple[frozenset, frozenset]:
    """The words a quote may hold and still be no one's (everyday ones, sung fillers, the repository's own),
    as written and as sung (sung())."""
    words = frozenset(EVERYDAY | FILLER | own)
    return words, frozenset(sung(w) for w in words)


FILLER_SUNG = frozenset(sung(x) for x in FILLER)


def ordinary(word: str, own: frozenset) -> bool:
    """Is a word of a quote everyday, a sung filler or the repository's own, also as it is sung ("no-o-o-o"
    is "no"; "oh-ooh" and "na-na-na" are fillers syllable by syllable)?"""
    words, said = everyday_of(own)
    w = plain_letters(word).lower().replace("\u2019", "'")
    if w.replace("-", "") in words or sung(w) in said:
        return True
    return all(sung(p) in FILLER_SUNG for p in w.split("-"))


@functools.lru_cache(maxsize=None)
def term_rx(term: str, case: bool) -> tuple[re.Pattern, frozenset]:
    """A term's pattern, and the word pieces a text must hold for it to be there. A title, artist or mapper
    as written, capitals and all, each space in it also a line break (GAP); a line of lyrics in any case, its
    words apart by anything that is no part of a word (as norm() takes them; a line break and a comment's mark
    too). At its ends no letter or digit next to it: a word boundary would miss a title that ends in "!", and
    norm()'s words would miss a line of lyrics in single quotes or with an "'s" after it; a name may stand in
    an identifier ("test_Vexil", until 1.9.1 not: "_" is part of a word). A line of lyrics' pattern is for the
    text in lower case, and what stands before it is for lyrics_in() to look at: a pattern that starts with
    its first word is found fast."""
    if case:
        return (re.compile(r"(?<![^\W_])" + GAP.join(map(re.escape, term.split())) + r"(?![^\W_])"),
                frozenset(re.findall(r"[^\W_]+", term)))
    words = [re.escape(w).replace("'", "['\u2019]") for w in term.split()]
    return (re.compile(r"[^\w'\u2019]+".join(words) + r"(?!\w)"),
            frozenset(re.findall(r"[^\W_]+", term.lower())))


def lyrics_in(rx: re.Pattern, low: str):
    """A line of lyrics' matches (term_rx) in a text in lower case, where no letter, digit or "_" stands just
    before it (as "(?<!\\w)" would say, which would make the pattern slow: it could not start with a word)."""
    pos = 0
    while (m := rx.search(low, pos)) is not None:
        before = low[m.start() - 1] if m.start() else " "
        if before.isalnum() or before == "_":
            pos = m.start() + 1
            continue
        yield m
        pos = max(m.end(), m.start() + 1)


@functools.lru_cache(maxsize=None)
def loose_rx(term: str) -> tuple[re.Pattern, frozenset, str]:
    """A name in any case, as a sentence, an identifier or a file name writes it ("Vexil Quarn", "VEXIL
    QUARN", "vexil_quarn", "Vexil-Quarn.json", "VexilQuarn"): its words apart by anything that is no letter or
    digit (one line break too, as GAP), or by nothing; what ends the name ("!") still ends it. The pattern, the
    words a text must hold (or the name's words run together, the last item)."""
    words = re.findall(r"[^\W_]+", term.lower())
    tail = re.search(r"[^\w\s]*$", term).group(0)
    rx = re.compile(r"(?<![^\W_])" + LOOSE_GAP.join(map(re.escape, words)) + re.escape(tail) + r"(?![^\W_])", re.I)
    return rx, frozenset(words), "".join(words)


@functools.lru_cache(maxsize=None)
def in_any_case(term: str, what: str, own: frozenset) -> bool:
    """Is a name looked for in any case and as an identifier writes it (loose_rx), not only as written? An
    artist's or a mapper's with a word that is neither everyday nor the repository's own, and a title's of two
    words or more with such a word (a title of one word in lower case is most often that word in a sentence).
    Until 1.9.1 every name only as written."""
    words = re.findall(r"[^\W_]+", term.lower())
    rare = any(w not in EVERYDAY and w not in own for w in words)
    return rare and (what != "title" or len(words) >= 2)


@functools.lru_cache(maxsize=8)
def name_index(whole: tuple[tuple[str, str, bool], ...], own: frozenset) -> dict[str, list[tuple]]:
    """The titles, names and lines of lyrics to look for, filed under a word each one holds (a text without that
    word cannot hold it), in lower case: (its place in `whole`, pattern, the words a text must hold, the words run
    together for a name looked for in any case (loose_rx) or None, as written?, term, what)."""
    index: dict[str, list[tuple]] = {}
    for k, (term, what, case) in enumerate(whole):
        if case and in_any_case(term, what, own):
            rx, pieces, run = loose_rx(term)
            entry, keys = (k, rx, pieces, run, False, term, what), {run, max(pieces, key=len, default="")}
        else:
            rx, pieces = term_rx(term, case)
            entry, keys = (k, rx, pieces, None, case, term, what), {max(pieces, key=len, default="").lower()}
        for key in keys - {""}:
            index.setdefault(key, []).append(entry)
    return index


def names_in(text: str, whole: list[tuple[str, str, bool]], own: frozenset, strings=()) -> list[tuple[int, str, str, str]]:
    """Where a title, name or line of lyrics is in a text: (line, term, what, how) for each, also one broken over
    two lines (term_rx, loose_rx) and, with a Python or JSON file's strings as its parser reads them (`strings`:
    [(line, text)]), one only those hold (strings one after the other, escapes)."""
    found = []
    every = text + "\n" + "\n".join(s for _, s in strings)
    have = set(re.findall(r"[^\W_]+", every))
    have_low = {w.lower() for w in have}
    index = name_index(tuple(whole), own)
    maybe = {e[0]: e for w in have_low for e in index.get(w, ())}
    low = None
    for _, rx, pieces, run_together, case, term, what in (maybe[k] for k in sorted(maybe)):
        lyric = run_together is None and not case
        if not (pieces <= have_low or run_together in have_low if run_together is not None else
                pieces <= (have_low if lyric else have)):
            continue
        if lyric:           # (a text in lower case keeps its line breaks: the line counts the same)
            low = text.lower() if low is None else low
            where, matches = low, list(lyrics_in(rx, low))
        else:
            where, matches = text, list(rx.finditer(text))
        hits = [(where.count("\n", 0, m.start()) + 1, " (over a line break)" if "\n" in m.group(0) else "")
                for m in matches]
        if not hits:
            hits = [(i, " (in a string as its parser reads it)") for i, s in strings
                    if (next(lyrics_in(rx, s.lower()), None) if lyric else rx.search(s)) is not None]
        found += [(i, term, what, how) for i, how in hits]
    return found


def python_strings(text: str) -> list[tuple[int, str]]:
    """A Python file's strings as the parser reads them, with the line each starts on (strings written one
    after the other, over several lines, are one)."""
    parsed = py_parse(text)
    return [] if parsed is None else [(line, value) for line, value, _ in parsed[0]]


def find_in(text: str, where: Path, whole: list[tuple[str, str, bool]], frags: set[str],
            own: set[str] = frozenset(), pairs: set[str] = frozenset(), sung_words: set[str] = frozenset()) -> list[str]:
    """What of the library a file holds: a title, name or line of lyrics anywhere in it (names_in), also one
    broken over two lines of a docstring, a comment or a paragraph or, in Python, written as strings one after
    the other, and in a Python or JSON file's strings with escapes (until 1.9.1 not: the words were looked for
    as the file writes them); a piece of a lyric line in a quote (quotes()), unless its words are all everyday
    ones or the repository's own (own_words): three words in a row of it (frags), the two words of a quote that
    holds no more (pairs), or the one word of a quote written as sung (sung_words: "ab-cd-ef", "abcdeee",
    joined and each held letter once; until 1.9.1 a quote of two words or of one sung word was never a
    footprint), a sung filler ("oh-ooh") no one's."""
    found = []
    own = own if isinstance(own, frozenset) else frozenset(own)
    kind = Path(where).suffix.lower()
    python = kind == ".py"
    strings = python_strings(text) if python else json_strings(text) if kind == ".json" else []
    for i, term, what, how in names_in(text, whole, own, strings):
        found.append(f"{where}:{i}: {what} from the library{how}: {term!r}")
    for raw in quotes(text, python, kind):
        words = norm(raw).split()
        for k in range(len(words) - FRAGMENT_WORDS + 1):
            g = " ".join(words[k:k + FRAGMENT_WORDS])
            if g in frags and any(w not in EVERYDAY and w not in own for w in g.split()):
                found.append(f"{where}: quoted lyrics from the library: {g!r} (in \"{' '.join(words)[:60]}\")")
        said = SUNG_WORD.findall(raw)
        if len(said) == 2 and f"{sung(said[0])} {sung(said[1])}" in pairs and not all(ordinary(w, own) for w in said):
            found.append(f"{where}: quoted lyrics from the library (a quote of two words): {raw.strip()!r}")
        if len(said) == 1 and SUNG_LOOKING.search(said[0]) and len(sung(said[0])) >= SUNG_MIN \
                and sung(said[0]) in sung_words and not ordinary(said[0], own):
            found.append(f"{where}: a word of the library's lyrics, quoted as sung: {raw.strip()!r}")
    return found


def names_in_paths(paths: list[Path], whole: list[tuple[str, str, bool]], own: frozenset = frozenset()) -> list[str]:
    """A title, name or line of lyrics in the names of the repository's files and folders (until 1.9.1 never
    looked at), their "_", "-", "." and "/" read as spaces: a folder once, a file or folder below it only for
    what its own name adds."""
    found, seen = [], {}
    for p in sorted({Path(*q.parts[:k]) for q in paths for k in range(1, len(q.parts) + 1)}, key=lambda p: len(p.parts)):
        got = {(term, what) for _, term, what, _ in names_in(re.sub(r"[\\/_.\-]+", " ", p.as_posix()), whole, own)}
        seen[p] = got | seen.get(p.parent, set())
        found += [f"{p.as_posix()}: {what} from the library in a file or folder name: {term!r}"
                  for term, what in sorted(got - seen.get(p.parent, set()))]
    return found


LIGHTS_REF = ROOT / "skills" / "beat-saber-difficulties" / "references" / "environment-lights.json"


def without_game_names(text: str) -> str:
    """references/environment-lights.json with the game's own names in it blanked: its environments',
    their lights' and their light groups' names, as the game's editor gives them. The rest of the file
    (its note) is still searched, line for line."""
    try:
        envs = json.loads(text)["environments"]
    except (ValueError, KeyError, TypeError):
        return text
    names = set()
    for v in envs.values():
        names.add(str(v.get("name", "")))
        names |= {str(b[2]) for b in v.get("basic", []) if isinstance(b, list) and len(b) > 2}
        names |= {str(g.get("name", "")) for g in v.get("groups", []) if isinstance(g, dict)}
    for n in sorted((n for n in names if n), key=len, reverse=True):
        for q in {json.dumps(n), json.dumps(n, ensure_ascii=False)}:
            text = text.replace(q, '""')
    return text


def decode(raw: bytes) -> str | None:
    """A text file's text: by its byte-order mark (UTF-8, UTF-16, UTF-32), else UTF-16 without one (a NUL
    every other byte), else UTF-8, else Windows-1252 (what Windows PowerShell 5.1's Set-Content writes); None
    when it is none of these (until 1.9.1 a file that was not UTF-8 was skipped without a word)."""
    for bom, enc in ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"), (codecs.BOM_UTF8, "utf-8-sig"),
                     (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16")):
        if raw.startswith(bom):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                return None
    if b"\0" in raw:
        for enc, zeros in (("utf-16-le", raw[1::2]), ("utf-16-be", raw[0::2])):
            if len(raw) % 2 == 0 and zeros.count(0) >= 0.3 * len(zeros):
                try:
                    return raw.decode(enc)
                except UnicodeDecodeError:
                    pass
        return None
    for enc in ("utf-8", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return None


def repo_files() -> tuple[list[Path], bool]:
    """The repository's files git would push (tracked ones, and new ones .gitignore does not keep local), but
    the vendored library and caches, and whether git said which (when it cannot, no git or no checkout, every
    file is). Until 1.9.1 every file: the local outputs .gitignore keeps (levels.csv, .bsmapper/, *.local.*)
    made the check fail though they are never pushed."""
    files, by_git = None, False
    try:
        top = subprocess.run(["git", "-C", str(MARKET), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
        if top.returncode == 0 and Path(top.stdout.strip()).resolve() == MARKET.resolve():
            ls = subprocess.run(["git", "-C", str(MARKET), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                                capture_output=True)
            if ls.returncode == 0:
                files = sorted({MARKET / p for p in ls.stdout.decode("utf-8", "replace").split("\0") if p})
                by_git = True
    except OSError:
        pass
    if files is None:
        files = sorted(MARKET.rglob("*"))
    return [f for f in files if f.is_file() and not SKIP_DIRS & set(f.relative_to(MARKET).parts)], by_git


def text_files(skipped: list | None = None, files: list[Path] | None = None):
    """Every text file of the repository (repo_files()), read by decode(); a file that cannot be read, and a
    binary one with a name that does not say so, go into `skipped` as (file, why)."""
    for f in repo_files()[0] if files is None else files:
        if f.suffix.lower() in BINARY:
            continue
        try:
            raw = f.read_bytes()
        except OSError as e:
            if skipped is not None:
                skipped.append((f, f"cannot be read ({e.strerror})"))
            continue
        text = decode(raw)
        if text is None:
            if skipped is not None:
                skipped.append((f, "binary (not searched)" if b"\0" in raw else
                                "not text the check can read (not UTF-8, UTF-16 or Windows-1252): save it as UTF-8"))
            continue
        yield f, text


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args[:1] in (["-h"], ["--help"]) else 2
    lib = Path(args[0])
    if not lib.is_dir():
        print(f"{lib} is not a folder: give the game's CustomLevels folder")
        return 2
    terms, songs = library_terms(lib)
    if not songs:
        print(f"no songs in {lib} (no Info.dat in its folders): give the game's CustomLevels folder")
        return 2
    envs = set()
    envp = ROOT / "skills" / "beat-saber-difficulties" / "references" / "environment-colors.json"
    if envp.exists():
        for k, v in json.loads(envp.read_text(encoding="utf-8"))["environments"].items():
            envs |= {k.removesuffix("Environment").lower(), str(v.get("name", "")).lower()}
    envs |= {" ".join(sung(w) for w in e.split()) for e in envs}
    terms = [t for t in terms if t[0].lower() not in envs]       # (the game's own environments: band names)
    paths, by_git = repo_files()
    skipped: list = []
    files = list(text_files(skipped, paths))
    own = frozenset(own_words(files))
    # (a label's "(official)" or "(unknown)" names no one: a word of the plugin's own; a mapper Info.dat names
    # is looked for as one already)
    mappers = {t[0] for t in terms if t[1] == "mapper"}
    terms = [t for t in terms if t[1] != LABEL_MAPPER or not (t[0] in mappers or all(w in EVERYDAY or w in own
                                                                                   for w in norm(t[0]).split()))]
    whole = [t for t in terms if t[1] not in ("quoted lyrics", LYRIC_WORD, LYRIC_PAIR)]
    frags = {t[0] for t in terms if t[1] == "quoted lyrics"}
    pairs = {t[0] for t in terms if t[1] == LYRIC_PAIR}
    said = {t[0] for t in terms if t[1] == LYRIC_WORD}
    found = names_in_paths([p.relative_to(MARKET) for p in paths], whole, own)
    for f, text in files:
        if f.resolve() == LIGHTS_REF.resolve():
            text = without_game_names(text)                  # (the game's own names: no one's)
        found += find_in(text, f.relative_to(MARKET), whole, frags, own, pairs, said)
    print(f"{len(whole)} titles, artists, mappers and lyric lines, {len(frags)} lyric fragments, {len(pairs)} two-word "
          f"pieces and {len(said)} words of lyrics from {songs} songs in {lib}")
    if not by_git:
        print("(not a git checkout: every file searched, local outputs .gitignore would keep too)")
    for x in dict.fromkeys(found):
        print(x)
    unread = [(f, why) for f, why in skipped if not why.startswith("binary")]
    for f, why in skipped:
        print(f"{f.relative_to(MARKET)}: {why}")
    print("no footprint of the library" if not found and not unread else
          f"{len(dict.fromkeys(found))} footprints" + (f", {len(unread)} files not read" if unread else ""))
    return 1 if found or unread else 0


if __name__ == "__main__":
    sys.exit(main())
