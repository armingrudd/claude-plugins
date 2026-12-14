"""Check that the repository holds no footprint of the user's own song library before it is pushed:
no song title, artist (featured artists and a soundtrack's film included), mapper, lighter or line
of lyrics from the songs in their CustomLevels folder, and no piece of a lyric line (three words in a
row) quoted as an example or used as test data. A quote is what stands in quote marks; in Python, every
string but a docstring (the code's own prose: a quote inside one still counts). The game's own name is
no one's: a subtitle "Beat Saber Remix" (how song-remixer names its remixes) names no remixer. A piece
of a line made only of everyday words and words the repository uses in its own prose ("the end of", "it
feels like") is the plugins' own speech, not a quote.

    python tools/footprint_check.py "<Beat Saber>/Beat Saber_Data/CustomLevels"

Reads the library at run time (nothing of it is written anywhere) and searches every text file of
the repository (the plugin, the marketplace's README and manifest, the GitHub workflows), except the
vendored three.js and the game's own names: its environments, and their lights and light groups in
references/environment-lights.json (a light group named like a song is the game's, not the library's).
A name or a line of lyrics broken over two lines of a docstring, a comment or a paragraph, or written as
Python strings one after the other, is found too, and so is a quote that runs over a line break.
Exit code 1 when anything is found, with the file, line and what matched; 2 when the folder holds no
songs (a wrong path must not pass).
"""
from __future__ import annotations

import ast
import functools
import io
import json
import re
import sys
import tokenize
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKET = ROOT.parent.parent
SKIP_DIRS = {"vendor", "__pycache__", ".git"}
BINARY = {".png", ".webp", ".jpg", ".jpeg", ".gif", ".ico", ".ogg", ".egg", ".mp3", ".wav", ".flac", ".pyc", ".zip"}
LRC = re.compile(r"^\[\d+:\d+(?:\.\d+)?\]\s*(.*)$")
QUOTED = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
# a space in a name as a file may write it: on one line, or the line break the name is broken over (the break,
# the next line's indentation and the mark a comment or a quoted block starts its lines with)
GAP = r"(?:[ \t]*\r?\n[ \t]*(?:(?:#+|//+|\*+|>+)[ \t]*)?|[ \t]+)"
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
OWN_FILES = 2            # a word the repository's own prose uses in this many files is one of its own words
# names in a subtitle: "(feat. A and B)", "ft. A, B", "(A Remix)", 'From "Film"' (store notes such as
# "Radio Edit" or "Remastered" are not names)
FEAT = re.compile(r"\b(?:feat\.?|ft\.?|featuring|with)\s+([^()\[\]]+)", re.I)
SOURCE = re.compile(r"\bfrom\s+[\"“']?([^\"”'()\[\]]+)", re.I)
REMIX = re.compile(r"([^()\[\],]+?)\s+remix\b", re.I)
NAME_SPLIT = re.compile(r",|&| and | x ", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower().replace("\u2019", "'"))).strip()


def subtitle_names(sub: str) -> list[str]:
    """Featured artists, a remixer and a soundtrack's film named in a song's subtitle."""
    found = []
    for m in FEAT.finditer(sub):
        found += NAME_SPLIT.split(m.group(1))
    for rx in (SOURCE, REMIX):
        found += [m.group(1) for m in rx.finditer(sub)]
    return [x for x in (y.strip(" .-\"'“”") for y in found) if len(x) >= 4]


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
        for b in info.get("difficultyBeatmaps", []):
            authors = b.get("beatmapAuthors", {})
            people += authors.get("mappers", []) + authors.get("lighters", [])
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
        lrc = folder / ".bsmapper" / "lyrics.lrc"
        if lrc.exists():
            for raw in lrc.read_text(encoding="utf-8-sig").splitlines():
                m = LRC.match(raw.strip())
                words = norm(m.group(1)).split() if m else []
                if len(words) >= 4:
                    terms.add((" ".join(words), "lyrics", False))
                for k in range(len(words) - FRAGMENT_WORDS + 1):
                    terms.add((" ".join(words[k:k + FRAGMENT_WORDS]), "quoted lyrics", False))
    return sorted(terms), songs


def quotes(text: str, python: bool) -> list[str]:
    """The quoted text of a file: its examples and test data. In Python, the strings the parser reads, but
    not a docstring, which is the code's own prose (a quote inside one counts, as one in a comment does): a
    pattern pairing up quote marks would take a docstring's three marks, or the end of one string and the
    start of the next, for one long "quote" of prose or code. Elsewhere, what stands in quote marks (a quote
    may run over a line break inside a paragraph); a "quote" with code in it is two strings paired up wrongly."""
    if python:
        try:
            tree = ast.parse(text)
            comments = [t for t in tokenize.generate_tokens(io.StringIO(text).readline)
                        if t.type == tokenize.COMMENT]
        except (SyntaxError, ValueError, tokenize.TokenError):
            tree = None
        if tree is not None:
            docs = {id(d) for d in docstrings(tree)}
            out = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if id(node) in docs:
                        out += quotes(" ".join(node.value.split()), False)
                    else:
                        out.append(node.value)
            # (comments on lines one after the other are one text: a quote may run on into the next one)
            block, last = [], -2
            for t in comments:
                if t.start[0] != last + 1 and block:
                    out += quotes(" ".join(block), False)
                    block = []
                block.append(t.string.lstrip("#").strip())
                last = t.start[0]
            if block:
                out += quotes(" ".join(block), False)
            return out
        text = text.replace('"' * 3, " ")       # (a file the parser cannot read: no docstring's marks)
    out = []
    # (a line break inside a paragraph is a space: a quote may run over one, indented or not)
    for q in QUOTED.finditer(re.sub(r"[ \t]*\r?\n[ \t]*(?=\S)", " ", text)):
        raw = q.group(1) or q.group(2)
        if not CODE_CHARS & set(raw):
            out.append(raw)
    return out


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


def own_words(files: list[tuple[Path, str]]) -> set[str]:
    """The words the repository uses in its own prose, in OWN_FILES files or more: a Python file's docstrings
    and comments, another file's text outside quote marks. A piece of a lyric line made of these and everyday
    words is the plugins' own speech ("the end of", "it feels like"), not a quote; a word only a quote uses
    (a song's) is not one of them."""
    count = Counter()
    for f, text in files:
        parts = [text]
        if Path(f).suffix.lower() == ".py":
            try:
                tree = ast.parse(text)
                parts = [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
                         if t.type == tokenize.COMMENT] + [" ".join(d.value.split()) for d in docstrings(tree)]
            except (SyntaxError, ValueError, tokenize.TokenError):
                pass
        count.update({w for p in parts for w in norm(QUOTED.sub(" ", p)).split()})
    return {w for w, n in count.items() if n >= OWN_FILES}


@functools.lru_cache(maxsize=None)
def term_rx(term: str, case: bool) -> tuple[re.Pattern, frozenset]:
    """A term's pattern, and the word pieces a text must hold for it to be there. A title, artist or mapper
    as written, capitals and all, each space in it also a line break (GAP); a line of lyrics in any case, its
    words apart by anything that is no part of a word (as norm() takes them; a line break and a comment's mark
    too). At its ends no letter or digit next to it: a word boundary would miss a title that ends in "!", and
    norm()'s words would miss a line of lyrics in single quotes or with an "'s" after it."""
    if case:
        return (re.compile(r"(?<!\w)" + GAP.join(map(re.escape, term.split())) + r"(?!\w)"),
                frozenset(re.findall(r"\w+", term)))
    words = [re.escape(w).replace("'", "['\u2019]") for w in term.split()]
    return (re.compile(r"(?<!\w)" + r"[^\w'\u2019]+".join(words) + r"(?!\w)", re.I),
            frozenset(re.findall(r"\w+", term.lower())))


def python_strings(text: str) -> list[tuple[int, str]]:
    """A Python file's strings as the parser reads them, with the line each starts on (strings written one
    after the other, over several lines, are one)."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    return [(n.lineno, n.value) for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def find_in(text: str, where: Path, whole: list[tuple[str, str, bool]], frags: set[str],
            own: set[str] = frozenset()) -> list[str]:
    """What of the library a file holds: a title, name or line of lyrics anywhere in it, also one broken
    over two lines of a docstring, a comment or a paragraph (term_rx) or, in Python, written as strings one
    after the other; a piece of a lyric line in a quote (quotes()), unless its words are all everyday ones or
    the repository's own (own_words)."""
    found = []
    python = Path(where).suffix.lower() == ".py"
    have = set(re.findall(r"\w+", text))
    have_low = {w.lower() for w in have}
    strings = None
    for term, what, case in whole:
        rx, pieces = term_rx(term, case)
        if not pieces or not pieces <= (have if case else have_low):
            continue
        hits = [(text.count("\n", 0, m.start()) + 1, "\n" in m.group(0)) for m in rx.finditer(text)]
        if not hits and python:
            strings = python_strings(text) if strings is None else strings
            hits = [(i, True) for i, s in strings if rx.search(s)]
        for i, over in hits:
            found.append(f"{where}:{i}: {what} from the library{' (over a line break)' if over else ''}: {term!r}")
    for raw in quotes(text, python):
        words = norm(raw).split()
        for k in range(len(words) - FRAGMENT_WORDS + 1):
            g = " ".join(words[k:k + FRAGMENT_WORDS])
            if g in frags and any(w not in EVERYDAY and w not in own for w in g.split()):
                found.append(f"{where}: quoted lyrics from the library: {g!r} (in \"{' '.join(words)[:60]}\")")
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


def text_files():
    """Every text file of the repository, but the vendored library and caches."""
    for f in sorted(MARKET.rglob("*")):
        if not f.is_file() or SKIP_DIRS & set(f.relative_to(MARKET).parts) or f.suffix.lower() in BINARY:
            continue
        try:
            raw = f.read_bytes()
            if b"\0" in raw:
                continue
            yield f, raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue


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
    terms = [t for t in terms if t[0].lower() not in envs]       # (the game's own environments: band names)
    whole = [t for t in terms if t[1] != "quoted lyrics"]
    frags = {t[0] for t in terms if t[1] == "quoted lyrics"}
    found = []
    files = list(text_files())
    own = own_words(files)
    for f, text in files:
        if f.resolve() == LIGHTS_REF.resolve():
            text = without_game_names(text)                  # (the game's own names: no one's)
        found += find_in(text, f.relative_to(MARKET), whole, frags, own)
    print(f"{len(whole)} titles, artists, mappers and lyric lines, {len(frags)} lyric fragments from {songs} songs in {lib}")
    for x in dict.fromkeys(found):
        print(x)
    print("no footprint of the library" if not found else f"{len(found)} footprints")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
