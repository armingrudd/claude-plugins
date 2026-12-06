"""Check that the repository holds no footprint of the user's own songs before it is pushed: no title,
artist, album, composer or lyricist from the tags of the songs in the folders given (a featured artist,
a remixer and a soundtrack's film a title names included), no line of their lyrics (the .lrc files
there), no piece of a lyric line (three words in a row) quoted as an example or used as test data, and
none of the extra terms given. A quote is what stands in quote marks; in Python, every string but a
docstring (the code's own prose: a quote inside one still counts). A piece of a line made only of
everyday words and words the repository uses in its own prose ("the end of", "it feels like") is the
plugins' own speech, not a quote. The game's name is no one's: a remix titled "(Beat Saber Remix)" names
no remixer.

    python tools/footprint_check.py "<folder>" ["<folder>" ...] [--term "<text>" ...]

The folders: where the user's songs and remixes are (their Downloads, a music folder, the remix
projects), searched with their subfolders: audio files (mp3, flac, ogg, opus, wav) for their tags, .lrc
files for their lines. They are read at run time (nothing of them is written anywhere), and every
text file of the repository is searched (every plugin, the marketplace's README and manifest, the
GitHub workflows). Exit code 1 when anything is found, with the file, line and what matched; 2 when
the folders hold no tagged song and no lyrics (a wrong path must not pass).
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import re
import sys
import tokenize
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKET = ROOT.parent.parent
sys.path.insert(0, str(ROOT / "skills" / "song-remix" / "scripts"))
import tags as T  # noqa: E402  (standard library only: reading tags needs no numpy)

SKIP_DIRS = {"vendor", "__pycache__", ".git", "node_modules", ".venv"}
BINARY = {".png", ".webp", ".jpg", ".jpeg", ".gif", ".ico", ".ogg", ".opus", ".egg", ".mp3", ".wav", ".flac", ".pyc",
          ".zip", ".npy", ".ttf"}
AUDIO = {".mp3", ".flac", ".ogg", ".opus", ".wav"}
LRC = re.compile(r"^\[\d+:\d+(?:\.\d+)?\]\s*(.*)$")
QUOTED = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
FRAGMENT_WORDS = 3       # this many words of a lyric line in a row, inside quotes: a quote from the song
CODE_CHARS = set("=[]{}#<>|\\")   # (a "quote" with these in it is two strings of code paired up wrongly)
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
# words that name no song: the game and its maker (the tags of the remixes this plugin makes), store and release
# words, and the kinds of remix a title names ("(Extended Remix)")
NAMELESS = {"beat saber remix", "beat saber", "beat games", "remix", "electronic", "single", "singles",
            "various artists", "unknown", "unknown artist", "track", "pop", "rock", "dance", "original", "extended",
            "radio", "club", "dub", "instrumental", "acoustic", "live", "official"}
# names in a title: "(feat. A and B)", "ft. A, B" anywhere; "(A Remix)", '(From "Film")' in what the release added
FEAT = re.compile(r"\b(?:feat\.?|ft\.?|featuring|with)\s+([^()\[\]]+)", re.I)
SOURCE = re.compile(r"\bfrom\s+[\"“']?([^\"”'()\[\]]+)", re.I)
REMIX = re.compile(r"([^()\[\],]+?)\s+remix\b", re.I)
NAME_SPLIT = re.compile(r",|&|;|/| and | x | feat\.? | ft\.? ", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower())).strip()


def names(s: str) -> list[str]:
    out = [x.strip(" .-\"'“”") for x in NAME_SPLIT.split(s or "")]
    for m in FEAT.finditer(s or ""):
        out += [x.strip(" .-\"'“”") for x in NAME_SPLIT.split(m.group(1))]
    return out


def title_names(title: str) -> list[tuple[str, str]]:
    """The people and films a title names, as (name, what it is): featured artists anywhere in it, a remixer
    and a soundtrack's film in what the release added to the main title ("Song - A Remix", "Song (A Remix)",
    'Song (From "Film")')."""
    t = title or ""
    main = T.main_title(t)
    added = t[len(main):] if t.startswith(main) else " ".join(re.findall(r"[\(\[]([^\)\]]*)[\)\]]", t))
    out = [(n, "artist") for n in names(" ".join(m.group(1) for m in FEAT.finditer(t)))]
    for rx, what in ((SOURCE, "film"), (REMIX, "remixer")):
        out += [(m.group(1).strip(" .-\"'“”"), what) for m in rx.finditer(added)]
    return [(x, what) for x, what in out if len(x) >= 4 and x.lower() not in NAMELESS]


def lyric_terms(text: str, terms: set) -> None:
    for raw in text.splitlines():
        m = LRC.match(raw.strip())
        words = norm(m.group(1)).split() if m else []
        if len(words) >= 4:
            terms.add((" ".join(words), "lyrics", False))
        for k in range(len(words) - FRAGMENT_WORDS + 1):
            terms.add((" ".join(words[k:k + FRAGMENT_WORDS]), "quoted lyrics", False))


def folder_terms(folders: list[Path]) -> tuple[list[tuple[str, str, bool]], int, int]:
    """(term, what it is, case-sensitive) from every tagged song and lyrics file, and how many of each."""
    terms: set[tuple[str, str, bool]] = set()
    songs = lyrics = 0
    for top in folders:
        for f in top.rglob("*"):
            if not f.is_file() or SKIP_DIRS & set(f.relative_to(top).parts):
                continue
            ext = f.suffix.lower()
            if ext == ".lrc":
                try:
                    lyric_terms(f.read_text(encoding="utf-8-sig", errors="replace"), terms)
                    lyrics += 1
                except OSError:
                    pass
            elif ext in AUDIO:
                try:
                    t = T.read_tags(f)
                except Exception:
                    continue
                got = False
                for key in ("title", "album"):
                    v = T.main_title(t.get(key) or "")
                    v = re.sub(r"\s*[\(\[].*?[\)\]]", "", v).strip()
                    # (an album of one word is mostly an everyday word: "Play", "Loud")
                    if len(v) >= 4 and v.lower() not in NAMELESS and (key == "title" or len(v.split()) > 1):
                        terms.add((v, key, True))
                        got = True
                    for n, what in title_names(t.get(key) or ""):
                        terms.add((n, what, True))
                for key in ("artist", "album_artist", "composer", "lyricist"):
                    for n in names(t.get(key) or ""):
                        if len(n) >= 4 and n.lower() not in NAMELESS:
                            terms.add((n, "artist" if "artist" in key else key, True))
                            got = True
                songs += got
    return sorted(terms), songs, lyrics


def game_environments() -> set[str]:
    """The game's own environment names (some are band names) where a plugin lists them: not footprints."""
    out = set()
    for f in MARKET.rglob("environment-colors.json"):
        try:
            for k, v in json.loads(f.read_text(encoding="utf-8")).get("environments", {}).items():
                out |= {k.removesuffix("Environment").lower(), str(v.get("name", "")).lower()}
        except (OSError, ValueError, AttributeError):
            continue
    return out - {""}


def quotes(text: str, python: bool) -> list[str]:
    """The quoted text of a file: its examples and test data. In Python, the strings the parser reads, but
    not a docstring, which is the code's own prose (a quote inside one counts, as one in a comment does): a
    pattern pairing up quote marks would take a docstring's three marks, or the end of one string and the
    start of the next, for one long "quote" of prose or code. Elsewhere, what stands in quote marks (a quote
    may run over a line break inside a paragraph); a "quote" with code in it is two strings paired up wrongly."""
    if python:
        try:
            tree = ast.parse(text)
            comments = [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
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
            for c in comments:
                out += quotes(c, False)
            return out
        text = text.replace('"' * 3, " ")       # (a file the parser cannot read: no docstring's marks)
    out = []
    for q in QUOTED.finditer(text.replace("\n  ", " ").replace("\n", " \n")):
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


def find_in(text: str, where: Path, whole: list[tuple[str, str, bool]], frags: set[str],
            own: set[str] = frozenset()) -> list[str]:
    """What of the songs a file holds: a title, name, lyric line or term on any of its lines; a piece of a
    lyric line in a quote (quotes()), unless its words are all everyday ones or the repository's own
    (own_words)."""
    found = []
    for i, line in enumerate(text.splitlines(), 1):
        low = " " + norm(line) + " "
        for term, what, case in whole:
            # (no letter or digit next to it: a word boundary misses a title that ends in "!" or ".")
            hit = re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", line) if case \
                else (" " + norm(term) + " ") in low
            if hit:
                found.append(f"{where}:{i}: {what} from the songs: {term!r}")
    for raw in quotes(text, Path(where).suffix.lower() == ".py"):
        words = norm(raw).split()
        for k in range(len(words) - FRAGMENT_WORDS + 1):
            g = " ".join(words[k:k + FRAGMENT_WORDS])
            if g in frags and any(w not in EVERYDAY and w not in own for w in g.split()):
                found.append(f"{where}: quoted lyrics from the songs: {g!r} (in \"{' '.join(words)[:60]}\")")
    return found


def text_files():
    """Every text file of the repository, but vendored libraries and caches."""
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--term", action="append", default=[], help="an extra word or name that must not appear (any case)")
    a = ap.parse_args(argv)
    folders = [Path(p) for p in a.folders]
    for p in folders:
        if not p.is_dir():
            print(f"{p} is not a folder")
            return 2
    terms, songs, lyrics = folder_terms(folders)
    envs = game_environments()
    terms = [t for t in terms if t[0].lower() not in envs]
    terms += [(t.strip(), "term", False) for t in a.term if t.strip()]
    if not songs and not lyrics and not a.term:
        print("no tagged song and no lyrics in " + ", ".join(map(str, folders)) + ": give the folders with the user's songs")
        return 2
    whole = [t for t in terms if t[1] != "quoted lyrics"]
    frags = {t[0] for t in terms if t[1] == "quoted lyrics"}
    files = list(text_files())
    own = own_words(files)
    found = []
    for f, text in files:
        found += find_in(text, f.relative_to(MARKET), whole, frags, own)
    print(f"{len(whole)} titles, names, lyric lines and terms, {len(frags)} lyric fragments from {songs} tagged songs "
          f"and {lyrics} lyrics files")
    for x in dict.fromkeys(found):
        print(x)
    print("no footprint of the songs" if not found else f"{len(found)} footprints")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
