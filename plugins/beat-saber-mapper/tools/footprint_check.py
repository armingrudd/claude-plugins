"""Check that the repository holds no footprint of the user's own song library before it is pushed:
no song title, artist (featured artists and a soundtrack's film included), mapper, lighter or line
of lyrics from the songs in their CustomLevels folder, and no piece of a lyric line (three words in a
row) quoted as an example or used as test data.

    python tools/footprint_check.py "<Beat Saber>/Beat Saber_Data/CustomLevels"

Reads the library at run time (nothing of it is written anywhere) and searches every text file of
the repository (the plugin, the marketplace's README and manifest, the GitHub workflows), except the
vendored three.js and the game's own environment names. Exit code 1 when anything is found, with the
file, line and what matched; 2 when the folder holds no songs (a wrong path must not pass).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKET = ROOT.parent.parent
SKIP_DIRS = {"vendor", "__pycache__", ".git"}
BINARY = {".png", ".webp", ".jpg", ".jpeg", ".gif", ".ico", ".ogg", ".egg", ".mp3", ".wav", ".flac", ".pyc", ".zip"}
LRC = re.compile(r"^\[\d+:\d+(?:\.\d+)?\]\s*(.*)$")
QUOTED = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
FRAGMENT_WORDS = 3       # this many words of a lyric line in a row, inside quotes: a quote from the song
CODE_CHARS = set("=[]{}#<>|\\")   # (a "quote" with these in it is two strings of code paired up wrongly)
GAME_WORDS = {"beat saber", "beat games"}   # the game and its maker: the plugin names them everywhere
# a fragment of only these words is everyday speech ("in front of", "tell me what"), not a quote
EVERYDAY = set("""the a an and or but if of in on at to for from with by as is are was were be been being am i
you he she it we they me him her us them my your his its our their this that these those there here what who when
where why how not no yes so do does did done have has had will would can could should just all one more most some
any up down out over back now then than too very only own same also again ever never front way time tell say said
get got go going come make know see look want like let oh ooh yeah la na hey whoa uh ah""".split())
# names in a subtitle: "(feat. A and B)", "ft. A, B", "(A Remix)", 'From "Film"' (store notes such as
# "Radio Edit" or "Remastered" are not names)
FEAT = re.compile(r"\b(?:feat\.?|ft\.?|featuring|with)\s+([^()\[\]]+)", re.I)
SOURCE = re.compile(r"\bfrom\s+[\"“']?([^\"”'()\[\]]+)", re.I)
REMIX = re.compile(r"([^()\[\],]+?)\s+remix\b", re.I)
NAME_SPLIT = re.compile(r",|&| and | x ", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower())).strip()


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
            if len(a.strip()) >= 4:
                terms.add((a.strip(), "artist", True))
        for m in people:
            for x in re.split(r",|&", m or ""):
                x = x.strip()
                if len(x) >= 4 and "beat-saber-mapper" not in x:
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
    for f, text in text_files():
        where = f.relative_to(MARKET)
        for i, line in enumerate(text.splitlines(), 1):
            low = norm(line)
            for term, what, case in whole:
                hit = re.search(r"\b" + re.escape(term) + r"\b", line) if case else (" " + term + " ") in (" " + low + " ")
                if hit:
                    found.append(f"{where}:{i}: {what} from the library: {term!r}")
        # quotes: examples and test data; a quote may run over a line break inside a paragraph
        for q in QUOTED.finditer(text.replace("\n  ", " ").replace("\n", " \n")):
            raw = q.group(1) or q.group(2)
            if CODE_CHARS & set(raw):
                continue
            words = norm(raw).split()
            for k in range(len(words) - FRAGMENT_WORDS + 1):
                g = " ".join(words[k:k + FRAGMENT_WORDS])
                if g in frags and not set(g.split()) <= EVERYDAY:
                    found.append(f"{where}: quoted lyrics from the library: {g!r} (in \"{' '.join(words)[:60]}\")")
    print(f"{len(whole)} titles, artists, mappers and lyric lines, {len(frags)} lyric fragments from {songs} songs in {lib}")
    for x in dict.fromkeys(found):
        print(x)
    print("no footprint of the library" if not found else f"{len(found)} footprints")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
