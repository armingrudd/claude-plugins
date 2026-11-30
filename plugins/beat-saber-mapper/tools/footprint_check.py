"""Check that the plugin holds no footprint of the user's own song library before it is pushed:
no song title, artist, mapper or line of lyrics from the songs in their CustomLevels folder, and
no piece of a lyric line (three words in a row) quoted as an example or used as test data.

    python tools/footprint_check.py "<Beat Saber>/Beat Saber_Data/CustomLevels"

Reads the library at run time (nothing of it is written anywhere) and searches every text file of
the plugin (and the marketplace's own README and marketplace.json), except the vendored three.js
and the game's own environment names. Exit code 1 when anything is found, with the file, line and
what matched.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKET = ROOT.parent.parent
SKIP_DIRS = {"vendor", "__pycache__", ".git"}
TEXT = {".py", ".md", ".json", ".html", ".js", ".txt", ".yml", ".yaml", ".toml"}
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


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower())).strip()


def library_terms(lib: Path) -> list[tuple[str, str, bool]]:
    """(term, what it is, case-sensitive) for every song in the library."""
    terms: set[tuple[str, str, bool]] = set()
    for folder in lib.iterdir():
        info_p = next((p for p in (folder / "Info.dat", folder / "info.dat") if p.exists()), None)
        if info_p is None:
            continue
        try:
            info = json.loads(info_p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        song = info.get("song", {})
        title = info.get("_songName") or song.get("title") or ""
        artist = info.get("_songAuthorName") or song.get("author") or ""
        mappers = [info.get("_levelAuthorName") or ""]
        for b in info.get("difficultyBeatmaps", []):
            mappers += b.get("beatmapAuthors", {}).get("mappers", [])
        title = re.sub(r"\s*[\(\[].*?[\)\]]", "", title).strip()
        # (the game's own name is not a footprint, though one of its songs is named after it)
        if len(title) >= 4 and title.lower() not in GAME_WORDS:
            # (as the title writes it, capitals and all: a title of everyday words is not those words in a sentence)
            terms.add((title, "title", True))
        for a in re.split(r",|&| feat\.? | ft\.? | x ", artist):
            if len(a.strip()) >= 4:
                terms.add((a.strip(), "artist", True))
        for m in mappers:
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
    return sorted(terms)


def main(argv=None):
    args = argv or sys.argv[1:]
    if len(args) != 1:
        sys.exit(__doc__)
    lib = Path(args[0])
    terms = library_terms(lib)
    envs = set()
    envp = ROOT / "skills" / "beat-saber-difficulties" / "references" / "environment-colors.json"
    if envp.exists():
        for k, v in json.loads(envp.read_text(encoding="utf-8"))["environments"].items():
            envs |= {k.removesuffix("Environment").lower(), str(v.get("name", "")).lower()}
    terms = [t for t in terms if t[0].lower() not in envs]       # (the game's own environments: band names)
    whole = [t for t in terms if t[1] != "quoted lyrics"]
    frags = {t[0] for t in terms if t[1] == "quoted lyrics"}
    found = []
    extra = [p for p in (MARKET / "README.md", MARKET / ".claude-plugin" / "marketplace.json") if p.exists()]
    for f in list(ROOT.rglob("*")) + extra:
        if not f.is_file() or f.suffix.lower() not in TEXT or SKIP_DIRS & set(f.relative_to(MARKET).parts):
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except Exception:
            continue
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
    print(f"{len(whole)} titles, artists, mappers and lyric lines, {len(frags)} lyric fragments from {lib}")
    for x in dict.fromkeys(found):
        print(x)
    print("no footprint of the library" if not found else f"{len(found)} footprints")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
