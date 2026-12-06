"""Check that the repository holds no footprint of the user's own songs before it is pushed: no title,
artist, album, composer or lyricist from the tags of the songs in the folders given, no line of their
lyrics (the .lrc files there), no piece of a lyric line (three words in a row) quoted as an example or
used as test data, and none of the extra terms given.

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
import json
import re
import sys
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
CODE_CHARS = set("=[]{}#<>|\\")
# a fragment of only these words is everyday speech ("in front of", "tell me what"), not a quote
EVERYDAY = set("""the a an and or but if of in on at to for from with by as is are was were be been being am i
you he she it we they me him her us them my your his its our their this that these those there here what who when
where why how not no yes so do does did done have has had will would can could should just all one more most some
any up down out over back now then than too very only own same also again ever never front way time tell say said
get got go going come make know see look want like let oh ooh yeah la na hey whoa uh ah
bar bars beat beats note notes song songs line lines""".split())       # (and the plugins' own music words)
# words that name no song: the tags of remixes this plugin made, and store and release words
OWN = {"beat saber remix", "beat saber", "remix", "electronic", "single", "singles", "various artists", "unknown",
       "unknown artist", "track", "pop", "rock", "dance"}
FEAT = re.compile(r"\b(?:feat\.?|ft\.?|featuring|with)\s+([^()\[\]]+)", re.I)
NAME_SPLIT = re.compile(r",|&|;|/| and | x | feat\.? | ft\.? ", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower())).strip()


def names(s: str) -> list[str]:
    out = [x.strip(" .-\"'“”") for x in NAME_SPLIT.split(s or "")]
    for m in FEAT.finditer(s or ""):
        out += [x.strip(" .-\"'“”") for x in NAME_SPLIT.split(m.group(1))]
    return out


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
                    if len(v) >= 4 and v.lower() not in OWN and (key == "title" or len(v.split()) > 1):
                        terms.add((v, key, True))
                        got = True
                    for n in names(" ".join(m.group(1) for m in FEAT.finditer(t.get(key) or ""))):
                        if len(n) >= 4:
                            terms.add((n, "artist", True))
                for key in ("artist", "album_artist", "composer", "lyricist"):
                    for n in names(t.get(key) or ""):
                        if len(n) >= 4 and n.lower() not in OWN:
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
    found = []
    for f, text in text_files():
        where = f.relative_to(MARKET)
        for i, line in enumerate(text.splitlines(), 1):
            low = " " + norm(line) + " "
            for term, what, case in whole:
                hit = (re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", line) if case
                       else (" " + norm(term) + " ") in low)
                if hit:
                    found.append(f"{where}:{i}: {what} from the songs: {term!r}")
        for q in QUOTED.finditer(text.replace("\n  ", " ").replace("\n", " \n")):
            raw = q.group(1) or q.group(2)
            if CODE_CHARS & set(raw):
                continue
            words = norm(raw).split()
            for k in range(len(words) - FRAGMENT_WORDS + 1):
                g = " ".join(words[k:k + FRAGMENT_WORDS])
                if g in frags and not set(g.split()) <= EVERYDAY:
                    found.append(f"{where}: quoted lyrics from the songs: {g!r} (in \"{' '.join(words)[:60]}\")")
    print(f"{len(whole)} titles, names, lyric lines and terms, {len(frags)} lyric fragments from {songs} tagged songs "
          f"and {lyrics} lyrics files")
    for x in dict.fromkeys(found):
        print(x)
    print("no footprint of the songs" if not found else f"{len(found)} footprints")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
