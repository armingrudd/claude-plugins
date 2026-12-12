"""Which Beat Saber is installed, and the newest file format it reads.

The game keeps its version in BeatSaberVersion.txt in its folder ("1.47.0_38915"; the same text is
in Beat Saber_Data/globalgamemanagers). The folder is found from a path inside it (a song folder in
CustomLevels, or --out pointing there), else in the usual places: Steam's libraries (Windows and
Linux) and the Oculus/Meta library. Nothing is changed.

The formats (the game's own loaders; BSMG wiki):
  v2  every game version. No arcs or chains.
  v3  level files with arcs and chains, Info.dat v2: 1.20.0 and later.
  v4  Info.dat v4 (the song list shows the song's length), AudioData.dat (tempo), the lights in a
      lightshow file of their own: 1.34.5 and later; Info.dat 4.0.1 and level files 4.1.0 from 1.40.0.
      The game reads v2 and v3 level files under a v4 Info.dat too (as before: their own lights, the
      Info.dat's BPM and their own tempo changes).

    python game.py ["<song folder or output folder>"]   -> the game's folder, version and newest format
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

VERSION_FILE = "BeatSaberVersion.txt"
DATA_DIR = "Beat Saber_Data"
STEAM_GAME = Path("steamapps") / "common" / "Beat Saber"
OCULUS_GAME = Path("Software") / "hyperbolic-magnetism-beat-saber"
ASK_EXIT = 3                     # create_song.py's exit code when the agent must ask the user for the format

# (first game version, format, Info.dat version, level file version), newest first
FORMAT_STEPS = [((1, 40, 0), "v4", "4.0.1", "4.1.0"),
                ((1, 34, 5), "v4", "4.0.0", "4.0.0"),
                ((1, 20, 0), "v3", "2.0.0", "3.3.0"),
                ((0, 0, 0), "v2", "2.0.0", "2.0.0")]

FORMATS_EXPLAINED = (
    "v4: the newest (Beat Saber 1.34.5 and later): Info.dat v4, so the song list shows the song's length like "
    "the game's own songs; the tempo in AudioData.dat and the lights in a lightshow file of their own. "
    "Older game versions and some older tools cannot read it. "
    "v3: Beat Saber 1.20 to 1.34 (and every later version): arcs and chains, but the song list shows no length. "
    "v2: the oldest (every game version and every tool): no arcs or chains.")


def parse_version(text: str) -> tuple[int, int, int] | None:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def read_version(game: Path) -> tuple[int, int, int] | None:
    """The installed game's version from its folder, None when it cannot be read."""
    p = game / VERSION_FILE
    try:
        if p.is_file():
            v = parse_version(p.read_text(encoding="utf-8", errors="replace"))
            if v:
                return v
    except OSError:
        pass
    p = game / DATA_DIR / "globalgamemanagers"
    try:
        if p.is_file() and p.stat().st_size < 64 << 20:
            m = re.search(rb"\b(\d{1,2}\.\d{1,2}\.\d{1,2})_\d{3,}\b", p.read_bytes())
            if m:
                return parse_version(m.group(1).decode("ascii"))
    except OSError:
        pass
    return None


def is_game_folder(p: Path) -> bool:
    return (p / VERSION_FILE).is_file() or (p / DATA_DIR).is_dir()


def game_folder_from(path: str | Path | None) -> Path | None:
    """The game folder that holds `path` (a song folder in CustomLevels, say), if any."""
    if not path:
        return None
    p = Path(path).resolve()
    for q in (p, *p.parents):
        if is_game_folder(q):
            return q
    return None


def _registry(key: str, value: str, hive: str = "HKCU") -> str | None:
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(getattr(winreg, "HKEY_CURRENT_USER" if hive == "HKCU" else "HKEY_LOCAL_MACHINE"), key) as k:
            return str(winreg.QueryValueEx(k, value)[0])
    except OSError:
        return None


def _registry_subkeys(key: str) -> list[str]:
    try:
        import winreg
    except ImportError:
        return []
    out = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            i = 0
            while True:
                try:
                    out.append(key + "\\" + winreg.EnumKey(k, i))
                except OSError:
                    break
                i += 1
    except OSError:
        pass
    return out


def steam_roots() -> list[Path]:
    roots = [_registry(r"Software\Valve\Steam", "SteamPath"),
             _registry(r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath", "HKLM"),
             _registry(r"SOFTWARE\Valve\Steam", "InstallPath", "HKLM"),
             os.path.expandvars(r"%ProgramFiles(x86)%\Steam"), os.path.expandvars(r"%ProgramFiles%\Steam"),
             "~/.steam/steam", "~/.local/share/Steam", "~/.var/app/com.valvesoftware.Steam/data/Steam"]
    out = []
    for r in roots:
        if not r or "%" in r:
            continue
        p = Path(r).expanduser()
        if p.is_dir() and p.resolve() not in [q.resolve() for q in out]:
            out.append(p)
    libs = list(out)
    for root in out:                                       # other drives: Steam's library list
        vdf = root / "steamapps" / "libraryfolders.vdf"
        try:
            text = vdf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in re.finditer(r'"path"\s+"([^"]+)"', text):
            p = Path(m.group(1).replace("\\\\", "\\"))
            if p.is_dir() and p.resolve() not in [q.resolve() for q in libs]:
                libs.append(p)
    return libs


def oculus_libraries() -> list[Path]:
    out = []
    for k in _registry_subkeys(r"Software\Oculus VR, LLC\Oculus\Libraries"):
        p = _registry(k, "OriginalPath")
        if p:
            out.append(Path(p))
    out += [Path(os.path.expandvars(r"%ProgramFiles%\Oculus"))]
    return [p for p in out if p.is_dir()]


def find_game(near: str | Path | None = None, given: str | Path | None = None) -> Path | None:
    """The Beat Saber folder: `given` (the user's), the one holding `near`, else the usual places."""
    if given:
        g = Path(given)
        return game_folder_from(g) or (g if g.is_dir() else None)
    g = game_folder_from(near)
    if g:
        return g
    for lib in steam_roots():
        if is_game_folder(lib / STEAM_GAME):
            return lib / STEAM_GAME
    for lib in oculus_libraries():
        if is_game_folder(lib / OCULUS_GAME):
            return lib / OCULUS_GAME
    return None


def newest_format(version: tuple[int, int, int]) -> dict:
    for first, fmt, info, level in FORMAT_STEPS:
        if version >= first:
            return {"format": fmt, "info_version": info, "level_version": level}
    return {"format": "v2", "info_version": "2.0.0", "level_version": "2.0.0"}


def describe(near: str | Path | None = None, given: str | Path | None = None) -> dict:
    """{game, version, format, info_version, level_version} of the installed game; game/version None
    when it is not found."""
    g = find_game(near, given)
    v = read_version(g) if g else None
    out = {"game": str(g) if g else None, "version": ".".join(map(str, v)) if v else None}
    if v:
        out.update(newest_format(v))
    return out


def choose_format(asked: str | None, near: str | Path | None = None, given: str | Path | None = None) -> dict:
    """The format to write a new song in: the asked one, else the newest the installed game reads.
    Exits with ASK_EXIT (and what to ask) when the game's version cannot be found."""
    d = describe(near, given)
    if asked:
        if asked == "v4":
            lv = d.get("level_version") if d.get("format") == "v4" else "4.1.0"
            iv = d.get("info_version") if d.get("format") == "v4" else "4.0.1"
            return {**d, "format": "v4", "info_version": iv, "level_version": lv, "why": "asked"}
        return {**d, "format": asked, "info_version": "2.0.0", "level_version": "3.3.0" if asked == "v3" else "2.0.0",
                "why": "asked"}
    if d.get("version"):
        return {**d, "why": f"the newest format Beat Saber {d['version']} reads"}
    where = f"in {d['game']}" if d.get("game") else "(no Beat Saber folder found)"
    print(f"FORMAT UNKNOWN: could not read the installed Beat Saber's version {where}. Ask the user which format to "
          f"write and pass --format (or --game \"<Beat Saber folder>\"). {FORMATS_EXPLAINED}", file=sys.stderr)
    sys.exit(ASK_EXIT)


def running() -> bool:
    """Is Beat Saber running (Windows; elsewhere this cannot tell and says no)."""
    if os.name != "nt":
        return False
    import subprocess
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Beat Saber.exe"], capture_output=True, text=True).stdout
        return "Beat Saber.exe" in out
    except Exception:  # noqa: BLE001
        return False


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    print(json.dumps(describe(args[0] if args else None), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
