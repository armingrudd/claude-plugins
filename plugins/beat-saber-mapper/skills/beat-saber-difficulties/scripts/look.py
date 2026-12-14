"""A song's look: the environment it is played in and its colours.

The look should fit the song. It is worked out per song, like its moves: from the song's
music video when there is one (its setting, light and colours), else from what the song is
(its genre, the story of its lyrics, the artist's style) and its mood in the audio. The
skill ships no look for any particular song; a song's look file is kept with the song
(`<song folder>/.bsmapper/look.json`, method and format in references/song-look.md).

Without a look file the look is picked from the audio alone (`auto_look`): the type of music
and its mood (major or minor key, how energetic and how bright it sounds) choose an
environment and a colour scheme. Either way the colours are checked so the two hands stay easy
to tell apart and the blocks stay visible (`tidy_colors`).
"""
from __future__ import annotations

import colorsys
import json
import math
import shutil
import string
import sys
from pathlib import Path

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np

LOOK_FILE = "look.json"
ENV_PATH = Path(__file__).resolve().parent.parent / "references" / "environment-colors.json"
COLOR_KEYS = ("left", "right", "lightsLeft", "lightsRight", "boostLeft", "boostRight", "walls")
LOOK_KEYS = ("environment", "colors", "song", "source", "observed", "why")   # a look file's (song-look.md)
FLOAT_MAX = 8.0   # numbers of a colour with a fraction, none over this, are a 0-1 colour (a light's goes over 1)

_ENVS: dict | None = None


def environments() -> dict:
    """The game's environments by the name maps use, with their own default palettes."""
    global _ENVS
    if _ENVS is None:
        _ENVS = json.loads(ENV_PATH.read_text(encoding="utf-8"))["environments"]
    return _ENVS


def env_name(name: str) -> str | None:
    """A known environment's map name, from e.g. "BigMirrorEnvironment", "BigMirror" or "Big Mirror"."""
    key = "".join(ch for ch in str(name).lower() if ch.isalnum())
    for n, v in environments().items():
        for cand in (n, n.removesuffix("Environment"), v.get("name", "")):
            if key == "".join(ch for ch in cand.lower() if ch.isalnum()):
                return n
    return None


# ---------------------------------------------------------------------------
# colours
# ---------------------------------------------------------------------------
def to_rgb(c) -> tuple[int, int, int]:
    """A colour as 0-255 ints: "#rrggbb" (or "#rrggbbaa"), or [r, g, b] or {r, g, b} numbers. The numbers
    are 0-1, as the game keeps colours, where none is over 1 or one has a fraction (none over FLOAT_MAX: a
    light's 0-1 colour can go over 1, brighter; held at full here); whole numbers over 1 are 0-255.
    Anything else is a ValueError. (Until 1.9.1 the largest number alone decided: [1.2, 0.5, 0.5], a 0-1
    colour over 1, was read as 0-255, nearly black; and a colour of the wrong kind stopped with a Python
    error.)"""
    if isinstance(c, str):
        h = c.strip().lstrip("#")
        if len(h) not in (6, 8) or any(ch not in string.hexdigits for ch in h):
            raise ValueError(f"colour {c!r}: use #rrggbb")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    nums = [c.get("r", 0), c.get("g", 0), c.get("b", 0)] if isinstance(c, dict) else c
    try:
        v = [float(x) for x in nums][:3]
    except (TypeError, ValueError):
        v = []
    if len(v) < 3 or not all(math.isfinite(x) for x in v):
        raise ValueError(f"colour {c!r}: use #rrggbb")
    unit = max(v) <= 1.0 or (any(x != int(x) for x in v) and max(v) <= FLOAT_MAX)
    return tuple(max(0, min(255, round(x * (255.0 if unit else 1.0)))) for x in v)


def to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(rgb)


def _hls(rgb):
    return colorsys.rgb_to_hls(*(x / 255.0 for x in rgb))


def _from_hls(h, l, s):
    return tuple(round(x * 255) for x in colorsys.hls_to_rgb(h % 1.0, max(0.0, min(1.0, l)), max(0.0, min(1.0, s))))


def _hue_gap(a, b) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d) * 360.0


# The game's own colour schemes are the measure (references/environment-colors.json: each environment's
# block colours for the two hands, 106 in all), so every scheme the game ships passes as it is. Their
# lightest block colour (HSL lightness 0.76) is the lightest a hand may be: the game draws a white arrow
# or dot on every block, and a block lighter than that shows it faintly. A lighter colour is darkened in
# proportion (a white becomes a silver, a tint keeps its tint). Their darkest (0.28) is the darkest. The
# game draws greys and silvers too (one hand of EDM, Timbaland, Kaleidoscope), so a hand needs no colour
# of its own: it needs to look unlike the other hand, at least as unlike as the two hands of the game's
# own closest pair (CIE Lab distance; Metallica's: 38). Two hands closer than that: the right hand
# changes the least that parts them (its hue turned, or its lightness), the left stays. Walls likewise:
# the game draws a wall by its colour's glow (its edges burn in it, its faces are tinted by it), so a
# wall darker than the darkest walls of the game's own schemes (Origins' deep teal, lightness 0.23) is
# hard to see, and a near-black one all but invisible: such walls are made brighter to that lightness,
# their hue kept.
_GAME: dict = {}


def _lab(rgb) -> tuple[float, float, float]:
    """CIE L*a*b* of an sRGB colour given as 0-255 ints (D65)."""
    def lin(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(float(c)) for c in rgb[:3])
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    f = lambda t: t ** (1.0 / 3.0) if t > 0.008856 else 7.787 * t + 16.0 / 116.0  # noqa: E731
    return 116.0 * f(y) - 16.0, 500.0 * (f(x) - f(y)), 200.0 * (f(y) - f(z))


def colour_gap(a, b) -> float:
    """How unlike two colours look (CIE76: distance in L*a*b*)."""
    return float(np.linalg.norm(np.subtract(_lab(a), _lab(b))))


def game_limits() -> dict:
    """From the game's own schemes: the lightest and the darkest block colour (HSL lightness) and the
    smallest gap between the two hands of one scheme (colour_gap)."""
    if not _GAME:
        blocks = [(e["saberA"], e["saberB"]) for e in environments().values() if e.get("saberA") and e.get("saberB")]
        rgb = lambda c: tuple(round(float(x) * 255) for x in c[:3])  # noqa: E731
        _GAME["lightest"] = round(max(_hls(rgb(c))[1] for pair in blocks for c in pair), 3)
        _GAME["darkest"] = round(min(_hls(rgb(c))[1] for pair in blocks for c in pair), 3)
        _GAME["pair_gap"] = round(min(colour_gap(rgb(a), rgb(b)) for a, b in blocks), 1)
        walls = [rgb(e["walls"]) for e in environments().values() if e.get("walls")]
        _GAME["walls_darkest"] = round(min(_hls(c)[1] for c in walls), 3)
    return _GAME


def _part_hands(left, right) -> tuple[tuple, str]:
    """The right hand's colour changed the least (colour_gap from what it was) that puts it at least the
    game's smallest gap from the left hand: its hue turned (15-degree steps either way), its lightness
    moved (within the darkest and the lightest the game draws), a grey given some colour (opposite the
    left hand's); and what was done."""
    lim = game_limits()
    h, l, s = _hls(right)
    hl = _hls(left)[0]
    cands = []
    for step in range(15, 181, 15):
        for sign in (1, -1):
            cands.append((_from_hls(h + sign * step / 360.0, l, s), f"hue turned {step} degrees"))
    for dl in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35):
        for sign in (1, -1):
            l2 = l + sign * dl
            if lim["darkest"] <= l2 <= lim["lightest"]:
                cands.append((_from_hls(h, l2, s), "made " + ("lighter" if sign > 0 else "darker")))
    for s2 in (0.3, 0.45, 0.6):
        if s2 > s:
            cands.append((_from_hls(hl + 0.5, l, s2), "given the colour opposite the left hand's"))
    ok = [(colour_gap(c, right), c, why) for c, why in cands if colour_gap(c, left) >= lim["pair_gap"]]
    if not ok:
        return _from_hls(hl + 0.5, min(max(l, 0.45), lim["lightest"]), max(0.6, s)), "given the colour opposite the left hand's"
    _, c, why = min(ok, key=lambda z: z[0])
    return c, why


def tidy_colors(colors: dict) -> tuple[dict, list[str]]:
    """Keep a scheme playable, by the measure of the game's own schemes (game_limits), so that every scheme
    the game ships passes as it is: each hand's blocks no lighter than the game's lightest block colour
    (darkened in proportion: a white becomes a silver, a tint keeps its tint) and no darker than its
    darkest, the two hands at least as unlike as the game's own closest pair (else the right hand changed
    the least that parts them: _part_hands), the walls no darker than the game's darkest walls. Missing
    light and boost colours are made from the hands'. Returns the colours (as #rrggbb) and what changed (a
    key that is not one of the colours, misspelt, is left out with a note: until 1.9.1 without a word)."""
    if not isinstance(colors, dict):
        raise ValueError(f"\"colors\" is an object of colours by name ({', '.join(COLOR_KEYS)}), not {_kind(colors)}")
    out = {k: to_rgb(v) for k, v in colors.items() if k in COLOR_KEYS and v is not None}
    notes = [f"{k!r} is not one of the colours ({', '.join(COLOR_KEYS)}): it is left out" for k in colors if k not in COLOR_KEYS]
    lightest, darkest = game_limits()["lightest"], game_limits()["darkest"]
    for k in ("left", "right"):
        if k not in out:
            raise ValueError(f"a colour scheme needs '{k}' (the {'left' if k == 'left' else 'right'} hand's blocks)")
        h, l, s = _hls(out[k])
        if l > lightest + 0.004:
            out[k] = tuple(max(0, min(255, round(x * lightest / l))) for x in out[k])
            notes.append(f"{k} hand darkened to the lightest block colour of the game's own schemes ({lightest:.2f}), "
                         f"its tint kept: {to_hex(to_rgb(colors[k]))} -> {to_hex(out[k])}")
        elif l < darkest - 0.004:
            out[k] = _from_hls(h, darkest, s)
            notes.append(f"{k} hand made brighter so its blocks stay visible: {to_hex(to_rgb(colors[k]))} -> {to_hex(out[k])}")
    gap = colour_gap(out["left"], out["right"])
    if gap < game_limits()["pair_gap"]:
        was = out["right"]
        out["right"], why = _part_hands(out["left"], out["right"])
        notes.append(f"right hand {why} so the hands are easy to tell apart (they were {gap:.0f} apart, the game's own "
                     f"closest hands {game_limits()['pair_gap']:.0f}): {to_hex(was)} -> {to_hex(out['right'])}")
    for side, hand in (("lightsLeft", "left"), ("lightsRight", "right")):
        if side not in out:
            h, l, s = _hls(out[hand])
            out[side] = _from_hls(h, min(0.62, l + 0.04), min(1.0, s + 0.1))
    for side, light in (("boostLeft", "lightsLeft"), ("boostRight", "lightsRight")):
        if side not in out:
            h, l, s = _hls(out[light])
            out[side] = _from_hls(h + 25 / 360, l, s)
    if "walls" not in out:
        h, l, s = _hls(out["lightsLeft"])
        out["walls"] = _from_hls(h, 0.5, max(0.6, s))
    floor = game_limits()["walls_darkest"]
    h, l, s = _hls(out["walls"])
    if l < floor - 0.004:                                  # a wall must show: no darker than the game's own
        was, out["walls"] = out["walls"], _from_hls(h, floor, s)
        notes.append(f"walls made brighter so they show in the game (no darker than the game's darkest walls, "
                     f"{floor:.2f}), their hue kept: {to_hex(was)} -> {to_hex(out['walls'])}")
    # (walls the colour of a hand stay: the game's own schemes have them, EDM's and Interscope's the right
    # hand's colour, Timbaland's the left's. Until 1.9.1 walls within 12 degrees of hue and 0.08 of lightness
    # of a hand were made a shade darker or lighter, which changed 13 of the game's own schemes)
    return {k: to_hex(v) for k, v in out.items()}, notes


# ---------------------------------------------------------------------------
# the song's look file
# ---------------------------------------------------------------------------
# the mapping wiki: Glass Desert, the 360° environment, is for 360° and 90° levels only; the levels
# this tool makes (Standard, One Saber) are played in Origins instead, which has nearly its colours
ROTATING_ONLY = {"GlassDesertEnvironment": "OriginsEnvironment"}


def _kind(v) -> str:
    """What a JSON value is, for a message."""
    return {dict: "an object", list: "a list", str: "text", bool: "true or false", type(None): "null"}.get(
        type(v), "a number" if isinstance(v, (int, float)) else type(v).__name__)


def not_rotating(env: str, why: str) -> tuple[str, str]:
    """The environment the levels are played in for `env` (ROTATING_ONLY), and `why` saying so."""
    if env not in ROTATING_ONLY:
        return env, why
    return ROTATING_ONLY[env], (why + "; " if why else "") + (
        f"{env} is the 360° environment, for 360° and 90° levels only (mapping wiki): {ROTATING_ONLY[env]} "
        f"instead, with nearly its colours")


def load_look(folder: Path | None, path: str | None = None) -> dict | None:
    """The song's look: the file given with --look, else the one saved with the song. None = pick
    it from the audio. The environment must be one of the game's (Glass Desert becomes Origins:
    ROTATING_ONLY); colours are optional (without them the environment's own palette is used). A key
    the file does not know (misspelt) is left out, with a note (`look_notes`; until 1.9.1 without a
    word); a file of the wrong shape stops with what is wrong (until 1.9.1 some with a Python error)."""
    p = Path(path) if path else (Path(folder) / ".bsmapper" / LOOK_FILE if folder else None)
    if p is None or not p.exists():
        if path:
            sys.exit(f"No look file at {path}")
        return None
    try:
        lk = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(lk, dict):
            raise ValueError(f"a look file is an object with its \"environment\" (song-look.md), not {_kind(lk)}")
        env = env_name(lk.get("environment", ""))
        assert env, f"unknown environment {lk.get('environment')!r} (the names are in references/environment-colors.json)"
        env, why = not_rotating(env, str(lk.get("why") or ""))
        out = {"environment": env, "from": "this song's look file", "file": str(p),
               "source": lk.get("source", ""), "why": why}
        if lk.get("colors"):
            out["colors"], out["color_notes"] = tidy_colors(lk["colors"])
        notes = [f"{k!r} is not a key of a look file ({', '.join(LOOK_KEYS)}): it is left out" for k in lk if k not in LOOK_KEYS]
        if notes:
            out["look_notes"] = notes
        return out
    except (ValueError, TypeError, KeyError, AssertionError, json.JSONDecodeError) as e:
        sys.exit(f"The look file {p} cannot be used: {e}")


def save_look(folder: Path, path: str, used: dict | None = None) -> None:
    """Keep the look given with --look in the song's folder as it is, so later rebuilds find it: each build
    plays it as its format can show it (for_format). Only an environment the levels are never played in
    (ROTATING_ONLY) is saved as the one they get. `used`, the look as this build applied it, is not what
    is kept: until 1.9.1 a v2 build kept the older environment it played a light-group one in, so a later
    v3 or v4 build of the song lost the environment the file chose."""
    dst = Path(folder) / ".bsmapper" / LOOK_FILE
    lk = json.loads(Path(path).read_text(encoding="utf-8"))
    env = env_name(lk.get("environment", "")) if isinstance(lk, dict) else None
    if env in ROTATING_ONLY:
        lk["environment"], lk["why"] = not_rotating(env, str(lk.get("why") or ""))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(lk, indent=1, ensure_ascii=False), encoding="utf-8")
    elif Path(path).resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


# ---------------------------------------------------------------------------
# the mood in the audio, and a look picked from it
# ---------------------------------------------------------------------------
# Krumhansl-Kessler key profiles (how much each scale step sounds in a key)
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def song_key(path: str | Path) -> dict:
    """The song's key and whether it is major or minor, from the audio (a chroma profile matched to
    the major and minor key profiles). `confidence` is how much better the best key fits than the
    best of the other mode."""
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    n, hop = 8192, 4096
    if len(y) < n:
        return {"key": None, "mode": None, "confidence": 0.0}
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::hop]
    if len(frames) > 600:                                 # about every other second is plenty
        frames = frames[:: len(frames) // 600 + 1]
    mag = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    use = (f > 60) & (f < 2000)
    pc = np.round(12 * np.log2(f[use] / 440.0)).astype(int) % 12 + 9
    chroma = np.zeros(12)
    np.add.at(chroma, pc % 12, np.log1p(mag[:, use]).sum(axis=0))
    chroma = (chroma - chroma.mean()) / (chroma.std() + 1e-9)
    best = {}
    for mode, prof in (("major", _MAJOR), ("minor", _MINOR)):
        p = (prof - prof.mean()) / prof.std()
        scores = [float(np.dot(chroma, np.roll(p, k)) / 12) for k in range(12)]
        k = int(np.argmax(scores))
        best[mode] = (scores[k], k)
    mode = "major" if best["major"][0] >= best["minor"][0] else "minor"
    return {"key": _NAMES[best[mode][1]] + ("m" if mode == "minor" else ""), "mode": mode,
            "confidence": round(abs(best["major"][0] - best["minor"][0]), 3)}


def song_vibe(path: str | Path, profile: dict) -> dict:
    """The mood the audio suggests: its key (major sounds brighter and happier, minor darker),
    how energetic it is (felt tempo, punch) and how bright it sounds (treble)."""
    key = song_key(path)
    felt = float(profile.get("felt_bpm") or profile.get("bpm") or 110)
    punch = float(profile.get("punch", 0.12))
    bright = float(profile.get("bright_hz", 2000))
    energy = 0.4 * min(1, max(0, (felt - 70) / 80)) + 0.4 * min(1, punch / 0.25) + 0.2 * min(1, max(0, (bright - 1500) / 2500))
    valence = (0.6 if key["mode"] == "major" else -0.6) * min(1.0, 0.4 + 8 * key["confidence"])
    valence += 0.25 * (energy - 0.5) + 0.15 * min(1, max(-1, (bright - 2500) / 1500))
    return {**key, "energy": round(energy, 2), "valence": round(max(-1, min(1, valence)), 2),
            "music_type": profile.get("family")}


# an environment for each type of music and mood: bright and calm, bright and lively, dark and calm,
# dark and lively (lightshow.py lights each with the lights it has: the older environments with basic
# light events, the newer ones with light groups too). Never Glass Desert: the mapping wiki keeps the
# 360° environment for 360° and 90° levels (Origins has nearly its colours)
_ENV_BY_MOOD = {
    "ballad": ("OriginsEnvironment", "WeaveEnvironment", "BillieEnvironment", "LatticeEnvironment"),
    "hiphop": ("HipHopEnvironment", "LizzoEnvironment", "TheWeekndEnvironment", "HipHopMixtape2Environment"),
    "four_on_floor": ("EDMEnvironment", "ColliderEnvironment", "MonstercatEnvironment", "GridEnvironment"),
    "rock": ("RockMixtapeEnvironment", "RockMixtape2Environment", "LinkinParkEnvironment", "MetallicaEnvironment"),
    "pop": ("BigMirrorEnvironment", "BritneyEnvironment", "TriangleEnvironment", "Panic2Environment"),
}
# ... and an older environment for each type of music, bright and dark, for the v2 format: it has no
# light groups, so it cannot light a newer environment
_OLDER_BY_MOOD = {
    "ballad": ("OriginsEnvironment", "BillieEnvironment"),
    "hiphop": ("KDAEnvironment", "TimbalandEnvironment"),
    "four_on_floor": ("FitBeatEnvironment", "MonstercatEnvironment"),
    "rock": ("GreenDayEnvironment", "LinkinParkEnvironment"),
    "pop": ("BigMirrorEnvironment", "TriangleEnvironment"),
}


def for_format(look: dict, fmt: str, vibe=None, instead: str | None = None) -> dict:
    """The look as the file format can show it: a v2 song is played in an older environment (the
    one for its type of music and mood, or `instead`, the song's own, when that is an older one),
    as the v2 format cannot light a newer one. `vibe`: song_vibe's dict, or a function that makes
    it (called only when it is needed)."""
    import lightshow as LS
    if fmt != "v2" or not LS.has_groups(look["environment"]):
        return look
    if instead and instead in environments() and not LS.has_groups(instead):
        older = instead
    else:
        v = (vibe() if callable(vibe) else vibe) or {}
        older = _OLDER_BY_MOOD.get(v.get("music_type") or "pop", _OLDER_BY_MOOD["pop"])[0 if v.get("valence", 0) >= 0 else 1]
    why = look.get("why", "")
    return {**look, "environment": older,
            "why": (why + "; " if why else "") + f"{look['environment']} is lit by light groups, which the v2 format "
                                                  f"does not have: {older} instead"}


def auto_look(vibe: dict) -> dict:
    """A look from the audio's mood alone (when the song has no look file)."""
    bright = vibe.get("valence", 0) >= 0
    lively = vibe.get("energy", 0.5) >= 0.5
    env = _ENV_BY_MOOD.get(vibe.get("music_type") or "pop", _ENV_BY_MOOD["pop"])[(0 if bright else 2) + (1 if lively else 0)]
    # the colours move with the mood: darker songs toward crimson and violet, happier ones toward
    # orange and cyan; the key turns the wheel (by the circle of fifths, so neighbouring keys stay
    # close), energy makes them more vivid, a bright sound makes them lighter
    t = (vibe.get("valence", 0) + 1) / 2
    e = vibe.get("energy", 0.5)
    key = (vibe.get("key") or "").rstrip("m")
    turn = (((_NAMES.index(key) * 7) % 12) - 6) * 5 if key in _NAMES else 0
    hl, hr = (355 + 40 * t + turn) % 360, (270 - 80 * t - 0.6 * turn) % 360
    s, l = 0.6 + 0.3 * e, 0.46 + 0.12 * t
    hw = hl if e >= 0.6 else (hl + 40) % 360              # driving songs: walls in the left hand's heat
    colors = {"left": _from_hls(hl / 360, l, s), "right": _from_hls(hr / 360, l, s),
              "walls": _from_hls(hw / 360, 0.36 if hw == hl else 0.45, 0.7)}
    colors, notes = tidy_colors(colors)
    mood = f"{'bright' if bright else 'dark'}, {'energetic' if vibe.get('energy', 0.5) >= 0.5 else 'calm'}"
    return {"environment": env, "colors": colors, "color_notes": notes, "from": "the music's mood (audio)",
            "why": f"{vibe.get('music_type') or 'pop'} in {vibe.get('key') or 'an unclear key'}, {mood}"}


# ---------------------------------------------------------------------------
# writing it into Info.dat
# ---------------------------------------------------------------------------
def _scheme_v2(colors: dict) -> dict:
    c = lambda k: {**dict(zip("rgb", (round(x / 255, 4) for x in to_rgb(colors[k])))), "a": 1.0}  # noqa: E731
    return {"useOverride": True, "colorScheme": {
        "colorSchemeId": "beat-saber-mapper", "saberAColor": c("left"), "saberBColor": c("right"),
        "environmentColor0": c("lightsLeft"), "environmentColor1": c("lightsRight"), "obstaclesColor": c("walls"),
        "environmentColor0Boost": c("boostLeft"), "environmentColor1Boost": c("boostRight")}}


def _scheme_v4(colors: dict) -> dict:
    """A v4 Info.dat colour scheme. From Info.dat 4.0.1 on the game uses a scheme's block and wall
    colours only with overrideNotes and its light colours only with overrideLights (an older v4
    file gets both); without them the level plays in its environment's own colours. (The game
    lights white in pure white with any custom scheme: it reads no white from the file.)"""
    c = lambda k: to_hex(to_rgb(colors[k]))[1:].upper() + "FF"  # noqa: E731
    return {"useOverride": True, "colorSchemeName": "beat-saber-mapper",
            "overrideNotes": True, "saberAColor": c("left"), "saberBColor": c("right"), "obstaclesColor": c("walls"),
            "overrideLights": True, "environmentColor0": c("lightsLeft"), "environmentColor1": c("lightsRight"),
            "environmentColor0Boost": c("boostLeft"), "environmentColor1Boost": c("boostRight")}


def _songcore(colors: dict) -> dict:
    """The same colours as SongCore's per-level custom colours (for modded games reading those)."""
    c = lambda k: dict(zip("rgb", (round(x / 255, 4) for x in to_rgb(colors[k]))))  # noqa: E731
    return {"_colorLeft": c("left"), "_colorRight": c("right"), "_envColorLeft": c("lightsLeft"),
            "_envColorRight": c("lightsRight"), "_envColorLeftBoost": c("boostLeft"),
            "_envColorRightBoost": c("boostRight"), "_obstacleColor": c("walls")}


def _in_list(idx, items: list) -> bool:
    """Whether a level's index into a song's list (environments, colour schemes) names one of them."""
    return isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(items)


def apply_look(info: dict, look: dict, files: list[str] | None = None) -> str:
    """Put the look into a song's Info.dat data (v2 or v4): for every level, or only for the level
    files `files` (when levels are added to a song that keeps its own look for the rest). Returns
    what was done, for the report."""
    env, colors = look["environment"], look.get("colors")
    v4 = str(info.get("version", "")).startswith("4")
    if not v4 and files is not None and not str(info.get("_version", "")).startswith("2.1"):
        # an older Info.dat (2.0) has one environment for the whole song: the added levels keep it
        # and get their colours as SongCore custom colours
        for s in info.get("_difficultyBeatmapSets", []):
            for e in s.get("_difficultyBeatmaps", []):
                if e.get("_beatmapFilename") in files and colors:
                    e.setdefault("_customData", {}).update(_songcore(colors))
        return (f"colours on the new levels (SongCore); the environment stays {info.get('_environmentName', 'the song’s')}"
                " (this Info.dat format has one environment per song)") if colors else "nothing (no colours given, environment is per song here)"
    if v4:
        names, schemes = info.setdefault("environmentNames", []), info.setdefault("colorSchemes", [])
        every = info.get("difficultyBeatmaps", [])
        ents = [e for e in every if files is None or e.get("beatmapDataFilename") in files]
        names_key, scheme_key = "environmentNameIdx", "beatmapColorSchemeIdx"
        scheme = _scheme_v4(colors) if colors else None
    else:
        if files is None:                                # a whole song: the format that has schemes (2.1.0)
            info["_version"] = "2.1.0"
            info["_environmentName"] = env
        names, schemes = info.setdefault("_environmentNames", []), info.setdefault("_colorSchemes", [])
        every = [e for s in info.get("_difficultyBeatmapSets", []) for e in s.get("_difficultyBeatmaps", [])]
        ents = [e for e in every if files is None or e.get("_beatmapFilename") in files]
        names_key, scheme_key = "_environmentNameIdx", "_beatmapColorSchemeIdx"
        scheme = _scheme_v2(colors) if colors else None
    if files is None:
        names[:] = [env]
        schemes[:] = [scheme] if scheme else []
        ei, si = 0, (0 if scheme else None)
    else:
        # the song's own levels keep what they play when the look's environment and colours join the song's
        # lists: one whose environment index points past the list plays the song's environment (a 2.1.0
        # Info.dat's _environmentName, put in the list), one with no colour scheme keeps none (-1, the
        # environment's own colours: mapping-wiki.md). (Until 1.9.1 the look's took the index they pointed at:
        # in a 2.1.0 Info.dat with no environment list, or a song with no colour scheme, where the levels
        # point at 0, the song's own levels went with the added ones' look)
        own = [e for e in every if not any(e is x for x in ents)]
        song_env = None if v4 else info.get("_environmentName")
        if env not in names:
            for e in own:
                if not _in_list(e.get(names_key, 0), names) and song_env:
                    if song_env not in names:
                        names.append(song_env)
                    e[names_key] = names.index(song_env)
            if env not in names:
                names.append(env)
        ei = names.index(env)
        si = None
        if scheme:
            if scheme not in schemes:                        # (the same colours again: the scheme the song has)
                for e in own:
                    if not _in_list(e.get(scheme_key, 0), schemes):
                        e[scheme_key] = -1
                schemes.append(scheme)
            si = schemes.index(scheme)
    for e in ents:
        e[names_key] = ei
        if si is not None:
            e[scheme_key] = si
        if colors and not v4:
            e.setdefault("_customData", {}).update(_songcore(colors))
    return f"{env}" + (" with its own colours" if colors else " in its own colours")
