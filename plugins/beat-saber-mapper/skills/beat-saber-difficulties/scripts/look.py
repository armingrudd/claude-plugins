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
import shutil
import sys
from pathlib import Path

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np

LOOK_FILE = "look.json"
ENV_PATH = Path(__file__).resolve().parent.parent / "references" / "environment-colors.json"
COLOR_KEYS = ("left", "right", "lightsLeft", "lightsRight", "boostLeft", "boostRight", "walls")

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
    """"#rrggbb", [r, g, b] (0-255 or 0-1) or {r, g, b} as 0-255 ints."""
    if isinstance(c, str):
        h = c.strip().lstrip("#")
        if len(h) not in (6, 8):
            raise ValueError(f"colour {c!r}: use #rrggbb")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    if isinstance(c, dict):
        c = [c.get("r", 0), c.get("g", 0), c.get("b", 0)]
    v = [float(x) for x in c]
    scale = 255.0 if max(v) <= 1.0 else 1.0
    return tuple(max(0, min(255, round(x * scale))) for x in v[:3])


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
    the least that parts them: _part_hands), the walls not the colour of a hand. Missing light and boost
    colours are made from the hands'. Returns the colours (as #rrggbb) and what changed."""
    out = {k: to_rgb(v) for k, v in colors.items() if k in COLOR_KEYS and v is not None}
    notes = []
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
    hw = _hls(out["walls"])[0]
    for hand in ("left", "right"):
        if _hue_gap(hw, _hls(out[hand])[0]) < 12 and abs(_hls(out["walls"])[1] - _hls(out[hand])[1]) < 0.08:
            h, l, s = _hls(out["walls"])                   # a wall must not look like a block: a shade
            lh = _hls(out[hand])[1]                        # darker, or lighter where darker would hide it
            darker = lh - 0.1 >= floor
            out["walls"] = _from_hls(h, lh - 0.1 if darker else lh + 0.1, s)
            notes.append(f"walls made {'darker' if darker else 'lighter'} so they do not look like the {hand} hand's blocks")
            break
    return {k: to_hex(v) for k, v in out.items()}, notes


# ---------------------------------------------------------------------------
# the song's look file
# ---------------------------------------------------------------------------
# the mapping wiki: Glass Desert, the 360° environment, is for 360° and 90° levels only; the levels
# this tool makes (Standard, One Saber) are played in Origins instead, which has nearly its colours
ROTATING_ONLY = {"GlassDesertEnvironment": "OriginsEnvironment"}


def load_look(folder: Path | None, path: str | None = None) -> dict | None:
    """The song's look: the file given with --look, else the one saved with the song. None = pick
    it from the audio. The environment must be one of the game's (Glass Desert becomes Origins:
    ROTATING_ONLY); colours are optional (without them the environment's own palette is used)."""
    p = Path(path) if path else (Path(folder) / ".bsmapper" / LOOK_FILE if folder else None)
    if p is None or not p.exists():
        if path:
            sys.exit(f"No look file at {path}")
        return None
    try:
        lk = json.loads(p.read_text(encoding="utf-8"))
        env = env_name(lk.get("environment", ""))
        assert env, f"unknown environment {lk.get('environment')!r} (the names are in references/environment-colors.json)"
        why = lk.get("why", "")
        if env in ROTATING_ONLY:
            why = (why + "; " if why else "") + (f"{env} is the 360° environment, for 360° and 90° levels only "
                                                 f"(mapping wiki): {ROTATING_ONLY[env]} instead, with nearly its colours")
            env = ROTATING_ONLY[env]
        out = {"environment": env, "from": "this song's look file", "file": str(p),
               "source": lk.get("source", ""), "why": why}
        if lk.get("colors"):
            out["colors"], out["color_notes"] = tidy_colors(lk["colors"])
        return out
    except (ValueError, KeyError, AssertionError, json.JSONDecodeError) as e:
        sys.exit(f"The look file {p} cannot be used: {e}")


def save_look(folder: Path, path: str, used: dict | None = None) -> None:
    """Keep the look given with --look in the song's folder, so later rebuilds find it. `used`: the look
    as it was applied (for_format), when the song is played in another environment than the file's."""
    dst = Path(folder) / ".bsmapper" / LOOK_FILE
    if used and env_name(json.loads(Path(path).read_text(encoding="utf-8")).get("environment", "")) != used["environment"]:
        lk = json.loads(Path(path).read_text(encoding="utf-8"))
        lk["environment"], lk["why"] = used["environment"], used.get("why", lk.get("why", ""))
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
        ents = [e for e in info.get("difficultyBeatmaps", []) if files is None or e.get("beatmapDataFilename") in files]
        names_key, scheme_key = "environmentNameIdx", "beatmapColorSchemeIdx"
        scheme = _scheme_v4(colors) if colors else None
    else:
        if files is None:                                # a whole song: the format that has schemes (2.1.0)
            info["_version"] = "2.1.0"
            info["_environmentName"] = env
        names, schemes = info.setdefault("_environmentNames", []), info.setdefault("_colorSchemes", [])
        ents = [e for s in info.get("_difficultyBeatmapSets", []) for e in s.get("_difficultyBeatmaps", [])
                if files is None or e.get("_beatmapFilename") in files]
        names_key, scheme_key = "_environmentNameIdx", "_beatmapColorSchemeIdx"
        scheme = _scheme_v2(colors) if colors else None
    if files is None:
        names[:] = [env]
        schemes[:] = [scheme] if scheme else []
        ei, si = 0, (0 if scheme else None)
    else:
        if env not in names:
            names.append(env)
        ei = names.index(env)
        si = None
        if scheme:
            if scheme not in schemes:                        # (the same colours again: the scheme the song has)
                schemes.append(scheme)
            si = schemes.index(scheme)
    for e in ents:
        e[names_key] = ei
        if si is not None:
            e[scheme_key] = si
        if colors and not v4:
            e.setdefault("_customData", {}).update(_songcore(colors))
    return f"{env}" + (" with its own colours" if colors else " in its own colours")
