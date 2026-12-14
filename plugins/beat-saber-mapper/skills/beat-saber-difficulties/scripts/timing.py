"""When the blocks come against the music: blocks with no sound under them, blocks off the beat on a
faint sound, and stretches of a level that drift early or late. Used by check.py, preview.py,
fix_timing.py and the song builder.

The music here is the song's onset strength, the mixed song's and the separated voice's where
vocals.py has it cached already (nothing is separated here), and its sounds are the onsets of both,
and the hits of the separated drums, bass and other instruments the mix buries (part_onsets, where
vocals.py has the parts cached): human mappers follow a hi-hat under a loud synth or a bass note under
the chorus, and between the beats they put a block on a place only a drum hit sounds on more often
than on the places the mix's own onsets mark.
After swap_audio.py --lead-in the sounds heard in the recording before it moved count too
(carried_sounds): the same music, shifted by whole beats, not whole analysis frames, and encoded
again, puts some faint hits just under the onset picker's bar (and others just over it), and their
blocks would read as having no sound under them.

Where the voice starts a line of the timed lyrics that is one shouted word ("Vela!") is a sound of the
voice too (shout_starts): a "w", a "y" or a vowel starts a word too softly for the onset picker, and the
song builder hits the shout there.

Off-time blocks, in levels made from the audio (they promise every block on a sound):
  - "no sound": no hit of the mix, no syllable attack of the voice and no hit of a part within SILENT_S;
  - "off the beat": further than ODD_S from every quarter and third of the mapped beat on the
    tracked beat grid, on a sound weaker than KEEP_PCT of the sounds within SALIENCE_S of it (a
    part's hit the mix buries is always weaker), and not on a syllable the voice attacks (a block
    on a sung syllable follows the singing).
  A block inside a steady run (the same gap of a quarter, third, half or whole beat before and after
  it: a stream going on through a quiet note) needs no sound of its own, and an arc's landing block
  comes where its held note ends, so there only its place on the beat counts. Where the tracked
  beat does not fit the song's own clear hits (fewer than GRID_FIT of them on it), only "no sound"
  counts.

Drift, in any level: the lag that lines the level's blocks up best with the music's onset strength,
over the whole level and stretch by stretch, checked against the blocks' signed distance to the beat
grid. An offset counts only when both measures see it, the same way and big enough (their mean when
they are within AGREE_S of each other, else the smaller one): either measure alone is fooled now
and then (a voice ahead of the beat, dense sixteenths, soft attacks). Good human maps sit BIAS_S
after the detected hits (the median of 96 human levels), so offsets are measured from there.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np

import words as LW  # noqa: E402

SOUNDS_FILE = "sounds.json"   # in the song's .bsmapper: the sounds of its recording before a lead-in moved it

# off-time blocks
SILENT_S = 0.05        # no sound this close: "no sound" (as audit.py: off the music)
ODD_S = 0.03           # further than this from the grid: off the beat
KEEP_PCT = 0.85        # ... counts only on a sound weaker than this share of the sounds near it
SALIENCE_S = 8.0       # ("near": within this either side)
VOICE_S = 0.03         # this close to a syllable attack of the voice: on the singing
# a hit of a separated part counts as a sound when it is this strong (Part.strength: 0..1 of the part's
# own strongest) and this loud (against the part's median loudness where it plays): of 3,513 blocks of
# 161 human levels with no hit of the mix or the voice near, 49% lie on one (within 30 ms), against 10%
# of moments at random; in Expert, mappers put a block on 13% of the places between the beats where only
# such a hit sounds (32% where it is the drums), 17% of the places the mix's onsets mark, 2% of the rest
PART_RULE = {"drums": (0.2, 0.5), "bass": (0.45, 1.0), "other": (0.45, 1.0)}
PART_PLAYS = 1e-4      # (a part plays where its loudness is above this)
GRID_FIT = 0.75        # the tracked grid is trusted when this share of the clear hits lies on it
STEADY_S = 0.015       # a steady run: the same gap before and after, within this
STEADY_FRACS = (0.25, 1 / 3, 0.5, 1.0)   # ... of a quarter, third, half or whole mapped beat

# drift
BIAS_S = -0.010        # where good human maps sit against the detected hits
WHOLE_MIN_S = 0.018    # a whole-level offset counts from this far off BIAS_S
STRETCH_MIN_S = 0.025  # a stretch counts from this far off the rest of the level
AGREE_S = 0.015        # two measures this close agree; otherwise the smaller one is taken
RUN_LAG_S = 0.030      # a window this far off the level's own lag starts a stretch
MAX_LAG_S = 0.12       # lags beyond this are not trusted (locked onto the next subdivision)
LAG_STEP_S = 0.002     # window lags are tried in steps of this
WHOLE_MAX_LAG_S = 0.08
CONF = 1.5             # a window's best lag must stand out this much (standard deviations)
RUN_WINDOWS = 6        # a stretch: at least this many windows in a row off the level's lag ...
MIN_SPAN_S = 6.0       # ... and at least this long
MIN_MOMENTS = 8        # fewer block moments than this: nothing measured
WINDOW_CUBES = 14      # windows hold about this many block moments (6-16 s)
SHARE = 0.8            # a level whose moments are this share of a denser level's shares its timing


def grid_mult(map_bpm: float | None, tracked_bpm: float) -> int:
    """How many of the map's beats fit in one tracked beat (a map at 176 BPM whose beat the tracker
    hears at 88: 2), so the grid gets the mapped beat's subdivisions."""
    if not map_bpm or not tracked_bpm:
        return 1
    r = map_bpm / tracked_bpm
    for m in (2, 4):
        if abs(r - m) / m < 0.02:
            return m
    return 1


def file_crc(path) -> str:
    """The file's CRC-32 (as vocals.py keys its cache)."""
    c = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return f"{c:08x}"


_CARRIED: dict = {}


def carried_sounds(path) -> dict | None:
    """The sounds heard in a song's recording before swap_audio.py --lead-in moved it, on the moved
    recording's timeline ({"mix": onsets, "voice": syllable attacks, None when its voice was not
    separated}), when `path` is still the file that lead-in wrote (its .bsmapper/sounds.json names
    it, with its size and checksum). None otherwise. The music is the same, so these are its sounds
    as much as those heard in it now (Music counts both)."""
    if not path:
        return None
    p = Path(path)
    sj = p.parent / ".bsmapper" / SOUNDS_FILE
    try:
        st = p.stat()
        if not sj.exists():
            return None
        key = (str(p.resolve()), st.st_mtime_ns, st.st_size, sj.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in _CARRIED:
        out = None
        try:
            d = json.loads(sj.read_text(encoding="utf-8"))
            if d.get("audio") == p.name and d.get("size") == st.st_size and d.get("crc") == file_crc(p):
                out = {k: None if d.get(k) is None else np.sort(np.asarray(d[k], dtype=float)) for k in ("mix", "voice")}
                if out["mix"] is None:
                    out = None
        except (OSError, ValueError, TypeError):
            out = None
        while len(_CARRIED) >= 8:
            _CARRIED.pop(next(iter(_CARRIED)))
        _CARRIED[key] = out
    return _CARRIED[key]


def part_onsets(parts) -> np.ndarray:
    """The hits of the separated parts (vocals.parts: {"drums", "bass", "other": Part}) that count as
    sounds: as strong and as loud as PART_RULE asks of their part. Empty without parts."""
    out = []
    for name, (smin, lmin) in PART_RULE.items():
        p = (parts or {}).get(name)
        if p is None or not len(p.onsets):
            continue
        plays = p.level[p.level > PART_PLAYS]
        if not len(plays):
            continue
        med = float(np.median(plays))
        out += [float(u) for u in np.asarray(p.onsets, dtype=float)
                if p.strength(float(u)) >= smin and p.loud(float(u) - 0.05, float(u) + 0.1) >= lmin * med]
    return np.unique(np.round(np.asarray(out, dtype=float), 4)) if out else np.zeros(0)


class Music:
    """The song's onset strength (the mix and, when given, the separated voice) and its sounds (with the
    hits of the separated parts, when given: part_onsets)."""

    def __init__(self, mix, voice=None, parts=None, starts=None):
        """starts: where the voice starts each line that is one shouted word (shout_starts), counted
        among the voice's sounds."""
        self.mix, self.voice, self.parts = mix, voice, parts
        self.hop = float(mix.hop_s)
        f = np.asarray(mix.flux, dtype=float)
        if voice is not None and len(voice.flux):
            # (the two may differ in sample rate: line the voice's frames up with the mix's by time)
            tv = np.arange(len(voice.flux)) * float(voice.hop_s)
            v = np.interp(np.arange(len(f)) * self.hop, tv, np.asarray(voice.flux, dtype=float), left=0.0, right=0.0)
            f = np.maximum(f, v)
        k = np.exp(-0.5 * np.arange(-3, 4) ** 2.0)
        self.env = np.convolve(f, k / k.sum(), mode="same")
        self._frames = np.arange(len(self.env), dtype=float)
        self.voice_onsets = np.sort(np.asarray(voice.onsets, dtype=float)) if voice is not None else np.zeros(0)
        self.mix_onsets = np.array(mix.onsets, dtype=float)      # (a copy: a caller may add the voice's to mix.onsets)
        carried = carried_sounds(getattr(mix, "path", None))
        if carried:                   # (after a lead-in: also this music's sounds as heard before it moved)
            self.mix_onsets = np.sort(np.concatenate([self.mix_onsets, carried["mix"]]))
            if voice is not None and carried["voice"] is not None:
                self.voice_onsets = np.sort(np.concatenate([self.voice_onsets, carried["voice"]]))
        if voice is not None and starts is not None and len(starts):
            # (where the voice starts a shouted word is a sound of the voice: a "w", a "y" or a vowel
            # starts it too softly for the onset picker, and the block for the shout goes there)
            self.voice_onsets = np.unique(np.concatenate([self.voice_onsets, np.asarray(starts, dtype=float)]))
        # the sounds heard in the song itself (the mix's and the voice's: how clear a sound is, salience, is
        # measured among these), and with them the hits of the separated parts the mix buries (never clear)
        self.clear_onsets = np.unique(np.round(np.concatenate([self.mix_onsets, self.voice_onsets]), 4))
        self.part_onsets = part_onsets(parts)
        self.onsets = np.unique(np.concatenate([self.clear_onsets, self.part_onsets])) if len(self.part_onsets) \
            else self.clear_onsets

    def at(self, t) -> np.ndarray:
        """Onset strength at time(s) t."""
        return np.interp(np.asarray(t, dtype=float) / self.hop, self._frames, self.env, left=0.0, right=0.0)

    def nearest(self, t, onsets: np.ndarray | None = None) -> np.ndarray:
        """The nearest sound to each time in t (inf where there is none)."""
        on = self.onsets if onsets is None else onsets
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if not len(on):
            return np.full(len(t), np.inf)
        i = np.clip(np.searchsorted(on, t), 1, len(on) - 1) if len(on) > 1 else np.zeros(len(t), dtype=int)
        lo, hi = on[np.maximum(i - 1, 0)], on[i]
        return np.where(np.abs(t - lo) <= np.abs(hi - t), lo, hi)

    def salience(self, t: float) -> float:
        """How clear the sound at t is: the share of the sounds of the mix and the voice within SALIENCE_S
        that are no stronger (a part's hit the mix buries is not among them: it is faint by what it is)."""
        on = self.clear_onsets
        near = on[(on >= t - SALIENCE_S) & (on <= t + SALIENCE_S)]
        if not len(near):
            return 0.0
        return float(np.mean(self.at(near) <= float(self.at(t)) + 1e-12))


def tracked_beat(mix, src=None) -> tuple[float, np.ndarray]:
    """The recording's beat as the song builder tracks it (audio.find_beats), on the beat model's beats
    when the model heard this recording already (`src`, its audio file: beat_model.on_beat with the
    model's cached beats, as create_song.on_model_beat put the build's blocks on them), and a studio
    band's on its one grid (create_song.studio_beats, as the build's)."""
    import audio as A
    import create_song as CS
    bpm, beats = A.find_beats(mix)
    if src is not None:
        try:
            import beat_model as BM
            beats = BM.on_beat(mix, Path(src), bpm, beats, run=False)[0]
        except Exception:                                   # (never let the model stop a check)
            pass
    return bpm, CS.studio_beats(mix, round(float(bpm), 3), beats)


class Grid:
    """The song's beat as tracked from the audio (tracked_beat), in quarters and thirds of the mapped beat."""

    def __init__(self, music: Music, map_bpm: float | None = None, bpm: float | None = None, beats=None):
        if beats is None:
            bpm, beats = tracked_beat(music.mix, getattr(music, "src", None))
        self.bpm = float(bpm or 0.0)
        self.beats = np.asarray(beats, dtype=float)
        self.mult = grid_mult(map_bpm, self.bpm)
        self.subs = (4 * self.mult, 3 * self.mult)
        mix = music.mix
        on = music.mix_onsets
        if len(on) and len(self.beats) >= 8:
            cut = np.percentile(mix.flux, 97)
            strong = np.array([t for t in on if mix.strength(t) >= cut])
            self.fit = float(np.mean(self.dev(strong) <= ODD_S)) if len(strong) else 0.0
        else:
            self.fit = 0.0
        self.trusted = self.fit >= GRID_FIT

    def signed(self, t) -> np.ndarray:
        """Signed distance from each time to the nearest grid point (+: the point comes after it)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        b = self.beats
        if len(b) < 2:
            return np.zeros(len(t))
        k = np.clip(np.searchsorted(b, t) - 1, 0, len(b) - 2)
        ib = b[k + 1] - b[k]
        f = (t - b[k]) / ib
        best = None
        for s in self.subs:
            d = (np.round(f * s) - f * s) / s * ib
            best = d if best is None else np.where(np.abs(d) < np.abs(best), d, best)
        return best

    def dev(self, t) -> np.ndarray:
        return np.abs(self.signed(t))

    def points(self, t0: float, t1: float) -> list[float]:
        """Every grid point from t0 to t1 (past the tracked beats the grid goes on at the first and
        last beat's pace, as signed() measures it)."""
        b = self.beats
        if len(b) < 2:
            return []
        b = np.concatenate([[b[0] - (b[1] - b[0])], b, [b[-1] + (b[-1] - b[-2])]])
        out = set()
        for k in range(max(0, int(np.searchsorted(b, t0)) - 1), min(len(b) - 1, int(np.searchsorted(b, t1)) + 1)):
            ib = b[k + 1] - b[k]
            for s in self.subs:
                for j in range(s):
                    p = b[k] + ib * j / s
                    if t0 <= p <= t1:
                        out.add(round(float(p), 4))
        return sorted(out)


# ---- loading, with a small cache (the preview rebuilds its page on every load) ----

_CACHE: dict = {}


def shout_starts(a) -> np.ndarray:
    """Where the voice starts each line of the song's timed lyrics that is one shouted word ("Vela!"):
    the voice's first strong attack near the line, as the song builder hits the shout
    (placement._shout_starts; a.voice: vocals.Voice, a.lyrics: its lines). Its attack is often too
    soft for the onset picker (a "w", a "y" or a vowel starts it), but the voice starts the word
    there: Music counts it among the voice's sounds. Empty without the voice or lyrics."""
    lyr = getattr(a, "lyrics", None) or []
    v = getattr(a, "voice", None)
    if v is None or not lyr or getattr(v, "notes", None) is None:
        return np.zeros(0)
    key = (id(v), id(lyr), len(lyr))
    hit = getattr(a, "_shout_starts", None)                # (found once per voice and lyrics)
    if hit is not None and hit[0] == key:
        return hit[1]
    import placement as P
    out = np.array(sorted(P._shout_starts(a, lyr).values()), dtype=float)
    try:
        a._shout_starts = (key, out)
    except AttributeError:
        pass
    return out


def _song_shouts(path: Path, stem) -> tuple:
    """(the separated voice's analysis, where it starts each shouted word) for a song's audio file in
    its song folder, the lyrics saved with it (.bsmapper) read as the song builder reads them; the
    voice's notes are found (vocals.Voice) only when a line is one word. (None, None) when the voice
    is not separated."""
    import audio as A
    if stem is None:
        return None, None
    lyr = []
    try:
        import create_song as CS
        lyr = CS.song_lyrics(path.parent, on_voice=True) or []
    except Exception:
        lyr = []
    if not any(len(re.findall(LW.WORD_PLAIN_PAT, text)) == 1 for _, text, _ in lyr):
        return A.analyze(stem), None
    import types
    import vocals
    v = vocals.Voice(stem)
    return v.a, shout_starts(types.SimpleNamespace(voice=v, lyrics=list(lyr)))


def music_of(path: str | Path, mix=None) -> Music | None:
    """The music of an audio file, with the voice and the parts when vocals.py has them separated already.
    `mix`: the file's audio.analyze result, when the caller has it. None without the audio
    libraries or when the file cannot be read."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return None
    stem = pf = None
    try:
        import vocals
        stem = vocals.cached_stem(path)
    except Exception:
        stem = None
    try:
        import vocals
        pf = vocals.parts_file(path)
        pf_key = f"{pf}:{pf.stat().st_mtime_ns}" if pf is not None else ""
    except Exception:
        pf, pf_key = None, ""
    lf_key = []                                             # (its shouted words: shout_starts, on the lines' moves)
    for name in ("lyrics.lrc", "lyrics_on_voice.json"):     # (create_song's LYRICS_FILE and LYRIC_MOVES_FILE)
        lf = path.parent / ".bsmapper" / name
        try:
            lf_key.append(lf.stat().st_mtime_ns if lf.exists() else 0)
        except OSError:
            lf_key.append(0)
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size, str(stem) if stem else "", pf_key, tuple(lf_key))
    if key in _CACHE:
        return _CACHE[key][0]
    try:
        import audio as A
        mix = mix if mix is not None else A.analyze(path)
        voice = starts = None
        if stem is not None:
            try:
                voice, starts = _song_shouts(path, stem)
            except Exception:
                voice, starts = None, None
        parts = None
        if pf is not None:
            try:
                parts = vocals.cached_parts(path)
            except Exception:
                parts = None
        m = Music(mix, voice, parts, starts)
        m.src = path                                        # (its beat: tracked_beat)
    except Exception:
        return None
    while len(_CACHE) >= 4:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = (m, {})
    return m


def music_for(mix) -> Music:
    """The music of a recording already analysed in memory, with its separated voice when the song
    builder attached one (mix.voice, see create_song.attach_voice)."""
    for m, _ in _CACHE.values():
        if m.mix is mix:
            return m
    voice = getattr(getattr(mix, "voice", None), "a", None)
    m = Music(mix, voice, starts=shout_starts(mix) if voice is not None else None)
    while len(_CACHE) >= 4:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[("memory", id(mix))] = (m, {})
    return m


def grid_of(music: Music, map_bpm: float | None) -> Grid:
    """The tracked grid of this music (cached with it)."""
    for m, grids in _CACHE.values():
        if m is music:
            g = grids.get(None)
            if g is None:
                g = grids[None] = Grid(music)
            if map_bpm and grid_mult(map_bpm, g.bpm) != g.mult:
                key = round(float(map_bpm), 3)
                if key not in grids:
                    grids[key] = Grid(music, map_bpm, g.bpm, g.beats)
                return grids[key]
            return g
    return Grid(music, map_bpm)


# ---- off-time blocks ----

OFF_PLACE = 0.4      # a level built from the audio whose block moments sit this share or more on the half beats (or
#                      the thirds) of the music's beat, more than on its beats, was built on a beat that far off the
#                      music's: of the library's levels built before the beat model, the easiest generated levels of
#                      7 songs had 53-97% of their blocks on the half beats and 1 song's 53% on the thirds; built on the
#                      music's beat, none had more than 36% on its half beats or 36% on its thirds (a 6/8 song)
OFF_PLACE_MIN = 40   # (judged on a level with this many block moments or more)


def beat_place(times, beats) -> tuple[float, float, float]:
    """Of the block moments `times` inside the beat `beats` (beat times): the shares on its beats, on its
    half beats and on its thirds (within 0.12, 0.12 and 0.08 of a beat)."""
    g = np.asarray(beats, dtype=float)
    ts = moments(times)
    if len(g) < 8 or not len(ts):
        return 0.0, 0.0, 0.0
    j = np.searchsorted(g, ts)
    ok = (j >= 1) & (j < len(g))
    if not ok.any():
        return 0.0, 0.0, 0.0
    fr = (ts[ok] - g[j[ok] - 1]) / np.maximum(g[j[ok]] - g[j[ok] - 1], 1e-9)
    return (float(np.mean(np.minimum(fr, 1 - fr) < 0.12)), float(np.mean(np.abs(fr - 0.5) < 0.12)),
            float(np.mean(np.minimum(np.abs(fr - 1 / 3), np.abs(fr - 2 / 3)) < 0.08)))


def off_place(times, grid: "Grid") -> str | None:
    """A level built from the audio whose blocks as a whole sit off the music's beat (beat_place on the
    grid check.py judges by, on the beat model's beats when it heard the song): its problem, naming where
    they sit; None when they sit on the beat, and for a grid not trusted or at another multiple of the
    mapped beat (a map at twice the tracked tempo has every other beat on the tracked half beats)."""
    if not grid.trusted or grid.mult != 1 or len(moments(times)) < OFF_PLACE_MIN:
        return None
    on, half, third = beat_place(times, grid.beats)
    for share, where, how in ((half, "half beats", "half a beat"), (third, "thirds", "a third of a beat")):
        if share >= OFF_PLACE and share > on:
            return (f"its blocks sit on the {where} of the music's beat ({share:.0%} of them, {on:.0%} on the "
                    f"beats): it was built on a beat {how} off the music's, and so was every level built with it; "
                    "build them again (with the beat model installed, beat_model.py, the build puts the beat on "
                    "the music's)")
    return None


def moments(times) -> np.ndarray:
    """The distinct block moments (s), sorted."""
    return np.unique(np.round(np.asarray(list(times), dtype=float), 4))


def cut_times(notes) -> list[float]:
    """When the level's swings cut their first block: each hand's blocks within metrics.SWING_MERGE_S
    of the one before are cut by the same swing (a stack, a slider's dots trailing a hair after its
    arrow), and only its first block has to be on the sound. What the music is judged against."""
    from metrics import SWING_MERGE_S
    out = []
    for c in (0, 1):
        last = None
        for n in sorted((n for n in notes if n.c == c), key=lambda n: n.t):
            if last is None or n.t - last > SWING_MERGE_S:
                out.append(n.t)
            last = n.t
    return out


def steady(T: np.ndarray, k: int, spb: float, grid: Grid, dev: np.ndarray) -> bool:
    """Moment k on the grid inside a steady run: the same gap before and after it, a quarter,
    third, half or whole mapped beat (runs and streams go on through a quiet note)."""
    if k == 0 or k + 1 >= len(T) or (grid.trusted and dev[k] > ODD_S):
        return False
    a, b = T[k] - T[k - 1], T[k + 1] - T[k]
    if abs(a - b) > STEADY_S:
        return False
    return any(abs(a - spb * f) <= STEADY_S for f in STEADY_FRACS)


def off_time(times, music: Music, grid: Grid, spb: float, tails=()) -> list[dict]:
    """Block moments off the music: [{"t", "kind": "silent" | "offbeat", "sound_ms", "beat_ms"}].
    times: the level's block times (s); spb: seconds per mapped beat; tails: times where an arc lands."""
    T = moments(times)
    if not len(T) or not len(music.onsets):
        return []
    near = music.nearest(T)
    dist = np.abs(near - T)
    # (how clear the sound under a block is: the nearest sound of the mix or the voice when one is near
    # enough; only a part's hit the mix buries there is faint)
    near_c = music.nearest(T, music.clear_onsets) if len(music.clear_onsets) else np.full(len(T), np.inf)
    dev = grid.dev(T) if grid.trusted else np.zeros(len(T))
    tails = np.asarray(sorted(tails), dtype=float)
    vdist = np.abs(music.nearest(T, music.voice_onsets) - T) if len(music.voice_onsets) else np.full(len(T), np.inf)
    out = []
    for k, t in enumerate(T):
        rec = {"t": float(t), "sound_ms": round(1000 * float(dist[k])), "beat_ms": round(1000 * float(dev[k]))}
        tail = len(tails) and float(np.min(np.abs(tails - t))) < 0.003
        if dist[k] > SILENT_S:
            if tail:                                       # (an arc lands where its note ends: on the beat will do)
                if grid.trusted and dev[k] > ODD_S:
                    out.append({**rec, "kind": "offbeat"})
                continue
            if not steady(T, k, spb, grid, dev):
                out.append({**rec, "kind": "silent"})
            continue
        # (only a part's hit the mix buries near: faint; a block on it counts when it is on the beat)
        clear = music.salience(float(near_c[k])) if abs(float(near_c[k]) - float(t)) <= SILENT_S else 0.0
        if grid.trusted and dev[k] > ODD_S and vdist[k] > VOICE_S and clear < KEEP_PCT:
            out.append({**rec, "kind": "offbeat"})
    return out


def for_build(a, beats) -> tuple[Music, Grid]:
    """The song builder's music and grid: its own analysis (with the voice and parts it separated) and the
    grid check.py judges the blocks' timing on, the beat tracked from the recording, split as finely
    as the build's beats (a level added to a mapped song can be built on the mapper's grid, which
    may sit a little off the tracked beat: the blocks are still judged as check.py will judge them).
    Kept on the analysis so every build of the song reuses them."""
    beats = np.asarray(beats, dtype=float)
    key = (len(beats), round(float(beats[0]), 4) if len(beats) else 0.0, round(float(beats[-1]), 4) if len(beats) else 0.0)
    hit = getattr(a, "_timing_for_build", None)
    starts = shout_starts(a)
    if hit is not None and hit[0] == key and hit[1].voice is getattr(getattr(a, "voice", None), "a", None) \
            and hit[1].parts is getattr(a, "parts", None) and np.array_equal(hit[3], starts):
        return hit[1], hit[2]
    music = Music(a, getattr(getattr(a, "voice", None), "a", None), getattr(a, "parts", None), starts)
    bpm = 60.0 / float(np.median(np.diff(beats))) if len(beats) > 1 else 120.0
    tracked = getattr(a, "_tracked_beat", None)
    if tracked is None:
        tracked = a._tracked_beat = tracked_beat(a, getattr(a, "src", None))
    grid = Grid(music, bpm, tracked[0], tracked[1])
    a._timing_for_build = (key, music, grid, starts)
    return music, grid


def clear_sound(t: float, music: Music, grid: Grid) -> bool:
    """A block on the sound at t is in time: on the beat (or no trusted grid), on a clear sound, or on
    a syllable the voice attacks (the off_time rule for a block on a sound)."""
    if not grid.trusted or float(grid.dev(t)[0]) <= ODD_S:
        return True
    if len(music.voice_onsets) and float(np.min(np.abs(music.voice_onsets - t))) <= VOICE_S:
        return True
    # (the sound of the mix or the voice there, as off_time judges a block on it: a part's hit the mix
    # buries, with none of those near, is faint)
    c = float(music.nearest(t, music.clear_onsets)[0]) if len(music.clear_onsets) else float("inf")
    return abs(c - t) <= SILENT_S and music.salience(c) >= KEEP_PCT


MOVE_S = 0.2           # an off-time block moves at most this far (and a quarter of the mapped beat) onto a sound in time
TAIL_SNAP_S = 0.07     # an arc's landing block (or a first block) off the beat snaps onto it this far at most
MIN_GAP_S = 0.07       # a moved block keeps this far from the block moments before and after it
REACH_S = 0.25         # the second look (fix_options) reaches this far


def plan_fixes(times, music: Music, grid: Grid, spb: float, tails=(), heads=()) -> tuple[dict, set, dict]:
    """How to put the off-time moments of a level made from the audio right:
    (moves {moment: new time}, drops {moment}, why {moment: kind}), moments in seconds as
    moments() gives them. A moment moves onto the nearest sound within MOVE_S (and a quarter of the
    mapped beat) that is in time by clear_sound (one on the beat first; a clear hit or a syllable
    the voice attacks off the beat will do), never past or closer than MIN_GAP_S to the moments
    around it; with none it goes. An arc's landing block (tails) only snaps onto the beat, and an
    arc's or chain's first block (heads) is never taken out (snapped onto the beat when it is off it)."""
    T = moments(times)
    bad = {o["t"]: o["kind"] for o in off_time(T, music, grid, spb, tails)}
    tails = np.asarray(sorted(tails), dtype=float)
    heads = np.asarray(sorted(heads), dtype=float)
    on = music.onsets
    moves, drops, why = {}, set(), {}

    def near(arr, t):
        return len(arr) and float(np.min(np.abs(arr - t))) < 0.003

    for k, t in enumerate(T):
        t = float(t)
        kind = bad.get(t)
        if kind is None:
            continue
        why[t] = kind
        prev_t = -1e9
        for j in range(k - 1, -1, -1):
            if float(T[j]) not in drops:
                prev_t = moves.get(float(T[j]), float(T[j]))
                break
        next_t = float(T[k + 1]) if k + 1 < len(T) else 1e9
        lo, hi = prev_t + MIN_GAP_S, next_t - MIN_GAP_S
        snaps = [p for p in grid.points(t - TAIL_SNAP_S, t + TAIL_SNAP_S) if lo <= p <= hi] if grid.trusted else []
        if near(tails, t):                                 # (an arc's end: onto the beat, never taken out)
            if snaps:
                moves[t] = float(min(snaps, key=lambda p: abs(p - t)))
            continue
        lim = min(MOVE_S, 0.25 * spb)
        # a sound near that is in time by the same rule (on the beat, clear, or a syllable the voice
        # attacks; with no trusted grid, any sound), one on the beat first
        cands = [float(s) for s in on[(on >= t - lim) & (on <= t + lim)]
                 if lo <= s <= hi and abs(s - t) > 1e-4 and clear_sound(float(s), music, grid)]
        on_beat = [s for s in cands if grid.trusted and float(grid.dev(s)[0]) <= ODD_S]
        if cands:
            moves[t] = min(on_beat or cands, key=lambda s: abs(s - t))
        elif near(heads, t):
            if snaps and kind == "offbeat":
                moves[t] = float(min(snaps, key=lambda p: abs(p - t)))
        else:
            drops.add(t)
    return moves, drops, why


def fix_options(t: float, times, music: Music, grid: Grid, tails=(), heads=()) -> list:
    """Every way to put the off-time moment t right, smallest change first, for a moment plan_fixes'
    way leaves off time (it had none, or it would add a mark): onto a sound in time by clear_sound,
    or onto a grid point (a quarter or third of the mapped beat) with a sound within SILENT_S (in
    time by off_time's rule), up to REACH_S away and never closer than MIN_GAP_S to the moments
    around it; last, taking it out (None), unless it is an arc's landing block (tails) or an arc's or
    chain's first block (heads)."""
    T = moments(times)
    if not len(T):
        return []
    k = int(np.argmin(np.abs(T - t)))
    lo = float(T[k - 1]) + MIN_GAP_S if k > 0 else -1e9
    hi = float(T[k + 1]) - MIN_GAP_S if k + 1 < len(T) else 1e9
    on = music.onsets
    opts = {}
    for s in on[(on >= t - REACH_S) & (on <= t + REACH_S)]:
        s = float(s)
        if lo <= s <= hi and abs(s - t) > 1e-3 and clear_sound(s, music, grid):
            opts[round(s, 4)] = s
    if grid.trusted and len(on):
        for p in grid.points(t - REACH_S, t + REACH_S):
            if lo <= p <= hi and abs(p - t) > 1e-3 and abs(float(music.nearest(p)[0]) - p) <= SILENT_S:
                opts.setdefault(round(p, 4), p)
    out: list = sorted(opts.values(), key=lambda x: abs(x - t))

    def near(arr) -> bool:
        arr = np.asarray(list(arr), dtype=float)
        return bool(len(arr)) and float(np.min(np.abs(arr - t))) < 0.003
    if not near(tails) and not near(heads):
        out.append(None)
    return out


# ---- drift ----

def _scores(music: Music, times: np.ndarray, lags: np.ndarray) -> np.ndarray:
    return music.at(times[None, :] + lags[:, None]).mean(axis=1)


def best_lag(music: Music, times: np.ndarray, max_lag: float = MAX_LAG_S, penalty: float = 0.10) -> float:
    lags = np.arange(-max_lag, max_lag + 1e-9, 0.001)
    sc = _scores(music, times, lags) * (1.0 - penalty * np.abs(lags) / max_lag)
    return float(lags[int(np.argmax(sc))])


def lag_curve(music: Music, times: np.ndarray, win: float, step: float = 1.0) -> list[dict]:
    """Per window (win s, every step s): the lag that fits best, how much it stands out, and
    whether it is trusted (stands out, and is not at the range's edge)."""
    lags = np.arange(-MAX_LAG_S, MAX_LAG_S + 1e-9, LAG_STEP_S)
    pen = 1.0 - 0.10 * np.abs(lags) / MAX_LAG_S
    out = []
    t = float(times[0]) if len(times) else 0.0
    end = float(times[-1]) if len(times) else -1.0
    while t <= end:
        sel = times[(times >= t) & (times < t + win)]
        if len(sel) >= MIN_MOMENTS:
            sc = _scores(music, sel, lags)
            i = int(np.argmax(sc * pen))
            conf = float((sc[i] - np.median(sc)) / (sc.std() + 1e-9))
            out.append({"t": t + win / 2, "lag": float(lags[i]), "conf": conf,
                        "ok": bool(conf >= CONF and 0 < i < len(lags) - 1)})
        t += step
    return out


def _runs(music: Music, T: np.ndarray, cv: list[dict], whole: float, win: float) -> list[dict]:
    """Stretches lagging RUN_LAG_S or more off the level's own lag: found on the window curve, their
    lag measured on all their blocks at once, their first and last block found by trying each block
    near the window edges as the edge and keeping the one where the neighbourhood fits best."""
    if not cv:
        return []
    lagv = np.array([c["lag"] for c in cv])
    okv = np.array([c["ok"] for c in cv])
    if len(lagv) >= 3:                                     # (a 3-window median: one odd window is no stretch)
        sm = lagv.copy()
        sm[1:-1] = np.median(np.stack([lagv[:-2], lagv[1:-1], lagv[2:]]), axis=0)
        lagv = sm
    off = okv & (np.abs(lagv - whole) >= RUN_LAG_S)
    runs, i = [], 0
    while i < len(cv):
        if off[i]:
            s = np.sign(lagv[i] - whole)
            j = i
            while j + 1 < len(cv) and off[j + 1] and np.sign(lagv[j + 1] - whole) == s:
                j += 1
            if j - i + 1 >= RUN_WINDOWS:
                runs.append((cv[i]["t"], cv[j]["t"]))
            i = j + 1
        else:
            i += 1
    merged: list = []                                      # (pieces of one stretch split by an odd window)
    for c0, c1 in runs:
        if merged and c0 - merged[-1][1] <= win:
            merged[-1] = (merged[-1][0], max(merged[-1][1], c1))
        else:
            merged.append((c0, c1))

    def edge(lo: float, hi: float, lag: float, first: bool) -> float | None:
        cand = T[(T >= lo) & (T <= hi)]
        ctx = T[(T >= lo - win) & (T <= hi + win)]
        best, bt = -1e9, None
        for e in cand:
            sh = np.where(ctx >= e, lag, 0.0) if first else np.where(ctx <= e, lag, 0.0)
            v = float(music.at(ctx + whole + sh).mean())
            if v > best:
                best, bt = v, float(e)
        return bt

    out = []
    for c0, c1 in merged:
        inner = T[(T >= c0) & (T <= c1)]
        if len(inner) < MIN_MOMENTS:
            continue
        lag = best_lag(music, inner) - whole
        if abs(lag) < RUN_LAG_S:
            continue
        t0, t1 = edge(c0 - win, c0 + win, lag, True), edge(c1 - win, c1 + win, lag, False)
        if t0 is None or t1 is None or t1 - t0 < MIN_SPAN_S:
            continue
        sel = T[(T >= t0) & (T <= t1)]
        if len(sel) < MIN_MOMENTS:
            continue
        lag = best_lag(music, sel) - whole
        if abs(lag) >= RUN_LAG_S:
            out.append({"t0": t0, "t1": t1, "lag": lag})
    final: list = []                                       # (refined edges that meet: one stretch)
    for r in out:
        if final and r["t0"] <= final[-1]["t1"] + 0.5 and abs(r["lag"] - final[-1]["lag"]) < AGREE_S:
            a = final[-1]
            a["t1"] = max(a["t1"], r["t1"])
            a["lag"] = best_lag(music, T[(T >= a["t0"]) & (T <= a["t1"])]) - whole
        elif final and r["t0"] <= final[-1]["t1"]:
            r["t0"] = final[-1]["t1"] + 1e-3                # (never two corrections on one block)
            final.append(r)
        else:
            final.append(r)
    return final


def agree(a: float, b: float, floor: float) -> float | None:
    """What two measures agree on: their mean when within AGREE_S of each other, else the smaller;
    None when they point different ways or either is under `floor`."""
    if np.sign(a) != np.sign(b) or min(abs(a), abs(b)) < floor:
        return None
    return float((a + b) / 2 if abs(a - b) <= AGREE_S else np.sign(a) * min(abs(a), abs(b)))


def drift(times, music: Music, grid: Grid) -> dict:
    """How far a level's blocks are off the music, where both measures agree:
    {"whole": s or None, "stretches": [{"t0", "t1", "lag"}], "measured": bool}. Lags in seconds,
    + = the blocks come early (the music comes after them), - = late. "whole" is measured from
    BIAS_S; a stretch's lag from the rest of the level."""
    T = moments(times)
    res = {"whole": None, "stretches": [], "measured": False}
    if len(T) < 2 * MIN_MOMENTS or not grid.trusted:
        return res
    res["measured"] = True
    lags = np.arange(-WHOLE_MAX_LAG_S, WHOLE_MAX_LAG_S + 1e-9, 0.001)
    whole = float(lags[int(np.argmax(_scores(music, T, lags)))])
    dv = grid.signed(T)
    res["whole"] = agree(whole - BIAS_S, float(np.median(dv)) - BIAS_S, WHOLE_MIN_S)
    dur = max(1.0, float(T[-1] - T[0]))
    win = float(np.clip(WINDOW_CUBES / (len(T) / dur), 6.0, 16.0))
    for r in _runs(music, T, lag_curve(music, T, win), whole, win):
        sel = (T >= r["t0"]) & (T <= r["t1"])
        if sel.sum() < MIN_MOMENTS:
            continue
        rest = dv[~sel]
        b = float(np.median(dv[sel]) - (np.median(rest) if len(rest) >= MIN_MOMENTS else BIAS_S))
        c = agree(r["lag"], b, STRETCH_MIN_S)
        if c is not None:
            res["stretches"].append({"t0": round(r["t0"], 3), "t1": round(r["t1"], 3), "lag": round(c, 4)})
    return res


# ---- which levels keep whose timing ----

def timing_sources(levels: list) -> dict:
    """id(level) -> the denser level whose block moments it shares (SHARE of its moments within
    6 ms: a level thinned from it, or the same mapper's): the one it shares the most with, then a
    human-made one, then the densest."""
    tm = {id(lv): moments(n.t for n in lv.notes) for lv in levels}
    out = {}
    for lv in levels:
        mine = tm[id(lv)]
        if len(mine) < MIN_MOMENTS:
            continue
        best, best_key = None, None
        for o in levels:
            theirs = tm[id(o)]
            if o is lv or len(theirs) <= len(mine) or (o.generated and not lv.generated):
                continue
            i = np.clip(np.searchsorted(theirs, mine), 1, len(theirs) - 1)
            d = np.minimum(np.abs(theirs[i - 1] - mine), np.abs(theirs[i] - mine))
            share = float(np.mean(d < 0.006))
            key = (round(share, 2), not o.generated, len(theirs))
            if share >= SHARE and (best_key is None or key > best_key):
                best, best_key = o, key
        if best is not None:
            out[id(lv)] = best
    return out


def human_timed(levels: list) -> set:
    """ids of the levels whose timing is a human mapper's: human-made ones, and generated ones that
    share a human-timed level's moments (thinned from it)."""
    src = timing_sources(levels)
    out = {id(lv) for lv in levels if not lv.generated}
    changed = True
    while changed:
        changed = False
        for lv in levels:
            s = src.get(id(lv))
            if id(lv) not in out and s is not None and id(s) in out:
                out.add(id(lv))
                changed = True
    return out


def arc_tail_times(lvl) -> list[float]:
    """Times (s) of the blocks arcs land on (matched by colour and beat, within 2/1000 of a beat as check.py
    matches an arc's ends; until 1.9.1 by the beat rounded to 3 places: a tail across a rounding edge from
    its block was not found)."""
    import bisect

    from bsmap import arc_ends
    by: dict[int, list] = {}
    for n in lvl.notes:
        by.setdefault(n.c, []).append((n.b, n.t))
    for v in by.values():
        v.sort()
    out = []
    for _, c, tb in arc_ends(lvl.raw) if lvl.raw else []:
        rows = by.get(c, [])
        i = bisect.bisect_left(rows, (tb - 2e-3,))
        near = [r for r in rows[i:i + 8] if abs(r[0] - tb) < 2e-3]
        if near:
            out.append(min(near, key=lambda r: abs(r[0] - tb))[1])
    return out


def spb_of(song) -> float:
    return 60.0 / song.bpm if song.bpm else 0.5


def describe_lag(lag: float) -> str:
    ms = round(abs(lag) * 1000)
    return f"about {ms} ms {'early' if lag > 0 else 'late'}"


def mmss(t: float) -> str:
    t = round(t, 1)                                 # (rounded first: until 1.9.1 59.96 s read "0:60.0")
    return f"{int(t // 60)}:{t % 60:04.1f}"
