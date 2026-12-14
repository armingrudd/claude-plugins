"""A song's lights, made for the environment it is played in, from its music.

Each of the game's environments has lights of its own (references/environment-lights.json, read
from the game): the older ones are lit only by basic light events, each event type one set of
lights (the left lasers, the rings, the track, a logo...); the newer ones mostly by light groups
(event box groups), where an event lights a group's elements all at once or one after another,
and turns them. Writing the same events for every environment leaves most of a newer one dark and
switches odd things in some older ones (rain, a mode, a character), so the lights are made from
what the song's environment has, by the BSMG wiki's lighting guides (references/mapping-wiki.md,
"Lights"):

- every kind of light follows one part of the music and keeps it, never the cuts (lights that
  copy the blocks are a "lightmap"): the centre or track lights the kick and the bass, the rings
  and the other shapes the drums, the back lasers the snare and the other hard hits, the left
  lasers the voice and the right lasers the instruments' melody, so the two sides are seldom in
  step (where no one sings, the left lasers take the melody and the right ones the snare; with no
  notes at all, the drums take turns on the two sides). The parts come from the song's separated
  voice, drums, bass and other instruments where it has them, else from the bands of the mixed song;
- a light comes on clearly where its sound starts and fades where it ends, the same way for each
  part (a drum hit fades in its part's time, a bit sooner off the beat; a held note holds, then
  fades; a note sung on from the one before glides), never exactly halfway to its next sound, and
  no light is struck again sooner than a quarter of a beat after its last strike (no strobes);
- the laser speed follows the notes the lasers show: slow for long or high notes, fast for short
  ones, still for staccato ones and for closed hi-hats;
- the song falls into sections by how loud its bars are (calm, building, loud, peak; the bars from
  the music's bar line, as the blocks count them), each with its
  style: a calm part lights only its strong sounds, a building or loud part nearly every one, a
  peak its key sounds, brighter. Each section has a dominant colour (the voice, the kick, the
  drums, the scene) with the other as the accent (the melody, the snares); the next section takes
  the other colour, and a long loud one swaps it every eight bars;
- before a drop (a loud section right after a calm one) the lasers wind up and every light goes
  dark for a beat (only dim while bombs are in view: never dark when bombs come); the drop strikes
  every light, from the back to the front a sixteenth of a beat apart, white where the environment
  has white, and the rings spin and zoom; the strongest kicks of a peak flash white; the peaks
  switch to the boost colours;
- in the newer environments, the elements that aim at the player or over the track, that stay
  invisible until scaled up, that keep their own colour or that fill the view are left dark and
  still (each environment's "care" in environment-lights.json), and the voice goes to the element
  made for it where there is one; every light group starts dark (and turned home) at the song's
  start; the lights that turn sway with the sections, wind up before a drop, and always swing back
  (no one-way spins);
- the lights come up with the music; the final hit (the last cut) flashes every light, which then
  fade out (nothing lights up again), and they go out, the turning lights back where they started.

Event types an environment uses for something other than light (rain, a laser mode, a character,
tower heights, the old rotation events) are never written. The v2 format has no light groups, no
white and no transitions, so a v2 song keeps to basic events (look.py gives it an older
environment). make() plans the show in seconds; the writers put it on the song's beats.
"""
from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np

REF_PATH = Path(__file__).resolve().parent.parent / "references" / "environment-lights.json"

LEVEL_BRIGHT = (0.55, 0.8, 1.0, 1.2)      # a light's brightness by section level (calm, building, loud, peak)
SCENE_BRIGHT = (0.25, 0.4, 0.55, 0.7)     # the steady lights of the scene
SWAY_DEG = (0.0, 20.0, 35.0, 50.0)        # how far the turning lights sway, by section level
OUT_BEATS = 4                              # the lights go out this many beats after the last cut
MAX_ROTATING = 6                           # light groups that sway, at most
MAX_SIDE_GROUPS = 2                        # light groups per side for the voice and the melody
MIN_STRIKE = 0.25                          # beats: no light is struck again sooner (the wiki: no strobe past 1/16)
DECAY = {"kick": 0.75, "drums": 0.4, "snare": 0.6, "drop": 1.0}   # beats a hit's light fades in, by part
OFFBEAT = 1.0 / 16                         # beats: a hit off the beat fades this much sooner
TAIL = 0.5                                 # beats a note's light fades in after the note ends
BLACKOUT = 1.0                             # beats of darkness before a drop
WINDUP = 8                                 # beats the lasers wind up before a drop's dark beat
STAGGER = 1.0 / 16                         # beats between a drop's lights, from the back to the front
BOMB_SIGHT_S = 1.2                         # a bomb is in view about this long before it comes
DIM = 0.3                                  # the glow a drop's dark beat keeps while bombs are in view
DROP_EVERY = 64                            # beats: drops at least this far apart (the biggest first)
DROP_RATIO = 1.5                           # a section this much louder than the one before: a big entrance
DROP_RISE = 1.18                           # a loud section this much louder than the one before: a drop
# per section level (calm, building, loud, peak): the least strength of a sound (its rank among its
# part's sounds in the section, 0..1) that the lights show: a calm part only its strong sounds, a
# building or loud part nearly every one, a peak its key sounds
SHOW_FROM = {"kick": (0.6, 0.35, 0.2, 0.45), "drums": (0.75, 0.45, 0.3, 0.55),
             "snare": (0.93, 0.78, 0.72, 0.75), "melody": (0.6, 0.4, 0.3, 0.45)}
WEAK = 0.2                                 # a hit weaker than this (of the song's strongest) is no sound to light

# words that mark an environment track as no light, whatever its toolbar says
_NOT_LIGHT = {"video", "alpha", "mask", "gradient", "displacement", "noise", "iridescence", "scratches", "switch",
              "strength", "transforms", "movement", "scale", "offset"}
_LASER = {"laser", "lasers", "beam", "beams", "spot", "spots", "spotlight", "spotlights", "projector", "projectors",
          "rays", "lashers", "flags", "sunbeams"}
_SHAPE = {"ring", "rings", "circle", "circles", "square", "squares", "arc", "arcs", "tunnel", "tunnels", "triangle",
          "chevron", "cones", "diamond", "spheres", "cubes", "corners", "lines", "heart", "teeth", "radial", "rainbow",
          "gate", "spike"}
_SCENE = {"floor", "runway", "lane", "lanes", "track", "platform", "player", "players", "stands", "spectrogram",
          "spectrograms", "window", "windows", "buildings", "building", "mountain", "mountains", "sky", "background",
          "ambient", "particles", "dust", "water", "aurora", "moon", "sun", "fire", "display", "screens", "house",
          "houses", "roofs", "roof", "pillar", "pillars", "towers", "tower", "logo", "logos", "stage", "stairs", "panels",
          "trains", "vinyls", "speaker", "silhouette", "contour", "face", "eyes", "strings", "column", "columns",
          "underground", "environment", "door", "ceiling", "goal", "field", "castle", "interior", "bloom", "cherry"}
# the track and centre lights (the kick's, as the wiki has it)
_TRACK = {"runway", "track", "lane", "lanes", "floor", "chevron", "center", "centre", "centerpiece", "stage", "platform"}

_ENVS: dict | None = None


def environments() -> dict:
    """The game's environments by the name maps use, with their lights."""
    global _ENVS
    if _ENVS is None:
        _ENVS = json.loads(REF_PATH.read_text(encoding="utf-8"))["environments"]
    return _ENVS


def _key(s) -> str:
    return "".join(ch for ch in str(s or "").lower() if ch.isalnum())


def spec(env: str | None) -> dict:
    """An environment's lights (with its map name as "id"); the default environment's when unknown."""
    envs = environments()
    if env in envs:
        return {**envs[env], "id": env}
    k = _key(env)
    for n, v in envs.items():
        if k and k in (_key(n), _key(n.removesuffix("Environment")), _key(v.get("name"))):
            return {**v, "id": n}
    return {**envs["DefaultEnvironment"], "id": "DefaultEnvironment"}


def has_groups(env: str | None) -> bool:
    """Whether the environment is lit mostly by light groups (the v2 format cannot light it)."""
    return bool(spec(env)["groups"])


def _words(name: str) -> list[str]:
    return re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name)).lower())


def _side(name: str) -> str:
    w = set(_words(name))
    left, right = bool(w & {"left", "l"}), bool(w & {"right", "r"})
    return "L" if left and not right else "R" if right and not left else "C"


def _kind(name: str) -> str:
    w = set(_words(name))
    return "laser" if w & _LASER else "shape" if w & _SHAPE else "scene" if w & _SCENE else "other"


# ---------------------------------------------------------------------------
# the show
# ---------------------------------------------------------------------------
@dataclass
class Cue:
    """One event box group: a light group's events from `t` (seconds) on, each (offset in beats, ...).
    Colour events: (offset, "on" | "to" | "hold", colour 0 left / 1 right / 2 white, brightness);
    rotation events: (offset, easing -1 instant / 3 in and out, degrees, way: 0 the short way, 1 up
    (clockwise), 2 down (counter-clockwise))."""
    t: float
    g: int
    kind: str                      # "color" or "rotation"
    events: list
    w: float = 0.0                 # beats from the first element's first event to the last element's last (a wave)
    reverse: bool = False
    dist: float = 0.0              # brightness (colour) or degrees (rotation) from the first element to the last
    axis: int = 0                  # rotation: 0 x, 1 y, 2 z


@dataclass
class Show:
    env: str
    basic: list = field(default_factory=list)      # (seconds, type, value, brightness)
    boost: list = field(default_factory=list)      # (seconds, on)
    cues: list = field(default_factory=list)       # Cue
    info: dict = field(default_factory=dict)       # what the lights follow, the drops (for the report)

    def basic_events(self, to_beat) -> list[dict]:
        """The basic light events as v2-style dicts (_time in beats, _floatValue the brightness)."""
        return [{"_time": round(float(to_beat(t)), 4), "_type": typ, "_value": v, "_floatValue": round(f, 3)}
                for t, typ, v, f in sorted(self.basic, key=lambda e: (e[0], e[1]))]


# ---------------------------------------------------------------------------
# the music: the parts the lights follow
# ---------------------------------------------------------------------------
@dataclass
class _Snd:
    """A sound the lights follow: where it starts and ends (seconds), how strong it is (a hit: of the
    song's strongest in its band, 0..1; a sung or played note: how loud), its pitch (MIDI, or None)
    and whether it is sung or played on from the note before, with no breath between."""
    t: float
    end: float
    s: float
    pitch: float | None = None
    joined: bool = False


def _peaks(x, hop: float, spacing_s: float) -> tuple[np.ndarray, np.ndarray]:
    """The hits in a per-frame onset strength: each the strongest within spacing_s / 2 of it, standing
    out of the second around it; with their strength (of the song's strongest)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return np.zeros(0), np.zeros(0)
    top = float(np.percentile(x, 99.5)) or 1.0
    w = max(1, int(round(spacing_s / 2 / hop)))
    pad = np.pad(x, (w, w), mode="edge")
    mx = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1).max(axis=1)
    k = max(1, int(0.5 / hop))
    avg = np.convolve(x, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    idx = np.where((x >= mx) & (x > avg + 0.05 * top) & (x > 0.12 * top))[0]
    keep, last = [], -10 ** 9
    for i in idx:                                          # (a flat top: its first frame)
        if i - last > w:
            keep.append(int(i))
            last = i
    idx = np.asarray(keep, dtype=int)
    return idx * hop, np.minimum(1.0, x[idx] / top)


def _near(t: np.ndarray, ref, tol: float) -> np.ndarray:
    """Which of the times `t` lie within `tol` of one of `ref`."""
    ref = np.sort(np.asarray(ref, dtype=float))
    t = np.asarray(t, dtype=float)
    if not len(ref) or not len(t):
        return np.zeros(len(t), dtype=bool)
    j = np.searchsorted(ref, t)
    lo, hi = ref[np.clip(j - 1, 0, len(ref) - 1)], ref[np.clip(j, 0, len(ref) - 1)]
    return np.minimum(np.abs(t - lo), np.abs(hi - t)) <= tol


def _notes(lst) -> list[_Snd]:
    out = []
    for n in lst or []:
        t = float(n["t"])
        p = n.get("pitch")
        out.append(_Snd(t, max(t, float(n.get("end", t))), float(min(1.2, max(0.0, n.get("strength", 1.0)))),
                        None if p is None or not np.isfinite(p) else float(p), bool(n.get("joined"))))
    return sorted(out, key=lambda x: x.t)


def _streams(a, spb: float) -> dict:
    """The parts of the music the lights follow, each a list of _Snd in time order: "kick" (the hits
    of the bass band: the kick drum and the bass), "drums" (the hits above it: snare, claps, hi-hats,
    cymbals; with the song's parts separated, only where its drums play), "voice" (the separated
    voice's sung notes), "lead" (a lead instrument's notes where nobody sings: lead.py) and "melody"
    (the other instruments' notes; without separated parts, the notes the mixed song holds that the
    voice does not sing). Worked out once for the song (and kept with its audio)."""
    key = (round(float(spb), 6), id(getattr(a, "voice", None)), id(getattr(a, "lead", None)),
           id(getattr(a, "parts", None)))
    got = getattr(a, "_light_parts", None)
    if got is not None and got[0] == key:
        return got[1]
    hop = float(a.hop_s)
    parts = getattr(a, "parts", None) or {}
    low, high = np.asarray(a.flux_low, dtype=float), np.asarray(a.flux_high, dtype=float)

    def band(x, ts):                                       # (a band's strongest within two frames of each time)
        idx = np.clip(np.round(np.asarray(ts) / hop).astype(int), 0, len(x) - 1)
        return np.array([x[max(0, i - 2):i + 3].max() for i in idx]) if len(idx) else np.zeros(0)
    t, v = _peaks(low, hop, 0.25 * spb)
    keep = band(low, t) >= band(high, t)                   # (a kick or a bass note: more below 150 Hz than above)
    kick = [_Snd(float(x), float(x), float(s)) for x, s in zip(t[keep], v[keep])]
    t, v = _peaks(high, hop, 0.2 * spb)
    keep = band(high, t) >= 0.5 * band(low, t)             # (a snare, a clap, a hi-hat or a cymbal, not a kick's click)
    drums_part = parts.get("drums")
    if drums_part is not None and len(getattr(drums_part, "onsets", [])):
        keep &= _near(t, drums_part.onsets, 0.05)          # (not a voice's or a guitar's attack)
    t, v = t[keep], v[keep]
    drums = [_Snd(float(x), float(x), float(s)) for x, s in zip(t, v)]
    voice = _notes(getattr(getattr(a, "voice", None), "notes", None))
    lead = _notes(getattr(getattr(a, "lead", None), "notes", None))
    melody = []
    other = parts.get("other")
    if other is not None and len(getattr(other, "onsets", [])):
        on = np.sort(np.asarray(other.onsets, dtype=float))
        l0 = np.array([n.t - 0.05 for n in lead])
        l1 = np.array([n.end for n in lead])
        for j, x in enumerate(on):
            i = int(np.searchsorted(l0, x, side="right")) - 1
            if i >= 0 and x <= l1[i]:
                continue                                   # (the lead's own note)
            nxt = float(on[j + 1]) if j + 1 < len(on) else x + 2 * spb
            melody.append(_Snd(float(x), float(min(nxt, x + 2 * spb)), float(other.strength(float(x)))))
    elif not parts:
        sig = getattr(a, "sing_mix", None) if voice else getattr(a, "sing", None)
        if sig is not None and len(sig):
            t, v = _peaks(sig, hop, 0.25 * spb)
            if voice:
                keep = ~_near(t, [n.t for n in voice], 0.08)      # (the voice's own notes)
                t, v = t[keep], v[keep]
            ton = getattr(a, "tonal", None)
            for j in range(len(t)):
                x = float(t[j])
                end = min(float(t[j + 1]) if j + 1 < len(t) else x + 2 * spb, x + 2 * spb)
                if ton is not None:                        # (the note ends where the tone stops holding)
                    f0 = a.frame(x) + 3
                    stop = np.where(np.asarray(ton[f0:a.frame(end) + 1]) < 0.35)[0]
                    if len(stop):
                        end = max(x + spb / 8, (f0 + int(stop[0])) * hop)
                melody.append(_Snd(x, end, float(v[j])))
    st = {"kick": kick, "drums": drums, "voice": voice, "lead": lead, "melody": melody}
    try:
        a._light_parts = (key, st)
    except AttributeError:
        pass
    return st


# ---------------------------------------------------------------------------
# the plan: sections, colours, drops
# ---------------------------------------------------------------------------
@dataclass
class _Bar:
    t0: float
    t1: float
    level: int
    colour: int                    # the bar's dominant colour (the other is its accent)
    k: int                         # the bar's number within its section
    beats: list
    si: int = 0                    # its section
    one: float | None = None       # its beat 1 (t0 but in a first bar that holds the music's pickup)


@dataclass
class _Plan:
    spb: float
    bars: list
    sections: list                 # (t0, t1, level, colour)
    start: float                   # the music comes in
    last: float                    # the last cut
    end: float                     # the final hit (the last cut): every light flashes, then fades
    out: float                     # the lights are out
    drops: list                    # (t, dark): a drop, and whether its beat before may go dark (no bombs in view)
    beat_t: np.ndarray
    bar_t: list = field(default_factory=list)


def _bomb_times(bombs, bpm: float) -> list[float]:
    out = []
    for b in bombs or []:
        if isinstance(b, (int, float)):
            out.append(float(b))
        elif float(getattr(b, "t", 0.0) or 0.0) > 0:
            out.append(float(b.t))
        else:
            out.append(float(getattr(b, "b", 0.0)) * 60.0 / float(bpm))
    return sorted(out)


def _plan(notes, beats, a, bpm: float, bombs=None, bar: int = 0) -> _Plan | None:
    """The show's bars, sections and drops. `bar`: the beat of `beats` a bar starts on (0-3), the
    music's bar line as the blocks count it (placement.music_bar)."""
    spb = 60.0 / float(bpm)
    kept = [i for i, b in enumerate(beats) if 0 <= float(b) < a.duration]
    bt = np.asarray([float(beats[i]) for i in kept], dtype=float)
    if len(bt) < 8:
        return None
    ns = sorted(notes, key=lambda n: n.t)
    first = ns[0].t if ns else float(bt[0])
    last = ns[-1].t if ns else float(bt[-1])
    # the bars start on the music's beat 1, the beats before the first bar line (a pickup) going with the
    # first bar (until 1.9.1 they started on the grid's first beat, whatever the music's bar line: the
    # sections, the drops' dark beat and flash, the colour swaps and the sways came up to 3 beats late)
    ph = next(j for j, i in enumerate(kept) if (i - int(bar)) % 4 == 0)
    ones = bt[ph::4]                                   # each bar's beat 1
    starts = np.append(bt[:1], ones[1:])
    ends = np.append(starts[1:], starts[-1] + 4 * spb)
    e = np.array([a.loudness(t0, t1) for t0, t1 in zip(starts, ends)])
    es = np.array([float(np.median(e[max(0, i - 1):i + 2])) for i in range(len(e))])
    body = float(np.median(es))
    music = next((i for i, v in enumerate(es) if v >= 0.3 * body), 0)        # where the music comes in
    near_first = max(0, int(np.searchsorted(starts, first - 2 * spb, side="right")) - 1)
    i0 = min(music, near_first)
    i1 = max(i0, int(np.searchsorted(starts, last, side="right")) - 1)       # the bar of the last cut
    sel = es[i0:i1 + 1]
    q1, q2, q3 = (float(x) for x in np.quantile(sel, [0.35, 0.7, 0.9]))
    lev = [0 if v < q1 else 1 if v < q2 else 2 if v < q3 else 3 for v in sel]
    runs: list[list[int]] = []                                               # [first bar, level, bars]
    for i, lv in enumerate(lev):
        if runs and runs[-1][1] == lv:
            runs[-1][2] += 1
        else:
            runs.append([i, lv, 1])
    merged: list[list[int]] = []
    for r in runs:                                     # a lone bar goes with the section before it
        if merged and (r[2] < 2 or merged[-1][1] == r[1]):
            merged[-1][2] += r[2]
        else:
            merged.append(list(r))
    if len(merged) > 1 and merged[0][2] < 2:           # (a lone first bar with the section after it)
        merged[1][0], merged[1][2] = merged[0][0], merged[1][2] + merged[0][2]
        merged.pop(0)
    sections, bars = [], []
    for si, (b0, lv, n) in enumerate(merged):
        colour = (si + 1) % 2                          # the first section blue, then red, then blue...
        j0, j1 = i0 + b0, i0 + b0 + n                  # (bars j0 .. j1-1)
        sections.append((float(starts[j0]), float(ends[j1 - 1]), lv, colour))
        for k, j in enumerate(range(j0, j1)):
            bars.append(_Bar(float(starts[j]), float(ends[j]), lv, colour ^ ((k // 8) % 2 if lv >= 2 else 0), k,
                             [float(x) for x in bt[(0 if j == 0 else ph + 4 * j):ph + 4 * j + 4]], si, float(ones[j])))
    out = min(a.duration, last + OUT_BEATS * spb)
    end = round(min(last, out), 4)                     # (the final hit: every light flashes, then fades)
    start = float(starts[i0])
    # the drops and big entrances: a loud section clearly louder than the one before (DROP_RISE), or
    # the music coming in half as loud again as before (DROP_RATIO); the biggest first, DROP_EVERY
    # beats apart, each far enough from the start for the lasers to wind up
    loud = [float(np.mean(sel[b0:b0 + n])) for b0, _, n in merged]
    cands = []
    for si in range(1, len(sections)):
        t0, _, lv, _ = sections[si]
        jump, ratio = lv - sections[si - 1][2], loud[si] / max(loud[si - 1], 1e-6)
        if lv >= 1 and jump >= 1 and (ratio >= DROP_RATIO or lv >= 2 and ratio >= DROP_RISE) \
                and t0 - (BLACKOUT + 2) * spb >= start and t0 < end - spb:
            cands.append((ratio + 0.25 * jump, t0))
    picked: list = []
    for _, t0 in sorted(cands, reverse=True):
        if all(abs(t0 - x) >= DROP_EVERY * spb for x in picked):
            picked.append(t0)
    tb = _bomb_times(bombs, bpm)
    drops = [(t0, not any(t0 - BLACKOUT * spb - 0.05 < x < t0 + BOMB_SIGHT_S for x in tb)) for t0 in sorted(picked)]
    return _Plan(spb, bars, sections, start, last, end, out, drops, bt, [b.t0 for b in bars])


def _bar_index(plan: _Plan, t: float) -> int:
    return max(0, min(len(plan.bars) - 1, bisect.bisect_right(plan.bar_t, t) - 1))


def _on_beat(plan: _Plan, t: float) -> bool:
    i = int(np.searchsorted(plan.beat_t, t))
    near = min((abs(plan.beat_t[j] - t) for j in (i - 1, i) if 0 <= j < len(plan.beat_t)), default=1e9)
    return near <= plan.spb / 8


def _ranks(snds, plan: _Plan) -> list[tuple[_Snd, int, float]]:
    """Each sound of the lit span (from where the music comes in to the fade) that is strong enough to
    be one, with its bar and its rank among the part's sounds in its section (0 the weakest, 1 the
    strongest)."""
    by_sec: dict = {}
    for x in snds:
        if x.t < plan.start - 1e-6 or x.t >= plan.end or x.s < WEAK:
            continue
        bi = _bar_index(plan, x.t)
        by_sec.setdefault(plan.bars[bi].si, []).append((x, bi))
    out = []
    for lst in by_sec.values():                       # (of equal sounds the one on the bar's first beat, then on a beat)
        w = [x.s + 0.03 * (abs(x.t - plan.bars[bi].one) <= plan.spb / 8) + 0.015 * _on_beat(plan, x.t) for x, bi in lst]
        order = np.argsort(np.argsort(w, kind="stable"), kind="stable")
        n = len(lst)
        out += [(x, bi, float(r) / (n - 1) if n > 1 else 1.0) for (x, bi), r in zip(lst, order)]
    out.sort(key=lambda e: e[0].t)
    return out


# ---------------------------------------------------------------------------
# strikes: what each light does, before it is written
# ---------------------------------------------------------------------------
@dataclass
class _Strike:
    """A light struck at `t` (seconds). kind "hit" (a drum: fades out in `decay` beats), "note" (holds
    to `end`, then fades), "steady" (the scene's colour: on, then settles), "off", "dim" (a drop's dark
    beat while bombs are in view), "end" (the lights' last fade)."""
    t: float
    kind: str
    colour: int
    f: float = 1.0                 # brightness
    end: float = 0.0               # a note's end (seconds)
    decay: float = 0.0             # beats a hit fades in
    flash: bool = False            # the brighter flash (a drop, a peak's strongest kick)
    legato: bool = False           # a note sung or played on from the one before: it glides
    prio: int = 0                  # of two strikes too close together the higher stays (the dark beat and a drop: 2)
    s: float = 0.0                 # how strong its sound is (a rank)
    who: str = ""                  # the part it shows: kick, drums, snare, voice, melody, drop, scene
    spread: float = 0.0            # (light groups) beats it takes to run through the group's elements
    reverse: bool = False
    high: bool = False             # a high note
    speed: int | None = None       # the laser speed it sets (the side lasers)
    glide: bool = False            # "steady": reach the colour gradually (into a new section)
    c0: int | None = None          # "steady" (light groups): the colour it starts in, then settles from
    f0: float | None = None
    settle: float = 2.0            # "steady": beats to settle


def _bright(level: int, s: float) -> float:
    return round(min(1.2, LEVEL_BRIGHT[level] * (0.7 + 0.3 * max(0.0, min(1.0, s)))), 3)


def _decay(part: str, plan: _Plan, t: float) -> float:
    return DECAY[part] - (0.0 if _on_beat(plan, t) else OFFBEAT)


def _stretches(notes: list[_Snd], gap_s: float) -> list[list[float]]:
    """Where the notes sound, gaps under gap_s bridged."""
    out: list[list[float]] = []
    for x in notes:
        if out and x.t - out[-1][1] < gap_s:
            out[-1][1] = max(out[-1][1], x.end)
        else:
            out.append([x.t, x.end])
    return out


def _inside(spans: list[list[float]], t: float) -> bool:
    i = bisect.bisect_right([s[0] for s in spans], t) - 1
    return i >= 0 and t <= spans[i][1]


def _high(notes: list[_Snd]) -> float:
    """The pitch from which a note is a high one (the top fifth of the notes, when they differ)."""
    p = [x.pitch for x in notes if x.pitch is not None]
    if len(p) < 8:
        return float("inf")
    p80, p50 = np.percentile(p, [80, 50])
    return float(p80) if p80 > p50 else float("inf")


def _speeds(lst: list[_Strike], spb: float) -> None:
    """The laser speed each side laser strike sets (the wiki: speed by a property of the notes, kept):
    a long note slow, a short one fast, a high one a step slower, a staccato one still; a drum hit on
    the lasers still for a closed hi-hat, spinning for a crash or a snare."""
    for i, s in enumerate(lst):
        if s.kind == "hit":
            s.speed = 0 if s.s < 0.7 else 5
            continue
        if s.legato:
            continue
        length = (s.end - s.t) / spb
        nxt = lst[i + 1].t if i + 1 < len(lst) else s.end + spb
        if length < 0.375 and nxt - s.end >= s.end - s.t:
            s.speed = 0
            continue
        v = 1 if length >= 2 else 2 if length >= 1 else 4 if length >= 0.5 else 6
        s.speed = {2: 1, 4: 2, 6: 4}.get(v, v) if s.high else v


def _music(plan: _Plan, st: dict, white: bool) -> dict:
    """The strikes each part of the music gives, in the style of each section: "kick", "drums",
    "snare", and "left" and "right" (the side lasers: the voice and the melody, or the drums)."""
    spb, bars = plan.spb, plan.bars
    ch: dict = {k: [] for k in ("kick", "drums", "snare", "left", "right")}
    flashed: set = set()
    for x, bi, r in _ranks(st["kick"], plan):
        b = bars[bi]
        if r < SHOW_FROM["kick"][b.level]:
            continue
        huge = b.level == 3 and r >= 0.9 and bi not in flashed        # (a peak's strongest kick, one a bar)
        if huge:
            flashed.add(bi)
        ch["kick"].append(_Strike(x.t, "hit", 2 if huge and white else b.colour, _bright(b.level, r),
                                  decay=_decay("kick", plan, x.t), flash=huge, prio=1 if huge else 0, s=r, who="kick"))
    for x, bi, r in _ranks(st["drums"], plan):
        b = bars[bi]
        if r >= SHOW_FROM["snare"][b.level] and _on_beat(plan, x.t):      # (the snare: strong, on the beat)
            ch["snare"].append(_Strike(x.t, "hit", 1 - b.colour, _bright(b.level, r), decay=_decay("snare", plan, x.t),
                                       s=r, who="snare"))
        if r >= SHOW_FROM["drums"][b.level]:
            ch["drums"].append(_Strike(x.t, "hit", b.colour, _bright(b.level, r), decay=_decay("drums", plan, x.t), s=r,
                                       who="drums", spread=(0.0, 0.0, 0.25, 0.5)[b.level],
                                       reverse=len(ch["drums"]) % 2 == 1))
    voice = [x for x in st["voice"] if plan.start <= x.t < plan.end]
    sung = _stretches(voice, 4 * spb)                  # (where the voice sings: rests under a bar bridged)
    mel = [(x, 1.0) for x in st["lead"] if plan.start <= x.t < plan.end]
    mel += [(x, r) for x, bi, r in _ranks(st["melody"], plan) if r >= SHOW_FROM["melody"][bars[bi].level]]
    mel.sort(key=lambda e: e[0].t)
    hv, hm = _high(voice), _high([x for x, _ in mel])
    for x in voice:                                    # the voice: the left lasers, in the dominant colour
        b = bars[_bar_index(plan, x.t)]
        ch["left"].append(_Strike(x.t, "note", b.colour, _bright(b.level, min(1.0, x.s)), end=x.end, legato=x.joined,
                                  s=x.s, who="voice", high=x.pitch is not None and x.pitch >= hv))
    for x, r in mel:                                   # the melody: the right lasers (the left where nobody sings)
        b = bars[_bar_index(plan, x.t)]
        ch["right" if _inside(sung, x.t) else "left"].append(
            _Strike(x.t, "note", 1 - b.colour, _bright(b.level, r), end=x.end, legato=x.joined, s=r, who="melody",
                    high=x.pitch is not None and x.pitch >= hm))
    # a side with no notes in a bar: the hi-hats (the drum hits below the snare's; the back lasers show
    # the snare) where the other side has notes, else the drums in turn
    left_bars = {_bar_index(plan, s.t) for s in ch["left"]}
    right_bars = {_bar_index(plan, s.t) for s in ch["right"]}
    turn = 0
    for s in ch["drums"]:
        bi = _bar_index(plan, s.t)
        if bi in right_bars:
            continue
        if bi in left_bars:
            if s.s < SHOW_FROM["snare"][bars[bi].level]:
                ch["right"].append(replace(s, spread=0.0, reverse=False))
        else:
            ch["left" if turn % 2 == 0 else "right"].append(replace(s, spread=0.0, reverse=False))
            turn += 1
    for side in ("left", "right"):
        ch[side].sort(key=lambda s: s.t)
        _speeds(ch[side], spb)
    return ch


def _thin(items: list, plan: _Plan) -> list:
    """A light's strikes as it shows them: none in a drop's dark beat (but the darkness itself), none
    after the lights' last fade (but the fade and the end), and never two closer than MIN_STRIKE
    beats (of two, the one of higher priority, else the first)."""
    spb = plan.spb
    dark = [(t - BLACKOUT * spb - 1e-6, t) for t, _ in plan.drops]
    keep = [s for s in items
            if (s.prio >= 3 or s.t < plan.end - 1e-6) and (s.prio >= 2 or not any(d0 <= s.t < d1 for d0, d1 in dark))]
    keep.sort(key=lambda s: (s.t, -s.prio))
    out: list = []
    gap = MIN_STRIKE * spb - 1e-6
    for s in keep:
        if out and s.t - out[-1].t < gap:
            if s.prio > out[-1].prio:
                out[-1] = s
            continue
        out.append(s)
    return out


def _fade(s: _Strike, nxt, spb: float) -> float:
    """Beats a hit's light takes to fade out: its part's time, sooner when the next strike comes soon
    (never exactly halfway to it: that would look like an unintended strobe)."""
    d = s.decay
    if nxt is not None:
        gap = (nxt.t - s.t) / spb
        d = min(d, 0.8 * gap)
        if abs(d - gap / 2) < 1.0 / 16:
            d = gap / 2 - 1.0 / 8
    return d


def _glides_on(items: list, i: int, spb: float) -> bool:
    """Whether the note items[i] goes straight on into the next one (sung or played on: it glides)."""
    s = items[i]
    nxt = items[i + 1] if i + 1 < len(items) else None
    return nxt is not None and nxt.kind == "note" and nxt.legato and nxt.t - s.end <= spb / 4


# ---------------------------------------------------------------------------
# basic light events
# ---------------------------------------------------------------------------
def _val(colour: int, mode: str, v2: bool) -> int:
    """A basic light event's value: 1-4 blue (the right colour), 5-8 red (the left), 9-12 white;
    on, flash, fade, transition. v2.0.0 has no white and no transition."""
    if mode == "off":
        return 0
    if v2:
        colour = 0 if colour == 2 else colour
        mode = "on" if mode == "to" else mode
    return {0: 5, 1: 1, 2: 9}[colour] + {"on": 0, "flash": 1, "fade": 2, "to": 3}[mode]


def _basic_roles(sp: dict, v2: bool = False) -> dict:
    """What each of the environment's light events shows. A v2 file uses the light events up to type 9
    only (the oldest readers do not take the later types as lights); the basic lights the
    environment's care keeps dark (aimed at the player) are never written."""
    nope = set((sp.get("care") or {}).get("basic_dark", []))
    lights = [(t, n) for t, role, n in sp["basic"] if role == "light" and t not in nope
              and not set(_words(n)) & _NOT_LIGHT and (t < 10 or not v2)]
    amb = [t for t, n in lights if "ambient" in _words(n)]
    place = [t for t, n in lights if set(_words(n)) & {"player", "players", "platform"} and t not in amb]
    rest = [(t, n) for t, n in lights if t not in amb and t not in place]
    left = [t for t, n in rest if _side(n) == "L"]
    right = [t for t, n in rest if _side(n) == "R"]
    mid = [(t, n) for t, n in rest if _side(n) == "C"]
    rings = [t for t, n in mid if set(_words(n)) & {"ring", "rings"}]
    others = [(t, n) for t, n in mid if t not in rings]
    beat = next((t for t, n in others if _kind(n) == "laser"), None)
    if beat is None and others:
        beat = 0 if any(t == 0 for t, _ in others) else others[0][0]
    accent = 4 if any(t == 4 for t, _ in others) and beat != 4 else next((t for t, _ in reversed(others) if t != beat), None)
    extras = [t for t, _ in others if t not in (beat, accent)]
    if not left and not right:                          # no lights on the sides: the parts share the others
        pool = extras if len(extras) >= 2 else []
        left, right, extras = pool[:len(pool) // 2], pool[len(pool) // 2:], [t for t in extras if t not in pool]
    if bool(left) != bool(right):                       # (lights on one side only: they show both sides' parts)
        left = right = left or right
    speeds = [(t, n) for t, role, n in sp["basic"] if role == "speed"]
    return {"amb": amb, "place": place, "left": left, "right": right, "rings": rings, "beat": beat, "accent": accent,
            "extras": extras, "spin": [t for t, role, _ in sp["basic"] if role == "ring_spin"],
            "zoom": [t for t, role, _ in sp["basic"] if role == "ring_zoom"],
            "speed": [t for t, _ in speeds],
            "speed_side": {t: (_side(n) if _side(n) != "C" else "LR"[i % 2]) for i, (t, n) in enumerate(speeds)}}


def _emit_basic(show: Show, typ: int, items: list, spb: float, v2: bool) -> None:
    """A basic light's strikes as events: on where the sound starts, faded by transitions where it
    ends (v3, v4); in v2 (no transitions, no brightness) a hit fades by itself and a held phrase
    goes on, then off."""
    def add(t, colour, mode, f=1.0):
        if t >= 0:
            show.basic.append((round(t, 4), typ, _val(colour, mode, v2), float(min(1.2, f))))
    lit = False                                         # (a note sounds on: a note sung on from it glides)
    for i, s in enumerate(items):
        nxt = items[i + 1] if i + 1 < len(items) else None
        if s.kind == "off":
            add(s.t, s.colour, "off")
            lit = False
        elif s.kind == "end":
            add(s.t, s.colour, "fade", 1.0)
            lit = False
        elif s.kind == "dim":
            if not v2:
                add(s.t, s.colour, "to", DIM)
            lit = False
        elif s.kind == "steady":
            add(s.t, s.colour, "to" if s.glide and not v2 else "on", s.f)
            lit = False
        elif s.kind == "hit":
            if v2:
                add(s.t, s.colour, "fade", s.f)
            else:
                add(s.t, s.colour, "flash" if s.flash else "on", s.f)
                d = _fade(s, nxt, spb)
                if d >= 1.0 / 16:
                    add(s.t + d * spb, s.colour, "to", 0.0)
            lit = False
        elif v2:                                        # a note, in v2: a phrase on, then off (a short one fades)
            if s.legato and lit:
                continue
            j, phrase_end = i, s.end
            while _glides_on(items, j, spb):
                j += 1
                phrase_end = max(phrase_end, items[j].end)
            after = items[j + 1].t if j + 1 < len(items) else None
            if phrase_end - s.t >= spb:
                add(s.t, s.colour, "on", s.f)
                off = phrase_end + spb / 4 if after is None else min(phrase_end + spb / 4, after - spb / 8)
                if off > s.t + spb / 8:
                    add(off, s.colour, "off")
            else:
                add(s.t, s.colour, "fade", s.f)
            lit = True
        else:                                           # a note: on, held, faded after it ends
            add(s.t, s.colour, "to" if s.legato and lit else "on", s.f)
            lim = None if nxt is None else nxt.t - spb / 16
            hold = s.end if lim is None else min(s.end, lim)
            if _glides_on(items, i, spb):
                if hold - s.t >= spb / 2:
                    add(hold, s.colour, "to", s.f * 0.85)
                lit = True
                continue
            if hold - s.t >= 0.75 * spb:
                add(hold, s.colour, "to", s.f * 0.8)
            fade = s.end + TAIL * spb if lim is None else min(s.end + TAIL * spb, lim)
            if fade > max(hold, s.t) + spb / 16:
                add(fade, s.colour, "to", 0.0)
            lit = False


def _basic_show(show: Show, plan: _Plan, ch: dict, sp: dict, white: bool, v2: bool) -> None:
    r = _basic_roles(sp, v2)
    spb = plan.spb
    st = STAGGER * spb
    kick_l = r["accent"] if r["accent"] is not None else r["beat"]
    snare_l = r["beat"] if r["beat"] != kick_l else None
    lights: dict = {}

    def put(typ, s, at=None, **kw):
        if typ is not None:
            lights.setdefault(typ, []).append(replace(s, **kw) if at is None else replace(s, t=at, **kw))
    for s in ch["kick"]:                                # the kick and bass: the centre lights (the player's place too, loud)
        put(kick_l, s)
        if bars_level(plan, s.t) >= 2:
            for typ in r["place"]:
                put(typ, s, f=round(s.f * 0.8, 3))
    for s in ch["snare"]:                               # the snare: the back lasers
        put(snare_l, s)
    for i, s in enumerate(ch["drums"]):                 # the drums: the rings, and the other lights in turn
        for typ in r["rings"]:
            put(typ, s)
        if r["extras"]:
            for typ in (r["extras"] if s.s >= 0.85 else [r["extras"][i % len(r["extras"])]]):
                put(typ, s)
    for side in ("left", "right"):                      # the voice and the melody: the side lights
        lst, n = r[side], -1
        for s in ch[side]:
            if not s.legato:
                n += 1
            if lst:
                for typ in (lst if bars_level(plan, s.t) >= 2 else [lst[max(n, 0) % len(lst)]]):
                    put(typ, s)
    for si, (t0, t1, lv, col) in enumerate(plan.sections):   # the ambient light: the section's colour
        drop = any(abs(t - t0) < 1e-6 for t, _ in plan.drops)
        for typ in r["amb"]:
            put(typ, _Strike(t0, "steady", col, SCENE_BRIGHT[lv] * 2, glide=not (si == 0 or drop), prio=1, who="scene"))
    lit = [t for t in [kick_l, snare_l] + r["rings"] + r["extras"] + r["left"] + r["right"] + r["place"] + r["amb"]
           if t is not None]
    lit = list(dict.fromkeys(lit))
    for t0, dark in plan.drops:                         # the drops: dark (or dim) for a beat, then every light at once
        b = plan.bars[_bar_index(plan, t0)]
        col = 2 if white else b.colour
        dark0 = t0 - BLACKOUT * spb
        for typ in lit:
            put(typ, _Strike(dark0, "off" if dark else "dim", b.colour, 0.0, prio=2, who="drop"))
        hit = _Strike(t0, "hit", col, 1.2, decay=DECAY["drop"], flash=True, prio=2, who="drop")
        put(kick_l, hit)
        for typ in r["place"]:
            put(typ, hit)
        put(snare_l, hit, at=t0 + st)
        for typ in dict.fromkeys(r["left"] + r["right"]):
            put(typ, hit, at=t0 + 2 * st)
        for typ in r["rings"] + r["extras"]:
            put(typ, hit, at=t0 + 3 * st)
    col = plan.sections[-1][3] if plan.sections else 1
    for typ in lit:                                     # the end: everything fades, then goes out
        put(typ, _Strike(plan.end, "end", col, 1.0, prio=3))
        put(typ, _Strike(plan.out, "off", col, 0.0, prio=3))
    for typ, items in lights.items():
        _emit_basic(show, typ, _thin(items, plan), spb, v2)
    _basic_motion(show, plan, ch, r)


def bars_level(plan: _Plan, t: float) -> int:
    return plan.bars[_bar_index(plan, t)].level


def _basic_motion(show: Show, plan: _Plan, ch: dict, r: dict) -> None:
    """The laser speeds (by the notes the side lasers show; wound up before a drop), the ring spins
    (at the sections, the drops and the strongest drum hits of the loud parts) and the ring zoom (at
    the drops and the loud sections)."""
    spb = plan.spb
    winds = [(max(plan.start, t - (BLACKOUT + WINDUP) * spb), t - BLACKOUT * spb, t) for t, _ in plan.drops]
    dark = [(t - BLACKOUT * spb, t) for t, _ in plan.drops]

    def ev(t, typ, v):
        show.basic.append((round(t, 4), typ, int(v), 1.0))
    for typ in r["speed"]:
        # a speed event turns the lasers to new places (the same speed again: a jump for nothing), so
        # one only where the speed changes, a beat apart at least; a wind-up owns its beats and its drop
        side = "left" if r["speed_side"][typ] == "L" else "right"
        sets = [(s.t, s.speed, 0) for s in ch[side] if s.speed is not None and plan.start - 1e-6 <= s.t < plan.end
                and not any(w0 - spb - 1e-6 <= s.t < t0 + spb for w0, _, t0 in winds)]
        for w0, w1, t0 in winds:                        # the wind-up: faster every beat, into the dark beat
            n = max(1, int(round((w1 - w0) / spb)))
            sets += [(w0 + k * spb, min(8, 1 + int(round(7 * k / max(1, n - 1)))), 1) for k in range(n)]
            sets.append((t0, 3, 1))
        last_t, last_v = -1e9, 0
        for t, v, wind in sorted(sets):
            if v == last_v or (not wind and t - last_t < spb - 1e-6):
                continue
            ev(t, typ, v)
            last_t, last_v = t, v
        if last_v:
            ev(plan.out, typ, 0)
    spins = [t0 for t0, _, _, _ in plan.sections] + [t for t, _ in plan.drops]
    last = -1e9
    for s in ch["drums"]:                               # (the strongest hits of the loud parts, two bars apart)
        b = plan.bars[_bar_index(plan, s.t)]
        if b.level >= 2 and s.s >= 0.9 and s.t - last >= 8 * spb:
            spins.append(s.t)
            last = s.t
    zooms = [t for t, _ in plan.drops] + [t0 for si, (t0, _, lv, _) in enumerate(plan.sections) if si and lv >= 2]
    for typs, times in ((r["spin"], spins), (r["zoom"], zooms)):
        for t in sorted(set(round(x, 4) for x in times)):
            if plan.start - 1e-3 <= t < plan.end and not any(d0 - 1e-3 <= t < d1 - 1e-3 for d0, d1 in dark):
                for typ in typs:
                    ev(t, typ, 0)


# ---------------------------------------------------------------------------
# light groups
# ---------------------------------------------------------------------------
def _group_roles(sp: dict) -> dict:
    """Which light groups show which part: the voice (the element made for it, where the environment
    has one, and the left side), the melody (the right side), the kick (the track and centre), the
    snare, the drums (the shapes and the other lasers), the scene's steady colour; the ones that
    turn; and the ones the environment's care keeps dark."""
    care = sp.get("care") or {}
    dark = set(care.get("dark", []))
    still = set(care.get("still", [])) | dark
    groups = [g for g in sp["groups"] if not set(_words(g["name"])) & _NOT_LIGHT]
    lit = [g for g in groups if "color" in g["tracks"] and g["id"] not in dark]
    by_id = {g["id"]: g for g in lit}
    home = {k: [by_id[i] for i in care.get(k, []) if i in by_id] for k in ("voice", "kick", "snare", "drums", "mood")}
    used = {g["id"] for lst in home.values() for g in lst}
    side: dict = {}
    for s in "LR":
        c = sorted((g for g in lit if g["id"] not in used and _side(g["name"]) == s),
                   key=lambda g: (_kind(g["name"]) != "laser", _kind(g["name"]) != "shape", g["id"]))
        side[s] = c[:MAX_SIDE_GROUPS]
    if not side["L"] or not side["R"]:
        side = {"L": [], "R": []}
    used |= {g["id"] for s in "LR" for g in side[s]}
    rest = [g for g in lit if g["id"] not in used]
    kick = home["kick"] or [g for g in rest if _side(g["name"]) == "C" and set(_words(g["name"])) & _TRACK][:3] \
        or [g for g in rest if _side(g["name"]) == "C"][:2]
    used |= {g["id"] for g in kick}
    rest = [g for g in lit if g["id"] not in used]
    scene = [g for g in rest if _kind(g["name"]) == "scene"] + home["mood"]
    drums = home["drums"] + [g for g in rest if _kind(g["name"]) != "scene"]
    if not kick and len(drums) > 2:
        kick, drums = drums[:1], drums[1:]
    left, right = home["voice"] + side["L"], side["R"]
    if not left and not right and len(drums) >= 4:      # (no sides: two of the drums' groups show the parts)
        left, right, drums = drums[:1], drums[1:2], drums[2:]
    turning = [g for g in groups if {"rotX", "rotY", "rotZ"} & set(g["tracks"]) and g["id"] not in still]
    turning.sort(key=lambda g: ("color" not in g["tracks"], _kind(g["name"]) != "laser", _kind(g["name"]) != "shape", g["id"]))
    return {"left": left, "right": right, "kick": kick, "snare": home["snare"], "drums": drums, "scene": scene,
            "turn": turning[:MAX_ROTATING], "voice_white": bool(care.get("voice_white")),
            "home": {g["id"] for g in home["voice"]},
            "dark": [g for g in sp["groups"] if g["id"] in dark and "color" in g["tracks"]]}


def _axis(g: dict) -> tuple[int, float]:
    """The axis a group turns on, and how much further than the others (rings spin on z)."""
    tr = set(g["tracks"])
    if "rotZ" in tr and (_kind(g["name"]) == "shape" or not tr & {"rotX", "rotY"}):
        return 2, 2.0
    return (1, 1.0) if "rotY" in tr else (0, 1.0) if "rotX" in tr else (2, 2.0)


def _emit_group(show: Show, g: dict, items: list, spb: float, white_voice: bool = False) -> None:
    """A light group's strikes as event box groups (one a strike: a later one cuts the earlier one's
    remaining events, as the game does). A wave through the group's elements lasts the events and
    the spread (the wiki: a wave box's events lie within its duration)."""
    many = int(g.get("elements", 2) or 2) > 1
    for i, s in enumerate(items):
        nxt = items[i + 1] if i + 1 < len(items) else None
        col = 2 if white_voice and s.who == "voice" else s.colour
        if s.kind == "off":
            ev = [(0.0, "on", col, 0.0)]
        elif s.kind == "dim":
            ev = [(0.0, "on", col, DIM)]
        elif s.kind == "end":
            ev = [(0.0, "on", col, 0.8), (2.0, "to", col, 0.0)]
        elif s.kind == "steady":
            ev = [(0.0, "on", col if s.c0 is None else s.c0, min(1.2, s.f * 1.6) if s.f0 is None else s.f0),
                  (s.settle, "to", col, s.f)]
        elif s.kind == "hit":
            d = _fade(s, nxt, spb)
            ev = [(0.0, "on", col, s.f)] + ([(round(d, 3), "to", col, 0.0)] if d >= 1.0 / 16 else [])
        else:
            length = (s.end - s.t) / spb
            lim = None if nxt is None else (nxt.t - s.t) / spb - 1.0 / 16
            hold = length if lim is None else min(length, lim)
            ev = [(0.0, "on", col, s.f)]
            if _glides_on(items, i, spb):
                if hold >= 0.5:
                    ev.append((round(hold, 3), "to", col, s.f * 0.85))
            else:
                if hold >= 0.75:
                    ev.append((round(hold, 3), "to", col, s.f * 0.8))
                fade = length + TAIL if lim is None else min(length + TAIL, lim)
                if fade > max(hold, 0.0) + 1.0 / 16:
                    ev.append((round(fade, 3), "to", col, 0.0))
        w = round(ev[-1][0] + s.spread, 3) if s.spread > 0 and many else 0.0
        show.cues.append(Cue(round(s.t, 4), g["id"], "color", [(o, m, c, round(min(1.2, b), 3)) for o, m, c, b in ev],
                             w=w, reverse=s.reverse and w > 0))


def _group_show(show: Show, plan: _Plan, ch: dict, sp: dict, white: bool) -> None:
    r = _group_roles(sp)
    spb = plan.spb
    st = STAGGER * spb
    lights: dict = {}

    def put(g, s, at=None, **kw):
        lights.setdefault(g["id"], (g, []))[1].append(replace(s, **kw) if at is None else replace(s, t=at, **kw))
    for s in ch["kick"]:
        for g in r["kick"]:
            put(g, s)
    for s in ch["snare"]:
        for g in r["snare"]:
            put(g, s)
    drums = r["drums"]
    slots = [drums[i:i + 2] for i in range(0, len(drums), 2)]
    for i, s in enumerate(ch["drums"]):                 # (a strong hit on all the drums' groups, others in turn)
        for g in (drums if s.s >= 0.85 or len(slots) < 2 else slots[i % len(slots)]):
            put(g, s)
    for side, key in (("left", "left"), ("right", "right")):
        lst, n = r[key], -1
        sides = [g for g in lst if g["id"] not in r["home"]]
        homes = [g for g in lst if g["id"] in r["home"]]
        for s in ch[side]:
            if not s.legato:
                n += 1
            use = homes + (sides if bars_level(plan, s.t) >= 2 or not sides else [sides[max(n, 0) % len(sides)]])
            for g in use:
                put(g, s)
    for si, (t0, t1, lv, col) in enumerate(plan.sections):    # the scene: the section's colour, steady
        for g in r["scene"]:
            put(g, _Strike(t0, "steady", col, SCENE_BRIGHT[lv], prio=1, who="scene"))
    for s in ch["kick"]:                                # (a peak's strongest kicks flash it, then it settles)
        if s.flash:
            b = plan.bars[_bar_index(plan, s.t)]
            for g in r["scene"]:
                put(g, _Strike(s.t, "steady", b.colour, SCENE_BRIGHT[b.level], c0=s.colour, f0=1.0, settle=1.0, who="scene"))
    every = [g for key in ("kick", "snare", "drums", "left", "right", "scene") for g in r[key]]
    every = list({g["id"]: g for g in every}.values())
    for t0, dark in plan.drops:                         # the drops: dark (or dim) for a beat, then every light at once
        b = plan.bars[_bar_index(plan, t0)]
        col = 2 if white else b.colour
        for g in every:
            put(g, _Strike(t0 - BLACKOUT * spb, "off" if dark else "dim", b.colour, 0.0, prio=2, who="drop"))
        hit = _Strike(t0, "hit", col, 1.2, decay=DECAY["drop"], flash=True, prio=2, who="drop")
        for key, k in (("kick", 0), ("snare", 1), ("left", 2), ("right", 2), ("drums", 3)):
            for g in r[key]:
                put(g, hit, at=t0 + k * st, spread=0.25 if key == "drums" else 0.0)
        for g in r["scene"]:
            put(g, _Strike(t0, "steady", b.colour, SCENE_BRIGHT[b.level], c0=col, f0=1.2, prio=2, who="drop"))
    col = plan.sections[-1][3] if plan.sections else 1
    for g in every:                                     # the end: every lit group fades, then goes out
        put(g, _Strike(plan.end, "end", col, 1.0, prio=3))
        put(g, _Strike(plan.out, "off", col, 0.0, prio=3))
    for gid, (g, items) in lights.items():
        _emit_group(show, g, _thin(items, plan), spb, r["voice_white"] and white and gid in r["home"])
    # every group starts dark at the song's start (the wiki's guide: a starting value for every group),
    # the ones the environment's care keeps dark stay so
    first = plan.sections[0][3] if plan.sections else 1
    at_start = {c.g for c in show.cues if c.kind == "color" and c.t <= 1e-6}
    for g in every + r["dark"]:
        if g["id"] not in at_start:
            show.cues.append(Cue(0.0, g["id"], "color", [(0.0, "on", first, 0.0)]))
            at_start.add(g["id"])
    _group_turns(show, plan, r)


def _group_turns(show: Show, plan: _Plan, r: dict) -> None:
    """The lights that turn: home from the song's start, swaying from side to side in the louder
    sections (further the louder, the right side mirroring the left), settling in the calm ones,
    swaying faster and further into a drop's dark beat; always back the other way, never round: each
    swing's way is written (up clockwise, down counter-clockwise), as the game turns the short way
    round unless told, and a ring's swing of half a turn or more would then go round instead of back.
    The ways come from the swings in time order: nothing of the sections before a drop (a sway on the
    bar that ends at the drop, a calm section's swing home) comes into its wind-up, which runs from its
    first swing to the drop's own hold."""
    spb = plan.spb
    winds = {round(t, 4): t - BLACKOUT * spb for t, _ in plan.drops}
    windows = [(t - (BLACKOUT + 4) * spb, t) for t, _ in plan.drops]
    steps = (4.0, 3.0, 2.0, 1.5, 1.0, 0.5)
    # (one swing a moment, in this order: an eased swing before a hold of the angle it reaches)
    keep_first = {"wind": 0, "drop": 1, "sway": 2, "back": 3, "end": 4, "hold": 5, "home": 6}
    for gi, g in enumerate(r["turn"]):
        axis, more = _axis(g)
        sign = -1.0 if _side(g["name"]) == "R" or (gi % 2 and _side(g["name"]) == "C") else 1.0
        swings: list = []                               # (t, degrees, easing, kind, last)

        def turn(t, deg, ease, kind, last=False):
            if t >= 0 and (last or t < plan.end):       # (after the fade begins only the way back)
                swings.append((round(t, 4), deg, ease, kind))
        turn(0.0, 0.0, -1, "home")
        angle = 0.0
        wound = []                                      # (first wind-up swing, drop): nothing else comes in
        for t0, t1, lv, _ in plan.sections:
            dark0 = winds.get(round(t0, 4))
            if dark0 is not None:                       # into a drop: faster and further, every half beat at the end
                amp = more * SWAY_DEG[max(1, lv)]
                first = None
                for k, back in enumerate(steps):
                    if dark0 - back * spb >= plan.start:
                        angle = sign * amp * (0.3 + 0.7 * k / (len(steps) - 1)) * (1 if k % 2 == 0 else -1)
                        turn(dark0 - back * spb, angle, 3, "wind")
                        first = dark0 - back * spb if first is None else first
                wound.append((round(first if first is not None else t0, 4), round(t0, 4)))
            turn(t0, angle, -1, "drop" if dark0 is not None else "hold")    # (holds until the section's first sway)
            if lv == 0:
                if angle:
                    turn(min(t1, t0 + 8 * spb), 0.0, 3, "back")
                    angle = 0.0
                continue
            per = 1 if lv == 3 else 2
            sec_bars = [b for b in plan.bars if t0 <= b.t0 < t1]
            for i in range(per - 1, len(sec_bars), per):
                t = sec_bars[i].t1
                if any(w0 <= t <= w1 for w0, w1 in windows):
                    continue
                angle = sign * more * SWAY_DEG[lv] * (1 if (i // per) % 2 == 0 else -1)
                turn(t, angle, 3, "sway")
        turn(plan.out, 0.0, 3, "end", last=True)
        # in time order, one a moment, none of another section's inside a drop's wind-up; each
        # swing's way from the angle the one before it left
        swings = [w for w in swings if w[3] in ("wind", "drop") or not any(a_ <= w[0] <= b_ for a_, b_ in wound)]
        swings.sort(key=lambda w: (w[0], keep_first[w[3]]))
        prev, last_t = 0.0, None
        for t, deg, ease, kind in swings:
            if t == last_t:
                continue
            last_t = t
            fan = abs(deg) * 0.5
            # (every element swings the way the group does: its spread grows with the angle)
            way = 0 if ease < 0 or abs(deg - prev) < 1.0 else 1 if deg > prev else 2
            show.cues.append(Cue(t, g["id"], "rotation", [(0, ease, round(deg - fan / 2, 2), way)],
                                 dist=round(fan, 2), axis=axis))
            prev = deg


def _boost(show: Show, plan: _Plan, sp: dict) -> None:
    """Colour boost in the peaks (the custom colour schemes the plugin writes have boost colours in
    every environment; an environment's own scheme may have none, and then nothing changes)."""
    if not any(role == "boost" for _, role, _ in sp["basic"]):
        return
    on = False
    for t0, t1, lv, _ in plan.sections:
        if (lv == 3) != on:
            on = lv == 3
            show.boost.append((round(t0, 4), on))
    if on:
        show.boost.append((round(plan.out, 4), False))


def make(notes, beats, a, bpm: float, env: str | None = None, fmt: str = "v3", bombs=None, bar: int = 0) -> Show:
    """The song's lights for its environment `env` (a map name, e.g. "WeaveEnvironment"; None: the
    default environment), from its music (the audio `a`, with its separated voice and parts when it
    has them, and its beats in seconds, bars starting on the beat `bar` of them, 0-3, as the blocks
    count them); `notes`, the level's cuts, only say where the lights begin
    (with the music, or just before the first cut) and end (the last cut: the final hit), and `bombs`
    (times in seconds, or the level's bombs) where a drop's dark beat must stay dim. `fmt` "v2" keeps to what v2 files have (basic events, no white, no transitions)."""
    sp = spec(env)
    show = Show(env=sp["id"])
    plan = _plan(notes, beats, a, bpm, bombs, bar)
    if plan is None:
        return show
    v2 = fmt == "v2"
    white = bool(sp["white"]) and not v2
    st = _streams(a, plan.spb)
    ch = _music(plan, st, white)
    _basic_show(show, plan, ch, sp, white, v2)
    if not v2 and sp["groups"]:
        _group_show(show, plan, ch, sp, white)
    _boost(show, plan, sp)
    show.basic.sort(key=lambda e: (e[0], e[1]))
    show.boost.sort()
    seen, cues = set(), []
    for c in sorted(show.cues, key=lambda c: (c.t, c.kind, c.g)):     # (one cue per group and moment: the first)
        key = (c.t, c.kind, c.g)
        if key not in seen:
            seen.add(key)
            cues.append(c)
    show.cues = cues
    parts = [k for k, n in (("voice", st["voice"]), ("melody", st["lead"] or st["melody"]), ("drums", st["drums"]),
                            ("kick and bass", st["kick"])) if n]
    show.info = {"follows": ", ".join(parts) or "nothing (no sound found)",
                 "drops": len(plan.drops), "dark_drops": sum(1 for _, d in plan.drops if d)}
    return show


# ---------------------------------------------------------------------------
# writing it: v2 events, v3 level parts, a v4 lightshow file
# ---------------------------------------------------------------------------
def plain_beats(bpm: float):
    """Seconds to beats on a plain grid."""
    return lambda t: float(t) * float(bpm) / 60.0


def v2_events(show: Show, to_beat) -> list[dict]:
    """The v2 `_events`: the basic light events and colour boost (type 5, 1 on and 0 off)."""
    ev = [{"_time": e["_time"], "_type": e["_type"], "_value": e["_value"]} for e in show.basic_events(to_beat)]
    ev += [{"_time": round(float(to_beat(t)), 4), "_type": 5, "_value": 1 if on else 0} for t, on in show.boost]
    return sorted(ev, key=lambda e: (e["_time"], e["_type"]))


def v3_parts(show: Show, to_beat) -> dict:
    """The lights of a v3 level file: basic events, colour boost, and the light groups' colour and
    rotation event box groups."""
    color, rotation = [], []
    for c in show.cues:
        # (every field is written, defaults too, as v4_lightshow writes them: the wiki's "write every
        # field", as some mods on Quest read omitted ones wrongly. Until 1.9.1 the defaults were left out:
        # the filters' chunks, random order, seed and limit, the boxes' easing (and a turn's flip), the colour
        # events' strobes, the turns' "previous", loops and their short way)
        b = round(float(to_beat(c.t)), 4)
        filt = {"f": 1, "p": 1, "t": 0, "r": 1 if c.reverse else 0, "c": 0, "n": 0, "s": 0, "l": 0, "d": 0}
        # (a spread of brightness or turn leaves a box's first event alone unless it is set to reach it
        # too, as the wiki says: a cue's spread is meant for its first event as well)
        first = 1 if c.dist else 0
        if c.kind == "color":
            color.append({"b": b, "g": c.g, "e": [{
                "f": filt, "w": c.w, "d": 1, "r": c.dist, "t": 1, "b": first, "i": 0,
                "e": [{"b": round(float(off), 4), "i": {"on": 0, "to": 1, "hold": 2}[mode], "c": col, "s": round(br, 3),
                       "f": 0, "sb": 0, "sf": 0} for off, mode, col, br in c.events]}]})
        else:
            rotation.append({"b": b, "g": c.g, "e": [{
                "f": filt, "w": c.w, "d": 1, "s": c.dist, "t": 1, "b": first, "i": 0, "a": c.axis, "r": 0,
                "l": [{"b": round(float(off), 4), "p": 0, "e": ease, "l": 0, "r": deg, "o": way}
                      for off, ease, deg, way in c.events]}]})
    return {"basicBeatmapEvents": [{"b": e["_time"], "et": e["_type"], "i": e["_value"], "f": e["_floatValue"]}
                                   for e in show.basic_events(to_beat)],
            "colorBoostBeatmapEvents": [{"b": round(float(to_beat(t)), 4), "o": bool(on)} for t, on in show.boost],
            "lightColorEventBoxGroups": color, "lightRotationEventBoxGroups": rotation}


class _Table:
    """A v4 data table: equal rows are stored once and referred to by index."""

    def __init__(self):
        self.rows: list[dict] = []
        self.index: dict = {}

    def add(self, **row) -> int:
        key = tuple(sorted(row.items()))
        if key not in self.index:
            self.index[key] = len(self.rows)
            self.rows.append(row)
        return self.index[key]


def v4_lightshow(show: Show, to_beat) -> dict:
    """A v4 lightshow file. Every field is written, defaults too (an omitted colour-event easing
    means a linear transition and an omitted brightness means off)."""
    basic, boost, filters = _Table(), _Table(), _Table()
    cbox, cev, rbox, rev = _Table(), _Table(), _Table(), _Table()
    groups = []
    for c in show.cues:
        fi = filters.add(f=1, p=1, t=0, r=1 if c.reverse else 0, c=0, n=0, s=0, l=0, d=0)
        if c.kind == "color":
            bi = cbox.add(w=c.w, d=1, s=c.dist, t=1, b=1 if c.dist else 0, e=0)
            lst = [{"b": round(float(off), 4),
                    "i": cev.add(p=1 if mode == "hold" else 0, e=-1 if mode in ("on", "hold") else 0, c=col,
                                 b=round(br, 3), f=0, sb=0, sf=0)} for off, mode, col, br in c.events]
            kind = 1
        else:
            bi = rbox.add(w=c.w, d=1, s=c.dist, t=1, b=1 if c.dist else 0, e=0, a=c.axis, f=0)
            lst = [{"b": round(float(off), 4), "i": rev.add(p=0, e=ease, l=0, r=deg, d=way)}
                   for off, ease, deg, way in c.events]
            kind = 2
        groups.append({"t": kind, "b": round(float(to_beat(c.t)), 4), "g": c.g, "e": [{"f": fi, "e": bi, "l": lst}]})
    return {"version": "4.0.0",
            "basicEvents": [{"b": e["_time"], "i": basic.add(t=e["_type"], i=e["_value"], f=e["_floatValue"])}
                            for e in show.basic_events(to_beat)],
            "basicEventsData": basic.rows,
            "colorBoostEvents": [{"b": round(float(to_beat(t)), 4), "i": boost.add(b=1 if on else 0)} for t, on in show.boost],
            "colorBoostEventsData": boost.rows, "waypoints": [], "waypointsData": [],
            "indexFilters": filters.rows, "eventBoxGroups": groups,
            "lightColorEventBoxes": cbox.rows, "lightColorEvents": cev.rows,
            "lightRotationEventBoxes": rbox.rows, "lightRotationEvents": rev.rows,
            "lightTranslationEventBoxes": [], "lightTranslationEvents": [], "fxEventBoxes": [], "floatFxEvents": [],
            "basicEventTypesWithKeywords": {"d": []}, "useNormalEventsAsCompatibleEvents": True}


def summary(show: Show) -> dict:
    """What the show uses, for the report."""
    sp = spec(show.env)
    kinds: dict = {}
    for c in show.cues:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    return {"environment": show.env, "basic_events": len(show.basic), "boost_switches": len(show.boost),
            "light_groups": len({c.g for c in show.cues if c.kind == "color"}), "group_events": kinds.get("color", 0),
            "turning_groups": len({c.g for c in show.cues if c.kind == "rotation"}),
            "white": bool(sp["white"]) and any(v in (9, 10, 11, 12) for _, _, v, _ in show.basic)
            or any(e[2] == 2 for c in show.cues if c.kind == "color" for e in c.events),
            **show.info}
