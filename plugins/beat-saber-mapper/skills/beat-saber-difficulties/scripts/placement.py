"""Audio -> cubes: which moments get a hit, which hand, which way, where.

How a level is built (each difficulty on its own, with its own random seed):

1. Rhythm. Hit moments are chosen on the beat grid, bar by bar. Strong places in the bar
   come first (beat 1, then 3, then 2 and 4, then half and quarter beats), so easy levels
   keep a steady pulse and harder ones add the music's syncopation. Loud sections get more
   hits, quiet ones fewer, silent ones none.
2. Moves. Every bar plays a short move: one of the song's own moves (a moves file kept with the song,
   or general moves for its type of music), or an idiom: a 4-hit pattern that many human-made
   maps share (learned by analyze_corpus.py). Idioms are picked so that they continue each
   hand's forehand/backhand flow as they are.
3. Accents. The strongest beats get both hands at once: on the very strongest both swing
   the same way; the rest use other two-hand shapes human maps use (more of those on harder
   levels). A song move's own two-hand step is used when it fits.
4. Spots. Every cube is put on a spot human mappers use for that hand and swing at that
   difficulty, the one closest to what the move asks for (e.g. down cuts sit in the bottom
   row, like 96-100% of them do in official maps), within the hand's reach.
5. Safety. Never crossed hands, never hands swinging into each other, never a cube on the
   side another cube's swing enters from; no top row on Easy/Normal, no cubes at eye height
   in the two middle lanes below Expert (they hide what comes next).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import audio as A
from bsmap import DIR_VEC, FLIP, Level, Note, clear_entry_sides, entry_window, offset_for_reaction, swing_parity

MIRROR_DIR = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}
FORE = {0: {1, 3, 6, 7}, 1: {1, 2, 6, 7}}   # forehand directions per hand (red 0, blue 1)
BACK = {0: {0, 2, 4, 5}, 1: {0, 3, 4, 5}}
STRAIGHT = {4: 0, 5: 0, 6: 1, 7: 1}
# swings that move sideways towards the other hand (red: right-ish, blue: left-ish) -> straight
# version with the same forehand/backhand, used when the two hands are side by side
TOWARD_OTHER = {0: {3: 1, 5: 0, 7: 1}, 1: {2: 1, 4: 0, 6: 1}}
LIBRARY_PATH = Path(__file__).resolve().parent.parent / "references" / "moves" / "library.json"

# --- rhythm -----------------------------------------------------------------
BAR_WEIGHT = {0: 1.0, 2: 0.85, 1: 0.6, 3: 0.6}      # beat of the bar (0 = beat 1) -> how strong
HALF_WEIGHT, QUARTER_WEIGHT = 0.35, 0.15
# how much the sound itself counts against the place in the bar: easy levels keep the pulse,
# hard levels follow the music's own rhythm
ONSET_WEIGHT = {"Easy": 0.45, "Normal": 0.6, "Hard": 0.8, "Expert": 1.0, "ExpertPlus": 1.1}
# how strongly the number of hits follows the loudness of a section (official maps vary
# their density by about 26-30% from section to section)
DYNAMICS = {"Easy": 1.5, "Normal": 1.4, "Hard": 1.2, "Expert": 1.1, "ExpertPlus": 1.0}

# --- two-hand hits ------------------------------------------------------------
# Official Beat Games maps: two-hand hits are 11-18% of hit moments, ~90% on whole beats;
# both hands go the SAME way on 92% (Easy), 85% (Normal), 68% (Hard), 57% (Expert),
# 44% (Expert+) of them. Players liked two-hand accents, so a little more than official.
ACCENT_SHARE = {"Easy": 0.2, "Normal": 0.2, "Hard": 0.18, "Expert": 0.17, "ExpertPlus": 0.17}
SAME_WAY_SHARE = {"Easy": 0.92, "Normal": 0.85, "Hard": 0.68, "Expert": 0.57, "ExpertPlus": 0.44}
# a move's two-hand step away from an accent is usually played with one hand
SINGLE_FROM_DOUBLE = {"Easy": 1.0, "Normal": 0.95, "Hard": 0.9, "Expert": 0.85, "ExpertPlus": 0.8}
# official maps: diagonals Easy 1%, Normal 3%, Hard 11%, then free
DIAG_KEEP = {"Easy": 0.0, "Normal": 0.15, "Hard": 0.5, "Expert": 1.0, "ExpertPlus": 1.0}
# share of bars that play an idiom from human maps (the rest: the song's own / its music type's moves)
IDIOM_SHARE = {"Easy": 0.45, "Normal": 0.4, "Hard": 0.4, "Expert": 0.45, "ExpertPlus": 0.45}
# how strongly a cube is pulled to the most-used spots for its swing (easy levels: strongly, so
# they look familiar; hard levels: weakly, so the moves keep their own shape and variety)
POPULAR_PULL = {"Easy": 0.35, "Normal": 0.35, "Hard": 0.35, "Expert": 0.3, "ExpertPlus": 0.3}
# A hand that has rested this long can start a swing either way (human Easy maps do this all
# the time: both hands come down together on the strong beat whatever they did before).
RESET_S = {"Easy": 0.8, "Normal": 0.9, "Hard": 1.2, "Expert": 1.6, "ExpertPlus": 2.0}
# when a move's swing does not fit the hand's flow: how often it is simply reversed (keeps the
# move's line); otherwise the swing human maps most often make after the hand's last one
FLIP_SHARE = {"Easy": 0.1, "Normal": 0.1, "Hard": 0.4, "Expert": 0.5, "ExpertPlus": 0.5}
# Expert and Expert+ spread their cubes over the whole grid (a hand stays on its spot for only
# 10% of swings on Expert+, against 30% on Easy): there the spot is drawn from where human maps
# put that swing, near what the move asks for (this wide, in cells), instead of the nearest one.
SPREAD = {"Expert": 1.0, "ExpertPlus": 2.0}
# official maps: a hand never jumps 3 lanes at once on Easy/Normal (2% of swings on Expert, 8% on Expert+)
MAX_JUMP = {"Easy": 2.3, "Normal": 2.3, "Hard": 2.9, "Expert": 3.2, "ExpertPlus": 3.7}
# harder levels play a move one lane over (or one row up) now and then, like human maps do:
# (chance of a sideways shift, chance of a shift up)
SHIFT = {"Easy": (0.0, 0.0), "Normal": (0.0, 0.0), "Hard": (0.3, 0.0), "Expert": (0.4, 0.0), "ExpertPlus": (0.5, 0.0)}
# official maps: after a one-hand hit, the next one-hand hit is the SAME hand this often (a hand
# doing down-up on its own while the other rests)
SAME_HAND_SHARE = {"Easy": 0.36, "Normal": 0.36, "Hard": 0.33, "Expert": 0.27, "ExpertPlus": 0.26}
REPEAT_MAX = 0.2          # at most this share of bars replay an earlier bar that sounds alike
CELL_MIN_P = 0.04         # a spot must hold at least this share of that hand+swing's cubes in human maps


def load_library() -> dict:
    return json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))["families"]


def turn_angle(d0: int, d1: int) -> float:
    """Degrees one hand turns between two cuts (180 = straight back, the most comfortable)."""
    if d0 == 8 or d1 == 8:
        return 180.0
    (x0, y0), (x1, y1) = DIR_VEC[d0], DIR_VEC[d1]
    cos = (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def comfortable_dir(c: int, prev: int | None, d: int, dt: float, quick_s: float = 0.3) -> int:
    """Consecutive cuts of one hand should turn at least 90 degrees (135 when quick), like in
    human maps. Keeps the forehand/backhand side and picks the closest allowed direction."""
    if prev is None or d == 8 or dt > 1.0:
        return d
    need = 135.0 if dt < quick_s else 90.0
    if turn_angle(prev, d) >= need:
        return d
    side = FORE[c] if d in FORE[c] else BACK[c]
    options = [o for o in side if turn_angle(prev, o) >= need]
    if not options:
        return d
    return min(options, key=lambda o: turn_angle(d, o))


# ---------------------------------------------------------------------------
# rhythm
# ---------------------------------------------------------------------------
def bar_phase(a: A.Audio, beats, mapper_grid: bool = False) -> int:
    """Which beat of the grid is beat 1 of the bar (0-3): where the bass drum and the changes
    in the music (new chord, new section) fall most often. mapper_grid: the grid was set by a
    human mapper, who usually puts beat 0 on a bar line, so beat 0 gets a head start."""
    idx = [i for i in range(1, len(beats) - 1) if 1.0 < beats[i] < a.duration - 1.0]
    if len(idx) < 16:
        return 0
    low, nov = {}, {}
    prev_v = None
    for i in idx:
        f0, f1 = a.frame(beats[i]), a.frame(beats[i + 1])
        low[i] = float(a.flux_low[max(f0 - 2, 0):f0 + 3].max())
        v = a.bands[f0:max(f1, f0 + 1)].mean(axis=0)
        v = v - v.mean()
        if prev_v is not None:
            den = float(np.linalg.norm(v) * np.linalg.norm(prev_v)) + 1e-9
            nov[i] = 1.0 - float(v @ prev_v) / den
        prev_v = v

    def z(d):
        vals = np.array(list(d.values()))
        return {k: (x - vals.mean()) / (vals.std() + 1e-9) for k, x in d.items()}
    zl, zn = z(low), z(nov)
    score = [float(np.mean([zl[i] for i in zl if i % 4 == p])) + float(np.mean([zn[i] for i in zn if i % 4 == p]))
             for p in range(4)]
    if mapper_grid:
        score[0] += 0.5
    return int(np.argmax(score))


def candidate_moments(a: A.Audio, beats, bar: int = 0) -> list[dict]:
    """Quarter-beat grid positions where something can be heard."""
    out = []
    start = 1.5
    loud = np.where(a.rms > 0.08)[0]                       # skip a silent intro / outro
    if len(loud):
        start = max(start, loud[0] * a.hop_s)
        end = min(a.duration - 0.8, loud[-1] * a.hop_s)
    else:
        end = a.duration - 0.8
    for k in range(int((len(beats) + 2) * 4)):
        pos = k / 4.0
        t = A.beat_time(beats, pos)
        if t < start or t > end:
            continue
        whole, half = k % 4 == 0, k % 2 == 0
        pct = a.percentile(t, 0.035)
        need = 0.3 if whole else 0.6 if half else 0.8
        # something must really sound here: a detected onset, or (in dense music, where a hit
        # can hide next to a louder one) clearly raised onset strength
        heard = a.nearest_onset(t) <= 0.05 or (pct >= need and a.strength(t, 0.035) >= 0.12)
        if not heard or pct < min(need, 0.3) or a.loudness(t - 0.1, t + 0.1) < 0.05:
            continue
        metric = BAR_WEIGHT[(k // 4 - bar) % 4] if whole else HALF_WEIGHT if half else QUARTER_WEIGHT
        out.append({"t": t, "pos": pos, "sub": 1.0 if whole else 0.55 if half else 0.25, "metric": metric, "pct": pct,
                    "low": float(a.flux_low[a.frame(t)]), "high": float(a.flux_high[a.frame(t)])})
    return out


def pick_rhythm(moms: list[dict], a: A.Audio, diff: str, sps: float, min_gap: float, whole_share: float,
                bar: int = 0) -> list[dict]:
    """Choose the hit moments, 8 beats (two bars) at a time.

    Within a window the strongest places in the bar are taken first, then the strongest
    sounds; at least `whole_share` of the hits sit on whole beats (human maps: Easy ~93%,
    Normal ~84%, Hard ~64%, Expert ~53%). Windows get hits in proportion to how loud they are."""
    if not moms:
        return []
    dur = moms[-1]["t"] - moms[0]["t"]
    total = max(4, int(round(sps * dur)))
    wins: dict[int, list] = {}
    for m in moms:
        wins.setdefault(int((m["pos"] - bar) // 8), []).append(m)
    energy = {k: a.loudness(v[0]["t"], v[-1]["t"] + 0.3) for k, v in wins.items()}
    med = float(np.median(list(energy.values()))) or 1.0
    # louder sections get more hits; a section with only a few sounds cannot take many
    weights = {k: max(energy[k] / med, 0.25) ** DYNAMICS[diff] * min(1.0, len(v) / 6.0) for k, v in wins.items()}
    ws = sum(weights.values())
    w_on = ONSET_WEIGHT[diff]
    chosen: list[dict] = []
    carry = 0.0
    for k in sorted(wins):
        exact = total * weights[k] / ws + carry
        quota = int(round(exact))
        carry = exact - quota
        if quota <= 0:
            continue
        max_off = int((1.0 - whole_share) * quota + 0.5)
        got, off = [], 0
        for m in sorted(wins[k], key=lambda m: -(m["metric"] + w_on * m["pct"])):
            if len(got) >= quota:
                break
            if m["sub"] < 1.0 and off >= max_off:
                continue
            if all(abs(m["t"] - g["t"]) >= min_gap for g in got) and all(abs(m["t"] - g["t"]) >= min_gap for g in chosen[-6:]):
                got.append(m)
                off += m["sub"] < 1.0
        carry += quota - len(got)                           # what this window could not take goes to the next
        carry = min(carry, 2.0)
        chosen += sorted(got, key=lambda m: m["t"])
    chosen.sort(key=lambda m: m["t"])
    return chosen


# ---------------------------------------------------------------------------
# vocabulary learned from human maps
# ---------------------------------------------------------------------------
def _hands(step: dict) -> list[list[int]]:
    return [[c, *step[key]] for c, key in ((0, "L"), (1, "R")) if key in step]


def _mirror_steps(steps: list[dict]) -> list[dict]:
    out = []
    for s in steps:
        m = {}
        for c, x, y, d in _hands(s):
            m["R" if c == 0 else "L"] = [3 - x, y, MIRROR_DIR[d]]
        out.append(m)
    return out


def _first_parities(steps: list[dict]) -> dict:
    """Forehand/backhand each hand needs for its first cube of the pattern, {hand: parity};
    {"bad": True} when a hand's cubes do not alternate (such a pattern is not used)."""
    first, last = {}, {}
    for s in steps:
        for c, x, y, d in _hands(s):
            p = swing_parity(c, d)
            if c in last and last[c] == p:
                return {"bad": True}
            first.setdefault(c, p)
            last[c] = p
    return first


class Vocabulary:
    """What human mappers do at one difficulty: where each hand's swings sit, common 4-hit
    idioms, common two-hand shapes."""

    def __init__(self, stats: dict, diff: str):
        self.diff = diff
        pos = stats["patterns"][diff]["pos"]                 # [c][d][x][y] counts
        self.cell_p: dict = {}
        for c in (0, 1):
            for d in range(8):
                tot = sum(sum(col) for col in pos[c][d]) or 1
                self.cell_p[(c, d)] = {(x, y): pos[c][d][x][y] / tot for x in range(4) for y in range(3)}
        self.trans = stats["patterns"][diff]["trans"]        # [prev d][d] counts, for the left hand (mirror for the right)
        idi = stats.get("idioms", {})
        order = sorted(idi, key=lambda k: abs(list(idi).index(k) - list(idi).index(diff))) if diff in idi else []
        self.idioms: list[dict] = []
        for k in order:                                     # this difficulty first, neighbours if it has few
            for it in idi[k]["idioms"]:
                for steps in (it["steps"], _mirror_steps(it["steps"])):
                    fp = _first_parities(steps)
                    if "bad" in fp or not all(self.cell_ok(x, y, c) for s in steps for c, x, y, _ in _hands(s)):
                        continue
                    self.idioms.append({"steps": steps, "w": it["n"] ** 0.5, "first": fp})
            if len(self.idioms) >= 40:
                break
        self.shapes: list[dict] = []
        for k in order:
            for it in idi[k]["shapes"]:
                base = {"L": it["L"], "R": it["R"]}
                for s in (base, _mirror_steps([base])[0]):
                    (_, x0, y0, d0), (_, x1, y1, d1) = _hands(s)
                    if d0 == 8 or d1 == 8 or x0 > x1 or (x0, y0) == (x1, y1) or not (self.cell_ok(x0, y0, 0) and self.cell_ok(x1, y1, 1)):
                        continue
                    if d0 in TOWARD_OTHER[0] and d1 in TOWARD_OTHER[1]:
                        continue                            # hands swinging into each other: never
                    if y0 == y1 and x1 - x0 == 1 and (d0 in TOWARD_OTHER[0] or d1 in TOWARD_OTHER[1]):
                        continue
                    self.shapes.append({"L": (x0, y0, d0), "R": (x1, y1, d1), "w": it["n"] ** 0.7})
            if len(self.shapes) >= 24:
                break

    def usual_next(self, rng, c: int, prev: int | None, parity: str) -> int:
        """A swing with this forehand/backhand, drawn from what human maps do after `prev`."""
        allowed = [d for d in (FORE if parity == "fore" else BACK)[c] if d not in STRAIGHT or DIAG_KEEP[self.diff] > 0]
        if prev is None or prev == 8:
            return 1 if parity == "fore" else 0
        row = self.trans[prev if c == 0 else MIRROR_DIR[prev]]
        w = [row[d if c == 0 else MIRROR_DIR[d]] + 1 for d in allowed]
        return rng.choices(allowed, weights=w)[0]

    def cell_ok(self, x: int, y: int, c: int | None = None) -> bool:
        if y == 2 and self.diff in ("Easy", "Normal"):
            return False                                    # high cubes hide the next ones
        if c is not None and self.diff in ("Easy", "Normal") and x == (3 if c == 0 else 0):
            return False                                    # a hand never goes to the far lane on easy levels
        if x in (1, 2) and y == 1 and self.diff in ("Easy", "Normal", "Hard"):
            return False                                    # eye height, straight ahead
        return True

    def snap(self, c: int, d: int, want: tuple[int, int], prev: tuple[int, int] | None, dt: float, rng=None) -> tuple[int, int]:
        """The spot human maps use for this hand and swing that is closest to `want`,
        within reach of where the hand was."""
        quick = 2 if self.diff in SPREAD else 1             # the hardest levels move further in a short time
        reach = 9 if prev is None else quick if dt < 0.35 else quick + 1 if dt < 0.6 else 3
        best, best_v = None, -1e9
        probs = self.cell_p[(c, d)]
        spread = SPREAD.get(self.diff)
        if spread and rng is not None:
            cells, w = [], []
            for (x, y), p in probs.items():
                if p < CELL_MIN_P / 2 or not self.cell_ok(x, y, c):
                    continue
                if prev is not None and (abs(x - prev[0]) > reach or abs(y - prev[1]) > reach
                                         or math.hypot(x - prev[0], y - prev[1]) > MAX_JUMP[self.diff]):
                    continue
                v = p * math.exp(-((x - want[0]) ** 2 + (y - want[1]) ** 2) / (2 * spread ** 2))
                cells.append((x, y))
                w.append(v * (0.35 if (x, y) == prev else 1.0))
            if cells:
                return rng.choices(cells, weights=w)[0]
        for (x, y), p in probs.items():
            if not self.cell_ok(x, y, c):
                continue
            if prev is not None and (abs(x - prev[0]) > reach or abs(y - prev[1]) > reach
                                     or math.hypot(x - prev[0], y - prev[1]) > MAX_JUMP[self.diff]):
                continue
            if p < CELL_MIN_P and (x, y) != want:
                continue
            v = POPULAR_PULL[self.diff] * math.log(max(p, 1e-3)) - ((x - want[0]) ** 2 + (y - want[1]) ** 2) / (2 * 0.8 ** 2)
            if p < CELL_MIN_P:
                v -= 2.5                                    # asked for, but mappers hardly ever put this swing here
            if v > best_v:
                best, best_v = (x, y), v
        if best is None:                                    # nothing in reach: stay as close as allowed
            x = want[0] if prev is None else min(max(want[0], prev[0] - reach), prev[0] + reach)
            y = want[1] if prev is None else min(max(want[1], prev[1] - reach), prev[1] + reach)
            if not self.cell_ok(x, y, c):
                x, y = (min(x, 2) if c == 0 else max(x, 1)), 0
            best = (x, y)
        return best


# ---------------------------------------------------------------------------
# the level
# ---------------------------------------------------------------------------
def phrase_fingerprints(a: A.Audio, beats, bar: int) -> dict[int, np.ndarray]:
    """Band-energy fingerprint of every bar (to spot bars that sound alike)."""
    fp = {}
    for k in range(bar, len(beats) - 4, 4):
        i0, i1 = a.frame(beats[k]), a.frame(beats[k + 4])
        if i1 - i0 < 8:
            continue
        v = np.concatenate([p.mean(axis=0) for p in np.array_split(a.bands[i0:i1], 4)])
        v = v - v.mean()
        fp[(k - bar) // 4] = v / (np.linalg.norm(v) + 1e-9)
    return fp


def build_level(a: A.Audio, beats, stats: dict, diff: str, rng, bpm: float, tg: dict, own_moves: dict | None = None,
                bar: int | None = None, whole_share: float = 0.6):
    """One level from the audio. own_moves: {name: {"steps": [...]}} (the song's choreography or
    its music type's moves); None = idioms only. Returns (Level, {id(note): beat position})."""
    if bar is None:
        bar = bar_phase(a, beats)
    voc = Vocabulary(stats, diff)
    own = {k: v["steps"] for k, v in (own_moves or {}).items() if v.get("steps")}
    moms = candidate_moments(a, beats, bar)
    # the density target counts swings; a two-hand hit is two swings in one moment
    doubles = ACCENT_SHARE[diff]
    chosen = pick_rhythm(moms, a, diff, tg["sps"] / (1.0 + doubles), tg["min_any_gap"], whole_share, bar)

    last_t = {0: -9.0, 1: -9.0}
    last_d: dict = {0: None, 1: None}
    last_xy: dict = {0: None, 1: None}
    last_par: dict = {0: None, 1: None}
    notes: list[Note] = []
    pos_of: dict = {}

    def parity_for(c, t):
        if last_par[c] is None or t - last_t[c] > 2.0:
            return "fore"
        return "back" if last_par[c] == "fore" else "fore"

    def place(c, m, d, xy):
        n = Note(m["t"] * bpm / 60.0, xy[0], xy[1], c, d, 0, m["t"])
        last_t[c], last_d[c], last_xy[c], last_par[c] = m["t"], d, xy, swing_parity(c, d)
        notes.append(n)
        pos_of[id(n)] = m["pos"]
        return n

    def realize(c, x, y, d, t, par=None):
        """A move's cube for this hand, bent to the hand's flow and put on a spot mappers use."""
        if d in STRAIGHT and rng.random() >= DIAG_KEEP[diff]:
            d = STRAIGHT[d]
        dt = t - last_t[c]
        if swing_parity(c, d) != (par or parity_for(c, t)):
            if par or d in STRAIGHT or rng.random() < FLIP_SHARE[diff]:
                d = FLIP[d]
            else:
                d = voc.usual_next(rng, c, last_d[c] if dt <= 2.0 else None, parity_for(c, t))
        if par is None:
            d = comfortable_dir(c, last_d[c] if dt <= 2.0 else None, d, dt, 0.5 if diff in SPREAD else 0.3)
        return d, voc.snap(c, d, (x, y), last_xy[c] if dt <= 2.0 else None, dt, rng)

    def accent_parities(t, very: bool):
        """The swing each hand makes on an accent. On a very strong beat a rested hand joins
        the other one's swing, so both can go the same way."""
        pl, pr = parity_for(0, t), parity_for(1, t)
        if very and pl != pr:
            free = [t - last_t[c] >= RESET_S[diff] for c in (0, 1)]
            if free[0] and free[1]:
                pl = pr = "fore"
            elif free[0]:
                pl = pr
            elif free[1]:
                pr = pl
        return pl, pr

    def tidy_pair(p0, p1):
        """Two cubes at one moment (left hand first): never crossed, on one spot, or swinging into each other."""
        (c0, d0, (x0, y0)), (c1, d1, (x1, y1)) = p0, p1
        if x0 > x1 or (x0, y0) == (x1, y1):
            x0, x1 = min(x0, x1, 1), max(x0, x1, 2)
        if (d0 in TOWARD_OTHER[0] and d1 in TOWARD_OTHER[1]) or (y0 == y1 and x1 - x0 == 1):
            d0, d1 = TOWARD_OTHER[0].get(d0, d0), TOWARD_OTHER[1].get(d1, d1)
        return [c0, d0, (x0, y0)], [c1, d1, (x1, y1)]

    # accents: the strongest whole-beat moments (loud hit + bass drum), preferring beats 1 and 3
    accent_ids: set[int] = set()
    very_ids: set[int] = set()
    if chosen:
        low_sorted = np.sort([m["low"] for m in chosen])
        acc = sorted(((0.6 * m["pct"] + 0.4 * np.searchsorted(low_sorted, m["low"]) / len(low_sorted)
                       + 0.25 * (m["metric"] - 0.6), i) for i, m in enumerate(chosen) if m["sub"] == 1.0), reverse=True)
        top_acc = acc[:int(doubles * len(chosen))]
        accent_ids = {i for _, i in top_acc}
        very_ids = {i for _, i in top_acc[:int(round(SAME_WAY_SHARE[diff] * len(top_acc)))]}
    last_shape = [None]

    def learned_shape(t, very: bool, pl, pr):
        fits = [s for s in voc.shapes if swing_parity(0, s["L"][2]) == pl and swing_parity(1, s["R"][2]) == pr]

        def reachable(s):
            for c, key in ((0, "L"), (1, "R")):
                dt = t - last_t[c]
                if last_xy[c] is not None and dt < 0.6:
                    r = 1 if dt < 0.35 else 2
                    if abs(s[key][0] - last_xy[c][0]) > r or abs(s[key][1] - last_xy[c][1]) > r:
                        return False
            return True
        pool = [s for s in fits if (s["L"][2] == s["R"][2]) == very and reachable(s)]
        if not pool and very:
            return None                                     # the plain same-way shape below
        pool = pool or [s for s in fits if reachable(s)] or fits
        if not pool:
            return None
        fresh = [s for s in pool if s is not last_shape[0]] or pool
        s = rng.choices(fresh, weights=[x["w"] for x in fresh])[0]
        last_shape[0] = s
        return [0, s["L"][2], (s["L"][0], s["L"][1])], [1, s["R"][2], (s["R"][0], s["R"][1])]

    def fallback_shape(pl, pr):
        if pl == pr:
            d = 1 if pl == "fore" else 0
            return [0, d, (1, 0)], [1, d, (2, 0)]
        d = 3 if pl == "fore" else 2                        # left forehand + right backhand: both to the right
        return ([0, d, (0, 1)], [1, d, (2, 0)]) if d == 3 else ([0, d, (1, 0)], [1, d, (3, 1)])

    # moves, bar by bar
    fps = phrase_fingerprints(a, beats, bar)
    ks = sorted(fps)
    best_prev = [max(float(fps[k] @ fps[j]) for j in ks[:i] if j < k - 1) for i, k in enumerate(ks) if any(j < k - 1 for j in ks[:i])]
    alike = max(0.8, float(np.percentile(best_prev, 75))) if best_prev else 1.1
    plans: dict[int, dict] = {}
    memory: dict[int, dict] = {}                            # bar -> {beat offset: what was placed}
    repeated = replayed = 0
    last_idiom = [None]

    def next_idiom(t):
        need = {c: parity_for(c, t) for c in (0, 1)}
        fit = [it for it in voc.idioms if all(it["first"].get(c, need[c]) == need[c] for c in (0, 1))]
        pool = [it for it in fit if it is not last_idiom[0]] or fit or voc.idioms
        if not pool:
            return None
        it = rng.choices(pool, weights=[x["w"] for x in pool])[0]
        last_idiom[0] = it
        return it["steps"]

    def plan_for(k: int, t: float) -> dict:
        nonlocal repeated
        if k in plans:
            return plans[k]
        plan = None
        f = fps.get(k)
        if f is not None and repeated < REPEAT_MAX * (len(plans) + 1):
            best = max(((float(f @ fps[j]), j) for j in plans if j in fps and j < k - 1), default=(0, None))
            if best[0] >= alike and rng.random() < 0.6:     # sounds like an earlier bar: may dance the same way
                plan = {**plans[best[1]], "copy_of": best[1], "i": 0}
                repeated += 1
        if plan is None:
            prev = plans.get(k - 1)
            if prev is not None and prev.get("left", 0) > 0 and prev["kind"] == "own":
                plan = {**prev, "left": prev["left"] - 1, "copy_of": None}      # a song move lasts 1-2 bars
            elif own and (rng.random() >= IDIOM_SHARE[diff] or not voc.idioms):
                names = [n for n in own if not prev or n != prev.get("name")] or list(own)
                name = rng.choice(names)
                steps = own[name]
                if rng.random() < 0.5:
                    steps = _mirror_steps(steps)
                if rng.random() < 0.3:
                    steps = steps[::-1]
                plan = {"kind": "own", "name": name, "steps": steps, "i": 0, "left": rng.choice([0, 1, 1]), "copy_of": None}
            else:
                plan = {"kind": "idiom", "name": None, "steps": next_idiom(t) or [], "i": 0, "left": 0, "copy_of": None}
            px, py = SHIFT[diff]
            plan["dx"] = rng.choice((-1, 1)) if rng.random() < px else 0
            plan["dy"] = 1 if rng.random() < py else 0
        plans[k] = plan
        return plan

    def shifted(hands, plan):
        dx, dy = plan.get("dx", 0), plan.get("dy", 0)
        if not (dx or dy):
            return hands
        return [[c, min(max(x + dx, 0), 3), min(y + dy, 2), d] for c, x, y, d in hands]

    single = {"last": None, "pairs": 0, "same": 0}          # runs of one-hand hits

    def note_moment(placed):
        if len(placed) == 1:
            c = placed[0][0]
            if single["last"] is not None:
                single["pairs"] += 1
                single["same"] += c == single["last"]
            single["last"] = c
        else:
            single["last"] = None

    def remember(k, m, placed):
        memory.setdefault(k, {})[round((m["pos"] - bar - k * 4) * 4) / 4] = tuple((c, d, tuple(xy)) for c, d, xy in placed)

    for i, m in enumerate(chosen):
        t = m["t"]
        ok = {c: t - last_t[c] >= tg["min_hand_gap"] for c in (0, 1)}
        k = int((m["pos"] - bar) // 4)
        plan = plan_for(k, t)
        off = round((m["pos"] - bar - k * 4) * 4) / 4
        tpl = memory.get(plan["copy_of"], {}).get(off) if plan["copy_of"] is not None else None
        if tpl is not None and all(ok[c] and parity_for(c, t) == swing_parity(c, d) for c, d, _ in tpl):
            for c, d, xy in tpl:
                place(c, m, d, xy)
            memory.setdefault(k, {})[off] = tpl
            replayed += len(tpl)
            note_moment(tpl)
            continue
        if i in accent_ids and ok[0] and ok[1]:
            very = i in very_ids
            pl, pr = accent_parities(t, very)
            pair = None
            if plan["kind"] == "own":
                # the song move's own two-hand step, when it fits this accent
                two = [s for s in plan["steps"] if len(s) == 2]
                if two:
                    (c0, x0, y0, d0), (c1, x1, y1, d1) = shifted(_hands(two[plan["i"] % len(two)]), plan)
                    r0, r1 = realize(c0, x0, y0, d0, t, pl), realize(c1, x1, y1, d1, t, pr)
                    cand = tidy_pair([0, r0[0], r0[1]], [1, r1[0], r1[1]])
                    if (cand[0][1] == cand[1][1]) == very and cand[0][2] != cand[1][2]:
                        pair = cand
            pair = pair or learned_shape(t, very, pl, pr) or fallback_shape(pl, pr)
            pair = tidy_pair(*pair)
            for c, d, xy in pair:
                place(c, m, d, xy)
            remember(k, m, pair)
            note_moment(pair)
            continue
        steps = plan["steps"]
        if plan["kind"] == "idiom" and plan["i"] >= len(steps):
            steps = plan["steps"] = next_idiom(t) or steps   # an idiom is played once, then the next one
            plan["i"] = 0
        if not steps:
            continue
        step = steps[plan["i"] % len(steps)]
        plan["i"] += 1
        hands = shifted(_hands(step), plan)
        if len(hands) == 2 and rng.random() < SINGLE_FROM_DOUBLE[diff]:
            hands = [rng.choice(hands)]                     # two hands are kept for the accents
        ls = single["last"]
        if (len(hands) == 1 and ls is not None and hands[0][0] != ls and ok[ls] and t - last_t[ls] >= 0.4
                and single["same"] < SAME_HAND_SHARE[diff] * (single["pairs"] + 1)):
            c, x, y, d = hands[0]                           # the hand that just hit goes again (mirrored step)
            hands = [[ls, 3 - x, y, MIRROR_DIR[d]]]
        usable = [h for h in hands if ok[h[0]]]
        if not usable and len(hands) == 1:
            c, x, y, d = hands[0]
            if ok[1 - c]:                                   # this hand is busy: the other hand, mirrored
                usable = [[1 - c, 3 - x, y, MIRROR_DIR[d]]]
        if not usable:
            continue
        placed = []
        for c, x, y, d in sorted(usable):
            d, xy = realize(c, x, y, d, t)
            placed.append([c, d, xy])
        if len(placed) == 2:
            placed = list(tidy_pair(*placed))
            if placed[0][2] == placed[1][2]:
                placed = placed[:1]
        else:
            c, d, (x, y) = placed[0]
            o = 1 - c
            # the other hand hit right next to this one a moment ago: don't swing into it
            if last_xy[o] is not None and t - last_t[o] < 0.2 and last_xy[o][1] == y and abs(last_xy[o][0] - x) == 1:
                placed[0][1] = TOWARD_OTHER[c].get(d, d)
        for c, d, xy in placed:
            place(c, m, d, xy)
        remember(k, m, placed)
        note_moment(placed)

    notes.sort(key=lambda n: (n.b, n.c))
    # final safety passes over two-hand hits: never crossed, never swinging into each other,
    # never a cube on the side another cube's swing enters from
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 3), []).append(n)

    def no_clash():
        for grp in by_t.values():
            rs = [n for n in grp if n.c == 0]
            bs = [n for n in grp if n.c == 1]
            if len(rs) == 1 and len(bs) == 1:
                r, b = rs[0], bs[0]
                if r.x > b.x or (r.x, r.y) == (b.x, b.y):
                    r.x, b.x = min(r.x, b.x, 1), max(r.x, b.x, 2)
                if (r.y == b.y and b.x - r.x == 1) or (r.d in TOWARD_OTHER[0] and b.d in TOWARD_OTHER[1]):
                    r.d = TOWARD_OTHER[0].get(r.d, r.d)
                    b.d = TOWARD_OTHER[1].get(b.d, b.d)
    for _ in range(6):                                      # until both rules hold at once
        no_clash()
        if not clear_entry_sides(notes, entry_window(tg["njs"])):
            break
    if diff == "Easy":
        for n in notes:
            n.d = STRAIGHT.get(n.d, n.d)
    lvl = Level(diff, "Standard", f"{diff}Standard.generated.dat", "2.6.0", tg["njs"],
                offset_for_reaction(bpm, tg["njs"], tg["reaction_ms"]), notes, [], [])
    lvl.stats_note = {"replayed_share": round(replayed / max(len(notes), 1), 2), "repeated_bars": repeated,
                      "bars": len(plans), "bar_phase": bar}
    return lvl, pos_of
