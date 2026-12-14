"""Where the sabers are, as the preview draws them, so Python can tell how near a bomb comes to them.

    python scripts/sabers.py "<song folder>" [--levels Hard,Expert]   # every bomb's distance to the blades

A port of the saber motion in preview_page.html (cutsOf, cutStrengths, swingKeys, swingTrack, poseAt,
arcAt, the body's wall dodge and punch, saberRaw) and of its bomb dodge (bombShifts, saberAt). A
blade's natural path (no bomb dodge) is what a generated bomb keeps clear of, BLADE_CLEAR from its
centre: the song builder places its bombs off it (elements.make_bombs, clear_bomb_paths), check.py and
the preview mark a generated level's bomb on it, and fix_cubes.py moves an older song's bomb off it.
In a human-made level the preview marks a bomb only when its sabers cannot get around it even when
they dodge (the blade is cutting a block right there). Keep this in step with the page: a change to
the saber motion there is a change here (tools/selftest.py checks the numbers they share; the motion
itself matched the page's to about a centimetre at every bomb of a song when it was written).

Times are seconds, positions metres: x to the right, y up, z towards the player (the cutting plane at
z = 0, the hands behind it).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path

# the page's world layout and saber constants (keep in step with preview_page.html)
LANE_W, ROW_H, ROW0 = 0.6, 0.55, 0.8
CAM_Z = -2.3
TIP_Z, HAND_Z, BLADE = 0.0, -0.75, 1.15
DIR_VEC = ((0, 1), (0, -1), (-1, 0), (1, 0), (-0.7071, 0.7071), (0.7071, 0.7071), (-0.7071, -0.7071), (0.7071, -0.7071), (0, 0))
HEAD_Z, HEAD_Y, HEAD_R, LEAN_MAX, DODGE_DT, DODGE_EASE = -0.9, 1.7, 0.35, 0.75, 0.02, 0.32
ARC_OUT = 0.18
# bombs (the page uses the same numbers)
BLADE_CLEAR = 0.4     # m from a bomb's centre to a blade: clear of it (its spikes reach 0.3 m)
PLACE_MARGIN = 0.05   # a new bomb keeps this much more (the page hears the music from the song's own file)
BOMB_TOUCH = 0.25     # a blade nearer than this to a bomb's centre goes through its spikes
BOMB_WIN = 0.25       # s: the preview's saber eases aside over this long before the bomb and back after it
PUSH_STEP, PUSH_MAX = 0.02, 0.8   # m: how far aside it may ease the blade, in steps of this
PUSH_DIRS = 16        # directions (in the cutting plane) it tries
WINDOW = 31           # moments looked at while a bomb passes the blade: from 0.5 m in front of the cutting plane to 1 m behind it


def lane_x(x: float) -> float:
    return (x - 1.5) * LANE_W


def row_y(y: float) -> float:
    return ROW0 + y * ROW_H


def wall_y(v: float) -> float:
    return 0.0 if v <= 0 else ROW0 - ROW_H / 2 + v * ROW_H


def js_round(x: float) -> int:
    """JavaScript's Math.round (halves round up, not to even)."""
    return math.floor(x + 0.5)


def norm3(v):
    m = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
    return (v[0] / m, v[1] / m, v[2] / m)


def dot3(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _acos(x: float) -> float:
    return math.acos(max(-1.0, min(1.0, x)))


def ease_both(u: float) -> float:
    return u * u * (3 - 2 * u)


def bez(p0, p1, p2, p3, u):
    v = 1 - u
    return v * v * v * p0 + 3 * v * v * u * p1 + 3 * v * u * u * p2 + u * u * u * p3


def bomb_window(t: float, njs: float) -> list[float]:
    """The moments a bomb arriving at t is near the blades: from 0.5 m in front of the cutting plane to
    1 m behind it (the blade reaches from the hand, behind the plane, to in front of it)."""
    return [t - 0.5 / njs + k * (1.5 / njs) / (WINDOW - 1) for k in range(WINDOW)]


def seg_dist(p, a, b) -> float:
    """Distance from point p to the segment a-b (3D)."""
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ap = (p[0] - a[0], p[1] - a[1], p[2] - a[2])
    L = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]
    u = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / L if L else 0.0
    u = max(0.0, min(1.0, u))
    return math.sqrt((ap[0] - u * ab[0]) ** 2 + (ap[1] - u * ab[1]) ** 2 + (ap[2] - u * ab[2]) ** 2)


def swing_dir(cube, d, th, hand):
    """The blade's direction in a cut's swing plane: th = 0 points at the block, th > 0 is turned back
    against the cut (wound up), th < 0 on along it (followed through)."""
    f = norm3((cube[0] - hand[0], cube[1] - hand[1], TIP_Z - hand[2]))
    e = (-d[0], -d[1], 0.0)
    k = dot3(e, f)
    e = norm3((e[0] - k * f[0], e[1] - k * f[1], e[2] - k * f[2]))
    cs, sn = math.cos(th), math.sin(th)
    return (cs * f[0] + sn * e[0], cs * f[1] + sn * e[1], cs * f[2] + sn * e[2])


def slerp3(a, b, u, via=None):
    w = _acos(dot3(a, b))
    if w > 2.9 and via is not None:
        return slerp3(a, via, u * 2) if u < 0.5 else slerp3(via, b, u * 2 - 1)
    if w < 1e-3:
        return norm3((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u))
    s = math.sin(w)
    ka, kb = math.sin((1 - u) * w) / s, math.sin(u * w) / s
    return norm3((ka * a[0] + kb * b[0], ka * a[1] + kb * b[1], ka * a[2] + kb * b[2]))


def rest_key(c: int, t: float) -> dict:
    """Relaxed: the hand at the waist, the blade pointing forward, a little down and out."""
    return {"t": t, "rest": True, "hand": (-0.3 if c == 0 else 0.3, 0.92), "hz": 0.0,
            "dir": norm3((-0.3 if c == 0 else 0.3, -0.32, 0.9))}


# ---------- how hard the music hits (the page's onset curve) ----------

_ONSETS: dict = {}


def _fast_len(n: int, step: int = 1) -> int:
    """The smallest length >= n, a multiple of step, whose prime factors are 2, 3 and 5 only (a
    fast FFT size); n itself when step has other prime factors."""
    s = step
    for p in (2, 3, 5):
        while s % p == 0:
            s //= p
    if s != 1:
        return n
    best, p2 = None, 1
    while p2 < 2 * n + 2:
        p3 = p2
        while p3 < 2 * n + 2:
            p5 = p3
            while p5 < 2 * n + 2:
                if p5 >= n and p5 % step == 0 and (best is None or p5 < best):
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best or n


def page_onset(path) -> tuple | None:
    """The page's onset curve of an audio file (preview_page.html analyseSong): (env, loud, dt), the
    sharpness of each loudness jump (mostly in the low end) and how loud the part is, both 0-1, every
    256 samples at 22050 Hz. None when the file cannot be read (the swings then use the map's own
    accents, as the page does without the audio)."""
    path = Path(path)
    try:
        key = (str(path.resolve()), path.stat().st_mtime_ns)
    except OSError:
        return None
    if key in _ONSETS:
        return _ONSETS[key]
    try:
        import numpy as np
        import soundfile as sf
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001  (no audio libraries or an unreadable file: no music strength)
        _ONSETS[key] = None
        return None
    y = y[:, :2].mean(axis=1).astype(np.float64)
    SR, HOP = 22050, 256
    # (the FFTs run on the audio padded with silence to a length made of small factors: a song's
    # own length can have large prime factors, which makes them several times slower)
    if sr != SR and len(y):                                 # (the page decodes at 22050 Hz)
        n_out = max(1, int(round(len(y) * SR / sr)))
        q = sr // math.gcd(int(sr), SR)                      # (a padded length that resamples exactly)
        L = _fast_len(len(y), q)
        n_out_l = L * SR // sr
        spec = np.fft.rfft(y, L)
        keep = n_out_l // 2 + 1
        spec = spec[:keep] if len(spec) >= keep else np.pad(spec, (0, keep - len(spec)))
        y = (np.fft.irfft(spec, n=n_out_l) * (n_out_l / L))[:n_out]
    n = len(y) // HOP
    if n < 8:
        _ONSETS[key] = None
        return None
    k = 1 - math.exp(-2 * math.pi * 160 / SR)               # the page's one-pole low pass at 160 Hz
    m = len(y)
    L = _fast_len(m)
    f = np.fft.rfftfreq(L, 1.0 / SR)
    H = k / (1 - (1 - k) * np.exp(-2j * math.pi * f / SR))
    lp = np.fft.irfft(np.fft.rfft(y, L) * H, n=L)[:m]
    ea = (y[:n * HOP].reshape(n, HOP) ** 2).sum(axis=1)
    el = (lp[:n * HOP].reshape(n, HOP) ** 2).sum(axis=1)
    all_ = np.log(1e-7 + ea / HOP).astype(np.float32)
    low = np.log(1e-7 + el / HOP).astype(np.float32)
    env = np.zeros(n, dtype=np.float32)
    ma = (all_[3:-1] + all_[2:-2] + all_[1:-3] + all_[0:-4]) / 4
    ml = (low[3:-1] + low[2:-2] + low[1:-3] + low[0:-4]) / 4
    env[4:] = 0.4 * np.maximum(0, all_[4:] - ma) + 0.6 * np.maximum(0, low[4:] - ml)

    def pct(arr, q):
        c = np.sort(arr)
        return float(c[min(len(c) - 1, int(math.floor(q * len(c))))])
    top = pct(env, 0.985) or 1.0
    quiet, loud = pct(all_, 0.1), pct(all_, 0.99)
    env = np.minimum(1, env / top).astype(np.float32)
    all_ = np.clip((all_ - quiet) / ((loud - quiet) or 1.0), 0, 1).astype(np.float32)
    _ONSETS[key] = (env, all_, HOP / SR)
    return _ONSETS[key]


# ---------- the sabers ----------

class Blades:
    """Both sabers of one level, moving as the preview moves them.

    notes: (t, x, y, colour, direction) in time order; arcs: dicts with t, tt (seconds), c, x, y, d,
    mu, tx, ty, tc, tmu; walls: (t0, t1, x, y, w, h); lights: [t, type, value, ...] in time order;
    bombs: (t, x, y) (only the bomb dodge needs them); onset: page_onset() of the song's audio;
    duration: the page's (the latest block or wall end of any level, plus 2 s); tempo: the level's tempo
    map as the page has it (preview.tempo_map: [seconds, beat, BPM] where each tempo starts), for the
    beats a cut is on; without it one tempo, `bpm`, from 0 s."""

    def __init__(self, notes, *, bpm: float, njs: float, arcs=(), walls=(), lights=(), bombs=(), onset=None,
                 duration: float | None = None, dodge: bool = True, tempo=None):
        self.bpm, self.njs = float(bpm), float(njs) if njs and njs > 0.01 else 16.0
        self.tempo = [tuple(float(v) for v in m) for m in tempo] if tempo else [(0.0, 0.0, self.bpm)]
        self.notes = [tuple(n) for n in notes]
        self.arcs = list(arcs)
        self.walls = [tuple(w) for w in walls]
        self.lights = list(lights)
        self.bombs = [tuple(b) for b in bombs]              # (in the level's order, as the page has them)
        self.onset = onset
        end = max((n[0] for n in self.notes), default=0.0)
        for w in self.walls:
            end = max(end, w[1])
        self.duration = duration if duration is not None else end + 2
        self.dodge = dodge
        self._light_t = [e[0] for e in self.lights]
        self.cuts = self._cuts()
        self._track: dict = {}
        self._track_t: dict = {}
        self._arcs: dict | None = None
        self._dodge_path = None
        self._shifts: dict = {}

    # -- cuts (cutsOf, cutStrengths) --
    def _music_hit(self, t: float):
        if self.onset is None:
            return None
        env, loud, dt = self.onset
        f0 = max(0, math.floor((t - 0.05) / dt))
        f1 = min(len(env) - 1, math.ceil((t + 0.035) / dt))
        if f1 < f0:
            return 0.0
        return 0.75 * float(env[f0:f1 + 1].max()) + 0.25 * float(loud[f0:f1 + 1].max())

    def _cuts(self):
        cuts = ([], [])
        for n in self.notes:
            c = n[3]
            if c not in (0, 1):
                continue
            hand = cuts[c]
            X, Y = lane_x(n[1]), row_y(n[2])
            last = hand[-1] if hand else None
            if last is not None and n[0] - last["t"] <= 0.03:
                last["k"] += 1
                last["x"] += (X - last["x"]) / last["k"]
                last["y"] += (Y - last["y"]) / last["k"]
                if last["dot"] and n[4] != 8:
                    last["dx"], last["dy"] = _dir(n[4])
                    last["dot"] = False
                continue
            v = _dir(n[4])
            hand.append({"t": n[0], "x": X, "y": Y, "dx": v[0], "dy": v[1], "dot": n[4] == 8, "k": 1})
        for hand in cuts:
            for i, cut in enumerate(hand):
                if not cut["dot"]:
                    continue
                p = hand[i - 1] if i else None
                cut["dx"], cut["dy"] = (-p["dx"], -p["dy"]) if p else (0, -1)
                cut["dot"] = False
        self._strengths(cuts)
        self.punch = []
        for c in (0, 1):
            for i, cut in enumerate(cuts[c]):
                before = cut["t"] - cuts[c][i - 1]["t"] if i else 9
                cut["P"] = cut["s"] * max(0.3, min(1, (before - 0.15) / 0.45))
                if cut["P"] > 0.5:
                    self.punch.append((cut["t"], cut["P"], -1 if c == 0 else 1))
        self.punch.sort(key=lambda p: p[0])
        self._punch_t = [p[0] for p in self.punch]
        return cuts

    def _beat(self, t: float) -> float:
        """The beat at t seconds on the level's tempo map, as the page's secToBeat counts it (until 1.9.1
        both counted at the song's one BPM: off after a tempo change)."""
        tm, k = self.tempo, 0
        while k + 1 < len(tm) and tm[k + 1][0] <= t:
            k += 1
        return tm[k][1] + (t - tm[k][0]) * tm[k][2] / 60.0

    def _strengths(self, cuts):
        lst = []
        other_t = [[k["t"] for k in cuts[c]] for c in (0, 1)]
        for c in (0, 1):
            for i, cut in enumerate(cuts[c]):
                b = self._beat(cut["t"])
                fr = b - js_round(b)
                on = abs(fr) < 0.07
                metric = 1 if on and js_round(b) % 4 == 0 else 0.65 if on else 0.35 if abs(abs(fr) - 0.5) < 0.07 else 0.15
                ot = other_t[1 - c]
                j = bisect.bisect_left(ot, cut["t"] - 0.03)
                both = 1 if j < len(ot) and ot[j] <= cut["t"] + 0.03 else 0
                gap = min(1, (cut["t"] - cuts[c][i - 1]["t"]) / 0.8) if i else 1
                light = 0
                j = bisect.bisect_left(self._light_t, cut["t"] - 0.03)
                while j < len(self.lights) and self.lights[j][0] <= cut["t"] + 0.03:
                    e = self.lights[j]
                    if e[1] <= 4 and e[2] in (1, 2, 5, 6, 9, 10):
                        light = 1
                    j += 1
                m = self._music_hit(cut["t"])
                cut["raw"] = (0.5 * m + 0.2 * metric + 0.12 * both + 0.08 * gap + 0.1 * light if m is not None
                              else 0.45 * metric + 0.2 * both + 0.15 * gap + 0.2 * light)
                lst.append(cut)
        lst.sort(key=lambda k: k["raw"])                    # (stable, as the page's sort)
        for r, cut in enumerate(lst):
            rank = r / (len(lst) - 1) if len(lst) > 1 else 0.5
            cut["s"] = max(0.0, min(1.0, (rank - 0.3) / 0.62)) ** 1.4

    # -- each hand's swing (swingKeys, swingTrack) --
    def _keys(self, c: int) -> list[dict]:
        lst, keys = self.cuts[c], []
        sx, sy, deg = (-0.28 if c == 0 else 0.28), 1.0, math.pi / 180
        S = []
        for i, cut in enumerate(lst):
            before = cut["t"] - lst[i - 1]["t"] if i else 9
            after = lst[i + 1]["t"] - cut["t"] if i < len(lst) - 1 else 9
            P = cut.get("P", 0.5)

            def rr(k, t=cut["t"]):
                v = math.sin(t * 12.9898 + c * 78.233 + k * 37.719) * 43758.5453
                return (v - math.floor(v)) * 2 - 1
            vx, vy = cut["dx"], cut["dy"]
            hw, hf = 0.1 + 0.22 * P, 0.12 + 0.14 * P
            S.append({"cut": cut, "P": P, "before": before, "after": after, "vx": vx, "vy": vy,
                      "hx": sx + 0.35 * (cut["x"] - sx) + 0.02 * rr(3), "hy": sy + 0.3 * (cut["y"] - sy) + 0.02 * rr(4),
                      "hw": hw, "hf": hf,
                      "dw": min(0.3 + 0.14 * P, 0.48 * before) * (1 + 0.06 * rr(1)),
                      "df": min(0.24 + 0.08 * P, 0.42 * after),
                      "thW": min((75 + 35 * P) * deg * (1 + 0.06 * rr(2)), (40 + 170 * before) * deg),
                      "thF": min((55 + 35 * P) * deg, (35 + 150 * after) * deg)})

        def wind_hand(x):
            return (x["hx"] - x["vx"] * x["hw"], x["hy"] - x["vy"] * x["hw"], HAND_Z - 0.05 - 0.15 * x["P"])

        def follow_hand(x):
            return (x["hx"] + x["vx"] * x["hf"], x["hy"] + x["vy"] * x["hf"], HAND_Z + 0.1 * x["P"])
        TURN = 9
        for i in range(len(S) - 1):
            A, B = S[i], S[i + 1]
            gap = B["cut"]["t"] - A["cut"]["t"]
            for _ in range(4):
                da = swing_dir((A["cut"]["x"], A["cut"]["y"]), (A["vx"], A["vy"]), -A["thF"], follow_hand(A))
                db = swing_dir((B["cut"]["x"], B["cut"]["y"]), (B["vx"], B["vy"]), B["thW"], wind_hand(B))
                need = max(0.04, _acos(dot3(da, db)) / TURN)
                if gap - A["df"] - B["dw"] >= need - 1e-9:
                    break
                k = max(0.4, (gap - need) / (A["df"] + B["dw"]))
                A["df"] *= k
                B["dw"] *= k
                if gap - A["df"] - B["dw"] >= need - 1e-9:     # (made to fit exactly: in time is enough)
                    break
                A["thF"] *= 0.75
                B["thW"] *= 0.75
        for i, x in enumerate(S):
            cut, P, vx, vy, hx, hy, hw, hf, dw, df = (x["cut"], x["P"], x["vx"], x["vy"], x["hx"], x["hy"], x["hw"], x["hf"],
                                                       x["dw"], x["df"])
            MAXW, pw = 26, 2.1 + 1.6 * P
            thW = min(x["thW"], MAXW * dw / pw)
            q = max(1.3, min(6, pw * (thW / dw) * (df / x["thF"])))
            thF = min(x["thF"], MAXW * df / q)
            base = {"cube": (cut["x"], cut["y"]), "d": (vx, vy), "s": P}
            if i and x["before"] > 1.4:                      # a long gap: the blades relax in between
                r0 = max(keys[-1]["t"] + 0.4 if keys else -9, lst[i - 1]["t"] + 0.6)
                r1 = cut["t"] - dw - 0.35
                if r1 > r0 + 0.2:
                    keys.append(rest_key(c, r0))
                    keys.append(rest_key(c, r1))
            keys.append({**base, "t": cut["t"] - dw, "th": thW, "hand": (hx - vx * hw, hy - vy * hw), "hz": -0.05 - 0.15 * P, "k": "wind"})
            om = min(MAXW, (2 + P) * thW / dw, 2.6 * thF / df)
            keys.append({**base, "t": cut["t"], "th": 0.0, "hand": (hx + vx * 0.05 * P, hy + vy * 0.05 * P), "hz": 0.25 * P,
                         "k": "cut", "q": q, "om": om})
            follow = {**base, "t": cut["t"] + df, "th": -thF, "hand": (hx + vx * hf, hy + vy * hf), "hz": 0.1 * P, "k": "follow"}
            keys.append(follow)
            next_wind = S[i + 1]["cut"]["t"] - S[i + 1]["dw"] if i + 1 < len(S) else math.inf
            if P > 0.4 and follow["t"] + 0.11 + 0.12 < next_wind:       # a hard hit springs back a little
                keys.append({**base, "t": follow["t"] + 0.11, "th": -thF + 18 * deg * P,
                             "hand": (follow["hand"][0] - vx * 0.04 * P, follow["hand"][1] - vy * 0.04 * P), "hz": 0.05 * P,
                             "k": "rebound"})
        return keys

    def _key_dir(self, k):
        if "dir" in k:
            return k["dir"]
        return swing_dir(k["cube"], k["d"], k["th"], (k["hand"][0], k["hand"][1], HAND_Z + (k.get("hz") or 0)))

    def track(self, c: int) -> list[dict]:
        if c in self._track:
            return self._track[c]
        side = -1 if c == 0 else 1
        out = norm3((side, 0.15, 0.6))
        M = [{"t": k["t"], "k": k.get("k") or "rest", "dir": self._key_dir(k), "hand": (k["hand"][0], k["hand"][1], k.get("hz") or 0.0),
              "cube": k.get("cube"), "d": k.get("d"), "om": k.get("om") or 0.0} for k in self._keys(c)]
        N, i = [], 0
        while i < len(M):                                   # a follow-through and the next wind-up that nearly coincide: one turn
            a = M[i]
            b = M[i + 1] if i + 1 < len(M) else None
            gap = b["t"] - a["t"] if b else 9
            ang = _acos(dot3(a["dir"], b["dir"])) if b else 9
            if b and a["k"] in ("follow", "rebound") and b["k"] == "wind" and ((gap < 0.45 and ang < 0.6) or (gap < 0.25 and ang < 1.75)):
                N.append({"t": (a["t"] + b["t"]) / 2, "k": "turn", "dir": norm3(tuple(a["dir"][j] + b["dir"][j] for j in range(3))),
                          "hand": tuple((a["hand"][j] + b["hand"][j]) / 2 for j in range(3))})
                i += 2
            else:
                N.append(a)
                i += 1
        K = []
        for i, a in enumerate(N):                           # a big turn goes round the outside
            K.append(a)
            b = N[i + 1] if i + 1 < len(N) else None
            if b and _acos(dot3(a["dir"], b["dir"])) > 1.75:
                m = slerp3(a["dir"], b["dir"], 0.5, out)
                K.append({"t": (a["t"] + b["t"]) / 2, "k": "via", "dir": norm3((m[0] + 0.35 * side, m[1] + 0.05, m[2] + 0.1)),
                          "hand": tuple((a["hand"][j] + b["hand"][j]) / 2 for j in range(3))})

        def tang(prev, cur, nxt, key):
            if prev is None or nxt is None:
                return (0.0, 0.0, 0.0)
            vp, vc, vn = prev[key], cur[key], nxt[key]
            d1 = (vc[0] - vp[0], vc[1] - vp[1], vc[2] - vp[2])
            d2 = (vn[0] - vc[0], vn[1] - vc[1], vn[2] - vc[2])
            if dot3(d1, d2) <= 0:
                return (0.0, 0.0, 0.0)
            dt = nxt["t"] - prev["t"]
            if dt <= 1e-9:
                return (0.0, 0.0, 0.0)
            return ((vn[0] - vp[0]) / dt * 0.85, (vn[1] - vp[1]) / dt * 0.85, (vn[2] - vp[2]) / dt * 0.85)
        for i, a in enumerate(K):
            prev = K[i - 1] if i else None
            nxt = K[i + 1] if i + 1 < len(K) else None
            if a["k"] == "cut":                             # through the block: along the cut, at the swing's speed
                e = (-a["d"][0], -a["d"][1], 0.0)
                k = dot3(e, a["dir"])
                e = norm3((e[0] - k * a["dir"][0], e[1] - k * a["dir"][1], e[2] - k * a["dir"][2]))
                a["tv"] = (-e[0] * a["om"], -e[1] * a["om"], -e[2] * a["om"])
            else:
                tv = tang(prev, a, nxt, "dir")
                r = dot3(tv, a["dir"])
                a["tv"] = (tv[0] - r * a["dir"][0], tv[1] - r * a["dir"][1], tv[2] - r * a["dir"][2])
            a["th"] = tang(prev, a, nxt, "hand")
        self._track[c] = K
        self._track_t[c] = [k["t"] for k in K]
        return K

    def pose(self, c: int, t: float):
        """(hand x, hand y, hand z offset, blade direction, the cut being re-aimed at or None) at t."""
        K = self.track(c)
        if not K:
            return None
        lo = bisect.bisect_right(self._track_t[c], t)

        def rest(tt):
            r = rest_key(c, tt)
            return {"t": tt, "dir": r["dir"], "hand": (r["hand"][0], r["hand"][1], 0.0), "tv": (0.0, 0.0, 0.0), "th": (0.0, 0.0, 0.0)}
        a = rest(K[0]["t"] - 0.6) if lo == 0 else K[lo - 1]
        b = rest(K[-1]["t"] + 0.7) if lo == len(K) else K[lo]
        T = max(1e-4, b["t"] - a["t"])
        u = max(0.0, min(1.0, (t - a["t"]) / T))
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        chord = math.dist(b["dir"], a["dir"]) + 1e-6

        def lim(v):
            m = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) * T
            return 2.2 * chord / m if m > 2.2 * chord else 1.0
        s0, s1 = lim(a["tv"]), lim(b["tv"])
        d = norm3(tuple(h00 * a["dir"][i] + h10 * T * s0 * a["tv"][i] + h01 * b["dir"][i] + h11 * T * s1 * b["tv"][i] for i in range(3)))
        hv = tuple(h00 * a["hand"][i] + h10 * T * a["th"][i] + h01 * b["hand"][i] + h11 * T * b["th"][i] for i in range(3))
        cut = a if abs(t - a["t"]) <= abs(t - b["t"]) else b
        fix = None
        if cut.get("k") == "cut" and abs(t - cut["t"]) < 0.15:
            fix = (cut["cube"], cut["d"], cut["dir"], 1 - abs(t - cut["t"]) / 0.15)
        return hv[0], hv[1], hv[2], d, fix

    # -- arcs (arcsOf, arcAt) --
    def _arc_lists(self):
        if self._arcs is None:
            self._arcs = {0: [], 1: []}
            for a in self.arcs:
                if not (a["tt"] > a["t"] + 0.02) or a.get("c") not in (0, 1):
                    continue
                hand = self.cuts[a["c"]]
                tail = next((k for k in hand if abs(k["t"] - a["tt"]) < 0.03), None)
                nxt = next((k for k in hand if k["t"] > a["tt"] + 0.03), None)
                self._arcs[a["c"]].append({**a, "tail": tail, "next": nxt["t"] if nxt else math.inf})
            for c in (0, 1):
                self._arcs[c].sort(key=lambda a: a["t"])
        return self._arcs

    def arc_at(self, c: int, t: float):
        for a in self._arc_lists()[c]:
            if t < a["t"]:
                break
            out = 0.0 if a["tail"] else max(0.02, min(ARC_OUT, (a["next"] - a["tt"]) * 0.5))
            if t > a["tt"] + out:
                continue
            u, L = min(1.0, (t - a["t"]) / (a["tt"] - a["t"])), 1.3
            hx, hy, tx, ty = lane_x(a["x"]), row_y(a["y"]), lane_x(a["tx"]), row_y(a["ty"])
            dh, dt = _dir(a["d"]), _dir(a["tc"])
            mu, tmu = a.get("mu", 0) or 0, a.get("tmu", 0) or 0
            P = [bez(hx, hx + dh[0] * mu * L, tx - dt[0] * tmu * L, tx, u),
                 max(0.05, bez(hy, hy + dh[1] * mu * L, ty - dt[1] * tmu * L, ty, u))]
            w = ease_both(min(1.0, (t - a["t"]) / 0.08)) * (1.0 if t <= a["tt"] else 1 - ease_both((t - a["tt"]) / out))
            lead = ease_both(max(0.0, min(1.0, 1 - (a["tt"] - t) / 0.12))) if a["tail"] else 0.0
            if lead:
                P[0] += (a["tail"]["x"] - P[0]) * lead
                P[1] += (a["tail"]["y"] - P[1]) * lead
            return P, w, lead
        return None

    # -- the body (punchAt, dodgePath, headAt) --
    def _punch(self, t: float):
        dy = 0.0
        i = bisect.bisect_left(self._punch_t, t - 0.4)
        while i < len(self.punch) and self.punch[i][0] < t + 0.2:
            d = t - self.punch[i][0]
            k = math.exp(-((d / 0.09) ** 2)) if d < 0 else math.exp(-((d / 0.2) ** 2))
            dy -= 0.045 * self.punch[i][1] * k
            i += 1
        return max(-0.07, dy)

    def _dodge(self):
        if self._dodge_path is not None:
            return self._dodge_path
        import numpy as np
        n = math.ceil((self.duration + 2) / DODGE_DT)
        rx, rd = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        lag = -HEAD_Z / self.njs
        boxes = []
        for t0, t1, x, y, wd, h in self.walls:
            bx = {"a": t0 + lag, "b": t1 + lag, "xa": (min(x, x + wd) - 2) * LANE_W, "xb": (max(x, x + wd) - 2) * LANE_W,
                  "ya": wall_y(min(y, y + h)), "yb": wall_y(max(y, y + h))}
            if bx["xb"] - bx["xa"] > 0.01 and bx["yb"] - bx["ya"] > 0.01:
                boxes.append(bx)
        boxes.sort(key=lambda b: b["a"])

        def hits(b, x, y, r):
            return x + r > b["xa"] and x - r < b["xb"] and y + 0.12 > b["ya"] and y - 0.25 < b["yb"]
        AHEAD, PAST = 0.3, max(0.0, (HEAD_Z - CAM_Z) / self.njs)

        def crosses(b, x0, x, y, r):
            return (not hits(b, x0, y, r) and y + 0.12 > b["ya"] and y - 0.25 < b["yb"]
                    and max(x0, x) + r > b["xa"] and min(x0, x) - r < b["xb"])

        def place(must, passing, ahead, x0):
            for st in (must + passing + ahead, must + passing, must):
                if not st:
                    return None
                best = None
                for r in (HEAD_R, 0.25, 0.15):
                    xs, ys = [0.0], [HEAD_Y]
                    for b in st:
                        xs += [b["xa"] - r - 0.03, b["xb"] + r + 0.03]
                        if b["ya"] > 0.85:
                            ys.append(max(1.0, b["ya"] - 0.28))
                    edges = sorted(v for b in st for v in (b["xa"], b["xb"]))
                    for k in range(len(edges) - 1):
                        xs.append((edges[k] + edges[k + 1]) / 2)
                    for x in xs:
                        for y in ys:
                            if abs(x) > 1.0 or any(hits(b, x, y, r) for b in st):
                                continue
                            cost = (abs(x) + 1.3 * (HEAD_Y - y) + 0.3 * abs(x - x0) + 4 * (HEAD_R - r)
                                    + (1 if abs(x) > LEAN_MAX else 0)
                                    + (5 if any(crosses(b, x0, x, y, r) for b in must) else 0)
                                    + (2 if any(crosses(b, x0, x, y, 0) for b in passing) else 0))
                            if best is None or cost < best[2]:
                                best = (x, y, cost)
                if best:
                    return best
            return None
        j, live = 0, []
        for i in range(n):
            t = i * DODGE_DT
            while j < len(boxes) and boxes[j]["a"] <= t + AHEAD:
                live.append(boxes[j])
                j += 1
            live = [b for b in live if b["b"] + PAST > t]
            if not live or not any(hits(b, 0, HEAD_Y, HEAD_R) for b in live):
                continue
            must = [b for b in live if b["a"] <= t and b["b"] > t]
            wish = [b for b in live if not any(b is m for m in must)]
            best = place(must, [b for b in wish if b["a"] <= t], [b for b in wish if b["a"] > t], float(rx[i - 1]) if i else 0.0)
            if best:
                rx[i], rd[i] = best[0], HEAD_Y - best[1]
        E, Q = js_round(DODGE_EASE / DODGE_DT), max(1, js_round(0.05 / DODGE_DT))
        V = js_round((HEAD_Z - CAM_Z) / self.njs / DODGE_DT)

        def path(req):
            out, segs = np.zeros(n, dtype=np.float32), []
            for i in np.nonzero(req)[0]:
                i = int(i)
                v = js_round(float(req[i]) * 100) / 100
                if segs and segs[-1][1] == i - 1 and segs[-1][2] == v:
                    segs[-1][1] = i
                else:
                    segs.append([i, i, v])

            def blend(i0, i1, v0, v1):
                for i in range(max(0, i0), min(n - 1, i1) + 1):
                    out[i] = v0 + (v1 - v0) * ease_both((i - i0) / (i1 - i0) if i1 > i0 else 1)
            for k, (i0, i1, v) in enumerate(segs):
                out[i0:i1 + 1] = v
                prev = segs[k - 1] if k else None
                gap = i0 - prev[1] - 1 if prev else math.inf
                hold = min(prev[1] + V, i0 - 1) if prev else -1
                if prev is None or i0 - hold - 1 >= 2 * E + 2 * Q:
                    blend(i0 - E - Q, i0 - Q, 0, v)
                    out[max(0, i0 - Q):i0] = v
                    if prev:
                        out[prev[1]:hold + 1] = prev[2]
                        blend(hold + Q, hold + Q + E, prev[2], 0)
                elif gap > 0:
                    blend(prev[1], i0, prev[2], v)
                else:
                    blend(i0 - Q, i0 + Q, prev[2], v)
            if segs:
                i0, i1, v = segs[-1]
                out[i1:min(n - 1, i1 + V) + 1] = v
                blend(i1 + V + Q, i1 + V + Q + E, v, 0)
            return out
        self._dodge_path = (path(rx), path(rd))
        return self._dodge_path

    def body(self, t: float) -> tuple[float, float]:
        """(sideways lean, height change) of the body at t: a wall dodge and the dip into a hard hit."""
        pd = self._punch(t)
        if not self.dodge or not self.walls:
            return 0.0, pd
        X, D = self._dodge()
        f = max(0.0, t) / DODGE_DT
        i = min(len(X) - 2, math.floor(f))
        u = min(1.0, f - i)
        x = float(X[i]) + (float(X[i + 1]) - float(X[i])) * u
        d = float(D[i]) + (float(D[i + 1]) - float(D[i])) * u
        return x, -d + pd

    # -- the blade (saberRaw) --
    def blade(self, c: int, t: float):
        """(hand, blade direction, how far the blade is held on a block being cut 0-1) at t, as the
        preview draws it before any bomb dodge; None for a hand with no blocks."""
        p = self.pose(c, t)
        if p is None:
            return None
        hx, hy, hz, u, fix = p
        bx, bdy = self.body(t)
        arc = self.arc_at(c, t)
        sx = -0.28 if c == 0 else 0.28
        if arc:                                             # on an arc the hand goes along with it
            P, aw, lead = arc
            w = aw * (1 - lead)
            ax, ay = sx + 0.35 * (P[0] - sx), 1.0 + 0.3 * (P[1] - 1.0)
            hx += (ax - hx) * w
            hy += (ay - hy) * w
            hz *= 1 - w
        hand = (hx + bx * 0.85, hy + bdy * 0.85, HAND_Z + hz)
        if fix:                                             # re-aimed from where the hand really is
            cube, d, d0, w = fix
            want = swing_dir(cube, d, 0.0, hand)
            u = norm3(tuple(u[i] + (want[i] - d0[i]) * w for i in range(3)))
        if arc:
            P, aw, _ = arc
            to_p = norm3((P[0] - hand[0], max(0.1, P[1]) - hand[1], TIP_Z - hand[2]))
            u = norm3(tuple(u[i] + (to_p[i] - u[i]) * aw for i in range(3)))
        return hand, u, (fix[3] if fix else 0.0)

    def segment(self, c: int, t: float):
        """The blade from just off the hand to its tip at t ((base, end, held-on-block weight)), or None."""
        b = self.blade(c, t)
        if b is None:
            return None
        h, u, fix = b
        return (h[0] + u[0] * 0.04, h[1] + u[1] * 0.04, h[2] + u[2] * 0.04), (h[0] + u[0] * BLADE, h[1] + u[1] * BLADE, h[2] + u[2] * BLADE), fix

    # -- bombs --
    def clearance(self, t: float, x: int, y: int, hands=(0, 1)) -> tuple[float, int | None, float]:
        """How near a bomb at (t, lane x, row y) comes to the blades' natural paths: (metres from its
        centre, the hand, the moment)."""
        best = (math.inf, None, t)
        bx, by = lane_x(x), row_y(y)
        for c in hands:
            for tt in bomb_window(t, self.njs):
                s = self.segment(c, tt)
                if s is None:
                    break
                d = seg_dist((bx, by, (t - tt) * self.njs), s[0], s[1])
                if d < best[0]:
                    best = (d, c, tt)
        return best

    def shifts(self, c: int) -> list[tuple[float, float, float]]:
        """The preview's bomb dodge for one hand (bombShifts): for each bomb its natural path comes
        within BLADE_CLEAR of, (moment, x, y): the smallest move aside, in the cutting plane, that keeps
        the blade BLADE_CLEAR from the bomb's centre as it passes (eased in and out over BOMB_WIN)."""
        if c in self._shifts:
            return self._shifts[c]
        out = []
        for bt, x, y in self.bombs:
            ts = bomb_window(bt, self.njs)
            segs = [self.segment(c, tt) for tt in ts]
            if any(s is None for s in segs):
                break
            P = [(lane_x(x), row_y(y), (bt - tt) * self.njs) for tt in ts]
            ds = [seg_dist(p, s[0], s[1]) for p, s in zip(P, segs)]
            i0 = min(range(len(ds)), key=ds.__getitem__)
            if ds[i0] >= BLADE_CLEAR:
                continue
            t0 = ts[i0]
            w = [0.5 + 0.5 * math.cos(math.pi * min(1.0, abs(tt - t0) / BOMB_WIN)) for tt in ts]
            push = best_push(P, segs, w, i0, c)
            out.append((t0, push[0], push[1]))
        self._shifts[c] = out
        return out

    def dodged(self, c: int, t: float):
        """The blade as the preview draws it with Dodge on (saberAt): moved aside around bombs, except
        where it is cutting a block."""
        s = self.segment(c, t)
        if s is None or not self.dodge:
            return s
        sx = sy = best = 0.0
        for st, px, py in self.shifts(c):                   # (the strongest one at the moment)
            g = abs(t - st) / BOMB_WIN
            if g >= 1:
                continue
            w = 0.5 + 0.5 * math.cos(math.pi * g)
            m = w * math.hypot(px, py)
            if m > best:
                best, sx, sy = m, px * w, py * w
        if not sx and not sy:
            return s
        keep = 1 - s[2]
        dx, dy = sx * keep, sy * keep
        return (s[0][0] + dx, s[0][1] + dy, s[0][2]), (s[1][0] + dx, s[1][1] + dy, s[1][2]), s[2]

    def dodged_clearance(self, t: float, x: int, y: int) -> tuple[float, int | None]:
        """How near a bomb comes to the blades as the preview draws them, dodging: (metres, hand)."""
        best = (math.inf, None)
        bx, by = lane_x(x), row_y(y)
        for c in (0, 1):
            for tt in bomb_window(t, self.njs):
                s = self.dodged(c, tt)
                if s is None:
                    break
                d = seg_dist((bx, by, (t - tt) * self.njs), s[0], s[1])
                if d < best[0]:
                    best = (d, c)
        return best


def best_push(P, segs, w, i0, c) -> tuple[float, float]:
    """The smallest move aside (x, y) that keeps every blade segment `segs` (moved by the move times its
    weight `w`) BLADE_CLEAR from the bomb's centres `P`; the first of the equal ones in a turn away
    from the bomb; the one that keeps the blade furthest when none is enough."""
    near = segs[i0]
    q = _nearest(P[i0], near[0], near[1])
    ox, oy = q[0] - P[i0][0], q[1] - P[i0][1]
    if math.hypot(ox, oy) < 1e-3:
        ox, oy = (-1.0 if c == 0 else 1.0), 0.0              # (dead on: to its own side)
    a0 = math.atan2(oy, ox)
    order = [0]
    for k in range(1, PUSH_DIRS // 2):
        order += [k, -k]
    order.append(PUSH_DIRS // 2)
    steps = int(round(PUSH_MAX / PUSH_STEP))
    best, fallback = None, None
    for k in order:
        a = a0 + k * 2 * math.pi / PUSH_DIRS
        ux, uy = math.cos(a), math.sin(a)
        for j in range(1, steps + 1):
            m = j * PUSH_STEP
            if best is not None and m >= best[0]:
                break
            d = min(seg_dist((p[0] - ux * m * wi, p[1] - uy * m * wi, p[2]), s[0], s[1]) for p, s, wi in zip(P, segs, w))
            if d >= BLADE_CLEAR:
                best = (m, ux * m, uy * m)
                break
            if j == steps and (fallback is None or d > fallback[0]):
                fallback = (d, ux * m, uy * m)
    if best is not None:
        return best[1], best[2]
    return (fallback[1], fallback[2]) if fallback else (0.0, 0.0)


def _nearest(p, a, b):
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    L = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]
    u = max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / L)) if L else 0.0
    return (a[0] + u * ab[0], a[1] + u * ab[1], a[2] + u * ab[2])


def _dir(d) -> tuple[float, float]:
    try:
        return DIR_VEC[int(d)] if 0 <= int(d) < len(DIR_VEC) and int(d) == d else (0, 0)
    except (TypeError, ValueError):
        return (0, 0)


# ---------- from a level ----------

def song_duration(song) -> float:
    """The page's duration: the latest block or wall end of any level plus 2 s, or the audio's
    length when that is longer."""
    end = 0.0
    for lv in song.levels:
        if not lv.notes:
            continue
        end = max(end, max(n.t for n in lv.notes))
        for w in lv.walls:
            if w.d > 0 and w.w and w.h:
                end = max(end, w.t_end)
    end += 2
    import preview as PV
    p = PV.song_audio(song)     # (only an audio file in the song's folder: until 1.9.1 any path Info.dat named)
    if p is not None:
        try:
            import soundfile as sf
            end = max(end, float(sf.info(str(p)).duration))
        except Exception:  # noqa: BLE001  (no audio libraries or an unreadable file: the levels' length)
            pass
    return end


def song_onset(song):
    """page_onset() of the song's own audio file, or None. (Only an audio file in the song's folder:
    until 1.9.1 any path Info.dat named was read.)"""
    import preview as PV
    p = PV.song_audio(song)
    return page_onset(p) if p is not None else None


def level_blades(song, lvl, onset=None, duration: float | None = None, lights=None) -> Blades:
    """The Blades of a loaded level, from what the preview gives its page (preview.level_data)."""
    import preview as PV
    sec = lambda b: song.beat_to_sec(float(b), lvl.bpm_changes)  # noqa: E731
    arcs, _ = PV.arcs_and_chains(lvl.raw or {})
    arcs = [{**a, "t": round(sec(a["b"]), 4), "tt": round(sec(a["tb"]), 4)} for a in arcs]
    njs = lvl.njs if lvl.njs > 0.01 else PV.default_njs(lvl.difficulty)
    return Blades([(round(n.t, 4), n.x, n.y, n.c, n.d) for n in lvl.notes], bpm=song.bpm, njs=round(njs, 2), arcs=arcs,
                  walls=[(round(w.t, 4), round(w.t_end, 4), w.x, w.y, w.w, w.h) for w in lvl.walls if w.d > 0 and w.w and w.h],
                  lights=PV.light_events(song, lvl) if lights is None else lights,
                  bombs=[(round(o.t, 4), o.x, o.y) for o in lvl.bombs], onset=onset,
                  duration=song_duration(song) if duration is None else duration, tempo=PV.tempo_map(song, lvl))


def bomb_findings(blades: Blades, bombs, generated: bool) -> list[tuple]:
    """(bomb, metres, hand, why) for each bomb in a blade's way: in a generated level, every bomb its
    blades' natural paths come within BLADE_CLEAR of (the song builder keeps them that far); in a
    human-made level, a bomb the preview's sabers still go through when they dodge (BOMB_TOUCH: a
    block cut right there)."""
    out = []
    for b in bombs:
        d, c, _ = blades.clearance(b.t, b.x, b.y)
        if generated:
            if d < BLADE_CLEAR:
                out.append((b, d, c, "path"))
        elif d < BLADE_CLEAR:
            dd, cc = blades.dodged_clearance(b.t, b.x, b.y)
            if dd < BOMB_TOUCH:
                out.append((b, dd, cc, "cut"))
    return out


def main(argv=None) -> int:
    sys.path.insert(0, str(Path(__file__).parent))
    import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
    from bsmap import load_song
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--levels", help="comma list of difficulties (default: all)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    want = set(args.levels.split(",")) if args.levels else None
    song = load_song(Path(args.song))
    onset = song_onset(song)
    rows = []
    for lvl in song.levels:
        if (want and lvl.difficulty not in want) or not lvl.bombs:
            continue
        song.timeline(lvl)
        bl = level_blades(song, lvl, onset)
        for b in lvl.bombs:
            d, c, _ = bl.clearance(b.t, b.x, b.y)
            dd, _ = bl.dodged_clearance(b.t, b.x, b.y)
            rows.append({"level": f"{lvl.characteristic}/{lvl.difficulty}", "t": round(b.t, 3), "lane": b.x, "row": b.y,
                         "natural_m": round(d, 3), "hand": {0: "left", 1: "right"}.get(c), "dodging_m": round(dd, 3),
                         "generated": lvl.generated})
    if args.json:
        print(json.dumps({"music": onset is not None, "bombs": rows}, indent=1))
    else:
        print(f"{song.folder.name}: {len(rows)} bombs ({'with' if onset is not None else 'without'} the music's strength)")
        for r in rows:
            flag = " <- on a blade's path" if r["natural_m"] < BLADE_CLEAR else ""
            print(f"  {r['level']:22s} {r['t']:8.2f}s lane {r['lane'] + 1} row {r['row'] + 1}: {r['natural_m']:.2f} m from the "
                  f"{r['hand'] or '-'} blade, {r['dodging_m']:.2f} m dodging{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
