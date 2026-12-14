"""Measure a level: density, spacing, flow, layout, obstacles and audio fit."""
from __future__ import annotations

import math
from statistics import median

from bsmap import (DIR_VEC, Level, Note, Song, arm_cross, default_njs, jump_distance, reaction_time_ms, swing_parity,
                   wall_covers, wall_index)

SWING_MERGE_S = 0.07     # same-hand notes closer than this are one swing (stack, window, slider)
DOUBLE_S = 0.02          # both hands within this = a double
FLOW_RESET_S = 0.75      # a hand cutting again sooner than this must turn 90 degrees or more (the flow rule: flow_breaks)


def swings(notes: list[Note]) -> list[list[Note]]:
    """Group notes into swings per hand. Returns swings sorted by time; each is a list of notes."""
    out: list[list[Note]] = []
    for c in (0, 1):
        cur: list[Note] = []
        for n in (n for n in notes if n.c == c):
            if cur and n.t - cur[-1].t <= SWING_MERGE_S:
                cur.append(n)
            else:
                if cur:
                    out.append(cur)
                cur = [n]
        if cur:
            out.append(cur)
    out.sort(key=lambda s: (s[0].t, s[0].c))
    return out


def swing_dir(sw: list[Note]) -> int:
    for n in sw:
        if n.d != 8:
            return n.d
    return 8


def swing_exit_dir(sw: list[Note]) -> int:
    """The way a swing leaves: its last cut. A mapper's flick (up, then down-left 1/8 beat later) is
    one swing that comes in cutting up and leaves cutting down-left: the hand's next cut follows on
    from the down-left. 8 when it has only dots."""
    for n in reversed(sw):
        if n.d != 8:
            return n.d
    return 8


def subdivision(b: float, phase: float = 0.0) -> str:
    b = b - phase
    for name, step in (("1", 1.0), ("1/2", 0.5), ("1/4", 0.25), ("1/3", 1 / 3), ("1/8", 0.125), ("1/6", 1 / 6)):
        if abs(b / step - round(b / step)) < 0.02:
            return name
    return "other"


def metrical_weight(b: float, phase: float = 0.0) -> float:
    """How 'strong' a beat position is: beat > off-beat > 1/4 > finer.

    (Bar downbeats are not used: old maps rarely put bar 1 on beat 0.)
    """
    s = subdivision(b, phase)
    return {"1": 1.0, "1/2": 0.55, "1/4": 0.25, "1/3": 0.25, "1/8": 0.1, "1/6": 0.1}.get(s, 0.05)


def grid_phase(notes: list[Note]) -> float:
    """Many older maps sit on a beat grid shifted by a constant (e.g. every note at x.42).

    Return the shift that puts the most notes on whole and half beats.
    """
    if not notes:
        return 0.0
    cands = {round(n.b % 1.0, 3) for n in notes}
    if len(cands) > 200:
        cands = {round(i / 200, 3) for i in range(200)}
    def score(ph: float) -> float:
        total = 0.0
        for n in notes:
            s = subdivision(n.b, ph)
            total += 1.0 if s == "1" else 0.6 if s == "1/2" else 0.2 if s == "1/4" else 0.0
        return total

    cands.add(0.0)
    scored = {ph: score(ph) for ph in cands}
    best = max(scored, key=scored.get)
    # keep "no shift" unless a shift is clearly better
    return best if scored[best] > scored[0.0] * 1.05 + 1 else 0.0


def parity_breaks(sws: list[list[Note]], max_gap: float = 2.0) -> int:
    """Same hand swinging the same way twice in a row (forehand then forehand). A swing is judged by the
    way it comes in, and the next one by the way it left (a flick, up then down-left as one swing, leaves
    on a forehand: an up cut after it flows), as the preview and fix_cubes.py follow it on (swing_exit_dir).
    Until 1.9.1 a flick was taken for the way it came in."""
    breaks = 0
    for c in (0, 1):
        prev_p, prev_t = None, None
        for sw in (s for s in sws if s[0].c == c):
            p = swing_parity(c, swing_dir(sw))
            if p is None:  # a dot: the swing the flow needs; after a rest, either way (the hand comes in fresh)
                fresh = prev_p is None or prev_t is None or sw[0].t - prev_t >= max_gap
                prev_p = None if fresh else ("back" if prev_p == "fore" else "fore")
                prev_t = sw[0].t
                continue
            if prev_p is not None and p == prev_p and prev_t is not None and sw[0].t - prev_t < max_gap:
                breaks += 1
            prev_p, prev_t = swing_parity(c, swing_exit_dir(sw)), sw[0].t
    return breaks


DOT_FRESH_S = 2.0        # a dot this long after the hand's swing before is a fresh swing, cut either way (flow_breaks)
OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2, 4: 7, 7: 4, 5: 6, 6: 5}   # the cut the other way (up / down, up-left / down-right...)


DOT_LEAD_S = 0.15        # a dot this close to the hand's swing before or after may be cut in that swing (flow_breaks)
_SIDES = {0: (4, 5), 1: (6, 7), 2: (4, 6), 3: (5, 7), 4: (0, 2), 5: (0, 3), 6: (1, 2), 7: (1, 3)}  # 45 degrees off


def dot_ways(way: int) -> tuple[int, ...]:
    """The ways a hand cuts a dot after a cut `way`: back the other way, straight or angled 45 degrees either
    side of it (a player angles a dot into the cut after it)."""
    o = OPPOSITE[way]
    return (o, *_SIDES[o])


def flow_break_info(notes: list[Note], reset_s: float = FLOW_RESET_S) -> list[dict]:
    """The flow rule (see flow_breaks), with how each break was judged: {"before": the swing before, "swing": the
    swing, "way": the way the hand left the swing before (the way its dot is cut, when it is a dot), "dot_after":
    the way of the cut before that dot (None when the swing before is no dot), "dot": whether the hand has a dot
    from the swing before up to this swing (a mapper's dot: check.py and the preview leave such a break in a
    level the plugin did not make as the mapper's style)}. A dot has every reading a player
    has: a swing of its own (dot_ways of the cut before it; either way DOT_FRESH_S after it), or, DOT_LEAD_S or
    closer to the hand's swing before or after it, a part of that swing (a dot leading into an arrow as a
    slider's head, or trailing one). A swing is a break only when every reading breaks; the one reported is the
    reading closest to flowing. In time order."""
    out = []
    sws = swings(sorted(notes, key=lambda n: n.t))
    for c in (0, 1):
        hand = [s for s in sws if s[0].c == c]
        # readings: (the way the hand leaves, the time it left, the swing, the way of the cut before a dot or None,
        # the straight line: the way a cut leaves, or a dot's straight back; dots in a row swing back and forth on
        # it, each angled 45 degrees at most, so the leeway never adds up); None: a fresh hand, any way flows
        reads: list = [None]
        for i, sw in enumerate(hand):
            d = swing_dir(sw)
            if d == 8:
                near = (i > 0 and sw[0].t - hand[i - 1][-1].t <= DOT_LEAD_S) or \
                       (i + 1 < len(hand) and hand[i + 1][0].t - sw[-1].t <= DOT_LEAD_S)
                new = []
                for r in reads:
                    if r is None or sw[0].t - r[1] >= DOT_FRESH_S:
                        new = [None]
                        break
                    new += [(w, sw[-1].t, sw, r[0], OPPOSITE[r[4]]) for w in dot_ways(r[4])]
                if new != [None] and near:
                    new += [r for r in reads if r is not None]
                seen, reads = set(), []
                for r in new:                       # (one reading per way and time)
                    k = None if r is None else (r[0], r[1], r[4])
                    if k not in seen:
                        seen.add(k)
                        reads.append(r)
                continue
            if d not in DIR_VEC or swing_exit_dir(sw) not in DIR_VEC:
                reads = [None]          # (a Mapping Extensions angle: not judged across; DIR_VEC[d] would stop check.py)
                continue
            worst = []
            for r in reads:
                if r is None or sw[0].t - r[1] >= reset_s:
                    worst = None
                    break
                (x0, y0), (x1, y1) = DIR_VEC[r[0]], DIR_VEC[d]
                if x0 * x1 + y0 * y1 <= 0.01:       # 90 degrees or more apart: flows
                    worst = None
                    break
                worst.append((x0 * x1 + y0 * y1, r[3] is None, r))
            if worst:
                _, _, r = min(worst, key=lambda w: (w[0], w[1]))
                dot = any(n.d == 8 for h in hand[:i] if h[0].t >= r[2][0].t for n in h) or r[3] is not None
                out.append({"before": r[2], "swing": sw, "way": r[0], "dot_after": r[3], "dot": dot})
            reads = [(swing_exit_dir(sw), sw[-1].t, sw, None, swing_exit_dir(sw))]
    return sorted(out, key=lambda b: (b["swing"][0].t, b["swing"][0].c))


def flow_breaks(notes: list[Note], reset_s: float = FLOW_RESET_S) -> list[tuple[list[Note], list[Note]]]:
    """(swing before, swing) for each flow break: a hand cutting (nearly) the same way again, less than 90
    degrees from the way its swing before left (swing_exit_dir), sooner than reset_s after that swing's last
    block: no time to bring the saber back. A dot is the swing the flow needs, back the other way from the hand's
    cut before it, straight or angled 45 degrees (dot_ways); one the hand comes in on DOT_FRESH_S after its swing
    before goes either way (as parity_breaks counts it); one DOT_LEAD_S or closer to the hand's swing before or
    after may also be cut in that swing (flow_break_info: a break only when every reading breaks). A cut of none
    of the game's nine directions (a Mapping Extensions angle) is not judged across. The rule check.py holds
    generated levels to, as the preview marks it and fix_cubes.py turns it. In time order. (In 1.9.1 a dot was
    cut only straight back and always on its own: "down-left, dot, right" and a dot leading into an arrow
    1/4 beat later broke the flow, in many human levels.)"""
    return [(b["before"], b["swing"]) for b in flow_break_info(notes, reset_s)]


def sharp_turns(notes: list[Note], reset_s: float) -> int:
    """check.py's sharp turns: one hand's next cut turning less than 135 degrees within 0.3 s, or less than 90
    within reset_s. A dot is the swing the flow needs, as in flow_breaks: cut back the way dot_ways gives
    (either way DOT_FRESH_S after the cut before), or, DOT_LEAD_S or closer to the hand's block before or after
    it, in that block's swing; a turn is sharp only when every reading is (until 1.9.1 dots were left out, and
    "down, dot, down" counted as a sharp turn; in 1.9.1 a dot was cut only straight back). A block with the
    hand's block before (0.02 s) is the same hit. A Mapping Extensions angle is not judged across (until 1.9.1
    a KeyError stopped check.py)."""
    sharp = 0
    for c in (0, 1):
        hand = sorted((n for n in notes if n.c == c), key=lambda n: n.t)
        reads: list = [None]            # (the way the hand's last cut goes, its time, the straight line); None: fresh
        last_t = None
        for i, q in enumerate(hand):
            if q.d == 8:
                if last_t is not None and q.t - last_t <= 0.02:
                    continue            # (a dot in the same hit)
                near = (last_t is not None and q.t - last_t <= DOT_LEAD_S) or \
                       (i + 1 < len(hand) and hand[i + 1].t - q.t <= DOT_LEAD_S)
                new = []
                for r in reads:
                    if r is None or q.t - r[1] >= DOT_FRESH_S:
                        new = [None]
                        break
                    new += [(w, q.t, OPPOSITE[r[2]]) for w in dot_ways(r[2])]
                if new != [None] and near:
                    new += [r for r in reads if r is not None]
                reads, last_t = list(dict.fromkeys(new)), q.t
                continue
            if q.d not in DIR_VEC:
                reads, last_t = [None], q.t     # (a Mapping Extensions angle)
                continue
            judged = [r for r in reads if r is not None and 0.02 < q.t - r[1] < reset_s + 1e-6]
            if judged and len(judged) == len(reads):
                def is_sharp(r):
                    (x0, y0), (x1, y1) = DIR_VEC[r[0]], DIR_VEC[q.d]
                    ang = math.degrees(math.acos(max(-1, min(1, (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1))))))
                    return (q.t - r[1] < 0.3 and ang < 135) or ang < 90
                sharp += all(is_sharp(r) for r in judged)
            reads, last_t = [(q.d, q.t, q.d)], q.t
    return sharp


TURN_WINDOW_S = 1.5      # cuts of one hand this close follow each other (a longer gap: the hand starts fresh)
_VEC = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}


def turn_strain(sws: list[list[Note]]) -> float:
    """How far, on average, a hand's next cut turns away from swinging straight back (degrees):
    down then up is 0, down then right 90, down then down again 180. Wrist work: what makes a
    "tech" level hard at a modest density. Dots and cuts after a rest are left out."""
    turns = []
    for c in (0, 1):
        hand = [s for s in sws if s[0].c == c]
        for a, b in zip(hand, hand[1:]):
            da, db = swing_dir(a), swing_dir(b)
            if b[0].t - a[0].t > TURN_WINDOW_S or da not in _VEC or db not in _VEC:
                continue
            (x0, y0), (x1, y1) = _VEC[da], _VEC[db]
            cos = (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1))
            turns.append(180.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    return sum(turns) / len(turns) if turns else 0.0


def saber_travel(sws: list[list[Note]]) -> float:
    """How far the hands move between their blocks, in grid cells (lanes and rows), both hands
    added; a gap of over 2 s is a fresh start, not a move."""
    total = 0.0
    for c in (0, 1):
        hand = [s for s in sws if s[0].c == c]
        for a, b in zip(hand, hand[1:]):
            if b[0].t - a[0].t <= 2.0:
                total += math.hypot(b[0].x - a[-1].x, b[0].y - a[-1].y)
    return total


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 5:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank, i in enumerate(order):
            r[i] = rank
        return r

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def level_metrics(song: Song, lvl: Level, audio=None) -> dict:
    notes = lvl.notes
    m: dict = {"difficulty": lvl.difficulty, "version": lvl.version, "notes": len(notes),
               "characteristic": lvl.characteristic}
    if len(notes) < 2:
        return m
    t0, t1 = notes[0].t, notes[-1].t
    dur = max(t1 - t0, 1.0)
    sws = swings(notes)
    m["duration_s"] = round(dur, 1)
    m["nps"] = len(notes) / dur
    m["sps"] = len(sws) / dur
    # (NJS 0: the game plays the difficulty's default, Expert 12 and Expert+ 16; until 1.9.1 taken as 10)
    njs = lvl.njs if lvl.njs and lvl.njs > 0.01 else default_njs(lvl.difficulty)
    m["njs"] = njs
    m["offset"] = lvl.offset
    m["reaction_ms"] = reaction_time_ms(song.bpm, njs, lvl.offset)
    m["jump_distance"] = jump_distance(song.bpm, njs, lvl.offset)

    # spacing between swings of the same hand
    gaps = []
    for c in (0, 1):
        ts = [s[0].t for s in sws if s[0].c == c]
        gaps += [b - a for a, b in zip(ts, ts[1:])]
    gaps.sort()
    if gaps:
        m["hand_gap_p5_s"] = gaps[int(0.05 * (len(gaps) - 1))]
        m["hand_gap_p10_s"] = gaps[int(0.10 * (len(gaps) - 1))]
        m["hand_gap_med_s"] = median(gaps)
    any_gaps = sorted(b[0].t - a[0].t for a, b in zip(sws, sws[1:]) if b[0].t - a[0].t > DOUBLE_S)
    if any_gaps:
        m["any_gap_p10_s"] = any_gaps[int(0.10 * (len(any_gaps) - 1))]

    # doubles = both hands at once
    times_blue = [s[0].t for s in sws if s[0].c == 1]
    j = dbl = 0
    crossed = odd = 0
    blue_by_t = {round(s[0].t, 3): s for s in sws if s[0].c == 1}
    for s in sws:
        if s[0].c != 0:
            continue
        while j < len(times_blue) and times_blue[j] < s[0].t - DOUBLE_S:
            j += 1
        if j < len(times_blue) and abs(times_blue[j] - s[0].t) <= DOUBLE_S:
            dbl += 1
            other = None
            for k in (round(times_blue[j], 3),):
                other = blue_by_t.get(k)
            if other and s[0].x > other[0].x:
                crossed += 1
                if not arm_cross(s[0], other[0]):
                    odd += 1
    moments = len(sws) - dbl
    m["doubles_frac"] = dbl / moments if moments else 0.0
    m["crossed_doubles"] = crossed
    m["odd_crossed_doubles"] = odd          # (crossed in a shape official maps never play: bsmap.arm_cross)

    dirs = [swing_dir(s) for s in sws]
    m["dot_frac"] = sum(d == 8 for d in dirs) / len(dirs)
    m["diag_frac"] = sum(d in (4, 5, 6, 7) for d in dirs) / len(dirs)
    m["side_frac"] = sum(d in (2, 3) for d in dirs) / len(dirs)
    m["stack_frac"] = sum(len(s) > 1 for s in sws) / len(sws)
    m["parity_breaks_per100"] = 100.0 * parity_breaks(sws) / len(sws)
    m["lane_cross_frac"] = sum((s[0].c == 0 and s[0].x >= 2) or (s[0].c == 1 and s[0].x <= 1) for s in sws) / len(sws)
    m["far_cross_frac"] = sum((s[0].c == 0 and s[0].x == 3) or (s[0].c == 1 and s[0].x == 0) for s in sws) / len(sws)
    m["turn_deg"] = turn_strain(sws)
    m["travel_per_s"] = saber_travel(sws) / dur
    for yv in (0, 1, 2):
        m[f"layer{yv}_frac"] = sum(n.y == yv for n in notes) / len(notes)
    phase = grid_phase(notes)
    m["grid_phase"] = phase
    subs: dict[str, int] = {}
    for s in sws:
        k = subdivision(s[0].b, phase)
        subs[k] = subs.get(k, 0) + 1
    for k in ("1", "1/2", "1/4", "1/3", "1/8", "1/6", "other"):
        m[f"sub_{k}_frac"] = subs.get(k, 0) / len(sws)

    # busiest 4-second stretch
    ts = [s[0].t for s in sws]
    best, a = 0, 0
    for b in range(len(ts)):
        while ts[b] - ts[a] > 4.0:
            a += 1
        best = max(best, b - a + 1)
    m["peak_sps_4s"] = best / 4.0

    minutes = dur / 60.0
    m["bombs_per_min"] = len(lvl.bombs) / minutes
    m["walls_per_min"] = len(lvl.walls) / minutes
    m["wall_seconds_per_min"] = sum(max(w.t_end - w.t, 0) for w in lvl.walls) / minutes
    m["arcs"] = lvl.arcs
    m["chains"] = lvl.chains

    # notes inside walls (the wall covers the note's lane while it passes): the walls near each note only
    # (bsmap.WallIndex: the same count; until 1.9.1 every wall against every note)
    inside = 0
    walls_at = wall_index(lvl.walls)
    for n in notes:
        for w in walls_at.near(n.t):
            if w.t <= n.t <= w.t_end and wall_covers(w, n.x, n.y):
                inside += 1
                break
    m["notes_in_walls"] = inside

    if audio is not None:
        hits = [audio.nearest_onset(s[0].t + song.song_offset) <= 0.05 for s in sws]
        m["onset_hit_frac"] = sum(hits) / len(hits)
        m["onset_pct_mean"] = sum(audio.percentile(s[0].t + song.song_offset) for s in sws) / len(sws)
        # the same numbers for random moments in the song, to compare against
        import random
        rnd = random.Random(7)
        rt = [rnd.uniform(t0, t1) for _ in range(400)]
        m["onset_hit_random"] = sum(audio.nearest_onset(x + song.song_offset) <= 0.05 for x in rt) / len(rt)
        m["onset_pct_random"] = sum(audio.percentile(x + song.song_offset) for x in rt) / len(rt)
        # does note density follow loudness? (2-second windows)
        dens, loud = [], []
        w = 2.0
        t = t0
        k = 0
        while t < t1:
            c = 0
            while k < len(ts) and ts[k] < t + w:
                if ts[k] >= t:
                    c += 1
                k += 1
            dens.append(c)
            loud.append(audio.loudness(t + song.song_offset, t + w + song.song_offset))
            t += w
        r = _spearman(dens, loud)
        if r is not None:
            m["density_loudness_corr"] = r
    return m
