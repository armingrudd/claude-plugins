"""The song's choreography: which bars play an earlier bar again (the song's structure), so a part
that comes back comes back with its moves, as human mappers repeat their patterns with the music
(see references/how-levels-are-built.md, "Repeats").

Human levels of pop and dance songs play 40-80% of their bars as a bar that came before (the
same or mirrored: Easy most, Expert least); a level that never repeats a bar plays as a stream of
random patterns, however good each one is.
"""
from __future__ import annotations

import bisect
import copy

import numpy as np

import audio as A

# how much each kind of likeness counts in a bar's fingerprint
W_BANDS = 1.0       # the sound (band energies, beat by beat): the arrangement
W_CHROMA = 1.0      # the harmony (pitch classes, beat by beat)
W_RHYTHM = 0.7      # the onsets on the sixteenths: the groove
W_VOICE = 0.6       # where the voice sings (on the sixteenths) and its pitch line
TWIN_MIN = 0.70     # a bar this alike (with its neighbours, along the song) plays an earlier bar again ...
TWIN_PCT = 55       # ... and at least this percentile of the song's best likenesses
NEIGHBOUR = 0.5     # how much the bars before and after count (a part comes back as a whole)
SELF_LOOP_MAX = 2   # a bar repeating the bar right before it: at most this many plays in a row


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


def bar_times(beats, bar: int) -> dict[int, tuple[float, float, np.ndarray]]:
    """Bar k (counted from the song's bar phase) -> (start s, end s, its 17 sixteenth times)."""
    out = {}
    beats = np.asarray(beats, dtype=float)
    for i in range(bar, len(beats) - 4, 4):
        sx = np.concatenate([np.linspace(beats[i + j], beats[i + j + 1], 5)[:-1] for j in range(4)] + [[beats[i + 4]]])
        out[(i - bar) // 4] = (float(beats[i]), float(beats[i + 4]), sx)
    return out


def bar_features(a: A.Audio, beats, bar: int) -> dict[int, np.ndarray]:
    """A fingerprint of every bar: its sound, harmony, groove and singing, beat by beat (unit
    vectors: the dot product of two says how alike the bars are, 1 = the same)."""
    voice = getattr(a, "voice", None)
    vrms = vmidi = None
    if voice is not None:
        vrms = voice.a.rms
        vmidi = voice.midi
    chroma = getattr(a, "chroma", None)
    out = {}
    for k, (t0, t1, sx) in bar_times(beats, bar).items():
        i0, i1 = a.frame(t0), a.frame(t1)
        if i1 - i0 < 8:
            continue
        parts = []
        bands = np.concatenate([p.mean(axis=0) for p in np.array_split(a.bands[i0:i1], 4)])
        parts.append((W_BANDS, _unit(bands)))
        if chroma is not None:
            ch = np.concatenate([p.mean(axis=0) for p in np.array_split(chroma[i0:i1], 4)])
            parts.append((W_CHROMA, _unit(ch)))
        rhythm = np.array([a.strength(t, 0.03) for t in sx[:16]])
        parts.append((W_RHYTHM, _unit(rhythm)))
        if vrms is not None:
            fr = [min(len(vrms) - 1, max(0, int(round(t / voice.hop_s)))) for t in sx[:16]]
            loud = vrms[fr]
            pitch = np.nan_to_num(vmidi[fr] - np.nanmean(vmidi[fr]) if np.any(~np.isnan(vmidi[fr])) else np.zeros(16), nan=0.0)
            vv = np.concatenate([loud / (float(np.percentile(vrms, 95)) or 1.0), 0.15 * pitch])
            if float(np.abs(vv).sum()) > 1e-6:
                parts.append((W_VOICE, _unit(vv)))
            else:
                parts.append((W_VOICE, np.zeros(32, dtype=np.float32)))
        v = np.concatenate([w * p for w, p in parts])
        n = float(np.linalg.norm(v))
        out[k] = v / n if n > 1e-9 else v
    return out


def bar_twins(feats: dict[int, np.ndarray]) -> dict[int, tuple[int, float]]:
    """For each bar that plays an earlier one again: (that bar, how alike, 0..1). A bar is judged
    with its neighbours along the song (the chorus's third bar is the earlier chorus's third bar,
    not just any bar that sounds like it), and a run of twins follows the run it repeats."""
    ks = sorted(feats)
    if len(ks) < 4:
        return {}
    idx = {k: i for i, k in enumerate(ks)}
    F = np.stack([feats[k] for k in ks])
    S = F @ F.T
    n = len(ks)
    S2 = S.copy()
    for i in range(n):
        for j in range(n):
            nb, w = [], []
            if i > 0 and j > 0 and ks[i] - 1 == ks[i - 1] and ks[j] - 1 == ks[j - 1]:
                nb.append(S[i - 1, j - 1])
            if i + 1 < n and j + 1 < n and ks[i] + 1 == ks[i + 1] and ks[j] + 1 == ks[j + 1]:
                nb.append(S[i + 1, j + 1])
            if nb:
                S2[i, j] = (S[i, j] + NEIGHBOUR * float(np.mean(nb))) / (1.0 + NEIGHBOUR)
    best = [float(np.max(S2[i, :i])) for i in range(1, n)]
    thr = max(TWIN_MIN, float(np.percentile(best, TWIN_PCT))) if best else 1.1
    twins: dict[int, tuple[int, float]] = {}
    loop = 0
    for i in range(1, n):
        k = ks[i]
        # keep following the part being repeated, bar by bar
        prev = twins.get(k - 1)
        cand = None
        if prev is not None and prev[0] + 1 in idx and prev[0] + 1 < k:
            j = idx[prev[0] + 1]
            if S2[i, j] >= thr - 0.05:
                cand = (prev[0] + 1, float(S2[i, j]))
        if cand is None:
            j = int(np.argmax(S2[i, :i]))
            if S2[i, j] >= thr:
                cand = (ks[j], float(S2[i, j]))
        if cand is None:
            loop = 0
            continue
        # a bar played again right after itself (a one-bar loop): up to a few times in a row,
        # then the next-best earlier bar, or a fresh bar
        if cand[0] == k - 1:
            loop += 1
            if loop >= SELF_LOOP_MAX:
                order = np.argsort(-S2[i, :i])
                alt = next((ks[j] for j in order if ks[j] < k - 1 and S2[i, j] >= thr), None)
                if alt is None:
                    loop = 0
                    continue
                cand = (alt, float(S2[i, idx[alt]]))
                loop = 0
        else:
            loop = 0
        twins[k] = cand
    return twins


def root_of(k: int, twins: dict) -> int:
    """The earliest bar with the music of bar k (following twins back; k itself when it repeats none)."""
    seen = set()
    while k in twins and k not in seen:
        seen.add(k)
        k = twins[k][0]
    return k


def runs_of(twins: dict) -> list[tuple[int, int, int]]:
    """Runs of bars that repeat a run of earlier bars bar by bar: (first bar, last bar, first
    source bar)."""
    out = []
    for k in sorted(twins):
        src = twins[k][0]
        if out and out[-1][1] == k - 1 and twins.get(k - 1, (None,))[0] == src - 1:
            out[-1] = (out[-1][0], k, out[-1][2])
        else:
            out.append((k, k, src))
    return out


def song_twins(a: A.Audio, beats, bar: int) -> dict[int, tuple[int, float]]:
    """bar_twins of the song (kept on the analysis: every level of the song shares its structure,
    so a part comes back the same way on all of them)."""
    key = (int(bar), len(beats), round(float(beats[0]), 3) if len(beats) else 0.0)
    cache = getattr(a, "_twins", None)
    if cache is None:
        cache = a._twins = {}
    if key not in cache:
        cache[key] = bar_twins(bar_features(a, beats, bar))
    return cache[key]


# ---------------------------------------------------------------------------
# a part that comes back plays its blocks again
# ---------------------------------------------------------------------------
MIRROR_DIR = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}
REST_S = 2.0        # a hand that rested this long comes back on a forehand (down)
DOWN_CUTS = (1, 6, 7)   # a hook's, a shout's and the final hit's powerful double comes down (placement.DOWN_CUTS)


def _variant(cube, v, angle_turn):
    c, x, y, d = cube
    if v == "mirror":
        return 1 - c, 3 - x, y, MIRROR_DIR[d]
    if v == "angle" and angle_turn:
        return c, x, y, angle_turn[c].get(d, d)
    return cube


def _widest_gap(times) -> float:
    """The longest time between two of these moments (0 for fewer than two)."""
    ts = sorted(set(times))
    return max((b - a for a, b in zip(ts, ts[1:])), default=0.0)


def _around(notes, lo: float, hi: float) -> list[float]:
    """The times of the last block before lo and the first after hi (those there are)."""
    before = max((n.t for n in notes if n.t < lo - 0.01), default=None)
    after = min((n.t for n in notes if n.t > hi + 0.01), default=None)
    return [t for t in (before, after) if t is not None]


def _turns(notes: list, c: int, rest_for, after=None, stop=None) -> list[list]:
    """Hand c's blocks that turn over so it swings down, up, down...: runs of blocks turned one after
    another ([[block, ...], ...]; a stack's blocks with the block they are cut with). after: (time,
    swing) the hand swings on from, and then only its blocks after that time, up to where it rests
    (rest_for(t) before t) or stop(block); without it the whole level, a block after a rest starting
    afresh. A dot is a swing too, the one the flow needs (the other way from the hand's swing
    before it), as check.py counts the flow: the cut after it swings the other way from it. A dot
    after a rest of FLOW_WINDOW_S (2 s; or rest_for(t), where that is longer) is hit either way (the
    hand comes in fresh), as check.py counts it: the cut after it starts afresh."""
    from bsmap import FLIP, swing_parity
    runs, cur, prev, turned = [], None, after, False
    for n in sorted((n for n in notes if n.c == c and (after is None or n.t > after[0] + 0.01)), key=lambda n: n.t):
        p = swing_parity(c, n.d)
        if p is None:
            if prev is None or n.t - prev[0] < 0.02:
                continue                                    # (a dot the hand starts with, or one in a stack)
            if after is not None and (n.t - prev[0] >= rest_for(n.t) or (stop is not None and stop(n))):
                break
            if n.t - prev[0] >= max(rest_for(n.t), FLOW_WINDOW_S):
                # (a dot after a rest: until 1.9.0 counted from the cut before it; until 1.9.1 a rest of
                # rest_for(t) made it fresh, and a cut after a dot that came 0.8-2 s after the hand's last
                # cut stayed on the dot's swing: a flow break check.py counts and limit_resets cannot turn back)
                prev, turned, cur = None, False, None
                continue
            prev, turned = (n.t, "back" if prev[1] == "fore" else "fore"), False
            continue
        if prev is not None and n.t - prev[0] < 0.02:      # (a stack: cut in the same swing)
            if turned:
                cur.append(n)
            continue
        rested = prev is None or n.t - prev[0] >= rest_for(n.t)
        if after is not None and (rested or (stop is not None and stop(n))):
            break
        turned = not rested and p == prev[1]
        if turned:
            if cur is None:
                cur = []
                runs.append(cur)
            cur.append(n)
            p = swing_parity(c, FLIP[n.d])
        else:
            cur = None
        prev = (n.t, p)
    return runs


def _tearing(runs: list, notes: list, ignore=frozenset()):
    """The first (run, block) among these runs of blocks to turn over whose turn would have the hands
    cut a two-hand pose the other way: the hands cut it moving together (on the same swing, or the
    same way: a sideways pair) and the other hand's block there is not turned with it. Human maps
    hardly ever have the hands cut opposite ways side by side above the bottom row (under 1 in 100
    two-hand hits in the top row); a hand that cannot cut such a pose with the other one sits it out,
    as the generator's figures have it. None when no turn would (blocks in `ignore` are not asked)."""
    from bsmap import swing_parity
    pts = sorted((n.t, i) for i, n in enumerate(notes) if n.d != 8)
    ts = [t for t, _ in pts]
    turning = {id(n) for r in runs for n in r}
    for r in runs:
        for n in r:
            if n.d == 8 or id(n) in ignore:
                continue
            lo, hi = bisect.bisect_left(ts, n.t - 0.02), bisect.bisect_right(ts, n.t + 0.02)
            mates = [notes[i] for _, i in pts[lo:hi] if notes[i].c != n.c]
            if not mates or any(m.d != mates[0].d for m in mates):
                continue
            m = mates[0]
            if id(m) not in turning and (m.d == n.d or swing_parity(m.c, m.d) == swing_parity(n.c, n.d)):
                return r, n
    return None


def _swing_before(notes: list, n) -> list:
    """The blocks of the swing hand n.c cuts just before block n (a stack's blocks together; a dot is
    a swing too), or [] when the hand cuts nothing before it."""
    mine = [x for x in notes if x.c == n.c and x.t < n.t - 0.02]
    if not mine:
        return []
    t = max(x.t for x in mine)
    return [x for x in mine if x.t > t - 0.02]


def _spoils(run: list, keep: set) -> bool:
    """Whether turning this run of blocks over would turn a down cut of a hook, a shout or the final
    hit (keep: their times, rounded to 0.01 s) up: those come down with both arms."""
    return any(round(n.t, 2) in keep and n.d in DOWN_CUTS for n in run)


def _spare(notes: list, run: list, droppable) -> list | None:
    """The blocks to take out instead of turning a run that would turn a hook's down cut up: the
    run's first swing (each block after it already swings the other way from the one before, so
    none of them needs turning then), or where that is the hook's own, the hand's swing just before
    the run (it arrives on the swing the run has). None when neither may go (droppable(block))."""
    first = [x for x in run if abs(x.t - run[0].t) < 0.02]
    if all(droppable(x) for x in first):
        return first
    before = _swing_before(notes, run[0])
    if before and all(droppable(x) for x in before):
        return before
    return None


ARC_SLACK_S = 0.65   # (as in elements.py and placement.py) an arc on a held note lands at most this long after it ends


def _arc_blocks(sp: dict, c: int, blocks):
    """The first and the landing block ((t, c, x, y, d) tuples) of the arc hand c would follow over voice span sp,
    as elements.make_arcs finds them among these blocks: c's arrow where the span starts, c's next block; or None."""
    x = next((b for b in blocks if b[1] == c and abs(b[0] - sp["t0"]) < 0.02 and b[4] != 8), None)
    if x is None:
        return None
    y = min((b for b in blocks if b[1] == c and b[0] > x[0] + 0.05), key=lambda b: b[0], default=None)
    return None if y is None else (x, y)


def arc_lands(sp: dict, c: int, blocks, by: float | None = None) -> bool:
    """Do these blocks give a voice arc (a followed span of kind "arc": a held note, a sung ending, a
    lead's phrase) its arc, as elements.make_arcs takes it, with hand c following it: c's block where it
    starts (an arrow), and c's next block where it lands (an arrow or a dot), not too soon, by the end
    of what it follows (a sung ending's near where the singing stops), and not on over the next syllable
    where the span says when that comes ("next"): elements.span_lands. by: a time it must land by too
    (replay_bars: where the voice may attack its next syllable, as far as it knows). Whether a block is in
    its way: arc_way_clear. blocks: (t, c, x, y, d) tuples. Until 1.9.1 the next syllable was not asked
    here, and a copied bar that brought the landing past it kept a span whose arc make_arcs then refused."""
    xy = _arc_blocks(sp, c, blocks)
    if xy is None:
        return False
    x, y = xy
    if by is not None and y[0] > by + 1e-6:
        return False
    # (where the audit takes its landing: a held note's near its end, a hook word's arc landing on the hit taken
    # before the word's sung end ("sung") no earlier than the build would have it, a sung ending's near where the
    # singing stops: elements.landing_window. Until 1.9.0 a held note's took any block before its end, and a
    # bar played again that brought one 0.22 s early was kept)
    import elements as E
    return E.span_lands(sp, x[0], y[0])


def arc_way_clear(sp: dict, c: int, blocks) -> bool:
    """Whether nothing is in the way of the arc hand c would follow over voice span sp from these blocks
    ((t, c, x, y, d) tuples; its blocks as arc_lands finds them): no block on its curve while it runs, none
    crowding where it lands (elements.arc_path_clear; a dot it lands on taken as make_arcs takes it, cut the
    other way from the arc's first block). False with no such blocks."""
    import elements as E
    from bsmap import Note
    xy = _arc_blocks(sp, c, blocks)
    if xy is None:
        return False
    x, y = xy
    near = [b for b in blocks if x[0] - 0.3 <= b[0] <= y[0] + 0.3]
    ns = [Note(0.0, b[2], b[3], b[1], b[4], 0, b[0]) for b in near]
    head = ns[next(i for i, b in enumerate(near) if b is x)]
    tail = ns[next(i for i, b in enumerate(near) if b is y)]
    if tail.d == 8:
        tail.d = E.REVERSE[head.d]
    return E.arc_path_clear(head, tail, ns)


def _land_limits(notes: list, spans) -> dict:
    """{id(span): the latest time its arc may land} for the voice arcs these blocks give (arcs_landing): what
    elements.make_arcs allows by the next syllable the voice attacks, as far as replay_bars knows it: where a
    span says when that comes ("next"), none here (arc_lands asks it); else where the arc lands now, or
    sooner than any next syllable can come (it is looked for from 0.05 s before the span ends), whichever
    is later. A copy that brings the landing later than that is not taken (until 1.9.1 it could be, and the
    arc went in make_arcs)."""
    import elements as E
    from bisect import bisect_left, bisect_right
    hand = {c: sorted((n.t, n.d) for n in notes if n.c == c) for c in (0, 1)}
    times = {c: [t for t, _ in hand[c]] for c in (0, 1)}
    out = {}
    for sp in spans or []:
        c = sp.get("c")
        if sp.get("kind") != "arc" or c not in (0, 1) or sp.get("next") is not None:
            continue
        ts, hs = times[c], hand[c]
        i, k = bisect_left(ts, sp["t0"] - 0.02), bisect_left(ts, sp["t0"] + 0.02)
        x = next((hs[j] for j in range(i, k) if hs[j][1] != 8), None)
        if x is None:
            continue
        j = bisect_right(ts, x[0] + 0.05)
        if j < len(hs):
            out[id(sp)] = max(hs[j][0], float(sp["t1"]) - 0.05 + E.NEXT_SUNG_S)
    return out



def arcs_landing(notes: list, spans, by: dict | None = None) -> set:
    """ids of the voice arcs (spans of kind "arc" with their hand set) these blocks give their arc, as
    arc_lands judges it (by: {id(span): the time it lands by at the latest}, _land_limits)."""
    from bisect import bisect_left, bisect_right
    hand = {c: sorted((n.t, n.d) for n in notes if n.c == c) for c in (0, 1)}
    times = {c: [t for t, _ in hand[c]] for c in (0, 1)}
    out = set()
    for sp in spans or []:
        c = sp.get("c")
        if sp.get("kind") != "arc" or c not in (0, 1):
            continue
        ts, hs = times[c], hand[c]
        i, k = bisect_left(ts, sp["t0"] - 0.02), bisect_left(ts, sp["t0"] + 0.02)
        x = next((hs[j] for j in range(i, k) if hs[j][1] != 8), None)
        if x is None:
            continue
        j = bisect_right(ts, x[0] + 0.05)
        if j < len(hs) and arc_lands(sp, c, [(x[0], c, 0, 0, x[1]), (hs[j][0], c, 0, 0, hs[j][1])], (by or {}).get(id(sp))):
            out.add(id(sp))
    return out


def arcs_flowing(notes: list, spans, by: dict | None = None) -> set:
    """ids of the voice arcs these blocks give their arc (arcs_landing, by its `by`) that start and land on
    opposite swings (a landing dot is taken the way the flow needs), as elements.make_arcs keeps them: an arc
    from a cut to one on the same swing is a flow break, and it goes."""
    from bisect import bisect_left, bisect_right
    from bsmap import swing_parity
    land = arcs_landing(notes, spans, by)
    hand = {c: sorted((n.t, n.d) for n in notes if n.c == c) for c in (0, 1)}
    times = {c: [t for t, _ in hand[c]] for c in (0, 1)}
    out = set()
    for sp in spans or []:
        if id(sp) not in land:
            continue
        c = sp["c"]
        ts, hs = times[c], hand[c]
        i, k = bisect_left(ts, sp["t0"] - 0.02), bisect_left(ts, sp["t0"] + 0.02)
        x = next(hs[j] for j in range(i, k) if hs[j][1] != 8)     # (as arcs_landing found them)
        y = hs[bisect_right(ts, x[0] + 0.05)]
        if y[1] == 8 or swing_parity(c, x[1]) != swing_parity(c, y[1]):
            out.add(id(sp))
    return out


def _stuck_swings(notes: list, lo: float, hi: float, window: float, top: bool) -> int:
    """Blocks in another block's swing (bsmap.blocked_entry) from lo to hi (s) that clearing them as the
    safety passes do (bsmap.clear_entry_sides, here on copies of the blocks) leaves where they are."""
    from bsmap import blocked_entry, clear_entry_sides
    near = [copy.copy(n) for n in notes if lo - 0.5 <= n.t <= hi + 0.5]
    if not blocked_entry(near, window):
        return 0
    clear_entry_sides(near, window, top)
    return sum(1 for a, _ in blocked_entry(near, window) if lo <= a.t <= hi)


def replay_bars(notes: list, beats, bar: int, twins: dict, variants, min_gap: float, rng, bpm: float,
                at: dict, honor: float = 1.0, pos_of: dict | None = None, angle_turn: dict | None = None,
                spans: list | None = None, keep_times=(), rest_s: float = 0.9, min_any: float = 0.0,
                sound_at=None, must_rest_s: float | None = None, hole_s: float | None = None,
                entry_win: float | None = None, top: bool = True, fixed=frozenset(), counts: dict | None = None) -> int:
    """Every bar that plays an earlier bar again (twins) gets that bar's finished blocks, on that
    bar's rhythm where this bar has a sound in the same places (`at`: bar -> {sixteenth: time}; a
    place with none there: `sound_at(beat position)`, a time on the music there or None):
    the same, or mirrored or turned (`variants`, chosen by how the hands arrive). A hand arriving
    on the other swing (less than rest_s after its block before: a hand that rested longer may come
    in either way; on a hook or the final hit, `keep_times`, must_rest_s when given) has its blocks
    before the copy turned over (back to where it rested), so the copy stays as it was; where those
    belong to another copy, its first block in this one goes (a single block is turned over). The
    blocks after a copy are turned to follow it right away, so a later copy of those bars plays them
    as the level will (a run of them that would turn a hook's down cut up: its first swing goes
    instead, and none of them turns, as in mend_flow; where neither that swing nor the hand's swing
    before it may go, the copy is undone). No hand turns its block of a two-hand pose the hands cut moving together
    while the other hand's stays (the hands would cut it opposite ways): its blocks before the copy
    stay and the last of them goes, the first of its blocks after the copy that would turn goes (a
    hook's: the copy's last block of that hand goes instead; where none of them may go, the copy is
    undone), and a copy that would turn one hand's poses stays as it was. A bar whose hook or last hit the
    earlier bar did not have, a copy that would make a hand hit too fast, or one that would leave
    hole_s or more without blocks where this bar has them (the earlier bar rests where this one
    plays), or one that would take a voice arc away (spans: a block in the way of the hand that
    follows it, or no block of that hand where it starts or lands: arc_lands; also through the flow
    mended around the copy: then the copy is undone), stays as it was; so does one that would leave a
    block in another block's swing that the safety passes cannot move (entry_win given: the window of
    bsmap.blocked_entry; their clear_entry_sides tried on copies, `top` as they use it: a copy's down
    cuts a sixteenth before a pose of up cuts, both hands at the side, in 1.9.0's trial). The bars in
    `fixed` (a dance on its words sung again: figures.worded_twins) are always played again where they
    can be, and only the same way (a hand arriving on the other swing still turns its blocks over); a
    twin's third value, when given, is the beat of the bar the copy starts on (the beats before it,
    which set the hands up for a dance starting there, stay as they are). A bar with blocks on counts of
    its dance (`counts`: bar -> the beats in it a figure puts a pose on) where the earlier bar has none
    (the music rested there the first time: its words' first place in a quieter intro) stays as it was,
    its own play of the figure on every count (until 1.9.0 the copy took those counts away again).
    Changes `notes` in place; returns the number of bars replayed (mend_flow then mends the flow where it
    is still broken)."""
    from bsmap import FLIP, Note, swing_parity
    if not twins or not notes:
        return 0
    bts = np.asarray(beats, dtype=float)
    idx = np.arange(len(bts), dtype=float)
    keep = {round(float(t), 2) for t in keep_times}

    def rest_for(t):
        """How long a hand must have rested to come in on either swing at time t."""
        return must_rest_s if must_rest_s is not None and round(float(t), 2) in keep else rest_s

    def pos(n):
        p = (pos_of or {}).get(id(n))
        return float(p) if p is not None else float(np.interp(n.t, bts, idx))

    def k_of(n):
        return int(np.floor((pos(n) - bar + 0.02) / 4))

    def off(n, k):
        return round((pos(n) - bar - 4 * k) * 12) / 12
    by_bar: dict[int, list] = {}
    for n in notes:
        by_bar.setdefault(k_of(n), []).append(n)
    copied: set = set()                                     # ids of blocks in copies
    done, variant_of = 0, {}
    for k in sorted(twins):
        src = twins[k][0]
        lo_w = float(twins[k][2]) if len(twins[k]) > 2 else 0.0    # (the copy from this beat of the bar on)
        # (a dance on its words starting inside its bar: the whole bar first, so the beats that set the
        # hands up are alike too, else from the dance's own beat on)
        for lo in ((0.0, lo_w) if k in fixed and lo_w > 0 else (lo_w,)):
            S = [n for n in by_bar.get(src, []) if off(n, src) >= lo - 1e-6]
            K = [n for n in by_bar.get(k, []) if off(n, k) >= lo - 1e-6]
            if not S:
                continue
            if counts:
                c_k = {round(float(o) * 12) / 12 for o in counts.get(k, ())}
                s_offs = {off(n, src) for n in S}
                if any(off(n, k) in c_k and off(n, k) not in s_offs for n in K):
                    continue                                    # (this bar dances counts the earlier one rests on)
            times = {}
            for o in sorted({off(n, src) for n in S}):
                t = next((n.t for n in K if off(n, k) == o), None)
                times[o] = t if t is not None else at.get(k, {}).get(o)
                if times[o] is None and sound_at is not None:
                    times[o] = sound_at(bar + 4 * k + o)
            if k in fixed:
                # (a dance on its words: a hit the words have a sixteenth earlier or later here, the singer a
                # little ahead or behind, takes the earlier place's block: this bar's hit there, else its sound,
                # else a sound on the music a sixteenth either side)
                used = {t for t in times.values() if t is not None}
                for o in sorted(o_ for o_, t in times.items() if t is None):
                    near = sorted(((abs(off(n, k) - o), n.t) for n in K if 0 < abs(off(n, k) - o) <= 0.25 + 1e-6
                                   and n.t not in used), key=lambda z: z[0])
                    near = near or sorted(((abs(o2 - o), t2) for o2, t2 in at.get(k, {}).items()
                                           if 0 < abs(o2 - o) <= 0.25 + 1e-6 and t2 not in used), key=lambda z: z[0])
                    if not near and sound_at is not None:
                        for d_ in (-0.25, 0.25):
                            t2 = sound_at(bar + 4 * k + o + d_)
                            if t2 is not None and t2 not in used:
                                near.append((abs(d_), t2))
                    if near:
                        times[o] = near[0][1]
                        used.add(near[0][1])
            if any(t is None for t in times.values()):
                continue                                        # (no sound where the earlier bar had a hit)
            if any(b_ <= a_ for a_, b_ in zip([times[o] for o in sorted(times)], [times[o] for o in sorted(times)][1:])):
                continue                                        # (the hits out of order)
            ts = [times[o] for o in sorted(times)]
            if any(b_ - a_ < 0.03 for a_, b_ in zip(ts, ts[1:])):
                continue                                        # (two of its hits on one sound here)
            # the singing decides the blocks of a hook and of the song's final hit: this bar's stay unless the earlier
            # bar had them in the same places
            src_keep = {off(n, src) for n in S if round(n.t, 2) in keep}
            if any(round(n.t, 2) in keep and off(n, k) not in src_keep for n in K):
                continue
            t0, t1 = min(times.values()), max(times.values())
            others = [n for n in notes if not (k_of(n) == k and off(n, k) >= lo - 1e-6)]
            if any(0 < abs(n.t - t) < min_any for n in others for t in (t0, t1)):
                continue
            before = {c: max((n for n in others if n.c == c and n.t < t0 - 0.01 and n.d != 8), key=lambda n: n.t, default=None)
                      for c in (0, 1)}
            after = {c: min((n for n in others if n.c == c and n.t > t1 + 0.01 and n.d != 8), key=lambda n: n.t, default=None)
                     for c in (0, 1)}
            # (a run of copies keeps the way its bar before was copied)
            keep_v = variant_of.get(k - 1) if twins.get(k - 1, (None,))[0] == src - 1 else None
            # the voice arcs the bar's blocks give now (one starting, running or landing in it): a copy
            # keeps each of them
            held = [sp for sp in spans or [] if sp.get("kind") == "arc" and sp.get("c") in (0, 1)
                    and sp["t0"] - 0.02 <= t1 + 0.02 and sp["t1"] + ARC_SLACK_S >= t0 - 0.02]
            if held:
                now = [(n.t, n.c, n.x, n.y, n.d) for n in notes]
                held = [sp for sp in held if arc_lands(sp, sp["c"], now)]
                # (no later than the next syllable as far as it is known, _land_limits, and no block put in the
                # way of an arc whose way is clear now, arc_way_clear: until 1.9.1 neither was asked, and a copy
                # could keep a span whose arc make_arcs then refused)
                by_ = _land_limits(notes, held)
                clear_ = {id(sp) for sp in held if arc_way_clear(sp, sp["c"], now)}
                rest = [(n.t, n.c, n.x, n.y, n.d) for n in others]
            best = None
            for v in (("same",) if k in fixed else variants):
                cubes = sorted(((times[off(n, src)],) + _variant((n.c, n.x, n.y, n.d), v, angle_turn) for n in S),
                               key=lambda z: z[0])
                lost = False
                for sp in held:
                    c_ = sp["c"]
                    if t0 - 0.02 <= sp["t0"] <= t1 + 0.02:       # (it starts in the copy: the hand with the block there)
                        has = {z[1] for z in cubes if abs(z[0] - sp["t0"]) < 0.02 and z[4] != 8}
                        c_ = c_ if c_ in has else next(iter(has)) if len(has) == 1 else None
                    if c_ is None or not arc_lands(sp, c_, rest + cubes, by_.get(id(sp))) \
                            or (id(sp) in clear_ and not arc_way_clear(sp, c_, rest + cubes)):
                        lost = True
                        break
                if lost:
                    continue
                flips, bad, penalty, resets = set(), False, 0, 0
                for c in (0, 1):
                    mine = [z for z in cubes if z[1] == c and z[4] != 8]
                    if not mine:
                        continue
                    b = before[c]
                    if b is not None and mine[0][0] - b.t < min_gap:
                        bad = True
                    elif b is not None and mine[0][0] - b.t < rest_for(mine[0][0]):
                        if swing_parity(c, mine[0][4]) == swing_parity(c, b.d):
                            flips.add(c)
                    elif b is not None and mine[0][0] - b.t < REST_S:
                        # (a hand that rested a little may come in on the same swing again: the copy
                        # stays whole, though a copy where it swings on is better)
                        resets += swing_parity(c, mine[0][4]) == swing_parity(c, b.d)
                    elif swing_parity(c, mine[0][4]) != "fore":
                        flips.add(c)
                    e = after[c]
                    if e is not None and e.t - mine[-1][0] < min_gap:
                        bad = True
                    elif e is not None and e.t - mine[-1][0] < rest_for(e.t):
                        penalty += swing_parity(c, mine[-1][4]) == swing_parity(c, e.d)
                if bad:
                    continue
                score = (-penalty - len(flips), v == keep_v, -resets, v == "same")
                if best is None or score > best[0]:
                    best = (score, v, cubes, flips)
            if best is None or (k not in fixed and rng.random() >= honor and variant_of.get(k - 1) is None):
                continue
            _, v, cubes, flips = best
            # a hand arriving on the other swing: its blocks since it last rested are turned over (not
            # this copy's), unless one of them belongs to another copy or is a hook's, or turning them
            # would have the hands cut a two-hand pose they move together the other way (the other
            # hand's block there not turned with it)
            to_turn, drops = [], []
            stretches = {}
            for c in sorted(flips):
                stretch, prev_t = [], t0
                for n in sorted((n for n in others if n.c == c and n.t < t0 - 0.01), key=lambda n: -n.t):
                    if prev_t - n.t >= rest_s:
                        break
                    stretch.append(n)
                    prev_t = n.t
                if stretch:
                    stretches[c] = stretch
            turnable = {c: not any(id(n) in copied or round(n.t, 2) in keep for n in s_) for c, s_ in stretches.items()}
            while (hit := _tearing([s_ for c, s_ in stretches.items() if turnable[c]], others)) is not None:
                turnable[next(c for c, s_ in stretches.items() if s_ is hit[0])] = False
            for c, stretch in sorted(stretches.items()):
                if turnable[c]:
                    to_turn += stretch
                elif id(stretch[0]) not in copied and round(stretch[0].t, 2) not in keep:
                    # (the hand's blocks before lead into another copy, or into a pose: its last one
                    # goes, so the hand comes in on the swing this copy starts with)
                    drops.append(stretch[0])
            turn_in = {n.c for n in to_turn + drops}
            # a hand still arriving on the other swing (its blocks before belong to another copy, or a
            # hook's): its first block in this copy goes, so the rest of the copy, and the copies after
            # it along the part, stay as they were (turning the hand's blocks over would carry on through
            # every copy after it); a hand with a single block here, a hook's or one a voice arc starts
            # from has it turned over
            skip = set()
            for c in sorted(flips - turn_in):
                mine = [z for z in cubes if z[1] == c and z[4] != 8]
                if len(mine) >= 2 and round(mine[0][0], 2) not in keep \
                        and not any(abs(sp.get("t0", -9) - mine[0][0]) < 0.02 for sp in spans or []):
                    skip.add(id(mine[0]))
            # (a hand whose blocks in the copy would be turned over, the other hand's not, would cut the
            # copy's poses the other way: the bar stays as it was)
            turned = {c for c in flips - turn_in if not any(id(w) in skip for w in cubes if w[1] == c)}
            if turned:
                as_cubes = [Note(z[0] * bpm / 60.0, z[2], z[3], z[1], z[4], 0, z[0]) for z in cubes if id(z) not in skip]
                if _tearing([[n for n in as_cubes if n.c in turned]], as_cubes) is not None:
                    continue
            # a hook's or a shout's down double (both hands down) stays one: a copy that would play it
            # otherwise (its blocks as they will be played, turned runs included) leaves the bar as it is
            # (until 1.9.0 only where the copy put its blocks was checked: a copied bar put an up double on
            # a shout, and a mirrored one a single block, up)
            def _down2(g_):
                return {c_ for c_, _ in g_} == {0, 1} and all(d_ in (1, 6, 7) for _, d_ in g_)
            def _played_d(z_):
                turn_ = z_[1] in flips - turn_in and not any(id(w) in skip for w in cubes if w[1] == z_[1])
                return FLIP[z_[4]] if turn_ and z_[4] != 8 else z_[4]
            if any(_down2([(n.c, n.d) for n in K if round(n.t, 2) == tk])
                   and not _down2([(z[1], _played_d(z)) for z in cubes if id(z) not in skip and round(z[0], 2) == tk])
                   for tk in {round(n.t, 2) for n in K if round(n.t, 2) in keep}):
                continue
            if hole_s is not None and K:
                # (the copy as it will be played, the blocks that go included, against the bar as it is)
                lo, hi = min(min(n.t for n in K), t0), max(max(n.t for n in K), t1)
                kept = [n for n in others if all(n is not o for o in drops)]
                w_new = _widest_gap([z[0] for z in cubes if id(z) not in skip] + _around(kept, lo, hi))
                if w_new >= hole_s and w_new > _widest_gap([n.t for n in K] + _around(others, lo, hi)) + 0.05:
                    continue
            # (what the copy changes, kept so a copy that takes a voice arc away after all, a block left
            # in its way, its start or landing block gone in mending the flow, or its start turned so it
            # lands on the same swing, is undone; until 1.9.0 a turned start broke a sung ending's arc)
            lim_ = _land_limits(notes, spans)
            landed = arcs_flowing(notes, spans, lim_)
            undo = (list(notes), {id(n): n.d for n in notes}, {kk: list(v_) for kk, v_ in by_bar.items()}, set(copied),
                    [(sp, sp.get("c")) for sp in spans or []])
            for n in to_turn:
                if n.d != 8:
                    n.d = FLIP[n.d]
            for drop in drops:
                notes[:] = [n for n in notes if n is not drop]
                others = [n for n in others if n is not drop]
                for kk, lst in by_bar.items():
                    if any(n is drop for n in lst):
                        by_bar[kk] = [n for n in lst if n is not drop]
            new = []
            for z in cubes:
                if id(z) in skip:
                    continue
                t, c, x, y, d = z
                turn = c in flips - turn_in and not any(id(w) in skip for w in cubes if w[1] == c)
                n_ = Note(t * bpm / 60.0, x, y, c, FLIP[d] if turn and d != 8 else d, 0, t)
                new.append(n_)
                copied.add(id(n_))
                if pos_of is not None:
                    o = next(o for o, tt in times.items() if tt == t)
                    pos_of[id(n_)] = bar + 4 * k + o
            gone = {id(n) for n in K}
            notes[:] = [n for n in notes if id(n) not in gone] + new
            by_bar[k] = [n for n in by_bar.get(k, []) if id(n) not in gone] + new
            variant_of[k] = v
            done += 1
            # the blocks after the copy swing on from it (as mend_flow would turn them later), so
            # a later copy of the bars after this one copies them as they will be played. Where a
            # hand's turned blocks would have the hands cut a two-hand pose they move together the other
            # way, the first of them goes instead, so the hand comes in on the swing it has (a hook's,
            # the last hit's or one a voice arc starts from stays: then the pose's own block goes, the
            # hand sitting it out; both of them a hook's: the hand's swing just before them goes, the
            # copy's last block of that hand, so it arrives on the swing they need and none turns)
            def follow():
                alive = {id(x) for x in notes}
                lasts = {c: max((n for n in new if n.c == c and n.d != 8 and id(n) in alive), key=lambda n: n.t, default=None)
                         for c in (0, 1)}
                return [r for c in (0, 1) if lasts[c] is not None
                        for r in _turns(notes, c, rest_for, (lasts[c].t, swing_parity(c, lasts[c].d)),
                                        lambda n: id(n) in copied)]

            def droppable(n):
                return round(n.t, 2) not in keep and not any(abs(sp.get("t0", -9) - n.t) < 0.02 for sp in spans or [])
            kept_torn: set = set()
            unspared: set = set()
            for _ in range(16):
                # (a run that would turn a hook's down cut up: its first swing goes instead, so none of it
                # turns and the hook still comes down)
                runs_ = follow()
                bad = next((r for r in runs_ if id(r[0]) not in unspared and _spoils(r, keep)), None)
                if bad is not None:
                    drop = _spare(notes, bad, droppable)
                    if drop is None:
                        unspared.add(id(bad[0]))
                        continue
                else:
                    hit = _tearing(runs_, notes, kept_torn)
                    if hit is None:
                        break
                    run, n = hit
                    drop = next(([x] for x in (run[0], n) if droppable(x)), None)
                    if drop is None:
                        before_ = _swing_before(notes, run[0])
                        drop = before_ if before_ and all(droppable(x) for x in before_) else None
                    if drop is None:
                        kept_torn.add(id(n))
                        continue
                gone_ = {id(x) for x in drop}
                notes[:] = [x for x in notes if id(x) not in gone_]
                copied.difference_update(gone_)
                for kk, lst in by_bar.items():
                    if any(id(x) in gone_ for x in lst):
                        by_bar[kk] = [x for x in lst if id(x) not in gone_]
            runs_ = follow()
            # (a run that would still turn a hook's down cut up, its first swing and the hand's swing
            # before it both needed: the copy is undone, the hook keeps its down cut; until 1.9.0 the run
            # was turned, and a shout came up. So is one that would still have the hands cut a two-hand pose
            # opposite ways, no block of it free to go: until 1.9.1 it was turned all the same)
            spoiled = any(_spoils(r, keep) for r in runs_) or _tearing(runs_, notes) is not None
            for run in runs_:
                for n in run:
                    n.d = FLIP[n.d]
            # a voice arc starting here follows the hand that now has the block
            for sp in spans or []:
                if t0 - 0.02 <= sp.get("t0", -9) <= t1 + 0.02 and sp.get("c") in (0, 1):
                    has = {n_.c for n_ in new if abs(n_.t - sp["t0"]) < 0.02 and n_.d != 8}
                    if sp["c"] not in has and len(has) == 1:
                        sp["c"] = next(iter(has))
            stuck = False
            if entry_win is not None:                           # (a block left in a swing no clearing moves)
                alive = {id(n) for n in notes}
                changed = [n.t for n in notes if id(n) not in undo[1] or undo[1][id(n)] != n.d] + \
                          [n.t for n in undo[0] if id(n) not in alive]
                if changed:
                    lo_, hi_ = min(changed) - 0.3, max(changed) + 0.3
                    was = [copy.copy(n) for n in undo[0]]          # (the blocks as they were, turned back)
                    for w_, n in zip(was, undo[0]):
                        w_.d = undo[1][id(n)]
                    stuck = _stuck_swings(notes, lo_, hi_, entry_win, top) > _stuck_swings(was, lo_, hi_, entry_win, top)
            if spoiled or stuck or landed - arcs_flowing(notes, spans, lim_):
                notes[:] = undo[0]
                for n in notes:
                    n.d = undo[1][id(n)]
                by_bar.clear()
                by_bar.update(undo[2])
                copied.clear()
                copied.update(undo[3])
                for sp, c_ in undo[4]:
                    if c_ is not None:
                        sp["c"] = c_
                variant_of.pop(k, None)
                done -= 1
                continue                                    # (undone: the next way, if any)
            break
    notes.sort(key=lambda n: (n.t, n.c))
    return done


def mend_flow(notes: list, rest_s: float, keep_times=(), must_rest_s: float | None = None) -> int:
    """Each hand swings down, up, down...: a block on the same swing as the hand's block before it
    (less than rest_s apart: a hand that rested longer may reset; a hook or the final hit,
    `keep_times`, after must_rest_s when given) is turned over, and so on until the hand rests (a
    stack's blocks with the block they are cut with; a dot is a swing too, the one the flow needs, as
    check.py counts it). Where a turn would have the hands cut a two-hand pose they move together
    the other way (the other hand's block there not turned with it), the first block of the hand's
    turned run goes instead, so the hand comes in on the swing it has (a hook's or the final hit's
    stays: then the pose's own block goes, the hand sitting it out; both of them a hook's: the hand's
    swing just before the run goes, so it arrives on the swing the run has and none turns). A run
    that would turn the down cut of a hook, a shout or the final hit up (they come down with both
    arms) is not turned either: its first swing goes, or where that is the hook's, the hand's swing
    just before it. Where none of those may go, the run stays as it is (a flow break is left, as
    replay_bars leaves such a bar as it was): until 1.9.1 it was turned all the same, and a hook's,
    a shout's or the final hit's down cut came up, or the hands cut a pose opposite ways.
    Returns how many blocks were turned or went."""
    from bsmap import FLIP
    keep = {round(float(t), 2) for t in keep_times}

    def rest_for(t):
        return must_rest_s if must_rest_s is not None and round(float(t), 2) in keep else rest_s

    def runs():
        return [r for c in (0, 1) for r in _turns(notes, c, rest_for)]
    fixed = 0
    kept_torn: set = set()
    unspared: set = set()

    def droppable(x):
        return round(x.t, 2) not in keep
    for _ in range(len(notes)):
        rs = runs()
        # (a run that would turn a hook's down cut up: its first swing goes instead, see _spare)
        bad = next((r for r in rs if id(r[0]) not in unspared and _spoils(r, keep)), None)
        if bad is not None:
            drop = _spare(notes, bad, droppable)
            if drop is None:
                unspared.add(id(bad[0]))
                continue
        else:
            hit = _tearing(rs, notes, kept_torn)
            if hit is None:
                break
            run, n = hit
            drop = next(([x] for x in (run[0], n) if droppable(x)), None)
            if drop is None:
                before_ = _swing_before(notes, run[0])
                drop = before_ if before_ and all(droppable(x) for x in before_) else None
            if drop is None:
                kept_torn.add(id(n))
                continue
        gone_ = {id(x) for x in drop}
        notes[:] = [x for x in notes if id(x) not in gone_]
        fixed += len(drop)
    # (the runs left: none that would turn a hook's down cut up or tear a pose, with nothing free to go)
    final = [r for r in runs() if not _spoils(r, keep)]
    while (hit := _tearing(final, notes)) is not None:
        final = [r for r in final if r is not hit[0]]
    for r in final:
        for n in r:
            n.d = FLIP[n.d]
            fixed += 1
    return fixed


FLOW_WINDOW_S = 2.0      # check.py's flow break: the same hand swinging the same way again sooner than this


def limit_resets(notes: list, rest_s: float, cap: float, keep_times=()) -> int:
    """A hand that rested rest_s may come in on either swing (placement.RESET_S), and human maps of
    the easier levels do that now and then; a level that does it so often that its flow breaks (as
    check.py counts them: the same swing again within FLOW_WINDOW_S, a dot taken as the swing the
    flow needs) come to more than `cap` per 100 swings turns some of those resets back: a lone
    block's (a two-hand hit coming down together on a strong beat stays, as human Easy maps play it;
    a hook's and the final hit's stay), each time the one that takes away the most breaks (a hand
    chopping the same way bar after bar first), with the blocks after it that would then swing the
    same way too soon, until the level is under the cap or no turn helps. Never turns a two-hand
    pose's block against the other hand's. Changes `notes` in place; returns how many blocks turned."""
    from bsmap import FLIP, swing_parity
    from metrics import parity_breaks, swing_dir, swings
    keep = {round(float(t), 2) for t in keep_times}
    turned = 0
    for _ in range(len(notes)):
        sws = swings(notes)
        if not sws:
            break
        total = parity_breaks(sws)
        if 100.0 * total / len(sws) <= cap:
            break
        hands_at: dict = {}
        for s in sws:
            hands_at.setdefault(round(s[0].t, 2), set()).add(s[0].c)
        best = None
        for c in (0, 1):
            prev_p, prev_t = None, None
            for sw in (s for s in sws if s[0].c == c):
                p = swing_parity(c, swing_dir(sw))
                if p is None:                               # (as check.py counts it: metrics.parity_breaks)
                    fresh = prev_p is None or prev_t is None or sw[0].t - prev_t >= FLOW_WINDOW_S
                    prev_p = None if fresh else ("back" if prev_p == "fore" else "fore")
                    prev_t = sw[0].t
                    continue
                if prev_p is not None and p == prev_p and rest_s <= sw[0].t - prev_t < FLOW_WINDOW_S \
                        and len(hands_at[round(sw[0].t, 2)]) == 1 and round(sw[0].t, 2) not in keep:
                    t_ = sw[0].t
                    run = [x for r in _turns(notes, c, lambda t: FLOW_WINDOW_S if abs(t - t_) < 0.01 else rest_s,
                                             (prev_t, prev_p)) for x in r]
                    ids = {id(x) for x in run}
                    if run and run[0].t < t_ + 0.01 and all(id(x) in ids for x in sw) \
                            and not any(round(x.t, 2) in keep for x in run) and _tearing([run], notes) is None:
                        for x in run:
                            x.d = FLIP[x.d]
                        gain = total - parity_breaks(swings(notes))
                        for x in run:
                            x.d = FLIP[x.d]
                        if gain > 0 and (best is None or gain > best[0]):
                            best = (gain, run)
                prev_p, prev_t = p, sw[0].t
        if best is None:
            break
        for x in best[1]:
            x.d = FLIP[x.d]
        turned += len(best[1])
    return turned
