"""One Saber levels: every block for one saber, the right hand's (blue), built from the audio as the
two-hand levels are (the same rhythm: the music's strong beats, the voice, the parts that come back
with their rhythm; in a triplet feel on the thirds of the beat), and placed for one saber as human
One Saber levels place them (measured from them):

- every cut swings the other way from the one before (down, up, down...), through rests too; only
  after a long one (RESTART_S) does the saber start again with a downswing.
- the saber flows: from cut to cut it swings straight back or turns 135 degrees, rolling
  on round the way it last turned or back (a fast cut never turns less than 135 degrees, a slower
  one may turn 90), in the mix human levels use for that pace (TURNS, ROLL).
- each block sits on the side its cut points to (a left cut at the left, a down cut low in the
  middle, a diagonal in its corner: CELL_BY_DIR), near where the last swing left the saber (FLOW),
  rarely in the grid's middle, which hides what comes behind it.
- the saber travels across the lanes with the song: its dance where it has one (the song's
  figures: on a pose's count it heads for the lane of one arm's block, then the other's, and cuts
  that arm's way more often than any other, POSE_STEER), else its melody (the voice going up takes
  the saber to the right, going down to the left), else a sweep across the grid, two bars each way.
- it mixes down and up, sideways and diagonal cuts as human One Saber levels do, harder levels more
  diagonally (KIND_SHARE), whatever cuts the dance has; Easy and Normal have a dot now and then on a
  slow hit; a strong hit is a big downswing (or upswing).
- a part of the song that comes back plays the blocks it had (human One Saber levels repeat about
  40% of their bars). Where the saber would come into it on the other swing, the hit just before
  it is left out, so the part comes back as it was; where that hit is a strong one, the part is
  turned over, or on Expert and Expert+ the saber resets (cutting the same way twice) after a
  rest of 0.75 s or more (the preview's time to reset).
- a sung note held out: the saber follows it on an arc to its next block (the hits under it go).

The rhythm is a share of the two-hand level's (SHARE), its shortest gap a share of theirs for one
hand (GAP_SHARE): one saber cuts every block itself.
"""
from __future__ import annotations

import math

import numpy as np

import audio as A
import choreo
import figures as FG
import music_walls as MW
import placement as P
import view as VW
from bsmap import DIR_VEC, FLIP, Level, Note, offset_for_reaction, swing_parity

HAND = 1                                    # the saber: the right hand's (blue)
DIRS = {"fore": [d for d in range(8) if swing_parity(HAND, d) == "fore"],
        "back": [d for d in range(8) if swing_parity(HAND, d) == "back"]}
KIND = {0: "v", 1: "v", 2: "h", 3: "h", 4: "g", 5: "g", 6: "g", 7: "g"}

# The numbers below are measured from human One Saber levels (five, Easy to Expert+, of a song
# in a triplet feel), rounded and evened out between the levels.
# density: this share of the two-hand level's swings a second (one saber cuts every block itself)
SHARE = {"Easy": 0.85, "Normal": 0.72, "Hard": 0.68, "Expert": 0.75, "ExpertPlus": 0.7}
# the shortest time between two blocks: this share of the two-hand level's shortest time between one
# hand's blocks (one saber streams a little faster: the player has only the one hand to watch)
GAP_SHARE = {"Easy": 0.8, "Normal": 0.78, "Hard": 0.68, "Expert": 0.66, "ExpertPlus": 0.72}
# the kinds of cut (down/up, sideways, diagonal): one saber travels with diagonal and sideways cuts
# more than two hands do; easier levels cut down and up more
KIND_SHARE = {"Easy": {"v": 0.56, "h": 0.24, "g": 0.2}, "Normal": {"v": 0.52, "h": 0.2, "g": 0.28},
              "Hard": {"v": 0.43, "h": 0.17, "g": 0.4}, "Expert": {"v": 0.39, "h": 0.2, "g": 0.41},
              "ExpertPlus": {"v": 0.34, "h": 0.2, "g": 0.46}}
# how the saber turns from cut to cut, by the time between them (fast: under FAST_S, mid:
# under half a second, slow): straight back (180 degrees), a 135-degree turn (the saber rolls on:
# down, then up and over to one side), a 90-degree turn (only with time for it). Human One Saber
# levels turn 135 degrees about as often as straight back, which is what makes them flow.
TURNS = {"Easy": {"fast": {180: 0.55, 135: 0.45}, "mid": {180: 0.42, 135: 0.45, 90: 0.13},
                  "slow": {180: 0.42, 135: 0.38, 90: 0.2}},
         "Normal": {"fast": {180: 0.55, 135: 0.45}, "mid": {180: 0.45, 135: 0.47, 90: 0.08},
                    "slow": {180: 0.4, 135: 0.42, 90: 0.18}},
         "Hard": {"fast": {180: 0.6, 135: 0.4}, "mid": {180: 0.3, 135: 0.6, 90: 0.1},
                  "slow": {180: 0.2, 135: 0.55, 90: 0.25}},
         "Expert": {"fast": {180: 0.5, 135: 0.5}, "mid": {180: 0.3, 135: 0.5, 90: 0.2},
                    "slow": {180: 0.2, 135: 0.55, 90: 0.25}},
         "ExpertPlus": {"fast": {180: 0.45, 135: 0.55}, "mid": {180: 0.2, 135: 0.5, 90: 0.3},
                        "slow": {180: 0.2, 135: 0.5, 90: 0.3}}}
# a 135-degree turn turns the same way as the one before (the saber rolls round) this often, else back
ROLL = {"Easy": 0.75, "Normal": 0.7, "Hard": 0.55, "Expert": 0.6, "ExpertPlus": 0.6}

# where the next block sits: around the last one, moved FLOW_ON along both swings (the old one carries
# the saber on, the new one starts where that left it) and back along the old one by FLOW_BACK (a
# sideways swing is long: its way back starts lanes off), spread FLOW_SD lanes; the song pulls it
# toward its lane by STEER (a lane off: that much less likely, in log)
FLOW_ON = 0.8
FLOW_BACK = {"v": -0.3, "h": -1.4, "g": -0.9}
FLOW_SD = 1.35
STEER = 0.2
# one saber cannot dance both arms: on a pose's count it heads for the lane of the arm's block
# (POSE_STEER, as STEER) and cuts as it flows (the turns and kinds above), the dance's own cut this
# much likelier (POSE_KEEP), one 45 degrees off it POSE_NEAR: it ends within a lane of the arm's
# block nine times in ten, on its cut or one 45 degrees off four in five. Human One Saber levels keep
# the saber low and near the middle, cut sideways a fifth of the time and seldom jump across the
# grid on a fast hit; the arms' own spots and cuts would leave it in the corners with the dance's
# few cuts (a dance with no sideways move: none at all).
POSE_STEER = 0.6
POSE_KEEP = 3.0
POSE_NEAR = 1.5
CELL_SHARP = 1.0          # (how strongly the layout below decides the spot, against the flow)
MIDDLE = math.log(0.5)    # (a block in the grid's middle, which hides what comes behind it: half as likely)
TOP_ROW = {"Easy": 0.0, "Normal": 0.4}   # (the top row, hard to see past: never on Easy, rarer on Normal)
SPOT_PULL = 0.25          # (a turn whose swing leaves few good spots on the grid is that much less likely)
# where a block goes for its cut (rows bottom, middle, top; lanes left to right; % of the blocks with
# that cut): on the side its cut points to (a left cut at the left, a down cut low in the middle, a
# diagonal in its corner), so the saber's swing carries it out of the grid and back; left and right
# evened out
CELL_BY_DIR = {
    0: ((6.0, 24.5, 24.5, 6.0), (7.6, 6.4, 6.4, 7.6), (0.5, 5.2, 5.2, 0.5)),         # up
    1: ((6.6, 37.5, 37.5, 6.6), (3.2, 1.5, 1.5, 3.2), (0.5, 1.1, 1.1, 0.5)),         # down
    2: ((12.1, 18.5, 8.2, 0.5), (30.7, 12.3, 2.7, 4.0), (5.7, 4.7, 0.8, 0.5)),       # left
    3: ((0.5, 8.2, 18.5, 12.1), (4.0, 2.7, 12.3, 30.7), (0.5, 0.8, 4.7, 5.7)),       # right
    4: ((5.1, 16.7, 10.8, 1.4), (28.4, 7.2, 1.2, 3.5), (7.6, 11.8, 5.4, 0.8)),       # up-left
    5: ((1.4, 10.8, 16.7, 5.1), (3.5, 1.2, 7.2, 28.4), (0.8, 5.4, 11.8, 7.6)),       # up-right
    6: ((33.7, 26.9, 11.2, 0.9), (14.0, 7.6, 1.0, 0.8), (0.6, 3.1, 0.5, 0.5)),       # down-left
    7: ((0.9, 11.2, 26.9, 33.7), (0.8, 1.0, 7.6, 14.0), (0.5, 0.5, 3.1, 0.6)),       # down-right
    8: ((12.0, 6.5, 6.5, 12.0), (10.2, 8.3, 8.3, 10.2), (4.6, 8.3, 8.3, 4.6))}       # dot
# a part that comes back starts with the cut its first time had, the saber resetting (cutting the same
# way twice) when it arrives on the other swing, on these levels and with this long since the last block
# (human One Saber Expert and Expert+ levels do, after as little as half a second; a generated level
# waits the preview's time to reset, FLOW_RESET_S, as its flow rule asks; easier levels and a shorter
# rest turn the part over instead)
REPLAY_RESET_S = {"Expert": 0.75, "ExpertPlus": 0.75}
DOT_SHARE = {"Easy": 0.08, "Normal": 0.06, "Hard": 0.0, "Expert": 0.0, "ExpertPlus": 0.0}
RESTART_S = 2.5           # the saber keeps swinging the other way from its last cut through any rest shorter
                          # than this (human One Saber levels do, even over two beats), after it with a downswing
FAST_S = 0.3              # a cut this soon after the last one turns at least 135 degrees from it (else 90)
DOT_GAP_S = 0.6           # a dot only on a hit this long after the last one
STRONG = 0.85             # a hit this loud (its share of the song's loud hits) is a big down- or upswing


def angle(d0: int, d1: int) -> float:
    (ax, ay), (bx, by) = DIR_VEC[d0], DIR_VEC[d1]
    return math.degrees(math.acos(max(-1.0, min(1.0, (ax * bx + ay * by) / (math.hypot(ax, ay) * math.hypot(bx, by))))))


def turn_ok(d0: int | None, d1: int, dt: float) -> bool:
    """A cut d1 dt seconds after d0 turns far enough for one saber (a dot or a rest: any)."""
    if d0 is None or d0 == 8 or d1 == 8 or dt > 1.0:
        return True
    return angle(d0, d1) >= (135.0 if dt < FAST_S else 90.0)


def lane_path(a: A.Audio, chosen: list[dict], bar: int) -> list[float]:
    """Where across the grid (0 left .. 3 right) the saber heads at each hit: up the voice's range
    to the right while it sings (where the timed lyrics have a line, when there are any), else a
    sweep across the grid, two bars each way."""
    v = getattr(a, "voice", None)
    notes = sorted((n for n in (v.notes if v is not None else []) if n.get("pitch") is not None
                    and not math.isnan(n["pitch"])), key=lambda n: n["t"])
    lines = [(t0 - 0.3, (t1 or t0 + 4.0) + 0.3) for t0, _, t1 in (getattr(a, "lyrics", None) or [])]
    if lines:
        notes = [n for n in notes if any(l0 <= n["t"] <= l1 for l0, l1 in lines)]
    lo = hi = None
    if len(notes) >= 20:
        lo, hi = (float(x) for x in np.percentile([n["pitch"] for n in notes], [10, 90]))
    starts = np.array([n["t"] for n in notes])
    out = []
    for m in chosen:
        lane = None
        if lo is not None and hi - lo >= 2.0:
            i = int(np.searchsorted(starts, m["t"] + 0.08)) - 1
            if i >= 0 and m["t"] <= notes[i]["end"] + 0.2:
                lane = 3.0 * min(1.0, max(0.0, (notes[i]["pitch"] - lo) / (hi - lo)))
        if lane is None:
            ph = ((m["pos"] - bar) / 8.0) % 2.0
            lane = 3.0 * (ph if ph <= 1.0 else 2.0 - ph)
        out.append(lane)
    return out


def figure_cubes(chosen: list[dict], figs: dict, fig_bars: dict, bar: int) -> list[list | None]:
    """Each hit's pose from the song's figures (the blocks of the pose on its count, as written), or
    None (between counts, or no figure there)."""
    out: list[list | None] = []
    hits: dict = {}
    for m in chosen:
        k = int((m["pos"] - bar) // 4)
        fb = fig_bars.get(k)
        if fb is None:
            out.append(None)
            continue
        f = figs[fb["fig"]]
        if f.by_hit:                                        # (an old moves file: one step a hit)
            n = hits.get(fb["inst"], 0)
            hits[fb["inst"]] = n + 1
            p = f.poses[n % len(f.poses)][1]
        else:
            o = m["pos"] - bar - 4 * k + fb["phase"]
            j = min(range(len(f.poses)), key=lambda j_: abs(f.poses[j_][0] - o))
            p = f.poses[j][1] if abs(f.poses[j][0] - o) <= P.POSE_TOL else None
        out.append([(c, *p[c]) for c in sorted(p)] if p else None)
    return out


def build_one_saber_level(a: A.Audio, beats, stats: dict, diff: str, rng, bpm: float, tg: dict, bar: int,
                          whole_share: float = 0.6, figset: dict | None = None) -> Level:
    """One One Saber level from the audio (tg: the two-hand level's targets; its sps is scaled by
    SHARE here). The level's elements come after (create_song.add_one_saber_elements)."""
    gap = max(GAP_SHARE[diff] * tg["min_hand_gap"], 0.12)
    moms = P.candidate_moments(a, beats, bar)
    P.mark_lyric_lines(moms, a)
    P.mark_voice_runs(moms, a, diff, gap, bar, None, 60.0 / bpm)     # (on the level's beat, as the two-hand levels)
    P.mark_voice_holds(moms, a, diff)
    faded = P.audible_end(a)
    ring_out = P.mark_final_hit(moms, a, faded)
    stop = P.music_stop(moms, ring_out, faded)
    if stop is not None:
        moms = [m for m in moms if m["t"] <= stop + 0.05]
    # (a stretch with no beat: walls instead of blocks, as on the two-hand levels)
    quiet_spans = MW.beatless_spans(a, beats, bar)
    if stop is not None:                                    # (none on the sounds of a fade-out past it)
        quiet_spans = [(t0, min(t1, stop)) for t0, t1 in quiet_spans if t0 < stop - MW.CLEAR_S]
    span_keep = 1.0
    if quiet_spans and moms:
        dur_ = moms[-1]["t"] - moms[0]["t"]
        moms = [m for m in moms if P.is_priority(m) or m.get("final") or not MW.in_spans(m["t"], quiet_spans)]
        if moms and dur_ > 0:
            gone = sum(max(0.0, min(t1, moms[-1]["t"]) - max(t0, moms[0]["t"])) for t0, t1 in quiet_spans)
            span_keep = max(0.5, ((moms[-1]["t"] - moms[0]["t"]) - gone) / max(1e-6, moms[-1]["t"] - moms[0]["t"]))
    twins = choreo.song_twins(a, beats, bar)
    figs = (figset or {}).get("figs") or {}
    secs_ = (figset or {}).get("sections") or []
    bar_t0 = {k: v[0] for k, v in choreo.bar_times(beats, bar).items()}
    if figs and secs_:
        twins = {k: v for k, v in twins.items()
                 if FG.section_key(bar_t0.get(k, -1.0), secs_) == FG.section_key(bar_t0.get(v[0], -1.0), secs_)}
    fig_bars = FG.plan_bars(bar_t0, twins, figs, secs_, rng, beats, bar) if figs else {}
    if any(fb.get("anchor") is not None for fb in fig_bars.values()):
        twins = {k: v for k, v in twins.items() if FG.same_dance(fig_bars, k, v[0])}
        twins.update(FG.worded_twins(fig_bars))             # (a dance on its words: its first place's rhythm again)
    counts: dict[int, set] = {}
    for k_, fb in fig_bars.items():
        f_ = figs[fb["fig"]]
        if not f_.by_hit:
            for at, p_ in f_.poses:
                if p_ and fb["phase"] <= at < fb["phase"] + 4:
                    counts.setdefault(k_ // 2, set()).add(P.grid_off((k_ % 2) * 4 + at - fb["phase"]))
    target = tg["sps"] * SHARE[diff] * span_keep
    picked = P.pick_rhythm(moms, a, diff, target, gap, whole_share, bar, twins, counts, P.COUNT_PICK)
    chosen = P.repeat_rhythm(picked, moms, a, bar, twins, gap, counts)
    fin = next((m for m in moms if m.get("final")), None)
    if fin is not None:                                     # (the song's last hit is always played)
        chosen = [m for m in chosen if m is fin or not (0.0 < fin["t"] - m["t"] < gap + 0.01)]
        if fin not in chosen:
            chosen = sorted(chosen + [fin], key=lambda m: m["t"])
    if stop is not None:                                    # (no bar played again past the music's end)
        chosen = [m for m in chosen if m["t"] <= stop + 0.05]
    # a held sung note: the saber follows it on an arc to its next block, the hits under it go. Only
    # where the arc lands on the hit after them by make_arcs' rules (elements.span_lands: in time, and
    # before the next syllable sung on), and the walk and the timing keep its first and landing hit
    # (arc_hits): until 1.9.1 the hits went whatever came of the arc (no hit to land on in time, its
    # first or landing hit left out before a part that comes back, or taken out or moved by the timing),
    # and the level kept a gap with neither blocks nor an arc
    import elements as E
    spans, arc_hits, planned = [], {}, []
    for sp in P.voice_spans(a, diff):
        h = next((m for m in chosen if -0.08 <= m["t"] - sp["t0"] <= 0.12), None)
        if h is None or not 0.4 <= sp["t1"] - h["t"] <= 2.8:
            continue
        under = [m for m in chosen if h["t"] + 0.05 < m["t"] < sp["t1"] - 0.1]
        if any(P.is_priority(m) or m.get("final") or id(m) in arc_hits for m in under):
            continue                                        # (nor an arc's first or landing hit before it)
        land = next((m for m in chosen if m["t"] > h["t"] + 0.05 and not any(m is u for u in under)), None)
        span = {"kind": "arc", "c": HAND, "t0": h["t"], "t1": sp["t1"], "n": 1}
        if land is None or not E.span_lands(span, h["t"], land["t"], a):
            continue
        chosen = [m for m in chosen if not any(m is u for u in under)]
        spans.append(span)
        arc_hits.setdefault(id(h), set()).add("head")
        arc_hits.setdefault(id(land), set()).add("land")
        planned.append((h, land, span))

    lanes = lane_path(a, chosen, bar)
    poses = figure_cubes(chosen, figs, fig_bars, bar) if fig_bars else [None] * len(chosen)
    got: dict = {}
    notes = walk(chosen, lanes, poses, twins, bar, diff, rng, bpm, got, arc_hits)
    by_t = {n.t: n for n in notes}
    arcs_ = [(by_t[h["t"]], by_t[land["t"]], span) for h, land, span in planned if h["t"] in by_t and land["t"] in by_t]
    on_the_music(notes, a, beats, bpm, arcs_)
    for head, _, span in arcs_:
        span["t0"] = head.t                                 # (its first block as the timing left it)
    mend(notes, diff)
    offset = offset_for_reaction(bpm, tg["njs"], tg["reaction_ms"])
    hj, far = VW.jump(bpm, tg["njs"], offset)
    got["view_moves"] = VW.clear_view(notes, diff, tg["njs"], hj, far)   # (no block behind a nearer one on screen)
    lvl = Level(diff, "OneSaber", f"{diff}OneSaber.generated.dat", "2.6.0", tg["njs"], offset, notes, [], [])
    lvl.vocal_spans = spans
    lvl.beatless_spans = quiet_spans
    lvl.body_moves = FG.body_moves(fig_bars, figs, beats, bar, None, stop)     # (the dance's leans: walls)
    lvl.stats_note = {"hits_chosen": len(chosen), "cubes": len(notes), "voice_arcs": len(spans),
                      "figure_bars": len(fig_bars), "twin_bars": len(twins), "bar_phase": bar, **got,
                      "kinds": {k: round(sum(1 for n in notes if n.d != 8 and KIND[n.d] == k) / max(1, len(notes)), 2)
                                for k in ("v", "h", "g")}}
    return lvl


def walk(chosen: list[dict], lanes: list[float], poses: list, twins: dict, bar: int, diff: str, rng,
         bpm: float, info: dict | None = None, arc_hits: dict | None = None) -> list[Note]:
    """The blocks, one a hit, for one saber (see the module's notes). info gets how many came back
    with a part that comes back (replayed) and from the dance's poses (posed). arc_hits: {id(hit):
    {"head", "land"}} of the hits a held note's arc starts or lands on (build_one_saber_level): never
    left out, and a first block is no dot (an arc starts on a cut). Until 1.9.1 either could be left
    out and a first block could be a dot: arcs lost with the hits under them gone."""
    arc_hits = arc_hits or {}
    notes: list[Note] = []
    got = {"replayed": 0, "posed": 0}
    st = {"last": None, "sense": None, "kinds": {"v": 0, "h": 0, "g": 0}}
    by_bar: dict[int, dict] = {}
    arm = {"last": None}

    def where(i):
        k = int((chosen[i]["pos"] - bar) // 4)
        return k, P.grid_off(chosen[i]["pos"] - bar - 4 * k)

    def fixed(i, p):
        """The block hit i must have on swing p: its part's first time (a part that comes back,
        turned over for the other swing), else the dance's pose; or None. And its source."""
        k, off = where(i)
        tw = twins.get(k)
        if tw is not None and off in by_bar.get(tw[0], {}):
            x, y, d = by_bar[tw[0]][off]
            if d != 8 and swing_parity(HAND, d) != p:
                d = FLIP[d]
            return (x, y, d), "replayed", None
        if poses[i]:
            # the dance: the block of the arm not taken last time (the saber goes from one arm's
            # place to the other's), the one on this swing first; turned over when neither is
            # (flow_cube places it: it heads for that lane, the arm's cut likelier)
            c, x, y, d = sorted(poses[i], key=lambda h: (h[3] != 8 and swing_parity(HAND, h[3]) != p,
                                                         h[0] == arm["last"]))[0]
            if d != 8 and swing_parity(HAND, d) != p:
                d = FLIP[d]
            return (x, y, d), "posed", c
        return None, None, None

    par = None
    for i, m in enumerate(chosen):
        t = m["t"]
        last = st["last"]
        dt = 9.0 if last is None else t - last[0]
        rest = last is None or dt >= RESTART_S
        p = "fore" if rest or par is None else ("back" if par == "fore" else "fore")
        d_last = None if rest or last is None else last[3]
        k, off = where(i)
        # the last hit before a part that comes back, where the saber would come into it on the
        # other swing than the part's first time: this hit is left out, so the part comes back as
        # it was (not turned over block by block); never a strong hit, the last one or a voice arc's
        # (a hook line's held note, or a held note's arc's first or landing hit: arc_hits)
        if i + 1 < len(chosen) and last is not None and not (P.is_priority(m) or m.get("final") or m.get("phrase")
                                                             or id(m) in arc_hits):
            k1, off1 = where(i + 1)
            tw1 = twins.get(k1)
            if k1 != k and tw1 is not None and off1 in by_bar.get(tw1[0], {}) and chosen[i + 1]["t"] - last[0] < RESTART_S:
                d1 = by_bar[tw1[0]][off1][2]
                if d1 != 8 and swing_parity(HAND, d1) == p:
                    got["left_out"] = got.get("left_out", 0) + 1
                    continue
        tw = twins.get(k)
        if tw is not None and not rest and dt >= REPLAY_RESET_S.get(diff, 9.0) and where(i - 1)[0] != k \
                and off in by_bar.get(tw[0], {}):
            d0 = by_bar[tw[0]][off][2]
            if d0 != 8 and swing_parity(HAND, d0) != p:
                p, d_last = swing_parity(HAND, d0), None     # (the saber resets: the part comes back as it was)
        cand, how, c = fixed(i, p)
        if how == "replayed" and not turn_ok(d_last, cand[2], dt):
            cand = None
        # the next block, when it is set already (a part that comes back): this one turns comfortably
        # into it
        nxt = None
        if cand is None or how == "posed":
            if i + 1 < len(chosen) and chosen[i + 1]["t"] - t < RESTART_S:
                nc, how1, _ = fixed(i + 1, "back" if p == "fore" else "fore")
                if how1 == "replayed" and nc[2] != 8:
                    nxt = (nc[2], chosen[i + 1]["t"] - t)
        if cand is not None:
            got[how] += 1
            if c is not None:
                arm["last"] = c
            if how == "posed":
                cand = flow_cube(st, d_last, p, lanes[i], m, diff, rng, dt, nxt, pose=cand)
        else:
            cand = flow_cube(st, d_last, p, lanes[i], m, diff, rng, dt, nxt)
        x, y, d = cand
        if d == 8 and "head" in arc_hits.get(id(m), ()):    # (an arc starts on a cut: the one its swing brings)
            d = FLIP[d_last] if d_last not in (None, 8) and swing_parity(HAND, FLIP[d_last]) == p else (1 if p == "fore" else 0)
        if d_last not in (None, 8) and d != 8 and round(angle(d_last, d)) == 135:
            st["sense"] = turn_sense(d_last, d)
        elif rest:
            st["sense"] = None
        if d != 8:
            st["kinds"][KIND[d]] += 1
        notes.append(Note(t * bpm / 60.0, x, y, HAND, d, 0, t))
        by_bar.setdefault(k, {})[off] = (x, y, d)
        st["last"] = (t, x, y, d)
        par = p
    if info is not None:
        info.update(got)
    return notes


def on_the_music(notes: list[Note], a: A.Audio, beats, bpm: float, arcs=()) -> bool:
    """placement.on_the_music for one saber, with its held notes' arcs kept (arcs: (first block, landing
    block, span) of each): an off-time block moves onto a sound in time or goes; an arc's first block is
    never taken out and moves onto a sound at most (timing.plan_fixes' heads), its landing block only
    snaps onto the beat (tails: only these, a One Saber level has no hook words' arcs), and neither
    moves where the arc would no longer land by make_arcs' rules (elements.span_lands) while staying
    clear of the blocks around it. Until 1.9.1 placement's own: either could go, after the hits under
    the note had gone, and the blocks where the last two-hand level built had its hook words' arcs land
    (left on the song's audio, a.hook_ends) only snapped onto the beat. Returns whether anything changed."""
    import elements as E
    import timing as TM
    if len(beats) < 2 or not notes:
        return False
    music, grid = TM.for_build(a, beats)
    heads = [h.t for h, _, _ in arcs]
    tails = [land.t for _, land, _ in arcs]
    moves, drops, _ = TM.plan_fixes([n.t for n in notes], music, grid, 60.0 / bpm, tails, heads)
    for h, land, sp in arcs:
        kh, kl = round(h.t, 4), round(land.t, 4)
        if (kh in moves or kl in moves) and not E.span_lands(sp, moves.get(kh, h.t), moves.get(kl, land.t), a):
            # (where they stood the arc lands: there, unless a block moved too near them)
            final = [moves.get(round(n.t, 4), n.t) for n in notes if n is not h and n is not land
                     and round(n.t, 4) not in drops]
            if all(abs(f - n.t) >= TM.MIN_GAP_S for f in final for n in (h, land)):
                moves.pop(kh, None)
                moves.pop(kl, None)
    if not moves and not drops:
        return False
    for n in list(notes):
        k = round(n.t, 4)
        if k in drops:
            notes.remove(n)
        elif k in moves:
            n.t = moves[k]
            n.b = n.t * bpm / 60.0
    notes.sort(key=lambda n: (n.b, n.c))
    return True


def turn_sense(d0: int, d1: int) -> int:
    """Which way the saber turns from cut d0 to d1: 1 counterclockwise, -1 clockwise, 0 straight."""
    (ax, ay), (bx, by) = DIR_VEC[d0], DIR_VEC[d1]
    cr = ax * by - ay * bx
    return 1 if cr > 0 else -1 if cr < 0 else 0


def _unit(d: int) -> tuple[float, float]:
    vx, vy = DIR_VEC[d]
    n = math.hypot(vx, vy)
    return vx / n, vy / n


def is_strong(m: dict) -> bool:
    """A hit loud or important enough for a big downswing (or upswing)."""
    return m.get("pct", 0.0) >= STRONG or P.is_priority(m) or bool(m.get("final"))


def cut_weight(st: dict, d_last, d1: int, p: str, strong: bool, diff: str, dt: float) -> float:
    """How likely cut d1 on swing p is after the cut d_last, dt seconds before (see flow_cube): its
    turn's share in the level's mix for that pace, rolling on or back, the level's mix of kinds;
    0 for a turn the mix has not."""
    if d_last in (None, 8):
        w = {1: 0.5, 6: 0.2, 7: 0.2, 2: 0.1}.get(d1, 0.1) if p == "fore" else {0: 0.5, 4: 0.2, 5: 0.2, 3: 0.1}.get(d1, 0.1)
    else:
        a = int(round(angle(d_last, d1)))
        w = TURNS[diff]["fast" if dt < FAST_S else "mid" if dt < 0.5 else "slow"].get(a, 0.0)
        if a == 135:
            same = st["sense"] is not None and turn_sense(d_last, d1) == st["sense"]
            w *= (ROLL[diff] if same else 1.0 - ROLL[diff]) if st["sense"] is not None else 0.5
        if w <= 0.0:
            return 0.0
    n_cut = sum(st["kinds"].values())
    if n_cut >= 12:                                        # (keep near the level's mix of cuts)
        have = st["kinds"][KIND[d1]] / n_cut
        w *= min(3.0, max(0.33, KIND_SHARE[diff][KIND[d1]] / max(have, 0.02)))
    if strong and KIND[d1] == "v":
        w *= 2.0
    return w


def flow_cube(st: dict, d_last, p: str, lane: float, m: dict, diff: str, rng, dt: float,
              nxt: tuple | None = None, pose: tuple | None = None) -> tuple[int, int, int]:
    """A block on swing p that flows from the last one: its turn drawn from the level's mix for the
    time since the last cut (TURNS: straight back, a 135-degree turn rolling on the way the last one
    turned or back (ROLL), a 90-degree turn with time for it), on the spot the swing carries the saber
    to (FLOW_ON, FLOW_BACK), pulled toward the lane the song takes it to (STEER), on the side its cut
    points to (CELL_BY_DIR). The kinds of cut stay near the level's mix (KIND_SHARE). nxt: the next
    block's cut and the time to it, when that is set already: this one turns comfortably into it.
    pose: the dance's block for this hit (its spot and cut): the saber heads for its lane (POSE_STEER)
    and its cut is likelier (POSE_KEEP, one 45 degrees off it POSE_NEAR)."""
    last = st["last"]
    strong = is_strong(m)
    opts = []
    dirs = [d1 for d1 in DIRS[p] if turn_ok(d_last, d1, dt)]
    if nxt is not None:
        dirs = [d1 for d1 in dirs if turn_ok(d1, nxt[0], nxt[1])] or dirs
    steer = STEER
    if pose is not None:
        lane, steer = pose[0], POSE_STEER
    for d1 in dirs:
        w = cut_weight(st, d_last, d1, p, strong, diff, dt)
        if pose is not None and pose[2] != 8:
            w *= POSE_KEEP if d1 == pose[2] else POSE_NEAR if angle(pose[2], d1) < 50.0 else 1.0
        if w > 0.0:
            opts.append((d1, w))
    if not opts:
        d1 = FLIP[d_last] if d_last not in (None, 8) else (1 if p == "fore" else 0)
        opts = [(d1, 1.0)]
    # the turn first (by its weight, a little less where the grid leaves its swing few good spots),
    # then the spot for it
    by_d = {}
    for d1, w in opts:
        if last is not None and d_last not in (None, 8):
            ux, uy = _unit(d_last)
            vx, vy = _unit(d1)
            mx = last[1] + FLOW_ON * (ux + vx) + FLOW_BACK[KIND[d_last]] * ux
            my = last[2] + FLOW_ON * (uy + vy) + FLOW_BACK[KIND[d_last]] * uy
        else:
            mx, my = lane, 0.6
        cs = []
        for x in range(4):
            for y in range(3):
                s = -((x - mx) ** 2 + (y - my) ** 2) / (2 * FLOW_SD ** 2) - steer * (x - lane) ** 2
                if y == 2 and diff in TOP_ROW:
                    if TOP_ROW[diff] <= 0.0:
                        continue
                    s += math.log(TOP_ROW[diff])
                s += CELL_SHARP * math.log(CELL_BY_DIR[d1][y][x] / 100.0)
                if y == 1 and x in (1, 2):
                    s += MIDDLE                            # (the grid's middle hides what comes behind it)
                cs.append((math.exp(s), x, y))
        by_d[d1] = (w, cs)
    zs = {d1: sum(c[0] for c in cs) for d1, (w, cs) in by_d.items()}
    z_mean = sum(zs.values()) / len(zs)
    ws = [(w * (zs[d1] / z_mean) ** SPOT_PULL, d1) for d1, (w, _) in by_d.items()]
    r = rng.random() * sum(w for w, _ in ws)
    for w, d in ws:
        r -= w
        if r <= 0:
            break
    cs = by_d[d][1]
    r = rng.random() * sum(c[0] for c in cs)
    for c in cs:
        r -= c[0]
        if r <= 0:
            break
    _, x, y = c
    if DOT_SHARE[diff] and not strong and dt >= DOT_GAP_S and rng.random() < DOT_SHARE[diff]:
        d = 8
    return x, y, d


def mend(notes: list[Note], diff: str) -> int:
    """After timing moved or dropped a block: every cut swings the other way from the one before
    (the closest cut on the right swing, turning comfortably), a block on the spot of the one just
    before it in a moment too short to see past it moves a lane, towards the next block (a row lower
    or higher it stays behind the first one on screen: view.py). A cut straight back on the spot
    stays (a chop), except on the spots right in front of the eyes (placement.EYE_SPOTS), where the
    first block hides the second whichever way it is cut. Returns how many changed."""
    changed = 0
    prev = None
    par = None
    ns = sorted(notes, key=lambda n: n.t)
    for i, n in enumerate(ns):
        dt = 9.0 if prev is None else n.t - prev.t
        if prev is None or dt >= RESTART_S:
            par = "fore" if n.d == 8 else swing_parity(HAND, n.d)
            prev = n
            continue
        want = "back" if par == "fore" else "fore"
        if n.d != 8 and prev.d != 8 and dt >= REPLAY_RESET_S.get(diff, 9.0) and swing_parity(HAND, n.d) == par:
            prev = n                                        # (a reset the walk made: a part coming back as it was)
            continue
        if n.d != 8 and (swing_parity(HAND, n.d) != want or not turn_ok(prev.d, n.d, dt)):
            opts = [d for d in DIRS[want] if turn_ok(prev.d, d, dt)] or [FLIP[prev.d]] if prev.d != 8 else DIRS[want]
            n.d = min(opts, key=lambda d: angle(d, n.d) if n.d != 8 else 0.0)
            changed += 1
        if (n.x, n.y) == (prev.x, prev.y) and P.SWING_MERGE_S < dt < P.VISION_S[diff] and (
                (n.x, n.y) in P.EYE_SPOTS or (n.d != 8 and prev.d != 8 and abs(angle(prev.d, n.d) - 180.0) > 1.0)):
            nxt = ns[i + 1] if i + 1 < len(ns) else None
            to = nxt.x if nxt is not None else 1.5
            for x in sorted((x for x in (n.x - 1, n.x + 1) if 0 <= x <= 3), key=lambda x: abs(x - to)):
                if not any(o is not n and abs(o.t - n.t) <= P.VISION_S[diff] and (o.x, o.y) == (x, n.y) for o in ns):
                    n.x = x
                    changed += 1
                    break
        par = want
        prev = n
    return changed
