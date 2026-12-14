"""Arcs over the held notes, hook words and sung line endings a level leaves without one (audit.py
lists them): one saber follows the voice with an arc while the other keeps the beat. Used by the
song builder for every level it makes from the audio, and by fix_arcs.py for levels made earlier.

For each such stretch (t0..t1, where the singing starts and stops), in time order:
  - the arc's first block: that hand's block where the stretch starts (as audit.py looks for it: within
    0.12 s of a held note's start, 0.03 s of a hook word's double, 0.15 s before (audit.ENDING_OWN_LEAD_S)
    to 0.26 s after a sung ending's start, early enough for the arc to cover three quarters of it); for a held note
    with none there, the hand's block up to VOICE_LEAD_S before it while the voice sings on from it
    into the note (as audit.py takes such an arc too); never a block that already starts or ends an arc
    or a chain. A dot there is turned into the cut the hand's flow brings it to (an arc starts on a
    cut); with no block there at all (the rhythm took the moment and a later pass gave it up, or the
    hand's nearest block is too early or too late), one is added where the voice attacks the stretch
    (or on a clear sound there; for a held note, where the voice attacks it up to VOICE_LEAD_S early and
    sings on into it), no sooner after the hand's last block than the level already swings
    that hand (HEAD_GAP_PCT), cut the way the hand's flow brings it. Either is undone with the arc
    when no arc fits;
  - that hand's blocks while the voice is followed are taken out (at most MAX_REMOVE; none that is an
    arc's end or a chain's first block). The other hand is not touched: it keeps the beat;
  - a landing block goes on a sound near where the singing stops (on the beat where one is), at least
    MIN_ARC_S after the first block (over three quarters of a sung ending), MIN_SWING_S before the
    hand's next block, and before the next syllable is sung on;
  - its cut turns at least 135 degrees from the first block's, and at least 90 from the hand's next
    block when that comes within FLOW_RESET_S (no flow break); it swings the other way from the
    first block (135 degrees from a side cut can be the same swing) and from the next block when that
    comes before the hand has rested (placement.RESET_S); where that next block leaves no such cut,
    it is taken out too (within MAX_REMOVE);
  - its spot: a few natural places for that hand; one that brings any new preview mark near it (a
    hidden block, crossed or clashing hands, a blocked swing, a shared spot, a block in the arc's way),
    or crosses the other hand's block at that moment in another row, is not used. Where the other
    hand's blocks are on the arc's curve, they step a lane or two outward (as the song builder clears
    a held note's arc: elements._clear_arc_way); and where every landing is still in the way, the first
    block's cut is turned a little (45 degrees, the same swing), away from the other hand, so the arc
    curves out on its own side (until 1.9.0 neither: a long sung ending in a busy level, the other
    hand playing on under the curve, got no arc). An arc the audit
    would not count (its items do not drop) is taken back and the next spot, cut or hand is tried.
    With none that fits, the stretch stays as it was, and each hand's reason is given in words
    (try_span's `why`, complete's `missed`: fix_arcs.py prints them).
The hand with fewer blocks to take out goes first. Levels thinned from a human map are not changed.
"""
from __future__ import annotations

import math

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import elements as E
import timing as TM
from audit import ENDING_OWN_LEAD_S
from bsmap import DIR_VEC, Level, Note, swing_parity
from metrics import DOUBLE_S

MAX_REMOVE = 6         # blocks of the following hand taken out for one arc, at most
MIN_ARC_S = 0.35       # an arc at least this long
MIN_SWING_S = 0.3      # the landing block and the hand's next block at least this far apart
FLOW_RESET_S = 0.75    # (as the preview: a hand cutting again within this needs a turn of 90 degrees or more)
WINDOW_S = 2.0         # preview marks are compared this far around an arc
KINDS = {"held notes with no arc": "held", "hook words sung on with no arc": "hook", "sung line endings with no arcs": "ending"}
# where the arc's first block may be (before, after the stretch's start) and how early it may land; a sung ending's
# from as early before it as the audit takes an ending's own arc (until 1.9.1 from 0.1 s, though the audit takes one
# from 0.15 s since 1.9.0: a block 0.12 s before an ending started no arc)
HEAD = {"held": (0.12, 0.12, 0.15), "hook": (0.03, 0.03, 0.32), "ending": (ENDING_OWN_LEAD_S, 0.26, 0.35)}
VOICE_LEAD_S = 0.6     # a held note's arc may start this long before it ...
SUNG_SHARE = 0.6       # ... on the hand's block there, when the voice sings this share of the time from it to the note
CLEAR_FREE_S = {"Easy": 0.6, "Normal": 0.5, "Hard": 0.45, "Expert": 0.3, "ExpertPlus": 0.25}   # (as make_arcs: a spot
#                        the other hand's block steps to is free this long)
HEAD_GAP_PCT = 10      # an added first block comes no sooner after the hand's block before it than this share of
                       # the level's own swings of that hand do (its quickest tenth): no faster than the level plays


def angle(a: int, b: int) -> float:
    if a not in DIR_VEC or b not in DIR_VEC or a == 8 or b == 8:
        return 180.0
    (x0, y0), (x1, y1) = DIR_VEC[a], DIR_VEC[b]
    return math.degrees(math.acos(max(-1.0, min(1.0, (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1))))))


def landing_time(music: TM.Music, grid: TM.Grid, t1: float, early: float, after: float, before: float) -> float | None:
    """A sound to land on near where the singing stops (from `early` before it to 0.65 s after),
    between `after` and `before`: on the beat grid if one is, nearest the end."""
    on = music.onsets
    cand = [float(s) for s in on[(on >= t1 - early) & (on <= t1 + 0.65)]
            if after <= s <= before and TM.clear_sound(float(s), music, grid)]   # (a landing block in time too)
    if not cand:
        return None
    on_grid = [s for s in cand if not grid.trusted or float(grid.dev(s)[0]) <= TM.ODD_S]
    return min(on_grid or cand, key=lambda s: abs(s - t1))


def cuts_for(head_d: int, next_d: int | None, gap_next: float, c: int | None = None,
             rest_s: float = FLOW_RESET_S) -> list[int]:
    """Landing cuts: 135 degrees or more from the head's, and 90 or more from the hand's next block's
    when that one is soon; for hand c, also the other swing from the head's (a forehand after a
    backhand: 135 degrees from a side cut can be the same swing, and an arc whose two blocks swing the
    same way is refused) and from the next block's when that comes before the hand has rested
    (rest_s: the difficulty's RESET_S); the most turned first."""
    out = []
    for d in range(8):
        if angle(head_d, d) < 135:
            continue
        if next_d is not None and next_d != 8 and gap_next < FLOW_RESET_S and angle(d, next_d) < 90:
            continue
        if c is not None:
            p = swing_parity(c, d)
            if p == swing_parity(c, head_d) or (next_d is not None and next_d != 8 and gap_next < rest_s
                                                and p == swing_parity(c, next_d)):
                continue
        out.append(d)
    return sorted(out, key=lambda d: -angle(head_d, d))


def turned_heads(c: int, head_d: int) -> list[int]:
    """Cuts the arc's first block may turn to when the arc's way is blocked: 45 degrees off its own, the same
    swing (the hand's flow into it stays), the one pointing away from the other hand first."""
    if head_d not in DIR_VEC or head_d == 8:
        return []
    out = [d for d in range(8) if d != head_d and angle(head_d, d) <= 45.5 and swing_parity(c, d) == swing_parity(c, head_d)]
    return sorted(out, key=lambda d: -(DIR_VEC[d][0] if c == 1 else -DIR_VEC[d][0]))


def undo(lv: Level, arcs: list[dict], e: dict) -> None:
    """An edit try_span returned taken back: the arc, its landing block, the blocks it took out, its first block
    as it was (added: taken out; turned: its cut back) and the other hand's blocks it stepped aside."""
    lv.notes.remove(e["added"])
    lv.notes.extend(e["gone"])
    if e.get("head_fix") == "added":
        lv.notes.remove(e["first"])
    else:
        e["first"].d = e["head_was"]
    for n, x, y in e.get("stepped", []):
        n.x, n.y = x, y
    lv.notes.sort(key=lambda o: o.t)
    arcs[:] = [s for s in arcs if not (abs(s["tb"] - e["added"].b) < 1e-4 and s["c"] == e["added"].c)]


def spots(c: int, head: Note, d: int, diff: str | None = None) -> list[tuple[int, int]]:
    """Places to try for the landing block of hand c cutting d: the head's lane, then the hand's own
    lanes, on spots the difficulty allows (no top row on Easy and Normal, nothing at eye height in
    the two middle lanes below Expert)."""
    home = [0, 1] if c == 0 else [3, 2]
    rows = [0, 1] if d in (0, 4, 5) else ([1, 2, 0] if d in (1, 6, 7) else [1, 0])
    out = []
    for x in [head.x] + home:
        for y in rows:
            if (x, y) in out or (y == 2 and diff in ("Easy", "Normal")) \
                    or (x in (1, 2) and y == 1 and diff in ("Easy", "Normal", "Hard")):
                continue
            out.append((x, y))
    return out


def local_marks(lv: Level, arcs: list[dict], t0: float, t1: float, beat_of) -> set:
    """The preview's marks between t0 and t1 (a level cut down to that window, so a check costs
    little): {(kind, time)}. beat_of(t): the level's beat at time t; the arcs (in beats) in the window
    are those with an end between its first and last beat (until 1.9.1 an arc's beat times the seconds
    per beat around t1, its time only with one tempo from beat 0: on a level with a tempo map the new
    arc and the ones next to it could be left out of the window, and far ones taken in)."""
    from preview import find_problems
    lo, hi = t0 - WINDOW_S, t1 + WINDOW_S
    blo, bhi = beat_of(lo), beat_of(hi)
    sub = Level(lv.difficulty, lv.characteristic, "window.generated.dat", "3.3.0", lv.njs, lv.offset,
                [n for n in lv.notes if lo <= n.t <= hi], [o for o in lv.bombs if lo <= o.t <= hi],
                [w for w in lv.walls if w.t_end >= lo and w.t <= hi])
    sub.raw = {"version": "3.3.0", "sliders": [s for s in arcs if blo <= float(s["b"]) <= bhi or blo <= float(s["tb"]) <= bhi]}
    return {(p["kind"], round(p["t"], 2)) for p in find_problems(sub) if t0 - 1.0 <= p["t"] <= t1 + 1.0}


def taken(arcs: list[dict], chains: list[dict]) -> set:
    """(beat, colour) of every arc end and chain head: blocks no other arc may start on or take out."""
    out = {(round(float(s.get("b", 0.0)), 3), int(s.get("c", 0))) for s in arcs}
    out |= {(round(float(s.get("tb", 0.0)), 3), int(s.get("c", 0))) for s in arcs}
    out |= {(round(float(s.get("b", 0.0)), 3), int(s.get("c", 0))) for s in chains}
    return out


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def head_miss(hand: list, ends: set, c: int, kind: str, t0: float, t1: float, sung=None) -> str:
    """Why hand c has no block to start the arc over t0..t1 on (try_span's rule for the first block),
    in words: its nearest block, and what keeps it out."""
    lead, late_head, _ = HEAD[kind]
    near = [n for n in hand if -VOICE_LEAD_S - 0.4 <= n.t - t0 <= max(late_head, 0.25 * (t1 - t0)) + 0.6]
    if not near:
        return f"no block of its own near where the singing starts ({_clock(t0)})"
    n = min(near, key=lambda o: abs(o.t - t0))
    dt = n.t - t0
    at = (f"its block where the singing starts ({_clock(n.t)})" if abs(dt) < 0.005 else
          f"its nearest block ({_clock(n.t)}, {abs(dt):.2f} s {'after' if dt > 0 else 'before'} the singing starts)")
    if n.d == 8:
        return f"{at} is a dot (an arc starts on a cut)"
    if (round(n.b, 3), c) in ends:
        return f"{at} already starts or ends an arc or a chain"
    if dt > late_head:
        return f"{at} comes too late: an arc may start at most {late_head:.2f} s after it"
    if kind == "ending" and dt > 0.25 * (t1 - t0):
        return f"{at} comes too late to arc over three quarters of the sung ending"
    if dt < -lead:
        if kind == "held" and dt >= -VOICE_LEAD_S and sung is not None:
            return (f"{at} comes early, and the voice sings only {sung(n.t, t0):.0%} of the time from it into the note "
                    f"(an arc may start up to {VOICE_LEAD_S:.1f} s early where it sings {SUNG_SHARE:.0%})")
        return f"{at} comes too early: an arc may start at most {lead:.2f} s before it"
    return f"{at} cannot start an arc"


def flow_swing(hand: list, t: float, rest: float) -> str:
    """The swing hand c's next cut at time t comes on: the other one from its last cut's (each dot after
    that cut swung the other way again), 'fore' (down) when the hand rested `rest` or longer or has
    cut nothing yet. hand: its blocks, in time order."""
    before = [n for n in hand if n.t < t - 1e-6]
    if not before or t - before[-1].t >= rest:
        return "fore"
    k = max((i for i, n in enumerate(before) if n.d != 8), default=None)
    if k is None:
        return "fore"
    par = swing_parity(before[k].c, before[k].d)
    for _ in before[k + 1:]:                               # (a dot is swung the other way from the block before)
        par = "back" if par == "fore" else "fore"
    return "back" if par == "fore" else "fore"


def quick_gap(hand: list) -> float:
    """The level's own quick swing of this hand: HEAD_GAP_PCT of its gaps between blocks are this short
    or shorter (MIN_SWING_S with too few to tell)."""
    gaps = sorted(b.t - a.t for a, b in zip(hand, hand[1:]) if b.t - a.t > 0.05)
    if len(gaps) < 10:
        return MIN_SWING_S
    return gaps[int(len(gaps) * HEAD_GAP_PCT / 100)]


def added_head(lv: Level, hand: list, c: int, t0: float, lo: float, hi: float, music: TM.Music, grid: TM.Grid,
               beat_of, voice_onsets, rest: float, sounds: bool = True) -> Note | None:
    """A first block for hand c's arc where it has none (not in lv.notes yet): on the voice's attack
    nearest t0 between lo and hi (else, with `sounds`, on a clear sound there), at least quick_gap after the
    hand's block before it and before none of its own blocks that the arc keeps, cut the way its flow brings
    it, in its home lanes (the bottom row), on its own side of the other hand's block there. None when
    there is no such place."""
    va = [u for u in voice_onsets if lo <= u <= hi]
    on = [float(u) for u in music.onsets if lo <= u <= hi and TM.clear_sound(float(u), music, grid)] if sounds else []
    gap = quick_gap(hand)
    for u in sorted(va, key=lambda u: abs(u - t0)) + sorted(on, key=lambda u: abs(u - t0)):
        prev = [n for n in hand if n.t < u]
        if prev and u - prev[-1].t < gap:
            continue
        if any(abs(n.t - u) < 0.03 for n in hand):
            continue
        d = 1 if flow_swing(hand, u, rest) == "fore" else 0
        other = [o for o in lv.notes if o.c != c and abs(o.t - u) <= DOUBLE_S]
        lanes = [1, 0] if c == 0 else [2, 3]
        for x in lanes:
            if any((o.x, o.y) == (x, 0) for o in other) or any(x > o.x if c == 0 else x < o.x for o in other):
                continue
            return Note(round(beat_of(u), 4), x, 0, c, d, 0, u)
    return None


def try_span(lv: Level, arcs: list[dict], chains: list[dict], kind: str, t0: float, t1: float,
             music: TM.Music, grid: TM.Grid, beat_of, voice_onsets, sung=None, accept=None,
             why: list | None = None) -> dict | None:
    """One arc over t0..t1: lv.notes and arcs changed in place and the edit returned, or None
    (nothing changed). beat_of(t): the level's beat at time t. sung(a, b): the share of a..b the
    voice sings (audit.sung_share; without it a held note's arc starts only where the note does).
    accept(): whether the level with the arc just placed is kept (complete(): the audit's items
    drop); refused, it is taken back and the next spot, cut or hand is tried. why: given a list,
    each hand's reason for no arc is added to it, in words ("left hand: ...")."""
    lead, late_head, early = HEAD[kind]
    notes = sorted(lv.notes, key=lambda n: n.t)
    ends = taken(arcs, chains)
    va = [u for u in voice_onsets if u >= t1 - 0.05]
    syllable_limit = (min(va) + 0.15) if va else 1e9      # (not over the next syllable sung on)
    from placement import RESET_S
    from bsmap import STACK_S

    def at_once(n: Note) -> bool:
        """Block n is cut at one moment with another of its hand (a stack, a pair of dots, a slider's blocks):
        turned alone it would break their shape."""
        return any(o is not n and o.c == n.c and abs(o.t - n.t) <= STACK_S for o in lv.notes)
    # (the chains' cells: a block stepping out of the arc's way never steps onto a chain's)
    beat_s = 1.0 / max(1e-6, beat_of(t1 + 1.0) - beat_of(t1))  # (seconds per beat here)
    spots_ = E.chains_at(lv.notes, chains)

    def on_chain(x_: int, y_: int, t_: float) -> bool:
        return any(abs(t_ - tc) < 0.5 * beat_s and (x_, y_) in cells for tc, _, cells, _ in spots_)
    rest = RESET_S.get(lv.difficulty, FLOW_RESET_S)       # (a hand rested this long may come in on either swing)

    def no(c, text):
        if why is not None:
            why.append(f"{'left' if c == 0 else 'right'} hand: {text}")
    options = []
    for c in (0, 1):
        hand = [n for n in notes if n.c == c]
        free = [n for n in hand if n.d != 8 and (round(n.b, 3), c) not in ends]
        # (a sung ending: early enough to cover three quarters of it)
        late = min(late_head, 0.25 * (t1 - t0)) if kind == "ending" else late_head
        heads = [n for n in free if -lead <= n.t - t0 <= late]
        if not heads and kind == "held" and sung is not None:
            # (the hand's block a little before the note, the voice singing on from it into the note)
            heads = [n for n in free if -VOICE_LEAD_S <= n.t - t0 < -lead and sung(n.t, t0) >= SUNG_SHARE]
        fix = None                                         # (the first block turned from a dot, or added)
        if heads:
            x = min(heads, key=lambda n: abs(n.t - t0))
            hd = x.d
        else:
            # (a dot cut at one moment with another of its hand, a pair of dots, is not turned alone:
            # until 1.9.1 it was, and its mate stayed a dot beside the new arrow)
            dots = [n for n in hand if n.d == 8 and (round(n.b, 3), c) not in ends and -lead <= n.t - t0 <= late
                    and not at_once(n)]
            nb = None if dots else added_head(lv, hand, c, t0, t0 - lead, t0 + late, music, grid, beat_of,
                                              voice_onsets, rest)
            if nb is None and not dots and kind == "held" and sung is not None:
                # (where the voice attacks the note up to VOICE_LEAD_S early and sings on into it, as an arc
                # may start from the hand's block there: until 1.9.0 a first block was added only by t0)
                sung_in = [u for u in voice_onsets if t0 - VOICE_LEAD_S <= u < t0 - lead and sung(u, t0) >= SUNG_SHARE]
                nb = added_head(lv, hand, c, t0, t0 - VOICE_LEAD_S, t0 - lead, music, grid, beat_of, sung_in, rest,
                                sounds=False) if sung_in else None
            if dots:
                x = min(dots, key=lambda n: abs(n.t - t0))
                hd, fix = (1 if flow_swing(hand, x.t, rest) == "fore" else 0), "turned"
            elif nb is not None:
                x, hd, fix = nb, nb.d, "added"
            else:
                no(c, head_miss(hand, ends, c, kind, t0, t1, sung))
                continue
        first = x.t + MIN_ARC_S
        if kind == "ending":                                # (arcs over at least 75% of a sung ending)
            first = max(first, max(x.t, t0) + 0.75 * (t1 - t0))
        tt = landing_time(music, grid, t1, early, first, syllable_limit)
        if tt is None:
            lo, hi = max(t1 - early, first), min(t1 + 0.65, syllable_limit)
            no(c, f"the next syllable ({_clock(syllable_limit - 0.15)}) comes before an arc from its block at {_clock(x.t)} "
                  f"could land" if hi < lo else
                  f"no sound in time to land on where the singing stops ({_clock(lo)}-{_clock(hi)})")
            continue
        gone = [n for n in hand if x.t < n.t < tt + MIN_SWING_S]
        if len(gone) > MAX_REMOVE or any((round(n.b, 3), c) in ends for n in gone):
            no(c, f"the arc would take out {len(gone)} of its blocks (at most {MAX_REMOVE})" if len(gone) > MAX_REMOVE
               else "a block of its under the arc starts or ends another arc or a chain")
            continue
        tb = beat_of(tt)
        if any(int(s.get("c", 0)) == c and float(s["b"]) < tb and float(s["tb"]) > x.b for s in arcs):
            no(c, "it follows another arc there already")
            continue                                       # (one saber follows one arc at a time)
        nxt = [n for n in hand if n.t >= tt + MIN_SWING_S and n not in gone]
        y = nxt[0] if nxt else None
        # (the hand's next block leaves no landing cut a turn from both: it gives way too, when it may)
        if y is not None and not cuts_for(hd, y.d, y.t - tt, c, rest) and len(gone) < MAX_REMOVE and (round(y.b, 3), c) not in ends:
            gone = gone + [y]
            y = nxt[1] if len(nxt) > 1 else None
        other_busy = sum(1 for n in notes if n.c != c and x.t < n.t < tt)
        # (a hand whose first block is there already goes before one whose block is turned or added)
        options.append((len(gone) + (fix is not None), -other_busy, c, x, tt, gone, y, hd, fix))
    options.sort(key=lambda o: (o[0], o[1]))
    for _, _, c, x, tt, gone, y, hd, fix in options:
        before = local_marks(lv, arcs, x.t, tt, beat_of)
        was = x.d
        if fix == "added":
            lv.notes.append(x)
            lv.notes.sort(key=lambda o: o.t)
        for n in gone:
            lv.notes.remove(n)
        placed, stepped, any_cuts, heads_tried = None, [], False, 0
        miss = {"spot": 0, "path": 0, "marks": {}, "audit": {}}     # (what kept each landing out, how often)
        used = {id(n) for n in lv.notes if (round(n.b, 3), n.c) in ends}
        # (a first block cut with another of its hand at one moment keeps its cut: until 1.9.1 it turned alone,
        # and the stack's other block kept the old one)
        for h_d in [hd] + ([] if at_once(x) else turned_heads(c, hd)):
            if h_d != hd and not miss["path"]:
                break                                       # (a turned first block only for an arc's way blocked)
            x.d = h_d
            heads_tried += 1
            cuts = cuts_for(h_d, y.d if y is not None else None, (y.t - tt) if y is not None else 9.0, c, rest)
            any_cuts = any_cuts or bool(cuts)
            for d in cuts:
                for sx, sy in spots(c, x, d, lv.difficulty):
                    if any(abs(o.t - tt) < 0.03 and (o.x, o.y) == (sx, sy) for o in lv.notes):
                        miss["spot"] += 1
                        continue
                    # crossed hands with the other hand's block there, in any rows (the preview marks a
                    # crossing in one row only; check.py, any crossing in a generated level)
                    if any(abs(o.t - tt) <= DOUBLE_S and o.c != c and (sx > o.x if c == 0 else sx < o.x) for o in lv.notes):
                        miss["spot"] += 1
                        continue
                    land = Note(round(beat_of(tt), 4), sx, sy, c, d, 0, tt)
                    lv.notes.append(land)
                    lv.notes.sort(key=lambda o: o.t)
                    stepped = []
                    clear = E.arc_path_clear(x, land, lv.notes)
                    if not clear:                           # (the other hand's blocks on the curve: a lane or two out)
                        was_xy = [(n, n.x, n.y) for n in lv.notes if n.c != c and x.t < n.t < tt + 0.2]
                        clear = E._clear_arc_way(x, land, lv.notes, used, CLEAR_FREE_S.get(lv.difficulty, 0.3), lv.difficulty,
                                                 taken=on_chain)
                        stepped = [(n, ox, oy) for n, ox, oy in was_xy if (n.x, n.y) != (ox, oy)]
                    if clear and E.over_chain(x, land, spots_):
                        clear = False                       # (over the other hand's chain as it is cut: until 1.9.1 not asked)
                    if clear:
                        arc = {"b": round(x.b, 4), "c": c, "x": x.x, "y": x.y, "d": x.d, "mu": 1,
                               "tb": land.b, "tx": sx, "ty": sy, "tc": d, "tmu": 1, "m": 0}
                        arcs.append(arc)
                        new_marks = local_marks(lv, arcs, x.t, tt, beat_of) - before
                        ok = (accept() if accept is not None else True) if not new_marks else False
                        if ok and not isinstance(ok, str):
                            placed = land
                            break
                        if new_marks:
                            for k in {k for k, _ in new_marks}:
                                miss["marks"][k] = miss["marks"].get(k, 0) + 1
                        else:
                            r = ok if isinstance(ok, str) and ok else "the caller's check"
                            miss["audit"][r] = miss["audit"].get(r, 0) + 1
                        arcs.remove(arc)
                    else:
                        miss["path"] += 1
                    for n, ox, oy in stepped:              # (taken back with the arc)
                        n.x, n.y = ox, oy
                    stepped = []
                    lv.notes.remove(land)
                if placed:
                    break
            if placed:
                break
        if placed is None:
            lv.notes.extend(gone)
            if fix == "added":
                lv.notes.remove(x)
            x.d = was
            lv.notes.sort(key=lambda o: o.t)
            arc_at = f"an arc from {'a block added' if fix == 'added' else 'its dot turned' if fix == 'turned' else 'its block'} at {_clock(x.t)} to {_clock(tt)}"
            if not any_cuts:
                no(c, f"{arc_at}: no landing cut turns far enough from that block's and from its next block's")
                continue
            told = [f"its first cut turned {heads_tried - 1} way{'s' if heads_tried > 2 else ''} too"] if heads_tried > 1 else []
            told += [f"refused at {k} landing{'s' if k > 1 else ''} ({r})" for r, k in miss["audit"].items()]
            told += [f"a new preview mark ({m}) at {k}" for m, k in miss["marks"].items()]
            told += [f"a block in its way at {miss['path']} (the other hand's could not step aside)"] if miss["path"] else []
            told += [f"{miss['spot']} landing spot{'s' if miss['spot'] > 1 else ''} taken or across the other hand's block"] \
                if miss["spot"] else []
            no(c, f"{arc_at}, {len(cuts)} landing cut{'s' if len(cuts) > 1 else ''} tried: " + "; ".join(told))
            continue
        arcs.sort(key=lambda s: s["b"])
        # (head_fix: the first block "turned" from a dot or "added"; first, head_was: that block and its
        # cut before (a block's own cut turned off the other hand too), stepped: the other hand's blocks
        # stepped out of the arc's way and where they were, for taking the arc back: undo)
        return {"kind": kind, "t0": round(t0, 2), "t1": round(t1, 2), "hand": "LR"[c], "head": round(x.t, 3),
                "land": round(tt, 3), "removed": len(gone), "gone": gone, "added": placed,
                "head_fix": fix, "first": x, "head_was": was, "stepped": stepped}
    return None


def missing(items: dict) -> list[tuple[str, float, float]]:
    """(kind, t0, t1) of the stretches audit.level_items lists as needing an arc, in time order."""
    return sorted(((KINDS[k], it["t0"], it["t1"]) for k in KINDS for it in items.get(k, [])), key=lambda s: s[1])


def count(items: dict) -> int:
    return sum(len(v) for v in items.values())


def level_audit(ctx, lv: Level, arcs: list[dict], sec_of) -> dict:
    """audit.level_items for a level whose arcs are given in beats (sec_of(b): seconds of beat b)."""
    import audit
    rec = audit.level_record(ctx, lv)
    if rec and rec.get("no_arc"):                          # (what an earlier pass found no arc for is tried again)
        rec = {k: v for k, v in rec.items() if k != "no_arc"}
    return audit.level_items(ctx, lv.notes, [(sec_of(float(s["b"])), int(s["c"]), sec_of(float(s["tb"]))) for s in arcs],
                             lv.difficulty, rec)[0]


def off_count(lv: Level, arcs: list[dict], music: TM.Music, grid: TM.Grid, sec_of,
              spb: float | None = None) -> tuple[int, int]:
    """What an arc must not add, each on its own: off-time block moments (timing.off_time, arcs'
    landing blocks as such: taking a hand's blocks out can leave a block of a steady run alone, with no
    sound under it) and arcs whose two blocks swing the same way (forehand or backhand both). spb: the
    seconds per mapped beat check.py judges the timing with (audit.Context's spb, timing.spb_of: the song's
    BPM); without it, the tempo at beat 0 (all until 1.9.1 took that one, another beat than check.py's on
    a level with a tempo map)."""
    tails = [sec_of(float(s["tb"])) for s in arcs]
    spb = spb or (sec_of(1.0) - sec_of(0.0))
    return len(TM.off_time(TM.cut_times(lv.notes), music, grid, spb, tails)), len(E.same_way_arcs(lv.notes, arcs))


def no_worse(new: tuple, old: tuple) -> bool:
    return all(b <= a for a, b in zip(old, new))


def refusal(cur: dict, new: dict, off: tuple, new_off: tuple) -> str:
    """Why complete() takes an arc back, in words: what the audit would list with it that it does
    not now, or what off_count would add."""
    added = [f"{k} {it.get('text', '')}".strip() for k in new for it in new[k]
             if it.get("text") not in {o.get("text") for o in cur.get(k, [])}]
    out = []
    if added:
        out.append("the audit would list " + "; ".join(added[:2]))
    elif count(new) >= count(cur):
        out.append("the audit's items would not drop")
    if new_off[0] > off[0]:
        out.append("a block would be left out of time")
    if new_off[1] > off[1]:
        out.append("its two blocks would swing the same way")
    return ", and ".join(out) or "refused"


def complete(lv: Level, arcs: list[dict], chains: list[dict], ctx, music: TM.Music, grid: TM.Grid,
             beat_of, sec_of, missed: list | None = None) -> list[dict]:
    """Arcs over every stretch the audit (ctx: audit.Context) lists for this level as needing one,
    each kept only if the audit's items drop with it and no block is left out of time. lv.notes and
    arcs change in place; returns the edits kept. beat_of(t) / sec_of(b): the level's beat at a time,
    and the time of a beat. missed: given a list, each stretch left with no arc is added to it,
    {"kind", "t0", "t1", "why": [each hand's reason, in words]}."""
    import audit
    voice_on = [float(u) for u in ctx.voice.a.onsets] if ctx.voice is not None else []
    sung = (lambda a, b: audit.sung_share(ctx.voice, a, b)) if ctx.voice is not None else None  # noqa: E731
    cur = level_audit(ctx, lv, arcs, sec_of)
    spb = getattr(ctx, "spb", None)                        # (check.py's seconds per beat: off_count)
    off = off_count(lv, arcs, music, grid, sec_of, spb)
    kept = []
    for kind, t0, t1 in missing(cur):
        if (kind, t0, t1) not in missing(cur):             # (an arc made for an earlier stretch covers this one too)
            continue
        got = {}
        why: list = []

        def accept():
            # (kept only if the audit's items drop and no block is left out of time: an arc that
            # takes more than it gives is taken back, and try_span tries the next place; refused,
            # the reason in words)
            new = level_audit(ctx, lv, arcs, sec_of)
            new_off = off_count(lv, arcs, music, grid, sec_of, spb)
            # (and it lists nothing it did not list before: until 1.9.0 a repair could trade a shout's
            # down double for an arc, one item fewer in all with a new one among them)
            had_ = {(k_, round(it_["t0"], 2)) for k_ in cur for it_ in cur[k_]}
            if count(new) < count(cur) and no_worse(new_off, off) and \
                    all((k_, round(it_["t0"], 2)) in had_ for k_ in new for it_ in new[k_]):
                got.update(new=new, off=new_off)
                return True
            return refusal(cur, new, off, new_off)
        e = try_span(lv, arcs, chains, kind, t0, t1, music, grid, beat_of, voice_on, sung=sung, accept=accept, why=why)
        if e is not None:
            cur, off = got["new"], got["off"]
            kept.append(e)
        elif missed is not None:
            missed.append({"kind": kind, "t0": t0, "t1": t1, "why": why})
    return kept
