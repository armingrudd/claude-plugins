"""Figures: a song's moves as patterns of blocks on the counts of the music, played as they are
written. A figure is a few poses, one per count (a beat, or half a beat); a pose says where each
hand's block is and which way it is cut: where the hand arrives on that count, cut the way the hand
travels into it (see references/song-moves.md).

A pose is written as the grid seen from the player, top row first, four lanes each:

    "...E|....|z..."   the left hand (lower case) low on the left cutting down-left, the right
                       hand (upper case) high on the right cutting up-right: a diagonal stretch

    u up, d down, l left, r right, q up-left, e up-right, z down-left, c down-right, o dot;
    "-" (or "") is a count with no block.

The figures come from the song's music video (its moves file: references/song-moves.md); a
song without one is built with the general moves of its kind of music instead (placement.py).
Every level of a song plays the same figures (easier levels simpler), and a part of the song that
comes back plays its earlier figures again.
"""
from __future__ import annotations

import re

GLYPH = "udlrqezco"
DIR_OF = {g: i for i, g in enumerate(GLYPH)}
MIRROR_DIR = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}
FLIP = {0: 1, 1: 0, 2: 3, 3: 2, 4: 6, 6: 4, 5: 7, 7: 5, 8: 8}       # the other swing (down for up)
UPSIDE = {0: 1, 1: 0, 2: 2, 3: 3, 4: 6, 6: 4, 5: 7, 7: 5, 8: 8}     # the same move upside down
FORE = {0: {1, 3, 6, 7}, 1: {1, 2, 6, 7}}                         # forehand swings per hand
FLIP_PAR = {"fore": "back", "back": "fore"}
POSE_RE = re.compile(r"^[udlrqezcoUDLRQEZCO.]{4}\|[udlrqezcoUDLRQEZCO.]{4}\|[udlrqezcoUDLRQEZCO.]{4}$")


def parity(c: int, d: int) -> str | None:
    if d == 8:
        return None
    return "fore" if d in FORE[c] else "back"


def parse_pose(s: str) -> dict[int, tuple[int, int, int]]:
    """'...E|....|z...' -> {0: (x, y, d), 1: (x, y, d)} (hand -> block); '-' -> {}."""
    s = (s or "").strip()
    if s in ("", "-"):
        return {}
    if not POSE_RE.match(s):
        raise ValueError(f"pose {s!r}: three rows of four ('...E|....|z...'), top row first")
    out: dict[int, tuple[int, int, int]] = {}
    for r, row in enumerate(s.split("|")):
        y = 2 - r
        for x, ch in enumerate(row):
            if ch == ".":
                continue
            c = 0 if ch.islower() else 1
            if c in out:
                raise ValueError(f"pose {s!r}: two blocks for the {'left' if c == 0 else 'right'} hand")
            out[c] = (x, y, DIR_OF[ch.lower()])
    if 0 in out and 1 in out and out[0][:2] == out[1][:2]:
        raise ValueError(f"pose {s!r}: both hands on one spot")
    return out


# Two hands cutting the same way are lined up across the cut, like one wide blade (as human maps
# have them, 16,000 two-hand hits): up or down side by side in a row, left or right one above the
# other in the outer lane the swing goes to, the hand of that side on top (49 human maps stack
# four in five of their same-way side pairs in one lane, 94% of those in that outer lane), a
# diagonal along the other diagonal.
# (row of the left hand's block, then of the right hand's: lanes side by side, left hand left)
BLADE_ROWS = {4: (1, 2), 5: (2, 1), 6: (1, 0), 7: (0, 1)}


class CrossedPose(dict):
    """A pose written with the wrists crossed (the left hand's block right of the right hand's, in one
    row, both cutting down or both up): laid out side by side like any other, and marked, so that
    placement crosses it again from Hard on where the hands have time (placement.cross_arms)."""
    crossed = True


def lined_up(p: dict) -> dict:
    """A pose whose two hands cut the same way, laid out as one wide blade around where it was
    written; any other pose as it is. (Crossed wrists: CrossedPose.)"""
    if len(p) != 2 or p[0][2] != p[1][2] or p[0][2] == 8:
        return p
    (x0, y0, d), (x1, y1, _) = p[0], p[1]
    if d in (0, 1):                                         # up / down: side by side in the row
        y = round((y0 + y1) / 2 - 0.01)
        if x0 < x1 and y0 == y1:
            return p
        x = min(2, max(0, int((x0 + x1) // 2)))
        out = {0: (x, y, d), 1: (x + 1, y, d)}
        return CrossedPose(out) if y0 == y1 and x0 > x1 or getattr(p, "crossed", False) else out
    if d in (2, 3):                                         # left / right: one above the other, in
        x = 0 if d == 2 else 3                              # the outer lane the swing goes to
        top, low = (0, 1) if d == 2 else (1, 0)
        rows = sorted({y0, y1}) if y0 != y1 else ([0, 1] if y0 < 2 else [1, 2])
        return {top: (x, max(rows), d), low: (x, min(rows), d)}
    r0, r1 = BLADE_ROWS[d]                                  # diagonals: across the cut
    x = min(2, max(0, int((x0 + x1) // 2)))
    return {0: (x, r0, d), 1: (x + 1, r1, d)}


def pose_str(p: dict) -> str:
    if not p:
        return "-"
    rows = [["."] * 4 for _ in range(3)]
    for c, (x, y, d) in p.items():
        g = GLYPH[d]
        rows[2 - y][x] = g if c == 0 else g.upper()
    return "|".join("".join(r) for r in rows)


def mirrored(p: dict) -> dict:
    """The other hand, on the opposite side."""
    return {1 - c: (3 - x, y, MIRROR_DIR[d]) for c, (x, y, d) in p.items()}


def upside_down(p: dict) -> dict:
    """The same move with every swing the other way (a figure that starts on the other swing):
    each hand arrives at the same spots, coming from the opposite direction."""
    return {c: (x, y, FLIP[d]) for c, (x, y, d) in p.items()}


class Figure:
    """Poses at beat offsets within the figure; `length` beats long (a whole number of bars,
    usually one or two)."""

    def __init__(self, name: str, poses: list[tuple[float, dict]], length: float, about: str = "",
                 by_hit: bool = False):
        self.name, self.poses, self.length, self.about = name, poses, length, about
        self.by_hit = by_hit                                # (an old moves file's steps: one per hit, no counts)
        self.flags = (False, False)                         # (mirrored, upside down: how variant() made it)

    def variant(self, mirror: bool = False, upside: bool = False) -> "Figure":
        out = []
        for at, p in self.poses:
            q = mirrored(p) if mirror else p
            q = upside_down(q) if upside else q
            q = lined_up(q)
            if getattr(p, "crossed", False) and not getattr(q, "crossed", False):
                q = CrossedPose(q)                          # (mirrored or turned over: still crossed wrists)
            out.append((at, q))
        f = Figure(self.name, out, self.length, self.about, self.by_hit)
        f.flags = (mirror, upside)
        return f

    def first_parities(self) -> dict[int, str]:
        out = {}
        for _, p in self.poses:
            for c, (x, y, d) in p.items():
                if c not in out and parity(c, d):
                    out[c] = parity(c, d)
        return out

    def doubles(self) -> float:
        hit = [p for _, p in self.poses if p]
        return sum(1 for p in hit if len(p) == 2) / max(1, len(hit))

    def to_json(self) -> dict:
        return {"about": self.about, "length": self.length,
                "poses": [[at, pose_str(p)] for at, p in self.poses]}


def figure_from_spec(name: str, spec: dict) -> Figure:
    """A moves file's figure: {"poses": ["...E|....|z...", ...], "count": 1} (one pose per count
    of `count` beats; "-" a count with no block) or {"poses": [[beat, pose], ...]} (poses at their
    beats), with an optional "length" in beats (default: whole bars covering the poses)."""
    poses_in = spec.get("poses") or []
    count = float(spec.get("count", 1.0))
    if count <= 0:
        raise ValueError(f"figure {name}: count must be more than 0 beats")
    poses = []
    for i, item in enumerate(poses_in):
        if isinstance(item, (list, tuple)):
            at, s = float(item[0]), item[1]
        else:
            at, s = i * count, item
        poses.append((at, lined_up(parse_pose(s))))
    if not any(p for _, p in poses):
        raise ValueError(f"figure {name}: no blocks")
    end = max(at for at, _ in poses) + count
    length = float(spec.get("length") or max(4.0, 4.0 * -(-end // 4)))
    if any(at < 0 or at >= length for at, _ in poses):
        raise ValueError(f"figure {name}: a pose outside its {length:g} beats")
    poses.sort(key=lambda z: z[0])
    return Figure(name, poses, length, spec.get("about", ""))


def figure_from_steps(name: str, steps: list[dict], about: str = "") -> Figure:
    """An old (version 1) move: steps of {"L": [x, y, d], "R": [x, y, d]}, one per hit."""
    poses = []
    for i, s in enumerate(steps):
        p = {}
        if "L" in s:
            p[0] = tuple(int(v) for v in s["L"])
        if "R" in s:
            p[1] = tuple(int(v) for v in s["R"])
        poses.append((float(i), p))
    return Figure(name, poses, float(max(4, len(poses))), about, by_hit=True)


def parse_time(s) -> float:
    """'1:09.5' or 69.5 -> seconds."""
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip()
    if ":" in s:
        m, sec = s.split(":", 1)
        return int(m) * 60 + float(sec)
    return float(s)


def song_figures(choreo: dict | None) -> tuple[dict[str, Figure], list[dict]]:
    """A moves file -> ({name: Figure}, sections [{"t0", "t1", "figures": [names]}]). Version 2
    files have "figures" (and "sections"); version 1 files "move_defs" (steps, one per hit)."""
    figs: dict[str, Figure] = {}
    sections: list[dict] = []
    if not choreo:
        return figs, sections
    for name, spec in (choreo.get("figures") or {}).items():
        figs[name] = figure_from_spec(name, spec)
    if not figs:
        for name, spec in (choreo.get("move_defs") or {}).items():
            if spec.get("steps"):
                figs[name] = figure_from_steps(name, spec["steps"], spec.get("about", ""))
    for sec in choreo.get("sections") or []:
        names = [n for n in sec.get("figures") or [] if n in figs]
        if not names:
            continue
        sections.append({"t0": parse_time(sec["from"]), "t1": parse_time(sec["to"]), "figures": names,
                         "about": sec.get("about", "")})
    sections.sort(key=lambda s: s["t0"])
    return figs, sections


STRAIGHT_FIGURES = 0.34   # a moves file's figures cutting straight up or down more than this share (a third) get a note
# what check_moves says that leaves the file usable (a note in the report's move_notes)
NOTE_MARKS = ("cuts the same way twice", "cut straight up or down")


def is_note(msg: str) -> bool:
    """A check_moves message that is only a note: the file is played (a hand turned over, a
    dance that could cut more diagonally)."""
    return any(k in msg for k in NOTE_MARKS)


def check_moves(choreo: dict) -> list[str]:
    """What is wrong in a moves file's figures and sections (empty: nothing); is_note tells the
    notes from the mistakes that make the file unusable."""
    errs = []
    names = set((choreo.get("figures") or {}).keys())
    cuts: dict[str, list[int]] = {}
    for name, spec in (choreo.get("figures") or {}).items():
        try:
            f = figure_from_spec(name, spec)
        except (ValueError, TypeError, KeyError, IndexError) as e:
            errs.append(str(e))
            continue
        cuts[name] = [d for _, p in f.poses for (_, _, d) in p.values()]
        # each hand alternates its swing within the figure (a repeat is a reset: say so). A dot is a
        # swing too, the one the flow needs (the other way from the hand's cut before it), as the
        # game is played and check.py counts the flow: the cut after it swings the other way again
        for c in (0, 1):
            prev, dot_at = None, None                       # (beat, the swing the hand is on); its last dot's beat
            for at, p in f.poses:
                if c not in p:
                    continue
                q = parity(c, p[c][2])
                if q is None:
                    if prev is not None:
                        prev, dot_at = (prev[0], FLIP_PAR[prev[1]]), at
                    continue
                if prev is not None and q == prev[1]:
                    hand = "left" if c == 0 else "right"
                    if dot_at is None:
                        errs.append(f"figure {name}: the {hand} hand cuts the same way twice "
                                    f"(beats {prev[0]:g} and {at:g}); it will be turned over to keep the flow")
                    else:
                        errs.append(f"figure {name}: the {hand} hand cuts the same way twice (its dot at beat "
                                    f"{dot_at:g} is a swing, the other way from its cut at beat {prev[0]:g}, so the cut at "
                                    f"beat {at:g} must swing back); it will be turned over to keep the flow")
                prev, dot_at = (at, q), None
    # a dance's arms travel up and out, down and across, out to the side: the 49 human maps' most
    # danced levels (dance-pop songs mapped as dances) cut straight up or down on a tenth to a third
    # of their blocks (the 49 maps' median on Expert: 58%). Each figure counts for the time the
    # sections dance it (a section's time shared by its figures; all alike when none is named)
    weight = {n: 0.0 for n in cuts}
    for sec in choreo.get("sections") or []:
        try:
            dur = parse_time(sec["to"]) - parse_time(sec["from"])
        except (KeyError, ValueError):
            continue
        named = [n for n in sec.get("figures") or [] if n in cuts]
        for n in named:
            weight[n] += max(dur, 0.0) / len(named)
    if not any(weight.values()):
        weight = {n: 1.0 for n in cuts}
    tot = sum(w for n, w in weight.items() if cuts[n])
    straight = sum(w * sum(1 for d in cuts[n] if d in (0, 1)) / len(cuts[n]) for n, w in weight.items() if cuts[n])
    if sum(len(v) for v in cuts.values()) >= 12 and tot > 0 and straight > STRAIGHT_FIGURES * tot:
        errs.append(f"the figures cut straight up or down {straight / tot:.0%} of the time they are danced: human "
                    f"dance maps keep that to a third or less (an arm thrown up and out is q or e, dropped to "
                    f"one side z or c, swung across l or r; see song-moves.md, Poses)")
    for sec in choreo.get("sections") or []:
        try:
            t0, t1 = parse_time(sec["from"]), parse_time(sec["to"])
            if t1 <= t0:
                errs.append(f"section {sec.get('from')}-{sec.get('to')}: ends before it starts")
        except (KeyError, ValueError):
            errs.append(f"section {sec}: needs \"from\" and \"to\" (m:ss)")
        for n in sec.get("figures") or []:
            if n not in names:
                errs.append(f"section {sec.get('from')}-{sec.get('to')}: no figure named {n}")
    return errs


HOLD = 2        # a one-bar figure is played this many times in a row before the next one
BARS_PER_FIGURE = 8   # a part with fewer figures than its length takes (more bars each) mixes in the song's others


def section_at(t: float, sections: list) -> int | None:
    """The section a bar starting at t belongs to (its index), or None."""
    return next((i for i, s in enumerate(sections) if s["t0"] - 0.25 <= t < s["t1"] - 0.25), None)


def section_key(t: float, sections: list) -> tuple | None:
    """What is danced in the bar starting at t: its section's figures (None: no section)."""
    i = section_at(t, sections)
    return tuple(sections[i]["figures"]) if i is not None else None


def plan_bars(bar_t0: dict[int, float], twins: dict, figs: dict[str, Figure], sections: list, rng) -> dict[int, dict]:
    """Bar -> {"fig": name, "phase": beats into the figure where the bar starts, "inst": which
    play of it}. A part of the song with a section plays that section's figures in turn (in the
    order the moves file lists them), each held for its length (a one-bar figure twice); the rest
    of the song plays the other figures the same way. A bar that plays an earlier bar again takes
    that bar's figure and place in it."""
    out: dict[int, dict] = {}
    if not figs:
        return out
    in_sec = {n for s in sections for n in s["figures"]}
    free = [n for n in figs if n not in in_sec] or list(figs)
    # a part danced with too few figures for its length (one move for a minute: the dancers walk,
    # or little of it was seen) plays the song's other figures in between its own
    pools = []
    for i, sec in enumerate(sections):
        own = list(sec["figures"])
        n_bars = sum(1 for t in bar_t0.values() if section_at(t, sections) == i)
        n_figs = sum(max(1, round(figs[n].length / 4)) for n in set(own))
        others = [n for n in figs if n not in own]
        if others and n_bars > BARS_PER_FIGURE * n_figs:
            mixed = []
            for j in range(max(len(own), len(others))):
                mixed += [own[j % len(own)], others[j % len(others)]]
            own = mixed
        pools.append(own)
    cur = None
    turn: dict = {}
    n_inst = 0
    for k in sorted(bar_t0):
        t = bar_t0[k]
        tw = twins.get(k)
        if tw is not None and tw[0] in out:
            src = out[tw[0]]
            prev = out.get(k - 1)                           # (one play along a copied run of bars)
            run = prev is not None and prev.get("copy_of") == tw[0] - 1 and prev["fig"] == src["fig"] \
                and prev["phase"] + 4 == src["phase"]
            out[k] = {"fig": src["fig"], "phase": src["phase"], "inst": prev["inst"] if run else ("copy", k),
                      "copy_of": tw[0]}
            cur = None
            continue
        sec = section_at(t, sections)
        key = sec if sec is not None else "free"
        pool = pools[sec] if sec is not None else free
        if cur is not None and cur["key"] == key:
            n_bars = max(1, int(round(figs[cur["fig"]].length / 4)))
            if k - cur["k0"] < n_bars:
                out[k] = {"fig": cur["fig"], "phase": 4.0 * (k - cur["k0"]), "inst": cur["inst"]}
                continue
            if cur["left"] > 0:
                n_inst += 1
                cur.update(k0=k, left=cur["left"] - 1, inst=n_inst)
                out[k] = {"fig": cur["fig"], "phase": 0.0, "inst": n_inst}
                continue
        name = pool[turn.get(key, 0) % len(pool)]
        turn[key] = turn.get(key, 0) + 1
        n_inst += 1
        n_bars = max(1, int(round(figs[name].length / 4)))
        cur = {"fig": name, "k0": k, "left": (HOLD - 1) if n_bars == 1 else 0, "inst": n_inst, "key": key}
        out[k] = {"fig": name, "phase": 0.0, "inst": n_inst}
    return out
