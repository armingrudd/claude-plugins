"""Figures: a song's moves as patterns of blocks on the counts of the music, played as they are
written. A figure is a few poses, one per count (a beat, or half a beat); a pose says where each
hand's block is and which way it is cut: where the hand arrives on that count, cut the way the hand
travels into it (see references/song-moves.md).

A pose is written as the grid seen from the player, top row first, four lanes each:

    "...E|....|z..."   the left hand (lower case) low on the left cutting down-left, the right
                       hand (upper case) high on the right cutting up-right: a diagonal stretch

    u up, d down, l left, r right, q up-left, e up-right, z down-left, c down-right, o dot;
    "-" (or "") is a count with no block.

    "....|....|.dD.|v"  a fourth part is what the body does on the count: "<" leans to the left,
                        ">" to the right, "v" goes down (a squat, a crouch): walls make the
                        player do the same there (music_walls.body_walls)

The figures come from the song's music video (its moves file: references/song-moves.md); a
song without one is built with the general moves of its kind of music instead (placement.py).
Every level of a song plays the same figures (easier levels simpler), and a part of the song that
comes back plays its earlier figures again.
"""
from __future__ import annotations

import bisect
import math
import re

import words as LW

GLYPH = "udlrqezco"
DIR_OF = {g: i for i, g in enumerate(GLYPH)}
MIRROR_DIR = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}
FLIP = {0: 1, 1: 0, 2: 3, 3: 2, 4: 6, 6: 4, 5: 7, 7: 5, 8: 8}       # the other swing (down for up)
UPSIDE = {0: 1, 1: 0, 2: 2, 3: 3, 4: 6, 6: 4, 5: 7, 7: 5, 8: 8}     # the same move upside down
FORE = {0: {1, 3, 6, 7}, 1: {1, 2, 6, 7}}                         # forehand swings per hand
FLIP_PAR = {"fore": "back", "back": "fore"}
POSE_RE = re.compile(r"^[udlrqezcoUDLRQEZCO.]{4}\|[udlrqezcoUDLRQEZCO.]{4}\|[udlrqezcoUDLRQEZCO.]{4}(\|[<>v])?$")
BODY_OF = {"<": "left", ">": "right", "v": "down"}       # what the body does on a count (a pose's fourth part)
BODY_GLYPH = {v: k for k, v in BODY_OF.items()}
MIRROR_BODY = {"left": "right", "right": "left", "down": "down"}


def parity(c: int, d: int) -> str | None:
    if d == 8:
        return None
    return "fore" if d in FORE[c] else "back"


def parse_pose(s: str) -> dict[int, tuple[int, int, int]]:
    """'...E|....|z...' -> {0: (x, y, d), 1: (x, y, d)} (hand -> block); '-' -> {}. A fourth part,
    the body's move on the count, is read by parse_body."""
    s = (s or "").strip()
    if s in ("", "-"):
        return {}
    if not POSE_RE.match(s):
        raise ValueError(f"pose {s!r}: three rows of four ('...E|....|z...'), top row first, and after them "
                         f"what the body does, if anything ('|<' leans left, '|>' right, '|v' goes down)")
    out: dict[int, tuple[int, int, int]] = {}
    for r, row in enumerate(s.split("|")[:3]):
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


def parse_body(s: str) -> str | None:
    """What the body does on a pose's count: "left", "right" or "down" (its fourth part: '<', '>',
    'v'), None for nothing. The picture is a mirror, as for the hands: a lean to the left of the
    picture is a lean to the player's left."""
    s = (s or "").strip()
    parts = s.split("|")
    return BODY_OF.get(parts[3]) if len(parts) == 4 and POSE_RE.match(s) else None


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


def pose_str(p: dict, body: str | None = None) -> str:
    if not p and not body:
        return "-"
    rows = [["."] * 4 for _ in range(3)]
    for c, (x, y, d) in p.items():
        g = GLYPH[d]
        rows[2 - y][x] = g if c == 0 else g.upper()
    return "|".join("".join(r) for r in rows) + (f"|{BODY_GLYPH[body]}" if body else "")


def mirrored(p: dict) -> dict:
    """The other hand, on the opposite side."""
    return {1 - c: (3 - x, y, MIRROR_DIR[d]) for c, (x, y, d) in p.items()}


def upside_down(p: dict) -> dict:
    """The same move with every swing the other way (a figure that starts on the other swing):
    each hand arrives at the same spots, coming from the opposite direction."""
    return {c: (x, y, FLIP[d]) for c, (x, y, d) in p.items()}


class Figure:
    """Poses at beat offsets within the figure; `length` beats long (a whole number of bars,
    usually one or two). `body`: {beat offset: "left" | "right" | "down"}, what the body does on
    those counts (the walls that make the player do it: music_walls.body_walls)."""

    def __init__(self, name: str, poses: list[tuple[float, dict]], length: float, about: str = "",
                 by_hit: bool = False, body: dict | None = None):
        self.name, self.poses, self.length, self.about = name, poses, length, about
        self.by_hit = by_hit                                # (an old moves file's steps: one per hit, no counts)
        self.body = dict(body or {})
        self.flags = (False, False)                         # (mirrored, upside down: how variant() made it)
        self.worded = False                                 # (joined for a section danced on its words: song_figures)
        self.words_only = False                             # (named only by sections danced on their words: danced
                                                            # nowhere else, sung or not: song_figures)

    def variant(self, mirror: bool = False, upside: bool = False) -> "Figure":
        out = []
        for at, p in self.poses:
            q = mirrored(p) if mirror else p
            q = upside_down(q) if upside else q
            q = lined_up(q)
            if getattr(p, "crossed", False) and not getattr(q, "crossed", False):
                q = CrossedPose(q)                          # (mirrored or turned over: still crossed wrists)
            out.append((at, q))
        body = {at: MIRROR_BODY[b] for at, b in self.body.items()} if mirror else self.body
        f = Figure(self.name, out, self.length, self.about, self.by_hit, body)
        f.flags = (mirror, upside)
        f.worded = self.worded
        f.words_only = self.words_only
        return f

    def first_parities(self) -> dict[int, str]:
        """The swing each hand comes in on for its first block in the figure: its first cut's, turned
        over for each dot before it (a dot is a swing, the other way from the one before it: a hand
        that touches a dot and then cuts up comes in on the forehand, cutting the dot down). A hand
        with only dots sets none. (Until 1.9.0 the dots were passed over: such a figure was played
        as if it fitted the hand, and the hand turned its cuts over from the cut after the dot.)"""
        out, dots = {}, {}
        for _, p in self.poses:
            for c, (x, y, d) in p.items():
                if c in out:
                    continue
                q = parity(c, d)
                if q is None:
                    dots[c] = dots.get(c, 0) + 1
                else:
                    out[c] = q if dots.get(c, 0) % 2 == 0 else FLIP_PAR[q]
        return out

    def doubles(self) -> float:
        hit = [p for _, p in self.poses if p]
        return sum(1 for p in hit if len(p) == 2) / max(1, len(hit))

    def to_json(self) -> dict:
        return {"about": self.about, "length": self.length,
                "poses": [[at, pose_str(p, self.body.get(at))] for at, p in self.poses]}


def joined(name: str, parts: list[Figure], beats: float) -> Figure:
    """Figures danced one after the other (and again, in turn) for `beats` beats, as one figure:
    the moves a part of the song dances from the words it starts on (song_figures' anchors)."""
    poses, body, at0, i = [], {}, 0.0, 0
    while at0 < beats - 1e-6 and parts:
        f = parts[i % len(parts)]
        for at, p in f.poses:
            if at0 + at < beats - 1e-6:
                poses.append((at0 + at, p))
        for at, b in f.body.items():
            if at0 + at < beats - 1e-6:
                body[at0 + at] = b
        at0 += f.length
        i += 1
    f = Figure(name, poses, float(beats), "; ".join(dict.fromkeys(f.about for f in parts if f.about)), False, body)
    f.worded = True
    return f


def fig_bars(length: float) -> int:
    """How many whole bars a figure `length` beats long is planned for: the bars that cover it (a
    two-beat move one bar, a ten-beat one three). Until 1.9.0 its length was rounded to bars, halves
    to even: a ten-beat figure got two bars and its last two beats were never danced (no moves file
    of the library has one: their figures are 2, 4, 6, 8, 12 and 16 beats long, as before)."""
    return max(1, math.ceil(length / 4 - 1e-9))


def filled_bars(f: Figure) -> Figure:
    """A figure shorter than the bars it is planned for (plan_bars gives each figure whole bars: a
    two-beat move one bar), danced again to its last bar line, as a dancer does a short move twice in
    the bar; as it is when it fills its bars, or is played hit by hit. (Until 1.9.0 the rest of the bar
    danced none of it: the general moves filled it.)"""
    n = 4.0 * fig_bars(f.length)
    if f.by_hit or f.length <= 0 or n <= f.length + 1e-6:
        return f
    poses, body, at0 = [], {}, 0.0
    while at0 < n - 1e-6:
        for at, p in f.poses:
            if at0 + at < n - 1e-6:
                poses.append((at0 + at, p))
        for at, b in f.body.items():
            if at0 + at < n - 1e-6:
                body[at0 + at] = b
        at0 += f.length
    g = Figure(f.name, poses, n, f.about, False, body)
    g.flags, g.worded, g.words_only = f.flags, f.worded, f.words_only
    return g


def figure_from_spec(name: str, spec: dict) -> Figure:
    """A moves file's figure: {"poses": ["...E|....|z...", ...], "count": 1} (one pose per count
    of `count` beats; "-" a count with no block) or {"poses": [[beat, pose], ...]} (poses at their
    beats), with an optional "length" in beats (default: whole bars covering the poses: a pose on a
    count covers its count, a pose at its own beat that moment); or {"steps": [...]}, steps as the
    older moves have them, danced hit by hit (figure_from_steps: mapper_moves.py writes a human
    mapper's phrases so). Raises ValueError saying what is wrong."""
    if not isinstance(spec, dict):
        raise ValueError(f"figure {name}: an object with its \"poses\" (song-moves.md), not {json_kind(spec)}")
    if "steps" in spec and "poses" not in spec:
        return figure_from_steps(name, check_steps(name, spec["steps"]), str(spec.get("about") or ""))
    poses_in = spec.get("poses") or []
    if not isinstance(poses_in, list):
        raise ValueError(f"figure {name}: \"poses\" is a list of poses, not {json_kind(poses_in)}")
    count = as_number(spec.get("count", 1.0), f"figure {name}: count is a number of beats")
    if count <= 0:
        raise ValueError(f"figure {name}: count must be more than 0 beats")
    poses, body, ends = [], {}, []
    for i, item in enumerate(poses_in):
        if isinstance(item, (list, tuple)):
            if len(item) != 2:
                raise ValueError(f"figure {name}: a pose at its own beat is [beat, pose], not {item!r}")
            at, s = as_number(item[0], f"figure {name}: a pose at its own beat is [beat, pose]"), item[1]
            # (until 1.9.1 a whole count was added after it, as after a pose on a count: a pose at
            # beat 3.25-3.75 made the figure two bars long, its second bar danced nothing)
            ends.append(at + 1e-6)
        else:
            at, s = i * count, item
            ends.append(at + count)
        if s is not None and not isinstance(s, str):
            raise ValueError(f"figure {name}: a pose is three rows of four ('...E|....|z...'), not {s!r}")
        poses.append((at, lined_up(parse_pose(s))))
        if parse_body(s):
            body[at] = parse_body(s)
    if not any(p for _, p in poses):
        raise ValueError(f"figure {name}: no blocks")
    end = max(ends)
    length = as_number(spec.get("length") or max(4.0, 4.0 * -(-end // 4)), f"figure {name}: length is a number of beats")
    if any(at < 0 or at >= length for at, _ in poses):
        raise ValueError(f"figure {name}: a pose outside its {length:g} beats")
    poses.sort(key=lambda z: z[0])
    return Figure(name, poses, length, spec.get("about", ""), body=body)


def as_number(v, what: str) -> float:
    """v as a number (a number, or text of one, as before), else ValueError: `what` it should be."""
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what}, not {v!r}") from None


def json_kind(v) -> str:
    """What a moves or look file holds in place of what was asked, as JSON names it."""
    return ("a list" if isinstance(v, list) else "an object" if isinstance(v, dict) else "text" if isinstance(v, str)
            else "true or false" if isinstance(v, bool) else "nothing" if v is None
            else "a number" if isinstance(v, (int, float)) else type(v).__name__)


def check_steps(name: str, steps) -> list:
    """A figure's steps as the older moves files have them (a list of {"L": [lane, row, direction], "R": ...},
    one per hit, lane 0-3, row 0-2, direction 0-7), else ValueError saying what is wrong."""
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"figure {name}: \"steps\" is a list of steps, one per hit")
    for st in steps:
        if not isinstance(st, dict) or not st or not set(st) <= {"L", "R"}:
            raise ValueError(f"figure {name}: a step is {{\"L\": [lane, row, direction], \"R\": ...}} (one hand or both), "
                             f"not {st!r}")
        for v in st.values():
            if not isinstance(v, list) or len(v) != 3 \
                    or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and float(x).is_integer() for x in v) \
                    or not (0 <= v[0] <= 3 and 0 <= v[1] <= 2 and 0 <= v[2] <= 7):
                raise ValueError(f"figure {name}: a hand's step is [lane 0-3, row 0-2, direction 0-7], not {v!r}")
    return steps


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
    """'1:09.5' or 69.5 -> seconds ('-0:05' -> -5); ValueError for seconds of 60 or more after the
    minutes ('0:75'). (Until 1.9.1 '-0:05' read as +5 s, '-1:05' as -55 s and '0:75' as 75 s.)"""
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip()
    if ":" in s:
        m, sec = s.split(":", 1)
        sign = -1.0 if m.strip().startswith("-") else 1.0
        mins, secs = abs(int(m)), float(sec)
        if not 0.0 <= secs < 60.0:
            raise ValueError(f"time {s!r}: the seconds after the minutes are 0 to 59.99")
        return sign * (mins * 60 + secs)
    return float(s)


def bar_lines(choreo: dict | None) -> list[float]:
    """The music's bar lines a moves file gives, in order (song time, s): its "bar_line" (a beat 1 of
    the song's bars) and each of its "bar_changes" (a beat 1 just after the music puts in a shorter or
    longer bar, so the bars count from another beat). Raises ValueError for a time it cannot read."""
    if not choreo:
        return []
    out = []
    if choreo.get("bar_line") is not None:
        out.append(parse_time(choreo["bar_line"]))
    ch = choreo.get("bar_changes")
    if ch is not None and not isinstance(ch, list):
        raise ValueError("bar_changes is a list of times (m:ss.xx)")
    out += [parse_time(x) for x in ch or []]
    if any(t < 0 for t in out):
        raise ValueError("a bar line before the song starts")
    return sorted(out)


WORD = re.compile(LW.WORD_PAT)     # a word in any script, as the word aligner counts them
ANCHOR_SURE = 0.3        # a word the aligner placed at least this surely gives its time; else the line's time tags do
ANCHOR_TRUST = 0.6       # (how sure a word vouching for the line's first word must be: below)
ANCHOR_AGREE_S = 0.5     # a line's first word only this close to the line's time (the lines start where the voice
                         # sings them: align.on_voice)
# ... or where the word after it, sure to ANCHOR_TRUST, follows it within ANCHOR_NEXT_S, the first word placed at
# least ANCHOR_VOUCHED surely: a first word sung over a beat the aligner is unsure of (a chorus's dance started a
# beat or three early on its line's time, the word placed where it is sung at 0.17-0.36, the next one sure)
ANCHOR_NEXT_S = 0.6
ANCHOR_VOUCHED = 0.15


def _norm(text: str) -> str:
    return str(text).replace("\u2019", "'").replace("\u2018", "'")


def phrase_words(phrase: str) -> list[str]:
    return [w.lower() for w in WORD.findall(_norm(phrase))]


def word_anchors(phrase: str, lyrics: list | None, words: list | None = None) -> list[tuple[float, bool]]:
    """Where the lyrics sing `phrase` (its words in a row inside one line, in any case and with any
    punctuation): for each place, (the time its first word is sung, whether the word aligner placed
    it). The aligner's time (words: align.word_times) where it is sure of the word; a line's first word
    only within ANCHOR_AGREE_S of the line's time (the lines start where the voice sings them, by
    align.on_voice: a first word further off, however sure, is one on_voice took for a slip, as a word
    the aligner stretched back to the end of the line before), or where a sure word follows it closely
    (ANCHOR_NEXT_S, ANCHOR_VOUCHED). Else a word after the line's
    first where the aligner put it when it is sure of a word of the line after it (in the line's order
    between them); else the line's own time: its words spread evenly over the line, as far as the
    aligner's last word of it (a line that runs on to a time tag 10 s on, before a long instrumental,
    had a word sung 3.6 s in placed 7.5 s in)."""
    want = phrase_words(phrase)
    if not want or not lyrics:
        return []
    at = {(w["line"], w["k"]): w for w in words or []}
    by_line: dict[int, list] = {}
    for w in words or []:
        by_line.setdefault(w["line"], []).append(w)
    out = []
    for i, line in enumerate(lyrics):
        t0, text, t1 = line[0], line[1], line[2] if len(line) > 2 else None
        toks = list(WORD.finditer(_norm(text)))
        low = [m.group(0).lower() for m in toks]
        starts = [m.start() for m in WORD.finditer(text)]    # (the aligner reads the line as written)
        for j in range(len(low) - len(want) + 1):
            if low[j:j + len(want)] != want:
                continue
            k = next((n for n, st in enumerate(starts) if st == toks[j].start()), None)
            w = at.get((i, k)) if k is not None else None
            sc = float(w.get("score", 0.0)) if w is not None else 0.0
            nx = at.get((i, k + 1)) if w is not None else None
            vouched = (nx is not None and sc >= ANCHOR_VOUCHED and float(nx.get("score", 0.0)) >= ANCHOR_TRUST
                       and 0.0 < float(nx["t"]) - float(w["t"]) <= ANCHOR_NEXT_S)
            # (a line's first word the aligner is only fairly sure of, far from where the line starts, is
            # the aligner gone wrong, a backing voice over it: until 1.9.0 a chorus's dance started 2-3
            # beats late on one 1.1 s after its line, sure to 0.37; unless the next word, sure, follows it)
            # (and a first word sure to ANCHOR_TRUST but over ANCHOR_AGREE_S from where on_voice started its
            # line, the lines near it agreeing elsewhere: until 1.9.0 a dance on its words started 0.8 s early
            # on a word sure to 0.89 that the aligner had stretched back to the line before's last word)
            if vouched or (sc >= ANCHOR_SURE and (j > 0 or abs(float(w["t"]) - float(t0)) <= ANCHOR_AGREE_S)):
                out.append((float(w["t"]), True))
                continue
            lw = by_line.get(i, [])
            end = float(t1 if t1 is not None else t0)
            if w is not None and j > 0 and any(int(x["k"]) > k and float(x.get("score", 0.0)) >= ANCHOR_SURE
                                               for x in lw):
                out.append((min(max(float(w["t"]), float(t0)), end), False))
            else:
                if lw:
                    end = min(end, max(float(x.get("end", x["t"])) for x in lw))
                span = max(0.0, end - float(t0))
                out.append((float(t0) + span * j / max(1, len(low)), False))
    return out


def song_figures(choreo: dict | None, lyrics: list | None = None,
                 words: list | None = None) -> tuple[dict[str, Figure], list[dict]]:
    """A moves file -> ({name: Figure}, sections). Version 2 and 3 files have "figures" (and
    "sections"); version 1 files "move_defs" (steps, one per hit). A section is placed by its time
    ({"t0", "t1", "figures": [names]}) or by the words it is danced on: one entry for each place
    the lyrics sing them ({"anchor": the time the first word is sung, "beats": how long it is
    danced from there, "offset": beats to move its start by, "sid": the section's index, "fig": the
    figure joined from its figures for that long, added to the figures; no entry when the song has no
    lyrics or never sings them: see word_anchors)."""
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
    for sid, sec in enumerate(choreo.get("sections") or []):
        if not isinstance(sec, dict):                       # (check_moves says what is wrong with it)
            continue
        names = [n for n in sec.get("figures") or [] if n in figs]
        if not names:
            continue
        if sec.get("words"):
            length = 4.0 * float(sec["bars"]) if sec.get("bars") else sum(figs[n].length for n in names)
            places = word_anchors(str(sec["words"]), lyrics, words)
            skip = except_times(sec)                        # (places the video does not dance it: left out)
            places = [(t, sure) for t, sure in places if not any(abs(t - x) <= EXCEPT_S for x in skip)]
            key = "+".join(names) + f"@{sid}"
            if places and key not in figs:
                # (a bar longer: where the words' dance ends mid-bar, it dances on to the bar line)
                figs[key] = joined(key, [figs[n] for n in names], length + 4.0)
            for t, sure in places:
                sections.append({"anchor": t, "sure": sure, "t0": t, "t1": t, "figures": names, "beats": length,
                                 "offset": float(sec.get("offset") or 0.0), "sid": sid, "words": str(sec["words"]),
                                 "fig": key, "about": sec.get("about", "")})
            continue
        sections.append({"t0": parse_time(sec["from"]), "t1": parse_time(sec["to"]), "figures": names,
                         "about": sec.get("about", ""), "repeat": section_repeat(sec)})
    sections.sort(key=lambda s: s["t0"])
    # a figure only sections danced on their words name is danced on those words only: where the lyrics never
    # sing them (or the song has none) it is danced nowhere, not mixed into the rest of the song
    timed = {n for s in sections if "anchor" not in s for n in s["figures"]}
    for sec in choreo.get("sections") or []:
        if isinstance(sec, dict) and sec.get("words"):
            for n in sec.get("figures") or []:
                if n in figs and n not in timed:
                    figs[n].words_only = True
    # a figure shorter than its bars is danced again to the bar line where a part placed by its time dances
    # it (filled_bars); on its words it was joined as written above, and is danced on in turn there (joined)
    for n in list(figs):
        if not figs[n].worded:
            figs[n] = filled_bars(figs[n])
    return figs, sections


STRAIGHT_FIGURES = 0.34   # a moves file's figures cutting straight up or down more than this share (a third) get a note
WORDS_SECTION_S = 16.0    # (a section danced on its words counts this long for the straight-cut share: a few places)
# what check_moves says that leaves the file usable (a note in the report's move_notes)
NOTE_MARKS = ("cuts the same way twice", "cut straight up or down", "gets no wall", "names no sections",
              "is not a key of")
# the keys a moves file knows (song-moves.md: "observed" was the older files' list of what the video shows,
# "moves" and "moves_from_map" mapper_moves.py's); any other is left out, with a note (unknown_keys)
MOVES_KEYS = ("version", "song", "source", "observed", "no_dance", "bar_line", "bar_changes", "figures", "sections",
              "move_defs", "moves", "moves_from_map")
FIGURE_KEYS = ("poses", "count", "length", "about")
STEPS_KEYS = ("steps", "about")                        # (a figure danced hit by hit: figure_from_spec)
TIME_KEYS = ("from", "to", "figures", "repeat", "about")
WORDS_KEYS = ("words", "figures", "bars", "offset", "except", "about")


def unknown_keys(choreo: dict) -> list[str]:
    """A note for each key of a moves file, a figure or a section that the tool does not know (a misspelt
    one, or one of the other kind of section's), naming the keys it knows: such a key is left out."""
    out = []

    def say(where, key, what, known):
        out.append(f"{where + ': ' if where else ''}{key!r} is not a key of {what} ({', '.join(known)}): it is left out")
    for k in choreo:
        if k not in MOVES_KEYS:
            say("", k, "a moves file", MOVES_KEYS)
    for name, spec in (choreo.get("figures") or {}).items():
        if isinstance(spec, dict):
            known = STEPS_KEYS if "steps" in spec and "poses" not in spec else FIGURE_KEYS
            for k in spec:
                if k not in known:
                    say(f"figure {name}", k, "a figure", known)
    for sec in choreo.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        if "words" in sec:                                  # (from and to there: a mistake of their own)
            for k in sec:
                if k not in WORDS_KEYS and k not in ("from", "to"):
                    say(f"section on the words {sec.get('words')!r}", k, "a section danced on its words", WORDS_KEYS)
        else:
            for k in sec:
                if k not in TIME_KEYS:
                    say(f"section {sec.get('from')}-{sec.get('to')}", k, "a section placed by its time", TIME_KEYS)
    return out


def is_note(msg: str) -> bool:
    """A check_moves message that is only a note: the file is played (a hand turned over, a
    dance that could cut more diagonally)."""
    return any(k in msg for k in NOTE_MARKS)


def last_swing(f: Figure, c: int) -> tuple[str | None, float | None]:
    """The swing hand c is on after figure f (its last cut's, a dot after it the other way: a dot is
    a swing) and its last cut's beat; (None, None) when the hand cuts nothing in it."""
    s, last = None, None
    for at, p in f.poses:
        if c not in p:
            continue
        q = parity(c, p[c][2])
        if q is None:
            s = FLIP_PAR[s] if s is not None else None
        else:
            s, last = q, at
    return s, last


def seam(a: Figure, b: Figure, c: int) -> tuple[float, float] | None:
    """Where hand c cuts the same way twice when figure b is danced right after figure a (a figure
    after itself: played again): (a's beat of its last cut, b's beat of its first), or None. Dots
    are swings (the other way from the hand's cut before them); a hand with no cut in either is
    left out. The generator turns such a cut over, and the rest of that play of b with it."""
    sb = [(at, parity(c, p[c][2])) for at, p in b.poses if c in p]
    s, last = last_swing(a, c)
    if s is None or not any(q for _, q in sb):
        return None
    for at, q in sb:
        if q is None:
            s = FLIP_PAR[s]
            continue
        return (last, at) if q == s else None
    return None


LONGEST_BAR_S = 4.0       # (s) a bar at 60 BPM, slower than the build takes a song's beat at (audio.BPM_RANGE): a part
                          # holding more such bars than BARS_PER_FIGURE a bar of its own figures mixes in the others
                          # at any tempo, and a stretch this long between two parts surely holds a bar of its own


def figure_lengths(choreo: dict) -> dict[str, float]:
    """The length (beats) of each figure of a moves file that can be read (check_moves says what is
    wrong with the others)."""
    out = {}
    figs = choreo.get("figures")
    for n, spec in (figs.items() if isinstance(figs, dict) else []):
        try:
            out[n] = figure_from_spec(n, spec).length
        except (ValueError, TypeError, KeyError, IndexError):
            pass
    return out


def mixed_pool(own: list, others: list) -> list:
    """A part's own figures with the song's others danced in between, in turn (plan_bars)."""
    out = []
    for j in range(max(len(own), len(others))):
        out += [own[j % len(own)], others[j % len(others)]]
    return out


def free_stretch(secs: list) -> bool:
    """Whether the sections placed by their time surely leave a part of the song between them to the
    parts no section names: a stretch of LONGEST_BAR_S or more between two of them (the song before the
    first and after the last may be silence or past its end: they wait for the song)."""
    spans = []
    for sec in secs:
        try:
            spans.append((parse_time(sec["from"]), parse_time(sec["to"])))
        except (KeyError, TypeError, ValueError):
            continue
    spans.sort()
    return any(b[0] - max(a[1] for a in spans[:i + 1]) >= LONGEST_BAR_S for i, b in enumerate(spans[1:]))


def dance_pools(choreo: dict) -> list[tuple[list, int, bool]]:
    """The figures each part of the song dances in turn, as plan_bars dances them, as (figures in turn,
    how many times in a row a one-bar figure is danced, whether the turn comes round again): a section
    placed by its time its own (its "repeat"), with the song's other figures in between where it surely
    holds enough bars for that (more than BARS_PER_FIGURE a bar of its own figures even at the slowest
    tempo, LONGEST_BAR_S: its bars wait for the song's tempo); a section on its words its figures once in
    turn (song_figures); the parts no section names the figures none names (HOLD), else, where the time
    sections surely leave such a part between them (free_stretch), those they name, or those not only
    danced on their words."""
    lengths = figure_lengths(choreo)
    secs = [s for s in choreo.get("sections") or [] if isinstance(s, dict)] if isinstance(choreo.get("sections"), list) else []

    def names_of(sec):
        names = sec.get("figures")
        return [n for n in names if isinstance(n, str) and n in lengths] if isinstance(names, list) else []
    timed = {n for s in secs if "words" not in s for n in names_of(s)}
    worded = {n for s in secs if "words" in s for n in names_of(s)} - timed
    out = []
    for sec in secs:
        own = names_of(sec)
        if not own:
            continue
        if "words" in sec:
            out.append((own, 1, False))
            continue
        others = [n for n in lengths if n not in own and n not in worded]
        try:
            dur = parse_time(sec["to"]) - parse_time(sec["from"])
        except (KeyError, TypeError, ValueError):
            dur = 0.0
        if others and math.floor(dur / LONGEST_BAR_S) > BARS_PER_FIGURE * sum(fig_bars(lengths[n]) for n in set(own)):
            own = mixed_pool(own, others)
        out.append((own, section_repeat(sec), True))
    free = [n for n in lengths if n not in timed | worded]
    if not free and free_stretch([s for s in secs if "words" not in s]):
        free = [n for n in lengths if n in timed] or [n for n in lengths if n not in worded]
    if free:
        out.append((free, HOLD, True))
    return out


def danced_twice(choreo: dict, name: str, length: float) -> bool:
    """Whether figure `name` (`length` beats) is danced twice in a row somewhere (plan_bars, dance_pools):
    a part placed by its time holds each figure for its length, a one-bar figure twice (its "repeat"),
    and dances one it dances alone again and again (a long part mixes in the song's other figures: then
    not); a part danced on its words dances its figures in turn for its bars and on to the bar line after
    them (song_figures: a bar longer), so one it names alone comes round to its start again; the parts no
    section names dance their figures in turn, each one-bar figure twice. (Until 1.9.1 the mixing of a
    long part and the parts no section names, where those dance the named figures, were left out.)"""
    for pool, hold, wraps in dance_pools(choreo):
        if name not in pool:
            continue
        if set(pool) == {name} or (wraps and length <= 4.0 + 1e-6 and hold > 1):
            return True
    return False


def check_moves(choreo: dict) -> list[str]:
    """What is wrong in a moves file's figures and sections (empty: nothing); is_note tells the
    notes from the mistakes that make the file unusable. A key the file does not know (misspelt, or
    one of another kind of section) is a note: it is left out. (Until 1.9.1 such keys were left out
    without a word, and a file, figure or section of the wrong shape stopped the build with a Python
    error instead of this list.)"""
    if not isinstance(choreo, dict):
        return [f"a moves file is an object with \"figures\" and \"sections\" (song-moves.md), not {json_kind(choreo)}"]
    for key, want in (("figures", dict), ("sections", list)):
        if choreo.get(key) is not None and not isinstance(choreo[key], want):
            return [f"\"{key}\" is {'an object of named figures' if want is dict else 'a list of sections'} "
                    f"(song-moves.md), not {json_kind(choreo[key])}"]
    errs = unknown_keys(choreo)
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
        # ... and from its last pose into its first, since a figure is danced several times in a row
        # (a one-bar figure always twice): the generator dances the second play mirrored (as dancers
        # do a move right, then left) or as written, whichever the hands arrive set up for; when
        # neither is, upside down (every cut turned over: arms thrown up come down) where that fits
        # the hands, else as written with the hand that does not fit turned over (its first cut)
        due = {c: FLIP_PAR[last_swing(f, c)[0]] for c in (0, 1) if last_swing(f, c)[0] is not None}

        def fit(v):                                         # (hands that fit, hands to fit)
            fp = {c: q for c, q in v.first_parities().items() if c in due}
            return sum(1 for c, q in fp.items() if q == due[c]), len(fp)
        res = [fit(f.variant(mi)) for mi in (False, True)]
        if danced_twice(choreo, name, f.length) and not any(k == n for k, n in res):
            upside = any(k == 0 for k, _ in res)            # (turned upside down, that play fits every hand)
            for c in (0, 1):
                w = seam(f, f, c)
                if w is not None:
                    how = ("it is played upside down, as neither the figure nor its mirror fits the swing the hands "
                           "are on" if upside else
                           "this hand comes in on the other swing: the figure is played as it fits the other hand, "
                           "with this hand's first cut turned over (the same spot, cut the other way)")
                    errs.append(f"figure {name}: the {'left' if c == 0 else 'right'} hand cuts the same way twice "
                                f"from its last cut (beat {w[0]:g}) into its first (beat {w[1]:g}): danced again "
                                f"(twice in a row), {how} (end it on the other swing, or start it on one)")
    # ... and from one figure into the next a part dances in turn (its figures in order, and round again
    # in a part placed by its time): where neither the next figure nor its mirror starts any hand it cuts
    # with on the swing the one before leaves it on, it is played upside down (arms thrown up come down).
    # (Where one hand fits, as at a sway's hands on different swings, the pose is played with that hand.)
    # A figure for one hand counts too, and a figure the part dances right after itself (["a", "b", "a"]
    # round again), where the note above on figures danced twice in a row does not already say it.
    built = {}
    for name, spec in (choreo.get("figures") or {}).items():
        try:
            built[name] = figure_from_spec(name, spec)
        except (ValueError, TypeError, KeyError, IndexError):
            pass
    # (each part as plan_bars dances it: a long part with the song's other figures in between, and the parts
    # no section names too: dance_pools. Until 1.9.1 only each section's own figures were joined)
    joins = []
    for pool, _, wraps in dance_pools(choreo):
        order = [n for n in pool if n in built]
        pairs = list(zip(order, order[1:])) + ([(order[-1], order[0])] if len(order) > 1 and wraps else [])
        for a_, b_ in pairs:
            if (a_, b_) not in joins and (a_ != b_ or not danced_twice(choreo, a_, built[a_].length)):
                joins.append((a_, b_))
    flipped = []
    for a_, b_ in joins:
        fa, fb = built[a_], built[b_]
        due = {c: FLIP_PAR[last_swing(fa, c)[0]] for c in (0, 1) if last_swing(fa, c)[0] is not None}
        fits = []
        for mi in (False, True):
            first = fb.variant(mi).first_parities()
            fp = {c: q for c, q in first.items() if c in due}
            fits.append(sum(1 for c, q in fp.items() if q == due[c]) if fp and len(fp) == len(first) else None)
        if fits == [0, 0]:
            flipped.append(f"{a_} then {b_}")
    if flipped:
        errs.append(f"{len(flipped)} of the {len(joins)} joins of figures a part dances in turn have every hand the "
                    f"next figure cuts with come in on the swing it starts on, as written and mirrored ({', '.join(flipped[:4])}"
                    f"{', ...' if len(flipped) > 4 else ''}): each hand cuts the same way twice there, so that "
                    "figure is played upside down (arms thrown up come down); start each figure with both hands on "
                    "the forehand and end it on the backhand, and they join in any order (song-moves.md)")
    # a dance's arms travel up and out, down and across, out to the side: the 49 human maps' most
    # danced levels (dance-pop songs mapped as dances) cut straight up or down on a tenth to a third
    # of their blocks (the 49 maps' median on Expert: 58%). Each figure counts for the time the
    # sections dance it (a section's time shared by its figures; all alike when none is named)
    weight = {n: 0.0 for n in cuts}
    for sec in choreo.get("sections") or []:
        if not isinstance(sec, dict) or not isinstance(sec.get("figures"), list):     # (said below)
            continue
        try:
            dur = WORDS_SECTION_S if sec.get("words") else parse_time(sec["to"]) - parse_time(sec["from"])
        except (KeyError, ValueError):
            continue
        named = [n for n in sec["figures"] if isinstance(n, str) and n in cuts]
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
        if not isinstance(sec, dict):
            errs.append(f"section {sec!r}: an object with \"figures\" and either \"from\"/\"to\" or \"words\"")
            continue
        if "words" in sec:
            where = f"section on the words {sec.get('words')!r}"
            if "from" in sec or "to" in sec:
                errs.append(f"{where}: placed by its time (from, to) or by its words, not both")
            if not phrase_words(str(sec.get("words") or "")):
                errs.append(f"{where}: needs the words it is danced on (as the lyrics write them)")
            try:
                if sec.get("bars") is not None and float(sec["bars"]) <= 0:
                    errs.append(f"{where}: bars must be more than 0")
                float(sec.get("offset") or 0.0)
            except (TypeError, ValueError):
                errs.append(f"{where}: bars and offset are numbers (bars danced; beats to move its start by)")
            if sec.get("except") is not None:
                ex = sec["except"] if isinstance(sec["except"], list) else [sec["except"]]
                bad_ex = [v for v in ex if not isinstance(v, str) or len(except_times({"except": [v]})) != 1]
                if bad_ex or not isinstance(sec["except"], list):
                    errs.append(f"{where}: except is a list of song times (m:ss.xx) of places its words are sung "
                                f"but not danced: {bad_ex or sec['except']!r}")
        else:
            where = f"section {sec.get('from')}-{sec.get('to')}"
            try:
                t0, t1 = parse_time(sec["from"]), parse_time(sec["to"])
                if t1 <= t0:
                    errs.append(f"{where}: ends before it starts")
            except KeyError:
                errs.append(f"section {sec}: needs \"from\" and \"to\" (m:ss), or the \"words\" it is danced on")
            except ValueError as e:
                errs.append(f"{where}: from and to are song times (m:ss.xx): {e}")
            if sec.get("repeat") is not None:
                try:
                    if not 1 <= int(sec["repeat"]) <= REPEAT_MAX or int(sec["repeat"]) != float(sec["repeat"]):
                        raise ValueError
                except (TypeError, ValueError):
                    errs.append(f"{where}: repeat is a whole number from 1 to {REPEAT_MAX} (how many times in a row "
                                f"each one-bar figure is danced; {HOLD} when not given)")
        if not sec.get("figures"):
            errs.append(f"{where}: names no figures")
        elif not isinstance(sec["figures"], list):
            errs.append(f"{where}: figures is a list of the figures' names, not {json_kind(sec['figures'])}")
            continue
        for n in sec.get("figures") or []:
            if not isinstance(n, str) or n not in names:
                errs.append(f"{where}: no figure named {n}")
    # a lean or a crouch the blocks of its own pose stand in the way of (the wall would be on them)
    for name, spec in (choreo.get("figures") or {}).items():
        try:
            f = figure_from_spec(name, spec)
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        for at, p in f.poses:
            b = f.body.get(at)
            bad = (b == "left" and any(x >= 2 for x, _, _ in p.values())
                   or b == "right" and any(x <= 1 for x, _, _ in p.values())
                   or b == "down" and any(y >= 1 for _, y, _ in p.values()))
            if bad:
                side = {"left": "a block in the right lanes, where the wall to lean left from goes",
                        "right": "a block in the left lanes, where the wall to lean right from goes",
                        "down": "a block above the bottom row, under the wall to crouch under"}[b]
                errs.append(f"figure {name}: the body goes {b} at beat {at:g} with {side}: that move gets no wall")
    if choreo.get("bar_line") is not None or choreo.get("bar_changes") is not None:
        try:
            bar_lines(choreo)
            if choreo.get("bar_changes") and choreo.get("bar_line") is None:
                errs.append("bar_changes need a bar_line (a beat 1 of the song's bars, m:ss.xx): song-moves.md, The file")
        except (TypeError, ValueError) as e:
            errs.append(f"bar_line and bar_changes are song times (m:ss.xx) of a beat 1 of the music's bars: {e}")
    if names and not choreo.get("sections"):
        errs.append("the moves file names no sections: its figures are danced in turn all through the song, not "
                    "where the video dances them (add sections, by time or by the words each move is danced on: "
                    "song-moves.md, Sections)")
    return errs


def worded_twins(fig_bars: dict) -> dict[int, tuple]:
    """Each later place of a dance on its words, bar by bar: the first place's bar danced on the same words
    at the same place in the dance (bar -> (that bar, 1.0, the beat of the bar the dance starts on: 0 but
    in the bar its words start in), as choreo.song_twins gives a part played again). The build plays those
    bars again, their rhythm and their blocks the same way, so the dance looks alike each time its words
    are sung (where the music has its sounds there; the beats before the words, which set the hands up,
    are each place's own). A place whose words start on another beat of the bar has none."""
    first: dict = {}
    out: dict[int, tuple] = {}
    for k in sorted(fig_bars):
        fb = fig_bars[k]
        if fb.get("anchor") is None:
            continue
        key = (fb["anchor"], round(float(fb["phase"]), 3))
        if key in first:
            out[k] = (first[key], 1.0, max(0.0, -float(fb["phase"])))
        else:
            first[key] = k
    return out


def same_dance(fig_bars: dict, k: int, src: int) -> bool:
    """Whether bar k may play bar src again (a part of the song that comes back): neither is danced
    on words, or both on the same words at the same place in them, or k was planned as src's copy."""
    a, b = fig_bars.get(k) or {}, fig_bars.get(src) or {}
    if a.get("copy_of") == src:
        return True
    if a.get("anchor") is None and b.get("anchor") is None:
        return True
    return a.get("anchor") == b.get("anchor") and abs(a.get("phase", 0.0) - b.get("phase", 0.0)) < 1e-6


def body_moves(fig_bars: dict, figs: dict, beats, bar: int, mirrored=None, stop: float | None = None) -> list:
    """[(s, "left" | "right" | "down", key)]: what the body does on the danced counts of the planned bars
    (the figure's body marks, swapped where its play is mirrored: mirrored(bar's plan) -> bool),
    up to `stop` (the music's end); key: the figure and its count (the same move, the same key). The
    walls that make the player do it: music_walls.body_walls."""
    bts = [float(x) for x in beats] if beats is not None else []
    out = set()
    for k, fb in fig_bars.items():
        f = figs.get(fb["fig"])
        if f is None or f.by_hit or not f.body:
            continue
        flip = bool(mirrored(fb)) if mirrored is not None else False
        for at, b in f.body.items():
            if not fb["phase"] <= at < fb["phase"] + 4:
                continue
            pos = bar + 4 * k + at - fb["phase"]
            i = int(math.floor(pos))
            if i < 0 or i + 1 >= len(bts):
                continue
            t = bts[i] + (pos - i) * (bts[i + 1] - bts[i])
            if stop is None or t <= stop:
                out.add((round(t, 4), MIRROR_BODY[b] if flip else b, f"{fb['fig']}:{at:g}"))
    return sorted(out)


EXCEPT_S = 1.5  # (s) a place a words section's "except" names: its words sung this close to the time given
HOLD = 2        # a one-bar figure is played this many times in a row before the next one (a section's "repeat")
REPEAT_MAX = 4  # ("repeat" up to this)


def except_times(sec: dict) -> list[float]:
    """The song times (s) a section danced on its words leaves out ("except": ["m:ss", ...], places
    where the video does not dance it); a time that cannot be read is left to check_moves."""
    out = []
    vals = sec.get("except")
    for v in vals if isinstance(vals, list) else []:
        try:
            out.append(parse_time(v))
        except (TypeError, ValueError):
            pass
    return out


def section_repeat(sec: dict) -> int:
    """How many times in a row a section placed by its time dances each of its one-bar figures: its
    "repeat" (1 to REPEAT_MAX: 1 dances them once each, in turn, as a video that does one move a bar),
    else HOLD."""
    try:
        r = int(sec.get("repeat") or HOLD)
    except (TypeError, ValueError):
        return HOLD
    return min(max(r, 1), REPEAT_MAX)
BARS_PER_FIGURE = 8   # a part with fewer figures than its length takes (more bars each) mixes in the song's others


def section_at(t: float, sections: list) -> int | None:
    """The section placed by its time that a bar starting at t belongs to (its index), or None (the
    sections danced on their words are placed by plan_bars)."""
    return next((i for i, s in enumerate(sections) if "anchor" not in s and s["t0"] - 0.25 <= t < s["t1"] - 0.25),
                None)


def section_key(t: float, sections: list) -> tuple | None:
    """What is danced in the bar starting at t: its section's figures (None: no section)."""
    i = section_at(t, sections)
    return tuple(sections[i]["figures"]) if i is not None else None


def plan_bars(bar_t0: dict[int, float], twins: dict, figs: dict[str, Figure], sections: list, rng,
              beats=None, bar: int = 0) -> dict[int, dict]:
    """Bar -> {"fig": name, "phase": beats into the figure where the bar starts, "inst": which
    play of it}. A section danced on its words (song_figures' anchors; `beats`, the beat times, and
    `bar`, the beat a bar starts on, place them) dances its figures from the beat the words are sung
    on, one after the other, for its length and on to the next bar line (the figure song_figures
    joined from them; phase below 0 in a bar where they start after its first beat; "end": the
    figure's beat where its last planned bar ends); each place the words are sung plays it
    the way the first did ("variant_of": that play). A part of the song with a section placed by its
    time plays that section's figures in turn (in the order the moves file lists them), each held
    for its length (a one-bar figure twice); the rest of the song plays the figures no section
    names the same way (the figures only danced on words stay with their words). A bar that plays
    an earlier bar again takes that bar's figure and place in it, unless its part's section names
    other figures (the video danced that part otherwise: it dances those); a copied play of the
    section's next figure is its turn. One that plays an earlier bar of its own part again (music
    repeating inside the part) dances the section's figures on in turn, as listed, so every figure
    listed for the part is danced, and is that bar's copy ("copy_of") where it dances the same figure
    at the same place in it."""
    out: dict[int, dict] = {}
    if not figs:
        return out
    base = [n for n in figs if not figs[n].worded]
    timed_named = {n for s in sections if "anchor" not in s for n in s["figures"]}
    worded = ({n for s in sections if "anchor" in s for n in s["figures"]}
              | {n for n in base if figs[n].words_only}) - timed_named
    in_sec = timed_named | worded
    free = ([n for n in base if n not in in_sec] or [n for n in base if n in timed_named]
            or [n for n in base if n not in worded])        # (none: those bars dance no figure of the file)
    n_inst = 0
    # the moves danced on their words first: from the beat the first word is sung on (the nearest)
    anchored = sorted((s for s in sections if "anchor" in s and s.get("fig") in figs), key=lambda s: s["anchor"])
    bts = [float(x) for x in beats] if beats is not None else []
    if anchored and len(bts) > 8:
        first: dict[int, int] = {}
        for sec in anchored:
            i = bisect.bisect_left(bts, sec["anchor"])
            i = min((j for j in (i - 1, i) if 0 <= j < len(bts)), key=lambda j: abs(bts[j] - sec["anchor"]))
            sb = i + sec.get("offset", 0.0)
            length = float(sec["beats"])
            key = sec["fig"]
            n_inst += 1
            first.setdefault(sec["sid"], n_inst)
            k0, k1 = math.floor((sb - bar) / 4 + 1e-9), math.ceil((sb + length - bar) / 4 - 1e-9)
            for k in range(k0, k1):
                if k in bar_t0:                             # (a later place's bars are its own: it starts on its words)
                    out[k] = {"fig": key, "phase": (bar + 4 * k) - sb, "inst": n_inst, "anchor": sec["sid"],
                              "variant_of": first[sec["sid"]], "end": (bar + 4 * k1) - sb}
    # a part danced with too few figures for its length (one move for a minute: the dancers walk,
    # or little of it was seen) plays the song's other figures in between its own
    pools = []
    for i, sec in enumerate(sections):
        own = list(sec["figures"])
        n_bars = sum(1 for t in bar_t0.values() if section_at(t, sections) == i)
        n_figs = sum(fig_bars(figs[n].length) for n in set(own))
        others = [n for n in base if n not in own and n not in worded]
        if others and n_bars > BARS_PER_FIGURE * n_figs:
            own = mixed_pool(own, others)
        pools.append(own)
    cur = None
    turn: dict = {}
    for k in sorted(bar_t0):
        if k in out:                                        # (danced on its words)
            cur = None
            continue
        t = bar_t0[k]
        sec = section_at(t, sections)
        tw = twins.get(k)
        own_part = tw is not None and sec is not None and tw[0] in bar_t0 and section_at(bar_t0[tw[0]], sections) == sec
        # (a part placed by its time whose section names other figures dances those: the video danced it
        # otherwise; a part with no section plays the earlier part's figure again; a bar playing an earlier
        # bar of its own part again dances the section's figures on in turn: marked a copy below)
        if tw is not None and not own_part and tw[0] in out and out[tw[0]].get("anchor") is None \
                and (sec is None or out[tw[0]]["fig"] in sections[sec]["figures"]):
            # (a bar whose music plays a bar danced on its words again, where the words are not sung,
            # is planned as its own part: the words' dance stays with the words)
            src = out[tw[0]]
            prev = out.get(k - 1)                           # (one play along a copied run of bars)
            run = prev is not None and prev.get("copy_of") == tw[0] - 1 and prev["fig"] == src["fig"] \
                and prev["phase"] + 4 == src["phase"]
            out[k] = {"fig": src["fig"], "phase": src["phase"], "inst": prev["inst"] if run else ("copy", k),
                      "copy_of": tw[0]}
            if sec is not None and src["phase"] == 0.0 and pools[sec] \
                    and pools[sec][turn.get(sec, 0) % len(pools[sec])] == src["fig"]:
                turn[sec] = turn.get(sec, 0) + 1            # (the section's next figure, danced as the copy: its turn)
            cur = None
            continue
        key = sec if sec is not None else "free"
        pool = pools[sec] if sec is not None else free
        if not pool:
            cur = None
            continue
        if cur is not None and cur["key"] == key:
            n_bars = fig_bars(figs[cur["fig"]].length)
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
        n_bars = fig_bars(figs[name].length)
        hold = sections[sec].get("repeat", HOLD) if sec is not None else HOLD
        cur = {"fig": name, "k0": k, "left": (hold - 1) if n_bars == 1 else 0, "inst": n_inst, "key": key}
        out[k] = {"fig": name, "phase": 0.0, "inst": n_inst}
    # a bar playing an earlier bar of its own part again that dances the same figure at the same place in it
    # is that bar's copy (its blocks are played again: choreo.replay_bars; its play starts as that one's did)
    for k in sorted(out):
        fb, tw = out[k], twins.get(k)
        if tw is None or tw[0] not in out or fb.get("anchor") is not None or fb.get("copy_of") is not None:
            continue
        src, sec = out[tw[0]], section_at(bar_t0[k], sections)
        if sec is not None and tw[0] in bar_t0 and section_at(bar_t0[tw[0]], sections) == sec \
                and src.get("anchor") is None and src["fig"] == fb["fig"] and abs(src["phase"] - fb["phase"]) < 1e-6:
            fb["copy_of"] = tw[0]
    return out
