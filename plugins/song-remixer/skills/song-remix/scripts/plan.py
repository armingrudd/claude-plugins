"""Draft the remix's arrangement (arrangement.json) from the analysis: a complete, playable remix that
follows the method (references/method.md); the creative changes are then made in the file itself.

    python plan.py "<project>" [--form "A-B:role[:name] ..."] [--cold-open A-B] [--heartbeat]
                   [--peak A-B | --no-peak] [--bpm N] [--lead-in BEATS] [--title T] [--force]

--form       the remix's sections in order, each a stretch of the original's beats (A-B, from the
             analysis' table; A is negative for the bar before the first beat, "-4-16:intro") and a
             role: intro, verse, build, drop, peak, breakdown, final, outro. A peak has no voice, named
             here or added by --peak. Without it, the song's phrases (common.phrase_sections: its
             sections starting where its sung phrases do) or else the analysis' sections are used, with
             their role guesses (choruses become drops, the last one the final, the bridge the
             breakdown, a pre-chorus a build).
--cold-open  original beats A-B of the voice (e.g. the outro's hook lines) open the song over the
             intro's band, low-passed, before the beat comes in; a bar or more into the intro when
             its chords there agree clearly better with the ones the line was sung over.
--heartbeat  the kick's "da-DUM" motif: it opens the song, races through the build out of the
             breakdown and slows to a stop at the end.
--peak A-B   a new section after the second-to-last drop: the band, drums and bass of original beats
             A-B with the heaviest beat and no voice (default: the first 8 bars of the original's longest
             passage without voice that no other section plays, a solo or an interlude: its own melody;
             else the last chorus's first 8 bars).
--bpm        the remix's tempo (default: the original's; another tempo stretches everything with WSOLA,
             the voice keeping its pitch; twice the original's plays it in double time, unstretched; a
             song in a triplet feel at 1.5 times its tempo plays its triplet eighth as the remix's
             eighth, with a straight kit and without its own drums).
             Beat Saber remixes play best at 110-155 BPM: the Beat Saber mapper hears a tempo over 155 at
             half speed, and a slow song stays slow in the game.
Every section fills whole bars of the remix (at 1.5 an even number of the original's: one without voice
is cut to that, a sung one plays its last bar once more). Section by section it writes: which original
beats the band, drums and bass play (drums and bass
carried in from the most alike section where the original has none: drums into intros, verses,
builds, drops and the outro, bass only into drops, the peak, the final and the intro's second half,
and only where the chords agree; a breakdown keeps the band and the voice only), the voice passages,
the beat on the beat's own division (16ths, or triplets when the beats divide in three: a song in
6/8 or 12/8, with no open hats), the events (crashes, impacts, rolls, risers, gaps, fills, swells;
echo throws on the last whole line before a peak or a breakdown, on the cold open's last line and
on the remix's last line; each added transition sound at a few transitions only, those into the final
and the first drop first: common.SEAM_FX), the filters and the levels (their reference: the first sung
drop; a peak without voice gets the band 2 dB up). Names in --form have no spaces ("drop_2", "last-chorus").
Refuses to overwrite an arrangement.json that exists (it may hold edits) without --force.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import tags as T  # noqa: E402

ROLES = ("intro", "verse", "build", "drop", "peak", "breakdown", "final", "outro")
GUESS = {"intro": "intro", "verse": "verse", "pre-chorus": "build", "chorus": "drop", "bridge": "breakdown",
         "instrumental": "verse", "outro": "outro"}
DRUMS_INTO = {"intro", "verse", "build", "drop", "peak", "final", "outro"}
BASS_INTO = {"intro", "drop", "peak", "final", "outro"}
LOUD = {"drop", "peak", "final"}


class Orig:
    """The original as the analysis saw it, by bars."""

    def __init__(self, A: dict):
        self.A = A
        self.bpb = A["grid"]["beats_per_bar"]
        self.bars = {b["k"]: b for b in A["bars"]}

    def bar(self, k):
        return self.bars.get(int(math.floor(k / self.bpb)) * self.bpb)

    def has(self, part: str, a: float, b: float, share: float = 0.5) -> bool:
        ks = range(int(a), int(b), self.bpb)
        on = [bool(self.bar(k) and self.bar(k).get(part + "_on")) for k in ks]
        return bool(on) and sum(on) >= share * len(on)

    def chords(self, a: float, b: float) -> list[str]:
        out = []
        for k in range(int(a), int(b), self.bpb):
            bb = self.bar(k)
            cs = [c for c in (bb["chords"] if bb else []) if c != "N"]
            out.append(C.commonest(cs) if cs else "N")
        return out


agree = C.chords_agree


def cold_open_fit(per_beat: dict, ca: float, cb: float, ia: float, room: float, bpb: int) -> tuple[float, int]:
    """How well the chords a cold open's line was sung over (original beats ca..cb) agree with the intro's
    chords under it, for each whole-bar offset 0..room (beats) from the intro's first beat ia: the best
    (agreement, offset), the earliest of equals."""
    n = max(1, int(round(cb - ca)))
    want = [per_beat.get(int(math.floor(ca)) + j, "N") for j in range(n)]
    best = None
    for off in range(0, int(max(0.0, room)) + 1, bpb):
        got = [per_beat.get(int(math.floor(ia)) + off + j, "N") for j in range(n)]
        ag = agree(want, got)
        if best is None or ag > best[0] + 1e-9:
            best = (ag, off)
    return best


def donor(O: Orig, part: str, a: float, b: float, role: str, cands: list[dict]) -> tuple | None:
    """The original stretch whose `part` (drums or bass) is carried under original beats a..b: from the
    sections that have it, the one most alike (same label first, then a loud one for loud roles), at the
    bar offset where its chords agree best with a..b. Returns (k0 of the donor at a's position, loop
    length in beats or None, chord agreement, the donor section)."""
    bpb = O.bpb
    L = b - a
    need = O.chords(a, b)
    best = None
    for s in cands:
        if not O.has(part, s["k"][0], s["k"][1]):
            continue
        ka, kb = s["k"]
        n = kb - ka
        for off in range(0, int(n), bpb):
            dk = []
            for i in range(0, int(L), bpb):
                k = ka + (off + i) % n
                dk.append(O.chords(k, k + bpb)[0])
            ag = agree(need, dk)
            score = ag + (0.3 if role in LOUD and s["lufs"] >= max(x["lufs"] for x in cands) - 2 else 0.0)
            if best is None or score > best[0] + 1e-9:
                best = (score, ka + off, n, ag, s)
    if best is None:
        return None
    _, k0, n, ag, s = best
    return k0, n, ag, s


def looped(b0: float, b1: float, k0: float, src_a: float, src_n: float, q: float, bpb: int) -> list[list[float]]:
    """Blocks that play original beats from k0 under remix beats b0..b1, wrapping within the donor
    section [src_a, src_a + src_n) on whole bars."""
    out = []
    b = b0
    k = k0
    while b < b1 - 1e-9:
        room = (src_a + src_n - k) * q
        take = min(b1 - b, room)
        if take <= 0:
            k = src_a
            continue
        out.append([round(b, 4), round(b + take, 4), round(k, 4)])
        b += take
        k = src_a
    return out


def beat_range(rng: str, what: str) -> tuple[float, float]:
    """Original beats "A-B"; A may be negative (a song that sings at once: its first bar is at -4)."""
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)\s*", rng)
    if not m:
        sys.exit(f"{what}: {rng!r} is not a range of beats A-B (e.g. 48-96, -4-24)")
    return float(m.group(1)), float(m.group(2))


def parse_form(spec: str, A: dict) -> list[dict]:
    out = []
    for item in spec.split():
        rng, _, rest = item.partition(":")
        role, _, name = rest.partition(":")
        a, b = beat_range(rng, "--form")
        role = role.strip().lower()
        if role not in ROLES:
            sys.exit(f"--form: unknown role {role!r} in {item!r} (roles: {', '.join(ROLES)})")
        # a peak has no voice (the band and the beat carry it), whether --peak adds it or the form names it
        out.append(dict(a=a, b=b, role=role, name=name or role, novoice=role == "peak"))
    return out


def form_from_analysis(A: dict, phr: list | None = None) -> list[dict]:
    """The analysis' sections as a form, or the song's phrases (common.phrase_sections: its sections from the sung
    lines, each starting where its phrase does) when the lyrics give them."""
    rows = [dict(a=float(s["k"][0]), b=float(s["k"][1]), role=GUESS.get(s["role_guess"], "verse"), name="", label=s["label"])
            for s in (phr or A["sections"])]
    drops = [i for i, r in enumerate(rows) if r["role"] == "drop"]
    if drops:
        rows[drops[-1]]["role"] = "final"
        last = drops[-1]
        if not any(r["role"] == "breakdown" for r in rows[:last]):
            # the stretch before the last chorus: a quiet verse becomes the breakdown
            for j in range(last - 1, 0, -1):
                if rows[j]["role"] in ("verse", "build") and rows[j - 1]["role"] in LOUD | {"build", "verse"}:
                    if rows[j]["role"] == "build" and j - 1 > 0 and rows[j - 1]["role"] == "verse":
                        rows[j - 1]["role"] = "breakdown"
                    else:
                        rows[j]["role"] = "breakdown"
                    break
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--form")
    ap.add_argument("--cold-open")
    ap.add_argument("--heartbeat", action="store_true")
    ap.add_argument("--peak")
    ap.add_argument("--no-peak", action="store_true")
    ap.add_argument("--bpm", type=float)
    ap.add_argument("--lead-in", type=float)
    ap.add_argument("--title")
    ap.add_argument("--out", help="write the draft here instead of arrangement.json")
    ap.add_argument("--force", action="store_true")
    raw, args = list(sys.argv[1:] if argv is None else argv), []
    for x in raw:
        if args and args[-1] in ("--form", "--cold-open", "--peak") and re.match(r"-\d", x):
            args[-1] += "=" + x                     # (argparse reads "-4-24" as an option: --peak=-4-24)
        else:
            args.append(x)
    a = ap.parse_args(args)

    P = C.Project(a.project)
    A = C.read_json(P.need(P.analysis, "analyze.py"))
    lines = C.read_json(P.lines)["lines"] if P.lines.exists() else []
    tg = C.read_json(P.tags) if P.tags.exists() else {}
    out_path = Path(a.out) if a.out else P.arrangement
    if out_path.exists() and not a.force:
        sys.exit(f"{out_path} exists (it may hold your edits): pass --force to draft it again, or --out another file")
    O = Orig(A)
    grid = C.Grid(A["grid"])
    bpb = O.bpb
    obpm = grid.bpm
    bpm = a.bpm or obpm
    ratio = bpm / obpm
    # how many of the remix's beats one of the original's takes: 1 (its own tempo), 2 (double time), or in a triplet
    # feel 1.5: its triplet eighth becomes the remix's eighth (three of them a beat and a half), a 12/8 song at 85-103
    # BPM played at 128-155 with its voice stretched a few percent, its swing a straight groove
    tri0 = grid.subdivision == 3
    cands = {1.0, float(max(1, round(ratio)))} | ({1.5} if tri0 else set())
    near = min(cands, key=lambda c: abs(math.log(ratio / c)))
    q = near if abs(ratio / near - 1) < 0.08 else 1.0
    tri = tri0 and abs(q / 1.5 - round(q / 1.5)) > 1e-6    # the remix's own feel: still in three, or straight
    notes = []
    if abs(bpm / (q * obpm) - 1) > 2e-4:
        notes.append(f"the remix plays at {bpm:g} BPM, the original at {obpm:.3f}: everything is stretched by "
                     f"x{q * obpm / bpm:.4f} with WSOLA (the voice keeps its pitch); the original's own tempo keeps its character best")
    if q == 1.5:
        notes.append(f"the original's triplet eighth is the remix's eighth: each of its beats is a beat and a half of the "
                     f"remix's, a bar of it {bpb * 1.5:g} of the remix's beats, two of its bars three of the remix's; its "
                     "swing becomes a straight groove, a chord held for half a bar or a bar lasts three or six of the "
                     "remix's beats")
    st = q * obpm / bpm
    if abs(st - 1) > 0.1:
        opts = [(c * obpm, c) for c in sorted({1.0, 2.0, 3.0} | ({1.5} if tri0 else set())) if 110 <= c * obpm <= 155]
        what = {1.0: "its own tempo", 1.5: "its triplet eighth as the remix's eighth", 2.0: "double time", 3.0: "triple time"}
        notes.append(f"the voice is sung {abs(1 / st - 1):.0%} {'faster' if st < 1 else 'slower'} than in the original: a "
                     "stretch that large sounds rushed or dragging"
                     + ("; tempos that keep it within a few percent: " + ", ".join(f"{t:.0f} BPM ({what[c]})" for t, c in opts)
                        if opts else ""))
    if bpm > 155.0:
        notes.append(f"{bpm:g} BPM is over 155: the Beat Saber mapper hears it at half speed ({bpm / 2:g}) and maps it as "
                     "a slow song under 80; keep the remix at 155 BPM or under (--bpm)")
    elif bpm < 110.0:
        notes.append(f"{bpm:g} BPM is slow for Beat Saber (remixes play best at 110-155): ask the user whether they "
                     "want the song at its own tempo or faster (--bpm; twice its tempo plays it in double time)")

    phr = C.phrase_sections(A, lines)
    form = parse_form(a.form, A) if a.form else form_from_analysis(A, phr)
    bounds = {float(x) for s in A["sections"] for x in s["k"]}
    if phr and not a.form:
        moved = [", ".join([f"{s['k'][0]:g}"] + ([f"the first line {s['pickup']:g} beats before it (a pickup)"] if s["pickup"] >= 0.5 else [])
                           + ([f"half a bar off the analysis' bars (its chords repeat {s['repeats']:g}'s from there)"]
                              if s["shifted"] and s["repeats"] is not None else []))
                 for s in phr if s["voice"] and float(s["k"][0]) not in bounds]
        notes.append("the sections start where the sung phrases do"
                     + (" (the analysis' table has its sections by bars): " + "; ".join(moved) if moved else ""))
    elif phr:
        for f in form:
            near_ = [s for s in phr if s["voice"] and 0 < abs(s["k"][0] - f["a"]) <= 2 * bpb]
            if near_ and not any(abs(s["k"][0] - f["a"]) < 1e-6 for s in phr):
                s0 = min(near_, key=lambda s: abs(s["k"][0] - f["a"]))
                notes.append(f"{f['a']:g}-{f['b']:g}: its phrase starts at {s0['k'][0]:g}"
                             + (f" (lines {s0['lines'][0]}-{s0['lines'][1]}, the first {s0['pickup']:g} beats before it: a pickup)"
                                if s0["pickup"] >= 0.5 else f" (lines {s0['lines'][0]}-{s0['lines'][1]})")
                             + ": start it there in --form")
    # the peak: after the second-to-last drop, from the original's own passage without voice that no section plays
    # (a solo, an interlude: a melody the remix would otherwise leave out), else the last chorus's first 8 bars
    if not a.no_peak and not any(f["role"] == "peak" for f in form):
        drops = [i for i, f in enumerate(form) if f["role"] in ("drop", "final")]
        if len(drops) >= 2:
            ins = None if a.peak else C.unused_instrumental(A.get("sections", []), form, bpb)
            if a.peak:
                pa, pb = beat_range(a.peak, "--peak")
            elif ins:
                pa, pb = ins
                notes.append(f"the peak plays the original's passage without voice at beats {pa:g}-{pb:g}, which no other "
                             "section plays (its own melody, not a chorus's band once more); --peak A-B for another")
            else:
                src = form[drops[-1]]
                pa, pb = src["a"], min(src["b"], src["a"] + 8 * bpb)
            form.insert(drops[-2] + 1, dict(a=pa, b=pb, role="peak", name="peak", novoice=True))
        else:
            notes.append("fewer than two drops: no peak added (the method wants one in the second half)")
    # names
    seen = {}
    for f in form:
        base = f["name"] or f["role"]
        seen[base] = seen.get(base, 0) + 1
    count = {}
    for f in form:
        base = f["name"] or f["role"]
        count[base] = count.get(base, 0) + 1
        f["name"] = base if seen[base] == 1 else f"{base} {count[base]}"

    # ---- where each sung line belongs: where it starts, but a phrase's first line sung before its downbeat (a
    # pickup) belongs to the phrase (common.phrase_sections; without them a line begun in the bar before a section
    # and sung a beat or more into it)
    sung = lines if lines else A.get("phrases", [])
    pick = {}
    if phr and sung is lines:
        for p in phr:
            j = p["lines"][0] if p["voice"] and p["lines"] else None
            if j is not None and float(p["k"][0]) > sung[j]["k_on"]:
                pick[j] = float(p["k"][0])
    else:
        vstarts = sorted({f["a"] for f in form if not f.get("novoice")})
        for j, ln in enumerate(sung):
            for x in vstarts:
                if x - bpb <= ln["k_on"] < x - 1 and ln["k_end"] >= x + 1:
                    pick[j] = x
    ak = [pick.get(j, ln["k_on"]) for j, ln in enumerate(sung)]

    # ---- whole bars of the remix: render lays the beat's patterns on the remix's own bars, so every section fills
    # whole ones; at q 1.5 (two of the original's bars are three of the remix's) an even number of the original's bars.
    # A section without voice is cut to that (the first keeps its end, the run into the first lines; the others their
    # start); a sung one plays its last bar once more after it (the band, under the next phrase's pickup)
    unit = bpb if abs(q - round(q)) < 1e-9 else 2 * bpb
    cut, tails = [], []
    for i, f in enumerate(form):
        n = f["b"] - f["a"]
        if n <= 0 or abs(n / unit - round(n / unit)) < 1e-6:
            continue
        if f.get("novoice") or not any(f["a"] - 1 <= x < f["b"] - 1 for x in ak):
            m = max(unit, math.floor(n / unit + 1e-6) * unit)
            was = f"{f['a']:g}-{f['b']:g}"
            if i == 0 and m <= n:
                f["a"] = f["b"] - m
            else:
                f["b"] = f["a"] + m
            cut.append(f"{f['name']} {was} to {f['a']:g}-{f['b']:g}")
        elif abs(n / bpb - round(n / bpb)) < 1e-6:
            f["tail"] = [f["b"] - bpb, f["b"]]
            tails.append(f"{f['name']} ({round(n / bpb)} bars)")
    if cut:
        notes.append(f"sections without voice cut to whole bars of the remix ({unit // bpb} of the original's bars each"
                     + (", three of the remix's" if unit != bpb else "") + "): " + "; ".join(cut))
    if tails:
        notes.append("an odd number of the original's bars is no whole number of the remix's: " + "; ".join(tails)
                     + " play their last bar once more after it (the band, under the next phrase's pickup); a gap or a "
                     "fill there instead in arrangement.json, or even bars in --form")

    # ---- sections on the remix's beats
    secs, b = [], 0.0
    for f in form:
        L = (f["b"] - f["a"] + (f["tail"][1] - f["tail"][0] if f.get("tail") else 0.0)) * q
        secs.append(dict(name=f["name"], role=f["role"], start=b, end=b + L, src=[f["a"], f["b"]]))
        b += L
    END = secs[-1]["end"]

    def blocks(s, f):
        """The original's beats under a whole section: from its start, then its tail (its last bar once more)."""
        mid = s["start"] + (f["b"] - f["a"]) * q
        return [[s["start"], mid, f["a"]]] + ([[mid, s["end"], f["tail"][0]]] if f.get("tail") else [])

    # ---- the original's parts (its drums only where its beat is one of the remix's: at q 1.5 it falls every beat and
    # a half of the remix's, and a beat finder follows it there, at 2/3 of the tempo; the kit carries the beat alone)
    band, drums, bass, carried = [], [], [], []
    odrums = abs(q - round(q)) < 1e-9
    if not odrums:
        notes.append("the original's drums are left out: their beat falls every beat and a half of the remix's, and a beat "
                     "finder follows it (2/3 of the tempo); the kit carries the beat alone, its kick made from the original's own")
    for s, f in zip(secs, form):
        band += blocks(s, f)
        for part, into, out in (("drums", DRUMS_INTO, drums), ("bass", BASS_INTO, bass)):
            if s["role"] == "breakdown" or (part == "drums" and not odrums):   # (a breakdown: the band and the voice only)
                continue
            if O.has(part, f["a"], f["b"]):
                out += blocks(s, f)
                continue
            if s["role"] not in into:
                continue
            start_b = s["start"]
            a0 = f["a"]
            if s["role"] == "intro":                       # the intro's first half stays without (cold open, motif)
                half = math.floor((s["end"] - s["start"]) / 2 / bpb) * bpb
                start_b, a0 = s["start"] + half, f["a"] + half / q
            d = donor(O, part, a0, f["b"], s["role"], A["sections"])
            if d is None:
                continue
            k0, n, ag, ds = d
            if part == "bass" and ag < 0.75:
                carried.append(f"{s['name']}: no bass carried (the chords of the sections with bass agree only {ag:.0%})")
                continue
            out += looped(start_b, s["end"], k0, ds["k"][0], n, q, bpb)
            carried.append(f"{s['name']}: the original's {part} from beats {k0:g}.. (section {ds['label']} at "
                           f"{ds['k'][0]}-{ds['k'][1]}; chords agree {ag:.0%})")

    # ---- the voice: one passage per run of sections that follow each other in the original too (one that plays its
    # last bar once more ends its run). A run holds the lines that belong to it (a phrase's pickup too, its passage
    # then starting before the section, over the end of the one before); one that reaches into the next phrase by a
    # bar or less (two phrases overlapping where the song's bars shift back) ends where that phrase starts
    runs, run = [], None
    for s, f in zip(secs, form):
        if f.get("novoice"):
            run = None
            continue
        if run and not run[1] and abs(run[0]["to"] - f["a"]) < 1e-6:
            run[0]["to"] = f["b"]
            run[0]["name"] += f", {s['name']}"
            run[1], run[2] = bool(f.get("tail")), f["a"]
        else:
            run = [dict(name=s["name"], **{"from": f["a"], "to": f["b"], "at": s["start"]}), bool(f.get("tail")), f["a"]]
            runs.append(run)
    starts_all = sorted({float(p["k"][0]) for p in (phr or []) if p["voice"]} | {f["a"] for f in form if not f.get("novoice")})
    # each passage starts a beat before its first line and ends a beat after its last (the cut points then
    # snap to the quiet points between lines); passages with no singing are dropped
    voice, pickups, held = [], [], []
    for v, _, last_a in runs:
        hi = min([v["to"]] + [x for x in starts_all if v["to"] - bpb <= x < v["to"] and x > last_a])
        js = [j for j, x in enumerate(ak) if v["from"] - 1 <= x < hi]
        inside = [sung[j] for j in js]
        if not inside:
            continue
        held.append((v, js))
        first_on, last_end = min(ln["k_on"] for ln in inside), max(ln["k_end"] for ln in inside)
        new_from = math.floor(first_on) - 1.0
        if first_on >= v["from"] - 1:
            new_from = max(v["from"], new_from)
        else:
            pickups.append((v, first_on))
        v["at"] += (new_from - v["from"]) * q
        v["from"] = new_from
        if hi < v["to"]:
            v["to"] = min(v["to"], max(hi, last_end + 0.5))
        elif last_end + 1 < v["to"]:
            v["to"] = float(math.ceil(last_end) + 1.0)
        voice.append(v)
    def snap_k(k, side):
        """Where render will cut a passage given as beat k: the quiet point between two lines nearest k
        (within 2 beats), else the edge of the line k falls in."""
        qs = [ln["k_quiet"] for ln in sung if abs(ln["k_quiet"] - k) <= 2
              and not any(x["k_on"] < ln["k_quiet"] < x["k_end"] for x in sung)]
        if qs:
            return min(qs, key=lambda x: abs(x - k))
        for ln in sung:
            if ln["k_on"] < k < ln["k_end"]:
                return ln["k_on"] if side == "start" else ln["k_end"]
        return k

    lead = 2.0
    if a.cold_open:
        ca, cb = beat_range(a.cold_open, "--cold-open")
        voice.insert(0, {"name": "cold open", "from": ca, "to": cb, "at": secs[0]["start"], "fade_out": 0.5})
        # a line begun before A (render starts the passage at its start) needs room before the intro's first beat
        co_start, co_end = snap_k(ca, "start"), snap_k(cb, "end")
        pick = max(0.0, (ca - co_start) * q)
        lead = max(lead, math.ceil(pick + 1.5))
        if secs[0]["role"] != "intro":
            notes.append("the cold open sits over the first section, which is not an intro")
        # over intro bars that play the chords its line was sung over: a later bar of the intro's first half (before
        # the beat comes in) when that agrees clearly better than its start
        per = {int(k): c for k, c in A.get("chords", {}).get("per_beat", [])}
        half = max(bpb, math.floor((secs[0]["end"] - secs[0]["start"]) / 2 / bpb) * bpb) / q
        ag0, _ = cold_open_fit(per, ca, cb, form[0]["a"], 0, bpb)
        ag, off = cold_open_fit(per, ca, cb, form[0]["a"], math.floor((half - (cb - ca)) / bpb) * bpb, bpb)
        if off and ag >= ag0 + 0.15:
            voice[0]["at"] += off * q
            notes.append(f"the cold open comes in {off // bpb} bar{'s' if off // bpb > 1 else ''} into the intro, where its "
                         f"chords agree with the line's own ({ag:.0%}; {ag0:.0%} at the intro's start)")
        else:
            ag = ag0
        if ag < 0.75:
            notes.append(f"the cold open's line is sung over other chords than its own ({ag:.0%} agree): take another line "
                         "(--cold-open), or put the band of its own bars under it (arrangement.json)")
    for v, on in pickups:
        x = v["at"] + (on - v["from"]) * q
        lead = max(lead, math.ceil(-x + 1.5)) if x < 0 else lead
        prev = [w for w in voice if w is not v and w["at"] < v["at"]]
        if prev:
            w = max(prev, key=lambda w: w["at"])
            ends = [ln["k_end"] for ln in sung if w["from"] - 1 <= ln["k_on"] < w["to"]]
            if ends and w["at"] + (min(max(ends), w["to"]) - w["from"]) * q > x:
                notes.append(f"{v['name']}: its first line comes in before its downbeat (a pickup) and is sung over the end "
                             f"of \"{w['name']}\": end that passage a line earlier, or start this one at its section (arrangement.json)")
    if a.lead_in is not None:
        lead = a.lead_in

    # ---- the beat, on the beat's own division: 16ths, or triplets when the beats divide in three (a song
    # in 6/8 or 12/8: straight 16ths would run four against its three; at q 1.5 its triplets are the remix's 8ths)
    S16 = "1/3" if tri else 0.25                 # the shaker and the hats
    S8 = S16 if tri else 0.5                     # the intro's lighter shaker
    GAP = 0.3333 if tri else 0.5                 # the silence before a drop
    # open hats on the "and" between the beats; none in a triplet feel: there the "and" is the beat's last third,
    # one open hat a beat just before the next pulls a beat finder a third of a beat early (the triplet hats and
    # the shaker carry the lift instead)
    off = [] if tri else [round(i + 0.5, 4) for i in range(bpb)]
    OH = (lambda **kw: [dict(inst="ohats", on=off, **kw)]) if off else (lambda **kw: [])
    backs = [1, 3] if bpb == 4 else [1] if bpb in (2, 3) else [1, 3, 5]
    beat, events, filters = {}, [], []
    roles = [s["role"] for s in secs]
    for i, s in enumerate(secs):
        L = s["end"] - s["start"]
        r = s["role"]
        prev = roles[i - 1] if i else None
        nxt = roles[i + 1] if i + 1 < len(secs) else None
        E = []
        if r == "intro":
            h = max(bpb, math.floor(L / 2 / bpb) * bpb)
            h4 = max(bpb, math.floor(h / 2 / bpb) * bpb)
            if a.heartbeat:
                E += [dict(inst="heartbeat", level=0.75, on=[0], to=h4), dict(inst="heartbeat", level=0.85, on=[0, 2] if bpb == 4 else [0], **{"from": h4, "to": h})]
            else:
                E += [dict(inst="kick", level=0.7, on=[0], to=h)]
            E += [dict(inst="shaker", level=0.72, step=S8, **{"from": h4, "to": h}),
                  dict(inst="kick", level=0.85, **{"from": h}), dict(inst="shaker", level=0.9, step=S16, **{"from": h})]
            q3 = h + max(bpb, math.floor((L - h) / 2 / bpb) * bpb)
            if q3 < L:
                E += [dict(inst="back", level=0.7, on=backs, **{"from": q3, "to": L - 1})] + OH(level=0.45, **{"from": q3})
                events.append(dict(type="snare_fill", at=s["end"] - 1))
            events += [dict(type="crash", at=s["start"] + h, level=0.6), dict(type="impact", at=s["start"] + h, level=0.45)]
            if a.cold_open:
                filters.append(dict(buses=["band"], type="lp", **{"from": s["start"] - lead, "to": s["start"] + h + 0.5},
                                    points=[[s["start"] - lead - 1, 320], [s["start"], 320], [s["start"] + h - 0.25, 2600],
                                            [s["start"] + h - 0.02, 2600], [s["start"] + h, 20000], [s["start"] + h + 1, 20000]]))
                events.append(dict(type="reverse_swell", bus="band", src=s["start"], beats=2, into=s["start"], level=0.55, lp=1800))
        elif r == "verse":
            E += [dict(inst="kick", level=0.6), dict(inst="clap", level=0.55, on=backs), dict(inst="shaker", level=1.0, step=S16),
                  dict(inst="hats", level=0.3, **{"from": math.floor(L / 2 / bpb) * bpb})]
        elif r == "build":
            hb = a.heartbeat and prev == "breakdown"
            if hb:
                half = max(bpb, math.floor(L / 2 / bpb) * bpb)
                E += [dict(inst="heartbeat", level=[0.6, 0.75], on=[0, 2] if bpb == 4 else [0], to=half),
                      dict(inst="heartbeat", level=[0.8, 0.95], **{"from": half, "to": L - 2}),
                      dict(inst="shaker", level=[0.5, 1.0], step=S16, **{"from": max(0, L - 3 * bpb), "to": L - 2})]
            else:
                cut = bpb if L >= 3 * bpb else 2           # (counts in bars: the same in 3/4 as in 4/4)
                E += [dict(inst="kick", level=0.7, to=L - cut), dict(inst="shaker", level=1.0, step=S16, to=L - cut),
                      dict(inst="hats", level=0.35, to=L - cut)]
                if L >= 4 * bpb:
                    E += [dict(inst="clap", level=0.6, on=backs, to=L - 2 * bpb)]
                events.append(dict(type="kick", at=s["end"] - 1, level=0.9))
            if L >= 3 * bpb:
                e2 = s["end"] - 2 * bpb
                events.append(dict(type="snare_roll", **{"from": e2, "to": s["end"] - bpb}, level=0.2 if hb else 0.25))
                events.append(dict(type="riser", **{"from": s["end"] - 3 * bpb, "to": s["end"] - 0.25}, level=0.9 if hb else 1.0))
                top = 300 if hb else 380
                filters.append(dict(buses=["band", "odrums", "obass", "kick"], type="hp", **{"from": e2 - 0.5, "to": s["end"]},
                                    points=[[e2 - 1, 20], [e2, 20], [s["end"] - 0.5, top], [s["end"] + 0.5, top]]))
        elif r in LOUD:
            heavy = r in ("peak", "final")
            E += [dict(inst="kick", level=1.05 if heavy else 1.0), dict(inst="back", level=1.05 if heavy else 1.0, on=backs),
                  dict(inst="hats", level=0.7, step=S16), dict(inst="shaker", level=0.85, step=S16)] + OH(level=0.6)
            if r == "peak":
                E += [dict(inst="ride", level=0.55, on=[0]), dict(inst="ride", level=0.42, on=[x for x in range(1, bpb)])]
            elif r == "final":
                fh = math.floor(L / 2 / bpb) * bpb
                E += [dict(inst="ride", level=0.55, on=[0], **{"from": fh}),
                      dict(inst="ride", level=0.42, on=[x for x in range(1, bpb)], **{"from": fh})]
            every = (2 if r == "peak" else 4) * bpb       # a crash every 2 bars in the peak, else every 4
            for j, bb in enumerate(np.arange(s["start"], s["end"] - 1e-9, every)):
                events.append(dict(type="crash", at=float(bb), level=1.0 if j == 0 else (0.75 if r == "peak" and j % 2 else 0.85 if heavy else 0.8)))
            events += [dict(type="impact", at=s["start"], level=1.0), dict(type="reverse_crash", at=s["start"], level=0.7)]
            if prev in ("build", "verse", "breakdown", "intro"):
                events.append(dict(type="gap", **{"from": s["start"] - GAP, "to": s["start"]}))
            if r == "peak" and nxt == "breakdown":
                filters.append(dict(buses=["music"], type="lp", **{"from": s["end"] - bpb - 1, "to": s["end"] + 1},
                                    points=[[s["end"] - bpb - 1, 20000], [s["end"] - bpb, 20000], [s["end"] - 0.05, 420],
                                            [s["end"], 20000], [s["end"] + 1, 20000]]))
        elif r == "breakdown":
            if a.heartbeat:
                h = math.floor(L / 2 / bpb) * bpb
                E += [dict(inst="heartbeat", level=[0.4, 0.5], on=[0], **{"from": h})]
        elif r == "outro":
            l2, l1 = L - 2 * bpb, L - bpb                 # the last two bars: thinning out
            E += [dict(inst="kick", level=0.9, to=l2), dict(inst="kick", level=0.75, **{"from": l2, "to": l1}),
                  dict(inst="back", level=0.85, on=backs, to=l2), dict(inst="shaker", level=0.85, step=S16, to=l2),
                  dict(inst="shaker", level=0.6, step=S16, **{"from": l2, "to": l1})] + OH(level=0.45, to=l2)
            if prev in LOUD:
                events.append(dict(type="tom_fill", at=s["start"], **(dict(n=6, step="1/3") if tri else dict(n16=8))))
        beat[s["name"]] = E
        # transitions out of a loud section into a quieter one
        if prev in LOUD and r in ("verse", "breakdown", "intro"):
            events.append(dict(type="downlifter", at=s["start"] - bpb, beats=bpb, level=0.7 if prev == "peak" else 0.5))
            events += [dict(type="beat_repeat", **{"from": s["start"] - 2, "to": s["start"] - 1}, slice="1/3" if tri else 0.5),
                       dict(type="beat_repeat", **{"from": s["start"] - 1, "to": s["start"]}, slice="1/6" if tri else 0.25)]
        if r == "peak" and prev in LOUD:
            events.append(dict(type="tom_fill", at=s["start"], **(dict(n=6, step="1/3") if tri else dict(n16=8))))
        if r == "verse" and prev == "intro":
            events.append(dict(type="downlifter", at=s["start"], beats=bpb, level=0.35))
    if a.heartbeat:
        for bb, g in ((END - 1.0, 0.75), (END + 1.5, 0.6), (END + 4.5, 0.48), (END + 8.5, 0.36)):
            events.append(dict(type="heartbeat", at=bb, level=g))

    # ---- the voice's effects: echo throws on the last word before a breakdown and at the very end
    def placed(ln, lo=-math.inf, hi=math.inf):
        """Where a line starts in the remix (remix beats), in a passage that holds it, between lo and hi; else None."""
        for v, js in held:
            if ln["i"] in js:
                x = v["at"] + (ln["k_on"] - v["from"]) * q
                if lo <= x < hi:
                    return x
        return None

    def whole(ln):                                  # a line a passage holds whole (an echo needs its last word)
        return any(snap_k(v["from"], "start") - 0.05 <= ln["k_on"] and ln["k_end"] <= snap_k(v["to"], "end") + 0.05
                   for v in voice)
    # an echo repeats a line's last word alone: only one that follows a breath (sung on out of the word before
    # it, the cut ahead of it starts in the end of that word, and every repeat starts with a bit of the line)
    vstem = P.stem("vocals") if lines else None
    venv = C.envelope(C.load_audio(vstem), 0.03) if vstem else None

    def echo_on(ln, where):
        dip = C.last_word(venv, grid, ln["k_end"])[1] if venv is not None else -99.0
        if dip <= C.BREATH_DB:
            return dict(type="echo", line=ln["i"])
        notes.append(f"no echo {where}: line {ln['i']}'s last word is sung on out of the word before it (the voice only "
                     f"{-dip:.0f} dB down ahead of it), so an echo would repeat a cut-off bit of the line")
        return None
    if lines:
        for i, s in enumerate(secs):
            if s["role"] in ("breakdown", "peak") and i:
                # the last line before the voice leaves (a peak) or the beat does (a breakdown) echoes out
                prev_s = secs[i - 1]
                cand = [ln for ln in lines if whole(ln) and placed(ln, prev_s["start"] - 1, prev_s["end"] + 1) is not None]
                if cand and (ev_ := echo_on(cand[-1], f"before the {s['role']} \"{s['name']}\"")):
                    events.append(ev_)
                first = [ln for ln in lines if placed(ln, s["start"] - 1, s["end"]) is not None]
                if first and s["role"] == "breakdown":
                    bk = placed(first[0], s["start"] - 1, s["end"])
                    events.append(dict(type="reverse_swell", bus="voice", src=round(bk, 3), beats=0.8, into=round(bk, 3), level=0.35))
        # the remix's last sung line (in the final or after it) echoes out
        fin0 = next((x["start"] for x in secs if x["role"] == "final"), secs[-1]["start"] - 2 * bpb)
        last = [ln for ln in lines if whole(ln) and placed(ln, fin0) is not None]
        if last and (ev_ := echo_on(max(last, key=lambda ln: placed(ln, fin0)), "on the remix's last line")):
            events.append(ev_)
        if a.cold_open:
            co = [ln for ln in lines if co_start - 0.05 <= ln["k_on"] and ln["k_end"] <= co_end + 0.05]
            if co and (ev_ := echo_on(co[-1], "on the cold open's last line")):
                events.append(dict(ev_, at=None))
                bk = secs[0]["start"] + (co[0]["k_on"] - ca) * q
                events.append(dict(type="reverse_swell", bus="voice", src=round(bk, 3), beats=0.8, into=round(bk, 3), level=0.3))

    # ---- levels: the reference is the first sung drop
    ref = next(([s["start"], s["end"]] for s in secs if s["role"] in LOUD and any(
        v["at"] <= s["start"] < v["at"] + (v["to"] - v["from"]) * q for v in voice)), None) or \
        next(([s["start"], s["end"]] for s in secs if s["role"] in LOUD), [secs[0]["start"], END])
    # a peak with no voice: the band 2 dB up while it plays (it carries the section alone)
    rides = []
    for s, f in zip(secs, form):
        if s["role"] == "peak" and f.get("novoice"):
            rides += [[s["start"], 2.0, 0.01], [s["end"], 0.0, 0.03]]
    levels = dict(reference=ref, band_rides=rides) if rides else dict(reference=ref)
    # ---- the added sounds between the parts at a few transitions only (common.SEAM_FX): the same sound at every
    # seam is heard as a noise of its own between the parts; the final's and the first drop's keep theirs
    starts = [s["start"] for s in secs]
    first = ([s["start"] for s in secs if s["role"] == "final"][:1] + [s["start"] for s in secs if s["role"] in LOUD][:1]
             + [s["start"] for s in secs if s["role"] == "peak"][:1] + [s["start"] for s in secs if s["role"] == "breakdown"][:1])
    events, left = C.seam_budget(events, starts, first)
    if left:
        notes.append("added sounds at a few transitions only (the same one at every seam is heard as a noise between the "
                     "parts): none at " + "; ".join(f"{C.SEAM_NAMES[k]} {', '.join(f'{x:g}' for x in v)}"
                                                    for k, v in sorted(left.items()))
                     + " (there the gap, the crash, the rolls and the original's own fills carry the change)")
    title = a.title or T.remix_title(tg.get("title") or "Remix")
    AR = dict(
        version=1, title=title, grid=A["grid"],
        remix=dict(bpm=round(bpm, 4), q=q, lead_in=lead, end=END, tail=END + (12 if a.heartbeat else 6),
                   key=A["key"]["name"], beats_per_bar=bpb, subdivision=3 if tri else 4, seed=11),
        sections=[dict(name=s["name"], role=s["role"], start=s["start"], end=s["end"], source=s["src"]) for s in secs],
        band=band, drums=drums, bass=bass, voice=voice, beat=beat,
        events=sorted(events, key=lambda e: e.get("at", e.get("from", e.get("into", 0))) or 0),
        filters=filters, levels=levels, master={}, kit=dict(kick="original"))
    C.write_json(out_path, AR)

    print(f"arrangement: {out_path}")
    print(f"  \"{title}\": {bpm:g} BPM, key {A['key']['name']}, {len(secs)} sections, {END:g} beats "
          f"({C.mmss(END * 60 / bpm)}), lead-in {lead:g} beats")
    print("  #  section           role       remix beats    original beats  time")
    for i, s in enumerate(secs):
        print(f"  {i + 1:<2} {s['name'][:17]:<17} {s['role']:<10} {s['start']:6g}-{s['end']:<7g} {s['src'][0]:6g}-{s['src'][1]:<8g} "
              f"{C.mmss(s['start'] * 60 / bpm)}")
    for c in carried:
        print("  carried: " + c)
    print(f"  voice: {len(voice)} passages; events: " + ", ".join(
        f"{n} {t}" for t, n in sorted({e['type']: sum(1 for x in events if x['type'] == e['type']) for e in events}.items())))
    print(f"  levels' reference (balance and loudness): remix beats {ref[0]:g}-{ref[1]:g}")
    for n in notes:
        print("  note: " + n)
    if not any(s["role"] == "breakdown" for s in secs):
        print("  note: no breakdown: the method wants a low, peaceful one rising into the final chorus")


if __name__ == "__main__":
    main()
