"""Second-by-second sync audit of a generated song: every block, double and arc against the music
and the separated voice.

    python scripts/audit.py "<song folder>" [--levels Hard,Expert] [--all] [--source <mp3>] [--json]

Needs the song's voice separated already (create_song.py does it when Demucs is installed;
nothing is separated here, the other parts neither: those kept with the song are used) and, for the
voice checks, its timed lyrics (.bsmapper/lyrics.lrc).
For each level it lists:
  - blocks off any sound: a block moment more than 50 ms from a hit in the mix, a syllable
    attack of the voice or a hit of a separated part the mix buries (when the parts are kept:
    timing.part_onsets) (a double: called out on its own); a steady run of blocks and an arc's
    landing block need none, as in check.py (timing.off_time);
  - arcs that do not fit the voice: an arc in a sung line must start where a held note starts
    (or on the hook's hit the word is sung on from), run while the voice sings, and land as the
    note ends; a flow arc (from a block to that hand's next block, cut the other way, 0.4-2.4 s)
    passes where the voice sings through it, or outside the lines a lead instrument holds its note
    (elements.flow_fit, as the song builder places them);
  - held notes with no arc (those the level would follow: long enough for it, or the hook's);
  - sung line endings with no arcs, and hook words sung on with no arc;
  - shouted one-word lines ("Go!") with no down double where the voice shouts them.
A One Saber level gets the blocks' timing only (the voice's rules are a two-hand level's).
Exit code 1 when anything is listed. --all lists every item, not only the first ten of each.
The song builder and fix_arcs.py use the same checks (level_items) on levels in memory.
What a level's build left without an arc on purpose (.bsmapper/voice_record.json, written with the
levels: held notes past its budget of voice arcs, singing a dance danced on its words keeps the hands
off, held notes sung into a powerful double, the hooks it found) is listed "(by design)"; a song made
before 1.9.0 has none. It holds while the song keeps the audio it was built on, or audio written again
on the same clock (keep_record: upgrade_song.py's loudness or tail).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np  # noqa: E402

import audio as A  # noqa: E402
import elements as E  # noqa: E402
import placement as P  # noqa: E402
import vocals  # noqa: E402
import words as LW  # noqa: E402
from bsmap import arc_ends, audio_shift, level_names, load_song, shift_note  # noqa: E402

OFF_S = 0.05            # a block this far from every sound is off
ARC_START_S = 0.12      # an arc starts this close to its held note (or on the hook's hit up to VOICE_WORD_LEAD_S before)
ARC_SUNG = 0.6          # ... the voice sings at least this share of the time from its start to the note's end
ARC_END_EARLY_S = 0.15  # ... and it lands no earlier than this before the note ends
ENDING_OWN_LEAD_S = 0.15  # an arc starting this close before a sung ending (or in it) is the ending's own
RECORD_FILE = "voice_record.json"   # (in the song's .bsmapper folder: create_song.save_voice_record)
KINDS = ("blocks off any sound", "doubles off any sound", "arcs that do not fit the voice", "held notes with no arc",
         "sung line endings with no arcs", "hook words sung on with no arc", "shouts with no down double")
WORD = re.compile(LW.WORD_PLAIN_PAT)


def _union_len(spans) -> float:
    """The length the spans (t0, t1) cover together (each moment once)."""
    tot, end = 0.0, None
    for t0, t1 in sorted(sp for sp in spans if sp[1] > sp[0]):
        if end is None or t0 > end:
            tot += t1 - t0
            end = t1
        elif t1 > end:
            tot += t1 - end
            end = t1
    return tot


def mmss(t: float) -> str:
    t = round(t, 2)                                 # (rounded first: until 1.9.1 59.996 s read "0:60.00")
    return f"{int(t // 60)}:{t % 60:05.2f}"


def sung_share(voice, t0: float, t1: float) -> float:
    """How much of t0..t1 the voice sings: its loudness (a raspy voice is barely pitched)."""
    if t1 <= t0:
        return 1.0
    loud = float(np.percentile(voice.a.rms, 95)) or 1.0
    seg = voice.a.rms[voice.a.frame(t0):voice.a.frame(t1) + 1]
    return float(np.mean(seg >= vocals.VOICED_LOUD * loud)) if len(seg) else 0.0


def in_hook_line(t: float, lyr: list, hooks: set) -> bool:
    """t inside a sung line that sings a hook word. The generator finds the hook by its sound;
    the timed lyrics only place a word by its syllables in the line, which in a long line ("sa-mo
    ke-li do-mi ta-le-so ni-ra-ve, Vel Moruni") can be two seconds off, so the line itself is the test."""
    return bool(hooks) and any(t0 - 0.5 <= t <= t1 + 0.5 and any(P._is_hook(w, hooks) for w in WORD.findall(text.lower()))
                               for t0, text, t1 in lyr)


class Context:
    """What the checks need about the song: its analysis `a` (with a.voice, a.lyrics and
    a.hook_words set, as the song builder sets them), every sound, the lyric lines, the hook
    estimates and the sung line endings. With `music`, `grid` and `spb` (timing.py: the song's
    music, its beat grid and seconds per mapped beat) the checks judge timing exactly as check.py
    and the song builder do."""

    def __init__(self, a, voice, lyr: list, music=None, grid=None, spb: float | None = None):
        self.a, self.voice, self.lyr = a, voice, lyr
        self.music, self.grid, self.spb = music, grid, spb
        self.records: dict = {}                             # (the levels' build records: read_records)
        # (with music: every sound check.py hears, the parts' buried hits, the sounds of the recording before
        # a lead-in moved it and where the voice starts a shouted word too: timing.py)
        heard = getattr(music, "onsets", None) if music is not None else None
        self.sounds = np.array(sorted(set(np.round(np.concatenate([a.onsets, voice.a.onsets if voice else [],
                                                                    heard if heard is not None else []]), 4))))
        self.lines = [(t0 - 0.5, t1 + 0.5) for t0, _, t1 in lyr]
        self.hook_est = P.hook_word_times(lyr, a.hook_words) + [t0 for t0, text, _ in lyr if len(WORD.findall(text)) == 1]
        if voice is not None:
            self.phrases = P.line_end_phrases(a)
            # ("about a beat" in a sung ending measured on the level's beat, spb, as the build measures it; until
            # 1.9.1 on the song's beat estimated from its sound, as still without spb)
            self.end_arcs = P.line_end_arcs(a, beat_s=spb)
        else:
            self.phrases, self.end_arcs = [], []

    def landable(self, t1: float) -> bool:
        """A sound to land an arc's block on as a held note ends (an arc lands on a block, and a block
        needs a sound under it, in time: where nothing sounds, or only a faint sound off the beat,
        no arc, by design; the song builder and fix_arcs.py land on such a sound only)."""
        s = self.sounds
        near = s[(s >= t1 - 0.32) & (s <= t1 + 0.42)] if len(s) else s
        if self.music is None or self.grid is None:
            return bool(len(near))
        import timing as TM
        return any(TM.clear_sound(float(x), self.music, self.grid) for x in near)


def _record_sizes(d: dict) -> set:
    """The sizes of the audio files a build record holds for: the one it was built on, and those keep_record
    added (the same music on the same clock: louder, or ending sooner)."""
    return {d.get("audio_size")} | set(d.get("same_timing_sizes") or [])


def read_records(folder: Path, song) -> dict:
    """What each level's build left without an arc on purpose ({"<characteristic>/<difficulty>": record},
    placement.build_level's voice_record), when it was built on the song's audio as it is now, or on audio
    keep_record says keeps its times (a song whose audio swap_audio.py changed is judged without it)."""
    p = Path(folder) / ".bsmapper" / RECORD_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        audio = Path(folder) / song.song_file
        if audio.stat().st_size not in _record_sizes(d):
            return {}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}
    return d.get("levels") or {}


def keep_record(folder: Path, old: Path, new: Path) -> bool:
    """The build record (read_records) holds for `new` too, the song's audio written again with every time
    where it was in `old` (upgrade_song.py: its loudness set, its quiet tail cut): `new`'s size is added to
    the sizes it holds for, so the audit keeps listing what the build left out on purpose as by design.
    (Until 1.9.1 any new size dropped the record.) Only where it held for `old`; not for a lead-in, which
    moves every time. False when there is no record or it did not hold for `old`."""
    p = Path(folder) / ".bsmapper" / RECORD_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        old_size, new_size = Path(old).stat().st_size, Path(new).stat().st_size
        if old_size not in _record_sizes(d):
            return False
    except (OSError, ValueError, AttributeError, TypeError):
        return False
    if new_size not in _record_sizes(d):
        d["same_timing_sizes"] = sorted(set(d.get("same_timing_sizes") or []) | {new_size})
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return True


def level_record(ctx: Context, lv) -> dict | None:
    """A level's build record (its own, as built in memory, or the song's file's, when that names the
    level's file: a mapper's level put in a generated one's place has none)."""
    own = getattr(lv, "voice_record", None)
    if own is not None:
        return own
    rec = (getattr(ctx, "records", None) or {}).get(f"{lv.characteristic}/{lv.difficulty}")
    return rec if rec and rec.get("file") == getattr(lv, "filename", None) else None


def song_context(folder: Path, song=None, source: Path | None = None) -> Context:
    """The audit's context for a song folder (its audio, cached voice and lyrics file)."""
    song = song or load_song(folder)
    path = folder / song.song_file
    prep = folder / ".bsmapper" / "audio_prep.json"
    if source is not None and prep.exists() and abs(json.loads(prep.read_text(encoding="utf-8")).get("shift_s", 0.0)) > 0.001:
        print(f"(--source left out: the song was made from its recording with the silence at its start cut or a "
              f"lead-in added, so {source.name} is not on its timeline; the song's own audio is measured)", file=sys.stderr)
        source = None
    # the recording the song was made from when given: converting it for the game (song.egg)
    # changes which hits a detector finds a little, not when they sound
    a = A.analyze(source or path)
    stem = vocals.cached_stem(source or path) or vocals.cached_stem(path)
    voice = vocals.Voice(stem) if stem else None
    if voice:
        voice.split_holds(a.onsets)                          # (as the generator does)
    import create_song as CS
    title = (song.info.get("_songName") or song.info.get("song", {}).get("title") or song.title or "").lower()
    import timing as TM
    # the lyrics as the generator reads them: section labels are no lines, and the singing a label
    # stands for is a line with no words
    a.voice, a.lyrics = voice, CS.song_lyrics(folder, on_voice=True) or []   # (the lines where the build found them sung)
    CS.unwritten_singing(a)
    lyr = a.lyrics
    # (the held-lead measure of flow arcs: the parts kept when the song was built; nothing is separated here,
    # until 1.9.1 a recording with none kept was separated by Demucs)
    a.parts = (vocals.cached_parts(source or path) or (vocals.cached_parts(path) if source else None)) if voice else None
    import lead as LD
    a.instrumental = CS.song_instrumental(folder)            # (made with --instrumental)
    a.lead = LD.lead_line(a) if a.parts else None            # (a lead instrument's line where nobody sings)
    a.hook_words = CS.hook_words(title, lyr)                 # (as the generator picks them)
    # (the hits of the separated parts the mix buries are sounds too, as check.py hears them)
    parts = a.parts or vocals.cached_parts(source or path) or (vocals.cached_parts(path) if source else None)
    music = TM.Music(a, voice.a if voice else None, parts, TM.shout_starts(a))
    music.src = source or path                               # (its beat as the build had it: on the beat model's
    # beats when the model heard this audio, as check.py judges it; until 1.9.0 the tracker's alone)
    ctx = Context(a, voice, lyr, music, TM.Grid(music, song.bpm), TM.spb_of(song))
    ctx.records = read_records(folder, song)
    return ctx


def two_hands(g) -> bool:
    """A hit both hands cut: a double, also with a stack in one hand's swing (until 1.9.0 only a hit
    of exactly two blocks counted, so a shout's down double with a stacked block was listed)."""
    return {n.c for n in g} == {0, 1}


def one_way(g) -> bool:
    """Every block of the hit cut the same way: a powerful double (a stack with it too)."""
    return len({n.d for n in g}) == 1


def _item(text: str, t0: float, t1: float | None = None, **kw) -> dict:
    return {"text": text, "t0": round(float(t0), 3), "t1": round(float(t1 if t1 is not None else t0), 3), **kw}


def level_items(ctx: Context, notes: list, arcs: list, d: str, record: dict | None = None,
                voice_rules: bool = True) -> tuple[dict, list]:
    """The audit of one level: ({kind: [item]}, [by-design notes]). notes: the level's blocks (with
    .t in seconds); arcs: (head s, colour, tail s). An item is {"text", "t0", "t1", ...}: for a
    missing arc the stretch it should cover; for an arc that does not fit, the arc (and "c").
    record: what the level's build left without an arc on purpose (level_record), or None.
    voice_rules False: the blocks' timing only (a One Saber level: the voice's rules are a two-hand
    level's, its shouts' down doubles among them)."""
    a, voice, lyr, lines, sounds = ctx.a, ctx.voice, ctx.lyr, ctx.lines, ctx.sounds
    record = record or {}

    def recorded(key: str, t0: float, t1: float, kind: str) -> list | None:
        """The build's record `key` has this singing of this kind ("held", "ending", "hook"; a record with no
        kind is a held note's): a sung ending by most of it, the others by where they start. Its entry, or None"""
        for r in record.get(key, []):
            r0, r1, k = r[0], r[1], (r[2] if len(r) > 2 else "held")
            if k != kind:
                continue
            if kind == "ending" and min(r1, t1) - max(r0, t0) >= 0.5 * max(0.05, t1 - t0):
                return r
            if kind != "ending" and abs(r0 - t0) < 0.05:
                return r
        return None

    def no_way(t0: float, t1: float, kind: str) -> str | None:
        """Why the build found no arc for this singing (voice_arcs.complete tried every hand, first block and
        landing: create_song.follow_voice's record "no_arc"), or None"""
        r = recorded("no_arc", t0, t1, kind)
        return None if r is None else (r[3] if len(r) > 3 and r[3] else "no reason given")

    def danced(t0: float, t1: float, kind: str) -> bool:
        """The build left this singing without an arc for a dance danced on its words (its counts keep
        both hands on their two-hand poses: placement.arc_onto_count), or one of that dance's two-hand counts
        is inside it (the build's dance_counts: an arc there would keep a hand off it; until 1.9.0 singing the
        build left for another reason was listed, and voice_arcs took a count's block away for its arc)"""
        return recorded("dance_spans", t0, t1, kind) or any(t0 + 0.02 < u < t1 - 0.02 for u in record.get("dance_counts", []))
    issues: dict[str, list[dict]] = {k: [] for k in KINDS}
    by_design: list[str] = []
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 3), []).append(n)
    # a block off every sound, as timing.py judges it when it can: a block inside a steady run of
    # blocks (a stream going on through a quiet note) and the block an arc lands on where its held
    # note ends need no sound of their own
    silent = None
    if ctx.music is not None and ctx.grid is not None and ctx.spb:
        import timing as TM
        silent = np.array([o["t"] for o in TM.off_time(TM.cut_times(notes), ctx.music, ctx.grid, ctx.spb,
                                                       [tt for _, _, tt in arcs]) if o["kind"] == "silent"])
    for t, g in sorted(by_t.items()):
        dist = float(np.min(np.abs(sounds - t))) if len(sounds) else 0.0
        if dist > OFF_S and (silent is None or (len(silent) and float(np.min(np.abs(silent - t))) < 0.002)):
            key = "doubles off any sound" if two_hands(g) else "blocks off any sound"
            issues[key].append(_item(f"{mmss(t)} ({dist * 1000:.0f} ms from a sound)", t))
    if not voice or not voice_rules:
        return issues, by_design
    holds = voice.holds
    phrases, end_arcs = ctx.phrases, ctx.end_arcs
    # a line's sung ending with the hook's doubles in it, or so near its start that a hand cannot cut
    # both (made up: "...te-va KO-LU (oh)", the hook's doubles on KO-LU): both hands cut them, and its
    # arc starts on the last of them
    # (placement.mark_voice_runs), unless it has its own arc from its start; the ending then reaches
    # back to the first of them (no hook word's own arc there: placement.mark_voice_runs, the ending's reach)
    # An ending whose first hit neither hand could cut (both cut a double just before it, less than a
    # hand's gap ago) has its arc from that double (placement.build_level): one that starts an arc
    # counts as where the ending gave way too
    dbl_t = sorted(t for t, g in by_t.items() if two_hands(g))
    # (a hook's double cut down as a V, one hand down-left, the other down-right, or up as one, is cut
    # one way too: the ending gave way to it; until 1.9.0 only cuts all alike counted, and such an
    # ending's arc from the hook was judged as covering a fifth of it)
    same_way = [t for t in dbl_t if one_way(by_t[t]) or all(n.d in (1, 6, 7) for n in by_t[t])
                or all(n.d in (0, 4, 5) for n in by_t[t])]
    end_from, end_reach = {}, []
    for p0, p1 in end_arcs:
        g = [t for t in same_way if p0 - P.ENDING_GIVE_MAX_S <= t < p1 - 0.4]
        g += [t for t in dbl_t if p0 - P.ENDING_GIVE_MAX_S <= t < p0 - 0.15 and t not in g
              and any(abs(th - t) < 0.02 for th, _, _ in arcs)]
        # (an arc from the last of them, before the ending, running on over it to where its singing stops
        # is its one arc: the ending gave way to that double, whatever else starts at its start, as the other
        # hand's flow arc from its block there, elements.connector_arcs. Until 1.9.1 any arc there made the
        # ending its own, and the arc from the double was then judged as a hook word's)
        gave = bool(g) and any(abs(th - max(g)) < 0.02 and th < p0 - ENDING_OWN_LEAD_S and tt >= p1 - 0.35
                               for th, _, tt in arcs)
        own = not gave and any(p0 - ENDING_OWN_LEAD_S <= th <= p0 + 0.26 for th, _, _ in arcs)
        end_from[p0] = max(g) if g and not own else p0
        end_reach.append((min([p0] + g) if g and not own else p0, p1))

    def misfit(th, c, tt, why, **kw):
        issues["arcs that do not fit the voice"].append(_item(f"{mmss(th)}-{mmss(tt)} {'LR'[c]}: {why}", th, tt, c=c, **kw))

    def onto_count(th, tt) -> bool:
        """The build cut this arc short on a two-hand count of a dance danced on its words (placement.cut_onto_count,
        its record): its early landing is by design."""
        for r0, r1, r2 in record.get("onto_count", []):
            if abs(r0 - th) < 0.05 and abs(r1 - tt) < 0.05:
                by_design.append(f"{mmss(th)}-{mmss(tt)} arc landing on a count of a dance danced on its words (the "
                                 f"singing goes on to {mmss(r2)})")
                return True
        return False

    hand_t = {c: sorted(n.t for n in notes if n.c == c) for c in (0, 1)}

    def flow_arc(th, c, tt) -> bool:
        """A flow arc (elements.connector_arcs): from a block to that hand's next block, cut the other
        way, 0.4-2.4 s, the voice singing through it (or a lead holding its note outside the lines)."""
        if not 0.38 <= tt - th <= 2.45:
            return False
        head = next((n for n in notes if n.c == c and abs(n.t - th) < 0.02), None)
        tail = next((n for n in notes if n.c == c and abs(n.t - tt) < 0.02), None)
        if head is None or tail is None or 8 in (head.d, tail.d) or any(th + 0.02 < t < tt - 0.02 for t in hand_t[c]):
            return False
        if E.swing_parity(c, head.d) == E.swing_parity(c, tail.d):
            return False
        return E.flow_fit(a, th, tt) >= E.CONNECT_FIT - 0.1    # (a little slack: timing fixes move blocks)

    for th, c, tt in arcs:
        if flow_arc(th, c, tt):
            continue
        if not any(l0 <= th <= l1 for l0, l1 in lines):
            ld = getattr(a, "lead", None)                   # (a lead instrument's held note or phrase: lead.py)
            if sung_share(voice, th, tt) < 0.3 and lyr and not (ld is not None and ld.on(th, tt) >= 0.5):
                misfit(th, c, tt, "between sung lines, over silence")
            continue                                        # (an instrumental part's arc)
        h = next((h for h in holds if -ARC_START_S <= h["t"] - th <= P.VOICE_WORD_LEAD_S + 0.01
                  or h["t"] - 0.05 <= th <= h["end"] - 0.2), None)
        # an arced burst's link (short, one syllable to the next): both ends on a syllable attack
        va = voice.a.onsets
        off = max(float(np.min(np.abs(va - th))), float(np.min(np.abs(va - tt)))) if len(va) else 0.0
        # from the hook's double a line's sung ending gave way to: to where the ending's singing stops
        ge = next(((p0, p1) for p0, p1 in end_arcs if end_from[p0] != p0 and abs(th - end_from[p0]) < 0.02), None)
        if ge is not None:
            if tt < ge[1] - 0.35 or tt > ge[1] + P.ARC_TAIL_SLACK_S + 0.02:
                misfit(th, c, tt, f"from the double the sung ending gave way to, but the ending runs to {mmss(ge[1])}",
                       end=ge[1], kind="ending")
            continue
        # inside a line's sung ending ("sa varun, oh-ooh"): ONE arc, from the ending's arc point (an
        # exclamation's first syllable, or the held word) to where the singing stops; from as early before it
        # as an ending's own arc starts (ENDING_OWN_LEAD_S: its head on the beat before a first syllable sung a
        # little late. Until 1.9.0 from 0.1 s here, and such an arc 0.12 s before was "no held note there")
        st = next(((r[0]["t"], r[-1]["end"]) for r in phrases if r[0]["t"] - ENDING_OWN_LEAD_S <= th <= r[-1]["end"]), None)
        if st is not None:
            pt = next((p0 for p0, p1 in end_arcs if st[0] - 0.01 <= p0 <= st[1]), None)
            if pt is None or not (pt - ENDING_OWN_LEAD_S <= th <= pt + 0.26):
                misfit(th, c, tt, f"in a sung ending but not from its start ({mmss(pt) if pt else '-'})")
            elif tt < st[1] - 0.35 or tt > st[1] + P.ARC_TAIL_SLACK_S + 0.02:
                misfit(th, c, tt, f"the sung ending runs to {mmss(st[1])}", end=st[1], kind="ending")
            continue
        # a word sung twice (a pair of doubles, each saber's block linked to its next): both ends on a sound
        if any(o[1] != c and abs(o[0] - th) < 0.02 and abs(o[2] - tt) < 0.02 for o in arcs):
            far = max(float(np.min(np.abs(sounds - th))), float(np.min(np.abs(sounds - tt))))
            if far > OFF_S:
                issues["arcs that do not fit the voice"].append(_item(f"{mmss(th)}-{mmss(tt)} word pair off the sound", th, tt, c=c))
            continue
        # an arced burst's link (one saber's block on each syllable of a run, "ku-u-u-u", a hook word's
        # too, each linked to the next): judged as a burst, below, not as one arc over the whole word
        linked = any(abs(o[0] - tt) < 0.02 or abs(o[2] - th) < 0.02 for o in arcs if o != (th, c, tt) and o[1] == c)
        burst = tt - th <= 0.55 and linked
        # a hook word sung on from its double ("Go!", "ka-lin-dooor"): to where it stops (an arc
        # from a double where the lyrics sing a hook word or a shout: a double alone is no hook, a
        # held note may start on any strong hit)
        at_hook = not burst and (any(abs(th - he) <= 1.5 for he in ctx.hook_est)   # (a lyric estimate: up to a second or so off)
                                 or in_hook_line(th, lyr, a.hook_words))           # (... or further, in a long line)
        # (from a double; or from a single block where no held note starts: a hook's double made a
        # single where the level was too busy for two)
        dbl_at = two_hands(by_t.get(round(th, 3), [])) or any(abs(t - th) < 0.02 and two_hands(g) for t, g in by_t.items())
        hw = P.hook_word_spans(a, [th]) if at_hook and (dbl_at or h is None) else []
        # (a hook word's arc reaches the word: one that ends before the word is sung, a burst's
        # link over an instrument's run left in the voice stem right before the first word, or an
        # arc over the silence before it, is no hook word's arc)
        att = P.word_attack(a, th) if at_hook and (dbl_at or h is None) else None
        if hw and att is not None and att > tt:
            hw = []
        if hw:
            # (as the song builder lands it, up to 0.32 s early, with the same 20 ms of slack as the late side:
            # the word's end measured on the song's own audio can come a little later than in the build)
            if not (hw[0]["t1"] - 0.32 - 0.02 <= tt <= hw[0]["t1"] + P.ARC_TAIL_SLACK_S + 0.02) \
                    and not (tt < hw[0]["t1"] and onto_count(th, tt)):
                misfit(th, c, tt, f"hook word sung to {mmss(hw[0]['t1'])}", end=hw[0]["t1"], kind="hook")
            continue
        if tt - th <= 0.55 and (linked or off <= OFF_S):
            if off > OFF_S:
                issues["arcs that do not fit the voice"].append(_item(f"{mmss(th)}-{mmss(tt)} burst link off the syllables", th, tt, c=c))
            elif sung_share(voice, th, tt) < ARC_SUNG:
                issues["arcs that do not fit the voice"].append(_item(f"{mmss(th)}-{mmss(tt)} burst link over silence", th, tt, c=c))
            continue
        if h is None:
            misfit(th, c, tt, f"{'over silence, ' if sung_share(voice, th, tt) < 0.3 else ''}ends before the hook word "
                              f"is sung ({mmss(att)})" if att is not None and att > tt else "no held note there")
            continue
        why = []
        if h["t"] - th > ARC_START_S and sung_share(voice, th, h["t"]) < ARC_SUNG:
            why.append(f"starts {h['t'] - th:.2f} s before the note, over no singing")
        if th - h["t"] > ARC_START_S:
            why.append(f"starts {th - h['t']:.2f} s late")
        if sung_share(voice, th, min(tt, h["end"])) < ARC_SUNG:
            why.append("the voice is mostly silent under it")
        if tt < h["end"] - ARC_END_EARLY_S and not any(abs(o[0] - tt) < 0.02 for o in arcs if o != (th, c, tt)) \
                and not onto_count(th, tt):
            # (an arc landing where another starts, a hook word's or a sung ending's, the note sung on into
            # that word: the singing goes on along it; or on a dance's count, cut short there by the build)
            why.append(f"lands {h['end'] - tt:.2f} s before the note ends")
        if tt > h["end"] + P.ARC_TAIL_SLACK_S + 0.02:
            why.append(f"runs {tt - h['end']:.2f} s past the note")
        nxt = [x for x in voice.a.onsets if x >= h["end"] - 0.05]
        if nxt and tt > min(nxt) + 0.15 + 0.02:
            why.append(f"runs on over the next syllable ({mmss(min(nxt))})")
        if why:
            misfit(th, c, tt, "; ".join(why), end=h["end"], kind="held")
    # held notes the level follows (long enough, or the hook's) with no arc on them
    cap = int(round(P.VOICE_ARCS_PER_MIN[d] * max(0.5, a.duration / 60.0)))
    had, saved = hasattr(a, "phrase_stretches"), getattr(a, "phrase_stretches", None)
    a.phrase_stretches = [(r[0]["t"], r[-1]["end"]) for r in phrases]   # (a sung ending's held notes: in its chain)
    try:
        spans = P.voice_spans(a, d, every=True)[:cap]       # (those the level would follow)
    finally:
        if had:
            a.phrase_stretches = saved
        else:                                           # (never set: left unset, as it was; until 1.9.1 set to
            del a.phrase_stretches                      # None, which a build after it took for a list of stretches)
    dbls = [t for t, g in by_t.items() if two_hands(g)]
    for sp in spans:
        if not any(l0 <= sp["t0"] <= l1 for l0, l1 in lines):
            continue
        if d == "Easy" and sp.get("shout"):
            continue                                        # (Easy: the shout is its down double, no arc)
        if not any(-P.VOICE_WORD_LEAD_S - 0.01 <= th - sp["t0"] <= ARC_START_S
                   or min(tt, sp["t1"]) - max(th, sp["t0"]) >= 0.5 * (sp["t1"] - sp["t0"])   # (covered by an arc)
                   for th, _, tt in arcs):
            if sum(1 for t in dbls if abs(t - sp["t0"]) <= 0.6) >= 2 or any(0.12 < abs(t - sp["t0"]) <= 0.35 for t in dbls):
                by_design.append(f"{mmss(sp['t0'])} held note among powerful doubles (both hands busy)")
            elif not ctx.landable(sp["t1"]):
                by_design.append(f"{mmss(sp['t0'])} held note where nothing sounds in time as it ends (no block to land on)")
            elif any(abs(p0 - sp["t0"]) < 0.05 for p0, _ in record.get("past_budget", [])):
                by_design.append(f"{mmss(sp['t0'])} held note past the level's budget of voice arcs (its hook words and "
                                 f"sung endings took it first)")
            elif recorded("into_double", sp["t0"], sp["t1"], "held"):
                by_design.append(f"{mmss(sp['t0'])} held note sung into a powerful double (an arc over it would take the "
                                 f"double's down cut)")
            elif danced(sp["t0"], sp["t1"], "held"):
                by_design.append(f"{mmss(sp['t0'])} held note under the counts of a dance danced on its words")
            elif no_way(sp["t0"], sp["t1"], "held"):
                by_design.append(f"{mmss(sp['t0'])} held note the build found no arc for ({no_way(sp['t0'], sp['t1'], 'held')})")
            else:
                issues["held notes with no arc"].append(_item(f"{mmss(sp['t0'])}-{mmss(sp['t1'])}", sp["t0"], sp["t1"]))
    # a line's sung ending ("sa varun, oh-ooh"): arcs over most of it (from Normal up)
    if d != "Easy":
        for s0, s1 in end_arcs:
            e0 = end_from[s0]                               # (where its arc starts: on a hook it gave way to)
            c0 = max(s0, e0)
            covered = _union_len([(max(c0, th), min(s1, tt)) for th, _, tt in arcs])   # (two hands' arcs side by side
            # count once: until 1.9.0 they were added, an ending covered 40% by both read 80%, as covered)
            # (how far the arcs over it reach: one that covers it from before its start counts too, as one
            # whose head the timing put on the beat before its first syllable; until 1.9.0 only those starting
            # ENDING_OWN_LEAD_S before it or later, an ending covered 92% by an arc from 0.16 s before read "to -")
            reach = max((tt for th, _, tt in arcs if th <= s1 and tt >= c0), default=0.0)
            if covered < 0.75 * (s1 - c0) or reach < s1 - 0.35:
                if by_t and s0 <= max(by_t) <= s1 + 0.3:
                    by_design.append(f"{mmss(s0)} sung ending over the level's last block (the song ends there)")
                    continue
                if danced(s0, s1, "ending"):
                    by_design.append(f"{mmss(s0)} sung ending under the counts of a dance danced on its words")
                    continue
                if recorded("into_double", s0, s1, "ending"):
                    by_design.append(f"{mmss(s0)} sung ending into a powerful double (its arc would take the double's "
                                     f"down cut)")
                    continue
                if no_way(s0, s1, "ending"):
                    by_design.append(f"{mmss(s0)} sung ending the build found no arc for ({no_way(s0, s1, 'ending')})")
                    continue
                issues["sung line endings with no arcs"].append(
                    _item(f"{mmss(s0)}-{mmss(s1)} (arcs over {covered / (s1 - c0):.0%} of it, to {mmss(reach) if reach else '-'})", s0, s1))
    # every hook word or shout the voice sings on from ("Go!", "ka-lin-dooor"): an arc from its
    # double, every time it comes (not inside a run of doubles); where the hook word is sung, by
    # its syllables in the line, and where each shout starts
    shouts = [vs for vs in (P._voice_start(a, t0) for t0, text, _ in lyr if len(WORD.findall(text)) == 1) if vs is not None]
    dbl = sorted(dbls)
    # (every hook is a powerful double, both hands cutting the same way: a syllable guess can fall
    # nearer a lighter double on the next line's first word (an echo word), and with no same-way
    # double near, the hook is elsewhere: no other double is it)
    same = [t for t in dbl if one_way(by_t[t])]
    if record.get("hooks") is not None:
        # (the hooks the build found, where it put their doubles, and the shouts: the lyrics' guesses
        # at the hook word, up to a second off, fell on a move's step cutting both hands one way too)
        est = [(h, -0.05, 0.05) for h in record["hooks"]] + [(vs, -0.7, 0.9) for vs in shouts]
    else:
        est = [(e, -0.7, 0.9) for e in list(P.hook_word_times(lyr, a.hook_words)) + shouts]
    cand = sorted({min(near, key=lambda u: abs(u - e)) for e, lo, hi in est
                   for near in [[u for u in same if lo <= u - e <= hi]] if near})
    # (not in a run of doubles: the level's, or the hook's run the build planned, its syllables chanted on doubles,
    # where one came out with no double, the hands not free that soon after the one before. Until 1.9.0 the first
    # of such a run then read as a lone hook, and an arc was wanted from it)
    run_ = dbl + list(record.get("hooks") or [])
    cand = [t for t in cand if not any(0.05 < abs(u - t) < 0.6 for u in run_)]
    for sp in (P.hook_word_spans(a, cand) if d != "Easy" else []):     # (Easy: few arcs)
        if not any(abs(th - sp["t0"]) < 0.03 for th, _, _ in arcs):
            if P.hook_in_ending(sp["t0"], sp["t1"], end_reach):
                by_design.append(f"{mmss(sp['t0'])} hook word sung on into a line's sung ending (its arc follows the singing)")
            elif not ctx.landable(sp["t1"]):
                by_design.append(f"{mmss(sp['t0'])} hook word held where nothing sounds in time as it ends (no block to land on)")
            elif danced(sp["t0"], sp["t1"], "hook"):
                by_design.append(f"{mmss(sp['t0'])} hook word held under the counts of a dance danced on its words")
            elif recorded("into_double", sp["t0"], sp["t1"], "hook"):
                by_design.append(f"{mmss(sp['t0'])} hook word held into a powerful double (its arc would take the "
                                 f"double's down cut)")
            elif no_way(sp["t0"], sp["t1"], "hook"):
                by_design.append(f"{mmss(sp['t0'])} hook word the build found no arc for ({no_way(sp['t0'], sp['t1'], 'hook')})")
            else:
                issues["hook words sung on with no arc"].append(_item(f"{mmss(sp['t0'])}-{mmss(sp['t1'])}", sp["t0"], sp["t1"]))
    # shouts
    for t0, text, _ in lyr:
        if len(WORD.findall(text)) != 1:
            continue
        vs = P._voice_start(a, t0)
        if vs is None:
            continue
        hit = [g for t, g in by_t.items() if -0.2 <= t - vs <= 0.08 and two_hands(g)]
        if not hit or not any(all(n.d in (1, 6, 7) for n in g) for g in hit):
            issues["shouts with no down double"].append(_item(f"{mmss(vs)} \"{text}\"", vs))
    return issues, by_design


def level_arcs(song, lv) -> list[tuple[float, int, float]]:
    """(head s, colour, tail s) of a level's arcs, on its own timeline (tempo changes included)."""
    return [(song.beat_to_sec(hb, lv.bpm_changes), c, song.beat_to_sec(tb, lv.bpm_changes))
            for hb, c, tb in (arc_ends(lv.raw) if lv.raw else [])]


def audit(folder: Path, levels: list[str] | None = None, show_all: bool = False, source: Path | None = None,
          as_json: bool = False) -> int:
    song = load_song(folder)
    ctx = song_context(folder, song, source)
    total = 0
    out = {"song": song.folder.name, "voice": ctx.voice is not None, "levels": {}, "shift_s": audio_shift(folder)}
    if not as_json:
        print(f"{song.title} - sync audit" + ("" if ctx.voice else " (no separated voice: block timing only)"))
        if shift_note(folder):
            print(f"({shift_note(folder)})")
    for lv in song.levels:
        d = lv.difficulty
        if levels and d not in levels:
            continue
        arcs = level_arcs(song, lv)
        # (a One Saber level: its blocks' timing only; the voice's rules are a two-hand level's, and no fixer
        # follows the voice in it. Until 1.9.1 each of its shouts was an item, a down double being two hands')
        one = lv.characteristic == "OneSaber"
        issues, by_design = level_items(ctx, lv.notes, arcs, d, level_record(ctx, lv), voice_rules=not one)
        n_issues = sum(len(v) for v in issues.values())
        total += n_issues
        out["levels"][f"{lv.characteristic}/{d}"] = {"items": n_issues, "issues": issues, "by_design": by_design}
        if as_json:
            continue
        name = d if lv.characteristic == "Standard" else f"{lv.characteristic} {d}"
        print(f"\n== {name}: {len({round(n.t, 3) for n in lv.notes})} block moments, {len(arcs)} arcs - {n_issues} items"
              + (" (block timing only: the voice's rules are a two-hand level's)" if one and ctx.voice else ""))
        for x in by_design:
            print(f"  (by design) {x}")
        for k, v in issues.items():
            if v:
                print(f"  {k}: {len(v)}")
                for x in (v if show_all else v[:10]):
                    print(f"    {x['text']}")
                if not show_all and len(v) > 10:
                    print(f"    ... {len(v) - 10} more (--all)")
    if as_json:
        print(json.dumps(out, indent=1))
    return total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("--levels")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--source", help="the recording the song was made from (mp3 etc.): its hits are measured")
    ap.add_argument("--json", action="store_true", help="every item as data (times in seconds)")
    args = ap.parse_args(argv)
    try:                                                # ("Expert+" as the game names it, or ExpertPlus)
        levels = level_names(args.levels) if args.levels else None
    except ValueError as e:
        ap.error(str(e))
    n = audit(Path(args.song), levels, args.all, Path(args.source) if args.source else None, args.json)
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
