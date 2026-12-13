"""Second-by-second sync audit of a generated song: every block, double and arc against the music
and the separated voice.

    python scripts/audit.py "<song folder>" [--levels Hard,Expert] [--all] [--source <mp3>] [--json]

Needs the song's voice separated already (create_song.py does it when Demucs is installed;
nothing is separated here) and, for the voice checks, its timed lyrics (.bsmapper/lyrics.lrc).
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
Exit code 1 when anything is listed. --all lists every item, not only the first ten of each.
The song builder and fix_arcs.py use the same checks (level_items) on levels in memory.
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
from bsmap import arc_ends, load_song  # noqa: E402

OFF_S = 0.05            # a block this far from every sound is off
ARC_START_S = 0.12      # an arc starts this close to its held note (or on the hook's hit up to VOICE_WORD_LEAD_S before)
ARC_SUNG = 0.6          # ... the voice sings at least this share of the time from its start to the note's end
ARC_END_EARLY_S = 0.15  # ... and it lands no earlier than this before the note ends
KINDS = ("blocks off any sound", "doubles off any sound", "arcs that do not fit the voice", "held notes with no arc",
         "sung line endings with no arcs", "hook words sung on with no arc", "shouts with no down double")
WORD = re.compile(r"[^\W_]+")


def mmss(t: float) -> str:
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
    the timed lyrics only place a word by its syllables in the line, which in a long line ("we
    twirl and we glide all night long, Captain Moonbeam") can be two seconds off, so the line
    itself is the test."""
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
        part_on = getattr(music, "part_onsets", None) if music is not None else None   # (the parts' buried hits: timing.py)
        self.sounds = np.array(sorted(set(np.round(np.concatenate([a.onsets, voice.a.onsets if voice else [],
                                                                    part_on if part_on is not None else []]), 4))))
        self.lines = [(t0 - 0.5, t1 + 0.5) for t0, _, t1 in lyr]
        self.hook_est = P.hook_word_times(lyr, a.hook_words) + [t0 for t0, text, _ in lyr if len(WORD.findall(text)) == 1]
        if voice is not None:
            self.phrases = P.line_end_phrases(a)
            self.end_arcs = P.line_end_arcs(a)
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
    a.voice, a.lyrics = voice, CS.song_lyrics(folder) or []
    CS.unwritten_singing(a)
    lyr = a.lyrics
    a.parts = vocals.parts(source or path) if voice else None   # (the held-lead measure of flow arcs)
    import lead as LD
    a.instrumental = CS.song_instrumental(folder)            # (made with --instrumental)
    a.lead = LD.lead_line(a) if a.parts else None            # (a lead instrument's line where nobody sings)
    a.hook_words = CS.hook_words(title, lyr)                 # (as the generator picks them)
    # (the hits of the separated parts the mix buries are sounds too, as check.py hears them)
    parts = a.parts or vocals.cached_parts(source or path) or (vocals.cached_parts(path) if source else None)
    music = TM.Music(a, voice.a if voice else None, parts)
    return Context(a, voice, lyr, music, TM.Grid(music, song.bpm), TM.spb_of(song))


def _item(text: str, t0: float, t1: float | None = None, **kw) -> dict:
    return {"text": text, "t0": round(float(t0), 3), "t1": round(float(t1 if t1 is not None else t0), 3), **kw}


def level_items(ctx: Context, notes: list, arcs: list, d: str) -> tuple[dict, list]:
    """The audit of one level: ({kind: [item]}, [by-design notes]). notes: the level's blocks (with
    .t in seconds); arcs: (head s, colour, tail s). An item is {"text", "t0", "t1", ...}: for a
    missing arc the stretch it should cover; for an arc that does not fit, the arc (and "c")."""
    a, voice, lyr, lines, sounds = ctx.a, ctx.voice, ctx.lyr, ctx.lines, ctx.sounds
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
            key = "doubles off any sound" if len(g) == 2 else "blocks off any sound"
            issues[key].append(_item(f"{mmss(t)} ({dist * 1000:.0f} ms from a sound)", t))
    if not voice:
        return issues, by_design
    holds = voice.holds
    phrases, end_arcs = ctx.phrases, ctx.end_arcs

    def misfit(th, c, tt, why, **kw):
        issues["arcs that do not fit the voice"].append(_item(f"{mmss(th)}-{mmss(tt)} {'LR'[c]}: {why}", th, tt, c=c, **kw))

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
        # inside a line's sung ending ("my way, oh-ooh"): ONE arc, from the ending's arc point (an
        # exclamation's first syllable, or the held word) to where the singing stops
        st = next(((r[0]["t"], r[-1]["end"]) for r in phrases if r[0]["t"] - 0.1 <= th <= r[-1]["end"]), None)
        if st is not None:
            pt = next((p0 for p0, p1 in end_arcs if st[0] - 0.01 <= p0 <= st[1]), None)
            if pt is None or not (pt - 0.15 <= th <= pt + 0.26):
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
        # a hook word sung on from its double ("Go!", "to-mor-rooow"): to where it stops (an arc
        # from a double where the lyrics sing a hook word or a shout: a double alone is no hook, a
        # held note may start on any strong hit)
        at_hook = (any(abs(th - he) <= 1.5 for he in ctx.hook_est)      # (a lyric estimate: up to a second or so off)
                   or in_hook_line(th, lyr, a.hook_words))              # (... or further, in a long line)
        # (from a double; or from a single block where no held note starts: a hook's double made a
        # single where the level was too busy for two)
        dbl_at = len(by_t.get(round(th, 3), [])) == 2 or any(abs(t - th) < 0.02 and len(g) == 2 for t, g in by_t.items())
        hw = P.hook_word_spans(a, [th]) if at_hook and (dbl_at or h is None) else []
        # (a hook word's arc reaches the word: one that ends before the word is sung, a burst's
        # link over an instrument's run left in the voice stem right before the first word, or an
        # arc over the silence before it, is no hook word's arc)
        att = P.word_attack(a, th) if at_hook and (dbl_at or h is None) else None
        if hw and att is not None and att > tt:
            hw = []
        if hw:
            if not (hw[0]["t1"] - 0.32 <= tt <= hw[0]["t1"] + P.ARC_TAIL_SLACK_S + 0.02):
                misfit(th, c, tt, f"hook word sung to {mmss(hw[0]['t1'])}", end=hw[0]["t1"], kind="hook")
            continue
        linked = any(abs(o[0] - tt) < 0.02 or abs(o[2] - th) < 0.02 for o in arcs if o != (th, c, tt) and o[1] == c)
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
        if tt < h["end"] - ARC_END_EARLY_S:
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
    saved = getattr(a, "phrase_stretches", None)
    a.phrase_stretches = [(r[0]["t"], r[-1]["end"]) for r in phrases]   # (a sung ending's held notes: in its chain)
    try:
        spans = P.voice_spans(a, d, every=True)[:cap]       # (those the level would follow)
    finally:
        a.phrase_stretches = saved
    dbls = [t for t, g in by_t.items() if len(g) == 2]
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
            else:
                issues["held notes with no arc"].append(_item(f"{mmss(sp['t0'])}-{mmss(sp['t1'])}", sp["t0"], sp["t1"]))
    # a line's sung ending ("my way, oh-ooh"): arcs over most of it (from Normal up)
    if d != "Easy":
        for s0, s1 in end_arcs:
            covered = sum(max(0.0, min(s1, tt) - max(s0, th)) for th, _, tt in arcs)
            reach = max((tt for th, _, tt in arcs if s0 - 0.1 <= th <= s1), default=0.0)
            if covered < 0.75 * (s1 - s0) or reach < s1 - 0.35:
                if by_t and s0 <= max(by_t) <= s1 + 0.3:
                    by_design.append(f"{mmss(s0)} sung ending over the song's final hit (the finale)")
                    continue
                issues["sung line endings with no arcs"].append(
                    _item(f"{mmss(s0)}-{mmss(s1)} (arcs over {covered / (s1 - s0):.0%} of it, to {mmss(reach) if reach else '-'})", s0, s1))
    # every hook word or shout the voice sings on from ("Go!", "to-mor-rooow"): an arc from its
    # double, every time it comes (not inside a run of doubles); where the hook word is sung, by
    # its syllables in the line, and where each shout starts
    est = list(P.hook_word_times(lyr, a.hook_words)) + [vs for vs in (P._voice_start(a, t0) for t0, text, _ in lyr
                                                                      if len(WORD.findall(text)) == 1) if vs is not None]
    dbl = sorted(dbls)
    # (every hook is a powerful double, both hands cutting the same way: a syllable guess can fall
    # nearer a lighter double on the next line's first word (an echo word), and with no same-way
    # double near, the hook is elsewhere: no other double is it)
    same = [t for t in dbl if {n.c for n in by_t[t]} == {0, 1} and by_t[t][0].d == by_t[t][1].d]
    cand = sorted({min(near, key=lambda u: abs(u - e)) for e in est
                   for near in [[u for u in same if -0.7 <= u - e <= 0.9]] if near})
    cand = [t for t in cand if not any(0.05 < abs(u - t) < 0.6 for u in dbl)]    # (not in a run of doubles)
    for sp in (P.hook_word_spans(a, cand) if d != "Easy" else []):     # (Easy: few arcs)
        if not any(abs(th - sp["t0"]) < 0.03 for th, _, _ in arcs):
            if P.hook_in_ending(sp["t0"], sp["t1"], end_arcs):
                by_design.append(f"{mmss(sp['t0'])} hook word sung on into a line's sung ending (its arc follows the singing)")
            elif not ctx.landable(sp["t1"]):
                by_design.append(f"{mmss(sp['t0'])} hook word held where nothing sounds in time as it ends (no block to land on)")
            else:
                issues["hook words sung on with no arc"].append(_item(f"{mmss(sp['t0'])}-{mmss(sp['t1'])}", sp["t0"], sp["t1"]))
    # shouts
    for t0, text, _ in lyr:
        if len(WORD.findall(text)) != 1:
            continue
        vs = P._voice_start(a, t0)
        if vs is None:
            continue
        hit = [g for t, g in by_t.items() if -0.2 <= t - vs <= 0.08 and len(g) == 2]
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
    out = {"song": song.folder.name, "voice": ctx.voice is not None, "levels": {}}
    if not as_json:
        print(f"{song.title} - sync audit" + ("" if ctx.voice else " (no separated voice: block timing only)"))
    for lv in song.levels:
        d = lv.difficulty
        if levels and d not in levels:
            continue
        arcs = level_arcs(song, lv)
        issues, by_design = level_items(ctx, lv.notes, arcs, d)
        n_issues = sum(len(v) for v in issues.values())
        total += n_issues
        out["levels"][f"{lv.characteristic}/{d}"] = {"items": n_issues, "issues": issues, "by_design": by_design}
        if as_json:
            continue
        print(f"\n== {d}: {len({round(n.t, 3) for n in lv.notes})} block moments, {len(arcs)} arcs - {n_issues} items")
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
    n = audit(Path(args.song), args.levels.split(",") if args.levels else None, args.all,
              Path(args.source) if args.source else None, args.json)
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
