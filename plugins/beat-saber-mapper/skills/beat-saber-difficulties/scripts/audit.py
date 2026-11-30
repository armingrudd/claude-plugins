"""Second-by-second sync audit of a generated song: every cube, double and arc against the music
and the separated voice.

    python scripts/audit.py "<song folder>" [--levels Hard,Expert] [--all]

Needs the song's voice separated already (create_song.py does it when Demucs is installed;
nothing is separated here) and, for the voice checks, its timed lyrics (.bsmapper/lyrics.lrc).
For each level it lists:
  - cubes off any sound: a cube moment more than 50 ms from a hit in the mix or a syllable
    attack of the voice (a double: called out on its own);
  - arcs that do not fit the voice: an arc in a sung line must start where a held note starts
    (or on the hook's hit the word is sung on from), run while the voice sings, and land as the
    note ends;
  - held notes with no arc (those the level would follow: long enough for it, or the hook's);
  - shouted one-word lines ("Go!") not hit by a down double where the voice shouts them.
Exit code 1 when anything is listed. --all lists every item, not only the first ten of each."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np

import audio as A  # noqa: E402
import placement as P  # noqa: E402
import vocals  # noqa: E402
from bsmap import arc_ends, load_song  # noqa: E402

OFF_S = 0.05            # a cube this far from every sound is off
ARC_START_S = 0.12      # an arc starts this close to its held note (or on the hook's hit up to VOICE_WORD_LEAD_S before)
ARC_SUNG = 0.6          # ... the voice sings at least this share of the time from its start to the note's end
ARC_END_EARLY_S = 0.15  # ... and it lands no earlier than this before the note ends


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def read_lrc(path: Path) -> list:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", line)
        if m:
            out.append((int(m.group(1)) * 60 + float(m.group(2)), m.group(3).strip()))
    return [(t, x, (out[i + 1][0] if i + 1 < len(out) else t + 4.0)) for i, (t, x) in enumerate(out) if x]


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
    return bool(hooks) and any(t0 - 0.5 <= t <= t1 + 0.5 and any(P._is_hook(w, hooks) for w in re.findall(r"[^\W_]+", text.lower()))
                               for t0, text, t1 in lyr)


def audit(folder: Path, levels: list[str] | None = None, show_all: bool = False, source: Path | None = None) -> int:
    song = load_song(folder)
    path = folder / song.song_file
    # the recording the song was made from when given: converting it for the game (song.egg)
    # changes which hits a detector finds a little, not when they sound
    a = A.analyze(source or path)
    stem = vocals.cached_stem(source or path) or vocals.cached_stem(path)
    voice = vocals.Voice(stem) if stem else None
    if voice:
        voice.split_holds(a.onsets)                          # (as the generator does)
    sounds = np.array(sorted(set(np.round(np.concatenate([a.onsets, voice.a.onsets if voice else []]), 4))))
    lrc = folder / ".bsmapper" / "lyrics.lrc"
    lyr = read_lrc(lrc) if lrc.exists() else []
    a.voice, a.lyrics = voice, lyr
    a.hook_words = set()
    title = (song.info.get("_songName") or song.info.get("song", {}).get("title") or song.title or "").lower()
    import create_song as CS
    a.hook_words = CS.hook_words(title, lyr)                 # (as the generator picks them)
    # (an arc lands on a cube, and a cube needs a sound under it: where nothing sounds as a held
    # note ends, it gets no arc by design)
    landable = lambda t1: bool(len(sounds)) and bool(np.any((sounds >= t1 - 0.32) & (sounds <= t1 + 0.42)))
    hook_est = P.hook_word_times(lyr, a.hook_words) + [t0 for t0, text, _ in lyr if len(re.findall(r"[^\W_]+", text)) == 1]
    lines = [(t0 - 0.5, t1 + 0.5) for t0, _, t1 in lyr]
    rough = (getattr(voice, "rough", None) or voice.notes) if voice else []
    total = 0
    print(f"{song.title} - sync audit" + ("" if voice else " (no separated voice: cube timing only)"))
    for lv in song.levels:
        d = lv.difficulty
        if levels and d not in levels:
            continue
        issues: dict[str, list[str]] = {"cubes off any sound": [], "doubles off any sound": [],
                                         "arcs that do not fit the voice": [], "held notes with no arc": [],
                                         "sung line endings with no arcs": [], "hook words sung on with no arc": [],
                                         "shouts not hit by a down double": []}
        by_design: list[str] = []
        by_t: dict = {}
        for n in lv.notes:
            by_t.setdefault(round(n.t, 3), []).append(n)
        for t, g in sorted(by_t.items()):
            dist = float(np.min(np.abs(sounds - t))) if len(sounds) else 0.0
            if dist > OFF_S:
                key = "doubles off any sound" if len(g) == 2 else "cubes off any sound"
                issues[key].append(f"{mmss(t)} ({dist * 1000:.0f} ms from a sound)")
        sec = 60.0 / song.bpm
        arcs = [(hb * sec, c, tb * sec) for hb, c, tb in (arc_ends(lv.raw) if lv.raw else [])]
        if voice:
            holds = voice.holds
            phrases = P.line_end_phrases(a)
            end_arcs = P.line_end_arcs(a)
            for th, c, tt in arcs:
                if not any(l0 <= th <= l1 for l0, l1 in lines):
                    if sung_share(voice, th, tt) < 0.3 and lyr:
                        issues["arcs that do not fit the voice"].append(f"{mmss(th)}-{mmss(tt)} {'LR'[c]}: between sung lines, over silence")
                    continue                                    # (an instrumental part's arc)
                h = next((h for h in holds if -ARC_START_S <= h["t"] - th <= P.VOICE_WORD_LEAD_S + 0.01
                          or h["t"] - 0.05 <= th <= h["end"] - 0.2), None)
                # an arced burst's link (short, one syllable to the next): both ends on a syllable
                # attack of the voice
                va = voice.a.onsets
                off = max(float(np.min(np.abs(va - th))), float(np.min(np.abs(va - tt)))) if len(va) else 0.0
                # inside a line's sung ending ("my way, oh-ooh"): on a syllable's attack, over singing
                # inside a line's sung ending: ONE arc, from the ending's arc point (an exclamation's
                # first syllable, or the held word) to where the singing stops
                st = next(((r[0]["t"], r[-1]["end"]) for r in phrases if r[0]["t"] - 0.1 <= th <= r[-1]["end"]), None)
                if st is not None:
                    pt = next((p0 for p0, p1 in end_arcs if st[0] - 0.01 <= p0 <= st[1]), None)
                    if pt is None or not (pt - 0.15 <= th <= pt + 0.26):
                        issues["arcs that do not fit the voice"].append(
                            f"{mmss(th)}-{mmss(tt)} {'LR'[c]}: in a sung ending but not from its start ({mmss(pt) if pt else '-'})")
                    elif tt < st[1] - 0.35 or tt > st[1] + P.ARC_TAIL_SLACK_S + 0.02:
                        issues["arcs that do not fit the voice"].append(
                            f"{mmss(th)}-{mmss(tt)} {'LR'[c]}: the sung ending runs to {mmss(st[1])}")
                    continue
                # a word sung twice (a pair of doubles, each saber's cube linked to its next): both
                # ends on a sound
                if any(o[1] != c and abs(o[0] - th) < 0.02 and abs(o[2] - tt) < 0.02 for o in arcs):
                    far = max(float(np.min(np.abs(sounds - th))), float(np.min(np.abs(sounds - tt))))
                    if far > OFF_S:
                        issues["arcs that do not fit the voice"].append(f"{mmss(th)}-{mmss(tt)} word pair off the sound")
                    continue
                # a hook word sung on from its double ("Go!", "to-mor-rooow"): to where it stops
                # (an arc from a double where the lyrics sing a hook word or a shout: a double alone
                # is no hook, a held note may start on any strong hit)
                at_hook = (any(abs(th - h) <= 1.5 for h in hook_est)     # (a lyric estimate: up to a second or so off)
                           or in_hook_line(th, lyr, a.hook_words))      # (... or further, in a long line)
                # (from a double; or from a single cube where no held note starts: a hook's double
                # made a single where the level was too busy for two)
                dbl_at = len(by_t.get(round(th, 3), [])) == 2 or any(abs(t - th) < 0.02 and len(g) == 2 for t, g in by_t.items())
                hw = P.hook_word_spans(a, [th]) if at_hook and (dbl_at or h is None) else []
                if hw:
                    if not (hw[0]["t1"] - 0.32 <= tt <= hw[0]["t1"] + P.ARC_TAIL_SLACK_S + 0.02):
                        issues["arcs that do not fit the voice"].append(
                            f"{mmss(th)}-{mmss(tt)} {'LR'[c]}: hook word sung to {mmss(hw[0]['t1'])}")
                    continue
                linked = any(abs(o[0] - tt) < 0.02 or abs(o[2] - th) < 0.02 for o in arcs if o != (th, c, tt) and o[1] == c)
                if tt - th <= 0.55 and (linked or off <= OFF_S):
                    if off > OFF_S:
                        issues["arcs that do not fit the voice"].append(f"{mmss(th)}-{mmss(tt)} burst link off the syllables")
                    elif sung_share(voice, th, tt) < ARC_SUNG:
                        issues["arcs that do not fit the voice"].append(f"{mmss(th)}-{mmss(tt)} burst link over silence")
                    continue
                if h is None:
                    issues["arcs that do not fit the voice"].append(f"{mmss(th)}-{mmss(tt)} {'LR'[c]}: no held note there")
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
                    issues["arcs that do not fit the voice"].append(f"{mmss(th)}-{mmss(tt)} {'LR'[c]}: " + "; ".join(why))
            # held notes the level follows (long enough, or the hook's) with no arc on them
            cap = int(round(P.VOICE_ARCS_PER_MIN[d] * max(0.5, a.duration / 60.0)))
            a.phrase_stretches = [(r[0]["t"], r[-1]["end"]) for r in phrases]   # (a sung ending's held notes: in its chain)
            for sp in P.voice_spans(a, d, every=True)[:cap]:        # (those the level would follow)
                if not any(l0 <= sp["t0"] <= l1 for l0, l1 in lines):
                    continue
                if d == "Easy" and sp.get("shout"):
                    continue                                # (Easy: the shout is its down double, no arc)
                if not any(-P.VOICE_WORD_LEAD_S - 0.01 <= th - sp["t0"] <= ARC_START_S
                           or min(tt, sp["t1"]) - max(th, sp["t0"]) >= 0.5 * (sp["t1"] - sp["t0"])   # (covered by an arc)
                           for th, _, tt in arcs):
                    dbls = [t for t, g in by_t.items() if len(g) == 2]
                    if sum(1 for t in dbls if abs(t - sp["t0"]) <= 0.6) >= 2 or any(0.12 < abs(t - sp["t0"]) <= 0.35 for t in dbls):
                        by_design.append(f"{mmss(sp['t0'])} held note among powerful doubles (both hands busy)")
                    else:
                        if not landable(sp["t1"]):
                            by_design.append(f"{mmss(sp['t0'])} held note where nothing sounds as it ends (no cube to land on)")
                        else:
                            issues["held notes with no arc"].append(f"{mmss(sp['t0'])}-{mmss(sp['t1'])}")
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
                            f"{mmss(s0)}-{mmss(s1)} (arcs over {covered / (s1 - s0):.0%} of it, to {mmss(reach) if reach else '-'})")
            # every hook word or shout the voice sings on from ("Go!", "to-mor-rooow"): an arc
            # from its double, every time it comes (not inside a run of doubles)
            # (where the hook word is sung, by its syllables in the line, and where each shout starts)
            est = list(P.hook_word_times(lyr, a.hook_words)) + [vs for vs in (P._voice_start(a, t0) for t0, text, _ in lyr
                                                                              if len(re.findall(r"[^\W_]+", text)) == 1) if vs is not None]
            dbl = sorted(t for t, g in by_t.items() if len(g) == 2)
            # (every hook is a powerful double, both hands cutting the same way: a syllable guess
            # can fall nearer a lighter double on the next line's first word (an echo word),
            # and with no same-way double near, the hook is elsewhere: no other double is it)
            same = [t for t in dbl if {n.c for n in by_t[t]} == {0, 1} and by_t[t][0].d == by_t[t][1].d]
            cand = sorted({min(near, key=lambda u: abs(u - e)) for e in est
                           for near in [[u for u in same if -0.7 <= u - e <= 0.9]] if near})
            cand = [t for t in cand if not any(0.05 < abs(u - t) < 0.6 for u in dbl)]    # (not in a run of doubles)
            for sp in (P.hook_word_spans(a, cand) if d != "Easy" else []):     # (Easy: few arcs)
                if not any(abs(th - sp["t0"]) < 0.03 for th, _, _ in arcs):
                    if P.hook_in_ending(sp["t0"], sp["t1"], end_arcs):
                        by_design.append(f"{mmss(sp['t0'])} hook word sung on into a line's sung ending (its arc follows the singing)")
                        continue
                    if not landable(sp["t1"]):
                        by_design.append(f"{mmss(sp['t0'])} hook word held where nothing sounds as it ends (no cube to land on)")
                        continue
                    issues["hook words sung on with no arc"].append(f"{mmss(sp['t0'])}-{mmss(sp['t1'])}")
            # shouts
            for t0, text, _ in lyr:
                if len(re.findall(r"[^\W_]+", text)) != 1:
                    continue
                vs = P._voice_start(a, t0)
                if vs is None:
                    continue
                hit = [g for t, g in by_t.items() if -0.2 <= t - vs <= 0.08 and len(g) == 2]
                if not hit or not any(all(n.d in (1, 6, 7) for n in g) for g in hit):
                    issues["shouts not hit by a down double"].append(f"{mmss(vs)} \"{text}\"")
        n_issues = sum(len(v) for v in issues.values())
        total += n_issues
        print(f"\n== {d}: {len(by_t)} cube moments, {len(arcs)} arcs - {n_issues} items")
        for x in by_design:
            print(f"  (by design) {x}")
        for k, v in issues.items():
            if v:
                print(f"  {k}: {len(v)}")
                for x in (v if show_all else v[:10]):
                    print(f"    {x}")
                if not show_all and len(v) > 10:
                    print(f"    ... {len(v) - 10} more (--all)")
    return total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("--levels")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--source", help="the recording the song was made from (mp3 etc.): its hits are measured")
    args = ap.parse_args(argv)
    n = audit(Path(args.song), args.levels.split(",") if args.levels else None, args.all,
              Path(args.source) if args.source else None)
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
