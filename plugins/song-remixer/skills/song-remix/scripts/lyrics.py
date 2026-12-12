"""The sung lines: where each line of the song's synced lyrics really starts and ends in the separated
voice, on the original's beat grid, with the quietest point after it (where a passage of the voice can
be cut without cutting a word) and how often the line comes back (repeated lines are the chorus).

    python lyrics.py "<project>" --fetch [--artist A] [--title T]   (search lrclib.net)
    python lyrics.py "<project>" --lrc a.lrc [b.lrc ...]             (lyrics you have)
    python lyrics.py "<project>"                                     (the .lrc files in work/lyrics)
    python lyrics.py "<project>" --none                              (no lyrics: the voice's phrases)

--fetch asks lrclib.net, a free public lyrics database, for the song by artist and title only (nothing
else is sent) and saves every result with synced lyrics within 2 s of the song's length in work/lyrics.
With several candidates, each is scored on how well its line times sit on the voice's entries (also
with one constant shift of up to 3 s, used only when clearly better, and never one that takes the lines
opening a block off the voice's entries after a pause), and the best is used. In legato singing, where
each line runs into the next, a line starts after the breath before it and is cut in that breath.
Writes work/lines.json and prints the lines with their beats (k) and the analysis' section labels.
Needs analyze.py's work/analysis.json and separate.py's voice.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import tags as T  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

HOP_N = 220                 # the voice's level every 220 samples (5 ms)
HOP = HOP_N / C.SR          # one frame in seconds, exactly: frame j is at j * HOP (not 0.005: that drifts 0.2%)
UA = "song-remixer (Claude Code plugin; https://github.com/armingrudd/claude-plugins)"
LABEL_RE = re.compile(r"^\s*[\[(]?\s*(intro|verse|chorus|pre-?chorus|bridge|outro|hook|refrain|instrumental|interlude|solo)"
                      r"\b[^a-z]*(x\s*\d+)?\s*[\])]?\s*:?\s*$", re.I)


def parse_lrc(text: str) -> list[tuple[float, str]]:
    out = []
    for ln in text.splitlines():
        stamps = re.findall(r"\[(\d+):(\d+(?:\.\d+)?)\]", ln)
        words = re.sub(r"\[[^\]]*\]", "", ln).strip()
        if not stamps or not words or LABEL_RE.match(words):
            continue
        for m, s in stamps:
            out.append((int(m) * 60 + float(s), words))
    return sorted(out)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def fetch(artist: str, title: str, duration: float, dest: Path) -> list[Path]:
    """Search lrclib.net by artist and title; save results with synced lyrics near the song's length."""
    found, seen = [], set()
    tries = [(artist, T.main_title(title)), (artist, title)]
    first_artist = re.split(r"\s+(?:feat\.?|ft\.?|featuring|&|x)\s+|,", artist, flags=re.I)[0].strip()
    if first_artist and first_artist != artist:
        tries.append((first_artist, T.main_title(title)))
    for ar, ti in tries:
        q = urllib.parse.urlencode({"artist_name": ar, "track_name": ti})
        req = urllib.request.Request(f"https://lrclib.net/api/search?{q}", headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                res = json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"lrclib search failed ({type(e).__name__}: {e})")
            continue
        for it in res if isinstance(res, list) else []:
            if not it.get("syncedLyrics") or it.get("id") in seen:
                continue
            seen.add(it.get("id"))
            d = float(it.get("duration") or 0)
            found.append((abs(d - duration), it))
        if any(dd <= 2 for dd, _ in found):
            break
    near = [it for dd, it in found if dd <= 2] or [it for dd, it in sorted(found, key=lambda x: x[0]) if dd <= 10][:3]
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for it in near:
        p = dest / f"lrclib_{it['id']}.lrc"
        p.write_text(it["syncedLyrics"], encoding="utf-8")
        paths.append(p)
        print(f"  saved {p.name}: \"{it.get('trackName')}\" by {it.get('artistName')}, {it.get('duration')} s")
    if not found:
        print("  lrclib has no synced lyrics for it")
    elif not [1 for dd, _ in found if dd <= 2]:
        print("  (no result within 2 s of the song's length: the nearest are kept, check their timing)")
    return paths


class Voice:
    def __init__(self, v_mono):
        env = np.sqrt(np.maximum(uniform_filter1d(v_mono.astype(np.float64) ** 2, int(0.02 * C.SR)), 0))[::HOP_N]
        self.db = 20 * np.log10(env + 1e-9)
        act = self.db[self.db > -70]
        self.ref = float(np.percentile(act, 95)) if len(act) else -20.0
        self.on_th, self.off_th = self.ref - 22, self.ref - 32
        self.sm = uniform_filter1d(self.db, 12)
        # an 80 ms level: a breath between two lines is its lowest point, a consonant's short dip is not
        self.db80 = 10 * np.log10(uniform_filter1d(10 ** (self.db / 10), 16) + 1e-18)
        # where the voice comes in after 0.8 s or more of quiet (where a block of lines starts)
        q = int(0.8 / HOP)
        up = np.flatnonzero((self.db[1:] > self.on_th) & (self.db[:-1] <= self.on_th)) + 1
        self.entries = np.array([j * HOP for j in up if j >= q and self.db[j - q:j].max() <= self.on_th])

    def fr(self, t: float) -> int:
        return int(np.clip(round(t / HOP), 0, len(self.db) - 1))

    def entry_score(self, times) -> float:
        """How well these times sit where the voice comes in: louder just after than just before."""
        sc = []
        for t in times:
            a, b, c = self.fr(t - 0.5), self.fr(t - 0.1), self.fr(t + 0.5)
            if c <= b + 1 or b <= a:
                continue
            sc.append(np.clip(self.db[b:c].max() - self.db[a:b].mean(), 0, 30) / 30)
        return float(np.mean(sc)) if sc else 0.0

    def block_hits(self, times, starts) -> int:
        """How many of the lines `starts` (indexes into times) open on an entry of the voice: one coming in
        from 0.6 s before the line's time to 1 s after it."""
        if not len(self.entries):
            return 0
        return sum(bool(np.any((self.entries >= times[i] - 0.6) & (self.entries <= times[i] + 1.0))) for i in starts)

    def breath(self, t: float, lo: int = 0) -> int | None:
        """Legato singing (the voice never falls silent between this line and the one before): the line
        starts where the voice rises out of the breath before it, the lowest point of the 80 ms level from
        0.7 s before t to 0.5 s after. A breath is 3 dB or more under the singing before it (the last
        word's tail or the hall's echo can hold it up for half a second) and 8 dB or more under the line
        that rises out of it, within 0.6 s; the start is where the voice has risen 60% of the way.
        None when there is no such breath."""
        a, b = max(self.fr(t - 0.7), lo), self.fr(t + 0.5)
        if b - a < 8:
            return None
        j = a + int(np.argmin(self.db80[a:b]))
        w = int(0.6 / HOP)
        fall = self.db80[max(0, lo, j - w):j + 1].max() - self.db80[j]
        rise = self.db[j:j + w].max() - self.db80[j]
        if fall < 3.0 or rise < 8.0:
            return None
        return j + int(np.flatnonzero(self.db[j:j + w] > self.db80[j] + 0.6 * rise)[0])

    def onset(self, t: float, lo: int = 0) -> tuple[int, bool]:
        """Where the line timed at t comes in: the voice rising within 0.8 s of t (lo: the frame it cannot
        be before, just after the line before it starts). A rise is 8 dB or more within 0.15 s: the tail
        of the line before, dying away around the threshold, crosses it too (a crossing of the tail just
        before the line: the line starts where the level last crossed before it rose)."""
        a0, a1 = self.fr(t - 0.8), self.fr(t + 0.8)
        w = int(0.15 / HOP)
        for j in range(max(a0, 12, lo), a1):
            if self.db[j] > self.on_th and self.db[j - 12:j].max() < self.on_th:
                top = np.flatnonzero(self.db[j:j + w] > self.db[j - 12:j].max() + 8)
                if len(top):
                    below = np.flatnonzero(self.db[j:j + int(top[0])] <= self.on_th)
                    return (j + int(below[-1]) + 1 if len(below) else j), True
        above = np.where(self.db[a0:a1] > self.on_th)[0]
        if not len(above):
            return self.fr(t), False
        if above[0] == 0:
            # the voice already sings where the window opens: the line came in earlier than its time says.
            # Its start is where the voice rose out of a pause (0.3 s quiet), up to 2 s before
            for j in range(a0 - 1, max(60, lo, a0 - int(2.0 / HOP)), -1):
                if self.db[j] > self.on_th and self.db[j - 60:j].max() < self.off_th:
                    return j, True
        # or the line runs on from the one before (legato): it starts after the breath between them
        br = self.breath(t, lo)
        if br is not None:
            return br, True
        return (self.fr(t), False) if above[0] == 0 else (a0 + int(above[0]), True)

    def end(self, on: int, lim: int) -> int:
        """Where the line that starts at frame `on` ends, before frame `lim` (the next line's start): its
        singing from the onset on, up to the first pause of a second or more. What comes after such a pause
        is not this line: the band's breath in the separated voice, or the next line coming in early."""
        act = np.flatnonzero(self.sm[on:lim] > self.off_th)
        if not len(act) or act[0] > int(1.0 / HOP):
            return on
        br = np.flatnonzero(np.diff(act) > int(1.0 / HOP))
        return on + int(act[br[0]] if len(br) else act[-1])


def block_starts(times) -> list[int]:
    """The lines that open a block of the lyrics: the first, and each after a gap of 4 s or more that is
    also at least 1.8 x the usual gap between lines (an instrumental break)."""
    t = np.asarray(times, dtype=np.float64)
    if len(t) < 2:
        return list(range(len(t)))
    g = np.diff(t)
    med = float(np.median(g))
    return [0] + [i + 1 for i, x in enumerate(g) if x >= max(4.0, 1.8 * med)]


def pick_shift(V: Voice, times, allow: bool = True) -> tuple[float, float, tuple[int, int]]:
    """One constant shift for lyrics timed at `times` (-3..+3 s), or none. The lines that open a block
    must stay on (or come onto) the voice's entries after a pause: in legato singing, where each line
    runs into the next, only those entries show where lines are, and a shift of about one line's length
    fits the voice as well as the true times, with every line then on its neighbour's singing (each
    passage of the remix would start in the middle of a line). Among the shifts that put the most block
    openings on entries: the one whose lines sit best on the voice (entry_score), the smallest of equal
    ones, used only when it puts more openings on entries or is clearly better than none. With no
    entries to check against, a shift stays under 0.4 x the usual gap between lines.
    Returns (shift, its entry score, (blocks, blocks opening on an entry with it))."""
    t = np.asarray(times, dtype=np.float64)
    starts = block_starts(t)
    s0, h0 = V.entry_score(t), V.block_hits(t, starts)
    if not allow:
        return 0.0, s0, (len(starts), h0)
    lim = 3.0 if len(V.entries) else (min(3.0, 0.4 * float(np.median(np.diff(t)))) if len(t) > 1 else 0.0)
    best = (h0, s0, 0.0)
    for sh in np.arange(-3.0, 3.0001, 0.05):
        sh = round(float(sh), 2)
        if sh == 0.0 or abs(sh) > lim:
            continue
        h = V.block_hits(t + sh, starts)
        if h < h0:
            continue
        sc = V.entry_score(t + sh)
        if (h, sc, -abs(sh)) > (best[0], best[1], -abs(best[2])):
            best = (h, sc, sh)
    h1, s1, shift = best
    if shift and not (h1 > h0 or (s1 > s0 * 1.2 and s1 - s0 > 0.05)):
        h1, s1, shift = h0, s0, 0.0
    return shift, s1, (len(starts), h1)


def timing_notes(lines, dur: float) -> list[str]:
    notes = []
    gaps = np.diff([t for t, _ in lines]) if len(lines) > 1 else np.array([])
    if len(gaps) and np.mean(gaps < 0.8) > 0.25:
        notes.append("many lines come less than 0.8 s apart (squeezed timing)")
    if lines and lines[-1][0] < dur * 0.6:
        notes.append(f"the last line is at {C.mmss(lines[-1][0])}, long before the song ends")
    return notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--artist")
    ap.add_argument("--title")
    ap.add_argument("--lrc", nargs="+")
    ap.add_argument("--none", action="store_true", help="no lyrics: use the voice's phrases")
    ap.add_argument("--no-shift", action="store_true", help="use the lyrics' times as they are")
    a = ap.parse_args(argv)

    P = C.Project(a.project)
    A = C.read_json(P.need(P.analysis, "analyze.py"))
    grid = C.Grid(A["grid"])
    tg = C.read_json(P.tags) if P.tags.exists() else {}
    dur = A["duration_s"]
    sec_of = lambda k: next((s["label"] for s in A["sections"] if s["k"][0] <= k < s["k"][1]), "-")  # noqa: E731

    if a.none:
        cands = []
    elif a.lrc:
        P.lyrics.mkdir(parents=True, exist_ok=True)
        cands = []
        for x in a.lrc:                                   # (kept with the project, so later runs find them)
            src = Path(x)
            dst = P.lyrics / src.name
            if src.resolve() != dst.resolve():
                dst.write_bytes(src.read_bytes())
            cands.append(dst)
    elif a.fetch:
        artist, title = a.artist or tg.get("artist"), a.title or tg.get("title")
        if not artist or not title:
            sys.exit("the song's artist and title are needed: pass --artist and --title")
        print(f"searching lrclib.net for \"{T.main_title(title)}\" by {artist} ...")
        cands = fetch(artist, title, dur, P.lyrics)
    else:
        cands = sorted(P.lyrics.glob("*.lrc")) if P.lyrics.exists() else []
        cands = [c for c in cands if c.name != "chosen.lrc"]

    vpath = P.stem("vocals")
    if vpath is None:
        sys.exit("no separated voice (work/stems/vocals.wav): run separate.py first")
    V = Voice(C.mono(C.load_audio(vpath)))

    best = None
    for c in cands:
        lines = parse_lrc(Path(c).read_text(encoding="utf-8", errors="replace"))
        if len(lines) < 4:
            print(f"  {Path(c).name}: too few timed lines, skipped")
            continue
        t = np.array([x[0] for x in lines])
        shift, s1, (nb, hb) = pick_shift(V, t, not a.no_shift)
        notes = timing_notes(lines, dur)
        print(f"  {Path(c).name}: {len(lines)} lines, fit to the voice {s1:.2f}" + (f" with a {shift:+.2f} s shift" if shift else "")
              + (f", {hb} of its {nb} blocks open where the voice comes in" if len(V.entries) else "")
              + (f"; {'; '.join(notes)}" if notes else ""))
        sc = s1 + (0.2 * hb / nb if nb and len(V.entries) else 0.0) - 0.1 * len(notes)
        if best is None or sc > best[0]:
            best = (sc, c, lines, shift)

    out_lines = []
    if best:
        _, src, lines, shift = best
        lines = [(t + shift, w) for t, w in lines]
        (P.lyrics / "chosen.lrc").write_text("\n".join("[%02d:%05.2f]%s" % (int(t // 60), t % 60, w) for t, w in lines
                                                       if t >= 0), encoding="utf-8")
        ons = []
        for t, _ in lines:
            ons.append(V.onset(t, ons[-1][0] + int(0.5 / HOP) if ons else 0))
        counts = {}
        for _, w in lines:
            counts[norm_text(w)] = counts.get(norm_text(w), 0) + 1
        for i, ((t, w), (on, ok)) in enumerate(zip(lines, ons)):
            nxt = ons[i + 1][0] if i + 1 < len(ons) else len(V.db) - 1
            end = V.end(on, max(on + 1, nxt - int(0.15 / HOP)))
            # the cut after the line: the lowest 80 ms level between its singing and the next line, 40 ms or
            # more before the next line comes in (its first consonant whole); where the line runs into the
            # next (legato), the breath before the next line, within 0.35 s of it
            qa = min(max(on + int(0.2 / HOP), min(end, nxt - int(0.35 / HOP))), max(on + 1, nxt - int(0.05 / HOP)))
            qb = max(qa + 1, nxt - int(0.04 / HOP))
            seg = V.db80[qa:qb]
            q = qa + int(np.argmin(seg)) if len(seg) else end
            end = min(end, q)
            ton, tend, tq = on * HOP, end * HOP, q * HOP
            k_on = float(grid.beat(ton))
            out_lines.append(dict(i=i, text=w, lrc=round(t, 2), on=round(ton, 3), end=round(tend, 3), quiet=round(tq, 3),
                                  k_on=round(k_on, 2), k_end=round(float(grid.beat(tend)), 2),
                                  k_quiet=round(float(grid.beat(tq)), 2), found=ok, rep=counts[norm_text(w)],
                                  quiet_db=round(float(V.db80[q] - V.ref), 1), section=sec_of(k_on)))
        source = dict(file=Path(src).name, shift_s=round(shift, 2))
    else:
        if cands:
            print("no usable lyrics: the voice's phrases stand in for lines")
        for i, ph in enumerate(A.get("phrases", [])):
            out_lines.append(dict(i=i, text="", lrc=None, on=ph["on"], end=ph["end"], quiet=ph["quiet"], k_on=ph["k_on"],
                                  k_end=ph["k_end"], k_quiet=ph["k_quiet"], found=True, rep=1, quiet_db=ph["quiet_db"],
                                  section=sec_of(ph["k_on"])))
        source = dict(file=None, phrases=True)
    C.write_json(P.lines, dict(source=source, ref_db=round(V.ref, 1), lines=out_lines))

    print(f"lines ({'from ' + source['file'] if source.get('file') else 'the voice phrases, no words'}); k = the original's beats")
    print("   i  sec  k on - end      time   beats  rep  text")
    for ln in out_lines:
        txt = ln["text"][:58] + ("..." if len(ln["text"]) > 58 else "")
        print(f"  {ln['i']:>2}  {ln['section']:<3} {ln['k_on']:7.2f}-{ln['k_end']:<7.2f} {C.mmss(ln['on']):>5}  "
              f"{ln['k_end'] - ln['k_on']:5.1f}  {ln['rep']:>3}{'' if ln['found'] else '?'}  {txt}")
    if any(not ln["found"] for ln in out_lines):
        print("  (? = no start found in the voice near the line's time: it is silent there (a wrong time, or a line "
              "not sung), or it sings on without a breath; the line's time is used)")
    # the song's phrases: the sections plan.py drafts the remix from, each starting where its phrase does
    phr = C.phrase_sections(A, out_lines) if source.get("file") else None
    if phr:
        bpb = int(A["grid"]["beats_per_bar"])
        print("phrases (plan.py's sections: each starts on the downbeat its phrase does, its lines sung again where "
              "its chords repeat; k = the original's beats)")
        for s in phr:
            a, b = s["k"]
            more = ([f"lines {s['lines'][0]}-{s['lines'][1]}"] if s["lines"] else ["no voice"]) \
                + ([f"its first line {s['pickup']:g} beats before it (a pickup)"] if s["pickup"] >= 0.5 else []) \
                + ([f"sung again from {s['repeats']:g}"] if s["repeats"] is not None else []) \
                + (["half a bar off the analysis' bars"] if s["shifted"] else [])
            print(f"  {s['label']:<2} {s['role_guess']:<12} {a:7g}-{b:<7g} {(b - a) / bpb:5.1f} bars  " + ", ".join(more))
    elif out_lines and source.get("file"):
        print("phrases: no run of lines sung twice (or the lines come again and again in short runs): plan.py drafts "
              "from the analysis' sections")


if __name__ == "__main__":
    main()
