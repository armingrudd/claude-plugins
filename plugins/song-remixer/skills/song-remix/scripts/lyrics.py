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
with one constant shift of up to 3 s, used only when clearly better), and the best is used.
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

HOP = 0.005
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
        env = np.sqrt(np.maximum(uniform_filter1d(v_mono.astype(np.float64) ** 2, int(0.02 * C.SR)), 0))[::int(HOP * C.SR)]
        self.db = 20 * np.log10(env + 1e-9)
        act = self.db[self.db > -70]
        self.ref = float(np.percentile(act, 95)) if len(act) else -20.0
        self.on_th, self.off_th = self.ref - 22, self.ref - 32
        self.sm = uniform_filter1d(self.db, 12)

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

    def onset(self, t: float, lo: int = 0) -> tuple[int, bool]:
        """Where the line timed at t comes in: the voice rising within 0.8 s of t (lo: the frame it cannot
        be before, just after the line before it starts)."""
        a0, a1 = self.fr(t - 0.8), self.fr(t + 0.8)
        for j in range(max(a0, 12), a1):
            if self.db[j] > self.on_th and self.db[j - 12:j].max() < self.on_th:
                return j, True
        above = np.where(self.db[a0:a1] > self.on_th)[0]
        if len(above) and above[0] == 0:
            # the voice already sings where the window opens: the line came in earlier than its time says.
            # Its start is where the voice rose out of a pause (0.3 s quiet), up to 2 s before
            for j in range(a0 - 1, max(60, lo, a0 - int(2.0 / HOP)), -1):
                if self.db[j] > self.on_th and self.db[j - 60:j].max() < self.off_th:
                    return j, True
        return (a0 + int(above[0]), True) if len(above) else (self.fr(t), False)

    def end(self, on: int, lim: int) -> int:
        """Where the line that starts at frame `on` ends, before frame `lim` (the next line's start): its
        singing from the onset on, up to the first pause of a second or more. What comes after such a pause
        is not this line: the band's breath in the separated voice, or the next line coming in early."""
        act = np.flatnonzero(self.sm[on:lim] > self.off_th)
        if not len(act) or act[0] > int(1.0 / HOP):
            return on
        br = np.flatnonzero(np.diff(act) > int(1.0 / HOP))
        return on + int(act[br[0]] if len(br) else act[-1])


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
        s0 = V.entry_score(t)
        shift, s1 = 0.0, s0
        if not a.no_shift:
            for sh in np.arange(-3.0, 3.0001, 0.05):
                sc = V.entry_score(t + sh)
                if sc > s1:
                    shift, s1 = float(sh), sc
            if not (s1 > s0 * 1.2 and s1 - s0 > 0.05):
                shift, s1 = 0.0, s0
        notes = timing_notes(lines, dur)
        print(f"  {Path(c).name}: {len(lines)} lines, fit to the voice {s1:.2f}" + (f" with a {shift:+.2f} s shift" if shift else "")
              + (f"; {'; '.join(notes)}" if notes else ""))
        if best is None or s1 - 0.1 * len(notes) > best[0]:
            best = (s1 - 0.1 * len(notes), c, lines, shift)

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
            seg = V.sm[end:max(end + 1, nxt)]
            q = end + int(np.argmin(seg)) if len(seg) else end
            ton, tend, tq = on * HOP, end * HOP, q * HOP
            k_on = float(grid.beat(ton))
            out_lines.append(dict(i=i, text=w, lrc=round(t, 2), on=round(ton, 3), end=round(tend, 3), quiet=round(tq, 3),
                                  k_on=round(k_on, 2), k_end=round(float(grid.beat(tend)), 2),
                                  k_quiet=round(float(grid.beat(tq)), 2), found=ok, rep=counts[norm_text(w)],
                                  quiet_db=round(float(V.sm[q] - V.ref), 1), section=sec_of(k_on)))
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
        print("  (? = the voice is silent where the lyrics put the line: a wrong time, or a line not sung)")


if __name__ == "__main__":
    main()
