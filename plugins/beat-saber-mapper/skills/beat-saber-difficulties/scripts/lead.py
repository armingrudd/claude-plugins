"""A lead instrument's line (built in): where nobody sings and one clear melody plays out loud (a violin,
a sax, a flute, a synth or guitar lead), its notes, held notes and phrases, followed like the voice.

In many songs the violin is a second voice: as bold and as melodic as the singer, often taking over
where the singing stops. Official maps of violin songs run arcs along its phrases, 18-35 a minute on
Hard and up (one long arc over a held note or a bow stroke, or arcs from block to block along one hand
while the other keeps the beat, the hands taking turns by phrase). No separator has a violin model,
but Demucs puts a lead instrument in its "other" part, and much of a solo violin in its voice part:
their pitch where one clear tone plays (vocals.py keeps it with the parts) is the line, where nobody
sings (outside the timed lyrics' lines; with no lyrics, where the separated voice is silent or sings
another note; in an instrumental, `--instrumental`, everywhere, the separated "voice" included) and
the part playing it carries a good share of the song's sound there (a quiet pad is no lead). Its notes
are found by the voice's own rules (vocals.Voice.from_track); a phrase is a run of notes played on
without a break (a bow stroke, one breath).

create_song.py attaches it to the song (`a.lead`); placement.py follows its held notes and phrases
with arcs as it follows the voice's held notes (lead_spans), and elements.py's flow arcs follow it
too (flow_fit).
"""
from __future__ import annotations

import numpy as np

LEAD_MIN_S = 6.0          # a song whose lead plays less than this (where nobody sings) has none to follow
SING_PAD_S = 0.4          # a sung line counts this far around it (a breath, a word held over)
VOICE_GAP_S = 0.3         # (no lyrics) the separated voice silent this long at least: nobody sings
PITCH_SAME = 0.8          # (no lyrics) the voice on the lead's note (semitones, any octave): the same line
LEAD_SHARE = 0.15         # bold: the part playing the line has this share of the song's sound energy there at least
SHARE_SMOOTH_S = 0.3      # (that share over this long)
PHRASE_GAP_S = 0.08       # notes this close (or played on, no break) are one phrase
PHRASE_MAX_S = 2.6        # a longer phrase is followed by its held notes only


def _fit(x, n: int, fill=np.nan) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)[:n]
    return np.concatenate([x, np.full(n - len(x), fill)]) if len(x) < n else x


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    return np.convolve(x, np.ones(k) / k, mode="same") if k > 1 else x


def _phrases(notes: list[dict]) -> list[dict]:
    """Runs of two notes or more played on without a break: {t, end, n}."""
    out, cur = [], None
    for x in sorted(notes, key=lambda n: n["t"]):
        if cur is not None and (x.get("joined") or x["t"] - cur["end"] <= PHRASE_GAP_S):
            cur["end"], cur["n"] = max(cur["end"], x["end"]), cur["n"] + 1
            continue
        if cur is not None and cur["n"] >= 2:
            out.append(cur)
        cur = {"t": x["t"], "end": x["end"], "n": 1}
    if cur is not None and cur["n"] >= 2:
        out.append(cur)
    return out


class Lead:
    """The lead line: notes / holds / runs as vocals.Voice has them, its phrases, and how much of the
    song it plays."""

    def __init__(self, line, song_s: float):
        self.notes, self.holds, self.runs = line.notes, line.holds, line.runs
        self.hop_s = line.hop_s
        self.phrases = _phrases(line.notes)
        self.playing_s = float(sum(x["end"] - x["t"] for x in self.notes))
        self.minutes = self.playing_s / 60.0
        self.share = self.playing_s / max(song_s, 1.0)
        self.starts = np.array(sorted(x["t"] for x in self.notes), dtype=float)
        self._on = np.zeros(len(line.midi), dtype=bool)
        for x in self.notes:
            self._on[int(x["t"] / self.hop_s):int(x["end"] / self.hop_s) + 1] = True

    def on(self, t0: float, t1: float) -> float:
        """0..1: how much of t0..t1 the lead plays a note."""
        i0, i1 = int(max(t0, 0) / self.hop_s), int(max(t1, 0) / self.hop_s)
        return float(self._on[i0:i1].mean()) if i1 > i0 and i0 < len(self._on) else 0.0

    def spans(self, min_s: float) -> list[tuple[float, float]]:
        """What an arc may follow: held notes and phrases (up to PHRASE_MAX_S) at least min_s long,
        longest first, none overlapping a longer one."""
        cands = [(p["t"], p["end"]) for p in self.phrases if min_s <= p["end"] - p["t"] <= PHRASE_MAX_S]
        cands += [(h["t"], h["end"]) for h in self.holds if h["end"] - h["t"] >= min_s]
        out: list[tuple[float, float]] = []
        for t0, t1 in sorted(cands, key=lambda s: s[0] - s[1]):
            if not any(t0 < u1 - 0.01 and u0 < t1 - 0.01 for u0, u1 in out):
                out.append((t0, t1))
        return out

    def next_start(self, t: float) -> float | None:
        """Where the lead's next note after t starts."""
        i = int(np.searchsorted(self.starts, t))
        return float(self.starts[i]) if i < len(self.starts) else None


def sung_frames(a, n: int, hop_s: float, lead_midi: np.ndarray | None = None) -> np.ndarray:
    """Per frame: someone sings there (inside a timed lyric line; with no lyrics, the separated voice
    voiced on another note than the lead's)."""
    sung = np.zeros(n, dtype=bool)
    if getattr(a, "instrumental", False):
        return sung
    lyr = getattr(a, "lyrics", None) or []
    if lyr:
        for t0, text, t1 in lyr:
            if not str(text).strip():
                continue
            i0, i1 = int((t0 - SING_PAD_S) / hop_s), int(((t1 or t0 + 4.0) + SING_PAD_S) / hop_s) + 1
            sung[max(0, i0):max(0, i1)] = True
        return sung
    v = getattr(a, "voice", None)
    if v is None:
        return sung
    idx = np.clip((np.arange(n) * hop_s / v.hop_s).astype(int), 0, len(v.voiced) - 1)
    vm = np.where(np.asarray(v.voiced, dtype=bool)[idx], np.asarray(v.midi, dtype=np.float64)[idx], np.nan)
    on = np.isfinite(vm)
    if lead_midi is not None:
        d = np.abs(vm - lead_midi) % 12.0
        same = np.isfinite(d) & (np.minimum(d, 12.0 - d) <= PITCH_SAME)
        on &= ~same                                       # (the voice stem playing the lead's line: no singer)
    k = max(1, int(VOICE_GAP_S / hop_s))
    return np.convolve(on.astype(float), np.ones(2 * k + 1), mode="same") > 0


def lead_line(a) -> Lead | None:
    """The song's lead line where nobody sings, or None (no separated parts with their pitch, or a
    lead playing less than LEAD_MIN_S)."""
    import vocals as V
    parts = getattr(a, "parts", None) or {}
    other = parts.get("other")
    if other is None or other.midi is None:
        return None
    hop, n = other.hop_s, len(other.level)
    k = max(1, int(SHARE_SMOOTH_S / hop))
    energy = {name: _smooth(_fit(p.level, n, 0.0) ** 2, k) for name, p in parts.items()}
    total = np.maximum(sum(energy.values()), 1e-12)

    def bold(name):
        return energy[name] / total >= LEAD_SHARE

    midi = np.where(bold("other"), _fit(other.midi, n), np.nan)
    level = _fit(other.level, n, 0.0)
    voc = parts.get("vocals")
    if voc is not None and voc.midi is not None:
        # a solo violin goes largely to the voice part: where "other" plays no clear tone, the voice
        # part's (where nobody sings: below)
        vm = np.where(bold("vocals"), _fit(voc.midi, n), np.nan)
        fill = ~np.isfinite(midi) & np.isfinite(vm)
        midi[fill] = vm[fill]
        level[fill] = _fit(voc.level, n, 0.0)[fill]
    v = getattr(a, "voice", None)
    if getattr(a, "instrumental", False) and v is not None and voc is not None:
        # an instrumental: the separated "voice" is an instrument too (a violin, a sax), cleaner than
        # Demucs' voice part, as loud as that part is
        idx = np.clip((np.arange(n) * hop / v.hop_s).astype(int), 0, len(v.voiced) - 1)
        rm = np.where(np.asarray(v.voiced, dtype=bool)[idx] & bold("vocals"), np.asarray(v.midi, dtype=np.float64)[idx], np.nan)
        fill = ~np.isfinite(midi) & np.isfinite(rm)
        midi[fill] = rm[fill]
        level[fill] = _fit(voc.level, n, 0.0)[fill]
    midi[sung_frames(a, n, hop, midi)] = np.nan
    if float(np.isfinite(midi).sum() * hop) < LEAD_MIN_S:
        return None
    line = V.Voice.from_track(midi, level, np.asarray(other.onsets, dtype=np.float64), hop)
    if not line.notes:
        return None
    ld = Lead(line, getattr(a, "duration", n * hop))
    return ld if ld.playing_s >= LEAD_MIN_S else None
