"""Self-test: a whole remix of a made-up song, every step, with no separator and no network.

    python tools/selftest.py [--keep]

Makes a 95-second song in a temporary folder (104 BPM, A minor: verses on Am | F | C | G without drums,
choruses on F | G | Em | Am with them, an intro and an outro; a synthetic voice singing made-up
syllables, its own tune in the verses and the choruses) with its
parts written as they were mixed (so no separator is needed), tagged the way a store's download is (a
private frame and a store comment, which must not reach the remix), and runs every script on it:
prepare, separate --stems-from, analyze, lyrics --lrc, hits, plan (the draft, then a form of its own),
render, check and export. It checks what each one promises: the tempo, beat, feel, key and chords found;
the parts adding up to the song; the sung lines found in the voice, each ending where its singing stops;
the original's kick taken out; render's warning when the arrangement's grid is not the analysis'; the
remix's beat found on its grid (check.py's beat lock), clear of its off-beat in the drops (the margin),
every section measured (the breakdown, without the kick, as information); a passage's edges (a breath after the last word and the previous line's tail cut off, a short sung
word kept); the voice the original's own samples; the
method's rules; the file delivered, one in the original's format for an original in WAV, MP3, FLAC,
Ogg Vorbis and Ogg Opus (and the format asked for, for one in another format), with its title, tags and
cover, nothing private copied, the lossless ones the master's own samples, the lossy ones under
-0.3 dBFS, and no file replaced without --force; the tags read from originals in each format (and from a
damaged one); the title helpers and key names; the voice's phrases as lines when there are no lyrics;
an instrumental of the same song with two notes before its first bar (no voice found, the roles from
its loudness, the pickup bar played, the kit and the bass set against the band, negative beats in --form
and --peak); drum hits that rise slowly, as on an old recording (beat 0 where they start to rise, the
kick taken from them whole); the same song in 12/8 at 96 BPM, each beat divided in three, tuned 45 cents flat, with a
breath of the band in its voice after its last line (the tuning found and the key and the chords read on
it; the triplet feel found; that line ending where its singing stops, not at the breath; the kit, the
repeats and the fills in triplets and no open hats; the last line echoed; the beat found on its grid;
the rules, the shaker in triplets and the low breakdown among them; and drafted at a beat and a half for
each of its beats, from its sung phrases: a straight kit, no original drums, whole bars of the remix, no
warnings, the beat found at that tempo); the phrases from sung lines (a chorus on its downbeat after its
pickup, a verse sung again half a bar off the analysis' bars where its chords repeat, a refrain sung over
and over in short runs giving none); the word an echo repeats (a line's
last word after a breath found where the voice comes back, one sung on out of the word before found to
have no breath, and the plan's echoes all on words after a breath); the added sounds in tune with the
chords under them (an impact's sub on a note every chord its tail rings over has, sounding there; a tom
fill down the chord's own tones; an echo's repeat turned down over a chord its word clashes with; the
cold open moved to intro bars that play its line's chords; in the remix every impact and tom note on a
tone of its chords and every echo's repeats measured); the added transition sounds at a few transitions
(an impact, a reverse crash and a riser at two, a downlifter and a beat repeat at one, those into the
final and the first drop kept; the crashes and the rolls all), the peak from the original's unused passage
without voice, and a band passage played in three sections without voice found; a voice singing legato for four
minutes, its lines running into each other with a breath between them (some after a long dying tail
or a low plateau), its lyrics timed a quarter of a second early (the lyrics' shift not a line's length,
every line found where it starts to the end of the song, every cut in its breath); plan's notes on a
tempo over 155 or under 110 BPM; the footprint check (a remix titled "(Beat Saber Remix)" names no one, a
remixer, a film and featured artists a title names are names; a piece of a lyric line found in test data,
in a quote inside a docstring or a comment and in a page's quote, also with one rare word in it, not in a
docstring's own prose nor when its words are everyday ones or the repository's own; a title that ends in
"!" found in a sentence);
and the version check at the start of each task (plugin_version.py, with
no network: versions compared as numbers, a copy behind, up to date or updated after it was loaded,
the marketplace read on GitHub or its copy on this computer, a copy not installed from a marketplace,
and --update with Claude Code's two commands) with plugin.json and SKILL.md giving one version. Uses no
real music. Exit code 1 on any failure; --keep keeps the temporary folder and prints where it is.
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "skills" / "song-remix" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import common as C  # noqa: E402
import tags as T  # noqa: E402

SR = 44100
BPM, T0, BEATS = 104.0, 0.5, 160
BEAT = 60.0 / BPM
VERSE, CHORUS = ["Am", "F", "C", "G"], ["F", "G", "Em", "Am"]                         # a chord a bar
TONES = {"Am": (57, 60, 64), "F": (53, 57, 60), "C": (52, 55, 60), "G": (55, 59, 62), "Em": (52, 55, 59)}   # MIDI
ROOTS = {"Am": 45, "F": 41, "C": 48, "G": 43, "Em": 40}                                  # the bass: A2 F2 C3 G2 E2
FORM = [(0, 16, "intro"), (16, 48, "verse"), (48, 80, "chorus"), (80, 112, "verse"), (112, 144, "chorus"),
        (144, 160, "outro")]
SYL = ["na", "ru", "vey", "lo", "ki", "mo", "sa", "dei", "zu", "pa", "tei", "ro"]        # made up: no language
BPM3, T03 = 96.0, 0.4                    # the same song in 12/8: four beats a bar, each divided in three
BEAT3 = 60.0 / BPM3
BREATH = 145.0                           # (its beat with a breath of the band in the voice, after the last line)
FAILS: list[str] = []


def ok(cond, what: str) -> bool:
    print(("  ok    " if cond else "  FAIL  ") + what)
    if not cond:
        FAILS.append(what)
    return bool(cond)


# ================================================================ the made-up song
def hz(m, cents: float = 0.0):
    return 440.0 * 2 ** ((m - 69 + cents / 100) / 12)


def env(n, att, rel, dec=0.0):
    e = np.ones(n)
    a, r = max(1, min(n, int(att * SR))), max(1, min(n, int(rel * SR)))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e * np.exp(-np.arange(n) / SR * dec) if dec else e


def partials(f, n, weights, vib=None):
    ph = 2 * np.pi * (f * np.arange(n) / SR if vib is None else np.cumsum(f * vib) / SR)
    return sum(w * np.sin((h + 1) * ph) for h, w in enumerate(weights))


def at(buf, t, x):
    i = int(round(t * SR))
    j = min(len(buf), i + len(x))
    buf[i:j] += x[:j - i]


def chord_of(beat: float) -> str:
    return (CHORUS if section(beat) == "chorus" else VERSE)[int(beat // 4) % 4]


def section(beat: float) -> str:
    return next(r for a, b, r in FORM if a <= beat < b)


def lines_truth():
    """The sung lines: one every two bars of the verses and choruses, six notes on the first six beats;
    the choruses sing the same lines both times."""
    rng = np.random.default_rng(5)
    words = [" ".join(rng.choice(SYL, 4)) for _ in range(12)]
    out = []
    for s in range(16, 144, 8):
        sec = section(s)
        i = (s - 16) // 8 % 4
        n = i if sec == "verse" and s < 48 else 4 + i if sec == "chorus" else 8 + i
        out.append(dict(k_on=float(s), text=words[n].capitalize()))
    return out


def make_song(beat: float = BEAT, t0: float = T0, tri: bool = False, breath: float | None = None, cents: float = 0.0):
    """The made-up song's parts. tri: in 12/8, each beat divided in three (the keys an arpeggio up the chord
    in triplets, the first of each three the loudest; the hats on every third). breath: a beat after the
    last line where a breath of the band sits in the voice (a separator leaves such things there). cents:
    its tuning against A440 (an old recording off tape)."""
    n = int((t0 + BEATS * beat + 2.5) * SR)
    band, bass, drums, voice = (np.zeros(n) for _ in range(4))
    third = beat / 3
    for bar in range(BEATS // 4):
        c, t = chord_of(bar * 4), t0 + bar * 4 * beat
        for m in TONES[c]:                                      # a pad, a bar long, and keys on 1 and 3
            ln = int(4 * beat * SR)
            at(band, t, 0.045 * partials(hz(m, cents), ln, (1, 0.35, 0.15)) * env(ln, 0.03, 0.05))
            for b in () if tri else (0, 2):
                ln = int(1.5 * beat * SR)
                at(band, t + b * beat, 0.05 * partials(hz(m + 12, cents), ln, (1, 0.5, 0.25, 0.12)) * env(ln, 0.002, 0.05, 4.0))
        if tri:
            ln = int(0.95 * third * SR)
            for j in range(4 * 3):
                at(band, t + j * third, (0.07 if j % 3 == 0 else 0.045)
                   * partials(hz(TONES[c][j % 3] + 12, cents), ln, (1, 0.5, 0.25, 0.12)) * env(ln, 0.002, 0.03, 5.0))
    tt = np.arange(int(0.35 * SR)) / SR
    kick = 0.8 * np.sin(2 * np.pi * np.cumsum(50 + 100 * np.exp(-tt * 30)) / SR) * np.exp(-tt * 9)
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(len(tt))
    snare = 0.3 * (np.diff(noise, prepend=0) * 0.5 * np.exp(-tt * 25) + np.sin(2 * np.pi * 190 * tt) * np.exp(-tt * 30))
    hat = 0.07 * np.diff(rng.standard_normal(int(0.06 * SR)), prepend=0) * np.exp(-np.arange(int(0.06 * SR)) / SR * 80)
    for k in range(BEATS):
        sec, t = section(k), t0 + k * beat
        if sec in ("verse", "chorus"):
            ln = int(0.9 * beat * SR)
            at(bass, t, 0.22 * partials(hz(ROOTS[chord_of(k)], cents), ln, (1, 0.45, 0.2)) * env(ln, 0.004, 0.03, 2.0))
        if sec == "chorus" or (sec == "outro" and k < 152):
            at(drums, t, kick)
            if k % 2:
                at(drums, t, snare)
            for j, off in enumerate((0, third, 2 * third) if tri else (0, beat / 2)):
                at(drums, t + off, hat * (0.7 if j and tri else 1.0))
    for ln_ in lines_truth():
        s = ln_["k_on"]
        chorus = section(s) == "chorus"
        loud = 0.2 if chorus else 0.16
        for j, pick in enumerate((2, 2, 1, 2, 1, 0) if chorus else (0, 1, 2, 1, 2, 1)):
            b = s + j
            m = TONES[chord_of(b)][pick] + 12
            ln = int(0.85 * beat * SR)
            t = np.arange(ln) / SR
            vib = 1 + 0.012 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.15) / 0.2, 0, 1)
            at(voice, t0 + b * beat, loud * partials(hz(m, cents), ln, (1, 0.7, 0.5, 0.45, 0.3, 0.2, 0.12, 0.08), vib)
               * env(ln, 0.04, 0.08))
    if breath is not None:
        ln = int(0.3 * SR)
        at(voice, t0 + breath * beat, 0.05 * partials(hz(64, cents), ln, (1, 0.6, 0.4, 0.3)) * env(ln, 0.06, 0.12))
    parts = dict(band=band, bass=bass, drums=drums, vocals=voice)
    g = 0.89 / np.abs(sum(parts.values())).max()
    return {k: C.st(v * g).astype(np.float32) for k, v in parts.items()}


def cover_png() -> bytes:
    from PIL import Image
    yy, xx = np.mgrid[0:64, 0:64]
    im = Image.fromarray(np.dstack([xx * 4, yy * 4, 255 - xx * 2]).astype("uint8"), "RGB")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


STORE_ID = "Store Song ID: 0000-TEST"
PRIV_OWNER = b"www.store.invalid"


STORE_FRAMES = {"TIT2": "Test Song - Extended", "TPE1": "Test Artist", "TALB": "Test Album", "TYER": "2001",
                "TCON": "Pop", "TCOM": "Test Composer", "TRCK": "3/12"}


def store_tag(cover: bytes) -> bytes:
    """An ID3v2.3 tag as a store writes it: text, a store comment, a cover and a private frame."""
    tag = T.id3v23(STORE_FRAMES, STORE_ID, cover, padding=0)
    body = tag[10:] + T._frame("PRIV", PRIV_OWNER + b"\x00" + bytes(range(24)))
    return tag[:6] + T._ss(len(body)) + body


def write_tagged_wav(path: Path, x: np.ndarray, tag: bytes) -> None:
    sf.write(path, x, SR, subtype="FLOAT")
    data = path.read_bytes()
    body = data[12:] + T._chunk(b"id3 ", tag)
    path.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body)


# ================================================================ the steps
def run(script: str, *args, expect: int = 0, where: Path = SCRIPTS) -> str:
    cmd = [sys.executable, "-I", "-X", "utf8", str(where / script), *map(str, args)]
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    print(f"- {script} {' '.join(str(a) if len(str(a)) < 40 else '...' for a in args)}  ({time.time() - t:.1f} s, exit {p.returncode})")
    if p.returncode != expect:
        print(out[-4000:])
        raise SystemExit(f"FAIL: {script} exited {p.returncode}, expected {expect}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    a = ap.parse_args(argv)
    tmp = Path(tempfile.mkdtemp(prefix="song-remixer-selftest-"))
    t_all = time.time()
    try:
        steps(tmp)
    finally:
        if a.keep:
            print(f"kept: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(FAILS)} failures in {time.time() - t_all:.0f} s" if FAILS else f"\nall passed in {time.time() - t_all:.0f} s")
    for f in FAILS:
        print("  " + f)
    return 1 if FAILS else 0


def steps(tmp: Path):
    print("the title helpers")
    for src, want in (("Test Song - Extended", "Test Song (Beat Saber Remix)"),
                      ("Test Song (feat. Someone) [Live]", "Test Song (Beat Saber Remix)"),
                      ("Test Song - Radio Edit (2020 Remaster)", "Test Song (Beat Saber Remix)"),
                      ("Plain", "Plain (Beat Saber Remix)")):
        ok(T.remix_title(src) == want, f"{src!r} -> {T.remix_title(src)!r}")
    ok(T.safe_filename('A: B/C? (D)') == "A BC (D)", "file names without characters Windows refuses")
    keys = {"Am": (9, True), "F#": (6, False), "A minor": (9, True), "Cmaj": (0, False), "bb minor": (10, True),
            "Dbmaj7": (1, False)}
    got = {k: C.parse_key(k) for k in keys}
    ok(got == keys, f"key names read: {got}")
    voice_edges()
    echo_words()
    tuned_added()
    seams_and_passages()
    phrases()
    damaged = tmp / "damaged.mp3"
    frames = T._frame("TIT2", b"\x03Test Song") + T._frame("APIC", b"\x00image/jpeg")   # (no terminator: damaged)
    damaged.write_bytes(b"ID3\x03\x00\x00" + T._ss(len(frames)) + frames + b"\x00" * 64)
    ok(T.read_tags(damaged).get("title") == "Test Song", "a damaged tag: the frames that can be read are read")

    print("a made-up song, its parts and a store's tags")
    parts = make_song()
    song = sum(parts.values())
    stems = tmp / "parts"
    stems.mkdir()
    for k in ("vocals", "drums", "bass"):
        sf.write(stems / f"{k}.wav", parts[k], SR, subtype="FLOAT")
    cover = cover_png()
    tag = store_tag(cover)
    src = tmp / "downloads" / "Test Song - Extended.wav"
    src.parent.mkdir()
    write_tagged_wav(src, song, tag)
    mp3 = tmp / "short.mp3"
    with sf.SoundFile(mp3, "w", SR, 2, format="MP3", subtype="MPEG_LAYER_III") as f:
        for i in range(0, 2 * SR, 32768):
            f.write(song[i:min(2 * SR, i + 32768)])
    mp3.write_bytes(tag + mp3.read_bytes())
    flac, ogg, opus = tmp / "short.flac", tmp / "short.ogg", tmp / "short.opus"
    sf.write(flac, song[:2 * SR], SR, format="FLAC", subtype="PCM_16")
    sf.write(ogg, song[:2 * SR], SR, format="OGG", subtype="VORBIS")
    sf.write(opus, song[:2 * SR], 48000, format="OGG", subtype="OPUS")      # (Opus has no 44.1 kHz)
    T.tag_flac(flac, STORE_FRAMES, STORE_ID, cover)
    for p in (ogg, opus):
        T.tag_ogg(p, STORE_FRAMES, STORE_ID, cover)
    for p in (src, mp3, flac, ogg, opus):
        t = T.read_tags(p)
        ok(t.get("title") == "Test Song - Extended" and t.get("artist") == "Test Artist" and t.get("cover") == cover,
           f"{p.suffix} tags read: title, artist and cover")
        ok(not any("priv" in k.lower() or "store.invalid" in str(v) for k, v in t.items() if k != "cover"),
           f"{p.suffix}: the private frame is not read")
    for p in (flac, ogg, opus):
        with sf.SoundFile(p) as f:                                          # (libsndfile reads them too)
            ok(f.copy_metadata().get("title") == "Test Song - Extended", f"{p.suffix}: libsndfile reads its tags")
    lrc = tmp / "downloads" / "test.lrc"
    lrc.write_text("\n".join(f"[{int(t // 60):02d}:{t % 60:05.2f}]{ln['text']}"
                             for ln in lines_truth() for t in [T0 + ln["k_on"] * BEAT]) + "\n", encoding="utf-8")

    proj = tmp / "remix"
    print("prepare, separate, analyze")
    run("prepare.py", src, proj)
    tg = C.read_json(proj / "work" / "source_tags.json")
    ok(tg.get("title") == "Test Song - Extended" and tg.get("artist") == "Test Artist" and tg.get("has_cover"),
       "prepare: the original's title, artist and cover")
    run("separate.py", proj, "--stems-from", stems)
    band = C.load_audio(proj / "work" / "stems" / "band.wav")
    ok(C.rms_db(band - parts["band"]) - C.rms_db(parts["band"]) < -60,
       "separate --stems-from: the band is the song less the voice, drums and bass")
    out = run("analyze.py", proj)
    A = C.read_json(proj / "work" / "analysis.json")
    g = A["grid"]
    n_shift = round((g["t0"] - T0) / BEAT)
    ok(abs(g["bpm"] - BPM) < 0.05, f"tempo {g['bpm']} (made at {BPM:g})")
    ok(abs(g["t0"] - n_shift * BEAT - T0) < 0.01, f"the beat at {g['t0'] - n_shift * BEAT:.4f} s (made at {T0})")
    ok(A["meter"]["beats_per_bar"] == 4, "4 beats a bar")
    ok(A["feel"]["subdivision"] == 4 and g["subdivision"] == 4,
       f"straight: the beats divide in two and four (the onsets' thirds {A['feel']['ratio']:.2f}x their halves and quarters)")
    ok(A["key"]["name"] in ("Am", "C"), f"key {A['key']['name']} (made in A minor)")
    right = total = 0
    for k, name in A["chords"]["per_beat"]:
        j = k + n_shift
        if 0 <= j < BEATS:
            total += 1
            if name != "N":
                r, q = C.parse_chord(name)
                tr, tq = C.parse_chord(chord_of(j))
                right += r == tr and (q in ("m", "m7")) == (tq == "m")
    ok(total and right / total >= 0.8, f"chords right on {right}/{total} beats")
    labels = {tuple(s["k"]): s["label"] for s in A["sections"]}
    lab = [labels.get((a - n_shift, b - n_shift)) for a, b, _ in FORM[:5]]
    ok(None not in lab and lab[2] == lab[4] and lab[1] == lab[3] and lab[1] != lab[2],
       "sections: the verses and the choruses found, each pair as one ("
       + " ".join(f"{s['label']}{s['k']}" for s in A["sections"]) + ")")
    ok(abs(len(A["phrases"]) - len(lines_truth())) <= 1,
       f"the voice's phrases: {len(A['phrases'])} (it sings {len(lines_truth())} lines)")

    print("lyrics, the kick")
    run("lyrics.py", proj, "--none")
    L = C.read_json(proj / "work" / "lines.json")["lines"]
    ok(len(L) == len(A["phrases"]) and len(L) >= len(lines_truth()) - 1, f"lyrics --none: the voice's {len(L)} phrases as lines")
    run("lyrics.py", proj, "--lrc", lrc)
    L = C.read_json(proj / "work" / "lines.json")["lines"]
    truth = lines_truth()
    found = [ln for ln in L if ln.get("found")]
    ok(len(L) == len(truth) and len(found) >= len(truth) - 1, f"lines: {len(found)} of {len(L)} found in the voice")
    off = [abs(ln["k_on"] - (tr["k_on"] - n_shift)) for ln, tr in zip(L, truth) if ln.get("found")]
    ok(off and max(off) < 0.5, f"lines start where they are sung (worst {max(off or [9]):.2f} beat)")
    ends = [abs(ln["k_end"] - (tr["k_on"] + 5.85 - n_shift)) for ln, tr in zip(L, truth) if ln.get("found")]
    ok(ends and max(ends) < 0.5, f"lines end where their singing stops (worst {max(ends or [9]):.2f} beat)")  # (6 notes)
    run("hits.py", proj)
    K = C.read_json(proj / "work" / "hits" / "kick.json")
    ok(K.get("found") and K.get("hits", 0) >= 8 and 40 <= K.get("low_hz", 0) <= 90,
       f"the original's kick: {K.get('hits')} hits, {K.get('low_hz')} Hz")

    print("plan, render, check")
    run("plan.py", proj)
    ok((proj / "arrangement.json").exists(), "plan: a draft arrangement")
    run("plan.py", proj, expect=1)                                         # (it keeps an arrangement)
    form = [(0, 16, "intro"), (16, 48, "verse"), (48, 80, "drop"), (80, 112, "verse"), (112, 144, "drop"),
            (16, 48, "breakdown"), (112, 144, "final"), (144, 160, "outro")]          # (the song's beats)
    out = run("plan.py", proj, "--form", " ".join(f"{a - n_shift}-{b - n_shift}:{r}" for a, b, r in form), "--force")
    ok("slow for Beat Saber" in out, "plan: a note that 104 BPM is slow for Beat Saber (ask the user)")
    out = run("plan.py", proj, "--bpm", "160", "--out", tmp / "fast.json")
    ok("over 155" in out and "half speed" in out, "plan --bpm 160: a note that the mapper hears it at half speed")
    AR = C.read_json(proj / "arrangement.json")
    roles = [s["role"] for s in AR["sections"]]
    ok(roles == ["intro", "verse", "drop", "verse", "drop", "peak", "breakdown", "final", "outro"],
       f"plan --form: the sections, a peak added ({' '.join(roles)})")
    ok(AR["title"] == "Test Song (Beat Saber Remix)", f"the remix's title {AR['title']!r}")
    sc = C.seam_counts(AR["events"], [s["start"] for s in AR["sections"]])
    first = {s["role"]: s["start"] for s in reversed(AR["sections"])}
    imp = {e["at"] for e in AR["events"] if e["type"] == "impact"}
    ok(all(n <= C.SEAM_FX.get(k, n) for k, n in sc.items()) and {first["drop"], first["final"]} <= imp,
       f"plan: each added transition sound at a few transitions ({sc}), impacts on the first drop and the final")
    run("render.py", proj)
    M = C.read_json(proj / "work" / "remix_meta.json")
    ok((proj / "out" / "remix.wav").exists() and not M["warnings"], f"render: the remix, warnings {M['warnings']}")
    n_echo = sum(e["type"] == "echo" for e in AR["events"])
    ok(n_echo and len(M["echo_cuts"]) == n_echo and all(c["dip_db"] <= C.BREATH_DB for c in M["echo_cuts"]),
       "plan and render: every echo on a word after a breath ("
       + ", ".join(f"{c['what']} {c['dip_db']:+.0f} dB" for c in M["echo_cuts"]) + ")")
    import render as RD
    gA = C.read_json(proj / "work" / "analysis.json")["grid"]
    ok(RD.grid_note(AR["grid"], gA) is None and RD.grid_note({**AR["grid"], "t0": AR["grid"]["t0"] + 0.019}, gA),
       "render: a warning when the arrangement's grid is not the analysis' (analyze.py run again after plan.py)")
    out = run("check.py", proj)
    R = C.read_json(proj / "work" / "check.json")
    print("    " + next((x for x in out.splitlines() if x.startswith("1.")), ""))
    ok(abs(R["beat_lock"]["bpm_found"] / BPM - 1) < 0.002, f"beat lock: {R['beat_lock']['bpm_found']} BPM found")
    role = {s["name"]: s["role"] for s in AR["sections"]}
    loud = [r for r in R["beat_lock"]["sections"] if role.get(r["section"]) in ("drop", "peak", "final")]
    ok(loud and min(r["on_grid"] for r in loud) >= 0.85,
       "beat lock in the drops, peak and final: " + ", ".join(f"{r['section']} {r['on_grid']:.0%}" for r in loud))
    ok(loud and min(r["margin"] for r in loud) >= 1.15,
       "the beat clear of its off-beat (the open hats under it) in the drops, peak and final: "
       + ", ".join(f"{r['section']} {r['margin']:.2f}x" for r in loud))
    free = [r["section"] for r in R["beat_lock"]["sections"] if not r["kick"]]
    ok(len(R["beat_lock"]["sections"]) == len(AR["sections"]) and "breakdown" in [role.get(s) for s in free]
       and not [s for s in free if role.get(s) in ("drop", "peak", "final")],
       f"beat lock: every section measured, those without the kick as information ({', '.join(free)})")
    vres = [p["residual_db"] for p in R["voice"]["passages"] if p["residual_db"] is not None]
    ok(vres and max(vres) < -90 and R["voice"]["chain_residual_db"] < -90,
       f"the voice is the original's own samples ({max(vres or [0]):.0f} dB; bus {R['voice']['chain_residual_db']} dB)")
    ok(R["harmony"]["agree"] >= 0.9, f"harmony under the voice {R['harmony']['agree']:.0%}")
    ad = M.get("added_notes", [])
    ok({"impact", "tom_fill"} <= {x["type"] for x in ad} and R["harmony"]["added_notes"] >= len(ad)
       and not R["harmony"]["added_off"],
       f"render: the impacts and the tom fill on tones of the chords under them ({R['harmony']['added_notes']} notes: "
       + "; ".join(f"{x['type']} at {x['at']:g} {' '.join(dict.fromkeys(x['notes']))}" for x in ad) + ")")
    eg = M.get("echo_gates", [])
    ok(len(eg) == n_echo and all(len(e["gains"]) == 5 and all(0.15 <= x <= 1.0 for x in e["gains"]) for e in eg),
       "render: each echo's repeats measured against the chords they land on ("
       + "; ".join(f"{e['what']} {e['gains']}" for e in eg) + ")")
    for r in R["rules"]:
        ok(r["ok"], f"rule: {r['rule']} {r['note']}")
    ok((proj / "work" / "overview.png").exists(), "the overview picture")

    print("export: one file, in the original's format")
    name = "Test Song (Beat Saber Remix)"
    master, _ = sf.read(proj / "out" / "remix.wav", dtype="int32", always_2d=True)
    clip = song[:2 * SR]
    # (the original's file, written how (None: the project's own WAV), export's options, the file delivered,
    # its format and subtype as soundfile reads them, lossless)
    rounds = [("original.wav", None, [], ".wav", "WAV", "PCM_24", True),
              ("original.mp3", dict(format="MP3", subtype="MPEG_LAYER_III"), [], ".mp3", "MP3", "MPEG_LAYER_III", False),
              ("original.flac", dict(format="FLAC", subtype="PCM_16"), [], ".flac", "FLAC", "PCM_24", True),
              ("original.ogg", dict(format="OGG", subtype="VORBIS"), [], ".ogg", "OGG", "VORBIS", False),
              ("original.opus", dict(format="OGG", subtype="OPUS"), [], ".opus", "OGG", "OPUS", False),
              ("original.aiff", dict(format="AIFF", subtype="PCM_16"), ["--format", "ogg"], ".ogg", "OGG", "VORBIS", False)]
    dl = None
    for srcname, how, extra, ext, fmt, sub, lossless in rounds:
        label = Path(srcname).suffix[1:].upper() + (f" with {' '.join(extra)}" if extra else "")
        if how:
            for old in (proj / "src").glob("original.*"):
                old.unlink()
            rate = 48000 if how.get("subtype") == "OPUS" else SR
            with sf.SoundFile(proj / "src" / srcname, "w", rate, 2, **how) as f:
                for i in range(0, len(clip), 32768):                       # (MP3 is written in pieces)
                    f.write(clip[i:i + 32768])
        if extra:
            out = run("export.py", proj, expect=1)                         # (a format not written here)
            ok("--format" in out, f"{label}: an original in another format: export asks for --format")
        dl = tmp / "delivered" / label.replace(" ", "_")
        dl.mkdir(parents=True)
        run("export.py", proj, "--dest", dl, *extra)
        files = sorted(q.name for q in dl.iterdir())
        if not ok(files == [name + ext], f"{label}: one file delivered, {name + ext} ({', '.join(files)})"):
            continue
        p = dl / (name + ext)
        info = sf.info(p)
        ok((info.format, info.subtype) == (fmt, sub), f"{label}: the file is {fmt} {sub} ({info.format} {info.subtype})")
        t = T.read_tags(p)
        want = dict(title=name, artist="Test Artist", album=name, composer="Test Composer", genre="Electronic",
                    bpm="104", key=A["key"]["name"], track="1/1" if ext == ".mp3" else "1",   # (RIFF, Vorbis: a number)
                    year=str(datetime.date.today().year))
        bad = {k: t.get(k) for k, v in want.items() if t.get(k) != v}
        ok(not bad, f"{label}: tags" + (f": wrong {bad}" if bad else ""))
        ok(t.get("cover") and t["cover"][:2] == b"\xff\xd8", f"{label}: the remix's own cover (JPEG)")
        raw = p.read_bytes()
        ok(PRIV_OWNER not in raw and STORE_ID.encode("utf-16-le") not in raw and STORE_ID.encode() not in raw,
           f"{label}: no private frame and no store comment of the original")
        ok("Beat Saber remix of" in (t.get("comment") or ""), f"{label}: the remix's credits in its comment")
        if lossless:
            z, _ = sf.read(p, dtype="int32", always_2d=True)
            ok(z.shape == master.shape and np.array_equal(z, master), f"{label}: the master's own samples")
        else:
            z, rate = sf.read(p, dtype="float32", always_2d=True)
            pk = 20 * np.log10(np.abs(z).max())
            ok(pk <= -0.29, f"{label}: decodes under -0.3 dBFS ({pk:.2f})")
            ok(abs(len(z) / rate - len(master) / SR) < 0.06,
               f"{label}: as long as the master ({len(z) / rate:.3f} s, the master {len(master) / SR:.3f} s)")
    run("export.py", proj, "--dest", dl, "--format", "ogg", expect=1)      # (it replaces nothing unasked)
    run("export.py", proj, "--dest", dl, "--format", "ogg", "--force")
    ok(True, "export refuses to replace a delivered file without --force, and replaces it with --force")

    print("an instrumental with a pickup (two notes before its first bar), and no lyrics")
    instrumental(tmp, parts)
    print("drum hits that rise slowly, as on an old recording")
    slow_hits(tmp)
    print("the song in 12/8 (each beat divided in three), tuned 45 cents flat, a breath of the band after its last line")
    triplets(tmp)
    print("a voice singing legato for four minutes, its lyrics timed early")
    legato(tmp)

    print("footprint check, version check")
    lib = tmp / "library"
    lib.mkdir()
    # (made-up names, split here so that this file does not hold them whole; a remix of this plugin's, whose
    # title names the game, not a remixer)
    write_tagged_wav(lib / "x.wav", song[:SR], T.id3v23({"TIT2": "Zorblax " + "Quintessa (Beat Saber Remix)",
                                                         "TPE1": "Quorble " + "Vexington"}, padding=0))
    run("footprint_check.py", lib, where=ROOT / "tools")
    run("footprint_check.py", lib, "--term", "Beat Saber Remix", where=ROOT / "tools", expect=1)
    (tmp / "empty").mkdir()
    run("footprint_check.py", tmp / "empty", where=ROOT / "tools", expect=2)
    ok(True, "footprint check: clean (the game's name in a remix's title no one's), a term found, an empty folder refused")
    footprint_cases()
    if ".claude" not in ROOT.parts:                                         # (an installed copy would ask GitHub)
        out = run("plugin_version.py")
        ok(out.startswith("unknown"), "version check: a copy not installed from a marketplace is 'unknown'")
        ok(json.loads(out.splitlines()[1]).get("plugin") == "song-remixer", "version check: the plugin's own name")
    version_checks(tmp)


def footprint_cases() -> None:
    """tools/footprint_check.py: a piece of a lyric line is found in a Python string (test data), in a quote
    inside a docstring or a comment and in a page's quote, also with one rare word in it; not in a docstring's
    own prose, nor when its words are all everyday ones or the repository's own (its prose's, in two files).
    A remixer, a film and featured artists a title names are names; the game's name and the kind of a remix
    are not. A title that ends in "!" is found in a sentence. Made-up words only."""
    sys.path.insert(0, str(ROOT / "tools"))
    import footprint_check as F
    frags = {"morrow vexil quinth", "tell me what", "feel the thrum", "me a zorvex"}
    own = F.own_words([(Path("a.py"), 'def f():\n    """We feel the thrum."""\n'),
                       (Path("b.md"), 'We feel the thrum, and "me a zorvex" quoted.\n')])
    ok({"feel", "thrum"} <= own and "zorvex" not in own,
       "footprint check: the repository's own words are its prose's (in two files), not a quote's")
    for name, text, want, what in [
            ("a.py", 'def f():\n    """Hums morrow vexil quinth all day."""\n', 0, "a docstring's own prose"),
            ("b.py", 'def f():\n    """A line such as "morrow vexil quinth" quoted."""\n', 1, "a quote in a docstring"),
            ("c.py", 'LRC = "[00:01.00] morrow vexil quinth again"\n', 1, "test data in a string"),
            ("d.py", 'x = 1  # a hook like "morrow vexil quinth"\n', 1, "a quote in a comment"),
            ("e.md", 'A hook such as "morrow\n  vexil quinth", quoted.\n', 1, "a page's quote over a line break"),
            ("f.py", 'MSG = "tell me what you see"\n', 0, "everyday speech"),
            ("g.py", 'MSG = "we feel the thrum of it"\n', 0, "the repository's own words"),
            ("h.py", 'HOOK = "you made me a zorvex"\n', 1, "one rare word")]:
        got = len(F.find_in(text, Path(name), [], frags, own))
        ok(got == want, f"footprint check, {what}: {got} found ({want} expected)")
    ok(F.title_names("Zorvex Thrum (Ondra Pell Remix)") == [("Ondra Pell", "remixer")]
       and F.title_names("Zorvex Thrum - Ondra Pell Remix") == [("Ondra Pell", "remixer")]
       and F.title_names('Zorvex Thrum (From "Morrow Hill")') == [("Morrow Hill", "film")]
       and F.title_names("Zorvex Thrum (feat. Ondra Pell & Vexil Quarn)") == [("Ondra Pell", "artist"),
                                                                              ("Vexil Quarn", "artist")],
       "footprint check: a remixer, a film and featured artists a title names are names")
    ok(F.title_names("Zorvex Thrum (Beat Saber Remix)") == [] and F.title_names("Zorvex Thrum (Extended Remix)") == [],
       "footprint check: the game's name and the kind of a remix in a title name no one")
    title = [("Vexil Quarn!", "title", True)]           # (no word boundary after a "!")
    ok(len(F.find_in("We hum Vexil Quarn! all day.\n", Path("g.md"), title, set())) == 1
       and not F.find_in("We hum Vexil Quarn!s all day.\n", Path("g.md"), title, set()),
       "footprint check: a title that ends in \"!\" is found in a sentence, not inside a word")


def instrumental(tmp: Path, parts: dict) -> None:
    """The made-up song without its voice, the band playing two notes before its first bar: the analysis
    finds no voice, keeps the pickup bar and guesses the roles from the loudness; the default draft
    plays the pickup bar (its beats before the recording starts are silence); the kit and the bass are
    set against the band, the instrumental's lead, heavier than in the original."""
    t = np.arange(int(0.9 * BEAT * SR)) / SR
    pre = np.zeros((int(round(2 * BEAT * SR)), 2), np.float32)
    for j, m in enumerate((67, 69)):
        i = int(round(j * BEAT * SR))
        pre[i:i + len(t)] += C.st(0.05 * partials(hz(m), len(t), (1, 0.5, 0.25)) * env(len(t), 0.002, 0.05, 4.0))
    p2 = {k: np.concatenate([pre if k == "band" else np.zeros_like(pre), v]) for k, v in parts.items()}
    p2["vocals"] = np.zeros_like(p2["vocals"])
    stems = tmp / "parts-instrumental"
    stems.mkdir()
    for k in ("vocals", "drums", "bass"):
        sf.write(stems / f"{k}.wav", p2[k], SR, subtype="FLOAT")
    src = tmp / "downloads" / "Test Instrumental.wav"
    sf.write(src, sum(p2.values()), SR, subtype="FLOAT")
    proj = tmp / "instrumental"
    run("prepare.py", src, proj, "--title", "Test Instrumental", "--artist", "Test Artist")
    run("separate.py", proj, "--stems-from", stems)
    run("analyze.py", proj)
    A = C.read_json(proj / "work" / "analysis.json")
    roles = [s["role_guess"] for s in A["sections"]]
    ok(not A["phrases"] and not any(s["voice"] for s in A["sections"]), "no voice found in the instrumental")
    ok(A["sections"][0]["k"][0] < 0, f"the pickup bar kept: the first section from beat {A['sections'][0]['k'][0]}")
    ok(roles == ["intro", "verse", "chorus", "verse", "chorus", "outro"], f"the roles from the loudness: {' '.join(roles)}")
    run("lyrics.py", proj, "--none")
    run("hits.py", proj)
    run("plan.py", proj)
    AR = C.read_json(proj / "arrangement.json")
    ok(AR["band"] and AR["band"][0][2] < 0, f"plan: the band from the pickup bar (beat {AR['band'][0][2] if AR['band'] else None})")
    run("render.py", proj)
    M = C.read_json(proj / "work" / "remix_meta.json")
    bal = M["balance"]
    ok(bal.get("anchor") == "band" and bal["kit_vs_voice"] > 3 and not M["warnings"],
       f"render: the kit {bal['kit_vs_voice']:+.1f} and the bass {bal['bass_vs_voice']:+.1f} dB against the band "
       f"({bal.get('anchor')}), warnings {M['warnings']}")
    run("check.py", proj, "--no-png")
    R = C.read_json(proj / "work" / "check.json")
    role = {s["name"]: s["role"] for s in AR["sections"]}
    loud = [r for r in R["beat_lock"]["sections"] if role.get(r["section"]) in ("drop", "peak", "final")]
    ok(loud and min(r["on_grid"] for r in loud) >= 0.85,
       "beat lock in the instrumental's drops: " + ", ".join(f"{r['section']} {r['on_grid']:.0%}" for r in loud))
    # the pickup bar's negative beats in --form and in --peak (as its own argument "-4-12", which argparse
    # alone would take for an option)
    k0 = A["sections"][0]["k"][0]
    spec = " ".join(f"{s['k'][0]}-{s['k'][1]}:{r}" for s, r in zip(A["sections"], ("intro", "verse", "drop", "verse",
                                                                                   "final", "outro")))
    alt = tmp / "instrumental-negative.json"
    run("plan.py", proj, "--form", spec, "--peak", f"{k0}-{k0 + 16}", "--out", alt)
    F = C.read_json(alt)
    srcs = {s["role"]: s["source"] for s in F["sections"]}
    ok(srcs["intro"][0] == k0 and srcs.get("peak", [None])[0] == k0,
       f"plan: negative beats in --form and --peak (the intro from {srcs['intro'][0]}, the peak from {srcs.get('peak')})")


def slow_hits(tmp: Path) -> None:
    """A made-up song whose drum hits rise slowly (over 30 ms, as on an old recording): beat 0 is found where
    the hits start to rise, not up the rise (a point 30 % of the way up was 10-25 ms late, and the remix's
    kick came after the original's hits); the kick taken from them keeps its start (the file's first
    milliseconds quiet, the hit rising after them, not cut into its rise)."""
    bpm, t0, n_beats = 100.0, 0.6, 64
    beat = 60.0 / bpm
    n = int((t0 + n_beats * beat + 1.5) * SR)
    rng = np.random.default_rng(11)
    tt = np.arange(int(0.5 * SR)) / SR
    rise = 0.5 - 0.5 * np.cos(np.pi * np.clip(tt / 0.03, 0, 1))
    fade = np.clip((tt[-1] - tt) / 0.05, 0, 1)            # (a hit cut off short clicks: an onset of its own)
    kick = 0.8 * np.sin(2 * np.pi * np.cumsum(45 + 40 * np.exp(-tt / 0.03)) / SR) * np.exp(-tt / 0.12) * rise * fade
    snare = 0.3 * (np.diff(rng.standard_normal(len(tt)), prepend=0) * 0.5 * np.exp(-tt * 25)
                   + np.sin(2 * np.pi * 190 * tt) * np.exp(-tt * 30)) * np.clip(tt / 0.018, 0, 1)
    band, bass, drums, voice = (np.zeros(n) for _ in range(4))
    for k in range(n_beats):
        t = t0 + k * beat
        at(drums, t, kick)
        if k % 2:
            at(drums, t, snare)
        ln = int(0.9 * beat * SR)
        at(bass, t, 0.22 * partials(hz(ROOTS[chord_of(k)]), ln, (1, 0.45, 0.2)) * env(ln, 0.02, 0.03, 2.0))
        if k % 4 == 0:
            for m in TONES[chord_of(k)]:
                ln = int(4 * beat * SR)
                at(band, t, 0.045 * partials(hz(m), ln, (1, 0.35, 0.15)) * env(ln, 0.03, 0.05))
    parts = dict(band=band, bass=bass, drums=drums, vocals=voice)
    g = 0.89 / np.abs(sum(parts.values())).max()
    parts = {k: C.st(v * g).astype(np.float32) for k, v in parts.items()}
    stems = tmp / "parts-slow"
    stems.mkdir()
    for k in ("vocals", "drums", "bass"):
        sf.write(stems / f"{k}.wav", parts[k], SR, subtype="FLOAT")
    src = tmp / "downloads" / "Test Slow Hits.wav"
    src.parent.mkdir(exist_ok=True)
    sf.write(src, sum(parts.values()), SR, subtype="FLOAT")
    proj = tmp / "slow-hits"
    run("prepare.py", src, proj, "--title", "Test Slow Hits", "--artist", "Test Artist")
    run("separate.py", proj, "--stems-from", stems)
    run("analyze.py", proj)
    gr = C.read_json(proj / "work" / "analysis.json")["grid"]
    d = gr["t0"] - round((gr["t0"] - t0) / beat) * beat - t0
    ok(abs(gr["bpm"] / bpm - 1) < 0.002 and abs(d) < 0.006,
       f"hits that rise slowly: beat 0 {1000 * d:+.1f} ms from where they start to rise ({gr['bpm']:.3f} BPM)")
    run("hits.py", proj)
    info = C.read_json(proj / "work" / "hits" / "kick.json")
    from scipy.signal import hilbert
    kk, _ = sf.read(proj / "work" / "hits" / "kick.wav", dtype="float64", always_2d=True)
    e = np.convolve(np.abs(hilbert(kk.mean(1))), np.ones(int(0.001 * SR)) / int(0.001 * SR), "same")
    up = int(np.argmax(e > 0.1 * e.max())) / SR                    # (where it rises over -20 dB of its peak)
    ok(info.get("found") and up > 0.002,
       f"hits that rise slowly: the kick taken from them keeps its start (it rises {1000 * up:.1f} ms into its file, "
       "not cut into its rise)")


def triplets(tmp: Path) -> None:
    """The made-up song in 12/8 at 96 BPM (each beat divided in three), a breath of the band in its voice
    two seconds after its last line: the analysis finds the triplet feel; the last line ends where its
    singing stops, not at the breath; the plan's kit plays triplets (the shaker and the hats in thirds, the
    repeats and the fills too) and no open hats (one on each beat's last third pulls a beat finder a third
    early); the remix's last line echoes out; the remix's beat is found on its grid in the drops, the peak
    and the final; the method's rules hold (the shaker in triplets, the low breakdown)."""
    parts = make_song(beat=BEAT3, t0=T03, tri=True, breath=BREATH, cents=-45.0)
    stems = tmp / "parts-triplets"
    stems.mkdir()
    for k in ("vocals", "drums", "bass"):
        sf.write(stems / f"{k}.wav", parts[k], SR, subtype="FLOAT")
    src = tmp / "downloads" / "Test Triplets.wav"
    sf.write(src, sum(parts.values()), SR, subtype="FLOAT")
    lrc = tmp / "downloads" / "triplets.lrc"
    lrc.write_text("\n".join(f"[{int(t // 60):02d}:{t % 60:05.2f}]{ln['text']}"
                             for ln in lines_truth() for t in [T03 + ln["k_on"] * BEAT3]) + "\n", encoding="utf-8")
    proj = tmp / "triplets"
    run("prepare.py", src, proj, "--title", "Test Triplets", "--artist", "Test Artist")
    run("separate.py", proj, "--stems-from", stems)
    run("analyze.py", proj)
    A = C.read_json(proj / "work" / "analysis.json")
    g, fe = A["grid"], A["feel"]
    n_shift = round((g["t0"] - T03) / BEAT3)
    ok(abs(g["bpm"] - BPM3) < 0.05 and A["meter"]["beats_per_bar"] == 4,
       f"12/8: tempo {g['bpm']} (made at {BPM3:g}), {A['meter']['beats_per_bar']} beats a bar")
    ok(fe["subdivision"] == 3 and g["subdivision"] == 3,
       f"12/8: the beats divide in three (the onsets' thirds {fe['ratio']:.2f}x their halves and quarters)")
    tu = A.get("tuning", {})
    ok(abs(tu.get("cents", 0.0) + 45.0) < 4.0, f"12/8: tuned {tu.get('cents')} cents (made 45 cents flat)")
    ok(A["key"]["name"] in ("Am", "C"), f"12/8, 45 cents flat: key {A['key']['name']} (made in A minor)")
    right = total = 0
    for k, name in A["chords"]["per_beat"]:
        j = k + n_shift
        if 0 <= j < BEATS:
            total += 1
            if name != "N":
                r, q = C.parse_chord(name)
                tr, tq = C.parse_chord(chord_of(j))
                right += r == tr and (q in ("m", "m7")) == (tq == "m")
    ok(total and right / total >= 0.8, f"12/8, 45 cents flat: chords right on {right}/{total} beats")
    run("lyrics.py", proj, "--lrc", lrc)
    L = C.read_json(proj / "work" / "lines.json")["lines"]
    sung_to = lines_truth()[-1]["k_on"] + 5.85 - n_shift
    ok(len(L) == len(lines_truth()) and abs(L[-1]["k_end"] - sung_to) < 0.5,
       f"the last line ends where its singing stops (beat {L[-1]['k_end']}, sung to {sung_to:.2f}; "
       f"the breath at {BREATH - n_shift:g})")
    run("hits.py", proj)
    form = [(0, 16, "intro"), (16, 48, "verse"), (48, 80, "drop"), (80, 112, "verse"), (112, 144, "drop"),
            (16, 48, "breakdown"), (112, 144, "final"), (144, 160, "outro")]
    run("plan.py", proj, "--form", " ".join(f"{a - n_shift}-{b - n_shift}:{r}" for a, b, r in form))
    AR = C.read_json(proj / "arrangement.json")
    kit = [e for E in AR["beat"].values() for e in E]
    steps = {str(e["step"]) for e in kit if e["inst"] in ("shaker", "hats") and "step" in e}
    ev = AR["events"]
    thirds = ({str(e.get("slice")) for e in ev if e["type"] == "beat_repeat"}
              | {str(e.get("step")) for e in ev if e["type"] == "tom_fill"})
    ok(AR["remix"]["subdivision"] == 3 and steps == {"1/3"} and thirds and thirds <= {"1/3", "1/6"},
       f"plan: the kit in triplets (the shaker and the hats {sorted(steps)}, the repeats and the fills {sorted(thirds)})")
    ok(not any(e["inst"] == "ohats" for e in kit), "plan: no open hats in a triplet feel")
    ok(any(e["type"] == "echo" and e.get("line") == L[-1]["i"] for e in ev),
       f"plan: the remix's last line ({L[-1]['i']}) echoes out")
    run("render.py", proj)
    M = C.read_json(proj / "work" / "remix_meta.json")
    ok((proj / "out" / "remix.wav").exists() and not M["warnings"], f"render: the 12/8 remix, warnings {M['warnings']}")
    run("check.py", proj, "--no-png")
    R = C.read_json(proj / "work" / "check.json")
    ok(abs(R["beat_lock"]["bpm_found"] / BPM3 - 1) < 0.002, f"12/8 beat lock: {R['beat_lock']['bpm_found']} BPM found")
    role = {s["name"]: s["role"] for s in AR["sections"]}
    loud = [r for r in R["beat_lock"]["sections"] if role.get(r["section"]) in ("drop", "peak", "final")]
    ok(loud and min(r["on_grid"] for r in loud) >= 0.85,
       "12/8 beat lock in the drops, peak and final: " + ", ".join(f"{r['section']} {r['on_grid']:.0%}" for r in loud))
    for r in R["rules"]:
        ok(r["ok"], f"12/8 rule: {r['rule']} {r['note']}")
    # the same song with its triplet eighth as the remix's eighth: each of its beats a beat and a half of the remix's
    out = run("plan.py", proj, "--force", "--bpm", str(1.5 * BPM3))
    AR = C.read_json(proj / "arrangement.json")
    kit = [e for E in AR["beat"].values() for e in E]
    steps = {str(e["step"]) for e in kit if e["inst"] in ("shaker", "hats") and "step" in e}
    bars = [(s["end"] - s["start"]) / 4 for s in AR["sections"]]
    ok(AR["remix"]["q"] == 1.5 and AR["remix"]["subdivision"] == 4 and "0.25" in steps and steps <= {"0.25", "0.5"}
       and "triplet eighth" in out,
       f"plan --bpm {1.5 * BPM3:g}: a beat and a half of the remix's each of the original's (q {AR['remix']['q']}), "
       f"straight 16ths and the intro's 8ths ({sorted(steps)})")
    ok(not AR["drums"] and all(abs(x - round(x)) < 1e-6 for x in bars) and "sung phrases" in out,
       f"plan --bpm {1.5 * BPM3:g}: no original drums ({len(AR['drums'])} blocks), whole bars of the remix ({bars}), the "
       "sections from the sung phrases")
    run("render.py", proj)
    M = C.read_json(proj / "work" / "remix_meta.json")
    ok(not M["warnings"], f"render at {1.5 * BPM3:g}: warnings {M['warnings']}")
    run("check.py", proj, "--no-png")
    R = C.read_json(proj / "work" / "check.json")
    ok(abs(R["beat_lock"]["bpm_found"] / (1.5 * BPM3) - 1) < 0.002,
       f"beat lock at {1.5 * BPM3:g} (the original's beats 1.5 of the remix's): {R['beat_lock']['bpm_found']} BPM found")
    rules = {r["rule"]: r for r in R["rules"]}
    for name in ("sung lines end whole", "no voice passages overlap", "the voice cut where it is quiet",
                 "no short sound at the voice's edges"):
        ok(name in rules and rules[name]["ok"], f"at {1.5 * BPM3:g}, rule: {name} {rules.get(name, {}).get('note', '')}")


def voice_edges() -> None:
    """common.trim_edges, a passage's cut points: a breath after the last word and the previous line's tail
    ahead of the first word are cut off (heard alone, each is a fragment of voice); a short sung word closing
    the passage stays (the line ends whole); with no first line's onset only a quiet opening sound goes. And
    common.edge_sounds, check.py's rule: the same sounds when heard (over -38 dB), but a flicker in a word's
    fading end is the word's, as the trim has it."""
    print("a passage's edges: no breath after the last word, no bit of the line before")

    def tone(sec, db):
        t = np.arange(int(sec * SR)) / SR
        return 10 ** (db / 20) * np.sin(2 * np.pi * 330 * t) * np.minimum(1, t / 0.01) * np.minimum(1, (sec - t) / 0.01)

    def voice(*pieces):                    # (silence before it, seconds, dB); returns the signal and where each starts
        out, at_, t = [np.zeros(int(0.3 * SR))], [], 0.3
        for gap, sec, db in pieces:
            out += [np.zeros(int(gap * SR)), tone(sec, db)]
            at_.append(t + gap)
            t += gap + sec
        return C.st(np.concatenate(out + [np.zeros(int(0.3 * SR))])), at_

    ref = np.sqrt(0.5)                     # the loud level: the singing's 20 ms level
    v, at_ = voice((0, 1.5, 0), (0.2, 0.12, -30))
    s, e = C.trim_edges(v, 0.25, len(v) / SR, ref)
    ok(1.8 < e < 1.87 and s == 0.25, f"a breath 0.2 s after the last word: the end moved to {e:.3f} s (the word ends at 1.8)")
    v, at_ = voice((0, 1.5, 0), (0.15, 0.18, -3))
    s, e = C.trim_edges(v, 0.25, len(v) / SR, ref)
    ok(e == len(v) / SR, f"a short sung word after a gap stays: the end {e:.3f} s of {len(v) / SR:.3f}")
    v, at_ = voice((0, 0.1, -8), (0.2, 1.5, 0))
    s, e = C.trim_edges(v, 0.25, len(v) / SR, ref, first_on=at_[1])
    ok(at_[1] - 0.06 < s < at_[1] and e == len(v) / SR,
       f"the previous line's tail, 0.2 s ahead of the first word: the start moved to {s:.3f} s (the line at {at_[1]:.2f})")
    s, e = C.trim_edges(v, 0.25, len(v) / SR, ref)
    ok(s == 0.25, f"with no line's onset known, a loud short sound at the start stays (start {s:.3f})")
    v, at_ = voice((0, 0.1, -30), (0.2, 1.5, 0))
    s, e = C.trim_edges(v, 0.25, len(v) / SR, ref)
    ok(at_[1] - 0.06 < s < at_[1], f"with no line's onset known, a quiet breath ahead of it goes (start {s:.3f})")

    # check.py's rule finds the short sounds in the voice as heard, told apart where the trim tells them
    def shaped(*pts):                      # a voice at 330 Hz, its level through (seconds, dB) points
        t = np.arange(int(pts[-1][0] * SR)) / SR
        return C.st(10 ** (np.interp(t, [x for x, _ in pts], [d for _, d in pts]) / 20) * np.sin(2 * np.pi * 330 * t))
    # a word's fading end at -42 dB, a 40 ms flicker in it at -33 dB 0.25 s after the word: under -38 dB between
    # them (a listener's threshold), over the trim's -44 dB
    v = shaped((0, -120), (0.3, -120), (0.31, 0), (1.8, 0), (1.85, -42), (2.05, -42), (2.06, -33), (2.1, -33),
               (2.11, -42), (2.2, -42), (2.35, -120), (2.65, -120))
    at38 = C.sound_islands(v, ref, -38.0)
    op, cl = C.edge_sounds(v, ref)
    ok(len(at38) == 2 and at38[-1][1] - at38[-1][0] < 0.25 and cl is None and op is None
       and C.trim_edges(v, 0.0, len(v) / SR, ref)[1] == len(v) / SR,
       f"a flicker in a word's fading end is the word's: no closing sound (told apart at -38 dB it was one of "
       f"{1000 * (at38[-1][1] - at38[-1][0]):.0f} ms), and the trim keeps it")
    v, at_ = voice((0, 1.5, 0), (0.2, 0.12, -30))
    op, cl = C.edge_sounds(v, ref)
    ok(cl is not None and abs(cl[0] - at_[1]) < 0.03 and op is None,
       f"a breath 0.2 s after the last word, heard: a closing sound at {cl[0] if cl else 0:.2f} s (the breath at {at_[1]:.2f})")
    v, at_ = voice((0, 1.5, 0), (0.2, 0.12, -41))
    ok(C.edge_sounds(v, ref) == (None, None), "a breath under -38 dB after the last word is not heard: none")
    v, at_ = voice((0, 0.1, -8), (0.2, 1.5, 0))
    op, cl = C.edge_sounds(v, ref, at_[1])
    ok(op is not None and op[1] < at_[1] and C.edge_sounds(v, ref)[0] is None,
       "the tail of the line before, ahead of the first word: an opening sound; with no line's onset known, a loud one stays")


def tuned_added() -> None:
    """kit.py, common.py and plan.py: the added pitched sounds follow the chords under them."""
    import kit as KT
    import plan as PL
    print("added sounds in tune with the chords under them")
    got = [KT.note_over(c, 9) for c in (["Am"], ["E", "Am"], ["F", "G"], ["G", "Em"], [])]
    ok(got == [9, 4, 5, 7, 9], f"an impact's note in A minor over Am, E-Am, F-G, G-Em, no chord: {got} "
       "(the key's root, its fifth, the first chord's root, a shared tone, the root)")
    lad = [KT.tom_ladder(C.chord_tones(c), 9) for c in ("Am", "E")] + [KT.tom_ladder(C.chord_tones("C"), 0)]
    ok(lad == [[64, 60, 57, 52], [64, 59, 56, 52], [55, 52, 48, 43]],
       f"tom fills down the chord's tones: {lad} (over the key's chord as before: fifth, third, root, fifth below)")
    k = KT.Kit(9, True, 0.5, None)
    tails = []
    for pc in (2, 9, 10):
        x = k.impact(pc).mean(1)[int(0.9 * SR):int(2.4 * SR)]
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 19))
        f = np.fft.rfftfreq(1 << 19, 1 / SR)
        sel = (f > 20) & (f < 80)
        tails.append((float(f[sel][np.argmax(spec[sel])]), float(C.hz(KT.impact_midi(pc)))))
    ok(all(abs(a / b - 1) < 0.01 and 29 <= b < 58 for a, b in tails),
       "an impact's sub sounds on its note, 29-58 Hz: " + ", ".join(f"{a:.1f}/{b:.1f} Hz" for a, b in tails))
    a = np.zeros(12)
    a[9] = 1.0                                       # a word sung on A
    cb = np.zeros(12)
    cb[0], cb[11] = 0.8, 0.2                         # on C, gliding from B
    g = [C.harmony_gate(a, ["Am"]), C.harmony_gate(a, ["F"]), C.harmony_gate(a, ["E"]), C.harmony_gate(a, ["Am", "E"]),
         C.harmony_gate(cb, ["C"]), C.harmony_gate(cb, ["G"])]
    ok(g == [1.0, 1.0, 0.15, 0.15, 1.0, 0.15],
       f"an echo's repeat: A over Am, F kept, over E turned down (a semitone above G#); C over C kept, over G down: {g}")
    per = ({j: c for j, c in enumerate(["Am"] * 4 + ["F"] * 4 + ["C"] * 4 + ["G"] * 4)}
           | {48 + j: c for j, c in enumerate(["F"] * 4 + ["G"] * 4)})
    fit = [PL.cold_open_fit(per, 48, 56, 0, 8, 4), PL.cold_open_fit(per, 48, 56, 0, 0, 4)]
    ok(fit == [(0.5, 4), (0.0, 0)], f"a cold open sung over F-G, over an intro of Am F C G: a bar in ({fit})")


def seams_and_passages() -> None:
    """common.py: the added transition sounds at a few transitions only; the original's unused passage without voice;
    a band passage played again and again where no voice sings."""
    print("transitions and the parts without voice")
    starts = [0, 16, 48, 80, 112, 144, 176, 208, 240]       # intro verse drop verse drop peak breakdown final outro
    ev = ([dict(type="impact", at=x) for x in (8, 48, 112, 144, 208)] + [dict(type="reverse_crash", at=x) for x in (48, 112, 144, 208)]
          + [dict(type="riser", **{"from": x - 12, "to": x - 0.25}) for x in (48, 112, 208)]
          + [dict(type="downlifter", at=x - 4, beats=4) for x in (80, 176)] + [dict(type="downlifter", at=16, beats=4)]
          + [dict(type="beat_repeat", **{"from": x - h, "to": x - h + 1}) for x in (80, 176) for h in (2, 1)]
          + [dict(type="crash", at=x) for x in (48, 112, 208)] + [dict(type="snare_roll", **{"from": x - 8, "to": x - 4}) for x in (48, 112, 208)])
    before = C.seam_counts(ev, starts)
    kept, left = C.seam_budget(ev, starts, [208, 48, 144, 176])
    after = C.seam_counts(kept, starts)
    imp = sorted(e["at"] for e in kept if e["type"] == "impact")
    ok(before == {"impact": 5, "reverse_crash": 4, "riser": 3, "downlifter": 3, "beat_repeat": 2}
       and all(after[k] <= n for k, n in C.SEAM_FX.items()) and imp == [48, 208]
       and [e["at"] for e in kept if e["type"] == "downlifter"] == [172]
       and sum(e["type"] in ("crash", "snare_roll") for e in kept) == 6,
       f"added transition sounds: {before} -> {after}, impacts at {imp} (the first drop, the final), the downlifter into "
       f"the breakdown, crashes and rolls all kept; left out {left}")
    secs = [dict(k=[-4, 16], voice=False), dict(k=[16, 48], voice=True), dict(k=[48, 80], voice=True),
            dict(k=[80, 120], voice=False), dict(k=[120, 152], voice=True), dict(k=[152, 168], voice=False)]
    form = [dict(a=-4, b=16), dict(a=16, b=48), dict(a=48, b=80), dict(a=120, b=152)]
    got = [C.unused_instrumental(secs, form, 4), C.unused_instrumental(secs, form + [dict(a=80, b=112)], 4),
           C.unused_instrumental(secs[:4], form, 4)]
    ok(got == [(80.0, 112.0), None, None],
       f"the unused passage without voice: an interlude's first 8 bars; none once the form plays it; never the last "
       f"section: {got}")
    rs = [dict(name=n, start=a, end=b) for n, a, b in (("intro", 0, 16), ("drop", 16, 48), ("peak", 48, 80),
                                                       ("break", 80, 96), ("outro", 96, 112))]
    band = [[0, 16, 48], [16, 48, 48], [48, 80, 48], [80, 96, 56], [96, 112, 0]]
    rep = C.free_repeats(rs, band, [(16, 48)], 1.0)
    ok(rep == [([48.0, 80.0], ["intro", "peak", "break"])] and not C.free_repeats(rs, band, [(16, 48), (80, 96)], 1.0),
       f"a band passage in three sections without voice found ({rep}); with a voice in one of them, none")


def phrases() -> None:
    """common.phrase_sections, the song's sections from its sung lines: a verse; a chorus whose first line comes in
    three beats before its downbeat (a pickup); an interlude whose last bar has two beats (the song's bars half a bar
    off the analysis' from there on); the verse sung again (placed where its chords repeat the first time's, half a
    bar off the analysis' bars); the chorus again; a second verse of other words (on the shifted bars); the chorus a
    third time; the interlude and the outro from the analysis' sections. A refrain sung over and over in short runs
    gives no sections (the analysis' stand)."""
    print("the song's phrases from its sung lines")

    def verse(v, names):                 # four lines a bar apart, the last one shorter (room for the chorus' pickup)
        return [dict(text=f"{n}1 {n}2 {n}3", k_on=v + o, k_end=v + e) for n, o, e in zip(names, (0.1, 8, 16, 24), (6, 14, 22, 28))]

    def chorus(d):
        return [dict(text=f"{n}1 {n}2 {n}3", k_on=d + o, k_end=d + e) for n, o, e in zip("xyzw", (-3, 8, 16, 24), (3, 14, 22, 30))]
    lines = verse(16, "abcd") + chorus(48) + verse(110, "abcd") + chorus(142) + verse(174, "efgh") + chorus(206)
    per = {}
    for a, b, loop in ((0, 16, ["Am"]), (16, 48, ["Am", "F", "C", "G"]), (48, 80, ["F", "G", "Em", "Am"]), (80, 110, ["Dm"]),
                       (110, 142, ["Am", "F", "C", "G"]), (142, 174, ["F", "G", "Em", "Am"]), (174, 206, ["Am", "F", "C", "G"]),
                       (206, 238, ["F", "G", "Em", "Am"]), (238, 254, ["Am"])):
        for k in range(a, b):
            per[k] = loop[(k - a) // 2 % len(loop)]   # (a chord every two beats)
    secs = [dict(k=[a, b], label=lab, role_guess=r, voice=v) for a, b, lab, r, v in (
        (0, 16, "A", "intro", False), (16, 48, "B", "verse", True), (48, 80, "C", "chorus", True),
        (80, 108, "D", "instrumental", False), (108, 140, "B", "verse", True), (140, 172, "C", "chorus", True),
        (172, 204, "E", "verse", True), (204, 236, "C", "chorus", True), (236, 254, "F", "outro", False))]
    A = dict(grid=dict(beats_per_bar=4), chords=dict(per_beat=sorted(per.items())), sections=secs)
    got = [(s["k"], s["label"], s["role_guess"], s["pickup"], s["repeats"], s["shifted"]) for s in C.phrase_sections(A, lines) or []]
    want = [([0, 16], "A", "intro", 0, None, False), ([16, 48], "B", "verse", 0, None, False), ([48, 80], "C", "chorus", 3, None, False),
            ([80, 110], "D", "instrumental", 0, None, False), ([110, 142], "B", "verse", 0, 16, True),
            ([142, 174], "C", "chorus", 3, 48, True), ([174, 206], "E", "verse", 0, None, True),
            ([206, 238], "C", "chorus", 3, 48, True), ([238, 254], "F", "outro", 0, None, True)]
    ok(got == want, "phrases: the chorus on its downbeat after its pickup, the verse sung again where its chords repeat (half "
       "a bar off the analysis' bars), the second verse on the shifted bars: "
       + " ".join(f"{lab}{k[0]:g}-{k[1]:g}" + (f"(pickup {p:g})" if p else "") + ("'" if sh else "") for k, lab, _, p, _, sh in got))
    refrain = [dict(text="la la la" if i % 2 == 0 else "na na na", k_on=16 + 4 * i, k_end=19 + 4 * i) for i in range(16)]
    ok(C.phrase_sections(A, refrain) is None, "phrases: a refrain sung over and over in short runs gives none")


def echo_words() -> None:
    """common.last_word, the word an echo repeats: a line's last word after a breath is found where the
    voice comes back, the dip ahead of it deep; one sung on out of the word before it (the voice 3 dB down
    for 40 ms where the note changes) is found to have no breath: plan.py echoes only the first kind, and
    render.py warns about the second."""
    print("an echo's word: one after a breath, one sung on out of the word before")
    g = C.Grid(dict(bpm=120.0, t0=0.0))

    def sung(*pieces):                     # (seconds, dB, Hz) back to back as one tone; returns it and each start
        amp, f, at_, t = [np.zeros(int(0.3 * SR))], [np.full(int(0.3 * SR), 330.0)], [], 0.3
        for sec, db, fq in pieces:
            amp.append(np.full(int(sec * SR), 10 ** (db / 20)))
            f.append(np.full(int(sec * SR), float(fq)))
            at_.append(t)
            t += sec
        amp.append(np.zeros(int(0.3 * SR)))
        f.append(np.full(int(0.3 * SR), 330.0))
        a = np.convolve(np.concatenate(amp), np.ones(int(0.01 * SR)) / int(0.01 * SR), mode="same")   # (no clicks)
        return C.st(0.5 * a * np.sin(2 * np.pi * np.cumsum(np.concatenate(f)) / SR)), at_, t

    v, at_, end = sung((2.5, 0, 330), (0.15, -60, 330), (0.6, 0, 392))
    k_on, dip = C.last_word(C.envelope(v, 0.03), g, float(g.beat(end)))
    ok(abs(float(g.time(k_on)) - at_[2]) < 0.03 and dip <= C.BREATH_DB,
       f"a last word after a breath: found at {float(g.time(k_on)):.3f} s (it starts at {at_[2]:.2f}), {dip:+.0f} dB ahead of it")
    v, at_, end = sung((2.5, 0, 330), (0.04, -3, 360), (0.6, 0, 392))
    k_on, dip = C.last_word(C.envelope(v, 0.03), g, float(g.beat(end)))
    ok(dip > C.BREATH_DB, f"a last word sung on out of the one before: {dip:+.0f} dB ahead of it, no breath")


def legato_voice(blocks: int = 12, per_block: int = 4, line_s: float = 3.0, gap_s: float = 7.0, lead_s: float = 5.0):
    """A voice singing legato: blocks of lines, each line three notes sung on without a break, running into
    the next line over a breath (the voice 18 dB down for 0.15 s); after every third line a long dying tail
    instead (its last note fading over 0.4 s into a plateau that wobbles around 22 dB under the singing, as
    a held note's tail and the hall do), after every fifth a low plateau 13 dB under it for 0.4 s; a break
    of gap_s between blocks. Returns (the voice, the lines: dict(on, end, gap_from) where gap_from is where
    the voice drops before the next line)."""
    rng = np.random.default_rng(12)
    n = int((lead_s + blocks * (per_block * line_s + gap_s)) * SR)
    v, amp = np.zeros(n), np.zeros(n)
    f = np.full(n, hz(64))
    lines = []
    scale = [57, 59, 60, 62, 64, 65, 67, 69, 71, 72]
    for bi in range(blocks):
        tb = lead_s + bi * (per_block * line_s + gap_s)
        for li in range(per_block):
            on = tb + li * line_s
            last = li == per_block - 1
            k = len(lines)
            kind = "end" if last else "tail" if k % 3 == 2 else "plateau" if k % 5 == 4 else "breath"
            drop = {"end": 0.3, "tail": 0.8, "plateau": 0.4, "breath": 0.15}[kind]
            end = on + line_s - drop
            a, b = int(on * SR), int(end * SR)
            notes = rng.choice(scale, 3)
            for j, m in enumerate(notes):                       # three notes, gliding into each other
                s0, s1 = a + j * (b - a) // 3, a + (j + 1) * (b - a) // 3
                f[s0:s1] = hz(m)
            amp[a:b] = 1.0
            amp[a:a + int(0.03 * SR)] = np.linspace(0.05, 1.0, int(0.03 * SR))
            nxt = int((on + line_s) * SR)
            if kind == "breath":
                amp[b:nxt] = 10 ** (-18 / 20)
            elif kind == "plateau":
                amp[b:nxt] = 10 ** (-13 / 20)
            elif kind == "tail":
                fade = int(0.4 * SR)
                tt = np.arange(nxt - b) / SR
                lvl = np.where(tt < 0.4, -22.0 * tt / 0.4, -22.0 + 2.5 * np.sin(2 * np.pi * 7.0 * (tt - 0.4)))
                amp[b:nxt] = 10 ** (lvl / 20)
                f[b:b + fade] = f[b - 1]
                f[b + fade:nxt] = f[b - 1]
            if kind != "end":
                f[b:nxt] = f[b - 1]
            lines.append(dict(on=on, end=end if kind != "tail" else end + 0.4, gap_from=end, kind=kind))
    amp = np.convolve(amp, np.ones(int(0.012 * SR)) / int(0.012 * SR), mode="same")    # (no clicks)
    t = np.arange(n) / SR
    vib = 1 + 0.01 * np.sin(2 * np.pi * 5.5 * t)
    ph = 2 * np.pi * np.cumsum(f * vib) / SR
    for h, w in enumerate((1, 0.7, 0.5, 0.45, 0.3, 0.2, 0.12, 0.08)):
        v += w * np.sin((h + 1) * ph)
    v = 0.2 * v * amp + 0.0005 * rng.standard_normal(n) * (amp > 0.001)
    return v.astype(np.float32), lines


def legato(tmp: Path, where: Path = SCRIPTS) -> None:
    """lyrics.py on a voice singing legato for four minutes (legato_voice), its lyrics timed 0.25 s early:
    the shift kept near that (never a line's length, which puts every text on its neighbour's singing:
    every passage of a remix would then start in the middle of a line); every line found where it starts,
    to the end of the song (a 0.2 % drift of the voice's frames would put the last ones half a second
    late); every cut after a line in its breath (or the plateau, or the break), 12 dB or more under the
    singing."""
    v, truth = legato_voice()
    proj = tmp / "legato"
    (proj / "work" / "stems").mkdir(parents=True)
    sf.write(proj / "work" / "stems" / "vocals.wav", np.stack([v, v], 1), SR, subtype="FLOAT")
    C.write_json(proj / "work" / "analysis.json", dict(grid=dict(bpm=120.0, t0=0.0, beats_per_bar=4, subdivision=4),
                                                      duration_s=round(len(v) / SR, 3), sections=[], phrases=[]))
    lrc = tmp / "downloads" / "legato.lrc"
    early = 0.25
    lrc.write_text("\n".join(f"[{int(t // 60):02d}:{t % 60:05.2f}]la la la {i}" for i, ln in enumerate(truth)
                             for t in [ln["on"] - early]) + "\n", encoding="utf-8")
    run("lyrics.py", proj, "--lrc", lrc, where=where)
    J = C.read_json(proj / "work" / "lines.json")
    L, shift = J["lines"], J["source"]["shift_s"]
    ok(len(L) == len(truth) and abs(shift - early) <= 0.3,
       f"legato: the lyrics' shift {shift:+.2f} s (timed {early} s early; a line is 3 s long)")
    off = [L[i]["on"] - tr["on"] for i, tr in enumerate(truth) if i < len(L)]
    worst = max(range(len(off)), key=lambda i: abs(off[i])) if off else 0
    ok(off and all(ln["found"] for ln in L) and max(abs(x) for x in off) < 0.06,
       f"legato: every line found where it starts, to the end (worst line {worst}, {truth[worst]['kind']}, "
       f"at {truth[worst]['on']:.0f} s: {off[worst] if off else 9:+.3f} s)")
    bad = []
    for i, (ln, tr) in enumerate(zip(L, truth)):
        nxt = truth[i + 1]["on"] if i + 1 < len(truth) else len(v) / SR
        if not (tr["gap_from"] - 0.03 <= ln["quiet"] <= nxt - 0.01 and ln["quiet_db"] <= -12.0):
            bad.append(f"{i} ({tr['kind']}: {ln['quiet']:.2f} s, {ln['quiet_db']} dB; the voice drops {tr['gap_from']:.2f}-{nxt:.2f})")
    ok(not bad, "legato: every cut after a line where the voice drops before the next, 12 dB or more under it"
       + (": " + "; ".join(bad[:4]) if bad else ""))


def version_checks(tmp: Path) -> None:
    """plugin_version.py, with no network: versions compare as numbers; an installed copy finds its
    marketplace and the newest version there (on GitHub, else the marketplace's copy on this
    computer); a copy loaded before an update points to the new one; --update runs Claude Code's
    two commands, never with --yes, and names the new copy. And plugin.json and SKILL.md give the
    same version, the one the check reads."""
    import plugin_version as PV
    for a, b in (("1.4.10", "1.4.9"), ("2.0.0", "1.99.99"), ("1.5.0", "1.5.0-beta"), ("1.4.1", "1.4")):
        ok(PV.newer(a, b) and not PV.newer(b, a), f"version check: {a} is newer than {b}")
    ok(not PV.newer("1.4", "1.4.0") and not PV.newer("1.4.0", "1.4"), "version check: 1.4 and 1.4.0 are the same")
    plugins = tmp / "claude-config" / "plugins"

    def copy(ver: str) -> Path:
        root = plugins / "cache" / "mkt" / "srx" / ver
        (root / ".claude-plugin").mkdir(parents=True, exist_ok=True)
        (root / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "srx", "version": ver}), encoding="utf-8")
        return root

    def registry(ver: str, root: Path) -> None:
        (plugins / "installed_plugins.json").write_text(json.dumps({"version": 2, "plugins": {"srx@mkt": [
            {"scope": "user", "installPath": str(root), "version": ver}]}}), encoding="utf-8")

    old, new = copy("1.0.2"), copy("1.0.10")
    registry("1.0.2", old)
    clone = plugins / "marketplaces" / "mkt"
    (plugins / "known_marketplaces.json").write_text(json.dumps({"mkt": {
        "source": {"source": "git", "url": "https://github.com/someone/market.git"},
        "installLocation": str(clone), "lastUpdated": "2026-01-01T00:00:00.000Z"}}), encoding="utf-8")
    cat = json.dumps({"name": "mkt", "plugins": [{"name": "srx", "source": "./plugins/srx"}]})
    newest, asked = ["1.0.10"], []

    def fetch(url: str) -> bytes:
        asked.append(url)
        if url.endswith("/.claude-plugin/marketplace.json"):
            return cat.encode()
        if url.endswith("/plugins/srx/.claude-plugin/plugin.json"):
            return json.dumps({"name": "srx", "version": newest[0]}).encode()
        raise OSError("no such file: " + url)

    def offline(url: str) -> bytes:
        raise OSError("offline")

    info = PV.check(old, fetch)
    ok((info["status"], info["installed"], info["latest"]) == ("behind", "1.0.2", "1.0.10"),
       f"version check: 1.0.2 installed and 1.0.10 the newest is behind ({info['status']}, {info.get('reason')})")
    ok(asked and all(u.startswith("https://raw.githubusercontent.com/someone/market/HEAD/") for u in asked),
       f"version check: only the marketplace's two files on GitHub are read ({len(asked)} reads)")
    newest[0] = "1.0.2"
    ok(PV.check(old, fetch)["status"] == "up-to-date", "version check: the newest version, installed, is up-to-date")
    ok(PV.check(old, offline)["status"] == "unknown",
       "version check: offline with no copy of the marketplace on the computer is unknown")
    (clone / ".claude-plugin").mkdir(parents=True)
    (clone / ".claude-plugin" / "marketplace.json").write_text(cat, encoding="utf-8")
    (clone / "plugins" / "srx" / ".claude-plugin").mkdir(parents=True)
    (clone / "plugins" / "srx" / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": "srx", "version": "1.1.0"}), encoding="utf-8")
    info = PV.check(old, offline)
    ok((info["status"], info["latest"], info["latest_from"]) == ("behind", "1.1.0", "local"),
       f"version check: offline, the marketplace's copy on the computer is read ({info['status']} {info['latest']})")
    dev = tmp / "dev-copy"
    (dev / ".claude-plugin").mkdir(parents=True)
    (dev / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "srx", "version": "0.9.0"}), encoding="utf-8")
    asked.clear()
    ok(PV.check(dev, fetch)["status"] == "unknown" and not asked,
       "version check: a development copy is not checked against a marketplace")
    # updated after this conversation loaded 1.0.2: the task goes on with the new copy
    newest[0] = "1.0.10"
    registry("1.0.10", new)
    info = PV.check(old, fetch)
    ok(info["status"] == "updated" and Path(info["scripts"]) == new / "skills" / PV.SKILL / "scripts",
       f"version check: a copy loaded before an update points to the new one ({info['status']})")
    # --update: Claude Code's two commands (never --yes), then the new copy named
    registry("1.0.2", old)
    ran = []

    def cli_run(cmd, cwd=None):
        ran.append(cmd[1:])
        if cmd[1:3] == ["plugin", "update"]:
            registry("1.0.10", new)
        return 0, "done"

    done, _, got = PV.update(PV.check(old, fetch), run=cli_run, cli="claude")
    want = [["plugin", "marketplace", "update", "mkt"], ["plugin", "update", "srx@mkt", "--scope", "user"]]
    ok(done and ran == want and got.get("skill_md") == str(new / "skills" / PV.SKILL / "SKILL.md"),
       f"version check --update: Claude Code's two commands, then the new copy named ({ran})")
    # an update that does not take, and no command line: not updated, the commands named for the user
    registry("1.0.2", old)
    failed = PV.update(PV.check(old, fetch), run=lambda cmd, cwd=None: (1, "failed"), cli="claude")
    no_cli = PV.update(PV.check(old, fetch), run=cli_run, cli="")
    ok(not failed[0] and not no_cli[0] and len(ran) == 2
       and all("claude plugin update srx@mkt" in "\n".join(r[1]) for r in (failed, no_cli)),
       "version check --update: a failed update, or no command line, is reported with the commands to run")
    plug = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    front = (SCRIPTS.parent / "SKILL.md").read_text(encoding="utf-8").split("---")[1]
    skill_v = next((ln.split(":", 1)[1].strip().strip('"') for ln in front.splitlines()
                    if ln.strip().startswith("version:")), None)
    ok(skill_v == plug.get("version"), f"versions: plugin.json says {plug.get('version')}, SKILL.md {skill_v}")


if __name__ == "__main__":
    sys.exit(main())
