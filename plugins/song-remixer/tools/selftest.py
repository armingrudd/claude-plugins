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
the original's kick taken out; the
remix's beat found on its grid (check.py's beat lock); the voice the original's own samples; the
method's rules; the file delivered, one in the original's format for an original in WAV, MP3, FLAC,
Ogg Vorbis and Ogg Opus (and the format asked for, for one in another format), with its title, tags and
cover, nothing private copied, the lossless ones the master's own samples, the lossy ones under
-0.3 dBFS, and no file replaced without --force; the tags read from originals in each format (and from a
damaged one); the title helpers and key names; the voice's phrases as lines when there are no lyrics;
an instrumental of the same song with two notes before its first bar (no voice found, the roles from
its loudness, the pickup bar played, the kit and the bass set against the band, negative beats in --form
and --peak); the same song in 12/8 at 96 BPM, each beat divided in three, with a breath of the band in
its voice after its last line (the triplet feel found; that line ending where its singing stops, not at
the breath; the kit, the repeats and the fills in triplets and no open hats; the last line echoed; the
beat found on its grid; the rules, the shaker in triplets and the low breakdown among them); the footprint check;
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
def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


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


def make_song(beat: float = BEAT, t0: float = T0, tri: bool = False, breath: float | None = None):
    """The made-up song's parts. tri: in 12/8, each beat divided in three (the keys an arpeggio up the chord
    in triplets, the first of each three the loudest; the hats on every third). breath: a beat after the
    last line where a breath of the band sits in the voice (a separator leaves such things there)."""
    n = int((t0 + BEATS * beat + 2.5) * SR)
    band, bass, drums, voice = (np.zeros(n) for _ in range(4))
    third = beat / 3
    for bar in range(BEATS // 4):
        c, t = chord_of(bar * 4), t0 + bar * 4 * beat
        for m in TONES[c]:                                      # a pad, a bar long, and keys on 1 and 3
            ln = int(4 * beat * SR)
            at(band, t, 0.045 * partials(hz(m), ln, (1, 0.35, 0.15)) * env(ln, 0.03, 0.05))
            for b in () if tri else (0, 2):
                ln = int(1.5 * beat * SR)
                at(band, t + b * beat, 0.05 * partials(hz(m + 12), ln, (1, 0.5, 0.25, 0.12)) * env(ln, 0.002, 0.05, 4.0))
        if tri:
            ln = int(0.95 * third * SR)
            for j in range(4 * 3):
                at(band, t + j * third, (0.07 if j % 3 == 0 else 0.045)
                   * partials(hz(TONES[c][j % 3] + 12), ln, (1, 0.5, 0.25, 0.12)) * env(ln, 0.002, 0.03, 5.0))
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
            at(bass, t, 0.22 * partials(hz(ROOTS[chord_of(k)]), ln, (1, 0.45, 0.2)) * env(ln, 0.004, 0.03, 2.0))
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
            at(voice, t0 + b * beat, loud * partials(hz(m), ln, (1, 0.7, 0.5, 0.45, 0.3, 0.2, 0.12, 0.08), vib)
               * env(ln, 0.04, 0.08))
    if breath is not None:
        ln = int(0.3 * SR)
        at(voice, t0 + breath * beat, 0.05 * partials(hz(64), ln, (1, 0.6, 0.4, 0.3)) * env(ln, 0.06, 0.12))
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
    run("plan.py", proj, "--form", " ".join(f"{a - n_shift}-{b - n_shift}:{r}" for a, b, r in form), "--force")
    AR = C.read_json(proj / "arrangement.json")
    roles = [s["role"] for s in AR["sections"]]
    ok(roles == ["intro", "verse", "drop", "verse", "drop", "peak", "breakdown", "final", "outro"],
       f"plan --form: the sections, a peak added ({' '.join(roles)})")
    ok(AR["title"] == "Test Song (Beat Saber Remix)", f"the remix's title {AR['title']!r}")
    run("render.py", proj)
    M = C.read_json(proj / "work" / "remix_meta.json")
    ok((proj / "out" / "remix.wav").exists() and not M["warnings"], f"render: the remix, warnings {M['warnings']}")
    out = run("check.py", proj)
    R = C.read_json(proj / "work" / "check.json")
    print("    " + next((x for x in out.splitlines() if x.startswith("1.")), ""))
    ok(abs(R["beat_lock"]["bpm_found"] / BPM - 1) < 0.002, f"beat lock: {R['beat_lock']['bpm_found']} BPM found")
    role = {s["name"]: s["role"] for s in AR["sections"]}
    loud = [r for r in R["beat_lock"]["sections"] if role.get(r["section"]) in ("drop", "peak", "final")]
    ok(loud and min(r["on_grid"] for r in loud) >= 0.85,
       "beat lock in the drops, peak and final: " + ", ".join(f"{r['section']} {r['on_grid']:.0%}" for r in loud))
    vres = [p["residual_db"] for p in R["voice"]["passages"] if p["residual_db"] is not None]
    ok(vres and max(vres) < -90 and R["voice"]["chain_residual_db"] < -90,
       f"the voice is the original's own samples ({max(vres or [0]):.0f} dB; bus {R['voice']['chain_residual_db']} dB)")
    ok(R["harmony"]["agree"] >= 0.9, f"harmony under the voice {R['harmony']['agree']:.0%}")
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
    print("the song in 12/8 (each beat divided in three), a breath of the band after its last line")
    triplets(tmp)

    print("footprint check, version check")
    lib = tmp / "library"
    lib.mkdir()
    # (made-up names, split here so that this file does not hold them whole)
    write_tagged_wav(lib / "x.wav", song[:SR], T.id3v23({"TIT2": "Zorblax " + "Quintessa", "TPE1": "Quorble " + "Vexington"},
                                                        padding=0))
    run("footprint_check.py", lib, where=ROOT / "tools")
    run("footprint_check.py", lib, "--term", "Beat Saber Remix", where=ROOT / "tools", expect=1)
    (tmp / "empty").mkdir()
    run("footprint_check.py", tmp / "empty", where=ROOT / "tools", expect=2)
    ok(True, "footprint check: clean, a term found, an empty folder refused")
    if ".claude" not in ROOT.parts:                                         # (an installed copy would ask GitHub)
        out = run("plugin_version.py")
        ok(out.startswith("unknown"), "version check: a copy not installed from a marketplace is 'unknown'")
        ok(json.loads(out.splitlines()[1]).get("plugin") == "song-remixer", "version check: the plugin's own name")
    version_checks(tmp)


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


def triplets(tmp: Path) -> None:
    """The made-up song in 12/8 at 96 BPM (each beat divided in three), a breath of the band in its voice
    two seconds after its last line: the analysis finds the triplet feel; the last line ends where its
    singing stops, not at the breath; the plan's kit plays triplets (the shaker and the hats in thirds, the
    repeats and the fills too) and no open hats (one on each beat's last third pulls a beat finder a third
    early); the remix's last line echoes out; the remix's beat is found on its grid in the drops, the peak
    and the final; the method's rules hold (the shaker in triplets, the low breakdown)."""
    parts = make_song(beat=BEAT3, t0=T03, tri=True, breath=BREATH)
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
