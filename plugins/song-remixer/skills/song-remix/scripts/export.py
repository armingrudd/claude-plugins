"""Name, tag and deliver the remix: one file, in the original's own format (an MP3 for an MP3, a FLAC for
a FLAC, ...), tagged, with a cover.

    python export.py "<project>" [--dest "<folder>"] [--title T] [--artist A] [--genre G] [--format F] [--force]

The format is the original's (src/original.*, by its content, not its name):
- MP3: 320 kbps, constant bit rate, whatever the original's bit rate (the remix is a new master);
- WAV: the master itself, 24-bit;
- FLAC: the master's own samples, 24-bit, lossless;
- Ogg Vorbis: quality 9 (about 320 kbps);
- Ogg Opus: about 256 kbps, at 48 kHz (Opus has no 44.1 kHz).
The others keep the master's 44.1 kHz. The file is named with the original's extension when it is one
of its format's (.ogg or .opus for Opus), else the usual one (.ogg for Beat Saber's .egg).
--format mp3|wav|flac|ogg|opus writes another format: only when the user asks for one, or when the
original's format is none of these (AIFF, ...: export stops and says so; ask the user which).

The title is the arrangement's: plan.py sets "<the original's main title> (Beat Saber Remix)" (no
subtitle, version or "feat." part; see SKILL.md). The artist, album artist, composer and lyricist are
the original's; the album is the remix's own title (it is a single, track 1/1); the year is this year;
the genre Electronic; BPM and key are the remix's. The original's artist, album and year go into the
"original" frames (TOPE, TOAL, TORY; ORIGINALARTIST, ... in FLAC and Ogg). Only descriptive text is
taken from the original: never its comments, store or purchase identifiers, private frames, ratings or
lyrics. The comment holds the credits and where each section starts. The cover is the original's with
a "BEAT SABER REMIX" band and the tempo, or a plain one when the original has none.

Writes out/<title>.<ext> and out/cover.jpg; --dest copies the file there too (the user's Downloads, a
music folder): an existing file is replaced only with --force. A lossy file (MP3, Ogg) is encoded a
little under the master's level (as little as needed, at most a few dB) so that it decodes with its
peak under -0.3 dBFS: decoding overshoots a mastered peak. The file is decoded again after tagging:
tagging must leave the same samples.
"""
from __future__ import annotations

import argparse
import datetime
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import tags as T  # noqa: E402
from scipy import signal as ss  # noqa: E402

SR = C.SR
LOSSY = {   # kind: (soundfile's settings, sample rate)
    "mp3": (dict(format="MP3", subtype="MPEG_LAYER_III", compression_level=0.0, bitrate_mode="CONSTANT"), SR),
    "vorbis": (dict(format="OGG", subtype="VORBIS", compression_level=0.1), SR),     # (quality 9)
    "opus": (dict(format="OGG", subtype="OPUS", compression_level=0.5), 48000),     # (about 256 kbps)
}


def encode(path: Path, x: np.ndarray, sr: int, opts: dict, pad_db: float) -> np.ndarray:
    """x at -pad_db in a lossy format; returns the file decoded."""
    y = (x * 10 ** (-pad_db / 20)).astype(np.float32)
    with sf.SoundFile(path, "w", sr, 2, **opts) as f:
        for i in range(0, len(y), 32768):           # (one big write crashes libsndfile's MP3 encoder)
            f.write(y[i:i + 32768])
    z, _ = sf.read(path, dtype="float32", always_2d=True)
    return z


def peak_db(z: np.ndarray) -> float:
    return float(20 * np.log10(np.abs(z).max() + 1e-12))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--dest", help="a folder to copy the tagged file to (e.g. the user's Downloads)")
    ap.add_argument("--title", help="the remix's title (default: the arrangement's)")
    ap.add_argument("--artist", help="the artist (default: the original's)")
    ap.add_argument("--genre", default="Electronic")
    ap.add_argument("--format", choices=["mp3", "wav", "flac", "ogg", "opus"],
                    help="another format than the original's: only when the user asks for one")
    ap.add_argument("--force", action="store_true", help="replace a file of the same name in --dest")
    a = ap.parse_args(argv)
    P = C.Project(a.project)
    M = C.read_json(P.need(P.meta, "render.py"))
    tg = C.read_json(P.tags) if P.tags.exists() else {}
    x, sr = sf.read(P.need(P.remix, "render.py"), dtype="float32", always_2d=True)
    if sr != SR or x.shape[1] != 2:
        sys.exit(f"{P.remix} is not 44.1 kHz stereo: render it again")

    # the format: the original's
    src = next(iter(sorted(P.src.glob("original.*"))), None)
    if a.format:
        kind = "vorbis" if a.format == "ogg" else a.format
    elif src:
        kind, what = C.audio_kind(src)
        if not kind:
            sys.exit(f"the original ({src.name}) is {what}: export writes MP3, WAV, FLAC or Ogg (Vorbis, Opus). "
                     "Ask the user which, and pass --format")
    else:
        kind = tg.get("source_format")
        if kind not in C.FORMATS:
            sys.exit(f"{P.src} holds no original to take the format from: ask the user which and pass --format")
    fname, exts = C.FORMATS[kind]
    ext = src.suffix.lower() if src and src.suffix.lower() in exts else exts[0]

    title = (a.title or M.get("title") or T.remix_title(tg.get("title") or "Remix")).strip()
    artist = (a.artist or tg.get("artist") or "").strip()
    orig_title = T.main_title(tg.get("title") or "")
    year = str(datetime.date.today().year)
    bpm = float(M["bpm"])
    bpm_s = f"{bpm:.0f}" if abs(bpm - round(bpm)) < 0.05 else f"{bpm:.1f}"
    frames = {
        "TIT2": title, "TPE1": artist, "TPE2": tg.get("album_artist") or artist, "TALB": title,
        "TCOM": tg.get("composer", ""), "TEXT": tg.get("lyricist") or tg.get("composer", ""), "TYER": year,
        "TCON": a.genre, "TRCK": "1/1", "TBPM": str(int(round(bpm))), "TKEY": M.get("key", "")[:3],
        "TOPE": tg.get("artist", ""), "TOAL": tg.get("album", ""), "TORY": (tg.get("year") or "")[:4],
    }
    secs = ", ".join(f"{C.mmss(M['g0'] + M['beat'] * s['start'])} {s['name']}" for s in M["sections"])
    comment = (f"Beat Saber remix of \"{orig_title or title}\"" + (f" by {artist}" if artist else "")
               + f": {bpm_s} BPM, {M.get('key', '')}, built from the original's own voice, band and drums. "
               f"Sections: {secs}.")
    cover_src = next((p for p in P.work.glob("cover_src.*")), None)
    cover = T.make_cover(cover_src.read_bytes() if cover_src else None, P.out / "cover.jpg", band="BEAT SABER REMIX",
                         sub=f"{bpm_s} BPM", title=orig_title or title, artist=artist)

    out = P.out / f"{T.safe_filename(title)}{ext}"
    if out.resolve() == P.remix.resolve():
        sys.exit(f"the title {title!r} would overwrite the master ({P.remix.name}): pass another --title")

    def tag(fn, *args, **kw):
        try:
            fn(out, frames, comment, cover, *args, **kw)
        except (ValueError, OSError, struct.error) as e:
            sys.exit(f"{out.name} could not be tagged ({e}): a bug, report it")

    if kind == "wav":
        shutil.copyfile(P.remix, out)
        tag(T.tag_wav)
        z, _ = sf.read(out, dtype="float32", always_2d=True)
        same = z.shape == x.shape and np.array_equal(z, x)
        note = "24-bit, the master itself"
    elif kind == "flac":
        xi, _ = sf.read(P.remix, dtype="int32", always_2d=True)          # (the master's 24-bit samples, exactly)
        sf.write(out, xi, SR, format="FLAC", subtype="PCM_24")
        tag(T.tag_flac)
        z, _ = sf.read(out, dtype="int32", always_2d=True)
        same = z.shape == xi.shape and np.array_equal(z, xi)
        note = f"24-bit, lossless: the master's own samples, {out.stat().st_size / 1e6:.1f} MB"
    else:
        opts, rate = LOSSY[kind]
        y = x if rate == SR else ss.resample_poly(x, 160, 147, axis=0).astype(np.float32)   # (44.1 to 48 kHz)
        pad = 0.5
        try:
            for tries in range(4):
                z = encode(out, y, rate, opts, pad)
                pk = peak_db(z)
                if pk <= -0.3 or tries == 3:
                    break
                pad += pk + 0.3 + 0.05
        except Exception as e:  # noqa: BLE001
            out.unlink(missing_ok=True)
            sys.exit(f"cannot write {fname} ({type(e).__name__}: {e}): this soundfile/libsndfile cannot "
                     "(soundfile 0.12+ with libsndfile 1.1+ can: pip install -U soundfile), or ask the user "
                     "for another format (--format)")
        kbps = out.stat().st_size * 8 / (len(z) / rate) / 1000
        if kind == "mp3":
            tag(T.tag_mp3, v1_comment=f"Beat Saber Remix {bpm_s} BPM")
        else:
            tag(T.tag_ogg)
        z2, _ = sf.read(out, dtype="float32", always_2d=True)
        same = z2.shape == z.shape and np.array_equal(z2, z)
        note = (f"{kbps:.0f} kbps{f', {rate / 1000:g} kHz' if rate != SR else ''}, {pad:.2f} dB under the master, "
                f"decoded peak {pk:.2f} dBFS")
        if pk > -0.3:
            note += " (still over -0.3 dBFS after 4 tries)"
    if not same:
        sys.exit(f"{out.name}: tagging changed its audio: a bug, report it")
    print(f"{fname}: {out}  ({note})")

    # read the tags back: what a player shows
    t = T.read_tags(out)
    bad = [k for k, want in (("title", title), ("artist", artist)) if (t.get(k) or "") != want]
    if bad or not t.get("cover"):
        sys.exit(f"{out.name}: the tags did not read back ({', '.join(bad) or 'cover'}): a bug, report it")
    print(f"tags: \"{title}\" by {artist or '(no artist)'}, album \"{title}\", {year}, {a.genre}, {bpm_s} BPM, "
          f"key {frames['TKEY']}, cover {len(cover) // 1024} KB")

    if a.dest:
        d = Path(a.dest).expanduser()
        if not d.is_dir():
            sys.exit(f"{d} is not a folder")
        q = d / out.name
        if q.exists() and not a.force:
            sys.exit(f"{q} exists: pass --force to replace it (ask the user first: it may be a version they keep)")
        shutil.copyfile(out, q)
        print(f"copied to {q}  ({q.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
