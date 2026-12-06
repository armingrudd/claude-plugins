"""Start a remix project from a song file.

    python prepare.py "<song file>" "<project folder>" [--title T] [--artist A] [--force]

Copies the song into <project>/src/ (it is never changed), decodes it to work/source.wav (44.1 kHz,
stereo, 32-bit float: every later step reads that), reads its tags and cover into
work/source_tags.json and work/cover_src.*, and prints what it found, its format too: export.py
delivers the remix in the same format. --title and --artist set what the tags lack or have wrong
(they are what lyrics.py searches for and what the remix's tags start from).

Reads MP3, WAV, FLAC, Ogg Vorbis and Opus (what libsndfile reads). An M4A/AAC or WMA file must be
converted to one of those first.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import tags as T  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("project")
    ap.add_argument("--title")
    ap.add_argument("--artist")
    ap.add_argument("--force", action="store_true", help="start again in a folder that already has a project")
    a = ap.parse_args(argv)

    song = Path(a.song).resolve()
    if not song.is_file():
        sys.exit(f"no such file: {song}")
    if song.suffix.lower() in (".m4a", ".aac", ".mp4", ".wma", ".alac"):
        sys.exit(f"{song.suffix} cannot be read here: convert it to FLAC, WAV or MP3 first")
    P = C.Project(a.project)
    if P.source_wav.exists() and not a.force:
        sys.exit(f"{P.root} already holds a project (work/source.wav): pass --force to start it again")
    for d in (P.src, P.work, P.stems, P.out):
        d.mkdir(parents=True, exist_ok=True)

    dst = P.src / ("original" + song.suffix.lower())
    if dst.resolve() != song:
        for old in P.src.glob("original.*"):
            if old.resolve() != song:
                old.unlink()
        shutil.copyfile(song, dst)
    try:
        x = C.load_audio(dst)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"cannot decode {song.name}: {e}")
    C.write_audio(P.source_wav, x)
    kind, what = C.audio_kind(dst)

    t = T.read_tags(dst)
    cover = t.pop("cover", None)
    mime = t.pop("cover_mime", None) or "image/jpeg"
    for old in P.work.glob("cover_src.*"):
        old.unlink()
    if cover:
        ext = ".png" if cover[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        (P.work / f"cover_src{ext}").write_bytes(cover)
    if a.title:
        t["title"] = a.title
    if a.artist:
        t["artist"] = a.artist
    if not t.get("title"):
        t["title"] = T.main_title(song.stem.split(" - ", 1)[-1] if " - " in song.stem else song.stem)
        t["title_from"] = "file name"
    t["source_file"] = song.name
    t["source_format"] = kind                         # (export.py delivers the remix in it)
    t["duration_s"] = round(len(x) / C.SR, 3)
    t["has_cover"] = bool(cover)
    C.write_json(P.tags, t)

    pk = float(np.abs(x).max())
    st = C.short_term(x)
    print(f"project      {P.root}")
    print(f"source       {song.name} ({what}): {C.mmss(len(x) / C.SR)} ({len(x) / C.SR:.2f} s), "
          f"peak {20 * np.log10(pk + 1e-12):.1f} dBFS, loudness {C.lufs(x):.1f} LUFS (ungated), "
          f"loud parts (p90 of 3 s) {np.percentile(st, 90):.1f}")
    if kind:
        print(f"  the remix is delivered as {C.FORMATS[kind][0]}, the original's format")
    else:
        print("  export.py writes MP3, WAV, FLAC or Ogg, not this format: ask the user which one (--format)")
    for k in ("title", "artist", "album_artist", "album", "composer", "lyricist", "year", "genre", "track", "bpm", "key"):
        if t.get(k):
            print(f"  {k:<12} {t[k]}")
    print(f"  cover        {'yes, ' + mime if cover else 'none (the remix gets a plain one)'}")
    if t.get("title_from"):
        print("  (no title tag: taken from the file name; pass --title if it is wrong)")
    if not t.get("artist"):
        print("  (no artist tag: pass --artist, lyrics.py and the remix's tags need it)")


if __name__ == "__main__":
    main()
