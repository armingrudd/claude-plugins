"""The cover art embedded in an audio file (no extra libraries): ID3v2 (mp3), FLAC and MP4/M4A.

    python cover_art.py "<audio file>" "<song folder>"   # write the folder's cover from the file's art

The song's Info.dat is pointed at the new cover (an older cover file stays in the folder).
embedded_cover() returns the image bytes and their extension (".jpg" or ".png"), or None when the
file has none.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))     # (python -I leaves the script's own folder out: bsmap)


def _kind(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    return None


def _syncsafe(b: bytes) -> int:
    return (b[0] << 21) | (b[1] << 14) | (b[2] << 7) | b[3]


def _id3(buf: bytes) -> bytes | None:
    if buf[:3] != b"ID3" or len(buf) < 10:
        return None
    ver = buf[3]
    size = _syncsafe(buf[6:10])
    i, end = 10, min(len(buf), 10 + size)
    if buf[5] & 0x40 and ver >= 3:                          # an extended header: skip it
        i += (_syncsafe(buf[10:14]) if ver == 4 else int.from_bytes(buf[10:14], "big")) + (0 if ver == 4 else 4)
    while i + (6 if ver == 2 else 10) <= end:
        if ver == 2:
            fid, sz, hdr = buf[i:i + 3], int.from_bytes(buf[i + 3:i + 6], "big"), 6
        else:
            fid = buf[i:i + 4]
            sz = _syncsafe(buf[i + 4:i + 8]) if ver == 4 else int.from_bytes(buf[i + 4:i + 8], "big")
            hdr = 10
        if not fid.strip(b"\x00") or sz <= 0:
            break
        body = buf[i + hdr:i + hdr + sz]
        if fid in (b"APIC", b"PIC"):
            enc = body[0]
            if fid == b"PIC":
                j = 4                                       # (encoding, 3-letter format, picture type)
            else:
                j = body.index(b"\x00", 1) + 1               # (the mime type)
                j += 1                                      # (picture type)
            # the description, ended by one zero (latin-1, utf-8) or two (utf-16)
            if enc in (1, 2):
                while j + 1 < len(body) and body[j:j + 2] != b"\x00\x00":
                    j += 2
                j += 2
            else:
                j = body.index(b"\x00", j) + 1
            img = body[j:]
            if _kind(img):
                return img
        i += hdr + sz
    return None


def _flac(buf: bytes) -> bytes | None:
    if buf[:4] != b"fLaC":
        return None
    i = 4
    while i + 4 <= len(buf):
        last, typ = buf[i] & 0x80, buf[i] & 0x7F
        n = int.from_bytes(buf[i + 1:i + 4], "big")
        if typ == 6:                                        # PICTURE
            b = buf[i + 4:i + 4 + n]
            j = 4
            j += 4 + int.from_bytes(b[j:j + 4], "big")       # mime
            j += 4 + int.from_bytes(b[j:j + 4], "big")       # description
            j += 16                                         # width, height, depth, colours
            ln = int.from_bytes(b[j:j + 4], "big")
            img = b[j + 4:j + 4 + ln]
            if _kind(img):
                return img
        if last:
            break
        i += 4 + n
    return None


def _mp4(buf: bytes) -> bytes | None:
    k = buf.find(b"covr")
    if k < 0:
        return None
    d = buf.find(b"data", k)
    if d < 0:
        return None
    n = int.from_bytes(buf[d - 4:d], "big")
    img = buf[d + 12:d - 4 + n]
    return img if _kind(img) else None


def embedded_cover(path: str | Path) -> tuple[bytes, str] | None:
    """(image bytes, ".jpg"/".png") of the art embedded in the audio file, or None."""
    p = Path(path)
    try:
        head = p.read_bytes()[:16]
    except OSError:
        return None
    buf = None
    if head[:3] == b"ID3":
        size = 10 + _syncsafe(head[6:10])
        with open(p, "rb") as f:
            buf = f.read(size)
        img = _id3(buf)
    elif head[:4] == b"fLaC":
        with open(p, "rb") as f:
            buf = f.read(16 * 1024 * 1024)
        img = _flac(buf)
    elif head[4:8] == b"ftyp":
        buf = p.read_bytes()
        img = _mp4(buf)
    else:
        img = None
    return (img, _kind(img)) if img else None


def set_cover(folder: str | Path, name: str) -> str | None:
    """Point the song's Info.dat at the cover file `name` (v2 `_coverImageFilename`, v4
    `coverImageFilename`). Returns the name it showed before ("" for none), or None when it already
    shows `name` or the folder has no Info.dat."""
    import json
    import bsmap
    try:
        path = bsmap._find_info(Path(folder))
    except FileNotFoundError:
        return None
    info = bsmap.read_json(path)
    if "_coverImageFilename" in info or "coverImageFilename" in info:
        key = "_coverImageFilename" if "_coverImageFilename" in info else "coverImageFilename"
    else:
        key = "coverImageFilename" if str(info.get("version", "")).startswith("4") else "_coverImageFilename"
    old = info.get(key)
    if old == name:
        return None
    info[key] = name
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return old or ""


def main(argv=None):
    args = (argv or sys.argv[1:])
    if len(args) != 2:
        sys.exit(__doc__)
    got = embedded_cover(args[0])
    if not got:
        sys.exit(f"no cover art in {args[0]}")
    img, ext = got
    out = Path(args[1]) / ("cover" + ext)
    out.write_bytes(img)
    print(out)
    was = set_cover(args[1], out.name)
    if was is not None:
        print(f"Info.dat now shows {out.name}" + (f" (it showed {was}, which stays in the folder)" if was else ""))


if __name__ == "__main__":
    main()
