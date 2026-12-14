"""The cover art embedded in an audio file (no extra libraries): ID3v2 (mp3), FLAC and MP4/M4A.

    python cover_art.py "<audio file>" "<song folder>"   # write the folder's cover from the file's art

The song's Info.dat is pointed at the new cover (an older cover file stays in the folder).
embedded_cover() returns the image bytes and their extension (".jpg" or ".png"), or None when the
file has none. The mapping wiki wants a cover square, at least 256 px and best no more than 512 px
(COVER_MIN, COVER_MAX): image_size() reads a PNG's or JPEG's size from its header, cover_notes() says
what a cover of that size lacks, and fit_cover() makes it so (the middle square of a wider or taller
picture, scaled into the range), with Pillow when it is installed; without it the art stays as it is.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))     # (python -I leaves the script's own folder out: bsmap)

COVER_MIN, COVER_MAX = 256, 512     # the mapping wiki's cover: square, at least 256 px, best no more than 512 px
_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}    # (JPEG frame headers)
FRONT_COVER = 3                     # the picture type of the front cover (ID3, FLAC): taken before any other


def image_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) of a PNG or JPEG image from its header, or None for anything else."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 <= len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m in _SOF:                                       # (length, precision, height, width)
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        if m == 0xFF:                                       # (a fill byte)
            i += 1
        elif m in (0x01, 0xD8) or 0xD0 <= m <= 0xD7:        # (markers with no length)
            i += 2
        else:
            i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return None


def cover_notes(size: tuple[int, int]) -> list[str]:
    """What a cover of this size lacks by the mapping wiki (none when it is fine)."""
    w, h = size
    out = []
    if w != h:
        out.append(f"not square ({w}×{h})")
    if min(w, h) < COVER_MIN:
        out.append(f"smaller than {COVER_MIN} px ({w}×{h})")
    if max(w, h) > COVER_MAX:
        out.append(f"larger than {COVER_MAX} px ({w}×{h})")
    return out


def fit_cover(img: bytes, ext: str) -> tuple[bytes, str]:
    """The cover as the mapping wiki wants it: the middle square of a wider or taller picture, scaled
    to COVER_MIN-COVER_MAX px, in its own format. Needs Pillow: without it, or for a picture it cannot
    read, the image comes back as it is (fit or not: check.py's note says so)."""
    size = image_size(img)
    if size and not cover_notes(size):
        return img, ext
    try:
        from PIL import Image
    except ImportError:
        return img, ext
    import io
    try:
        im = Image.open(io.BytesIO(img))
        im.load()
    except Exception:  # noqa: BLE001  (not a picture Pillow reads: left as it is)
        return img, ext
    if im.mode not in ("RGB", "RGBA", "L", "LA"):           # (a palette or 16-bit picture scales badly as it is)
        im = im.convert("RGBA" if ext == ".png" else "RGB")
    w, h = im.size
    s = min(w, h)
    if w != h:
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    side = min(COVER_MAX, max(COVER_MIN, s))
    if side != s:
        im = im.resize((side, side), getattr(Image, "Resampling", Image).LANCZOS)
    out = io.BytesIO()
    if ext == ".png":
        im.save(out, "PNG", optimize=True)
    else:
        im.convert("RGB").save(out, "JPEG", quality=92)
    return out.getvalue(), ext


def _kind(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    return None


def _syncsafe(b: bytes) -> int:
    return (b[0] << 21) | (b[1] << 14) | (b[2] << 7) | b[3]


def _resync(b: bytes) -> bytes:
    """ID3 unsynchronisation undone: every 0xFF 0x00 back to 0xFF."""
    return b.replace(b"\xff\x00", b"\xff")


def _picture(body: bytes, pic22: bool) -> tuple[int, bytes] | None:
    """(picture type, image) of an ID3 picture frame's body (v2.2 PIC: encoding, a 3-letter format, the
    type; APIC: encoding, a mime type ended by a zero, the type; then a description), or None when it holds
    no JPEG or PNG."""
    try:
        enc = body[0]
        if pic22:
            ptype, j = body[4], 5
        else:
            j = body.index(b"\x00", 1) + 1                  # (the mime type)
            ptype, j = body[j], j + 1
        # the description, ended by one zero (latin-1, utf-8) or two (utf-16)
        if enc in (1, 2):
            while j + 1 < len(body) and body[j:j + 2] != b"\x00\x00":
                j += 2
            j += 2
        else:
            j = body.index(b"\x00", j) + 1
    except (IndexError, ValueError):
        return None
    img = body[j:]
    return (ptype, img) if _kind(img) else None


def _id3(buf: bytes) -> bytes | None:
    """The front cover of an ID3v2 tag (v2.2 PIC, v2.3 and v2.4 APIC frames; else its first picture), or
    None. Until 1.9.1 a v2.2 picture's description was read a byte early (one of type 0, or with a UTF-16
    description, was not found), the first picture was taken whatever it shows (a back cover stored first
    became the song's cover), and an unsynchronised tag's or a v2.4 frame's extra bytes were kept in the
    picture (it broke)."""
    if buf[:3] != b"ID3" or len(buf) < 10:
        return None
    ver, flags = buf[3], buf[5]
    tag = buf[10:min(len(buf), 10 + _syncsafe(buf[6:10]))]
    if flags & 0x80 and ver < 4:                            # (unsynchronised as a whole, v2.2 and v2.3)
        tag = _resync(tag)
    i, end = 0, len(tag)
    if flags & 0x40 and ver >= 3:                           # an extended header: skip it
        i += (_syncsafe(tag[0:4]) if ver == 4 else int.from_bytes(tag[0:4], "big")) + (0 if ver == 4 else 4)
    found = []
    while i + (6 if ver == 2 else 10) <= end:
        if ver == 2:
            fid, sz, hdr, ff = tag[i:i + 3], int.from_bytes(tag[i + 3:i + 6], "big"), 6, 0
        else:
            fid = tag[i:i + 4]
            sz = _syncsafe(tag[i + 4:i + 8]) if ver == 4 else int.from_bytes(tag[i + 4:i + 8], "big")
            hdr, ff = 10, tag[i + 9]                        # (the frame's format flags)
        if not fid.strip(b"\x00") or sz <= 0:
            break
        body = tag[i + hdr:i + hdr + sz]
        i += hdr + sz
        if fid not in (b"APIC", b"PIC"):
            continue
        if ver == 4:
            if ff & 0x0C:                                   # (compressed or encrypted: not read)
                continue
            body = body[(1 if ff & 0x40 else 0) + (4 if ff & 0x01 else 0):]   # (a group's byte, the data length)
            if ff & 0x02 or flags & 0x80:                   # (unsynchronised)
                body = _resync(body)
        elif ver == 3:
            if ff & 0xC0:                                   # (compressed or encrypted: not read)
                continue
            body = body[1 if ff & 0x20 else 0:]             # (a group's byte)
        got = _picture(body, ver == 2)
        if got:
            found.append(got)
    return next((img for t, img in found if t == FRONT_COVER), found[0][1] if found else None)


def _flac(buf: bytes) -> bytes | None:
    """The front cover among a FLAC file's PICTURE blocks (else its first picture), or None. Until 1.9.1 the
    first picture was taken whatever it shows."""
    if buf[:4] != b"fLaC":
        return None
    i = 4
    found = []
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
                found.append((int.from_bytes(b[0:4], "big"), img))
        if last:
            break
        i += 4 + n
    return next((img for t, img in found if t == FRONT_COVER), found[0][1] if found else None)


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
    img, ext = fit_cover(*got)
    out = Path(args[1]) / ("cover" + ext)
    out.write_bytes(img)
    print(out)
    was = set_cover(args[1], out.name)
    if was is not None:
        print(f"Info.dat now shows {out.name}" + (f" (it showed {was}, which stays in the folder)" if was else ""))


if __name__ == "__main__":
    main()
