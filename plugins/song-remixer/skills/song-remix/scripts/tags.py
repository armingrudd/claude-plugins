"""Reading the original's tags and writing the remix's, with no tag library: ID3v2.2/2.3/2.4 and ID3v1
(MP3, and the "id3 " chunk of a WAV), RIFF INFO (WAV) and Vorbis comments (FLAC, Ogg Vorbis, Ogg Opus).
The remix's file gets the tags its format is read by:
- MP3: an ID3v2.3 tag in UTF-16 (Windows Explorer, phones and players read it) plus ID3v1.1 at the end;
- WAV: RIFF INFO plus the same ID3v2.3 tag in an "id3 " chunk;
- FLAC: a PICTURE block (the cover) and a Vorbis comment block;
- Ogg (Vorbis or Opus): a new comment header, the cover in it as METADATA_BLOCK_PICTURE, the pages
  after it numbered again.
Writing changes only the tags: the audio decodes to the same samples (export.py checks that).

Only descriptive text and the cover are read from the original. Store frames that identify the copy
(PRIV, UFID, purchase data, private comments) are never read into the remix.

    read_tags(path) -> dict   title, artist, album_artist, album, composer, lyricist, year, genre, track,
                              disc, bpm, key, language, comment, cover (bytes or None), cover_mime
    remix_title(title, suffix="Beat Saber Remix") -> "<main title> (<suffix>)"
    make_cover(src_bytes, dst, band_text, sub_text, title, artist) -> JPEG bytes
    tag_mp3(path, frames, comment, cover, v1_comment), tag_wav(path, frames, comment, cover),
    tag_flac(path, frames, comment, cover), tag_ogg(path, frames, comment, cover)
    (frames: ID3v2.3 text frames, {"TIT2": title, "TPE1": artist, ...}; FLAC and Ogg get them as
    Vorbis comments, TITLE, ARTIST, ...)
"""
from __future__ import annotations

import base64
import io
import re
import struct
import zlib
from pathlib import Path

# frames that may be copied from an original's ID3 tag (descriptive text only)
TEXT_FRAMES = {"TIT2": "title", "TPE1": "artist", "TPE2": "album_artist", "TALB": "album", "TCOM": "composer",
               "TEXT": "lyricist", "TYER": "year", "TDRC": "year", "TORY": "year", "TDOR": "year", "TCON": "genre",
               "TRCK": "track", "TPOS": "disc", "TBPM": "bpm", "TKEY": "key", "TLAN": "language",
               # ID3v2.2's three-letter names
               "TT2": "title", "TP1": "artist", "TP2": "album_artist", "TAL": "album", "TCM": "composer",
               "TXT": "lyricist", "TYE": "year", "TCO": "genre", "TRK": "track", "TPA": "disc", "TBP": "bpm",
               "TKE": "key", "TLA": "language"}
VORBIS = {"TITLE": "title", "ARTIST": "artist", "ALBUMARTIST": "album_artist", "ALBUM ARTIST": "album_artist",
          "ALBUM": "album", "COMPOSER": "composer", "LYRICIST": "lyricist", "DATE": "year", "YEAR": "year",
          "GENRE": "genre", "TRACKNUMBER": "track", "DISCNUMBER": "disc", "BPM": "bpm", "INITIALKEY": "key",
          "KEY": "key", "LANGUAGE": "language"}
RIFF = {"INAM": "title", "IART": "artist", "IPRD": "album", "ICRD": "year", "IGNR": "genre", "ITRK": "track",
        "IMUS": "composer", "IWRI": "lyricist", "ICMT": "comment"}
# the remix's ID3 frames as Vorbis comments (FLAC, Ogg); TRCK "n/total" becomes TRACKNUMBER and TRACKTOTAL
VORBIS_OUT = (("TIT2", "TITLE"), ("TPE1", "ARTIST"), ("TPE2", "ALBUMARTIST"), ("TALB", "ALBUM"),
              ("TCOM", "COMPOSER"), ("TEXT", "LYRICIST"), ("TYER", "DATE"), ("TCON", "GENRE"), ("TBPM", "BPM"),
              ("TKEY", "KEY"), ("TOPE", "ORIGINALARTIST"), ("TOAL", "ORIGINALALBUM"), ("TORY", "ORIGINALDATE"))
PNG = b"\x89PNG\r\n\x1a\n"
ID3V1_GENRES = ["Blues", "Classic Rock", "Country", "Dance", "Disco", "Funk", "Grunge", "Hip-Hop", "Jazz", "Metal",
                "New Age", "Oldies", "Other", "Pop", "R&B", "Rap", "Reggae", "Rock", "Techno", "Industrial",
                "Alternative", "Ska", "Death Metal", "Pranks", "Soundtrack", "Euro-Techno", "Ambient", "Trip-Hop",
                "Vocal", "Jazz+Funk", "Fusion", "Trance", "Classical", "Instrumental", "Acid", "House", "Game",
                "Sound Clip", "Gospel", "Noise", "AlternRock", "Bass", "Soul", "Punk", "Space", "Meditative",
                "Instrumental Pop", "Instrumental Rock", "Ethnic", "Gothic", "Darkwave", "Techno-Industrial",
                "Electronic"]


# ================================================================ reading
def _syncsafe(b) -> int:
    return (b[0] << 21) | (b[1] << 14) | (b[2] << 7) | b[3]


def _unsync(b: bytes) -> bytes:
    return b.replace(b"\xff\x00", b"\xff")


def _text(enc: int, b: bytes) -> str:
    codec = {0: "latin-1", 1: "utf-16", 2: "utf-16-be", 3: "utf-8"}.get(enc, "latin-1")
    try:
        s = b.decode(codec, errors="replace")
    except Exception:
        s = b.decode("latin-1", errors="replace")
    return s.replace("\ufeff", "").strip("\x00").strip()


def _split_term(enc: int, b: bytes):
    if enc in (1, 2):
        for i in range(0, len(b) - 1, 2):
            if b[i] == 0 and b[i + 1] == 0:
                return b[:i], b[i + 2:]
        return b, b""
    i = b.find(b"\x00")
    return (b, b"") if i < 0 else (b[:i], b[i + 1:])


def _id3v2_frames(data: bytes):
    """[(frame id, body)] of an ID3v2 tag at the start of data (versions 2.2 to 2.4)."""
    if data[:3] != b"ID3" or len(data) < 10:
        return []
    ver, flags, size = data[3], data[5], _syncsafe(data[6:10])
    body = data[10:10 + size]
    if flags & 0x80 and ver < 4:
        body = _unsync(body)
    pos, out = 0, []
    if flags & 0x40 and ver >= 3 and len(body) >= 4:
        pos = _syncsafe(body[0:4]) if ver == 4 else int.from_bytes(body[0:4], "big") + 4
    idl, szl = (3, 3) if ver == 2 else (4, 4)
    hl = idl + szl + (0 if ver == 2 else 2)
    while pos + hl <= len(body):
        fid = body[pos:pos + idl]
        if not fid or fid[0] == 0 or not re.fullmatch(rb"[A-Z0-9]+", fid):
            break
        raw = body[pos + idl:pos + idl + szl]
        fsz = (_syncsafe(raw) if ver == 4 else int.from_bytes(raw, "big"))
        fflags = body[pos + 8:pos + 10] if ver > 2 else b"\x00\x00"
        fb = body[pos + hl:pos + hl + fsz]
        if ver == 4 and fflags[1] & 0x02:
            fb = _unsync(fb)
        if ver == 4 and fflags[1] & 0x01:
            fb = fb[4:]                                   # data length indicator
        out.append((fid.decode("latin-1"), fb))
        pos += hl + fsz
    return out


def _from_id3(frames, t: dict) -> None:
    for fid, b in frames:
        if b:
            try:
                _id3_frame(fid, b, t)
            except (IndexError, ValueError):              # (a damaged frame: the others are still read)
                continue


def _id3_frame(fid: str, b: bytes, t: dict) -> None:
    if fid in TEXT_FRAMES and fid.startswith("T"):
        v = _text(b[0], b[1:]).split("\x00")[0].strip()
        key = TEXT_FRAMES[fid]
        if v and not t.get(key):
            t[key] = v
    elif fid in ("COMM", "COM") and not t.get("comment"):
        desc, val = _split_term(b[0], b[4:])
        d = _text(b[0], desc).lower()
        if not d or d in ("description", "comment"):      # (named comments are players' or stores' private notes)
            t["comment"] = _text(b[0], val)
    elif fid in ("APIC", "PIC") and t.get("cover") is None:
        enc = b[0]
        if fid == "APIC":
            mime, rest = b[1:].split(b"\x00", 1)          # (no terminator: ValueError, a damaged frame)
            mime = mime.decode("latin-1", "replace") or "image/jpeg"
        else:
            mime, rest = {"PNG": "image/png"}.get(b[1:4].decode("latin-1", "replace").upper(), "image/jpeg"), b[4:]
        ptype, rest = rest[0], rest[1:]
        _, img = _split_term(enc, rest)
        if img and (ptype == 3 or t.get("_any_pic") is None):
            t["_any_pic"] = (img, mime)
            if ptype == 3:
                t["cover"], t["cover_mime"] = img, mime


def _from_id3v1(data: bytes, t: dict) -> None:
    v1 = data[-128:]
    if v1[:3] != b"TAG":
        return
    f = lambda a, b: v1[a:b].split(b"\x00")[0].decode("latin-1", "replace").strip()
    for key, val in (("title", f(3, 33)), ("artist", f(33, 63)), ("album", f(63, 93)), ("year", f(93, 97))):
        if val and not t.get(key):
            t[key] = val
    if v1[125] == 0 and v1[126] and not t.get("track"):
        t["track"] = str(v1[126])
    if v1[127] < len(ID3V1_GENRES) and not t.get("genre"):
        t["genre"] = ID3V1_GENRES[v1[127]]


def _vorbis_block(b: bytes, t: dict) -> None:
    try:
        n = struct.unpack("<I", b[:4])[0]
        pos = 4 + n
        count = struct.unpack("<I", b[pos:pos + 4])[0]
        pos += 4
        for _ in range(count):
            ln = struct.unpack("<I", b[pos:pos + 4])[0]
            s = b[pos + 4:pos + 4 + ln].decode("utf-8", "replace")
            pos += 4 + ln
            if "=" in s:
                k, v = s.split("=", 1)
                ku = k.upper()
                key = VORBIS.get(ku)
                if key and v.strip() and not t.get(key):
                    t[key] = v.strip()
                elif ku == "COMMENT" and not t.get("comment"):
                    t["comment"] = v.strip()
                elif ku in ("METADATA_BLOCK_PICTURE", "COVERART"):
                    try:
                        img = base64.b64decode(v)
                    except ValueError:
                        continue
                    if ku == "METADATA_BLOCK_PICTURE":       # (Ogg: a FLAC picture block in base64)
                        _flac_picture(img, t)
                    elif t.get("cover") is None:              # (its older form: the image alone)
                        t["cover"], t["cover_mime"] = img, "image/png" if img[:8] == PNG else "image/jpeg"
    except Exception:
        pass


def _flac_picture(b: bytes, t: dict) -> None:
    try:
        ptype = struct.unpack(">I", b[:4])[0]
        ml = struct.unpack(">I", b[4:8])[0]
        mime = b[8:8 + ml].decode("latin-1")
        pos = 8 + ml
        dl = struct.unpack(">I", b[pos:pos + 4])[0]
        pos += 4 + dl + 16
        n = struct.unpack(">I", b[pos:pos + 4])[0]
        img = b[pos + 4:pos + 4 + n]
        if ptype == 3 or t.get("cover") is None:
            t["cover"], t["cover_mime"] = img, mime
    except Exception:
        pass


def _from_flac(data: bytes, t: dict) -> None:
    pos = 4
    while pos + 4 <= len(data):
        h = data[pos]
        n = int.from_bytes(data[pos + 1:pos + 4], "big")
        b = data[pos + 4:pos + 4 + n]
        if h & 0x7F == 4:
            _vorbis_block(b, t)
        elif h & 0x7F == 6:
            _flac_picture(b, t)
        pos += 4 + n
        if h & 0x80:
            break


def _ogg_head_packets(data: bytes, want: int = 2) -> list:
    """The first `want` packets of the file's Vorbis or Opus stream, put together from its pages (a
    comment header with a cover spans several pages), or [] when there are not that many."""
    done: dict = {}                                   # serial -> its packets
    part: dict = {}                                   # serial -> the packet it has begun
    codec = None
    pos = 0
    while pos + 27 <= len(data) and data[pos:pos + 4] == b"OggS":
        if codec is None and not data[pos + 5] & 0x02:
            return []                                 # (every stream begins on the first pages: none is Vorbis/Opus)
        ns = data[pos + 26]
        lace = data[pos + 27:pos + 27 + ns]
        serial = struct.unpack("<I", data[pos + 14:pos + 18])[0]
        b = pos + 27 + ns
        pk, cur = done.setdefault(serial, []), part.setdefault(serial, bytearray())
        for n in lace:
            cur += data[b:b + n]
            b += n
            if n < 255:
                pk.append(bytes(cur))
                cur.clear()
        if codec is None and pk and (pk[0][:7] == b"\x01vorbis" or pk[0][:8] == b"OpusHead"):
            codec = serial
        if codec is not None and len(done[codec]) >= want:
            return done[codec][:want]
        pos = b
    return []


def _from_ogg(data: bytes, t: dict) -> None:
    pk = _ogg_head_packets(data, 2)                   # the comment header is the second packet
    if len(pk) == 2:
        for magic in (b"\x03vorbis", b"OpusTags"):
            if pk[1][:len(magic)] == magic:
                _vorbis_block(pk[1][len(magic):], t)


def _from_wav(data: bytes, t: dict) -> None:
    pos = 12
    while pos + 8 <= len(data):
        cid, sz = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + sz]
        if cid == b"LIST" and body[:4] == b"INFO":
            p = 4
            while p + 8 <= len(body):
                k, n = body[p:p + 4].decode("latin-1"), struct.unpack("<I", body[p + 4:p + 8])[0]
                v = body[p + 8:p + 8 + n].split(b"\x00")[0]
                try:
                    v = v.decode("utf-8")
                except UnicodeDecodeError:
                    v = v.decode("latin-1")
                key = RIFF.get(k)
                if key and v.strip() and not t.get(key):
                    t[key] = v.strip()
                p += 8 + n + (n & 1)
        elif cid in (b"id3 ", b"ID3 "):
            _from_id3(_id3v2_frames(body), t)
        pos += 8 + sz + (sz & 1)


def read_tags(path) -> dict:
    """The original's descriptive tags and its front cover. Keys missing from the file are absent."""
    data = Path(path).read_bytes()
    t: dict = {}
    try:
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            _from_wav(data, t)
        elif data[:4] == b"fLaC":
            _from_flac(data, t)
        elif data[:4] == b"OggS":
            _from_ogg(data, t)
        elif data[:3] == b"ID3" and data[10:]:
            _from_id3(_id3v2_frames(data), t)
            size = _syncsafe(data[6:10]) + 10
            if data[size:size + 4] == b"fLaC":        # (a FLAC file with an ID3 tag in front)
                _from_flac(data[size:], t)
        if data[-128:-125] == b"TAG":
            _from_id3v1(data, t)
    except (IndexError, ValueError, struct.error):    # (a damaged tag: what was read before it is kept)
        pass
    if t.get("cover") is None and t.get("_any_pic"):
        t["cover"], t["cover_mime"] = t["_any_pic"]
    t.pop("_any_pic", None)
    if t.get("year"):
        m = re.search(r"\d{4}", t["year"])
        t["year"] = m.group(0) if m else t["year"]
    if t.get("genre"):
        m = re.fullmatch(r"\((\d+)\)(.*)", t["genre"])
        if m:
            t["genre"] = m.group(2) or (ID3V1_GENRES[int(m.group(1))] if int(m.group(1)) < len(ID3V1_GENRES) else "")
    t.setdefault("cover", None)
    return t


# ================================================================ titles
SUFFIX_RE = re.compile(r"\s+[-\u2013\u2014]\s+.*$")
PAREN_RE = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]\s*$")


def main_title(title: str) -> str:
    """A title without the release's additions: " - <anything>" and trailing (...) or [...]
    (versions, features, translations): "Song Name - Radio Edit (feat. X)" -> "Song Name"."""
    t = (title or "").strip()
    for _ in range(4):
        t2 = PAREN_RE.sub("", SUFFIX_RE.sub("", t)).strip()
        if t2 == t or not t2:
            break
        t = t2
    return t or (title or "").strip()


def remix_title(title: str, suffix: str = "Beat Saber Remix") -> str:
    return f"{main_title(title)} ({suffix})"


def safe_filename(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip().rstrip(".") or "remix"


# ================================================================ the cover
def _font(size: int, bold: bool = True):
    from PIL import ImageFont
    names = (["bahnschrift.ttf", "segoeuib.ttf", "arialbd.ttf"] if bold else ["bahnschrift.ttf", "segoeui.ttf", "arial.ttf"])
    dirs = [Path("C:/Windows/Fonts"), Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts"),
            Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/TTF"), Path("/usr/share/fonts")]
    extra = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "Arial Bold.ttf" if bold else "Arial.ttf"]
    for d in dirs:
        for n in names + extra:
            p = d / n
            if p.exists():
                try:
                    f = ImageFont.truetype(str(p), size)
                    if n == "bahnschrift.ttf":
                        try:
                            f.set_variation_by_name("Bold" if bold else "SemiBold")
                        except Exception:
                            pass
                    return f
                except Exception:
                    continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def _plain_cover(title: str, artist: str, size: int = 600):
    """A cover for an original that has none: a dark gradient with the title and artist."""
    from PIL import Image, ImageDraw
    import numpy as np
    yy, xx = np.mgrid[0:size, 0:size] / size
    r = (18 + 40 * xx * (1 - yy)).astype("uint8")
    g = (14 + 18 * yy).astype("uint8")
    b = (40 + 70 * (1 - xx) * yy + 30 * xx).astype("uint8")
    im = Image.fromarray(np.dstack([r, g, b]), "RGB")
    d = ImageDraw.Draw(im)
    y = 150
    for text, f, fill in ((title, _font(54), (255, 255, 255)), (artist, _font(30, False), (200, 210, 235))):
        words, line, lines = (text or "").split(), "", []
        for w in words:
            if d.textlength((line + " " + w).strip(), font=f) > size - 80 and line:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        lines.append(line)
        for ln in lines[:4]:
            d.text(((size - d.textlength(ln, font=f)) / 2, y), ln, font=f, fill=fill)
            y += int(f.size * 1.2) if hasattr(f, "size") else 40
        y += 20
    return im


def make_cover(src: bytes | None, dst, band: str = "BEAT SABER REMIX", sub: str = "", title: str = "",
               artist: str = "") -> bytes:
    """The original's cover (or a plain one) at 600x600 with a dark band across its lower part between a
    red and a blue saber line: `band` in large letters, `sub` (e.g. "128 BPM") beside it. JPEG bytes."""
    from PIL import Image, ImageDraw, ImageFilter
    im = None
    if src:
        try:
            im = Image.open(io.BytesIO(src)).convert("RGB")
        except Exception:
            im = None
    if im is None:
        im = _plain_cover(title, artist)
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((600, 600), Image.LANCZOS)
    W, H = im.size
    y0, y1 = 488, 566
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(layer).rectangle((0, y0, W, y1), fill=(8, 10, 22, 205))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    g.line((0, y0, W, y0), fill=(255, 40, 70, 255), width=10)
    g.line((0, y1, W, y1), fill=(40, 150, 255, 255), width=10)
    glow = glow.filter(ImageFilter.GaussianBlur(7))
    out = Image.alpha_composite(Image.alpha_composite(im.convert("RGBA"), layer), glow)
    d = ImageDraw.Draw(out)
    d.line((0, y0, W, y0), fill=(255, 120, 140, 255), width=3)
    d.line((0, y1, W, y1), fill=(140, 210, 255, 255), width=3)
    f, f2 = _font(46), _font(20, False)
    tw = d.textlength(band, font=f)
    sw = d.textlength(sub, font=f2) if sub else 0
    while tw + sw + 18 > W - 30 and getattr(f, "size", 0) > 20:
        f = _font(f.size - 2)
        tw = d.textlength(band, font=f)
    x = (W - tw - (18 + sw if sub else 0)) / 2
    d.text((x, y0 + 13), band, font=f, fill=(255, 255, 255, 255))
    if sub:
        d.text((x + tw + 18, y0 + 32), sub, font=f2, fill=(190, 225, 255, 255))
    buf = io.BytesIO()
    out.convert("RGB").save(buf, "JPEG", quality=92)
    data = buf.getvalue()
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes(data)
    return data


# ================================================================ writing
def _ss(n: int) -> bytes:
    return bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F])


def _frame(fid: str, body: bytes) -> bytes:
    return fid.encode("latin-1") + struct.pack(">I", len(body)) + b"\x00\x00" + body


def _u16(s: str) -> bytes:
    return s.encode("utf-16") + b"\x00\x00"                  # with BOM, and the terminator


def id3v23(frames: dict, comment: str = "", cover: bytes | None = None, padding: int = 1024) -> bytes:
    """frames: {ID3v2.3 text frame id: text}, e.g. {"TIT2": "...", "TPE1": "..."}."""
    fr = b""
    for fid, val in frames.items():
        if val:
            fr += _frame(fid, b"\x01" + _u16(str(val)))
    if comment:
        fr += _frame("COMM", b"\x01" + b"eng" + _u16("") + comment.encode("utf-16") + b"\x00\x00")
    if cover:
        mime = b"image/png" if cover[:8] == b"\x89PNG\r\n\x1a\n" else b"image/jpeg"
        fr += _frame("APIC", b"\x00" + mime + b"\x00" + b"\x03" + b"\x00" + cover)
    fr += b"\x00" * padding
    return b"ID3\x03\x00\x00" + _ss(len(fr)) + fr


def strip_id3(data: bytes) -> bytes:
    while data[:3] == b"ID3":
        size = _syncsafe(data[6:10])
        data = data[10 + size + (10 if data[5] & 0x10 else 0):]
    if data[-128:-125] == b"TAG":
        data = data[:-128]
    return data


def id3v1(frames: dict, comment: str = "") -> bytes:
    fit = lambda s, n: (s or "").encode("latin-1", "replace")[:n].ljust(n, b"\x00")
    genre = frames.get("TCON", "")
    gi = ID3V1_GENRES.index(genre) if genre in ID3V1_GENRES else 255
    track = re.match(r"\d+", frames.get("TRCK", "") or "")
    return (b"TAG" + fit(frames.get("TIT2"), 30) + fit(frames.get("TPE1"), 30) + fit(frames.get("TALB"), 30)
            + fit(frames.get("TYER"), 4) + fit(comment, 28) + b"\x00" + bytes([min(255, int(track.group(0))) if track else 0])
            + bytes([gi]))


def tag_mp3(path, frames: dict, comment: str = "", cover: bytes | None = None, v1_comment: str = "") -> None:
    p = Path(path)
    audio = strip_id3(p.read_bytes())
    p.write_bytes(id3v23(frames, comment, cover) + audio + id3v1(frames, v1_comment))


def _chunk(cid: bytes, body: bytes) -> bytes:
    return cid + struct.pack("<I", len(body)) + body + (b"\x00" if len(body) & 1 else b"")


def tag_wav(path, frames: dict, comment: str = "", cover: bytes | None = None) -> None:
    """RIFF INFO (Latin-1 text; what does not fit is replaced) and an "id3 " chunk with the full tag.
    Chunks other than INFO and id3 are kept as they are, so the audio does not change."""
    p = Path(path)
    data = p.read_bytes()
    if not (data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        raise ValueError(f"{p} is not a RIFF/WAVE file")
    keep, pos = [], 12
    while pos + 8 <= len(data):
        cid, sz = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + sz]
        if not (cid == b"LIST" and body[:4] == b"INFO") and cid not in (b"id3 ", b"ID3 "):
            keep.append(_chunk(cid, body))
        pos += 8 + sz + (sz & 1)
    riff = {"INAM": frames.get("TIT2"), "IART": frames.get("TPE1"), "IPRD": frames.get("TALB"),
            "ITRK": (frames.get("TRCK") or "").split("/")[0], "ICRD": frames.get("TYER"), "IGNR": frames.get("TCON"),
            "ICMT": comment, "IMUS": frames.get("TCOM"), "IWRI": frames.get("TEXT") or frames.get("TCOM")}
    info = b"INFO" + b"".join(_chunk(k.encode("latin-1"), v.encode("latin-1", "replace") + b"\x00")
                              for k, v in riff.items() if v)
    body = b"WAVE" + b"".join(keep) + _chunk(b"LIST", info) + _chunk(b"id3 ", id3v23(frames, comment, cover, padding=0))
    p.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def vorbis_comments(frames: dict, comment: str = "") -> list:
    """The frames as Vorbis comments: ["TITLE=...", "ARTIST=...", ...]."""
    out = [f"{key}={frames[fid]}" for fid, key in VORBIS_OUT if frames.get(fid)]
    track = (frames.get("TRCK") or "").split("/")
    if track[0]:
        out.append(f"TRACKNUMBER={track[0]}")
    if len(track) > 1 and track[1]:
        out.append(f"TRACKTOTAL={track[1]}")
    if comment:
        out.append(f"COMMENT={comment}")
    return out


def _vorbis_comment(vendor: bytes, items: list) -> bytes:
    enc = [s.encode("utf-8") for s in items]
    return (struct.pack("<I", len(vendor)) + vendor + struct.pack("<I", len(enc))
            + b"".join(struct.pack("<I", len(e)) + e for e in enc))


def picture_block(cover: bytes, ptype: int = 3) -> bytes:
    """A FLAC PICTURE block's body (also what Ogg's METADATA_BLOCK_PICTURE holds): type 3, the front cover."""
    mime = b"image/png" if cover[:8] == PNG else b"image/jpeg"
    w = h = depth = 0
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(cover))
        (w, h), depth = im.size, {"1": 1, "L": 8, "P": 8, "RGB": 24, "RGBA": 32, "CMYK": 32}.get(im.mode, 24)
    except Exception:
        pass
    return (struct.pack(">II", ptype, len(mime)) + mime + struct.pack(">I", 0)              # (no description)
            + struct.pack(">IIIII", w, h, depth, 0, len(cover)) + cover)


def tag_flac(path, frames: dict, comment: str = "", cover: bytes | None = None, padding: int = 1024) -> None:
    """A new Vorbis comment block and PICTURE block (and padding); the stream info and the audio frames
    are kept as they are."""
    p = Path(path)
    data = p.read_bytes()
    if data[:4] != b"fLaC":
        raise ValueError(f"{p} is not a FLAC file")
    pos, keep, vendor = 4, [], b"song-remixer"
    while True:
        if pos + 4 > len(data):
            raise ValueError(f"{p}: its metadata blocks run past its end")
        h, n = data[pos], int.from_bytes(data[pos + 1:pos + 4], "big")
        body = data[pos + 4:pos + 4 + n]
        if h & 0x7F == 4:
            vendor = body[4:4 + struct.unpack("<I", body[:4])[0]]
        elif h & 0x7F not in (1, 6):                 # (padding and pictures are written again)
            keep.append((h & 0x7F, body))
        pos += 4 + n
        if h & 0x80:
            break
    if not keep or keep[0][0] != 0:
        raise ValueError(f"{p}: no stream info block first")
    # the cover before the comments: Windows Explorer lists every comment again for each 64 KB of a
    # picture block that comes after them ("Artist; Artist; Artist"); the comment as DESCRIPTION too:
    # Explorer reads a FLAC's comment only from that
    items = vorbis_comments(frames, comment) + ([f"DESCRIPTION={comment}"] if comment else [])
    blocks = keep + ([(6, picture_block(cover))] if cover else [])
    blocks += [(4, _vorbis_comment(vendor, items)), (1, b"\x00" * padding)]
    if max(len(b) for _, b in blocks) >= 1 << 24:
        raise ValueError("a metadata block of 16 MB or more (the cover?)")
    head = b"".join(bytes([t | (0x80 if i == len(blocks) - 1 else 0)]) + len(b).to_bytes(3, "big") + b
                    for i, (t, b) in enumerate(blocks))
    p.write_bytes(b"fLaC" + head + data[pos:])


_REV8 = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))


def _ogg_crc(page: bytes) -> int:
    """Ogg's page checksum (CRC-32, polynomial 0x04C11DB7, not reflected), from zlib's reflected one."""
    return int(f"{zlib.crc32(page.translate(_REV8), 0xFFFFFFFF) ^ 0xFFFFFFFF:032b}"[::-1], 2)


def _ogg_page(htype: int, granule: int, serial: int, seq: int, lace: bytes, body: bytes) -> bytes:
    page = (b"OggS\x00" + bytes([htype]) + struct.pack("<qII", granule, serial, seq) + b"\x00" * 4
            + bytes([len(lace)]) + lace + body)
    return page[:22] + struct.pack("<I", _ogg_crc(page)) + page[26:]


def tag_ogg(path, frames: dict, comment: str = "", cover: bytes | None = None) -> None:
    """A new comment header in an Ogg Vorbis or Ogg Opus file of one stream (as libsndfile writes it):
    the header packets are paged again and the audio pages after them numbered again, each page's
    checksum made again; the audio packets and their granule positions are kept as they are."""
    p = Path(path)
    data = p.read_bytes()
    pages, pos = [], 0
    while pos < len(data):
        if data[pos:pos + 4] != b"OggS" or pos + 27 > len(data):
            raise ValueError(f"{p}: no Ogg page at byte {pos}")
        ns = data[pos + 26]
        lace = data[pos + 27:pos + 27 + ns]
        pages.append((pos, pos + 27 + ns, pos + 27 + ns + sum(lace), lace))
        pos = pages[-1][2]
    serials = {data[s + 14:s + 18] for s, _, _, _ in pages}
    if len(serials) != 1:
        raise ValueError(f"{p}: {len(serials)} streams in one file (only one is written here)")
    serial = struct.unpack("<I", serials.pop())[0]
    # the header packets: Vorbis has three (identification, comment, setup), Opus two (head, tags)
    packets, cur, k, nh = [], bytearray(), 0, 0
    while k < len(pages) and (not nh or len(packets) < nh):
        s, b, e, lace = pages[k]
        for n in lace:
            cur += data[b:b + n]
            b += n
            if n < 255:
                packets.append(bytes(cur))
                cur.clear()
        k += 1
        if not nh and packets:
            nh = 3 if packets[0][:7] == b"\x01vorbis" else 2 if packets[0][:8] == b"OpusHead" else -1
            if nh < 0:
                raise ValueError(f"{p}: not Ogg Vorbis or Ogg Opus")
    if nh <= 0 or len(packets) != nh or cur:
        raise ValueError(f"{p}: no headers, or the audio does not start on a page of its own")
    magic, tail = (b"\x03vorbis", b"\x01") if nh == 3 else (b"OpusTags", b"")
    old = packets[1][len(magic):]
    vendor = old[4:4 + struct.unpack("<I", old[:4])[0]] if packets[1][:len(magic)] == magic else b"song-remixer"
    items = vorbis_comments(frames, comment)
    if cover:
        items.append("METADATA_BLOCK_PICTURE=" + base64.b64encode(picture_block(cover)).decode("ascii"))
    packets[1] = magic + _vorbis_comment(vendor, items) + tail
    # the identification header alone on the first page, the others on the pages after it (at most 255
    # segments of 255 bytes a page); a page's granule position is 0 when a header packet ends on it, -1
    # when none does
    out = [_ogg_page(0x02, 0, serial, 0, bytes([255] * (len(packets[0]) // 255) + [len(packets[0]) % 255]),
                     packets[0])]
    segs = []
    for pk in packets[1:]:
        segs += [pk[i:i + 255] for i in range(0, len(pk) // 255 * 255, 255)] + [pk[len(pk) // 255 * 255:]]
    cont = False
    for i in range(0, len(segs), 255):
        ss = segs[i:i + 255]
        ends = any(len(x) < 255 for x in ss)
        out.append(_ogg_page(0x01 if cont else 0x00, 0 if ends else -1, serial, len(out),
                             bytes(len(x) for x in ss), b"".join(ss)))
        cont = len(ss[-1]) == 255
    for s, b, e, lace in pages[k:]:
        pg = bytearray(data[s:e])
        pg[18:22] = struct.pack("<I", len(out))
        pg[22:26] = b"\x00" * 4
        pg[22:26] = struct.pack("<I", _ogg_crc(bytes(pg)))
        out.append(bytes(pg))
    p.write_bytes(b"".join(out))


if __name__ == "__main__":
    import json
    import sys
    if len(sys.argv) < 2:
        sys.exit("usage: tags.py <audio file>   (prints the tags the remix would take from it)")
    t = read_tags(sys.argv[1])
    cov = t.pop("cover")
    t["cover"] = f"{len(cov)} bytes, {t.get('cover_mime')}" if cov else None
    print(json.dumps(t, indent=1, ensure_ascii=False))
