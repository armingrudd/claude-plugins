"""Rebuild docs/preview.webp, the README's moving picture of the preview, from scratch:

  1. make_track.py writes a made-up 40 s track (nothing from anyone's library);
  2. create_song.py maps it ("Paper Lanterns" by "Demo Track"), preview.py packs it into one page;
  3. headless Edge (or Chrome) plays that page frame by frame, driven over the DevTools protocol
     (a tiny websocket client below, no extra libraries), with real clicks on the level list and
     the View menu, and a cursor drawn in;
  4. the frames become a looping animated WebP (full colour at a fraction of a GIF's size).

    python tools/demo/record_demo.py [--out docs/preview.webp] [--keep <work folder>]

Needs numpy, soundfile and Pillow (as the plugin does) and Edge or Chrome. Takes about a minute.
"""
from __future__ import annotations

import argparse, base64, json, os, shutil, socket, struct, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent.parent
SCRIPTS = PLUGIN / "skills" / "beat-saber-difficulties" / "scripts"
W, H = 1280, 720          # the page as it is recorded
OUT_W = 800               # the picture in the README
FPS = 12
PORT = 9339
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium", "microsoft-edge"]
# what happens: [step, ...]; "play" runs the song on, "hold" stands still (a menu open), "move" glides the cursor
STORY = [["js", "preview.pause(); preview.level('Expert')"],
         ["at", 8.6], ["play", 2.5],
         ["move", "#lvlBtn", 0.6, True], ["click"], ["hold", 1.4],
         ["move", "#levels .row:nth-child(5)", 0.5], ["hold", 0.25], ["click"], ["play", 0.4], ["hide"], ["play", 2.2],
         ["move", "#viewBtn", 0.6, True], ["click"], ["hold", 0.9],
         ["move", "#tgFx", 0.45], ["hold", 0.2], ["click"], ["hold", 0.6], ["js", "closeMenus()"], ["hide"], ["play", 2.6],
         ["move", "#viewBtn", 0.5, True], ["click"], ["move", "#tgFx", 0.4], ["click"], ["hold", 0.3], ["js", "closeMenus()"], ["hide"],
         ["at", 23.3], ["play", 4.5]]
ARROW = [(0, 0), (0, 17), (4.5, 13), (7.5, 20), (10, 19), (7, 12), (12.5, 12)]
RAF = "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(1))))"


class WS:
    """Just enough of a websocket client for the DevTools protocol."""

    def __init__(self, url):
        host, rest = url.split("//", 1)[1].split("/", 1)
        h, p = host.split(":")
        self.s = socket.create_connection((h, int(p)))
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET /{rest} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.s.recv(4096)
        self.rest = buf.split(b"\r\n\r\n", 1)[1]
        self.id = 0

    def _read(self, n):
        while len(self.rest) < n:
            self.rest += self.s.recv(1 << 20)
        out, self.rest = self.rest[:n], self.rest[n:]
        return out

    def _send(self, obj):
        data = json.dumps(obj).encode()
        n = len(data)
        hdr = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536
                               else bytes([0x80 | 127]) + struct.pack(">Q", n))
        mask = os.urandom(4)
        self.s.sendall(hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _recv(self):
        msg = b""
        while True:
            b0, b1 = self._read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            msg += self._read(n)
            if b0 & 0x80:
                return json.loads(msg)

    def call(self, method, **params):
        self.id += 1
        self._send({"id": self.id, "method": method, "params": params})
        while True:
            m = self._recv()
            if m.get("id") == self.id:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m.get("result", {})


def js(ws, expr):
    r = ws.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
    if "exceptionDetails" in r:
        raise RuntimeError(r["exceptionDetails"])
    return r["result"].get("value")


def browser() -> str:
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    sys.exit("needs Edge or Chrome")


def record(page: Path, work: Path) -> list[tuple[Image.Image, tuple | None]]:
    proc = subprocess.Popen([browser(), "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={work / 'profile'}",
                             f"--window-size={W},{H}", "--hide-scrollbars", "--mute-audio", "--no-first-run",
                             "--autoplay-policy=no-user-gesture-required", "--ignore-gpu-blocklist", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    frames: list[tuple[Image.Image, tuple | None]] = []
    try:
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                break
            except Exception:
                time.sleep(0.2)
        ws = WS(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"])
        ws.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
        ws.call("Page.navigate", url=page.resolve().as_uri())
        for _ in range(150):
            time.sleep(0.2)
            if js(ws, "!!(window.preview && window.GL3D !== undefined)"):
                break
        time.sleep(1.5)
        if not js(ws, "!!(window.GL3D && GL3D.ok)"):
            print("warning: no WebGL in the headless browser; the picture shows the flat view")
        cursor, t = None, 0.0

        def shot():
            js(ws, f"preview.seek({t:.4f})")
            js(ws, RAF)
            png = base64.b64decode(ws.call("Page.captureScreenshot", format="png")["data"])
            frames.append((Image.open(__import__("io").BytesIO(png)).convert("RGB"), cursor))

        def center(sel):
            return js(ws, f"(() => {{ const r = document.querySelector({json.dumps(sel)}).getBoundingClientRect();"
                          f" return [r.x + r.width / 2, r.y + r.height / 2]; }})()")

        for step in STORY:
            kind = step[0]
            if kind == "js":
                js(ws, step[1])
            elif kind == "at":
                t = step[1]
            elif kind == "play":
                for _ in range(int(step[1] * FPS)):
                    shot()
                    t += 1.0 / FPS
            elif kind == "hold":
                for _ in range(int(step[1] * FPS)):
                    shot()
            elif kind == "move":
                x1, y1 = center(step[1])
                x0, y0 = cursor or (W * 0.6, H * 0.7)
                n = int(step[2] * FPS)
                for i in range(1, n + 1):
                    a = i / n
                    a = a * a * (3 - 2 * a)
                    cursor = (x0 + (x1 - x0) * a, y0 + (y1 - y0) * a)
                    shot()
                    if len(step) > 3 and step[3]:
                        t += 1.0 / FPS
            elif kind == "click":
                for typ in ("mouseMoved", "mousePressed", "mouseReleased"):
                    ws.call("Input.dispatchMouseEvent", type=typ, x=cursor[0], y=cursor[1], button="left", clickCount=1)
                time.sleep(0.15)
            elif kind == "hide":
                cursor = None
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    return frames


def write_webp(frames, out: Path):
    imgs = []
    for im, cur in frames:
        sc = OUT_W / im.width
        im = im.resize((OUT_W, round(im.height * sc)), Image.LANCZOS)
        if cur:
            pts = [(cur[0] * sc + px * 1.1, cur[1] * sc + py * 1.1) for px, py in ARROW]
            ImageDraw.Draw(im).polygon(pts, fill=(255, 255, 255), outline=(20, 20, 20), width=2)
        imgs.append(im)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=round(1000 / FPS), loop=0, quality=75, method=4)
    print(f"{out}: {len(imgs)} frames, {out.stat().st_size / 1e6:.1f} MB")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(PLUGIN / "docs" / "preview.webp"))
    ap.add_argument("--keep", help="do the work in this folder and keep it (default: a temporary one)")
    args = ap.parse_args(argv)
    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="bsm-demo-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        py = sys.executable
        subprocess.run([py, str(HERE / "make_track.py"), str(work / "track.wav")], check=True)
        subprocess.run([py, str(SCRIPTS / "create_song.py"), str(work / "track.wav"), "--out", str(work / "songs"),
                        "--title", "Paper Lanterns", "--artist", "Demo Track", "--seed", "1", "--force"],
                       check=True, stdout=subprocess.DEVNULL)
        song = next((work / "songs").iterdir())
        subprocess.run([py, str(SCRIPTS / "preview.py"), str(song), "--out", str(work / "demo.html")], check=True, stdout=subprocess.DEVNULL)
        write_webp(record(work / "demo.html", work), Path(args.out))
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
