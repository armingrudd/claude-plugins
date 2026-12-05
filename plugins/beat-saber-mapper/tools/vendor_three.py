"""Copy the parts of three.js the preview uses into the plugin (skills/.../scripts/vendor/three).

    python tools/vendor_three.py <unpacked three npm package folder>

Get the package from the npm registry (https://registry.npmjs.org/three/-/three-<version>.tgz),
check it against the registry's checksum, unpack it, and point this at its `package` folder.
The files are copied unchanged except that relative imports become bare names
("three/core", "three/addons/postprocessing/Pass.js"): the preview page maps every name to a
file with an import map, which works both when the page is served and when it is one
self-contained file (where the modules are data: URLs, which cannot resolve relative paths).
"""
from __future__ import annotations

import json
import posixpath
import re
import shutil
import sys
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "skills" / "beat-saber-difficulties" / "scripts" / "vendor" / "three"
CORE = ["build/three.core.js", "build/three.module.js"]
ADDONS = ["postprocessing/EffectComposer.js", "postprocessing/Pass.js", "postprocessing/RenderPass.js",
          "postprocessing/ShaderPass.js", "postprocessing/MaskPass.js", "postprocessing/UnrealBloomPass.js",
          "postprocessing/OutputPass.js", "shaders/CopyShader.js", "shaders/LuminosityHighPassShader.js",
          "shaders/OutputShader.js", "geometries/RoundedBoxGeometry.js", "environments/RoomEnvironment.js"]
IMPORT = re.compile(r"""(\bfrom\s*|\bimport\s*)(['"])(\.{1,2}/[^'"]+)\2""")


def name_of(rel: str) -> str:
    """The bare name a vendored file is imported by."""
    if rel == "build/three.module.js":
        return "three"
    if rel == "build/three.core.js":
        return "three/core"
    return "three/addons/" + rel


def rewrite(text: str, rel: str) -> str:
    base = posixpath.dirname(rel)

    def repl(m):
        target = posixpath.normpath(posixpath.join(base, m.group(3)))
        if rel.startswith("build/"):
            target = "build/" + posixpath.basename(target)
        if rel not in CORE:
            target = posixpath.relpath(target, ".")
        return f"{m.group(1)}{m.group(2)}{name_of(target)}{m.group(2)}"
    return IMPORT.sub(repl, text)


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1 or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args[:1] in (["-h"], ["--help"]) else 2
    pkg = Path(args[0])
    if not (pkg / "package.json").is_file():
        print(f"{pkg} has no package.json: point this at the unpacked package's `package` folder")
        return 2
    version = json.loads((pkg / "package.json").read_text(encoding="utf-8"))["version"]
    files = [(rel, pkg / rel) for rel in CORE] + [(a, pkg / "examples" / "jsm" / a) for a in ADDONS]
    missing = [str(src) for _, src in files + [("LICENSE", pkg / "LICENSE")] if not src.is_file()]
    if missing:
        print("not in the package (nothing changed):\n  " + "\n  ".join(missing))
        return 1
    # (written next to the old copy first and swapped in at the end: a failure leaves the old one)
    tmp = DEST.with_name(DEST.name + ".new")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        for rel, src in files:
            text = rewrite(src.read_text(encoding="utf-8"), rel)
            left = IMPORT.findall(text)
            if left:
                raise SystemExit(f"{rel}: relative imports left: {left} (nothing changed)")
            out = tmp / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(f"// three.js {version} (MIT, see LICENSE). Relative imports renamed for beat-saber-mapper's preview.\n"
                           + text, encoding="utf-8")
        shutil.copy2(pkg / "LICENSE", tmp / "LICENSE")
        (tmp / "VERSION").write_text(version + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if DEST.exists():
        shutil.rmtree(DEST)
    tmp.rename(DEST)
    print(f"three.js {version}: {len(files)} files -> {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
