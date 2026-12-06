"""Find the user's own Python packages under `python -I` too.

`pip install` often puts packages (numpy, soundfile, Demucs, PyTorch) in the user's own packages
folder. Python started with -I or -s (isolated mode, as for scripts that read downloaded files)
leaves that folder out, so the packages look missing although they are installed. Importing this
module adds the folder back, after everything else on the path; the script's own folder and the
current folder stay out as -I wants. Every script imports it before numpy.
"""
from __future__ import annotations

import os
import site
import sys


def add() -> str | None:
    """Add the user's packages folder when Python left it out. Returns it when added."""
    if not sys.flags.no_user_site:
        return None
    try:
        user = site.getusersitepackages()
    except Exception:
        return None
    if not user or not os.path.isdir(user) or user in sys.path:
        return None
    site.addsitedir(user)              # appends it, with its .pth entries
    return user


add()
