"""A word of a lyric line, as every tool counts them: the letters and digits of any script, with the
combining marks that belong to them (a Persian vowel mark, a Devanagari vowel sign, an accent written
as a mark of its own) and the zero-width joiners inside a Persian word; WORD also takes an apostrophe
inside one ("ka'vo", or typographic: "ka’vo"; until 1.9.1 only the plain one), WORD_PLAIN does not.
Until 1.9.0 a word was split at each such mark: one sung word read as two (the word aligner's input, a
one-word line no shout)."""
from __future__ import annotations

import re
import unicodedata


def _ranges(codes: list[int]) -> str:
    out, i = [], 0
    while i < len(codes):
        j = i
        while j + 1 < len(codes) and codes[j + 1] == codes[j] + 1:
            j += 1
        out.append(chr(codes[i]) if i == j else f"{chr(codes[i])}-{chr(codes[j])}")
        i = j + 1
    return "".join(out)


# the marks (categories Mn, Mc, Me) of the Basic Multilingual Plane, and the zero-width (non-)joiner
IN_WORD = "[" + _ranges(sorted([c for c in range(0x0300, 0x10000) if unicodedata.category(chr(c)) in ("Mn", "Mc", "Me")]
                               + [0x200C, 0x200D])) + "]"
WORD_PLAIN_PAT = rf"[^\W_](?:[^\W_]|{IN_WORD})*"
WORD_PAT = rf"{WORD_PLAIN_PAT}(?:['’ʼ]{WORD_PLAIN_PAT})?"
WORD = re.compile(WORD_PAT)
WORD_PLAIN = re.compile(WORD_PLAIN_PAT)
