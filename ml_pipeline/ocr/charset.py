"""Text normalisation and the character set for the CTC recogniser.

Labels and predictions go through the same ``normalize_label`` so CER compares like with like: Urdu and
Arabic-Indic digits become ASCII, Arabic look-alike letters fold to their Urdu code points, and zero-width
joiners and tatweel are dropped. Index 0 is reserved for the CTC blank.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_URDU_FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ۃ"})
_INVISIBLE = re.compile("[​-‏‪-‮⁦-⁩﻿ـ]")

BLANK = "<blank>"


def normalize_label(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_DIGITS).translate(_URDU_FOLD)
    text = _INVISIBLE.sub("", text)
    return " ".join(text.split())


class Charset:
    """Maps characters to CTC class indices (0 = blank). Unknown characters are dropped when encoding."""

    def __init__(self, chars: Iterable[str]) -> None:
        self.chars: list[str] = [BLANK, *sorted(set(chars) - {BLANK})]
        self.index = {c: i for i, c in enumerate(self.chars)}

    def __len__(self) -> int:
        return len(self.chars)

    @classmethod
    def from_texts(cls, texts: Iterable[str], min_count: int = 2) -> Charset:
        """Keep characters seen at least ``min_count`` times, so one-off typos in labels do not become classes."""
        counts = Counter(ch for t in texts for ch in normalize_label(t))
        return cls(ch for ch, n in counts.items() if n >= min_count)

    def encode(self, text: str) -> list[int]:
        return [self.index[c] for c in normalize_label(text) if c in self.index]

    def covers(self, text: str) -> bool:
        return all(c in self.index for c in normalize_label(text))

    def decode_greedy(self, indices: Iterable[int]) -> str:
        """Collapse repeats, then drop blanks (standard CTC best-path decoding)."""
        out, prev = [], 0
        for i in indices:
            i = int(i)
            if i != prev and i != 0:
                out.append(self.chars[i])
            prev = i
        return " ".join("".join(out).split())

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.chars[1:], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Charset:
        return cls(json.loads(path.read_text(encoding="utf-8")))
