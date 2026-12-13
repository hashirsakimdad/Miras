"""Text normalisation and the character set for the CTC recogniser.

Labels and predictions go through the same ``normalize_label`` so CER compares like with like: Urdu and
Arabic-Indic digits become ASCII, Arabic look-alike letters fold to their Urdu code points, and zero-width
joiners and tatweel are dropped. Index 0 is reserved for the CTC blank.

Numbers run left-to-right inside right-to-left Urdu, so ``۱۲۳``, ``۳/۸`` and ``2-5-0`` appear on the page as
1-2-3, 3/8 and 2-5-0 while the model reads the line from the right. CTC cannot reorder, so the targets are
written in that reading order (``to_reading_order``) and the decoder turns them back (the same function: it
is its own inverse). Checkpoints trained before this have ``number_order`` "logical" and keep decoding as-is.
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
# A left-to-right number run: digits, optionally joined by / - . : (khewat 45/2, share 3/8, area 2-5-0).
_LTR_RUN = re.compile(r"[0-9]+(?:[/\-.:][0-9]+)*")


def normalize_label(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_DIGITS).translate(_URDU_FOLD)
    text = _INVISIBLE.sub("", text)
    return " ".join(text.split())


def to_reading_order(text: str) -> str:
    """Reverse every number run, so a right-to-left reading of the page meets its characters in this order."""
    return _LTR_RUN.sub(lambda m: m.group(0)[::-1], text)


class Charset:
    """Maps characters to CTC class indices (0 = blank). Unknown characters are dropped when encoding."""

    def __init__(self, chars: Iterable[str], number_order: str = "reading") -> None:
        if number_order not in ("reading", "logical"):
            raise ValueError(f"number_order must be 'reading' or 'logical', not {number_order!r}")
        self.chars: list[str] = [BLANK, *sorted(set(chars) - {BLANK})]
        self.index = {c: i for i, c in enumerate(self.chars)}
        self.number_order = number_order

    def _order(self, text: str) -> str:
        return to_reading_order(text) if self.number_order == "reading" else text

    def __len__(self) -> int:
        return len(self.chars)

    @classmethod
    def from_texts(cls, texts: Iterable[str], min_count: int = 2, number_order: str = "reading") -> Charset:
        """Keep characters seen at least ``min_count`` times, so one-off typos in labels do not become classes."""
        counts = Counter(ch for t in texts for ch in normalize_label(t))
        return cls((ch for ch, n in counts.items() if n >= min_count), number_order)

    def encode(self, text: str) -> list[int]:
        """CTC targets; with ``number_order`` "reading", number runs reversed (see the module docstring)."""
        return [self.index[c] for c in self._order(normalize_label(text)) if c in self.index]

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
        return self._order(" ".join("".join(out).split()))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.chars[1:], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Charset:
        return cls(json.loads(path.read_text(encoding="utf-8")))
