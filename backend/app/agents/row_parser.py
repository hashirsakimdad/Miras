"""Fine-tuned LLM fallback for cells the deterministic parsers cannot read.

``TableExtractor`` parses cells with plain code first (``parse_land_area``, ``parse_share``, digit normalization).
Only when that fails for a cell that has real OCR text, the row is sent to the fine-tuned Qwen 2.5 row parser
(prompt shared with training in ``ml_pipeline/llm_finetune/prompts.py``), e.g. ``"دو کنال سات مرلے"`` -> 2-7-0.

Safety (Core Rules 1-3):
* Illegible / unrestored cells are sent as the placeholder and are never filled in.
* A value is accepted only if it is well-formed (marla < 20, sarsahi < 9, share in (0, 1], digits-only numbers).
* If the cell text contains digits, every number in the model's answer must appear in that text (no new numbers).
* Every field the model filled is added to ``low_confidence_fields`` so the clerk sees and checks it.
* ``owner_details`` is never rewritten (the API keeps it as one string). Any error: the row is left as it was.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.app.agents.legal_auditor import LLMClient
from backend.app.agents.revenue_math import normalize_digits, parse_share
from backend.app.schemas.document import ILLEGIBLE, JamabandiRow, LandArea
from backend.app.services.ocr_service import parse_land_area
from ml_pipeline.llm_finetune.prompts import MARLA_PER_KANAL, RAW_FIELDS, SARSAHI_PER_MARLA, SYSTEM_PROMPT, user_message

log = logging.getLogger(__name__)

_NUMBER_RE = re.compile(r"\d+")
_REF_NO_RE = re.compile(r"^\d+(?:[/-]\d+)*$")


def _numbers(text: str) -> list[str]:
    return [str(int(n)) for n in _NUMBER_RE.findall(normalize_digits(text))]


def _no_new_numbers(raw: str, values: list[int | str]) -> bool:
    """If the raw cell has digits, the answer may only use numbers that appear in it (zeros are always allowed)."""
    seen = _numbers(raw)
    if not seen:
        return True  # numbers written as words ("دو کنال") — nothing to compare against
    allowed = set(seen) | {"0"}
    return all(n in allowed for v in values for n in _numbers(str(v)))


class RowParser:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    @staticmethod
    def needs_help(raw: dict[str, str], row: JamabandiRow) -> list[str]:
        """Fields with OCR text that the deterministic parsers could not turn into a value."""
        fields: list[str] = []
        for field in ("khewat_no", "khatooni_no"):
            text = raw.get(field, "")
            if text and field not in row.illegible_fields and not _REF_NO_RE.match(normalize_digits(text).strip()):
                fields.append(field)
        if raw.get("share_fraction") and "share_fraction" not in row.illegible_fields and row.share_value is None:
            fields.append("share_fraction")
        area_text = raw.get("land_area", "")
        if area_text and "land_area" not in row.illegible_fields and "land_area" in row.low_confidence_fields:
            if parse_land_area(area_text) is None:
                fields.append("land_area")
        return fields

    def apply(self, row: JamabandiRow, raw: dict[str, str]) -> list[str]:
        """Fill fields the code could not parse. Returns the fields the model filled."""
        targets = self.needs_help(raw, row)
        if not targets:
            return []
        sent = {f: (ILLEGIBLE if f in row.illegible_fields else raw.get(f, "")) for f in RAW_FIELDS}
        try:
            reply = self.llm.complete_json(SYSTEM_PROMPT, user_message(sent))
        except Exception as exc:  # model missing, bad JSON, timeout: keep the deterministic result
            log.warning("Row parser failed for %s: %s", row.row_id, exc)
            return []

        filled: list[str] = []
        for field in targets:
            if self._accept(row, field, raw[field], reply.get(field)):
                filled.append(field)
                if field not in row.low_confidence_fields:
                    row.low_confidence_fields.append(field)
        if filled:
            log.info("Row parser filled %s for %s", filled, row.row_id)
        return filled

    @staticmethod
    def _accept(row: JamabandiRow, field: str, raw: str, value: Any) -> bool:
        if value is None:
            return False
        if field in ("khewat_no", "khatooni_no"):
            text = normalize_digits(str(value)).strip()
            if not _REF_NO_RE.match(text) or not _no_new_numbers(raw, [text]):
                return False
            setattr(row, field, text)
            return True
        if field == "share_fraction":
            share = parse_share(str(value))
            if share is None or not _no_new_numbers(raw, [share.numerator, share.denominator]):
                return False
            row.share_fraction = f"{share.numerator}/{share.denominator}"
            row.share_value = float(share)
            return True
        if field == "land_area":
            if not isinstance(value, dict):
                return False
            try:
                k, m, s = (int(value.get(key, 0) or 0) for key in ("kanal", "marla", "sarsahi"))
            except (TypeError, ValueError):
                return False
            in_range = min(k, m, s) >= 0 and m < MARLA_PER_KANAL and s < SARSAHI_PER_MARLA
            if not in_range or not _no_new_numbers(raw, [k, m, s]):
                return False
            row.land_area = LandArea(kanal=k, marla=m, sarsahi=float(s))
            return True
        return False
