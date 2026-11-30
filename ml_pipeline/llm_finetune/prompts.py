"""Shared prompt + output schema for the fine-tuned Jamabandi row parser.

Training (``prepare_dataset.py``, the Kaggle notebook) and inference (``backend/app/agents/row_parser.py``) both import
this module, so the model is always queried with exactly the text it was trained on. Change it only together with a
retrain.

Task: one Jamabandi row as raw OCR text per cell -> typed JSON. The model must return ``null`` for any cell that is
empty, unreadable or the illegible placeholder; it must never guess (Core Rules 1 & 3).
"""

from __future__ import annotations

import json
from typing import Any

ILLEGIBLE = "[ILLEGIBLE — MANUAL ENTRY REQUIRED]"

RAW_FIELDS: tuple[str, ...] = ("khewat_no", "khatooni_no", "owner_details", "share_fraction", "land_area")
OWNER_KEYS: tuple[str, ...] = ("name", "relation", "parent", "qaum", "sakin")
RELATIONS: tuple[str, ...] = ("ولد", "بنت", "زوجہ", "بیوہ")
MARLA_PER_KANAL = 20
SARSAHI_PER_MARLA = 9

SYSTEM_PROMPT = f"""You read one row of a Pakistani Jamabandi (Register Haqdaran Zameen) from OCR text.
The user gives a JSON object with the raw text of each cell. Reply with JSON only, with exactly these keys:
{{"khewat_no": string|null, "khatooni_no": string|null,
 "owner": {{"name": string|null, "relation": string|null, "parent": string|null, "qaum": string|null,
           "sakin": string|null}} | null,
 "share_fraction": string|null,
 "land_area": {{"kanal": int, "marla": int, "sarsahi": int}} | null}}
Rules:
- Numbers use ASCII digits. khewat_no / khatooni_no keep any "/" or "-" exactly as written.
- share_fraction is "a/b" (e.g. "1/4"). land_area: marla 0-{MARLA_PER_KANAL - 1}, sarsahi 0-{SARSAHI_PER_MARLA - 1}.
- relation is one of {", ".join(RELATIONS)}. Copy Urdu names exactly as written; do not correct spelling.
- If a cell is empty, unreadable, or "{ILLEGIBLE}", its value is null. Never guess, never invent names or numbers."""


def user_message(raw: dict[str, str]) -> str:
    """Raw cells -> the user turn. Missing keys are sent as empty strings, in a fixed key order."""
    return json.dumps({k: str(raw.get(k, "") or "") for k in RAW_FIELDS}, ensure_ascii=False)


def build_messages(raw: dict[str, str], answer: dict[str, Any] | None = None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(raw)}]
    if answer is not None:
        messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
    return messages
