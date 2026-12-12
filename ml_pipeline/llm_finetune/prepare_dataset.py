"""Turn owner-labelled Jamabandi rows into chat-format train / val / test files for fine-tuning.

Input: JSONL, one row per line (format in ``ml_pipeline/llm_finetune/README.md``)::

    {"page": "fard_014.jpg",
     "raw":     {"khewat_no": "۷", "share_fraction": "۱/۲", "land_area": "۲ کنال ۵ مرلہ", ...},
     "correct": {"khewat_no": "7", "share_fraction": "1/2", "land_area": {"kanal": 2, "marla": 5, "sarsahi": 0},
                 "owner": {"name": "احمد", "relation": "ولد", "parent": "علی", "qaum": "جٹ", "sakin": "دیہہ"}}}

Output (``--out-dir``): ``train.jsonl``, ``val.jsonl``, ``test.jsonl`` with ``{"messages": [...], "page", "gold"}``
and ``report.json`` (counts + every rejected line with its reason).

* The split is **by page**, so rows of one page never appear in both train and test (no leakage).
* ``--augment K`` adds K noisy copies of each *training* row: Urdu/ASCII digit swaps, spacing noise, and sometimes a
  blanked or illegible cell whose label becomes ``null``. That teaches the model to say null instead of guessing.

Usage::

    python -m ml_pipeline.llm_finetune.prepare_dataset --input data/llm/jamabandi_rows.jsonl --out-dir data/llm/prepared
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

from ml_pipeline.llm_finetune.prompts import (
    ILLEGIBLE,
    MARLA_PER_KANAL,
    OWNER_KEYS,
    RAW_FIELDS,
    RELATIONS,
    SARSAHI_PER_MARLA,
    build_messages,
)

_URDU_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_TO_ASCII = str.maketrans(_URDU_DIGITS + _ARABIC_DIGITS, "0123456789" * 2)
_TO_URDU = str.maketrans("0123456789", _URDU_DIGITS)
_FRACTION_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


class RecordError(ValueError):
    pass


def to_ascii_digits(text: str) -> str:
    return text.translate(_TO_ASCII)


def _opt_str(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str | int):
        raise RecordError(f"{field} must be a string or null")
    text = to_ascii_digits(str(value)).strip()
    return text or None


def normalize_answer(correct: Any) -> dict[str, Any]:
    """Validate ``correct`` and return it in canonical form with every key present."""
    if not isinstance(correct, dict):
        raise RecordError("'correct' must be an object")
    unknown = set(correct) - {"khewat_no", "khatooni_no", "owner", "share_fraction", "land_area"}
    if unknown:
        raise RecordError(f"unknown keys in 'correct': {sorted(unknown)}")

    owner = correct.get("owner")
    if owner is not None:
        if not isinstance(owner, dict) or set(owner) - set(OWNER_KEYS):
            raise RecordError(f"owner must be an object with keys {OWNER_KEYS}")
        owner = {k: _opt_str(owner.get(k), f"owner.{k}") for k in OWNER_KEYS}
        if owner["relation"] is not None and owner["relation"] not in RELATIONS:
            raise RecordError(f"owner.relation must be one of {RELATIONS}")
        if all(v is None for v in owner.values()):
            owner = None

    share = _opt_str(correct.get("share_fraction"), "share_fraction")
    if share is not None:
        m = _FRACTION_RE.match(share)
        if not m or int(m.group(2)) == 0 or not 0 < Fraction(int(m.group(1)), int(m.group(2))) <= 1:
            raise RecordError(f"share_fraction {share!r} is not a fraction a/b in (0, 1]")
        share = f"{int(m.group(1))}/{int(m.group(2))}"

    area = correct.get("land_area")
    if area is not None:
        if not isinstance(area, dict) or set(area) - {"kanal", "marla", "sarsahi"}:
            raise RecordError("land_area must be {kanal, marla, sarsahi}")
        try:
            area = {k: int(area.get(k, 0) or 0) for k in ("kanal", "marla", "sarsahi")}
        except (TypeError, ValueError) as exc:
            raise RecordError("land_area values must be whole numbers") from exc
        if min(area.values()) < 0 or area["marla"] >= MARLA_PER_KANAL or area["sarsahi"] >= SARSAHI_PER_MARLA:
            raise RecordError(f"land_area out of range: {area} (marla < 20, sarsahi < 9)")

    return {
        "khewat_no": _opt_str(correct.get("khewat_no"), "khewat_no"),
        "khatooni_no": _opt_str(correct.get("khatooni_no"), "khatooni_no"),
        "owner": owner,
        "share_fraction": share,
        "land_area": area,
    }


def normalize_raw(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise RecordError("'raw' must be an object")
    unknown = set(raw) - set(RAW_FIELDS)
    if unknown:
        raise RecordError(f"unknown keys in 'raw': {sorted(unknown)}")
    out = {k: "" if raw.get(k) is None else str(raw.get(k)) for k in RAW_FIELDS}
    if not any(v.strip() for v in out.values()):
        raise RecordError("'raw' has no text at all")
    return out


def split_of(page: str, val_frac: float, test_frac: float) -> str:
    bucket = int(hashlib.sha256(page.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if bucket < test_frac:
        return "test"
    if bucket < test_frac + val_frac:
        return "val"
    return "train"


# Which answer key a raw cell feeds. Blanking a raw cell nulls this key in the label.
_RAW_TO_ANSWER = {
    "khewat_no": "khewat_no",
    "khatooni_no": "khatooni_no",
    "owner_details": "owner",
    "share_fraction": "share_fraction",
    "land_area": "land_area",
}
_NUMERIC_RAW = ("khewat_no", "khatooni_no", "share_fraction", "land_area")


def augment(raw: dict[str, str], answer: dict[str, Any], rng: random.Random) -> tuple[dict[str, str], dict[str, Any]]:
    """One noisy copy. Labels only change when a cell is blanked/made illegible (-> null)."""
    raw = dict(raw)
    answer = json.loads(json.dumps(answer))
    for key in _NUMERIC_RAW:
        if raw[key] and rng.random() < 0.5:
            raw[key] = raw[key].translate(_TO_URDU) if rng.random() < 0.5 else to_ascii_digits(raw[key])
        if raw[key] and rng.random() < 0.3:
            raw[key] = re.sub(r"\s*([/-])\s*", lambda m: rng.choice([m.group(1), f" {m.group(1)} "]), raw[key])
    if raw["owner_details"] and rng.random() < 0.3:
        raw["owner_details"] = re.sub(r" ", lambda _: rng.choice([" ", "  "]), raw["owner_details"])
    filled = [k for k in RAW_FIELDS if raw[k].strip()]
    if len(filled) > 1 and rng.random() < 0.25:
        key = rng.choice(filled)
        raw[key] = rng.choice(["", ILLEGIBLE])
        answer[_RAW_TO_ANSWER[key]] = None
    return raw, answer


def load_records(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    good: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise RecordError("line is not a JSON object")
            raw = normalize_raw(obj.get("raw"))
            answer = normalize_answer(obj.get("correct"))
            page = str(obj.get("page") or f"{path.name}:{lineno}")
        except (json.JSONDecodeError, RecordError) as exc:
            rejected.append({"line": lineno, "reason": str(exc)})
            continue
        good.append({"page": page, "raw": raw, "gold": answer})
    return good, rejected


def prepare(
    input_path: Path,
    out_dir: Path,
    val_frac: float = 0.05,
    test_frac: float = 0.15,
    augment_copies: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    records, rejected = load_records(input_path)
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rec in records:
        name = split_of(rec["page"], val_frac, test_frac)
        splits[name].append({"messages": build_messages(rec["raw"], rec["gold"]), **rec})
        if name == "train":
            for _ in range(augment_copies):
                raw, gold = augment(rec["raw"], rec["gold"], rng)
                splits[name].append(
                    {
                        "messages": build_messages(raw, gold),
                        "page": rec["page"],
                        "raw": raw,
                        "gold": gold,
                        "augmented": True,
                    }
                )
    rng.shuffle(splits["train"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "input": str(input_path),
        "rows_ok": len(records),
        "rows_rejected": len(rejected),
        "pages": len({r["page"] for r in records}),
        "split_rows": {k: len(v) for k, v in splits.items()},
        "split_pages": {k: len({r["page"] for r in v}) for k, v in splits.items()},
        "rejected": rejected,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--augment", type=int, default=1, help="noisy copies per training row")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    report = prepare(args.input, args.out_dir, args.val_frac, args.test_frac, args.augment, args.seed)
    print(json.dumps({k: v for k, v in report.items() if k != "rejected"}, ensure_ascii=False, indent=2))
    for item in report["rejected"][:20]:
        print(f"  rejected line {item['line']}: {item['reason']}")
    if report["split_rows"]["test"] == 0:
        print("WARNING: no test rows. Add more pages (the split is by page).")


if __name__ == "__main__":
    main()
