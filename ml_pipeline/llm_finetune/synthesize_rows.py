"""Synthetic Jamabandi rows for the row-parser fine-tune, in the same JSONL format as the owner's real rows.

Real labelled rows (``README.md``) are the goal. Until there are enough, this makes rows whose labels are correct by
construction, so the model can learn the *formats* a Patwari register uses:

* digits in Urdu (۰-۹), Arabic-Indic (٠-٩) or ASCII; khewat numbers like ``۴۵/۲``;
* land area as ``۲ کنال ۵ مرلہ``, ``2-5-0``, ``۵ ک ۷ م``, ``۱۸ مرلہ ۳ سرسائی`` or in words (``دو کنال سات مرلے``);
* shares as ``۱/۴``, ``حصہ ۳/۸`` or the words نصف / ثلث / ربع;
* owner lines with or without قوم / سکنہ, مسماۃ for women, and OCR-style letter slips in names. A slipped name is
  copied into the label *as written*: the prompt tells the model to copy names exactly, never correct them.

Rows are grouped into synthetic pages (``synth_00042``) so ``prepare_dataset`` can still split by page.

Usage::

    python -m ml_pipeline.llm_finetune.synthesize_rows --num-rows 4000 --out data/llm/synth_rows.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from ml_pipeline.llm_finetune.prompts import MARLA_PER_KANAL, SARSAHI_PER_MARLA

_URDU_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

MALE_NAMES = (
    "احمد",
    "محمد اسلم",
    "غلام رسول",
    "اللہ دتہ",
    "محمد بشیر",
    "نذیر احمد",
    "منظور حسین",
    "عبدالرحمن",
    "فضل دین",
    "محمد یوسف",
    "غلام محمد",
    "رحمت علی",
    "محمد شفیع",
    "عبدالغفور",
    "سردار خان",
    "گل محمد",
    "نور محمد",
    "محمد اکرم",
    "خادم حسین",
    "محمد رمضان",
    "عبدالمجید",
    "فتح محمد",
    "محمد صادق",
    "شیر محمد",
    "اللہ بخش",
    "محمد حنیف",
    "بشیر",
    "علی",
    "کریم",
    "رشید احمد",
    "محمد طفیل",
    "عنایت اللہ",
    "سلطان احمد",
    "محمد ابراہیم",
    "جمال دین",
    "پیر بخش",
)
FEMALE_NAMES = (
    "فاطمہ",
    "زینب",
    "رشیدہ بی بی",
    "نسیم اختر",
    "خورشید بیگم",
    "سکینہ",
    "پروین",
    "نور بی بی",
    "اللہ رکھی",
    "حمیدہ بیگم",
    "صغراں بی بی",
    "بشیراں",
    "رضیہ سلطانہ",
    "شمیم اختر",
    "کلثوم",
    "مریم بی بی",
    "جنت بی بی",
)
QAUMS = (
    "جٹ",
    "آرائیں",
    "راجپوت",
    "اعوان",
    "گجر",
    "ملک",
    "کمبوہ",
    "بلوچ",
    "یوسفزئی",
    "سید",
    "قریشی",
    "مغل",
    "شیخ",
    "کھوکھر",
    "بھٹی",
    "وٹو",
    "ڈوگر",
    "انصاری",
    "خٹک",
    "مہمند",
)
SAKINS = (
    "دیہہ",
    "دیہہ ہذا",
    "موضع کوٹ لکھپت",
    "چک ۱۲۳ گ ب",
    "موضع ڈھوک سیداں",
    "پشاور",
    "مردان",
    "لاہور",
    "موضع بھائی پھیرو",
    "چارسدہ",
    "موضع اکوڑہ",
    "ساہیوال",
    "موضع نوشہرہ",
    "ملتان",
)
# Letters a lost or smudged nuqta turns into each other (the OCR slips the register actually shows).
_SLIPS = {
    "ب": "پت",
    "پ": "بت",
    "ت": "بن",
    "ن": "تب",
    "ج": "حچ",
    "ح": "جخ",
    "خ": "ح",
    "د": "ذ",
    "ذ": "د",
    "ر": "ز",
    "ز": "ر",
    "س": "ش",
    "ش": "س",
    "ص": "ض",
    "ع": "غ",
    "ف": "ق",
    "ق": "ف",
    "ی": "ي",
}

NUMBER_WORDS = (
    "صفر",
    "ایک",
    "دو",
    "تین",
    "چار",
    "پانچ",
    "چھ",
    "سات",
    "آٹھ",
    "نو",
    "دس",
    "گیارہ",
    "بارہ",
    "تیرہ",
    "چودہ",
    "پندرہ",
    "سولہ",
    "سترہ",
    "اٹھارہ",
    "انیس",
    "بیس",
)
FRACTION_WORDS = {"1/2": "نصف", "1/3": "ثلث", "1/4": "ربع"}
SHARE_CHOICES = (
    "1/1",
    "1/2",
    "1/3",
    "2/3",
    "1/4",
    "3/4",
    "1/5",
    "2/5",
    "1/6",
    "5/6",
    "1/8",
    "3/8",
    "5/8",
    "7/8",
    "1/9",
    "2/9",
    "1/12",
    "5/12",
    "1/16",
    "3/16",
    "7/24",
    "1/32",
)


def _digits(text: str, style: str) -> str:
    if style == "urdu":
        return text.translate(_URDU_DIGITS)
    if style == "arabic":
        return text.translate(_ARABIC_DIGITS)
    return text


def _slip(name: str, rng: random.Random) -> str:
    """One OCR-style letter slip in a name (or none)."""
    spots = [i for i, ch in enumerate(name) if ch in _SLIPS]
    if not spots:
        return name
    i = rng.choice(spots)
    return name[:i] + rng.choice(_SLIPS[name[i]]) + name[i + 1 :]


def _number_no(rng: random.Random) -> str:
    n = str(rng.randint(1, 980))
    roll = rng.random()
    if roll < 0.12:
        return f"{n}/{rng.randint(1, 9)}"
    if roll < 0.18:
        return f"{n}-{rng.randint(1, 9)}"
    return n


def _owner(rng: random.Random) -> tuple[str, dict[str, Any]]:
    female = rng.random() < 0.3
    name = rng.choice(FEMALE_NAMES if female else MALE_NAMES)
    if female and rng.random() < 0.6:
        name = f"مسماۃ {name}"
    relation = rng.choice(("بنت", "زوجہ", "بیوہ")) if female else "ولد"
    parent = rng.choice(MALE_NAMES)
    if rng.random() < 0.15:
        name = _slip(name, rng)
    if rng.random() < 0.10:
        parent = _slip(parent, rng)
    qaum = rng.choice(QAUMS) if rng.random() < 0.8 else None
    sakin = rng.choice(SAKINS) if rng.random() < 0.6 else None
    parts = [name, relation, parent]
    if qaum:
        parts += ["قوم", qaum]
    if sakin:
        parts += ["سکنہ", sakin]
    # Labels use ASCII digits everywhere (prepare_dataset's canonical form), e.g. "چک 123 گ ب".
    label = {"name": name, "relation": relation, "parent": parent, "qaum": qaum, "sakin": sakin}
    return " ".join(parts), {k: v.translate(_TO_ASCII) if v else v for k, v in label.items()}


def _share(rng: random.Random, style: str) -> tuple[str, str]:
    share = rng.choice(SHARE_CHOICES)
    if share in FRACTION_WORDS and rng.random() < 0.3:
        return FRACTION_WORDS[share], share
    text = _digits(share, style)
    if rng.random() < 0.15:
        text = f"حصہ {text}"
    return text, share


def _area(rng: random.Random, style: str) -> tuple[str, dict[str, int]]:
    kanal = rng.choice((0, 0, rng.randint(1, 9), rng.randint(1, 20), rng.randint(10, 160)))
    marla = rng.randint(0, MARLA_PER_KANAL - 1)
    sarsahi = rng.randint(0, SARSAHI_PER_MARLA - 1) if rng.random() < 0.35 else 0
    if kanal == marla == sarsahi == 0:
        marla = rng.randint(1, MARLA_PER_KANAL - 1)
    area = {"kanal": kanal, "marla": marla, "sarsahi": sarsahi}
    d = lambda n: _digits(str(n), style)  # noqa: E731
    fmt = rng.random()
    if fmt < 0.12 and kanal <= 20:  # in words
        text = f"{NUMBER_WORDS[kanal]} کنال {NUMBER_WORDS[marla]} {rng.choice(('مرلے', 'مرلہ'))}"
        if sarsahi:
            text += f" {NUMBER_WORDS[sarsahi]} سرسائی"
    elif fmt < 0.40:  # dashed K-M-S
        text = f"{d(kanal)}-{d(marla)}-{d(sarsahi)}" if sarsahi or rng.random() < 0.6 else f"{d(kanal)}-{d(marla)}"
    elif fmt < 0.50:  # shorthand
        text = f"{d(kanal)} ک {d(marla)} م" + (f" {d(sarsahi)} س" if sarsahi else "")
    else:  # full units, zero parts sometimes left out
        parts = []
        if kanal or rng.random() < 0.4:
            parts.append(f"{d(kanal)} کنال")
        parts.append(f"{d(marla)} {rng.choice(('مرلہ', 'مرلے'))}")
        if sarsahi:
            parts.append(f"{d(sarsahi)} سرسائی")
        text = " ".join(parts)
    return text, area


def make_row(rng: random.Random, page: str) -> dict[str, Any]:
    style = rng.choices(("urdu", "ascii", "arabic"), weights=(6, 3, 1))[0]
    khewat, khatooni = _number_no(rng), _number_no(rng)
    owner_text, owner = _owner(rng)
    share_text, share = _share(rng, style)
    area_text, area = _area(rng, style)
    return {
        "page": page,
        "raw": {
            "khewat_no": _digits(khewat, style),
            "khatooni_no": _digits(khatooni, style),
            "owner_details": owner_text,
            "share_fraction": share_text,
            "land_area": area_text,
        },
        "correct": {
            "khewat_no": khewat,
            "khatooni_no": khatooni,
            "owner": owner,
            "share_fraction": share,
            "land_area": area,
        },
    }


def synthesize(num_rows: int, seed: int = 0, rows_per_page: int = 12) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [make_row(rng, f"synth_{i // rows_per_page:05d}") for i in range(num_rows)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--num-rows", type=int, default=4000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--append-to", type=Path, help="real rows to copy in front of the synthetic ones")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        if args.append_to:
            fh.write(args.append_to.read_text(encoding="utf-8-sig").rstrip("\n") + "\n")
        for row in synthesize(args.num_rows, args.seed):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {args.num_rows} synthetic rows to {args.out}")


if __name__ == "__main__":
    main()
