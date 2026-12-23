"""Deterministic Jamabandi arithmetic (Core Rule 4). The LLM never overrides these results.

Units: ``1 Kanal = 20 Marla`` and ``1 Marla = 9 Sarsahi``, so ``1 Kanal = 180 Sarsahi``.
Shares (*Hissadari*) of all co-owners in one *Khewat* must sum to ``1`` within ``1e-4``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from fractions import Fraction

from backend.app.schemas.document import (
    ILLEGIBLE,
    AuditCheck,
    JamabandiRow,
    KhasraLine,
    LandArea,
    TermNormalization,
)

MARLA_PER_KANAL = 20
SARSAHI_PER_MARLA = 9
SARSAHI_PER_KANAL = MARLA_PER_KANAL * SARSAHI_PER_MARLA
SHARE_TOLERANCE = 1e-4
AREA_TOLERANCE_SARSAHI = 1e-3

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_VULGAR = {"½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}
_FRACTION_RE = re.compile(r"(\d+)\s*[/⁄∕÷]\s*(\d+)")
_DECIMAL_RE = re.compile(r"\d*\.\d+|\d+")


def normalize_digits(text: str) -> str:
    """Urdu (U+06F0) and Arabic-Indic (U+0660) digits -> ASCII; Arabic decimal/fraction marks -> ASCII."""
    out = text.translate(_DIGITS).replace("٫", ".").replace("٬", "").replace("؍", "/")
    for glyph, ascii_ in _VULGAR.items():
        out = out.replace(glyph, ascii_)
    return out


def is_missing(value: str) -> bool:
    return not value.strip() or value.strip() == ILLEGIBLE


def parse_share(text: str) -> Fraction | None:
    """Parse ``"1/4"``, ``"۳/۸"``, ``"½"`` or ``"0.25"``. Returns ``None`` if it is not a valid share in (0, 1]."""
    if is_missing(text):
        return None
    s = normalize_digits(text)
    match = _FRACTION_RE.search(s)
    if match:
        num, den = int(match.group(1)), int(match.group(2))
        if den == 0:
            return None
        value = Fraction(num, den)
    else:
        match = _DECIMAL_RE.search(s)
        if not match:
            return None
        value = Fraction(match.group(0)).limit_denominator(1_000_000)
    return value if 0 < value <= 1 else None


def to_sarsahi(area: LandArea) -> float:
    return area.kanal * SARSAHI_PER_KANAL + area.marla * SARSAHI_PER_MARLA + area.sarsahi


def from_sarsahi(total: float) -> LandArea:
    kanal, rest = divmod(total, SARSAHI_PER_KANAL)
    marla, sarsahi = divmod(rest, SARSAHI_PER_MARLA)
    return LandArea(kanal=int(kanal), marla=int(marla), sarsahi=round(sarsahi, 4))


def format_area(area: LandArea) -> str:
    sarsahi = int(area.sarsahi) if float(area.sarsahi).is_integer() else area.sarsahi
    return f"{area.kanal}K-{area.marla}M-{sarsahi}S"


def check_unit_bounds(rows: list[JamabandiRow]) -> AuditCheck:
    """Each row must be in normalized form: marla < 20 and sarsahi < 9."""
    bad = [
        r
        for r in rows
        if "land_area" not in r.illegible_fields
        and (r.land_area.marla >= MARLA_PER_KANAL or r.land_area.sarsahi >= SARSAHI_PER_MARLA)
    ]
    if not bad:
        return AuditCheck(
            name="unit_bounds", status="pass", message="All areas are in normalized Kanal-Marla-Sarsahi form."
        )
    details = "; ".join(
        f"row {r.row_id}: {format_area(r.land_area)} should be {format_area(from_sarsahi(to_sarsahi(r.land_area)))}"
        for r in bad
    )
    return AuditCheck(
        name="unit_bounds",
        status="fail",
        row_ids=[r.row_id for r in bad],
        message=f"Area not normalized (20 Marla = 1 Kanal, 9 Sarsahi = 1 Marla): {details}",
    )


def check_khasra_total(
    rows: list[JamabandiRow], total: LandArea | None, lines: list[KhasraLine] | None = None
) -> AuditCheck:
    """The page's areas must add up to the total the clerk entered.

    A register writes areas on its khasra lines, not on owner rows: when the page has such lines, they are what is
    added up (without the written totals among them). Otherwise the owner rows' areas are.
    """
    if total is None:
        return AuditCheck(
            name="khasra_total",
            status="incomplete",
            message="No total Khasra area entered; sub-plot sum cannot be verified.",
        )
    plots = [ln for ln in lines or [] if not ln.is_total]
    if plots:
        ids, areas = [ln.line_id for ln in plots], [ln.area for ln in plots]
        missing = [ln.line_id for ln in plots if _unread_area(ln)]
    else:
        ids, areas = [r.row_id for r in rows], [r.land_area for r in rows]
        missing = [r.row_id for r in rows if "land_area" in r.illegible_fields and "land_area" not in r.verified_fields]
    if missing:
        return AuditCheck(
            name="khasra_total",
            status="incomplete",
            row_ids=missing,
            message="Some land areas are illegible and still need manual entry.",
        )
    got = sum(to_sarsahi(a) for a in areas)
    want = to_sarsahi(total)
    if abs(got - want) <= AREA_TOLERANCE_SARSAHI:
        return AuditCheck(
            name="khasra_total", status="pass", message=f"Sub-plot areas sum to the Khasra total {format_area(total)}."
        )
    diff = from_sarsahi(abs(got - want))
    return AuditCheck(
        name="khasra_total",
        status="fail",
        row_ids=ids,
        message=f"Sub-plots sum to {format_area(from_sarsahi(got))} but the Khasra total is "
        f"{format_area(total)} ({'over' if got > want else 'short'} by {format_area(diff)}).",
    )


def _unread_area(line: KhasraLine) -> bool:
    return "area" in line.illegible_fields and "area" not in line.verified_fields


def check_khasra_lines(lines: list[KhasraLine]) -> tuple[list[AuditCheck], list[str]]:
    """Khasra areas of a holding must add up to the total written under them (20 Marla = 1 Kanal, 9 Sarsahi = 1
    Marla), and every area must be in normal form. Returns (checks, advisory notes).

    A holding can carry several totals (one per khatooni): each total covers the lines since the one before it. A
    holding with no written total (it may continue on the next page) gets a note, not a failed check.
    """
    if not lines:
        return [], []
    checks: list[AuditCheck] = []
    notes: list[str] = []
    bad = [
        ln
        for ln in lines
        if not _unread_area(ln) and (ln.area.marla >= MARLA_PER_KANAL or ln.area.sarsahi >= SARSAHI_PER_MARLA)
    ]
    if bad:
        details = "; ".join(
            f"line {ln.line_id}: {format_area(ln.area)} should be {format_area(from_sarsahi(to_sarsahi(ln.area)))}"
            for ln in bad
        )
        checks.append(
            AuditCheck(
                name="khasra_bounds",
                status="fail",
                row_ids=[ln.line_id for ln in bad],
                message=f"Khasra area not normalized (20 Marla = 1 Kanal, 9 Sarsahi = 1 Marla): {details}",
            )
        )
    else:
        checks.append(
            AuditCheck(name="khasra_bounds", status="pass", message="All khasra areas are in Kanal-Marla-Sarsahi form.")
        )

    holdings: dict[str, list[KhasraLine]] = defaultdict(list)
    for ln in lines:
        holdings[ln.khewat_no].append(ln)
    for khewat, group in holdings.items():
        name = f"Khewat {khewat}" if khewat else "Lines with no khewat number"
        parts: list[KhasraLine] = []
        for ln in group:
            if not ln.is_total:
                parts.append(ln)
                continue
            ids = [x.line_id for x in [*parts, ln]]
            if not parts:
                checks.append(
                    AuditCheck(
                        name="khasra_sum",
                        status="incomplete",
                        khewat_no=khewat or None,
                        row_ids=ids,
                        message=f"{name}: a total {format_area(ln.area)} with no khasra lines above it.",
                    )
                )
            elif any(_unread_area(x) for x in [*parts, ln]):
                checks.append(
                    AuditCheck(
                        name="khasra_sum",
                        status="incomplete",
                        khewat_no=khewat or None,
                        row_ids=[x.line_id for x in [*parts, ln] if _unread_area(x)],
                        message=f"{name}: some khasra areas are illegible and still need manual entry.",
                    )
                )
            else:
                got = sum(to_sarsahi(x.area) for x in parts)
                want = to_sarsahi(ln.area)
                if abs(got - want) <= AREA_TOLERANCE_SARSAHI:
                    checks.append(
                        AuditCheck(
                            name="khasra_sum",
                            status="pass",
                            khewat_no=khewat or None,
                            row_ids=ids,
                            message=f"{name}: {len(parts)} khasra areas sum to the written total "
                            f"{format_area(ln.area)}.",
                        )
                    )
                else:
                    diff = from_sarsahi(abs(got - want))
                    checks.append(
                        AuditCheck(
                            name="khasra_sum",
                            status="fail",
                            khewat_no=khewat or None,
                            row_ids=ids,
                            message=f"{name}: khasra areas sum to {format_area(from_sarsahi(got))} but the written "
                            f"total is {format_area(ln.area)} ({'over' if got > want else 'short'} by "
                            f"{format_area(diff)}).",
                        )
                    )
            parts = []
        if parts:
            total = from_sarsahi(sum(to_sarsahi(x.area) for x in parts if not _unread_area(x)))
            notes.append(
                f"{name}: no total written under its last {len(parts)} khasra line(s) (they add up to "
                f"{format_area(total)}); check the next page."
            )
    return checks, notes


def check_share_sums(rows: list[JamabandiRow]) -> list[AuditCheck]:
    """Hissadari: co-owner shares in each Khewat must sum to 1."""
    checks: list[AuditCheck] = []
    no_khewat = [r.row_id for r in rows if is_missing(r.khewat_no)]
    if no_khewat:
        checks.append(
            AuditCheck(
                name="share_sum",
                status="incomplete",
                row_ids=no_khewat,
                message="Khewat number missing or illegible; these rows cannot be grouped.",
            )
        )
    groups: dict[str, list[JamabandiRow]] = defaultdict(list)
    for r in rows:
        if not is_missing(r.khewat_no):
            groups[normalize_digits(r.khewat_no).strip()].append(r)

    for khewat, members in sorted(groups.items()):
        ids = [r.row_id for r in members]
        shares = [(r, parse_share(r.share_fraction)) for r in members]
        unreadable = [r.row_id for r, s in shares if s is None]
        if unreadable:
            checks.append(
                AuditCheck(
                    name="share_sum",
                    status="incomplete",
                    khewat_no=khewat,
                    row_ids=unreadable,
                    message=f"Khewat {khewat}: share missing, illegible or not a fraction in (0, 1].",
                )
            )
            continue
        total = sum((s for _, s in shares), Fraction(0))
        if abs(float(total) - 1.0) <= SHARE_TOLERANCE:
            checks.append(
                AuditCheck(
                    name="share_sum",
                    status="pass",
                    khewat_no=khewat,
                    row_ids=ids,
                    message=f"Khewat {khewat}: {len(members)} co-owner shares sum to 1.",
                )
            )
        else:
            checks.append(
                AuditCheck(
                    name="share_sum",
                    status="fail",
                    khewat_no=khewat,
                    row_ids=ids,
                    message=f"Khewat {khewat}: shares sum to {total} ({float(total):.6f}), expected 1.",
                )
            )
    return checks


def check_share_values(rows: list[JamabandiRow]) -> AuditCheck:
    """``share_value`` (float) must agree with ``share_fraction`` (string) where both are present."""
    bad = []
    for r in rows:
        parsed = parse_share(r.share_fraction)
        if parsed is not None and r.share_value is not None and abs(float(parsed) - r.share_value) > SHARE_TOLERANCE:
            bad.append(r.row_id)
    if bad:
        return AuditCheck(
            name="share_value_consistency",
            status="fail",
            row_ids=bad,
            message="share_value does not match share_fraction.",
        )
    return AuditCheck(name="share_value_consistency", status="pass", message="share_value matches share_fraction.")


def check_illegible(rows: list[JamabandiRow]) -> AuditCheck:
    pending = [
        r.row_id
        for r in rows
        if any(getattr(r, f) == ILLEGIBLE for f in ("khewat_no", "khatooni_no", "owner_details", "share_fraction"))
    ]
    if pending:
        return AuditCheck(
            name="manual_entry",
            status="incomplete",
            row_ids=pending,
            message=f"{len(pending)} row(s) still contain {ILLEGIBLE}.",
        )
    return AuditCheck(name="manual_entry", status="pass", message="No illegible placeholders remain.")


# Canonical revenue terms (CLAUDE.md §4 Stage 3). Keys are lower-cased variants.
CANONICAL_TERMS: dict[str, str] = {
    "mouza": "Mauza",
    "mauza": "Mauza",
    "moza": "Mauza",
    "mouzah": "Mauza",
    "mauzah": "Mauza",
    "موضعہ": "موضع",
    "موزع": "موضع",
    "موضاع": "موضع",
    "khasra": "Khasra",
    "khasrah": "Khasra",
    "khusra": "Khasra",
    "kasra": "Khasra",
    "کھسرہ": "خسرہ",
    "خصرہ": "خسرہ",
    "خسره": "خسرہ",
    "intiqal": "Intiqal",
    "inteqal": "Intiqal",
    "intqal": "Intiqal",
    "intikal": "Intiqal",
    "انتقل": "انتقال",
    "انتغال": "انتقال",
    "wirasat": "Wirasat",
    "virasat": "Wirasat",
    "warasat": "Wirasat",
    "wirasaat": "Wirasat",
    "وراثة": "وراثت",
    "وارثت": "وراثت",
    "وراست": "وراثت",
    "hissadari": "Hissadari",
    "hissa dari": "Hissadari",
    "hisadari": "Hissadari",
    "hissedari": "Hissadari",
    "حصہ داری": "حصہ داری",
    "حصے داری": "حصہ داری",
    "حصه داری": "حصہ داری",
}
_TERM_RE = re.compile("|".join(sorted((re.escape(k) for k in CANONICAL_TERMS), key=len, reverse=True)), re.IGNORECASE)


def find_terminology(rows: list[JamabandiRow]) -> list[TermNormalization]:
    """Suggest canonical spellings. Values are never rewritten automatically (names stay as the clerk entered them)."""
    found: list[TermNormalization] = []
    for r in rows:
        for field in ("owner_details",):
            for m in _TERM_RE.finditer(getattr(r, field)):
                canonical = CANONICAL_TERMS[m.group(0).lower()]
                if m.group(0) != canonical:
                    found.append(
                        TermNormalization(original=m.group(0), normalized=canonical, field=field, row_id=r.row_id)
                    )
    return found


def run_all_checks(
    rows: list[JamabandiRow], khasra_total: LandArea | None, khasra_lines: list[KhasraLine] | None = None
) -> list[AuditCheck]:
    if not rows:
        return [
            AuditCheck(name="rows_present", status="incomplete", message="No Jamabandi rows extracted or entered yet.")
        ]
    return [
        check_illegible(rows),
        check_unit_bounds(rows),
        check_share_values(rows),
        *check_share_sums(rows),
        check_khasra_total(rows, khasra_total, khasra_lines),
        *check_khasra_lines(khasra_lines or [])[0],
    ]


def overall_status(checks: list[AuditCheck]) -> str:
    if any(c.status == "fail" for c in checks):
        return "fail"
    if any(c.status == "incomplete" for c in checks):
        return "incomplete"
    return "pass"
