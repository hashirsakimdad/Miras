from fractions import Fraction

import pytest

from backend.app.agents import revenue_math as rm
from backend.app.schemas.document import ILLEGIBLE, JamabandiRow, KhasraLine, LandArea


def row(
    rid: str, khewat: str = "7", share: str = "1/2", area: tuple[int, int, float] = (1, 0, 0), **kw
) -> JamabandiRow:
    return JamabandiRow(
        row_id=rid,
        khewat_no=khewat,
        share_fraction=share,
        land_area=LandArea(kanal=area[0], marla=area[1], sarsahi=area[2]),
        **kw,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1/4", Fraction(1, 4)),
        ("۳/۸", Fraction(3, 8)),
        ("٣/٨", Fraction(3, 8)),
        ("½", Fraction(1, 2)),
        ("0.25", Fraction(1, 4)),
        ("حصہ 1/3", Fraction(1, 3)),
        ("1", Fraction(1)),
        ("", None),
        (ILLEGIBLE, None),
        ("5/4", None),
        ("1/0", None),
        ("abc", None),
    ],
)
def test_parse_share(text: str, expected: Fraction | None) -> None:
    assert rm.parse_share(text) == expected


def test_unit_conversion_round_trip() -> None:
    assert rm.SARSAHI_PER_KANAL == 180
    area = LandArea(kanal=3, marla=19, sarsahi=8)
    assert rm.to_sarsahi(area) == 3 * 180 + 19 * 9 + 8
    assert rm.from_sarsahi(rm.to_sarsahi(area)) == area
    assert rm.from_sarsahi(rm.to_sarsahi(LandArea(kanal=0, marla=20, sarsahi=0))) == LandArea(kanal=1)
    assert rm.from_sarsahi(9) == LandArea(marla=1)


def test_unit_bounds_flags_unnormalized_area() -> None:
    check = rm.check_unit_bounds([row("a", area=(1, 22, 0)), row("b", area=(0, 3, 9))])
    assert check.status == "fail"
    assert check.row_ids == ["a", "b"]
    assert "2K-2M-0S" in check.message and "0K-4M-0S" in check.message
    assert rm.check_unit_bounds([row("a", area=(1, 19, 8.5))]).status == "pass"


def test_share_sums_per_khewat() -> None:
    rows = [
        row("a", "7", "1/2"),
        row("b", "7", "1/4"),
        row("c", "7", "1/4"),
        row("d", "9", "2/3"),
        row("e", "9", "1/4"),
    ]
    checks = {c.khewat_no: c for c in rm.check_share_sums(rows)}
    assert checks["7"].status == "pass"
    assert checks["9"].status == "fail" and "11/12" in checks["9"].message


def test_share_sums_tolerance_and_urdu_khewat() -> None:
    rows = [row("a", "۷", "0.33333"), row("b", "7", "2/3")]
    checks = rm.check_share_sums(rows)
    assert len(checks) == 1 and checks[0].status == "pass"  # |1 - 0.99999667| < 1e-4, ۷ == 7


def test_illegible_share_is_incomplete_not_pass() -> None:
    checks = rm.check_share_sums([row("a", share="1/2"), row("b", share=ILLEGIBLE)])
    assert checks[0].status == "incomplete" and checks[0].row_ids == ["b"]


def test_khasra_total() -> None:
    rows = [row("a", area=(2, 10, 0)), row("b", area=(1, 15, 4)), row("c", area=(0, 14, 5))]
    assert rm.check_khasra_total(rows, LandArea(kanal=5, marla=0, sarsahi=0)).status == "pass"
    fail = rm.check_khasra_total(rows, LandArea(kanal=5, marla=1, sarsahi=0))
    assert fail.status == "fail" and "short by 0K-1M-0S" in fail.message
    assert rm.check_khasra_total(rows, None).status == "incomplete"


def test_overall_status_and_empty_record() -> None:
    assert rm.overall_status(rm.run_all_checks([], None)) == "incomplete"
    good = [row("a", area=(2, 0, 0)), row("b", area=(2, 0, 0))]
    assert rm.overall_status(rm.run_all_checks(good, LandArea(kanal=4))) == "pass"
    bad = [row("a", share="1/2"), row("b", share="1/3")]
    assert rm.overall_status(rm.run_all_checks(bad, LandArea(kanal=2))) == "fail"


def test_share_value_consistency() -> None:
    assert rm.check_share_values([row("a", share="1/4", share_value=0.25)]).status == "pass"
    assert rm.check_share_values([row("a", share="1/4", share_value=0.5)]).status == "fail"


def test_terminology_suggestions_never_rewrite_values() -> None:
    r = row("a", owner_details="احمد ولد علی، موضعہ کوٹلی، virasat")
    found = rm.find_terminology([r])
    assert {(t.original, t.normalized) for t in found} == {("موضعہ", "موضع"), ("virasat", "Wirasat")}
    assert r.owner_details == "احمد ولد علی، موضعہ کوٹلی، virasat"


def khasra(lid: str, kanal: int, marla: int, khewat: str = "7", total: bool = False, **kw) -> KhasraLine:
    return KhasraLine(line_id=lid, khewat_no=khewat, area=LandArea(kanal=kanal, marla=marla), is_total=total, **kw)


def test_khasra_lines_sum_to_the_written_total() -> None:
    # 3-15 + 2-10 = 6-5 (20 marla carry into a kanal).
    checks, notes = rm.check_khasra_lines([khasra("k0", 3, 15), khasra("k1", 2, 10), khasra("k2", 6, 5, total=True)])
    assert [c.status for c in checks] == ["pass", "pass"] and not notes
    checks, _ = rm.check_khasra_lines([khasra("k0", 3, 15), khasra("k1", 2, 10), khasra("k2", 6, 6, total=True)])
    bad = [c for c in checks if c.name == "khasra_sum"][0]
    assert bad.status == "fail" and "short by 0K-1M-0S" in bad.message and bad.row_ids == ["k0", "k1", "k2"]


def test_entered_khasra_total_is_checked_against_the_khasra_lines() -> None:
    # A register's areas are on its khasra lines; its owner rows have none. The written total is not added again.
    lines = [khasra("k0", 3, 15), khasra("k1", 2, 10), khasra("k2", 6, 5, total=True)]
    owners = [row("a"), row("b")]
    assert rm.check_khasra_total(owners, LandArea(kanal=6, marla=5), lines).status == "pass"
    bad = rm.check_khasra_total(owners, LandArea(kanal=7), lines)
    assert bad.status == "fail" and bad.row_ids == ["k0", "k1"] and "short by 0K-15M-0S" in bad.message
    lines[1].illegible_fields = ["area"]
    waiting = rm.check_khasra_total(owners, LandArea(kanal=6, marla=5), lines)
    assert waiting.status == "incomplete" and waiting.row_ids == ["k1"]


def test_khasra_totals_per_holding_and_section() -> None:
    lines = [
        khasra("k0", 1, 0),
        khasra("k1", 1, 0, total=True),
        khasra("k2", 2, 0),  # a second khatooni in the same holding, with its own total
        khasra("k3", 3, 0),
        khasra("k4", 5, 0, total=True),
        khasra("k5", 4, 0, khewat="8"),  # no total written: a note, not a failure
    ]
    checks, notes = rm.check_khasra_lines(lines)
    assert [c.status for c in checks if c.name == "khasra_sum"] == ["pass", "pass"]
    assert len(notes) == 1 and "Khewat 8" in notes[0] and "4K-0M-0S" in notes[0]


def test_khasra_area_out_of_bounds_and_illegible() -> None:
    checks, _ = rm.check_khasra_lines([khasra("k0", 1, 25), khasra("k1", 2, 5, total=True)])
    assert checks[0].name == "khasra_bounds" and checks[0].status == "fail" and checks[0].row_ids == ["k0"]
    unread = khasra("k0", 0, 0, illegible_fields=["area"])
    checks, _ = rm.check_khasra_lines([unread, khasra("k1", 2, 5, total=True)])
    assert [c.status for c in checks if c.name == "khasra_sum"] == ["incomplete"]
    unread.verified_fields = ["area"]  # the clerk typed it
    unread.area = LandArea(kanal=2, marla=5)
    checks, _ = rm.check_khasra_lines([unread, khasra("k1", 2, 5, total=True)])
    assert [c.status for c in checks if c.name == "khasra_sum"] == ["pass"]
    assert rm.check_khasra_lines([]) == ([], [])
