from typing import Any

from backend.app.agents.row_parser import RowParser
from backend.app.config import Settings
from backend.app.main import make_llm_client
from backend.app.schemas.document import ILLEGIBLE, JamabandiRow, LandArea
from ml_pipeline.llm_finetune.prompts import SYSTEM_PROMPT


class FakeLLM:
    def __init__(self, reply: dict[str, Any] | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def row(**kw: Any) -> JamabandiRow:
    return JamabandiRow(row_id="r001", **kw)


def test_words_area_is_filled_and_marked_low_confidence() -> None:
    r = row(low_confidence_fields=["land_area"])
    llm = FakeLLM({"land_area": {"kanal": 2, "marla": 7, "sarsahi": 0}})
    assert RowParser(llm).apply(r, {"land_area": "دو کنال سات مرلے"}) == ["land_area"]
    assert r.land_area == LandArea(kanal=2, marla=7) and "land_area" in r.low_confidence_fields
    assert llm.calls[0][0] == SYSTEM_PROMPT  # same prompt as training


def test_no_call_when_code_already_parsed_everything() -> None:
    r = row(khewat_no="7", share_fraction="1/2", share_value=0.5, land_area=LandArea(kanal=2))
    llm = FakeLLM({})
    assert RowParser(llm).apply(r, {"khewat_no": "۷", "share_fraction": "۱/۲", "land_area": "2-0-0"}) == []
    assert llm.calls == []


def test_rejects_numbers_that_are_not_on_the_page() -> None:
    r = row(low_confidence_fields=["land_area"], share_fraction="۱ بٹا ۳")
    llm = FakeLLM({"land_area": {"kanal": 4, "marla": 9}, "share_fraction": "1/4"})
    assert RowParser(llm).apply(r, {"land_area": "۴ کنال ۱۲ مرلہ ۵ ۶", "share_fraction": "۱ بٹا ۳"}) == []
    assert r.land_area == LandArea() and r.share_value is None


def test_rejects_impossible_values() -> None:
    r = row(low_confidence_fields=["land_area"])
    llm = FakeLLM({"land_area": {"kanal": 2, "marla": 25}})
    assert RowParser(llm).apply(r, {"land_area": "دو کنال پچیس مرلے"}) == []


def test_share_in_words_is_accepted() -> None:
    r = row(share_fraction="نصف")
    llm = FakeLLM({"share_fraction": "1/2"})
    assert RowParser(llm).apply(r, {"share_fraction": "نصف"}) == ["share_fraction"]
    assert r.share_fraction == "1/2" and r.share_value == 0.5


def test_illegible_cells_are_never_filled() -> None:
    r = row(illegible_fields=["land_area"], low_confidence_fields=["land_area"], share_fraction="نصف")
    llm = FakeLLM({"land_area": {"kanal": 1}, "share_fraction": "1/2"})
    RowParser(llm).apply(r, {"land_area": "", "share_fraction": "نصف"})
    assert r.land_area == LandArea()
    assert ILLEGIBLE in llm.calls[0][1]  # the model is told the cell is illegible


def test_llm_error_leaves_row_unchanged() -> None:
    r = row(share_fraction="نصف")
    assert RowParser(FakeLLM(TimeoutError())).apply(r, {"share_fraction": "نصف"}) == []
    assert r.share_value is None


def test_missing_gguf_disables_llm(tmp_path) -> None:
    settings = Settings(llm_provider="gguf", llm_gguf_path=tmp_path / "nope.gguf", _env_file=None)
    assert not settings.llm_enabled
    assert make_llm_client(settings) is None
