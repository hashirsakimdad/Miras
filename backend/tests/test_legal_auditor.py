import json
from typing import Any

import httpx
import pytest

from backend.app.agents.legal_auditor import LocalLLMClient, audit_record, owner_notes, parse_json_reply
from backend.app.config import Settings
from backend.app.main import make_llm_client
from backend.app.schemas.document import JamabandiRecord, JamabandiRow, LandArea


def record(shares: tuple[str, str] = ("1/2", "1/2")) -> JamabandiRecord:
    rows = [
        JamabandiRow(
            row_id="r1",
            khewat_no="7",
            owner_details="احمد ولد علی moza کوٹلی",
            share_fraction=shares[0],
            land_area=LandArea(kanal=2),
        ),
        JamabandiRow(
            row_id="r2",
            khewat_no="7",
            owner_details="بشیر ولد علی",
            share_fraction=shares[1],
            land_area=LandArea(kanal=2),
        ),
    ]
    return JamabandiRecord(rows=rows, khasra_total=LandArea(kanal=4))


class FakeLLM:
    def __init__(self, reply: dict[str, Any] | Exception) -> None:
        self.reply = reply
        self.calls: list[str] = []

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_deterministic_audit_without_llm() -> None:
    report = audit_record(record())
    assert report.status == "pass"
    assert not report.llm_used and report.llm_notes is None
    assert [(t.original, t.normalized) for t in report.terminology] == [("moza", "Mauza")]


def test_failing_math_is_reported() -> None:
    report = audit_record(record(("1/2", "1/3")))
    assert report.status == "fail"
    assert any(c.name == "share_sum" and c.status == "fail" for c in report.checks)


def test_llm_cannot_override_math_and_hallucinated_terms_are_dropped() -> None:
    llm = FakeLLM(
        {
            "findings": [
                {"row_id": "r1", "quote": "احمد ولد علی", "note": "Mauza spelt in Latin script."},  # kept
                {"row_id": "r2", "quote": "نامعلوم", "note": "x"},  # quote not in the row -> dropped
            ],
            "terminology": [
                {"row_id": "r2", "original": "بشیر", "normalized": "بشير"},  # text exists -> kept
                {"row_id": "r2", "original": "انتقل", "normalized": "انتقال"},  # not in the row -> dropped
                {"row_id": "nope", "original": "x", "normalized": "y"},  # unknown row -> dropped
                {"row_id": "r1", "original": "moza", "normalized": "Mauza"},  # duplicate -> dropped
                "garbage",
            ],
        }
    )
    report = audit_record(record(("1/2", "1/3")), llm)
    assert report.status == "fail"  # LLM notes do not change it
    assert report.llm_used and report.llm_notes == "Row r1: Mauza spelt in Latin script."
    assert sorted((t.row_id, t.original) for t in report.terminology) == [("r1", "moza"), ("r2", "بشیر")]
    assert "arithmetic_checks" in llm.calls[0]


def test_llm_owner_claims_are_decided_by_code() -> None:
    # Brothers: same father, different owners. The fine-tuned 3B model called this a repeated owner and also
    # claimed the father's name was missing; neither claim reaches the clerk.
    llm = FakeLLM(
        {
            "notes": "free text cannot be checked",
            "findings": [
                {"row_id": "r2", "quote": "بشیر ولد علی", "note": "Repeats the owner name from row r1."},
                {"row_id": "r1", "quote": "احمد ولد علی", "note": "The father's name is missing."},
            ],
        }
    )
    report = audit_record(record(), llm)
    assert report.llm_used and report.llm_notes is None
    assert report.notes == []


def test_owner_notes() -> None:
    rows = [
        JamabandiRow(row_id="r1", khewat_no="7", owner_details="نذیر احمدولد غلام رسول قوم جٹ سکنہ چک 12"),
        JamabandiRow(row_id="r2", khewat_no="7", owner_details="محمد اسلم ولد غلام رسول قوم جٹ"),  # brother: fine
        JamabandiRow(row_id="r3", khewat_no="7", owner_details="محمد اسلم قوم جٹ"),  # no parentage
        JamabandiRow(row_id="r4", khewat_no="7", owner_details="نذیر احمد ولد غلام رسول"),  # same as r1
        JamabandiRow(row_id="r5", khewat_no="8", owner_details="نذیر احمد ولد غلام رسول"),  # other khewat: fine
        JamabandiRow(row_id="r6", khewat_no="7", owner_details="[ILLEGIBLE — MANUAL ENTRY REQUIRED]"),
    ]
    notes = owner_notes(rows)
    assert len(notes) == 2
    assert notes[0].startswith("Row r3: no father's") and notes[1].startswith("Row r4: same owner")


def test_llm_failure_keeps_deterministic_result() -> None:
    report = audit_record(record(), FakeLLM(TimeoutError("groq down")))
    assert report.status == "pass"
    assert not report.llm_used
    assert "unavailable" in (report.llm_notes or "")


def local_server(reply_content: str, models: list[str] | None = None) -> tuple[httpx.MockTransport, list[dict]]:
    """Fake Ollama/LM Studio OpenAI-compatible server."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in (models or ["qwen2.5:7b"])]})
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": reply_content}}]})

    return httpx.MockTransport(handler), seen


def test_local_llm_client_runs_in_audit() -> None:
    reply = json.dumps({"findings": [], "terminology": []})
    transport, seen = local_server(reply)
    client = LocalLLMClient(transport=transport)
    assert client.available() == (True, "ok")
    report = audit_record(record(), client)
    assert report.status == "pass" and report.llm_used and report.llm_notes is None
    body = seen[0]
    assert body["model"] == "qwen2.5:7b" and body["temperature"] == 0.0
    assert body["response_format"] == {"type": "json_object"}


def test_local_llm_reports_missing_model() -> None:
    transport, _ = local_server("{}", models=["llama3.1:8b"])
    ok, reason = LocalLLMClient(transport=transport).available()
    assert not ok and "qwen2.5:7b" in reason


def test_parse_json_reply_handles_fenced_output() -> None:
    assert parse_json_reply('```json\n{"notes": "x"}\n```') == {"notes": "x"}
    assert parse_json_reply('Here you go: {"notes": "y"} done') == {"notes": "y"}
    with pytest.raises(ValueError):
        parse_json_reply("no json here")


def test_make_llm_client_disables_when_server_down() -> None:
    # Nothing listens on this port, so the startup check fails and the audit stays arithmetic-only.
    settings = Settings(llm_provider="local", llm_base_url="http://127.0.0.1:9/v1", _env_file=None)
    assert make_llm_client(settings) is None
    assert make_llm_client(Settings(llm_provider="none", _env_file=None)) is None
    assert make_llm_client(Settings(llm_provider="groq", groq_api_key=None, _env_file=None)) is None
