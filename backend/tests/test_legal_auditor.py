import json
from typing import Any

import httpx
import pytest

from backend.app.agents.legal_auditor import LocalLLMClient, audit_record, owner_notes, parse_json_reply
from backend.app.config import Settings
from backend.app.main import make_llm_client
from backend.app.schemas.document import ILLEGIBLE, JamabandiRecord, JamabandiRow, LandArea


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


@pytest.fixture(autouse=True)
def _fresh_reply_cache() -> None:
    from backend.app.agents import legal_auditor

    legal_auditor._REPLY_CACHE.clear()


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
    assert json.loads(llm.calls[0]) == {  # only the owner text is sent; the arithmetic stays in code
        "rows": [{"row_id": r.row_id, "owner_details": r.owner_details} for r in record(("1/2", "1/3")).rows]
    }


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


def big_record(owners: int = 20) -> JamabandiRecord:
    rows = [
        JamabandiRow(
            row_id=f"r{i:02d}",
            khewat_no=str(i // 4),  # 4 owners per khewat
            owner_details=f"مالک {i} ولد علی",
            share_fraction="1/4",
            land_area=LandArea(kanal=1),
        )
        for i in range(owners)
    ]
    return JamabandiRecord(rows=rows)


def test_llm_review_sends_a_page_in_few_batches_that_fit_the_window() -> None:
    """A whole page in one prompt once overflowed the context window; batches are sized by text, few as fit."""
    from backend.app.agents.legal_auditor import REVIEW_BATCH_CHARS

    llm = FakeLLM({"findings": []})
    report = audit_record(big_record(120), llm)
    assert report.llm_used
    sent = [json.loads(c)["rows"] for c in llm.calls]
    assert 1 < len(sent) < 10
    assert [r["row_id"] for batch in sent for r in batch] == [f"r{i:02d}" for i in range(120)]
    for batch in sent:
        assert len(json.dumps(batch, ensure_ascii=False)) <= REVIEW_BATCH_CHARS
        assert set(batch[0]) == {"row_id", "owner_details"}
    for a, b in zip(sent, sent[1:], strict=False):  # a khewat (4 owners) is not split between prompts
        assert int(a[-1]["row_id"][1:]) % 4 == 3 and int(b[0]["row_id"][1:]) % 4 == 0


def test_rows_without_owner_text_are_not_sent() -> None:
    rec = big_record(4)
    rec.rows[1].owner_details = ""
    rec.rows[2].owner_details = ILLEGIBLE
    llm = FakeLLM({"findings": []})
    audit_record(rec, llm)
    assert [r["row_id"] for r in json.loads(llm.calls[0])["rows"]] == ["r00", "r03"]
    llm = FakeLLM({"findings": []})
    for row in rec.rows:
        row.owner_details = ""
    report = audit_record(rec, llm)
    assert llm.calls == [] and not report.llm_used and report.llm_notes is None


def test_same_page_is_not_reviewed_twice() -> None:
    llm = FakeLLM({"findings": []})
    audit_record(big_record(8), llm)
    audit_record(big_record(8), llm)  # sign-off re-runs the audit on unchanged rows
    assert len(llm.calls) == 1


def test_review_stops_when_the_page_changes() -> None:
    llm = FakeLLM({"findings": []})
    asked = []

    def keep_going() -> bool:
        asked.append(1)
        return len(asked) == 1  # wanted for the first batch only

    report = audit_record(big_record(120), llm, keep_going)
    assert len(llm.calls) == 1 and not report.llm_used and "stopped" in (report.llm_notes or "")


def test_llm_review_keeps_batches_done_before_a_failure() -> None:
    class FailsSecond(FakeLLM):
        def complete_json(self, system: str, user: str) -> dict[str, Any]:
            self.calls.append(user)
            if len(self.calls) == 2:
                raise TimeoutError("slow")
            return {"notes": ""}

    llm = FailsSecond({})
    report = audit_record(big_record(120), llm)
    assert len(llm.calls) > 2 and report.llm_used  # later batches still reviewed; math checks unchanged


def test_gguf_client_loads_on_first_use_and_refuses_when_memory_is_short(tmp_path, monkeypatch) -> None:
    import sys
    import types

    from backend.app.agents.legal_auditor import GGUFClient, LowMemoryError

    loads: list[str] = []

    class FakeLlama:
        def __init__(self, model_path: str, **_: Any) -> None:
            loads.append(model_path)

        def create_chat_completion(self, **_: Any) -> dict[str, Any]:
            return {"choices": [{"message": {"content": '{"notes": "fine"}'}}]}

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 1024)
    free = {"mb": 500.0}
    client = GGUFClient(model, min_free_mb=2000, free_mb=lambda: free["mb"])
    assert not client.loaded  # nothing loaded at startup

    with pytest.raises(LowMemoryError):
        client.complete_json("s", "u")
    assert not client.loaded and loads == []

    free["mb"] = 4000.0  # memory freed up: the next call loads it once
    assert client.complete_json("s", "u") == {"notes": "fine"}
    assert client.complete_json("s", "u") == {"notes": "fine"}
    assert client.loaded and len(loads) == 1


def test_low_memory_keeps_the_deterministic_audit(tmp_path, monkeypatch) -> None:
    import sys
    import types

    from backend.app.agents.legal_auditor import GGUFClient

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=object))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    report = audit_record(record(), GGUFClient(model, min_free_mb=10_000, free_mb=lambda: 100.0))
    assert not report.llm_used
    assert report.status == audit_record(record()).status
    assert "LowMemoryError" in (report.llm_notes or "")


def test_one_malformed_batch_does_not_stop_the_review() -> None:
    from backend.app.agents.legal_auditor import _row_batches

    class BadFirst(FakeLLM):
        def complete_json(self, system: str, user: str) -> dict[str, Any]:
            self.calls.append(user)
            if len(self.calls) == 1:
                raise json.JSONDecodeError("Expecting ',' delimiter", "{", 1)
            return {"notes": ""}

    llm = BadFirst({})
    report = audit_record(big_record(120), llm)
    assert len(llm.calls) == len(_row_batches(big_record(120).rows)) > 1 and report.llm_used


def test_low_memory_is_not_retried_for_every_batch(tmp_path, monkeypatch) -> None:
    import sys
    import types

    from backend.app.agents.legal_auditor import GGUFClient

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=object))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    checks: list[int] = []
    client = GGUFClient(model, min_free_mb=10_000, free_mb=lambda: checks.append(1) or 100.0)
    audit_record(big_record(20), client)
    assert len(checks) == 1
