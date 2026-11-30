"""Agentic legal & arithmetic auditor: a LangGraph state machine over one Jamabandi record.

Graph: ``arithmetic -> terminology -> llm_review`` (the last node only when an LLM client is configured).

* ``arithmetic`` runs the deterministic revenue math in ``revenue_math`` (authoritative).
* ``terminology`` finds non-canonical revenue terms with a fixed dictionary.
* ``llm_review`` (only when an LLM is configured) asks the project's fine-tuned Qwen 2.5 (``GGUFClient``, run
  in-process), or an OpenAI-compatible server / Groq as alternatives, at ``temperature=0.0`` for JSON notes and extra
  terminology suggestions. The LLM is advisory: it cannot change any check status or any field
  value, and every suggestion it makes is dropped unless the quoted text really occurs in that row (no hallucinations).
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Protocol, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from backend.app.agents import revenue_math
from backend.app.schemas.document import AuditCheck, AuditReport, JamabandiRecord, JamabandiRow, TermNormalization

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a revenue-record auditor for Pakistani land records (Jamabandi / Register Haqdaran Zameen).
You review rows that were already checked by deterministic arithmetic. You MUST NOT recompute, override or
contradict those arithmetic results, and you MUST NOT invent, correct or guess names, numbers or shares.
Your job: (1) write short audit notes for a revenue clerk (English, max 5 sentences) about anything that looks
legally inconsistent (e.g. a Khewat whose co-owners repeat, Wirasat entries without parentage); (2) list revenue
terms that are misspelt and their canonical form (Mauza, Khasra, Intiqal, Wirasat, Hissadari, or the Urdu
موضع, خسرہ, انتقال, وراثت, حصہ داری). Quote the misspelt text exactly as it appears.
Reply with JSON only:
{"notes": string, "terminology": [{"row_id": string, "original": string, "normalized": string}]}"""


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str) -> dict[str, Any]: ...


def parse_json_reply(text: str) -> dict[str, Any]:
    """Parse a model reply as a JSON object; small local models sometimes wrap it in ``` fences or prose."""
    text = (text or "").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM reply is not a JSON object")
    return value


class GGUFClient:
    """The project's own fine-tuned model (``checkpoints/*.gguf``), run inside the API process with llama.cpp.

    Exported by ``ml_pipeline/llm_finetune/kaggle_finetune.ipynb``. Always ``temperature=0.0`` + JSON mode. llama.cpp
    is not thread-safe, so calls are serialized.
    """

    def __init__(self, model_path: Path, n_ctx: int = 2048, n_threads: int | None = None) -> None:
        from llama_cpp import Llama

        self._llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self._lock = threading.Lock()
        self.model = model_path.name

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        with self._lock:
            out = self._llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=512,
                response_format={"type": "json_object"},
            )
        return parse_json_reply(out["choices"][0]["message"]["content"] or "{}")


class LocalLLMClient:
    """Any OpenAI-compatible chat endpoint running locally (Ollama, LM Studio, llama.cpp, vLLM).

    Default: Ollama at ``http://localhost:11434/v1`` with ``qwen2.5:7b``. Always ``temperature=0.0`` + JSON mode.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b",
        api_key: str | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def available(self) -> tuple[bool, str]:
        """Quick startup check: is the server up and is the model pulled?"""
        try:
            res = self._client.get("/models", timeout=3.0)
            res.raise_for_status()
        except Exception as exc:
            return False, f"server not reachable ({type(exc).__name__})"
        ids = {str(m.get("id", "")) for m in (res.json().get("data") or []) if isinstance(m, dict)}
        if ids and self._model not in ids and f"{self._model}:latest" not in ids:
            return False, f"model {self._model!r} not found (have: {', '.join(sorted(ids))})"
        return True, "ok"

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        res = self._client.post(
            "/chat/completions",
            json={
                "model": self._model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        res.raise_for_status()
        return parse_json_reply(res.json()["choices"][0]["message"]["content"] or "{}")


class GroqClient:
    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile", timeout: float = 30.0) -> None:
        from groq import Groq

        self._client = Groq(api_key=api_key, timeout=timeout)
        self._model = model

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return parse_json_reply(response.choices[0].message.content or "{}")


class AuditState(TypedDict, total=False):
    rows: list[JamabandiRow]
    record: JamabandiRecord
    checks: list[AuditCheck]
    terminology: list[TermNormalization]
    llm_notes: str | None
    llm_used: bool


def _row_payload(rows: list[JamabandiRow]) -> list[dict[str, Any]]:
    return [
        {
            "row_id": r.row_id,
            "khewat_no": r.khewat_no,
            "khatooni_no": r.khatooni_no,
            "owner_details": r.owner_details,
            "share_fraction": r.share_fraction,
            "land_area": revenue_math.format_area(r.land_area),
        }
        for r in rows
    ]


def build_auditor_graph(llm: LLMClient | None = None):
    def arithmetic(state: AuditState) -> AuditState:
        record = state["record"]
        return {"rows": record.rows, "checks": revenue_math.run_all_checks(record.rows, record.khasra_total)}

    def terminology(state: AuditState) -> AuditState:
        return {"terminology": revenue_math.find_terminology(state["rows"])}

    def llm_review(state: AuditState) -> AuditState:
        assert llm is not None
        user = json.dumps(
            {"rows": _row_payload(state["rows"]), "arithmetic_checks": [c.model_dump() for c in state["checks"]]},
            ensure_ascii=False,
        )
        try:
            reply = llm.complete_json(SYSTEM_PROMPT, user)
        except Exception as exc:  # network, auth, bad JSON: the deterministic audit still stands
            log.warning("LLM review failed: %s", exc)
            return {"llm_notes": f"LLM review unavailable ({type(exc).__name__}).", "llm_used": False}

        by_id = {r.row_id: r for r in state["rows"]}
        known = {(t.row_id, t.original) for t in state["terminology"]}
        extra: list[TermNormalization] = []
        for item in reply.get("terminology") or []:
            if not isinstance(item, dict):
                continue
            row = by_id.get(str(item.get("row_id", "")))
            original, normalized = str(item.get("original", "")), str(item.get("normalized", ""))
            if row is None or not original or not normalized or original == normalized:
                continue
            if original not in row.owner_details or (row.row_id, original) in known:
                continue  # drop suggestions that quote text which is not on the page
            extra.append(
                TermNormalization(original=original, normalized=normalized, field="owner_details", row_id=row.row_id)
            )
            known.add((row.row_id, original))
        notes = reply.get("notes")
        return {
            "terminology": state["terminology"] + extra,
            "llm_notes": str(notes)[:2000] if notes else None,
            "llm_used": True,
        }

    graph = StateGraph(AuditState)
    graph.add_node("arithmetic", arithmetic)
    graph.add_node("terminology", terminology)
    graph.add_edge(START, "arithmetic")
    graph.add_edge("arithmetic", "terminology")
    if llm is not None:
        graph.add_node("llm_review", llm_review)
        graph.add_edge("terminology", "llm_review")
        graph.add_edge("llm_review", END)
    else:
        graph.add_edge("terminology", END)
    return graph.compile()


def audit_record(record: JamabandiRecord, llm: LLMClient | None = None) -> AuditReport:
    state = build_auditor_graph(llm).invoke({"record": record, "llm_notes": None, "llm_used": False})
    checks = state["checks"]
    return AuditReport(
        status=revenue_math.overall_status(checks),  # type: ignore[arg-type]
        checks=checks,
        terminology=state.get("terminology", []),
        llm_notes=state.get("llm_notes"),
        llm_used=bool(state.get("llm_used")),
    )
