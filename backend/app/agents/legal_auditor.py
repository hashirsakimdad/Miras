"""Agentic legal & arithmetic auditor: a LangGraph state machine over one Jamabandi record.

Graph: ``arithmetic -> terminology -> llm_review`` (the last node only when an LLM client is configured).

* ``arithmetic`` runs the deterministic revenue math in ``revenue_math`` (authoritative).
* ``terminology`` finds non-canonical revenue terms with a fixed dictionary.
* ``llm_review`` (only when an LLM is configured) asks the project's fine-tuned Qwen 2.5 (``GGUFClient``, run
  in-process), or an OpenAI-compatible server / Groq as alternatives, at ``temperature=0.0`` for JSON notes and extra
  terminology suggestions. The LLM is advisory: it cannot change any check status or any field
  value, and every suggestion or finding it makes is dropped unless the quoted text really occurs in that row (no
  hallucinations). Repeated owners and missing parentage are decided in code (``owner_notes``), never by the LLM.
"""

from __future__ import annotations

import json
import logging
import re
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
How to read owner_details: "<owner name> ولد|بنت|زوجہ|بیوہ <father or husband> قوم <caste> سکنہ <village>".
Only the words before ولد/بنت/زوجہ/بیوہ name the owner. Brothers, sisters, or a widow and her children share the
same father's or husband's name: that is normal and never a finding.
Your job: (1) findings for a revenue clerk, only for something legally doubtful in one row, e.g. an owner with no
parentage at all, or a Wirasat entry without the deceased's name; (2) revenue terms that are misspelt and their
canonical form (Mauza, Khasra, Intiqal, Wirasat, Hissadari, or the Urdu موضع, خسرہ, انتقال, وراثت, حصہ داری).
Every finding must quote the exact words from that row's owner_details it is about. No finding: "findings": [].
Reply with JSON only:
{"findings": [{"row_id": string, "quote": string, "note": string}],
 "terminology": [{"row_id": string, "original": string, "normalized": string}]}"""

# Words that join an owner's name to the father's / husband's name in owner_details. OCR often drops the space
# before them ("احمدولد"), so they are matched inside words too.
_RELATION = re.compile(r"\s*(?:ولدیت|ولد|بنت|دختر|زوجہ|زوجه|بیوہ|بیوه)\s*")
_TAIL = re.compile(r"\s*(?:قوم|سکنہ|ساکن)\b.*$")
# LLM findings about repeated owners or missing parentage are dropped: owner_notes() decides those in code.
_REPEAT_WORDS = re.compile(r"repeat|duplicat|same|twice|again|unique|also (?:appears|listed)", re.IGNORECASE)
_NO_PARENT_WORDS = re.compile(
    r"(?:no|missing|without|lacks?|absent)\b.{0,30}(?:parent|father|husband|wald|walad|bint)"
    r"|(?:parent\w*|father'?s?(?: name)?|husband'?s?(?: name)?) (?:is |are )?"
    r"(?:missing|absent|not (?:given|mentioned|stated))",
    re.IGNORECASE,
)


def _owner_key(owner_details: str) -> tuple[str, str]:
    """(owner name, parentage) of an owner_details cell, spaces removed so OCR spacing does not matter."""
    text = _TAIL.sub("", owner_details)
    parts = _RELATION.split(text, maxsplit=1)
    name = parts[0]
    parent = parts[1] if len(parts) > 1 else ""
    return name.replace(" ", ""), parent.replace(" ", "")


def owner_notes(rows: list[JamabandiRow]) -> list[str]:
    """Advisory notes about owner_details that code can decide: no parentage, or the same owner listed twice."""
    notes: list[str] = []
    seen: set[tuple[str, tuple[str, str]]] = set()
    for row in rows:
        if not row.owner_details or "ILLEGIBLE" in row.owner_details:
            continue  # the clerk is already entering this cell by hand
        name, parent = _owner_key(row.owner_details)
        if name and not parent:
            notes.append(f"Row {row.row_id}: no father's or husband's name (ولد / بنت / زوجہ) in the owner entry.")
        key = (row.khewat_no, (name, parent))
        if name and parent and key in seen:
            notes.append(f"Row {row.row_id}: same owner and parentage as an earlier row of Khewat {row.khewat_no}.")
        seen.add(key)
    return notes


def _verified_findings(reply: dict[str, Any], rows: list[JamabandiRow]) -> tuple[list[str], int]:
    """Keep the LLM findings that can be checked against the page; return (notes, number dropped).

    A finding is dropped when its row is unknown, its quote is not in that row's owner_details, or it claims a
    repeated owner that the rows do not show. Free-text "notes" cannot be checked at all, so they are dropped too.
    """
    by_id = {r.row_id: r for r in rows}
    kept: list[str] = []
    dropped = 1 if reply.get("notes") else 0
    for item in reply.get("findings") or []:
        if not isinstance(item, dict):
            dropped += 1
            continue
        row = by_id.get(str(item.get("row_id", "")))
        quote, note = str(item.get("quote", "")).strip(), str(item.get("note", "")).strip()
        if row is None or not quote or not note or quote not in row.owner_details:
            dropped += 1
            continue
        if _REPEAT_WORDS.search(note) or _NO_PARENT_WORDS.search(note):
            # Repeated owners and missing parentage are decided by owner_notes() in code. The 3B model got both
            # wrong on a test page (it called a shared father's name a repeated owner), so its say is not used.
            dropped += 1
            continue
        kept.append(f"Row {row.row_id}: {note}")
    return kept, dropped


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
        return {
            "rows": record.rows,
            "checks": revenue_math.run_all_checks(record.rows, record.khasra_total, record.khasra_lines),
        }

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
        notes, dropped = _verified_findings(reply, state["rows"])
        if dropped:
            log.info("LLM review: dropped %d finding(s) that could not be checked against the page", dropped)
        return {
            "terminology": state["terminology"] + extra,
            "llm_notes": " ".join(notes)[:2000] if notes else None,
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
        notes=owner_notes(record.rows) + revenue_math.check_khasra_lines(record.khasra_lines)[1],
        llm_notes=state.get("llm_notes"),
        llm_used=bool(state.get("llm_used")),
    )
