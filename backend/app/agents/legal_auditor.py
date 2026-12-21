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
from collections.abc import Callable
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


class LowMemoryError(RuntimeError):
    """Not enough free RAM to load the GGUF model right now; callers fall back to the deterministic result."""


class GGUFClient:
    """The project's own fine-tuned model (``checkpoints/*.gguf``), run inside the API process with llama.cpp.

    Exported by ``ml_pipeline/llm_finetune/kaggle_finetune.ipynb``. Always ``temperature=0.0`` + JSON mode. llama.cpp
    is not thread-safe, so calls are serialized.

    The model is loaded on first use, not at startup, and only if enough RAM is free: on an 8 GB laptop with the
    browser open, loading it next to PyTorch crashed the API (segfault, 2026-12-21). If memory is short the call
    raises ``LowMemoryError`` and the caller keeps its deterministic result; a later call tries again.
    """

    def __init__(
        self,
        model_path: Path,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        min_free_mb: int | None = None,
        free_mb: Callable[[], float] | None = None,
    ) -> None:
        import llama_cpp  # noqa: F401  (fail at startup, not on first use, if the package is missing)

        self._path = model_path
        self._n_ctx = n_ctx
        self._n_threads = n_threads
        # model file + ~1 GB for the KV cache, llama.cpp buffers and headroom for the OS
        self._min_free_mb = min_free_mb if min_free_mb is not None else model_path.stat().st_size / 2**20 + 1024
        self._free_mb = free_mb or _free_memory_mb
        self._llm: Any = None
        self._lock = threading.Lock()
        self.model = model_path.name

    @property
    def loaded(self) -> bool:
        return self._llm is not None

    def _load(self) -> None:
        free = self._free_mb()
        if free < self._min_free_mb:
            raise LowMemoryError(f"{free:.0f} MB RAM free, {self._min_free_mb:.0f} MB needed to load {self.model}")
        from llama_cpp import Llama

        self._llm = Llama(model_path=str(self._path), n_ctx=self._n_ctx, n_threads=self._n_threads, verbose=False)
        log.info("Fine-tuned LLM loaded on first use: %s (%.0f MB RAM was free)", self.model, free)

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        with self._lock:
            if self._llm is None:
                self._load()
            out = self._llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=1024,  # 512 cut a batch's findings off mid-JSON; prompt + reply fit in n_ctx=4096
                response_format={"type": "json_object"},
            )
        return parse_json_reply(out["choices"][0]["message"]["content"] or "{}")


def _free_memory_mb() -> float:
    import psutil

    return psutil.virtual_memory().available / 2**20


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


REVIEW_BATCH_ROWS = 8  # rows per LLM review prompt: well inside a 4,096-token window with the system prompt


def _row_batches(rows: list[JamabandiRow], size: int = REVIEW_BATCH_ROWS) -> list[list[JamabandiRow]]:
    """Consecutive rows in groups of ``size``, never splitting one khewat across two groups when it fits in one."""
    batches: list[list[JamabandiRow]] = []
    current: list[JamabandiRow] = []
    for row in rows:
        same_khewat = bool(current) and current[-1].khewat_no == row.khewat_no
        if len(current) >= size and not same_khewat:
            batches.append(current)
            current = []
        elif len(current) >= 2 * size:  # one huge khewat: split it anyway
            batches.append(current)
            current = []
        current.append(row)
    if current:
        batches.append(current)
    return batches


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
        rows, checks = state["rows"], state["checks"]
        replies: list[dict[str, Any]] = []
        last_error = ""
        # A whole page in one prompt overflowed the 2,048-token window (2,585 tokens for 18 rows), so every
        # full-page review failed. Review a few rows at a time, each with only the checks that concern them.
        for batch in _row_batches(rows):
            ids = {r.row_id for r in batch}
            khewats = {r.khewat_no for r in batch}
            relevant = [
                c.model_dump()
                for c in checks
                if c.status != "pass" and (ids & set(c.row_ids) or c.khewat_no in khewats or not c.row_ids)
            ]
            user = json.dumps({"rows": _row_payload(batch), "arithmetic_checks": relevant}, ensure_ascii=False)
            try:
                replies.append(llm.complete_json(SYSTEM_PROMPT, user))
            except Exception as exc:  # low memory, bad JSON, timeout: the deterministic audit still stands
                log.warning("LLM review failed: %s", exc)
                last_error = type(exc).__name__
                if isinstance(exc, LowMemoryError | httpx.TransportError):
                    break  # the model is not available at all: do not retry it batch after batch
                # one malformed reply: review the remaining rows anyway
        if not replies:
            return {"llm_notes": f"LLM review unavailable ({last_error}).", "llm_used": False}

        by_id = {r.row_id: r for r in rows}
        known = {(t.row_id, t.original) for t in state["terminology"]}
        extra: list[TermNormalization] = []
        notes: list[str] = []
        dropped = 0
        for reply in replies:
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
                    TermNormalization(
                        original=original, normalized=normalized, field="owner_details", row_id=row.row_id
                    )
                )
                known.add((row.row_id, original))
            batch_notes, batch_dropped = _verified_findings(reply, rows)
            notes += batch_notes
            dropped += batch_dropped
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
