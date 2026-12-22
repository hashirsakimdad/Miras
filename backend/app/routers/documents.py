"""REST endpoints (frozen contract in AGENTS.md): upload, restore, rows, audit, signoff, export, audit-log."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response

from backend.app.agents.legal_auditor import audit_record
from backend.app.agents.revenue_math import parse_share
from backend.app.config import Settings, get_settings
from backend.app.schemas.document import (
    FIELD_KEYS,
    ILLEGIBLE,
    KHASRA_FIELD_KEYS,
    AuditLogEntry,
    Document,
    JamabandiRecord,
    JamabandiRow,
    KhasraLine,
    LockedTile,
    RowsUpdate,
    SignOff,
    SignOffRequest,
    utcnow,
)
from backend.app.services import export_service
from backend.app.services.inference import TILE_SIZE, render_overlay
from backend.app.services.storage_service import IMAGE_KINDS, Storage, sha256_hex

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/tiff", "image/webp"}
SYSTEM_ACTOR = "system"


def get_storage(request: Request) -> Storage:
    return request.app.state.storage


StorageDep = Annotated[Storage, Depends(get_storage)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


async def _load(storage: Storage, doc_id: str) -> Document:
    doc = await asyncio.to_thread(storage.get_document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


async def _save(storage: Storage, doc: Document) -> Document:
    doc.updated_at = utcnow()
    await asyncio.to_thread(storage.save_document, doc)
    return doc


def _decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=415, detail="Could not decode the image")
    return image


@router.post("/upload", response_model=Document)
async def upload(storage: StorageDep, settings: SettingsDep, file: Annotated[UploadFile, File()]) -> Document:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type {file.content_type}")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File larger than {settings.max_upload_mb} MB")
    image = _decode_image(data)
    doc = Document(id=uuid.uuid4().hex, filename=file.filename or "page", width=image.shape[1], height=image.shape[0])
    await asyncio.to_thread(storage.save_blob, doc.id, "original", data)
    await asyncio.to_thread(storage.save_blob, doc.id, "raw.png", export_service.png_bytes(image))
    await _save(storage, doc)
    await asyncio.to_thread(
        storage.append_audit,
        doc.id,
        "upload",
        SYSTEM_ACTOR,
        {"filename": doc.filename, "original_sha256": sha256_hex(data), "bytes": len(data)},
    )
    return doc


@router.get("", response_model=list[Document])
async def list_documents(storage: StorageDep) -> list[Document]:
    return await asyncio.to_thread(storage.list_documents)


@router.get("/{doc_id}", response_model=Document)
async def get_document(doc_id: str, storage: StorageDep) -> Document:
    return await _load(storage, doc_id)


@router.post("/{doc_id}/restore", response_model=Document)
async def restore(doc_id: str, request: Request, storage: StorageDep) -> Document:
    async with _doc_lock(doc_id):
        doc = await _load(storage, doc_id)
        if doc.status == "signed_off":
            raise HTTPException(status_code=409, detail="Document is signed off and cannot be re-processed")
        raw = await asyncio.to_thread(storage.load_blob, doc_id, "raw.png")
        if raw is None:
            raise HTTPException(status_code=409, detail="Original image missing")

        service = request.app.state.restoration
        extractor = request.app.state.extractor
        art = await asyncio.to_thread(service.process, _decode_image(raw))
        record = await asyncio.to_thread(extractor.extract, art.restored, art.mask, art.unrestored)

        images = {
            "dewarped": art.dewarped,
            "binary": art.binary,
            "mask": (art.mask * 255).astype(np.uint8),
            "reconstructed": (art.reconstructed * 255).astype(np.uint8),
            "restored": art.restored,
            "overlay": render_overlay(art),
        }
        hashes = {}
        for kind, array in images.items():
            png = export_service.png_bytes(array)
            hashes[kind] = sha256_hex(png)
            await asyncio.to_thread(storage.save_blob, doc_id, f"{kind}.png", png)

        doc.status = "restored"
        doc.height, doc.width = art.restored.shape[:2]
        doc.model_used = art.model_used
        doc.mask_ratio = round(art.mask_ratio, 6)
        doc.locked_tiles = [LockedTile(y=y, x=x, size=TILE_SIZE) for y, x in art.locked_tiles]
        doc.record, doc.audit, doc.signoff = record, None, None
        await _save(storage, doc)
        flagged = sum(len(r.reconstructed_flags) for r in record.rows)
        illegible = sum(len(r.illegible_fields) for r in record.rows)
        await asyncio.to_thread(
            storage.append_audit,
            doc_id,
            "restore",
            SYSTEM_ACTOR,
            {
                "model_used": art.model_used,
                "mask_ratio": doc.mask_ratio,
                "locked_tiles": len(art.locked_tiles),
                "reconstructed_px": int(art.reconstructed.sum()),
                "rows": len(record.rows),
                "amber_fields": flagged,
                "illegible_fields": illegible,
                "image_sha256": hashes,
                "ocr_engine": extractor.engine.name,
            },
        )
        return doc


@router.get("/{doc_id}/images/{kind}")
async def get_image(doc_id: str, kind: str, storage: StorageDep) -> Response:
    if kind not in IMAGE_KINDS:
        raise HTTPException(status_code=404, detail=f"Unknown image kind; use one of {', '.join(IMAGE_KINDS)}")
    await _load(storage, doc_id)
    data = await asyncio.to_thread(storage.load_blob, doc_id, f"{kind}.png")
    if data is None:
        raise HTTPException(status_code=404, detail="Image not available yet; run /restore first")
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "no-cache"})


def _merge_rows(server: list[JamabandiRow], incoming: list[JamabandiRow]) -> tuple[list[JamabandiRow], dict]:
    """Client owns values + verified_fields; the server keeps its own flags and cell boxes."""
    by_id = {r.row_id: r for r in server}
    merged: list[JamabandiRow] = []
    changes: dict[str, list[str]] = {}
    for row in incoming:
        old = by_id.get(row.row_id)
        values = row.model_dump(include={"khewat_no", "khatooni_no", "owner_details", "share_fraction", "land_area"})
        new = (old or JamabandiRow(row_id=row.row_id)).model_copy(
            deep=True,
            update={
                **{k: v for k, v in values.items() if k != "land_area"},
                "land_area": row.land_area,
                "verified_fields": sorted({f for f in row.verified_fields if f in FIELD_KEYS}),
            },
        )
        share = parse_share(new.share_fraction)
        new.share_value = float(share) if share is not None else None
        changed = [f for f in FIELD_KEYS if old is None or getattr(old, f) != getattr(new, f)]
        if changed:
            changes[row.row_id] = changed
        merged.append(new)
    removed = sorted(set(by_id) - {r.row_id for r in incoming})
    return merged, {"changed": changes, "removed_rows": removed}


def _merge_khasra_lines(server: list[KhasraLine], incoming: list[KhasraLine]) -> tuple[list[KhasraLine], dict]:
    """As ``_merge_rows``: the client owns values and verified_fields, the server its flags and cell boxes."""
    by_id = {ln.line_id: ln for ln in server}
    merged: list[KhasraLine] = []
    changes: dict[str, list[str]] = {}
    for ln in incoming:
        old = by_id.get(ln.line_id)
        new = (old or KhasraLine(line_id=ln.line_id)).model_copy(
            deep=True,
            update={
                "khewat_no": ln.khewat_no,
                "khasra_no": ln.khasra_no,
                "area": ln.area,
                "is_total": ln.is_total,
                "verified_fields": sorted({f for f in ln.verified_fields if f in KHASRA_FIELD_KEYS}),
            },
        )
        changed = [
            f
            for f in ("khewat_no", *KHASRA_FIELD_KEYS, "is_total")
            if old is None or getattr(old, f) != getattr(new, f)
        ]
        if changed:
            changes[ln.line_id] = changed
        merged.append(new)
    removed = sorted(set(by_id) - {ln.line_id for ln in incoming})
    return merged, {"changed_khasra_lines": changes, "removed_khasra_lines": removed}


@router.put("/{doc_id}/rows", response_model=Document)
async def update_rows(doc_id: str, body: RowsUpdate, storage: StorageDep) -> Document:
    async with _doc_lock(doc_id):
        doc = await _load(storage, doc_id)
        if doc.status == "signed_off":
            raise HTTPException(status_code=409, detail="Document is signed off; rows are read-only")
        if doc.status == "uploaded":
            raise HTTPException(status_code=409, detail="Run /restore before editing rows")
        if len({r.row_id for r in body.rows}) != len(body.rows):
            raise HTTPException(status_code=422, detail="Duplicate row_id")
        rows, diff = _merge_rows(doc.record.rows if doc.record else [], body.rows)
        lines = doc.record.khasra_lines if doc.record else []
        if body.khasra_lines is not None:
            if len({ln.line_id for ln in body.khasra_lines}) != len(body.khasra_lines):
                raise HTTPException(status_code=422, detail="Duplicate line_id")
            lines, line_diff = _merge_khasra_lines(lines, body.khasra_lines)
            diff = {**diff, **line_diff}
        doc.record = JamabandiRecord(rows=rows, khasra_total=body.khasra_total, khasra_lines=lines)
        doc.status, doc.audit = "restored", None
        await _save(storage, doc)
        await asyncio.to_thread(
            storage.append_audit,
            doc_id,
            "edit_rows",
            body.editor,
            {
                **diff,
                "verified": {r.row_id: r.verified_fields for r in rows},
                "verified_khasra_lines": {ln.line_id: ln.verified_fields for ln in lines},
                "khasra_total": body.khasra_total.model_dump() if body.khasra_total else None,
            },
        )
        return doc


LLM_PENDING_NOTE = "LLM advisory review is running; its notes appear here when it finishes."


@router.post("/{doc_id}/audit", response_model=Document)
async def run_audit(doc_id: str, request: Request, storage: StorageDep) -> Document:
    """The arithmetic audit, returned at once. The LLM's advisory review (minutes on a CPU) runs afterwards in the
    background and its notes are added to this audit when it finishes; it can never change the checks or status."""
    async with _doc_lock(doc_id):
        doc = await _load(storage, doc_id)
        if doc.record is None:
            raise HTTPException(status_code=409, detail="Run /restore before auditing")
        if doc.status == "signed_off":
            raise HTTPException(status_code=409, detail="Document is already signed off")
        report = await asyncio.to_thread(audit_record, doc.record, None)
        llm = request.app.state.llm
        if llm is not None:
            report.llm_notes = LLM_PENDING_NOTE
        doc.audit, doc.status = report, "audited"
        await _save(storage, doc)
        await asyncio.to_thread(
            storage.append_audit,
            doc_id,
            "audit",
            SYSTEM_ACTOR,
            {
                "status": report.status,
                "llm_used": False,
                "checks": [{"name": c.name, "status": c.status, "khewat_no": c.khewat_no} for c in report.checks],
            },
        )
        if llm is not None:
            task = asyncio.create_task(_llm_review(storage, doc_id, doc.record, report.audited_at, llm))
            _BACKGROUND.add(task)  # keep a reference until it finishes, or the event loop may drop it
            task.add_done_callback(_BACKGROUND.discard)
        return doc


_BACKGROUND: set[asyncio.Task[None]] = set()
_DOC_LOCKS: dict[str, asyncio.Lock] = {}


def _doc_lock(doc_id: str) -> asyncio.Lock:
    """One writer per document at a time: the background LLM review must not save over a sign-off or an edit
    made while it was reading the document."""
    return _DOC_LOCKS.setdefault(doc_id, asyncio.Lock())


async def _llm_review(storage: Storage, doc_id: str, record: JamabandiRecord, audited_at, llm) -> None:  # noqa: ANN001
    """Run the LLM review and attach its notes to the audit it was started for, if that audit still stands
    (rows edited, re-audited or signed off in the meantime: the review is about an old page and is dropped)."""

    def still_wanted() -> bool:  # runs in the worker thread before each LLM call
        doc = storage.get_document(doc_id)
        if doc is None or doc.status != "audited" or doc.audit is None:
            return False
        return doc.audit.audited_at == audited_at

    try:
        full = await asyncio.to_thread(audit_record, record, llm, still_wanted)
    except Exception:
        log.exception("Background LLM review failed for %s", doc_id)
        full = None
    async with _doc_lock(doc_id):
        doc = await asyncio.to_thread(storage.get_document, doc_id)
        if doc is None or doc.status != "audited" or doc.audit is None or doc.audit.audited_at != audited_at:
            return
        if full is None:
            doc.audit.llm_notes, doc.audit.llm_used = "LLM review unavailable (error).", False
        else:
            doc.audit.llm_notes, doc.audit.llm_used = full.llm_notes, full.llm_used
            doc.audit.terminology = full.terminology
        await _save(storage, doc)
        await asyncio.to_thread(
            storage.append_audit, doc_id, "llm_review", SYSTEM_ACTOR, {"llm_used": doc.audit.llm_used}
        )


def signoff_blockers(doc: Document) -> list[str]:
    problems: list[str] = []
    if doc.audit is None:
        problems.append("Run the audit first.")
    elif doc.audit.status != "pass":
        problems.append(f"Audit status is '{doc.audit.status}', it must be 'pass'.")
    for row in doc.record.rows if doc.record else []:
        if any(getattr(row, f) == ILLEGIBLE for f in FIELD_KEYS if f != "land_area"):
            problems.append(f"Row {row.row_id} still contains {ILLEGIBLE}.")
        unverified = sorted(
            set(row.reconstructed_flags + row.illegible_fields + row.low_confidence_fields) - set(row.verified_fields)
        )
        if unverified:
            problems.append(f"Row {row.row_id}: verify {', '.join(unverified)}.")
    for ln in doc.record.khasra_lines if doc.record else []:
        unverified = sorted(
            set(ln.reconstructed_flags + ln.illegible_fields + ln.low_confidence_fields) - set(ln.verified_fields)
        )
        if unverified:
            problems.append(f"Khasra line {ln.line_id}: verify {', '.join(unverified)}.")
    return problems


@router.post("/{doc_id}/signoff", response_model=Document)
async def signoff(doc_id: str, body: SignOffRequest, storage: StorageDep) -> Document:
    async with _doc_lock(doc_id):
        doc = await _load(storage, doc_id)
        if doc.status == "signed_off":
            raise HTTPException(status_code=409, detail="Document is already signed off")
        problems = signoff_blockers(doc)
        if problems:
            raise HTTPException(status_code=409, detail=" ".join(problems))
        hashes = await _image_hashes(storage, doc_id)
        signed_at = utcnow()
        digest = export_service.signoff_digest(doc, hashes, body.clerk_name, signed_at.isoformat())
        doc.signoff = SignOff(clerk_name=body.clerk_name, signed_at=signed_at, sha256=digest)
        doc.status = "signed_off"
        await _save(storage, doc)
        await asyncio.to_thread(
            storage.append_audit, doc_id, "signoff", body.clerk_name, {"sha256": digest, "image_sha256": hashes}
        )
        return doc


async def _image_hashes(storage: Storage, doc_id: str) -> dict[str, str]:
    hashes = {}
    for kind in ("raw", "mask", "reconstructed", "restored"):
        data = await asyncio.to_thread(storage.load_blob, doc_id, f"{kind}.png")
        if data is not None:
            hashes[kind] = sha256_hex(data)
    return hashes


@router.get("/{doc_id}/export")
async def export(doc_id: str, storage: StorageDep, format: Literal["json", "pdf"] = Query("json")) -> Response:
    doc = await _load(storage, doc_id)
    if doc.record is None:
        raise HTTPException(status_code=409, detail="Run /restore before exporting")
    hashes = await _image_hashes(storage, doc_id)
    log = [e.model_dump(mode="json") for e in await asyncio.to_thread(storage.get_audit_log, doc_id)]
    body, digest = export_service.export_json(doc, hashes, log)
    stem = f"miras_{doc_id}"
    if format == "json":
        return Response(
            body,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{stem}.json"',
                "X-Content-SHA256": digest,
                "Access-Control-Expose-Headers": "X-Content-SHA256",
            },
        )
    overlay = await asyncio.to_thread(storage.load_blob, doc_id, "overlay.png")
    pdf = await asyncio.to_thread(export_service.export_pdf, doc, overlay, digest)
    return Response(
        pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{stem}.pdf"',
            "X-Content-SHA256": digest,
            "Access-Control-Expose-Headers": "X-Content-SHA256",
        },
    )


@router.get("/{doc_id}/audit-log", response_model=list[AuditLogEntry])
async def audit_log(doc_id: str, storage: StorageDep) -> list[AuditLogEntry]:
    await _load(storage, doc_id)
    return await asyncio.to_thread(storage.get_audit_log, doc_id)
