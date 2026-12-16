"""Pydantic v2 models for Jamabandi rows, audit reports and documents (frozen API contract, see AGENTS.md)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ILLEGIBLE = "[ILLEGIBLE — MANUAL ENTRY REQUIRED]"
FIELD_KEYS: tuple[str, ...] = ("khewat_no", "khatooni_no", "owner_details", "share_fraction", "land_area")
KHASRA_FIELD_KEYS: tuple[str, ...] = ("khasra_no", "area")

DocumentStatus = Literal["uploaded", "restored", "audited", "signed_off"]
CheckStatus = Literal["pass", "fail", "incomplete"]


def utcnow() -> datetime:
    return datetime.now(UTC)


class LandArea(BaseModel):
    kanal: int = Field(0, ge=0)
    marla: int = Field(0, ge=0)
    sarsahi: float = Field(0.0, ge=0)


class CellBox(BaseModel):
    x: int
    y: int
    w: int
    h: int


class JamabandiRow(BaseModel):
    row_id: str
    khewat_no: str = ""
    khatooni_no: str = ""
    owner_details: str = ""
    share_fraction: str = ""
    share_value: float | None = None
    land_area: LandArea = Field(default_factory=LandArea)
    # Server-owned flags (the client cannot clear them, see routers/documents.py).
    reconstructed_flags: list[str] = Field(default_factory=list)
    illegible_fields: list[str] = Field(default_factory=list)
    low_confidence_fields: list[str] = Field(default_factory=list)
    cells: dict[str, CellBox] = Field(default_factory=dict)
    # Client-owned: fields the clerk has checked against the original page.
    verified_fields: list[str] = Field(default_factory=list)


class KhasraLine(BaseModel):
    """One line of the khasra and area columns: a field (khasra number) of a holding and its area.

    Khasra lines are written beside a holding's owners but not one per owner. The line under a short rule in the
    area columns is the holding's written total (``is_total``); its khasra cell is usually blank.
    """

    line_id: str
    khewat_no: str = ""  # the holding it is written in (carried from the khewat column)
    khasra_no: str = ""
    area: LandArea = Field(default_factory=LandArea)
    is_total: bool = False
    # Server-owned flags, as on JamabandiRow (keys: khasra_no, area).
    reconstructed_flags: list[str] = Field(default_factory=list)
    illegible_fields: list[str] = Field(default_factory=list)
    low_confidence_fields: list[str] = Field(default_factory=list)
    cells: dict[str, CellBox] = Field(default_factory=dict)
    # Client-owned.
    verified_fields: list[str] = Field(default_factory=list)


class JamabandiRecord(BaseModel):
    rows: list[JamabandiRow] = Field(default_factory=list)
    khasra_total: LandArea | None = None
    khasra_lines: list[KhasraLine] = Field(default_factory=list)


class AuditCheck(BaseModel):
    name: str
    status: CheckStatus
    message: str
    khewat_no: str | None = None
    row_ids: list[str] = Field(default_factory=list)


class TermNormalization(BaseModel):
    original: str
    normalized: str
    field: str
    row_id: str


class AuditReport(BaseModel):
    status: CheckStatus
    checks: list[AuditCheck]
    terminology: list[TermNormalization] = Field(default_factory=list)
    # Advisory notes found by code (an owner with no parentage, an owner listed twice). They do not change status.
    notes: list[str] = Field(default_factory=list)
    # LLM findings that survived checking against the page. Advisory only.
    llm_notes: str | None = None
    llm_used: bool = False
    audited_at: datetime = Field(default_factory=utcnow)


class LockedTile(BaseModel):
    y: int
    x: int
    size: int


class SignOff(BaseModel):
    clerk_name: str
    signed_at: datetime
    sha256: str


class Document(BaseModel):
    id: str
    filename: str
    status: DocumentStatus = "uploaded"
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    width: int = 0
    height: int = 0
    model_used: bool = False
    mask_ratio: float = 0.0
    locked_tiles: list[LockedTile] = Field(default_factory=list)
    record: JamabandiRecord | None = None
    audit: AuditReport | None = None
    signoff: SignOff | None = None


class RowsUpdate(BaseModel):
    rows: list[JamabandiRow]
    khasra_total: LandArea | None = None
    # None keeps the khasra lines already stored (a client that does not show them leaves them as read).
    khasra_lines: list[KhasraLine] | None = None
    editor: str = Field(min_length=1)


class SignOffRequest(BaseModel):
    clerk_name: str = Field(min_length=1)


class AuditLogEntry(BaseModel):
    seq: int
    action: str
    actor: str
    at: datetime
    details: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    hash: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    ocr_engine: str
    llm_enabled: bool
    storage: str
