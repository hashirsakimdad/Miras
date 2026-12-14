"""Persistence for documents, page images and the SHA-256 hash-chained clerk audit log.

``LocalStorage`` (default) keeps everything under ``data/store/<id>/``. ``SupabaseStorage`` is used when
``SUPABASE_URL`` and ``SUPABASE_SERVICE_ROLE_KEY`` are set (tables: ``backend/supabase_schema.sql``).

Audit log entries are chained: ``hash = sha256(prev_hash + canonical_json(entry_without_hash))`` starting from
64 zeros, so any edited or deleted entry breaks ``verify_chain``.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Protocol

from backend.app.schemas.document import AuditLogEntry, Document, utcnow

GENESIS_HASH = "0" * 64
IMAGE_KINDS = ("raw", "dewarped", "binary", "mask", "reconstructed", "restored", "overlay")


def canonical_json(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_entry(seq: int, action: str, actor: str, details: dict[str, Any], prev_hash: str) -> AuditLogEntry:
    body = {
        "seq": seq,
        "action": action,
        "actor": actor,
        "at": utcnow().isoformat(),
        "details": details,
        "prev_hash": prev_hash,
    }
    return AuditLogEntry(**body, hash=sha256_hex(prev_hash.encode() + canonical_json(body)))


def verify_chain(entries: list[AuditLogEntry]) -> bool:
    prev = GENESIS_HASH
    for i, e in enumerate(entries):
        body = e.model_dump(mode="json", exclude={"hash"})
        body["at"] = e.at.isoformat()
        if e.seq != i or e.prev_hash != prev or e.hash != sha256_hex(prev.encode() + canonical_json(body)):
            return False
        prev = e.hash
    return True


class Storage(Protocol):
    name: str

    def save_document(self, doc: Document) -> None: ...
    def get_document(self, doc_id: str) -> Document | None: ...
    def list_documents(self) -> list[Document]: ...
    def save_blob(self, doc_id: str, name: str, data: bytes) -> None: ...
    def load_blob(self, doc_id: str, name: str) -> bytes | None: ...
    def append_audit(self, doc_id: str, action: str, actor: str, details: dict[str, Any]) -> AuditLogEntry: ...
    def get_audit_log(self, doc_id: str) -> list[AuditLogEntry]: ...


class LocalStorage:
    name = "local"

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _dir(self, doc_id: str) -> Path:
        if not doc_id.isalnum():
            raise ValueError("invalid document id")
        return self.root / doc_id

    def save_document(self, doc: Document) -> None:
        d = self._dir(doc.id)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "document.json.tmp"
        tmp.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
        # On Windows the rename fails while another request is reading document.json (the UI polls it every
        # second during a restore), so retry briefly instead of losing the whole restore to a 500.
        for attempt in range(20):
            try:
                tmp.replace(d / "document.json")
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def get_document(self, doc_id: str) -> Document | None:
        try:
            path = self._dir(doc_id) / "document.json"
        except ValueError:
            return None
        return Document.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None

    def list_documents(self) -> list[Document]:
        docs = [Document.model_validate_json(p.read_text(encoding="utf-8")) for p in self.root.glob("*/document.json")]
        return sorted(docs, key=lambda d: d.created_at, reverse=True)

    def save_blob(self, doc_id: str, name: str, data: bytes) -> None:
        d = self._dir(doc_id) / "blobs"
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(data)

    def load_blob(self, doc_id: str, name: str) -> bytes | None:
        path = self._dir(doc_id) / "blobs" / name
        return path.read_bytes() if path.exists() else None

    def append_audit(self, doc_id: str, action: str, actor: str, details: dict[str, Any]) -> AuditLogEntry:
        with self._lock:
            log = self.get_audit_log(doc_id)
            entry = make_entry(len(log), action, actor, details, log[-1].hash if log else GENESIS_HASH)
            path = self._dir(doc_id) / "audit_log.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(entry.model_dump_json() + "\n")
            return entry

    def get_audit_log(self, doc_id: str) -> list[AuditLogEntry]:
        path = self._dir(doc_id) / "audit_log.jsonl"
        if not path.exists():
            return []
        return [
            AuditLogEntry.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        ]


class SupabaseStorage:
    """Supabase Postgres (``documents``, ``audit_log``) + a Storage bucket for blobs."""

    name = "supabase"

    def __init__(self, url: str, key: str, bucket: str = "miras-documents", table: str = "documents") -> None:
        from supabase import create_client

        self._client = create_client(url, key)
        self._bucket = bucket
        self._table = table
        self._lock = threading.Lock()

    def save_document(self, doc: Document) -> None:
        row = {
            "id": doc.id,
            "data": doc.model_dump(mode="json"),
            "created_at": doc.created_at.isoformat(),
            "updated_at": doc.updated_at.isoformat(),
        }
        self._client.table(self._table).upsert(row).execute()

    def get_document(self, doc_id: str) -> Document | None:
        res = self._client.table(self._table).select("data").eq("id", doc_id).limit(1).execute()
        return Document.model_validate(res.data[0]["data"]) if res.data else None

    def list_documents(self) -> list[Document]:
        res = self._client.table(self._table).select("data").order("created_at", desc=True).execute()
        return [Document.model_validate(r["data"]) for r in res.data]

    def save_blob(self, doc_id: str, name: str, data: bytes) -> None:
        self._client.storage.from_(self._bucket).upload(
            f"{doc_id}/{name}", data, {"content-type": "application/octet-stream", "upsert": "true"}
        )

    def load_blob(self, doc_id: str, name: str) -> bytes | None:
        try:
            return self._client.storage.from_(self._bucket).download(f"{doc_id}/{name}")
        except Exception:
            return None

    def append_audit(self, doc_id: str, action: str, actor: str, details: dict[str, Any]) -> AuditLogEntry:
        with self._lock:
            log = self.get_audit_log(doc_id)
            entry = make_entry(len(log), action, actor, details, log[-1].hash if log else GENESIS_HASH)
            self._client.table("audit_log").insert(
                {"document_id": doc_id, "seq": entry.seq, "entry": entry.model_dump(mode="json"), "hash": entry.hash}
            ).execute()
            return entry

    def get_audit_log(self, doc_id: str) -> list[AuditLogEntry]:
        res = self._client.table("audit_log").select("entry").eq("document_id", doc_id).order("seq").execute()
        return [AuditLogEntry.model_validate(r["entry"]) for r in res.data]
