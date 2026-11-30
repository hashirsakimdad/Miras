"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import AuditTable from "@/components/AuditTable";
import ComparisonSlider from "@/components/ComparisonSlider";
import ExportModal from "@/components/ExportModal";
import { ApiError, type CellBox, type Document, getDocument } from "@/lib/api";

export default function AuditPage() {
  const params = useParams<{ id: string }>();
  const id = params.id;
  const [doc, setDoc] = useState<Document | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hover, setHover] = useState<CellBox | null>(null);
  const [exportOpen, setExportOpen] = useState(false);

  const load = useCallback(async () => {
    try {
      setDoc(await getDocument(id));
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.detail || e.message : "Failed to load document");
    }
  }, [id]);

  useEffect(() => {
    void load();
  }, [load]);

  if (error) {
    return (
      <div className="space-y-3">
        <Link href="/" className="text-sm text-[var(--accent)]">
          ← Queue
        </Link>
        <p className="text-[var(--danger)]">{error}</p>
      </div>
    );
  }

  if (!doc) {
    return <p className="text-[var(--muted)]">Loading…</p>;
  }

  if (doc.status === "uploaded") {
    return (
      <div className="space-y-3">
        <Link href="/" className="text-sm text-[var(--accent)]">
          ← Queue
        </Link>
        <p>This document has not been restored yet. Run Restore from the queue first.</p>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <Link href="/" className="text-sm text-[var(--accent)]">
            ← Queue
          </Link>
          <h2 className="mt-1 text-xl font-semibold">{doc.filename}</h2>
          <p className="text-sm text-[var(--muted)]">
            {doc.status} · mask {(doc.mask_ratio * 100).toFixed(1)}% · {doc.locked_tiles.length}{" "}
            locked tile{doc.locked_tiles.length === 1 ? "" : "s"}
            {doc.model_used ? " · model used" : " · no weights (manual entry)"}
          </p>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <ComparisonSlider
          docId={doc.id}
          highlight={hover}
          pageWidth={doc.width || 1}
          pageHeight={doc.height || 1}
        />
        <AuditTable
          key={`${doc.id}-${doc.updated_at}`}
          doc={doc}
          onUpdated={setDoc}
          onHoverCell={setHover}
          onExport={() => setExportOpen(true)}
        />
      </div>

      <ExportModal docId={doc.id} open={exportOpen} onClose={() => setExportOpen(false)} />
    </div>
  );
}
