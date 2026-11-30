"use client";

import { useState } from "react";
import { ApiError, exportDocument } from "@/lib/api";

type Props = {
  docId: string;
  open: boolean;
  onClose: () => void;
};

export default function ExportModal({ docId, open, onClose }: Props) {
  const [busy, setBusy] = useState<"json" | "pdf" | null>(null);
  const [sha, setSha] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  async function download(format: "json" | "pdf") {
    setBusy(format);
    setError(null);
    try {
      const { blob, sha256, filename } = await exportDocument(docId, format);
      setSha(sha256);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof ApiError ? e.detail || e.message : "Export failed");
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
      <div className="w-full max-w-md rounded-lg bg-white p-5 shadow-xl ring-1 ring-[var(--line)]">
        <div className="mb-4 flex items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold">Export archive</h2>
            <p className="text-sm text-[var(--muted)]">
              SHA-256 is returned in the response header and embedded in the file.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded px-2 py-1 text-sm text-[var(--muted)] hover:bg-[var(--paper)]"
          >
            Close
          </button>
        </div>

        <div className="flex gap-2">
          <button
            type="button"
            disabled={busy !== null}
            onClick={() => download("json")}
            className="flex-1 rounded-md bg-[var(--ink)] px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
          >
            {busy === "json" ? "Downloading…" : "Download JSON"}
          </button>
          <button
            type="button"
            disabled={busy !== null}
            onClick={() => download("pdf")}
            className="flex-1 rounded-md bg-[var(--accent)] px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
          >
            {busy === "pdf" ? "Downloading…" : "Download PDF"}
          </button>
        </div>

        {sha ? (
          <p className="mt-4 break-all rounded bg-[var(--paper)] p-3 font-mono text-xs">
            SHA-256: {sha}
          </p>
        ) : null}
        {error ? <p className="mt-3 text-sm text-[var(--danger)]">{error}</p> : null}
      </div>
    </div>
  );
}
