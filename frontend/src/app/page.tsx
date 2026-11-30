"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  type Document,
  type HealthResponse,
  getHealth,
  listDocuments,
  restoreDocument,
  uploadDocument,
} from "@/lib/api";

function statusTone(status: Document["status"]): string {
  switch (status) {
    case "uploaded":
      return "bg-slate-100 text-slate-700";
    case "restored":
      return "bg-teal-50 text-teal-800";
    case "audited":
      return "bg-amber-50 text-amber-900";
    case "signed_off":
      return "bg-emerald-50 text-emerald-800";
  }
}

export default function HomePage() {
  const [docs, setDocs] = useState<Document[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [list, h] = await Promise.all([listDocuments(), getHealth().catch(() => null)]);
      setDocs(list);
      setHealth(h);
      setError(null);
    } catch (e) {
      setError(
        e instanceof ApiError
          ? e.detail || e.message
          : "Cannot reach the API. Start uvicorn on :8000.",
      );
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function onFiles(files: FileList | null) {
    if (!files?.length) return;
    setUploading(true);
    setError(null);
    try {
      for (const file of Array.from(files)) {
        await uploadDocument(file);
      }
      await refresh();
    } catch (e) {
      setError(e instanceof ApiError ? e.detail || e.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function restore(id: string) {
    setBusyId(id);
    setError(null);
    try {
      await restoreDocument(id);
      await refresh();
    } catch (e) {
      setError(e instanceof ApiError ? e.detail || e.message : "Restore failed");
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div className="space-y-6">
      <section className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold">Document queue</h2>
          <p className="text-sm text-[var(--muted)]">
            Upload a register photo, restore strokes, then open the amber audit desk.
          </p>
        </div>
        {health ? (
          <p className="rounded-md bg-white px-3 py-2 text-xs text-[var(--muted)] ring-1 ring-[var(--line)]">
            API {health.status} · model {health.model_loaded ? "loaded" : "off"} · OCR{" "}
            {health.ocr_engine} · {health.storage}
          </p>
        ) : null}
      </section>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          void onFiles(e.dataTransfer.files);
        }}
        className={`rounded-lg border-2 border-dashed bg-white/80 px-6 py-10 text-center transition ${
          dragOver ? "border-[var(--accent)] bg-teal-50/40" : "border-[var(--line)]"
        }`}
      >
        <p className="mb-3 text-sm text-[var(--muted)]">
          Drag & drop JPG/PNG pages here, or choose files
        </p>
        <label className="inline-flex cursor-pointer rounded-md bg-[var(--accent)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--accent-hover)]">
          {uploading ? "Uploading…" : "Select files"}
          <input
            type="file"
            accept="image/jpeg,image/png,image/tiff,.jpg,.jpeg,.png,.tif,.tiff"
            multiple
            className="hidden"
            disabled={uploading}
            onChange={(e) => void onFiles(e.target.files)}
          />
        </label>
      </div>

      {error ? (
        <p className="rounded-md bg-[var(--danger-bg)] px-3 py-2 text-sm text-[var(--danger)]">
          {error}
        </p>
      ) : null}

      <div className="overflow-hidden rounded-lg bg-white ring-1 ring-[var(--line)]">
        <table className="min-w-full text-left text-sm">
          <thead className="border-b border-[var(--line)] bg-[var(--paper)] text-[var(--muted)]">
            <tr>
              <th className="px-3 py-2 font-medium">File</th>
              <th className="px-3 py-2 font-medium">Status</th>
              <th className="px-3 py-2 font-medium">Uploaded</th>
              <th className="px-3 py-2 font-medium">Mask</th>
              <th className="px-3 py-2 font-medium">Locked tiles</th>
              <th className="px-3 py-2 font-medium">Actions</th>
            </tr>
          </thead>
          <tbody>
            {docs.length === 0 ? (
              <tr>
                <td colSpan={6} className="px-3 py-8 text-center text-[var(--muted)]">
                  No documents yet.
                </td>
              </tr>
            ) : (
              docs.map((d) => (
                <tr key={d.id} className="border-b border-[var(--line)] last:border-0">
                  <td className="px-3 py-3 font-medium">{d.filename}</td>
                  <td className="px-3 py-3">
                    <span className={`rounded px-2 py-0.5 text-xs font-medium ${statusTone(d.status)}`}>
                      {d.status}
                    </span>
                  </td>
                  <td className="px-3 py-3 text-[var(--muted)]">
                    {new Date(d.created_at).toLocaleString()}
                  </td>
                  <td className="px-3 py-3">{(d.mask_ratio * 100).toFixed(1)}%</td>
                  <td className="px-3 py-3">{d.locked_tiles.length}</td>
                  <td className="px-3 py-3">
                    <div className="flex flex-wrap gap-2">
                      {d.status === "uploaded" ? (
                        <button
                          type="button"
                          disabled={busyId === d.id}
                          onClick={() => void restore(d.id)}
                          className="rounded bg-[var(--accent)] px-2.5 py-1 text-xs font-medium text-white disabled:opacity-50"
                        >
                          {busyId === d.id ? "Restoring…" : "Restore"}
                        </button>
                      ) : (
                        <Link
                          href={`/audit/${d.id}`}
                          className="rounded bg-[var(--ink)] px-2.5 py-1 text-xs font-medium text-white"
                        >
                          Open audit
                        </Link>
                      )}
                      {d.status === "uploaded" ? null : (
                        <button
                          type="button"
                          disabled={busyId === d.id}
                          onClick={() => void restore(d.id)}
                          className="rounded bg-white px-2.5 py-1 text-xs font-medium ring-1 ring-[var(--line)] disabled:opacity-50"
                        >
                          Re-run
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
