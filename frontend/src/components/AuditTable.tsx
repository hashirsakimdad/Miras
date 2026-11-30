"use client";

import { useMemo, useState } from "react";
import {
  ApiError,
  ILLEGIBLE,
  type AuditReport,
  type CellBox,
  type Document,
  type JamabandiRow,
  type LandArea,
  runAudit,
  signOff,
  updateRows,
} from "@/lib/api";

type Props = {
  doc: Document;
  onUpdated: (doc: Document) => void;
  onHoverCell: (box: CellBox | null) => void;
  onExport: () => void;
};

function formatArea(a: LandArea): string {
  return `${a.kanal}K ${a.marla}M ${a.sarsahi}S`;
}

function parseArea(text: string): LandArea {
  const m = /(\d+)\s*K\s*(\d+)\s*M\s*([\d.]+)\s*S/i.exec(text.trim());
  if (!m) return { kanal: 0, marla: 0, sarsahi: 0 };
  return { kanal: Number(m[1]), marla: Number(m[2]), sarsahi: Number(m[3]) };
}

function cellClass(row: JamabandiRow, field: string): string {
  const value = field === "land_area" ? formatArea(row.land_area) : String((row as never)[field] ?? "");
  if (row.illegible_fields.includes(field) || value === ILLEGIBLE) return "cell-illegible";
  if (row.reconstructed_flags.includes(field) && !row.verified_fields.includes(field)) {
    return "cell-amber";
  }
  if (row.low_confidence_fields.includes(field)) return "cell-low";
  return "";
}

export default function AuditTable({ doc, onUpdated, onHoverCell, onExport }: Props) {
  const [rows, setRows] = useState<JamabandiRow[]>(() =>
    structuredClone(doc.record?.rows ?? []),
  );
  const [khasra, setKhasra] = useState<LandArea | null>(doc.record?.khasra_total ?? null);
  const [editor, setEditor] = useState("clerk");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [audit, setAudit] = useState<AuditReport | null>(doc.audit);

  const frozen = doc.status === "signed_off";

  const flaggedCount = useMemo(
    () =>
      rows.reduce(
        (n, r) =>
          n +
          r.reconstructed_flags.filter((f) => !r.verified_fields.includes(f)).length,
        0,
      ),
    [rows],
  );

  function patchRow(rowId: string, field: string, value: string) {
    setRows((prev) =>
      prev.map((r) => {
        if (r.row_id !== rowId) return r;
        if (field === "land_area") return { ...r, land_area: parseArea(value) };
        return { ...r, [field]: value };
      }),
    );
  }

  function toggleVerified(rowId: string, field: string) {
    setRows((prev) =>
      prev.map((r) => {
        if (r.row_id !== rowId) return r;
        const has = r.verified_fields.includes(field);
        return {
          ...r,
          verified_fields: has
            ? r.verified_fields.filter((f) => f !== field)
            : [...r.verified_fields, field],
        };
      }),
    );
  }

  async function save() {
    setBusy("save");
    setError(null);
    try {
      const updated = await updateRows(doc.id, rows, khasra, editor || "clerk");
      onUpdated(updated);
      setRows(structuredClone(updated.record?.rows ?? []));
      setAudit(updated.audit);
    } catch (e) {
      setError(e instanceof ApiError ? e.detail || e.message : "Save failed");
    } finally {
      setBusy(null);
    }
  }

  async function auditDoc() {
    setBusy("audit");
    setError(null);
    try {
      const updated = await runAudit(doc.id);
      onUpdated(updated);
      setAudit(updated.audit);
    } catch (e) {
      setError(e instanceof ApiError ? e.detail || e.message : "Audit failed");
    } finally {
      setBusy(null);
    }
  }

  async function doSignOff() {
    setBusy("signoff");
    setError(null);
    try {
      const updated = await signOff(doc.id, editor || "clerk");
      onUpdated(updated);
      setAudit(updated.audit);
    } catch (e) {
      setError(e instanceof ApiError ? e.detail || e.message : "Sign-off blocked");
    } finally {
      setBusy(null);
    }
  }

  const fields: { key: string; label: string }[] = [
    { key: "khewat_no", label: "Khewat" },
    { key: "khatooni_no", label: "Khatooni" },
    { key: "owner_details", label: "Owner / parentage" },
    { key: "share_fraction", label: "Share" },
    { key: "land_area", label: "Area (K M S)" },
  ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <label className="text-sm">
          <span className="mb-1 block text-[var(--muted)]">Clerk name</span>
          <input
            value={editor}
            disabled={frozen}
            onChange={(e) => setEditor(e.target.value)}
            className="rounded border border-[var(--line)] bg-white px-2 py-1.5"
          />
        </label>
        <p className="pb-2 text-sm text-[var(--muted)]">
          {flaggedCount} amber field{flaggedCount === 1 ? "" : "s"} still unverified
        </p>
        <div className="ml-auto flex flex-wrap gap-2">
          <button
            type="button"
            disabled={frozen || busy !== null}
            onClick={save}
            className="rounded-md bg-[var(--ink)] px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
          >
            {busy === "save" ? "Saving…" : "Save"}
          </button>
          <button
            type="button"
            disabled={frozen || busy !== null}
            onClick={auditDoc}
            className="rounded-md bg-[var(--accent)] px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
          >
            {busy === "audit" ? "Auditing…" : "Run audit"}
          </button>
          <button
            type="button"
            disabled={frozen || busy !== null}
            onClick={doSignOff}
            className="rounded-md bg-[#8a4b12] px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
          >
            {busy === "signoff" ? "Signing…" : "Sign off"}
          </button>
          <button
            type="button"
            onClick={onExport}
            className="rounded-md bg-white px-3 py-2 text-sm font-medium ring-1 ring-[var(--line)]"
          >
            Export
          </button>
        </div>
      </div>

      {error ? (
        <p className="rounded-md bg-[var(--danger-bg)] px-3 py-2 text-sm text-[var(--danger)]">
          {error}
        </p>
      ) : null}

      {audit ? (
        <div className="rounded-md bg-white p-3 ring-1 ring-[var(--line)]">
          <p className="mb-2 text-sm font-semibold">
            Audit:{" "}
            <span
              className={
                audit.status === "pass"
                  ? "text-[var(--accent)]"
                  : audit.status === "fail"
                    ? "text-[var(--danger)]"
                    : "text-[var(--amber-solid)]"
              }
            >
              {audit.status}
            </span>
          </p>
          <ul className="space-y-1 text-sm">
            {audit.checks.map((c, i) => (
              <li key={`${c.name}-${i}`} className="flex gap-2">
                <span className="w-20 shrink-0 font-mono text-xs uppercase">{c.status}</span>
                <span>
                  <strong>{c.name}</strong> — {c.message}
                </span>
              </li>
            ))}
          </ul>
          {audit.llm_notes ? (
            <p className="mt-2 text-sm text-[var(--muted)]">LLM notes: {audit.llm_notes}</p>
          ) : null}
        </div>
      ) : null}

      <div className="overflow-x-auto rounded-md bg-white ring-1 ring-[var(--line)]">
        <table className="min-w-full border-collapse text-sm" dir="rtl">
          <thead>
            <tr className="border-b border-[var(--line)] bg-[var(--paper)] text-right">
              <th className="px-2 py-2 font-medium">#</th>
              {fields.map((f) => (
                <th key={f.key} className="px-2 py-2 font-medium">
                  {f.label}
                </th>
              ))}
              <th className="px-2 py-2 font-medium">Verified</th>
            </tr>
          </thead>
          <tbody className="font-urdu">
            {rows.map((row, idx) => (
              <tr key={row.row_id} className="border-b border-[var(--line)] align-top">
                <td className="px-2 py-2 font-sans text-[var(--muted)]">{idx + 1}</td>
                {fields.map((f) => {
                  const value =
                    f.key === "land_area"
                      ? formatArea(row.land_area)
                      : String((row as never)[f.key] ?? "");
                  const flagged = row.reconstructed_flags.includes(f.key);
                  return (
                    <td
                      key={f.key}
                      className={`px-1 py-1 ${cellClass(row, f.key)}`}
                      onMouseEnter={() => onHoverCell(row.cells[f.key] ?? null)}
                      onMouseLeave={() => onHoverCell(null)}
                    >
                      <input
                        dir="rtl"
                        disabled={frozen}
                        value={value}
                        onChange={(e) => patchRow(row.row_id, f.key, e.target.value)}
                        className="w-full min-w-[7rem] bg-transparent px-1 py-1 outline-none"
                        title={flagged ? "AI-reconstructed — verify against page" : undefined}
                      />
                    </td>
                  );
                })}
                <td className="px-2 py-2 font-sans">
                  <div className="flex flex-col gap-1">
                    {row.reconstructed_flags.map((f) => (
                      <label key={f} className="flex items-center gap-1 text-xs">
                        <input
                          type="checkbox"
                          disabled={frozen}
                          checked={row.verified_fields.includes(f)}
                          onChange={() => toggleVerified(row.row_id, f)}
                        />
                        {f}
                      </label>
                    ))}
                    {row.reconstructed_flags.length === 0 ? (
                      <span className="text-xs text-[var(--muted)]">—</span>
                    ) : null}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {khasra ? (
        <label className="block text-sm">
          <span className="mb-1 block text-[var(--muted)]">Khasra total (K M S)</span>
          <input
            disabled={frozen}
            value={formatArea(khasra)}
            onChange={(e) => setKhasra(parseArea(e.target.value))}
            className="rounded border border-[var(--line)] bg-white px-2 py-1.5 font-urdu"
            dir="rtl"
          />
        </label>
      ) : null}

      {doc.signoff ? (
        <p className="rounded-md bg-[var(--paper)] px-3 py-2 text-sm">
          Signed by <strong>{doc.signoff.clerk_name}</strong> at {doc.signoff.signed_at} · SHA-256{" "}
          <span className="font-mono text-xs">{doc.signoff.sha256}</span>
        </p>
      ) : null}
    </div>
  );
}
