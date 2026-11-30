/** Miras-AI REST client — mirrors the frozen Backend → Frontend contract in AGENTS.md. */

export const API_BASE =
  (typeof process !== "undefined" && process.env.NEXT_PUBLIC_API_URL) ||
  "http://localhost:8000";

export const ILLEGIBLE = "[ILLEGIBLE — MANUAL ENTRY REQUIRED]";
export const FIELD_KEYS = [
  "khewat_no",
  "khatooni_no",
  "owner_details",
  "share_fraction",
  "land_area",
] as const;

export type FieldKey = (typeof FIELD_KEYS)[number];
export type DocumentStatus = "uploaded" | "restored" | "audited" | "signed_off";
export type CheckStatus = "pass" | "fail" | "incomplete";
export type ImageKind = "raw" | "dewarped" | "binary" | "mask" | "restored" | "overlay";

export interface LandArea {
  kanal: number;
  marla: number;
  sarsahi: number;
}

export interface CellBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface JamabandiRow {
  row_id: string;
  khewat_no: string;
  khatooni_no: string;
  owner_details: string;
  share_fraction: string;
  share_value: number | null;
  land_area: LandArea;
  reconstructed_flags: string[];
  illegible_fields: string[];
  low_confidence_fields: string[];
  cells: Record<string, CellBox>;
  verified_fields: string[];
}

export interface JamabandiRecord {
  rows: JamabandiRow[];
  khasra_total: LandArea | null;
}

export interface AuditCheck {
  name: string;
  status: CheckStatus;
  message: string;
  khewat_no: string | null;
  row_ids: string[];
}

export interface TermNormalization {
  original: string;
  normalized: string;
  field: string;
  row_id: string;
}

export interface AuditReport {
  status: CheckStatus;
  checks: AuditCheck[];
  terminology: TermNormalization[];
  llm_notes: string | null;
  llm_used: boolean;
  audited_at: string;
}

export interface LockedTile {
  y: number;
  x: number;
  size: number;
}

export interface SignOff {
  clerk_name: string;
  signed_at: string;
  sha256: string;
}

export interface Document {
  id: string;
  filename: string;
  status: DocumentStatus;
  created_at: string;
  updated_at: string;
  width: number;
  height: number;
  model_used: boolean;
  mask_ratio: number;
  locked_tiles: LockedTile[];
  record: JamabandiRecord | null;
  audit: AuditReport | null;
  signoff: SignOff | null;
}

export interface AuditLogEntry {
  seq: number;
  action: string;
  actor: string;
  at: string;
  details: Record<string, unknown>;
  prev_hash: string;
  hash: string;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  ocr_engine: string;
  llm_enabled: boolean;
  storage: string;
}

class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public detail?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function parseError(res: Response): Promise<never> {
  let detail: string | undefined;
  try {
    const body = await res.json();
    detail = typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail ?? body);
  } catch {
    detail = await res.text().catch(() => undefined);
  }
  throw new ApiError(detail || `HTTP ${res.status}`, res.status, detail);
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) await parseError(res);
  return res.json() as Promise<T>;
}

export function imageUrl(docId: string, kind: ImageKind): string {
  return `${API_BASE}/api/documents/${docId}/images/${kind}`;
}

export async function getHealth(): Promise<HealthResponse> {
  return json(await fetch(`${API_BASE}/health`, { cache: "no-store" }));
}

export async function listDocuments(): Promise<Document[]> {
  return json(await fetch(`${API_BASE}/api/documents`, { cache: "no-store" }));
}

export async function getDocument(id: string): Promise<Document> {
  return json(await fetch(`${API_BASE}/api/documents/${id}`, { cache: "no-store" }));
}

export async function uploadDocument(file: File): Promise<Document> {
  const form = new FormData();
  form.append("file", file);
  return json(
    await fetch(`${API_BASE}/api/documents/upload`, {
      method: "POST",
      body: form,
    }),
  );
}

export async function restoreDocument(id: string): Promise<Document> {
  return json(
    await fetch(`${API_BASE}/api/documents/${id}/restore`, { method: "POST" }),
  );
}

export async function updateRows(
  id: string,
  rows: JamabandiRow[],
  khasra_total: LandArea | null,
  editor: string,
): Promise<Document> {
  return json(
    await fetch(`${API_BASE}/api/documents/${id}/rows`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rows, khasra_total, editor }),
    }),
  );
}

export async function runAudit(id: string): Promise<Document> {
  return json(await fetch(`${API_BASE}/api/documents/${id}/audit`, { method: "POST" }));
}

export async function signOff(id: string, clerk_name: string): Promise<Document> {
  return json(
    await fetch(`${API_BASE}/api/documents/${id}/signoff`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clerk_name }),
    }),
  );
}

export async function exportDocument(
  id: string,
  format: "json" | "pdf",
): Promise<{ blob: Blob; sha256: string | null; filename: string }> {
  const res = await fetch(`${API_BASE}/api/documents/${id}/export?format=${format}`);
  if (!res.ok) await parseError(res);
  const sha256 = res.headers.get("X-Content-SHA256");
  const disposition = res.headers.get("Content-Disposition") || "";
  const match = /filename="?([^";]+)"?/i.exec(disposition);
  const filename = match?.[1] || `miras-${id}.${format}`;
  return { blob: await res.blob(), sha256, filename };
}

export async function getAuditLog(id: string): Promise<AuditLogEntry[]> {
  return json(await fetch(`${API_BASE}/api/documents/${id}/audit-log`, { cache: "no-store" }));
}

export { ApiError };
