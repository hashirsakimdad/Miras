/**
 * API layer: talks to the FastAPI backend (backend/app/routers/documents.py).
 *
 * Set NEXT_PUBLIC_USE_MOCK=1 to use the demo data in api-mock.ts instead (design work without a backend).
 *
 * The backend has no batch or register metadata, so the intake form's details (mauza, tehsil, year,
 * jamabandi no.) and the batch's page list are kept in this browser's localStorage. Everything a record's
 * legal value depends on (rows, flags, the clerk's verification, audit, sign-off hash) lives on the server.
 */
import * as mock from "@/lib/api-mock";
import { MOCK_CLERK } from "@/lib/mock-data";
import {
  BatchSchema,
  LandRecordSchema,
  PageSchema,
  type AuditEntry,
  type Batch,
  type BatchItem,
  type Field,
  type FieldColumn,
  type FieldFlag,
  KHASRA_TOTAL,
  type LandRecord,
  type Page,
  type PipelineStep,
  type RecordStatus,
  type SealPayload,
} from "@/lib/schemas";

const USE_MOCK = process.env.NEXT_PUBLIC_USE_MOCK === "1";
const API = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const DOCS = `${API}/api/documents`;

export const DEFAULT_CLERK = USE_MOCK ? MOCK_CLERK : { name: "", initials: "", halqa: "" };

// ---------------------------------------------------------------- backend types

type ApiArea = { kanal: number; marla: number; sarsahi: number };
type ApiBox = { x: number; y: number; w: number; h: number };
type ApiRow = {
  row_id: string;
  khewat_no: string;
  khatooni_no: string;
  owner_details: string;
  share_fraction: string;
  share_value: number | null;
  land_area: ApiArea;
  reconstructed_flags: string[];
  illegible_fields: string[];
  low_confidence_fields: string[];
  cells: Record<string, ApiBox>;
  verified_fields: string[];
};
type ApiFlags = { reconstructed_flags: string[]; illegible_fields: string[]; low_confidence_fields: string[] };
type ApiKhasraLine = ApiFlags & {
  line_id: string;
  khewat_no: string;
  khasra_no: string;
  area: ApiArea;
  is_total: boolean;
  cells: Record<string, ApiBox>;
  verified_fields: string[];
};
type ApiCheck = { name: string; status: "pass" | "fail" | "incomplete"; message: string; row_ids: string[] };
type ApiDoc = {
  id: string;
  filename: string;
  status: "uploaded" | "restored" | "audited" | "signed_off";
  updated_at: string;
  width: number;
  height: number;
  model_used: boolean;
  mask_ratio: number;
  locked_tiles: unknown[];
  record: { rows: ApiRow[]; khasra_total: ApiArea | null; khasra_lines?: ApiKhasraLine[] } | null;
  audit: {
    status: "pass" | "fail" | "incomplete";
    checks: ApiCheck[];
    notes?: string[];
    llm_notes?: string | null;
  } | null;
  signoff: { clerk_name: string; signed_at: string; sha256: string } | null;
};

// Owner-row columns; khasra lines are mapped on their own in toPage.
type RowColumn = Exclude<FieldColumn, "khasra" | "khasra_area">;
const KEYS: Record<RowColumn, keyof ApiRow> = {
  khewat: "khewat_no",
  khatooni: "khatooni_no",
  owner: "owner_details",
  share: "share_fraction",
  area: "land_area",
};
const COLUMNS = Object.keys(KEYS) as RowColumn[];
const ILLEGIBLE = "[ILLEGIBLE — MANUAL ENTRY REQUIRED]";

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${DOCS}${path}`, init);
  } catch {
    throw new Error(`Cannot reach the Miras server at ${API}. Is the backend running?`);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown, method = "POST"): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const imageUrl = (doc: ApiDoc, kind: string) =>
  `${DOCS}/${doc.id}/images/${kind}?v=${encodeURIComponent(doc.updated_at)}`;

// ---------------------------------------------------------------- local metadata

type DocMeta = {
  mauza: string;
  tehsil: string;
  year: string;
  jamabandiNo: string;
  batchId: string;
  pageNo: number;
  sizeLabel: string;
  halqa?: string;
  remarks?: string;
};
type BatchMeta = { id: string; mauza: string; tehsil: string; year: string; jamabandiNo: string; ids: string[] };

function readLocal<T>(key: string): T | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : null;
  } catch {
    return null;
  }
}
function writeLocal(key: string, value: unknown): void {
  if (typeof window !== "undefined") window.localStorage.setItem(key, JSON.stringify(value));
}
const docMeta = (id: string) => readLocal<DocMeta>(`miras:doc:${id}`);
const batchMeta = (id: string) => readLocal<BatchMeta>(`miras:batch:${id}`);

// ---------------------------------------------------------------- number helpers

const DIGITS: Record<string, string> = {};
"۰۱۲۳۴۵۶۷۸۹".split("").forEach((d, i) => (DIGITS[d] = String(i)));
"٠١٢٣٤٥٦٧٨٩".split("").forEach((d, i) => (DIGITS[d] = String(i)));
const asciiDigits = (s: string) => s.replace(/[۰-۹٠-٩]/g, (d) => DIGITS[d] ?? d);

function formatArea(a: ApiArea): string {
  if (!a.kanal && !a.marla && !a.sarsahi) return "";
  return `${a.kanal}-${a.marla}-${Number.isInteger(a.sarsahi) ? a.sarsahi : a.sarsahi.toFixed(1)}`;
}

/** "4-10-0", "۴ کنال ۱۰ مرلہ", "2-5" -> kanal / marla / sarsahi. */
export function parseArea(text: string): ApiArea {
  const nums = (asciiDigits(text).match(/\d+(?:\.\d+)?/g) ?? []).map(Number);
  if (nums.length < 1 || nums.length > 3 || !Number.isInteger(nums[0]) || (nums.length > 1 && !Number.isInteger(nums[1]))) {
    throw new Error(`Area "${text}" must be kanal-marla-sarsahi, for example 4-10-0.`);
  }
  return { kanal: nums[0], marla: nums[1] ?? 0, sarsahi: nums[2] ?? 0 };
}

function normalizeArea(a: ApiArea): ApiArea {
  const sarsahiTotal = (a.kanal * 20 + a.marla) * 9 + a.sarsahi;
  const marlas = Math.floor(sarsahiTotal / 9 + 1e-9);
  return { kanal: Math.floor(marlas / 20), marla: marlas % 20, sarsahi: Math.round((sarsahiTotal - marlas * 9) * 100) / 100 };
}

/** 1.125 -> "9/8" (best fraction with a small denominator). */
function toFraction(x: number): string {
  let best = { n: Math.round(x), d: 1, err: Math.abs(x - Math.round(x)) };
  for (let d = 2; d <= 960; d++) {
    const n = Math.round(x * d);
    const err = Math.abs(x - n / d);
    if (err < best.err - 1e-12) best = { n, d, err };
    if (err < 1e-9) break;
  }
  return best.d === 1 ? `${best.n}/1` : `${best.n}/${best.d}`;
}

// ---------------------------------------------------------------- document -> page

function flagFor(row: ApiFlags, key: string, mathErrors: Map<string, string>, fid: string): FieldFlag {
  if (row.illegible_fields.includes(key)) return "illegible";
  if (mathErrors.has(fid)) return "math_error";
  if (row.reconstructed_flags.includes(key)) return "reconstructed";
  if (row.low_confidence_fields.includes(key)) return "unsure";
  return "ok";
}

const REASONS: Record<FieldFlag, string> = {
  ok: "",
  illegible: "Damage here was too large to rebuild. Type the value from the original register.",
  reconstructed: "This cell overlaps damage; strokes inside the amber area were rebuilt by the model. Check it against the scan.",
  unsure: "The OCR is not sure of this reading. Check it against the scan.",
  math_error: "",
};

function mathErrorsOf(doc: ApiDoc): Map<string, string> {
  const out = new Map<string, string>();
  for (const check of doc.audit?.checks ?? []) {
    if (check.status !== "fail") continue;
    // Khasra checks name khasra lines: a sum that fails flags both cells of its lines (a wrong total marker is
    // fixed in the khasra cell), an area out of bounds only the area.
    if (check.name === "khasra_sum" || check.name === "khasra_bounds") {
      const keys = check.name === "khasra_sum" ? ["khasra_no", "area"] : ["area"];
      for (const lineId of check.row_ids) for (const key of keys) out.set(`${lineId}:${key}`, check.message);
      continue;
    }
    // On a register the areas are on the khasra lines (ids k000, k001...), so that is where a wrong total shows.
    const lineIds = new Set((doc.record?.khasra_lines ?? []).map((line) => line.line_id));
    if (check.name === "khasra_total" && check.row_ids.some((id) => lineIds.has(id))) {
      for (const lineId of check.row_ids) if (!out.has(`${lineId}:area`)) out.set(`${lineId}:area`, check.message);
      continue;
    }
    const column: RowColumn | null = check.name.startsWith("share")
      ? "share"
      : check.name === "khasra_total" || check.name === "unit_bounds"
        ? "area"
        : null;
    if (!column) continue;
    for (const rowId of check.row_ids) out.set(`${rowId}:${KEYS[column]}`, check.message);
  }
  return out;
}

function toPage(doc: ApiDoc, scanSha256 = ""): Page {
  const meta = docMeta(doc.id);
  const rows = doc.record?.rows ?? [];
  const mathErrors = mathErrorsOf(doc);
  const fields: Field[] = [];
  rows.forEach((row, i) => {
    for (const column of COLUMNS) {
      const key = KEYS[column] as string;
      const fid = `${row.row_id}:${key}`;
      const value = column === "area" ? formatArea(row.land_area) : String(row[KEYS[column]] ?? "");
      const flag = flagFor(row, key, mathErrors, fid);
      const box = row.cells[key];
      fields.push({
        id: fid,
        row: i + 1,
        column,
        ocrValue: value,
        restoredValue: value,
        finalValue: row.verified_fields.includes(key) ? value : undefined,
        flag,
        confidence: flag === "unsure" ? 0.5 : 1,
        reason: flag === "math_error" ? mathErrors.get(fid) : REASONS[flag] || undefined,
        bbox: box ? [box.x, box.y, box.w, box.h] : [0, 0, 0, 0],
      });
    }
  });

  (doc.record?.khasra_lines ?? []).forEach((line, i) => {
    for (const [column, key] of [
      ["khasra", "khasra_no"],
      ["khasra_area", "area"],
    ] as const) {
      const fid = `${line.line_id}:${key}`;
      const value =
        column === "khasra" ? (line.is_total ? KHASRA_TOTAL : line.khasra_no) : formatArea(line.area) || "0-0-0";
      const flag = flagFor(line, key, mathErrors, fid);
      const box = line.cells[key];
      fields.push({
        id: fid,
        row: i + 1,
        column,
        ocrValue: value,
        restoredValue: value,
        finalValue: line.verified_fields.includes(key) ? value : undefined,
        flag,
        confidence: flag === "unsure" ? 0.5 : 1,
        reason: flag === "math_error" ? mathErrors.get(fid) : REASONS[flag] || undefined,
        bbox: box ? [box.x, box.y, box.w, box.h] : [0, 0, 0, 0],
        line: line.line_id,
        khewat: line.khewat_no,
        total: line.is_total,
      });
    }
  });

  const khasraSums = doc.audit?.checks.filter((c) => c.name === "khasra_sum") ?? [];
  const shareChecks = doc.audit?.checks.filter((c) => c.name === "share_sum") ?? [];
  const shareOk = shareChecks.length > 0 && shareChecks.every((c) => c.status === "pass");
  const shareTotal = rows.reduce((sum, r) => sum + (r.share_value ?? 0), 0);
  // Same areas as the server's khasra_total check: the khasra lines when the page has them, else the owner rows.
  const plots = (doc.record?.khasra_lines ?? []).filter((line) => !line.is_total).map((line) => line.area);
  const area = normalizeArea(
    (plots.length ? plots : rows.map((r) => r.land_area)).reduce(
      (acc, a) => ({ kanal: acc.kanal + a.kanal, marla: acc.marla + a.marla, sarsahi: acc.sarsahi + a.sarsahi }),
      { kanal: 0, marla: 0, sarsahi: 0 },
    ),
  );
  const khewats = rows.map((r) => r.khewat_no).filter(Boolean);
  const khewat = khewats.sort((a, b) => khewats.filter((k) => k === b).length - khewats.filter((k) => k === a).length)[0] ?? "—";

  return PageSchema.parse({
    id: doc.id,
    mauza: meta?.mauza || doc.filename,
    tehsil: meta?.tehsil ?? "",
    year: meta?.year ?? "",
    jamabandiNo: meta?.jamabandiNo ?? "",
    khewat,
    pageNo: meta?.pageNo ?? 1,
    images: {
      // The dewarped photo shares the restored page's geometry, so field boxes line up on every layer.
      raw: imageUrl(doc, "dewarped"),
      restored: imageUrl(doc, "restored"),
      mask: imageUrl(doc, "mask"),
    },
    originalPixelRatio: 1 - doc.mask_ratio,
    size: { width: doc.width, height: doc.height },
    scanSha256: scanSha256 || doc.signoff?.sha256 || "",
    fields,
    checks: {
      shareSum: shareOk ? "1/1" : rows.length ? toFraction(shareTotal) : "—",
      shareOk,
      area,
      areaOk: doc.audit?.checks.some((c) => c.name === "khasra_total" && c.status === "pass") ?? false,
      khasraSums: khasraSums.length
        ? { pass: khasraSums.filter((c) => c.status === "pass").length, total: khasraSums.length }
        : undefined,
      notes: [
        ...(doc.audit?.notes ?? []),
        ...(doc.audit?.llm_notes ? [`LLM (advisory): ${doc.audit.llm_notes}`] : []),
      ],
    },
  });
}

async function sha256OfUrl(url: string): Promise<string> {
  try {
    const bytes = await (await fetch(url)).arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  } catch {
    return "unavailable";
  }
}

// ---------------------------------------------------------------- processing queue

const running = new Map<string, "restore" | "audit">();
const failed = new Map<string, string>();
let worker: Promise<void> | null = null;

/** Restore then audit each uploaded page, one at a time (the server runs the models on its CPU/GPU). */
function ensureWorker(ids: string[]): void {
  if (worker) return;
  worker = (async () => {
    for (const id of ids) {
      if (failed.has(id)) continue;
      try {
        let doc = await call<ApiDoc>(`/${id}`);
        if (doc.status === "uploaded") {
          running.set(id, "restore");
          doc = await call<ApiDoc>(`/${id}/restore`, { method: "POST" });
        }
        if (doc.status === "restored") {
          running.set(id, "audit");
          await call<ApiDoc>(`/${id}/audit`, { method: "POST" });
        }
      } catch (e) {
        failed.set(id, e instanceof Error ? e.message : String(e));
      } finally {
        running.delete(id);
      }
    }
  })().finally(() => {
    worker = null;
  });
}

const STEP_LABELS: [string, string][] = [
  ["flatten", "Flatten page"],
  ["light", "Even out lighting"],
  ["binarize", "Separate ink from stains"],
  ["mask", "Map damage"],
  ["inpaint", "Rebuild missing strokes"],
  ["ocr", "Read Urdu text"],
  ["audit", "Check shares and area"],
];

function stepsFor(doc: ApiDoc | null): PipelineStep[] {
  if (!doc) return STEP_LABELS.map(([id, label]) => ({ id, label, status: "waiting", detail: "" }));
  const error = failed.get(doc.id);
  const restored = doc.status !== "uploaded";
  const audited = doc.status === "audited" || doc.status === "signed_off";
  const restoring = running.get(doc.id) === "restore";
  const rows = doc.record?.rows.length ?? 0;
  const details: Record<string, string> = restored
    ? {
        flatten: "4-point warp",
        light: "LAB-CLAHE",
        binarize: "Sauvola",
        mask: `damage ${(doc.mask_ratio * 100).toFixed(1)}% of page`,
        inpaint: doc.model_used
          ? `PConv U-Net${doc.locked_tiles.length ? `, ${doc.locked_tiles.length} tiles locked for manual entry` : ""}`
          : "no model: damaged cells locked for manual entry",
        ocr: `${rows} rows read`,
        audit: audited ? `audit ${doc.audit?.status ?? ""}` : "",
      }
    : {};
  return STEP_LABELS.map(([id, label]) => {
    const isAudit = id === "audit";
    const done = isAudit ? audited : restored;
    const active = isAudit ? running.get(doc.id) === "audit" : restoring;
    const status: PipelineStep["status"] =
      error && !done && (isAudit ? restored : true) ? "error" : done ? "done" : active ? "running" : "waiting";
    return { id, label, status, detail: status === "error" ? error ?? "" : (details[id] ?? "") };
  });
}

// ---------------------------------------------------------------- public API

export async function createBatch(meta: {
  mauza: string;
  tehsil: string;
  year: string;
  jamabandiNo: string;
  files: File[];
}): Promise<{ id: string }> {
  if (USE_MOCK) return mock.createBatch(meta);
  const batchId = `b-${Date.now().toString(36)}`;
  const ids: string[] = [];
  for (const [i, file] of meta.files.entries()) {
    const form = new FormData();
    form.append("file", file);
    const doc = await call<ApiDoc>("/upload", { method: "POST", body: form });
    ids.push(doc.id);
    writeLocal(`miras:doc:${doc.id}`, {
      mauza: meta.mauza,
      tehsil: meta.tehsil,
      year: meta.year,
      jamabandiNo: meta.jamabandiNo,
      batchId,
      pageNo: i + 1,
      sizeLabel: file.size > 1e6 ? `${(file.size / 1e6).toFixed(1)} MB` : `${Math.ceil(file.size / 1e3)} KB`,
    } satisfies DocMeta);
  }
  writeLocal(`miras:batch:${batchId}`, {
    id: batchId,
    mauza: meta.mauza,
    tehsil: meta.tehsil,
    year: meta.year,
    jamabandiNo: meta.jamabandiNo,
    ids,
  } satisfies BatchMeta);
  ensureWorker(ids);
  return { id: batchId };
}

export async function getBatch(id: string): Promise<Batch> {
  if (USE_MOCK) return mock.getBatch(id);
  const batch = batchMeta(id);
  if (!batch) throw new Error("This batch was started in another browser.");
  const docs = await Promise.all(batch.ids.map((d) => call<ApiDoc>(`/${d}`)));
  ensureWorker(batch.ids); // resumes after a page reload

  const items: BatchItem[] = docs.map((doc) => {
    const ready = doc.status === "audited" || doc.status === "signed_off";
    return {
      id: doc.id,
      pageId: ready || doc.status === "restored" ? doc.id : undefined,
      filename: doc.filename,
      sizeLabel: docMeta(doc.id)?.sizeLabel ?? "",
      source: `Page ${docMeta(doc.id)?.pageNo ?? ""}`.trim(),
      status: failed.has(doc.id) ? "Failed" : ready ? "Ready to review" : running.has(doc.id) ? "Processing" : "Queued",
      thumbUrl: imageUrl(doc, doc.status === "uploaded" ? "raw" : "restored"),
    };
  });
  const current =
    docs.find((d) => running.has(d.id)) ?? docs.find((d) => failed.has(d.id)) ?? docs[docs.length - 1] ?? null;
  const allDone = docs.every((d) => d.status === "audited" || d.status === "signed_off" || failed.has(d.id));

  return BatchSchema.parse({
    id: batch.id,
    mauza: batch.mauza,
    tehsil: batch.tehsil,
    year: batch.year,
    jamabandiNo: batch.jamabandiNo,
    currentFile: current
      ? {
          filename: current.filename,
          timeLeft: allDone ? "done" : running.has(current.id) ? "working… (about 1–2 min a page on CPU)" : "queued",
          previewUrl: imageUrl(current, current.status === "uploaded" ? "raw" : "restored"),
        }
      : null,
    steps: stepsFor(current),
    items,
  });
}

export async function getPage(pageId: string): Promise<Page> {
  if (USE_MOCK) return mock.getPage(pageId);
  const doc = await call<ApiDoc>(`/${pageId}`);
  if (doc.status === "uploaded") throw new Error("This page has not been restored yet.");
  return toPage(doc, await sha256OfUrl(imageUrl(doc, "raw")));
}

/** Pages of the same batch as ``pageId`` (or every restored page if it has no local batch). */
export async function listRegisterPages(pageId?: string): Promise<Page[]> {
  if (USE_MOCK) return mock.listRegisterPages();
  const docs = (await call<ApiDoc[]>("")).filter((d) => d.status !== "uploaded");
  const batchId = pageId ? docMeta(pageId)?.batchId : undefined;
  const same = batchId ? docs.filter((d) => docMeta(d.id)?.batchId === batchId) : docs;
  return same.map((d) => toPage(d)).sort((a, b) => a.pageNo - b.pageNo);
}

export async function listRecords(filters?: {
  q?: string;
  status?: RecordStatus | "all";
  mauza?: string;
  year?: string;
}): Promise<LandRecord[]> {
  if (USE_MOCK) return mock.listRecords(filters);
  // A page still "uploaded" has not been restored (or its processing was cut off, e.g. the API crashed): it is not a
  // record yet. The Intake queue retries it; listing it here showed an empty "In review" record.
  const docs = (await call<ApiDoc[]>("")).filter((d) => d.status !== "uploaded");
  let rows: LandRecord[] = docs.map((doc) => {
    const meta = docMeta(doc.id);
    const docRows = doc.record?.rows ?? [];
    const owners = docRows.map((r) => r.owner_details).filter(Boolean);
    const illegible = docRows.some((r) => r.illegible_fields.length || Object.values(r).includes(ILLEGIBLE));
    return LandRecordSchema.parse({
      id: doc.id,
      pageId: doc.id,
      mauza: meta?.mauza || doc.filename,
      khewat: docRows.find((r) => r.khewat_no)?.khewat_no ?? "—",
      owner: owners.length ? owners[0] + (owners.length > 1 ? ` +${owners.length - 1}` : "") : "—",
      year: meta?.year ?? "",
      status: doc.status === "signed_off" ? "sealed" : illegible ? "needs_manual_entry" : "in_review",
      clerk: doc.signoff?.clerk_name ?? "—",
      scanSha256: doc.signoff?.sha256 ?? "—",
      sealedAt: doc.signoff?.signed_at,
    });
  });
  if (filters?.status && filters.status !== "all") rows = rows.filter((r) => r.status === filters.status);
  if (filters?.mauza && filters.mauza !== "all") rows = rows.filter((r) => r.mauza === filters.mauza);
  if (filters?.year && filters.year !== "all") rows = rows.filter((r) => r.year === filters.year);
  const q = filters?.q?.trim();
  if (q) {
    const lower = q.toLowerCase();
    rows = rows.filter(
      (r) => r.mauza.toLowerCase().includes(lower) || r.khewat.includes(q) || r.owner.includes(q) || r.scanSha256.includes(lower),
    );
  }
  return rows;
}

/**
 * Save the clerk's values and verifications, re-run the audit on them, then sign off.
 * The server refuses to sign off unless the audit passes and every flagged field is verified.
 */
export async function sealRecord(
  id: string,
  payload: SealPayload,
): Promise<{ ok: true; recordId: string; auditLog: AuditEntry[] }> {
  if (USE_MOCK) return mock.sealRecord(id, payload);
  if (!payload.confirmed) throw new Error("Confirmation required before sealing");
  const clerk = payload.clerkName.trim();
  if (!clerk) throw new Error("Clerk name is required");

  const doc = await call<ApiDoc>(`/${id}`);
  const finals = new Map(payload.auditLog.map((e) => [e.fieldId, e.final_clerk_value]));
  const rows = (doc.record?.rows ?? []).map((row) => {
    const next: ApiRow = { ...row, verified_fields: [...row.verified_fields] };
    for (const column of COLUMNS) {
      const key = KEYS[column] as string;
      const value = finals.get(`${row.row_id}:${key}`);
      if (value === undefined) continue;
      if (column === "area") next.land_area = parseArea(value);
      else (next as unknown as Record<string, unknown>)[key] = value.trim();
      if (!next.verified_fields.includes(key)) next.verified_fields.push(key);
    }
    return next;
  });
  // Khasra lines: a khasra cell left empty or set to the total word makes the line the holding's total.
  const khasraLines = (doc.record?.khasra_lines ?? []).map((line) => {
    const next: ApiKhasraLine = { ...line, verified_fields: [...line.verified_fields] };
    const khasra = finals.get(`${line.line_id}:khasra_no`);
    if (khasra !== undefined) {
      const text = khasra.trim();
      next.is_total = text === "" || text === KHASRA_TOTAL;
      next.khasra_no = next.is_total ? "" : text;
      if (!next.verified_fields.includes("khasra_no")) next.verified_fields.push("khasra_no");
    }
    const area = finals.get(`${line.line_id}:area`);
    if (area !== undefined) {
      next.area = parseArea(area);
      if (!next.verified_fields.includes("area")) next.verified_fields.push("area");
    }
    return next;
  });
  const khasraTotal = payload.khasraTotal?.trim() ? parseArea(payload.khasraTotal) : doc.record?.khasra_total ?? null;

  await call<ApiDoc>(
    `/${id}/rows`,
    json({ rows, khasra_total: khasraTotal, khasra_lines: khasraLines, editor: clerk }, "PUT"),
  );
  const audited = await call<ApiDoc>(`/${id}/audit`, { method: "POST" });
  if (audited.audit?.status !== "pass") {
    const problems = (audited.audit?.checks ?? []).filter((c) => c.status !== "pass").map((c) => c.message);
    throw new Error(`The audit did not pass: ${problems.join(" ")}`);
  }
  await call<ApiDoc>(`/${id}/signoff`, json({ clerk_name: clerk }));
  const meta = docMeta(id);
  if (meta) writeLocal(`miras:doc:${id}`, { ...meta, halqa: payload.halqa, remarks: payload.remarks });
  return { ok: true, recordId: id, auditLog: payload.auditLog };
}

export async function exportRecords(
  format: "json" | "pdf",
  ids: string[],
): Promise<{ filename: string; mime: string; body: BlobPart }[]> {
  if (USE_MOCK) return [await mock.exportRecords(format, ids)];
  const files: { filename: string; mime: string; body: BlobPart }[] = [];
  for (const id of ids) {
    let res: Response;
    try {
      res = await fetch(`${DOCS}/${id}/export?format=${format}`);
    } catch {
      throw new Error(`Cannot reach the Miras server at ${API}.`);
    }
    if (res.status === 409) continue; // not restored yet: nothing to export
    if (!res.ok) throw new Error(`Export of ${id} failed (${res.status})`);
    const name = /filename="?([^"]+)"?/.exec(res.headers.get("content-disposition") ?? "")?.[1];
    files.push({
      filename: name ?? `miras-${id}.${format}`,
      mime: format === "json" ? "application/json" : "application/pdf",
      body: await res.blob(),
    });
  }
  return files;
}
