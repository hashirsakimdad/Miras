import {
  advanceMockBatch,
  getMockBatch,
  MOCK_PAGE,
  MOCK_PAGES,
  MOCK_RECORDS,
  resetMockBatch,
} from "@/lib/mock-data";
import {
  BatchSchema,
  LandRecordSchema,
  PageSchema,
  type AuditEntry,
  type Batch,
  type LandRecord,
  type Page,
  type RecordStatus,
  type SealPayload,
} from "@/lib/schemas";

const delay = (ms = 280) => new Promise((r) => setTimeout(r, ms));

/** Demo data for design work: used when NEXT_PUBLIC_USE_MOCK=1 (see api.ts). */
export async function getBatch(id: string): Promise<Batch> {
  await delay(120);
  advanceMockBatch();
  return BatchSchema.parse(getMockBatch(id));
}

export async function createBatch(meta: {
  mauza: string;
  tehsil: string;
  year: string;
  jamabandiNo: string;
  files: File[];
}): Promise<{ id: string }> {
  await delay(400);
  void meta;
  resetMockBatch();
  return { id: "batch-kotla-1" };
}

export async function getPage(pageId: string): Promise<Page> {
  await delay(150);
  const page = MOCK_PAGES.find((p) => p.id === pageId) ?? MOCK_PAGE;
  return PageSchema.parse(page);
}

export async function listRegisterPages(registerId = "kotla-1968"): Promise<Page[]> {
  await delay(100);
  void registerId;
  return MOCK_PAGES.map((p) => PageSchema.parse(p));
}

export async function listRecords(filters?: {
  q?: string;
  status?: RecordStatus | "all";
  mauza?: string;
  year?: string;
}): Promise<LandRecord[]> {
  await delay(180);
  let rows = [...MOCK_RECORDS];
  if (filters?.status && filters.status !== "all") {
    rows = rows.filter((r) => r.status === filters.status);
  }
  if (filters?.mauza && filters.mauza !== "all") {
    rows = rows.filter((r) => r.mauza === filters.mauza);
  }
  if (filters?.year && filters.year !== "all") {
    rows = rows.filter((r) => r.year === filters.year);
  }
  if (filters?.q?.trim()) {
    const q = filters.q.trim().toLowerCase();
    rows = rows.filter(
      (r) =>
        r.mauza.toLowerCase().includes(q) ||
        r.khewat.includes(q) ||
        r.owner.includes(filters.q!.trim()) ||
        r.scanSha256.toLowerCase().includes(q),
    );
  }
  return rows.map((r) => LandRecordSchema.parse(r));
}

export async function sealRecord(
  id: string,
  payload: SealPayload,
): Promise<{ ok: true; recordId: string; auditLog: AuditEntry[] }> {
  await delay(500);
  if (!payload.confirmed) {
    throw new Error("Confirmation required before sealing");
  }
  if (!payload.clerkName.trim()) {
    throw new Error("Clerk name is required");
  }
  return { ok: true, recordId: id, auditLog: payload.auditLog };
}

export async function exportRecords(
  format: "json" | "pdf",
  ids: string[],
): Promise<{ filename: string; mime: string; body: string }> {
  await delay(300);
  if (format === "json") {
    const rows = MOCK_RECORDS.filter((r) => ids.includes(r.id) || ids.length === 0);
    return {
      filename: "miras-records.json",
      mime: "application/json",
      body: JSON.stringify(rows, null, 2),
    };
  }
  return {
    filename: "miras-records.pdf",
    mime: "application/pdf",
    body: "%PDF-1.4 mock export",
  };
}
