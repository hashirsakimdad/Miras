import { z } from "zod";

// "unsure": the OCR is not confident of this reading; the clerk must check it, but no pixels were rebuilt.
export const FieldFlagSchema = z.enum(["ok", "reconstructed", "unsure", "math_error", "illegible"]);
export type FieldFlag = z.infer<typeof FieldFlagSchema>;

// khasra / khasra_area: a line of the khasra and area columns (not one per owner; see KhasraTable).
export const FieldColumnSchema = z.enum(["khewat", "khatooni", "owner", "share", "area", "khasra", "khasra_area"]);
export type FieldColumn = z.infer<typeof FieldColumnSchema>;

export const FIELD_LABELS: Record<FieldColumn, string> = {
  khewat: "Khewat",
  khatooni: "Khatooni",
  owner: "Owner",
  share: "Share",
  area: "Area",
  khasra: "Khasra",
  khasra_area: "Khasra area",
};

// What a khasra line shows in its khasra cell when it is a holding's written total.
export const KHASRA_TOTAL = "میزان";

export const FieldSchema = z.object({
  id: z.string(),
  row: z.number().int(),
  column: FieldColumnSchema,
  ocrValue: z.string(),
  restoredValue: z.string(),
  finalValue: z.string().optional(),
  flag: FieldFlagSchema,
  confidence: z.number(),
  reason: z.string().optional(),
  bbox: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  // Khasra fields only: the line they are on, its holding, and whether the line is the holding's total.
  line: z.string().optional(),
  khewat: z.string().optional(),
  total: z.boolean().optional(),
});
export type Field = z.infer<typeof FieldSchema>;

export const PageSchema = z.object({
  id: z.string(),
  mauza: z.string(),
  tehsil: z.string(),
  year: z.string(),
  jamabandiNo: z.string(),
  khewat: z.string(),
  pageNo: z.number().int(),
  images: z.object({
    raw: z.string(),
    restored: z.string(),
    mask: z.string(),
  }),
  originalPixelRatio: z.number(),
  // Pixel size of the restored image; field boxes are in these coordinates.
  size: z.object({ width: z.number(), height: z.number() }).optional(),
  scanSha256: z.string(),
  fields: z.array(FieldSchema),
  checks: z.object({
    shareSum: z.string(),
    shareOk: z.boolean(),
    area: z.object({
      kanal: z.number(),
      marla: z.number(),
      sarsahi: z.number(),
    }),
    areaOk: z.boolean(),
    // Holdings whose khasra areas were checked against a written total, and how many matched.
    khasraSums: z.object({ pass: z.number(), total: z.number() }).optional(),
    // Advisory notes for the clerk: from code, then checked LLM findings. They never block sign-off.
    notes: z.array(z.string()).optional(),
  }),
});
export type Page = z.infer<typeof PageSchema>;

export const AuditEntrySchema = z.object({
  fieldId: z.string(),
  original_ocr_value: z.string(),
  restored_ocr_value: z.string(),
  final_clerk_value: z.string(),
  clerk_id: z.string(),
  timestamp: z.string(),
});
export type AuditEntry = z.infer<typeof AuditEntrySchema>;

export const RecordStatusSchema = z.enum(["sealed", "in_review", "needs_manual_entry"]);
export type RecordStatus = z.infer<typeof RecordStatusSchema>;

export const LandRecordSchema = z.object({
  id: z.string(),
  pageId: z.string(),
  mauza: z.string(),
  khewat: z.string(),
  owner: z.string(),
  year: z.string(),
  status: RecordStatusSchema,
  clerk: z.string(),
  scanSha256: z.string(),
  sealedAt: z.string().optional(),
});
export type LandRecord = z.infer<typeof LandRecordSchema>;

export const PipelineStepStatusSchema = z.enum(["done", "running", "waiting", "error"]);
export type PipelineStepStatus = z.infer<typeof PipelineStepStatusSchema>;

export const PipelineStepSchema = z.object({
  id: z.string(),
  label: z.string(),
  status: PipelineStepStatusSchema,
  detail: z.string(),
});
export type PipelineStep = z.infer<typeof PipelineStepSchema>;

export const BatchItemStatusSchema = z.enum(["Processing", "Queued", "Ready to review", "Failed"]);
export type BatchItemStatus = z.infer<typeof BatchItemStatusSchema>;

export const BatchItemSchema = z.object({
  id: z.string(),
  pageId: z.string().optional(),
  filename: stringOrEmpty(),
  sizeLabel: z.string(),
  source: z.string(),
  status: BatchItemStatusSchema,
  thumbUrl: z.string(),
});
export type BatchItem = z.infer<typeof BatchItemSchema>;

function stringOrEmpty() {
  return z.string();
}

export const BatchSchema = z.object({
  id: z.string(),
  mauza: z.string(),
  tehsil: z.string(),
  year: z.string(),
  jamabandiNo: z.string(),
  currentFile: z
    .object({
      filename: z.string(),
      timeLeft: z.string(),
      previewUrl: z.string(),
    })
    .nullable(),
  steps: z.array(PipelineStepSchema),
  items: z.array(BatchItemSchema),
});
export type Batch = z.infer<typeof BatchSchema>;

export const SealPayloadSchema = z.object({
  clerkName: z.string().min(1),
  halqa: z.string().min(1),
  remarks: z.string(),
  // Total khasra area as written on the register (kanal-marla-sarsahi); the audit checks the rows against it.
  khasraTotal: z.string().optional(),
  confirmed: z.literal(true),
  auditLog: z.array(AuditEntrySchema),
});
export type SealPayload = z.infer<typeof SealPayloadSchema>;
