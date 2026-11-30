import type { Batch, LandRecord, Page } from "@/lib/schemas";

const ILLEGIBLE = "[ILLEGIBLE - MANUAL ENTRY REQUIRED]";

export const MOCK_CLERK = {
  name: "Hashir Sakimdad",
  initials: "HS",
  halqa: "Halqa Patwar Kotla",
};

export const MOCK_PAGE: Page = {
  id: "page-kotla-14",
  mauza: "Kotla",
  tehsil: "Haripur",
  year: "1968-69",
  jamabandiNo: "JB-1968-042",
  khewat: "112",
  pageNo: 14,
  images: {
    raw: "/samples/register-raw.svg",
    restored: "/samples/register-restored.svg",
    mask: "/samples/register-mask.svg",
  },
  originalPixelRatio: 0.968,
  scanSha256: "a3f8c1e92b7d4e0156a0c8d91f2e3b47c5d6a8e0f1b2c3d4e5f60718293a4b5c",
  fields: [
    {
      id: "f1",
      row: 1,
      column: "owner",
      ocrValue: "محمد اسلم ولد غلام",
      restoredValue: "محمد اسلم ولد غلام نبی",
      flag: "reconstructed",
      confidence: 0.91,
      reason: "Stroke rebuilt inside tear near nuqta of نبی",
      bbox: [48, 72, 210, 38],
    },
    {
      id: "f2",
      row: 2,
      column: "share",
      ocrValue: "1/4",
      restoredValue: "1/4",
      flag: "math_error",
      confidence: 0.88,
      reason: "Co-owner shares sum to 9/8, not 1",
      bbox: [270, 118, 70, 32],
    },
    {
      id: "f3",
      row: 3,
      column: "owner",
      ocrValue: "پیر بخش ولد غلام",
      restoredValue: "پیر بخش ولد غلام نبی",
      flag: "ok",
      confidence: 0.97,
      bbox: [48, 160, 210, 38],
    },
    {
      id: "f4",
      row: 4,
      column: "share",
      ocrValue: "1/2",
      restoredValue: "1/2",
      flag: "ok",
      confidence: 0.99,
      bbox: [270, 168, 70, 32],
    },
    {
      id: "f5",
      row: 5,
      column: "owner",
      ocrValue: "مسمات زینب دختر",
      restoredValue: "مسمات زینب دختر غلام نبی",
      flag: "reconstructed",
      confidence: 0.86,
      reason: "Faded ink recovered along spine fold",
      bbox: [48, 210, 220, 38],
    },
    {
      id: "f6",
      row: 6,
      column: "share",
      ocrValue: "1/8",
      restoredValue: "1/8",
      flag: "ok",
      confidence: 0.95,
      bbox: [270, 218, 70, 32],
    },
    {
      id: "f7",
      row: 7,
      column: "area",
      ocrValue: ILLEGIBLE,
      restoredValue: ILLEGIBLE,
      flag: "illegible",
      confidence: 0.12,
      reason: "Damage region exceeds safe threshold on Khasra number",
      bbox: [360, 260, 100, 36],
    },
    {
      id: "f8",
      row: 8,
      column: "share",
      ocrValue: "1/4",
      restoredValue: "1/4",
      flag: "math_error",
      confidence: 0.9,
      reason: "Included in 9/8 share total for Khewat 112",
      bbox: [270, 268, 70, 32],
    },
  ],
  checks: {
    shareSum: "9/8",
    shareOk: false,
    area: { kanal: 25, marla: 0, sarsahi: 0 },
    areaOk: true,
  },
};

export const MOCK_PAGES: Page[] = [
  MOCK_PAGE,
  {
    ...MOCK_PAGE,
    id: "page-kotla-13",
    pageNo: 13,
    khewat: "111",
    fields: MOCK_PAGE.fields.map((f) => ({ ...f, id: `${f.id}-p13`, flag: "ok" as const })),
    checks: { ...MOCK_PAGE.checks, shareSum: "1/1", shareOk: true },
  },
  {
    ...MOCK_PAGE,
    id: "page-kotla-15",
    pageNo: 15,
    khewat: "113",
  },
];

let batchTick = 0;

export function getMockBatch(id: string): Batch {
  const tick = batchTick;
  const steps = [
    { id: "flatten", label: "Flatten page", detail: "4-point warp" },
    { id: "light", label: "Even out lighting", detail: "LAB-CLAHE" },
    { id: "binarize", label: "Separate ink from stains", detail: "Sauvola" },
    { id: "mask", label: "Map damage", detail: "mask ratio 11%" },
    { id: "inpaint", label: "Rebuild missing strokes", detail: "PConv tile 14/48" },
    { id: "ocr", label: "Read Urdu text", detail: "PaddleOCR" },
    { id: "audit", label: "Check shares and area", detail: "Hissadari" },
  ].map((step, index) => {
    let status: "done" | "running" | "waiting" = "waiting";
    if (tick > index + 2) status = "done";
    else if (tick === index + 2) status = "running";
    return { ...step, status };
  });

  return {
    id,
    mauza: "Kotla",
    tehsil: "Haripur",
    year: "1968-69",
    jamabandiNo: "JB-1968-042",
    currentFile: {
      filename: "IMG_4821.JPG",
      timeLeft: tick > 8 ? "done" : `${Math.max(1, 12 - tick)}s left`,
      previewUrl: "/samples/register-raw.svg",
    },
    steps,
    items: [
      {
        id: "b1",
        pageId: "page-kotla-14",
        filename: "IMG_4821.JPG",
        sizeLabel: "3.2 MB",
        source: "Phone",
        status: tick > 8 ? "Ready to review" : "Processing",
        thumbUrl: "/samples/register-raw.svg",
      },
      {
        id: "b2",
        pageId: "page-kotla-13",
        filename: "IMG_4820.JPG",
        sizeLabel: "2.9 MB",
        source: "Phone",
        status: "Ready to review",
        thumbUrl: "/samples/register-restored.svg",
      },
      {
        id: "b3",
        filename: "scan_page15.tif",
        sizeLabel: "8.1 MB",
        source: "Scanner",
        status: "Queued",
        thumbUrl: "/samples/register-mask.svg",
      },
    ],
  };
}

export function advanceMockBatch(): void {
  batchTick = Math.min(batchTick + 1, 12);
}

export function resetMockBatch(): void {
  batchTick = 0;
}

export const MOCK_RECORDS: LandRecord[] = [
  {
    id: "rec-1",
    pageId: "page-kotla-13",
    mauza: "Kotla",
    khewat: "111",
    owner: "غلام نبی ولد رسول",
    year: "1968-69",
    status: "sealed",
    clerk: "Hashir Sakimdad",
    scanSha256: "b1c2d3e4f5061728394a5b6c7d8e9f00112233445566778899aabbccddeeff00",
    sealedAt: "2026-11-28T10:14:00Z",
  },
  {
    id: "rec-2",
    pageId: "page-kotla-14",
    mauza: "Kotla",
    khewat: "112",
    owner: "محمد اسلم ولد غلام نبی",
    year: "1968-69",
    status: "in_review",
    clerk: "Hashir Sakimdad",
    scanSha256: MOCK_PAGE.scanSha256,
  },
  {
    id: "rec-3",
    pageId: "page-kotla-15",
    mauza: "Kotla",
    khewat: "113",
    owner: "پیر بخش ولد غلام نبی",
    year: "1968-69",
    status: "needs_manual_entry",
    clerk: "-",
    scanSha256: "c0ffee1234567890abcdef1234567890abcdef1234567890abcdef1234567890",
  },
  {
    id: "rec-4",
    pageId: "page-kotla-14",
    mauza: "Sarai Saleh",
    khewat: "44",
    owner: "مسمات فاطمہ بنت اسلم",
    year: "1971-72",
    status: "sealed",
    clerk: "Ayesha Khan",
    scanSha256: "11223344556677889900aabbccddeeff00112233445566778899aabbccddeeff",
    sealedAt: "2026-11-20T16:02:00Z",
  },
];
