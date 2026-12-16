# AGENTS.md — Miras-AI Agent Roster & Live Status

This file says **who each agent is, what it owns, and what it is doing right now**.
Every AI agent (Cursor, Claude, Codex, etc.) working on this repo must read this file and
[`CLAUDE.md`](./CLAUDE.md) (the master engineering context) before touching code.

Completed work is logged in [`AGENT_WORKLOG.md`](./AGENT_WORKLOG.md).

---

## Rules for Every Agent

1. **Before starting:** set your row in *Live Status* to `IN PROGRESS` with the task and the files you will touch.
2. **While working:** stay inside your owned directories. If you must edit another agent's area, note it in your status row.
3. **After finishing:** set your status back to `IDLE` (or `BLOCKED` with a reason) and append an entry to `AGENT_WORKLOG.md`.
4. **Never violate the Core Product Rules** in CLAUDE.md:
   - Zero silent hallucination: pixels where `mask == 0` are hard-copied verbatim.
   - Every field overlapping `mask == 1` is flagged amber in the UI.
   - Large tears output `[ILLEGIBLE — MANUAL ENTRY REQUIRED]` instead of guessing.
   - Jamabandi math must pass (`20 Marla = 1 Kanal`, `9 Sarsahi = 1 Marla`, shares sum to `1.0` within `1e-4`).
5. **Mask polarity is always `1 = damaged/hole`, `0 = intact`.**
6. Never commit secrets (`.env`, Supabase keys, Groq keys, model weights).

---

## Claude Code + Cursor Teamwork Protocol

Two AI tools share this one checkout. On 2026-11-24 they both wrote `synthesize_degradation.py` at
the same time and one overwrote the other. These rules prevent that from happening again.

**Who does what (current assignment):**

| Tool | Agent roles | Owns right now |
| :--- | :--- | :--- |
| **Cursor** | **Frontend + Backend** (API, OCR wiring, legal auditor graph, clerk UI) | `frontend/`, `backend/`, `.env.example`, `docker-compose` / app Dockerfiles |
| **Claude Code** | **ML & AI** (vision, inpainting, CER, LLM fine-tune) | `ml_pipeline/` (dataset_gen, vision_cleanup, inpainting, evaluation, llm_finetune) |
| **Human (owner)** | Orchestrator: assigns work, runs GPU training, approves merges | `AGENTS.md` roster, data downloads, Kaggle/Colab runs |

**Rules:**

1. **Claim before you touch.** Set your *Live Status* row to `IN PROGRESS` with the exact files before editing.
   If a file is claimed by the other tool, do not edit it; write the request into its *Follow-ups* instead.
2. **Re-read before writing.** Run `git status` and re-read any existing file right before overwriting it.
   Never write a whole file you have not read in this session.
3. **Commit only your own paths.** Use `git add <your paths>`, never `git add -A` / `git add .`.
   Run `python -m pytest` and `ruff check ml_pipeline` before every commit.
4. **One shared contract file per handoff.** Cross-agent interfaces (dataset layout, tensor shapes,
   API schemas) are written in `AGENT_WORKLOG.md` follow-ups and must not change without a note there.
5. **Hand off through the worklog.** When you finish, set your status to `IDLE` and log what the other tool
   can now build on.

**Frozen contract: training data (Data & Vision → Inpainting).**
`data/processed/{degraded,mask,clean}/NNNNNN.png`, 256×256. `degraded` = BGR `uint8`;
`clean` = grayscale `uint8` (0 ink / 255 paper); `mask` saved as 0/255, loaded as `mask > 127` → `1 = damaged`.

**Frozen contract: Backend REST API (Backend → Frontend).** Base URL `http://localhost:8000`
(`NEXT_PUBLIC_API_URL`). The JSON shapes are defined in `backend/app/schemas/document.py`. Once the backend is
running, the live OpenAPI schema is at `/docs`.

| Method & path | Body | Returns |
| :--- | :--- | :--- |
| `GET /health` | — | `{status, model_loaded, ocr_engine, llm_enabled, storage}` |
| `POST /api/documents/upload` | multipart `file` (jpg/png) | `Document` (`status="uploaded"`) |
| `GET /api/documents` | — | `Document[]`, newest first |
| `GET /api/documents/{id}` | — | `Document` |
| `POST /api/documents/{id}/restore` | — | `Document` (`status="restored"`, `record` filled): cleanup → mask → inpaint → OCR |
| `GET /api/documents/{id}/images/{kind}` | `kind` = `raw`·`dewarped`·`binary`·`mask`·`restored`·`overlay` | PNG. `overlay` = restored page, amber on model-reconstructed pixels, red on locked tiles |
| `PUT /api/documents/{id}/rows` | `{rows: JamabandiRow[], khasra_total: LandArea\|null, editor: string}` | `Document` (clears `audit`, back to `restored`) |
| `POST /api/documents/{id}/audit` | — | `Document` (`status="audited"`, `audit` filled) |
| `POST /api/documents/{id}/signoff` | `{clerk_name: string}` | `Document` (`status="signed_off"`). **409** with `detail` if not allowed |
| `GET /api/documents/{id}/export?format=json\|pdf` | — | file download (SHA-256 in the `X-Content-SHA256` header and inside the file) |
| `GET /api/documents/{id}/audit-log` | — | `AuditLogEntry[]` (hash-chained, `{seq, action, actor, at, details, prev_hash, hash}`) |

`JamabandiRow` = `{row_id, khewat_no, khatooni_no, owner_details, share_fraction, share_value, land_area: {kanal, marla,
sarsahi}, reconstructed_flags[], illegible_fields[], low_confidence_fields[], verified_fields[], cells: {field: {x,y,w,h}}}`.
`JamabandiRecord` = `{rows[], khasra_total, khasra_lines[]}`; `KhasraLine` = `{line_id, khewat_no, khasra_no, area: {kanal,
marla, sarsahi}, is_total, reconstructed_flags[], illegible_fields[], low_confidence_fields[], verified_fields[], cells}`
(field keys `khasra_no`, `area`). `PUT /rows` takes optional `khasra_lines` (left out: the stored lines are kept); the
server keeps its own flags on them as on rows, and sign-off needs their flagged cells verified too.
Field keys: `khewat_no`, `khatooni_no`, `owner_details`, `share_fraction`, `land_area`.
The server owns `reconstructed_flags`, `illegible_fields`, `low_confidence_fields` and `cells`. On `PUT` it keeps its
own copies and ignores whatever the client sends for them. The client edits the values and `verified_fields`.

UI rules: a field is **amber** while it is in `reconstructed_flags` and not yet in `verified_fields`. Low-confidence
fields get a lighter outline. A value equal to `[ILLEGIBLE — MANUAL ENTRY REQUIRED]` is red and must be typed in by hand.
Sign-off is allowed only when audit `status == "pass"`, no placeholders remain, and every flagged field is verified.

`AuditReport` = `{status: "pass"|"fail"|"incomplete", checks: [{name, status, message, khewat_no, row_ids}],
terminology: [{original, normalized, field, row_id}], llm_notes, llm_used, audited_at}`.

---

## Agent Roster

| # | Agent | Owns | Roadmap Weeks | Responsibilities |
| :- | :--- | :--- | :--- | :--- |
| 0 | **Orchestrator Agent** | Repo root, `AGENTS.md`, `AGENT_WORKLOG.md`, `README.md`, `.gitignore` | All | Repo setup, task breakdown, assigning work, keeping these tracking files accurate, merging. |
| 1 | **Data & Vision Cleanup Agent** | `ml_pipeline/dataset_gen/`, `ml_pipeline/vision_cleanup/` | 1–2 | Synthetic degradation generator, 256×256 patch slicer (stride 192), 4-point dewarp, LAB-CLAHE, Sauvola binarization, morphological damage mask. |
| 2 | **Inpainting Model Agent** | `ml_pipeline/inpainting/`, `ml_pipeline/evaluation/` | 3–5 | PConv U-Net, composite loss (L1 + VGG16 perceptual + style + TV), training loop, PSNR/SSIM, CER benchmark. |
| 3 | **Backend & OCR Agent** | `backend/app/main.py`, `config.py`, `schemas/`, `routers/`, `services/` | 6–8 | FastAPI endpoints (`/upload`, `/restore`, `/audit`, `/export`), tiling → cleanup → inpaint → stitch, column slicing, PaddleOCR, Supabase storage. |
| 4 | **Legal Auditor Agent** | `backend/app/agents/` | 6–8 | LangGraph + local Qwen 2.5 (`qwen2.5:7b`, OpenAI-compatible, temp 0.0) auditor: Hissadari share sums, Kanal/Marla/Sarsahi checks, terminology normalization. |
| 5 | **Frontend Agent** | `frontend/` | 9–10 | Next.js 15 dashboard, ComparisonSlider, RTL Urdu AuditTable with amber flags, clerk sign-off, SHA-256 PDF/JSON export. |
| 6 | **DevOps & QA Agent** | `docker-compose.yml`, `*/Dockerfile`, `.github/`, `backend/tests/` | 11–12 | Docker, GitHub Actions (pytest, Ruff, ESLint), deployment, end-to-end benchmarks. |

---

## Live Status

| Agent | Status | Current Task | Files Being Touched | Last Updated |
| :--- | :--- | :--- | :--- | :--- |
| Orchestrator Agent | IDLE | Setup done; waiting for the next task | — | 2026-11-24 |
| Data & Vision Cleanup Agent (Cursor) | DONE | Weeks 1–2 complete (see checklist below). Next role: Frontend. | — | 2026-11-24 |
| Inpainting Model Agent (Claude Code) | IDLE | Done: CER benchmark. Waiting on trained weights from the owner | — | 2026-11-24 |
| Backend & OCR Agent (Cursor) | DONE | FastAPI backend committed; owns `backend/` going forward | — | 2026-11-30 |
| Legal Auditor Agent (Cursor) | DONE | Auditor lives in `backend/app/agents/`; Claude fine-tunes models only under `ml_pipeline/llm_finetune/` | — | 2026-11-30 |
| Frontend Agent (Cursor) | DONE | Graphite UI: Intake / Review / Sign-off / Records (mock API, lint+build clean) | — | 2026-11-30 |
| ML / LLM Fine-tune (Claude Code) | IN PROGRESS | Qwen2.5 fine-tune + CER — stay in `ml_pipeline/` only (do not edit `backend/` / `frontend/`) | `ml_pipeline/llm_finetune/`, `ml_pipeline/evaluation/`, `ml_pipeline/tests/test_llm_finetune.py`, `ml_pipeline/tests/test_benchmark_ocr.py` | 2026-11-30 |
| DevOps & QA Agent | IDLE | — | — | 2026-11-24 |

Status values: `IDLE` · `IN PROGRESS` · `BLOCKED (reason)` · `IN REVIEW` · `DONE` · `ASSIGNED`

---

## Cursor Checklist — Data & Vision Cleanup (Weeks 1–2)

- [x] `preprocess.py` — 4-point dewarp, LAB-CLAHE, Sauvola (`window=25`, `k=0.2`, `R=128`)
- [x] `damage_mask.py` — morphological tears/blots + white-backing hole detection; `MAX_MASK_RATIO` lockout
- [x] `patch_slicer.py` — 256×256 / stride 192 slice + stitch + pixel lock helpers
- [x] `synthesize_degradation.py` — Urdu Nastaʿlīq synth triplets (training contract frozen)
- [x] Noto Nastaliq Urdu font in `ml_pipeline/assets/fonts/` (+ OFL)
- [x] `validate_page.py` — real-photo Stage 1 QA CLI
- [x] Full **15,000** triplets written to `data/processed/` (mean mask ratio ≈ 0.110)
- [x] Tests + Ruff green for Stage 1 / dataset_gen
- [ ] Optional: CLE / NUST-UHWR via `--clean-dir` (owner downloads)
- [ ] Optional: run `validate_page` on real Fard/Rekhta photos in `data/real/` (owner)

---

## Cursor Task Brief — Frontend (Weeks 9–10) — DONE

- [x] Next.js 15 App Router + TypeScript + Tailwind in `frontend/`
- [x] `src/lib/api.ts` mirrors frozen REST contract (`NEXT_PUBLIC_API_URL`)
- [x] Queue page: drag/drop upload, status, mask ratio, locked tiles, Restore
- [x] Audit page: ComparisonSlider, RTL AuditTable (amber/red/verified), ExportModal
- [x] `frontend/Dockerfile`, `npm run lint` + `npm run build` clean
- [x] API contract unchanged

---

## Owner To-Do (Human) — after Claude Code's and Cursor's tasks

Tick these off in order. Steps 1–3 unblock everything else.

- [ ] **1. Commit & push to GitHub.** Kaggle clones `main` from GitHub, so it can't see unpushed work. Local `main` has
      unpushed commits (cleanup + inpainting) and Claude's backend/eval work is still uncommitted.
- [ ] **2. Train the model on Kaggle.** Open `ml_pipeline/inpainting/kaggle_train.ipynb` on Kaggle (GPU T4 x2 or P100,
      Internet on). If the repo is private, add a `GITHUB_TOKEN` secret. Run cells 1–6 (the smoke test) first and check
      the loss is finite, then run cell 7 with **Save Version → Save & Run All**. Kaggle builds its own 15k dataset,
      so the local `data/processed` run is only for local experiments.
- [ ] **3. Download `pconv_unet_best.pth`** from the notebook output to `checkpoints/pconv_unet_best.pth`, then
      `copy .env.example .env` (it already points `MODEL_WEIGHTS_PATH` there).
- [ ] **4. Collect 5–10 real pages** (phone photos of Fard / Jamabandi copies, Rekhta *Makhtootat* scans) into
      `data/real/`. Check Stage 1 on each: `python -m ml_pipeline.vision_cleanup.validate_page data/real/<photo>`.
- [ ] **5. Install Urdu OCR** (optional, large): `pip install paddlepaddle "paddleocr>=2.8,<3"`. Without it the backend
      still works, but the clerk types every cell.
- [ ] **6. Local LLM** (optional): install Ollama (https://ollama.com), run `ollama pull qwen2.5:7b`, keep it running.
      The API checks it at startup (`/health` shows `llm_enabled`). LM Studio works too: set `LLM_BASE_URL` and
      `LLM_MODEL` in `.env`. Without it the arithmetic checks still run.
- [ ] **7. Supabase** (optional, for deployment): create a project, run `backend/supabase_schema.sql`, create a private
      bucket `miras-documents`, then put `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` in `.env`. Without them the
      data is stored in `data/store/`.
- [ ] **8. Run it end to end:** `pip install -r backend/requirements.txt`, then
      `uvicorn backend.app.main:app --reload --port 8000` (API docs at http://localhost:8000/docs), and in a second
      terminal `cd frontend && npm install && npm run dev` once Cursor is done. Upload a real page, restore it, fix the
      cells, audit, sign off, export.
- [ ] **9. CER benchmark** (needs labelled lines: CLE or NUST-UHWR images with `.gt.txt` files):
      `python -m ml_pipeline.evaluation.benchmark_ocr --data-dir data/eval --engine paddleocr
      --weights checkpoints/pconv_unet_best.pth --out data/eval/cer_report.json`
- [ ] **10. Report back** to Claude Code with the training metrics (val PSNR, hole F1), the CER table, and any real page
      where the grid or columns came out wrong. That decides the next round of tuning.
