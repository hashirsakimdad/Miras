# AGENTS.md — Miras-AI Agent Roster & Live Status

This file says **who each agent is, what it owns, and what it is doing right now**.
Every AI agent (Cursor, Claude, Codex, etc.) working on this repo must read this file and
`claude_md_miras_ai_project_master_context.md` (the CLAUDE.md master context) before touching code.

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

## Agent Roster

| # | Agent | Owns | Roadmap Weeks | Responsibilities |
| :- | :--- | :--- | :--- | :--- |
| 0 | **Orchestrator Agent** | Repo root, `AGENTS.md`, `AGENT_WORKLOG.md`, `README.md`, `.gitignore` | All | Repo setup, task breakdown, assigning work, keeping these tracking files accurate, merging. |
| 1 | **Data & Vision Cleanup Agent** | `ml_pipeline/dataset_gen/`, `ml_pipeline/vision_cleanup/` | 1–2 | Synthetic degradation generator, 256×256 patch slicer (stride 192), 4-point dewarp, LAB-CLAHE, Sauvola binarization, morphological damage mask. |
| 2 | **Inpainting Model Agent** | `ml_pipeline/inpainting/`, `ml_pipeline/evaluation/` | 3–5 | PConv U-Net, composite loss (L1 + VGG16 perceptual + style + TV), training loop, PSNR/SSIM, CER benchmark. |
| 3 | **Backend & OCR Agent** | `backend/app/main.py`, `config.py`, `schemas/`, `routers/`, `services/` | 6–8 | FastAPI endpoints (`/upload`, `/restore`, `/audit`, `/export`), tiling → cleanup → inpaint → stitch, column slicing, PaddleOCR, Supabase storage. |
| 4 | **Legal Auditor Agent** | `backend/app/agents/` | 6–8 | LangGraph + Groq `llama-3.3-70b-versatile` (temp 0.0) auditor: Hissadari share sums, Kanal/Marla/Sarsahi checks, terminology normalization. |
| 5 | **Frontend Agent** | `frontend/` | 9–10 | Next.js 15 dashboard, ComparisonSlider, RTL Urdu AuditTable with amber flags, clerk sign-off, SHA-256 PDF/JSON export. |
| 6 | **DevOps & QA Agent** | `docker-compose.yml`, `*/Dockerfile`, `.github/`, `backend/tests/` | 11–12 | Docker, GitHub Actions (pytest, Ruff, ESLint), deployment, end-to-end benchmarks. |

---

## Live Status

| Agent | Status | Current Task | Files Being Touched | Last Updated |
| :--- | :--- | :--- | :--- | :--- |
| Orchestrator Agent | IN PROGRESS | Initial repo setup and agent tracking files | `AGENTS.md`, `AGENT_WORKLOG.md`, `.gitignore`, `README.md` | 2026-11-24 |
| Data & Vision Cleanup Agent | IDLE | — (next: Week 1–2 cleanup engine) | — | 2026-11-24 |
| Inpainting Model Agent | IDLE | — | — | 2026-11-24 |
| Backend & OCR Agent | IDLE | — | — | 2026-11-24 |
| Legal Auditor Agent | IDLE | — | — | 2026-11-24 |
| Frontend Agent | IDLE | — | — | 2026-11-24 |
| DevOps & QA Agent | IDLE | — | — | 2026-11-24 |

Status values: `IDLE` · `IN PROGRESS` · `BLOCKED (reason)` · `IN REVIEW`
