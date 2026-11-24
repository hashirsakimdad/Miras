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
| **Cursor** | Data & Vision Cleanup (finish), later Frontend | `ml_pipeline/dataset_gen/`, `ml_pipeline/vision_cleanup/`, `frontend/` |
| **Claude Code** | Inpainting Model, later Backend & OCR + Legal Auditor | `ml_pipeline/inpainting/`, `ml_pipeline/evaluation/`, `backend/` |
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
| Orchestrator Agent | IDLE | Setup done; waiting for the next task | — | 2026-11-24 |
| Data & Vision Cleanup Agent (Cursor) | IN PROGRESS | Finish Week 1–2: Noto Nastaliq font, bright-backed hole detection, real-page validation script, full 15,000-tile run | `ml_pipeline/dataset_gen/`, `ml_pipeline/vision_cleanup/`, `ml_pipeline/assets/fonts/`, `ml_pipeline/tests/test_damage_mask.py`, `ml_pipeline/tests/test_synthesize_degradation.py`, `data/processed/` | 2026-11-24 |
| Inpainting Model Agent (Claude Code) | IN PROGRESS | PConv U-Net, losses, dataset loader, train loop, Kaggle notebook | `ml_pipeline/inpainting/`, `ml_pipeline/evaluation/`, `ml_pipeline/tests/test_inpainting*.py`, `ml_pipeline/requirements-train.txt` | 2026-11-24 |
| Backend & OCR Agent | IDLE | — | — | 2026-11-24 |
| Legal Auditor Agent | IDLE | — | — | 2026-11-24 |
| Frontend Agent | IDLE | — | — | 2026-11-24 |
| DevOps & QA Agent | IDLE | — | — | 2026-11-24 |

Status values: `IDLE` · `IN PROGRESS` · `BLOCKED (reason)` · `IN REVIEW`
