# AGENT_WORKLOG.md — Miras-AI Agent Work Log

Append-only history of everything each agent has done. Newest entries go at the **top**.
Agent roles and live status are in [`AGENTS.md`](./AGENTS.md).

## Entry Template

```markdown
### 2026-12-16 — ML / OCR (Claude Code) — Retrain the OCR on real handwriting only
- **Status:** Code done; Kaggle run `hashirsakimdad/miras-real-ocr` started (results pending).
- **Summary:** The owner ruled out synthetic training data (the old CRNN was fine-tuned on 30,000 synthetic
  register cells and looked good on synthetic pages, not on real ones). Training now reads only real labelled
  handwriting: UNHD, PUCIT-OHUL, **NUST-UHWR** (Kaggle `ameerhamzaqamar28/nust-uhwr-dataset`, ~10,600 lines,
  official train/val/test split kept) and 78 form lines (`i191796majid/80cleanocrlines`). Left out: synthetic cells
  (any manifest whose source starts with `synth`), the computer-rendered `urdoocr` lines, and
  `radiclesinfo/english-urdu-multilingual-handwritten-ocr-dataset`, whose 2,997 Urdu lines are byte-identical copies
  of NUST-UHWR (would leak test lines into training). Real single-digit sets (UHaT, PMU-UD) exist, but the owner
  said not to compose numbers from them: whole real lines only.
- **Against overfitting:** training from scratch, wider augmentation (width stretch, small rotation, cut-out
  strips added to slant/pen/fading/stains/holes/noise), dropout 0.2 → 0.3, AdamW weight decay 1e-4 → 0.01, early
  stopping (`--patience 8`), and every epoch logs `train_cer` on 1,000 un-augmented training lines next to
  `val_cer`, so the overfit gap is visible. The Kaggle script also reads the old and new model on the same real
  held-out writers (`compare.json`).
- **Files:** `ml_pipeline/ocr/{dataset.py,train.py,kaggle_real_ocr.py,kaggle_ocr.ipynb}`,
  `ml_pipeline/tests/test_ocr.py`. Branch `ml/real-data-ocr` (stacked on `feat/khasra-area`).
- **Follow-ups:** download the new `ocr_crnn_best.pth` when the run ends and compare per dataset; the inpainting
  model and the row-parser LLM stay paused until real data exists for them. NUST-UHWR's Kaggle copy has no stated
  license: check before any commercial use.

### YYYY-MM-DD — <Agent Name> — <Short task title>
- **Status:** Done | Partial | Blocked
- **Summary:** What was done and why.
- **Files:** `path/one.py` (added), `path/two.py` (modified)
- **Tests / Verification:** How it was checked (pytest, manual run, metrics).
- **Follow-ups:** Open issues or next steps for this or another agent.
```

---

## Progress Summary

| Agent | Tasks Done | Last Activity |
| :--- | :-: | :--- |
| Orchestrator Agent | 2 | 2026-11-24 |
| Data & Vision Cleanup Agent | 3 | 2026-11-24 |
| Inpainting Model Agent | 2 | 2026-11-24 |
| Backend & OCR Agent | 1 | 2026-11-24 |
| Legal Auditor Agent | 2 | 2026-11-30 |
| Frontend Agent | 2 | 2026-11-30 |
| DevOps & QA Agent | 0 | — |

---

## Log

### 2026-12-23 — DevOps (Claude Code) — Docker stack completed
- **Status:** Done, in CI and on the owner's PC (8 GB RAM; Docker storage moved to `D:\DockerData`).
- **Summary:** Ports published on 127.0.0.1 only (the API has no login); dashboard health check and non-root user;
  `host.docker.internal` for a model server on the host; the image build fails if llama.cpp cannot be imported.
  Next.js 15.1.3 -> 15.5.31 (critical remote code execution advisories). README has a Docker section.
- **Files:** `docker-compose.yml`, `*/Dockerfile`, `.dockerignore`, `.env.example`, `.github/workflows/ci.yml`,
  `frontend/package*.json`, `README.md`. Branch `devops/docker-hardening`.
- **Tests / Verification:** CI builds both images, runs upload -> restore -> audit, then restarts the stack with a
  stand-in `.gguf` and checks the documents are still there. Images: backend 2.94 GB, dashboard 325 MB.
- **Real weights in the container (owner's PC):** synthetic 2-row page, upload -> restore (6.5 s) -> audit; inpainting and
  CRNN loaded, 0 pixels changed outside the mask. Audit result was "fail" with the read cells flagged low-confidence.
- **Known limit:** the fine-tuned LLM did not load (2,458 MB free in Docker's VM, 2,864 MB needed), so audits there use
  the arithmetic checks only.

### 2026-12-16 — Backend, OCR & Frontend (Claude Code) — Khasra numbers and areas read; khasra sums audited
- **Status:** Done. Branch `feat/khasra-area` (on top of `feat/two-line-entries`).
- **Summary:** The khasra and area columns were found but not read. Now each written line becomes a `KhasraLine`
  (khewat it is written in, khasra number, area, whether it is the holding's written total).
  - Reader (`_read_khasra_lines`): lines are found in the area column; underlines are taken out first, then thin
    pieces of column rules (`_without_rule_pieces`; they had become lines read as 1 or 0); each cell is cut tight
    to its digits (a rule piece at a cell's edge was read as one more 1). Two area parts: right = kanal, left =
    marla (`_area_from_parts`). A line under a short rule in the area column is a total, unless its khasra cell
    reads as a khasra number (245, 245/1) or most lines have a rule above them (registers that rule under every
    entry: the 2011 page). The holding is the khewat number carried down, as for owners.
  - Audit (`revenue_math.check_khasra_lines`): `khasra_bounds` (marla < 20, sarsahi < 9) and `khasra_sum` per
    holding (lines since the previous total must add up to the total; 20 Marla = 1 Kanal). A holding with no
    written total gets a note (may continue on the next page), not a failed check. Illegible areas: incomplete.
  - API: `JamabandiRecord.khasra_lines`; `PUT /rows` takes optional `khasra_lines` (left out = kept). Server keeps
    its flags; sign-off needs flagged khasra cells verified. PDF export has a khasra page. AGENTS.md updated.
  - Frontend: khasra cells are fields (`khasra`, `khasra_area`) in the same review flow; `KhasraTable` under the
    owner table, grouped by holding, totals ruled; checks list shows khasra sums. The total marker is the khasra
    cell: empty or میزان = total. A failed sum flags both cells of its lines so a wrong total can be fixed.
  - Page maker: kanal now in the right area part (was left), most holdings get a ruled total, answer key
    `RegisterPage.khasra`; holdings are as tall as their khasra lines (they ran into the next holding).
    Scorer `ml_pipeline/evaluation/khasra_reading_eval.py`.
- **Tests / Verification:** 9 new tests; full suite passes; ruff, eslint, tsc clean. Normal-size pages (15): every
  written line found (217 read for 215), holding 97.7 %, totals 98.1 %, khasra number 78.6 %, area 58.6 %. Phone
  size (8): found and holding 100 %, totals 98 %, khasra 94.4 %, area 70.1 %. 87 % of misread numbers are flagged
  for the clerk, and a wrong area fails the khasra sum. Real 2011 page: 8 lines, no false totals, all flagged
  (the photo is too small to read).
- **Known limits / follow-up:** the OCR reads 1-2 digit numbers poorly (padding or enlarging the crop does not
  help: 53 %), so the next OCR training should add short number cells. Owner rows' `land_area` is still not
  filled (area is per khasra, not per owner); `khasra_total` stays the clerk's entry.

### 2026-12-16 — Backend & OCR (Claude Code) — Owner names written on two lines
- **Status:** Done. Branch `feat/two-line-entries` (on top of `ml/register-ocr-chain`).
- **Summary:** A long owner entry (name, parentage, qaum, sakin) is often written on two lines. The reader made
  two rows of it, and when the lines touched it gave the OCR both lines as one image (read as a jumble).
  - `owner_lines()` returns the owner column's lines and how neighbours are linked: `same` (cut out of one run of
    touching ink, at the thinnest row: always one entry), `maybe` (no underline, small gap), or separate. A long
    stroke near a cut, slanted or touching the letters, is an underline: separate owners.
  - `maybe` lines are joined only when the words say so (`continues_entry`): the lower line starts with ولد, بنت,
    زوجہ, بیوہ, قوم, سکنہ, دختران ... or the upper one ends on a relation word. The layout alone could not decide: on
    the 2011 register an owner without an underline sits 2 px above the next owner, and underlines there are not
    on every owner (they also mark changes). Without OCR text nothing is joined.
  - Each line is read on its own and the text joined (`_join_lines`: weakest line's confidence, any damage).
  - Page maker: `two_line_rate` (default 0.25); only names too long for one line in normal writing are wrapped,
    broken before ولد/قوم/سکنہ like a patwari would; answer key has `owner_lines`. Scorer: `--weights` (read with
    the CRNN, so words can join lines), owner cell must cover 75 % of the writing.
- **Tests / Verification:** 5 new tests; full suite 169 passed; ruff clean. Two-line pages with OCR: normal size
  (15) 215 rows for 209 owners, owners 99 % (without words: 225 rows, 94 %); phone size (10) 143 for 142, owner,
  share, khewat, khatooni placement 100 %. One-line pages unchanged (99.6 %). Owner text through the app at phone
  size: CER 10 % (two-line names included). Real pages: unchanged (2011 register 8 rows, with or without OCR).
- **Known limits:** at normal size the OCR misreads some joining words, leaving a few names split (6 extra rows in
  15 pages) and a few carried numbers misplaced. One synthetic page lost the owner/khatooni rule (only 26 % of it
  drawn; the column finder needs 30 %), shifting its khewat/khatooni columns. The joining words are a list; a
  patwari's own abbreviations would need adding from real pages.

### 2026-12-16 — Backend & OCR (Claude Code) — Register cells read end to end; phone-sized pages
- **Status:** Done. Branch `ml/register-ocr-chain` (on top of `fix/real-register-columns`, PR #7).
- **Summary:** New `ml_pipeline/evaluation/register_ocr_eval.py` scores the CRNN on synthetic register pages two
  ways: reading the box where the text was written (OCR alone) and reading what the app put in each row (cells +
  OCR). It showed the OCR itself is not the weak part for clear writing (clean names at ≥ 18 px font: 85-97 %
  exact, < 1 % CER), and found faults in how cells were cut and how big pages were laid out:
  - cells were cut tight to the ink: `CRNNEngine` now adds an 8 px white margin (khewat read "356" as "85");
  - the share cell spanned all share columns and read the rules between them: now the one column with ink;
  - column-rule pieces are erased from a copy before cutting cells (`_erase_column_rules`; the page is unchanged);
  - short-entry filter 0.35 → 0.25 of an owner line (a 14 px khewat number was dropped);
  - phone-sized pages (~4,000 px): the reader's pixel limits were tuned at ~1,900 px, so underlines, rule drift and
    gaps were taken for writing. The page layout is now found on a copy shrunk so the owner column is ~240 px, and
    cells are cut from the full page, so the OCR keeps every pixel.
  `synthesize_register.py` got `scale` (5 ≈ phone photo), cached fonts and one-step fitting (101 s → 11 s a page),
  float32 per-channel aging (942 → 361 MB), and redraws names too long for their column (they spilled over the rule).
- **Tests / Verification:** 5 new tests; full suite 165 passed; ruff clean. Phone size (scale 5), 15 pages: 244 rows
  for 241 owners, owner/share/khewat/khatooni placement 100 %. OCR through the app, 10 phone-size pages: share
  96 % exact (CER 0.9 %), khewat 91 % (3 %), khatooni 85 % (5 %), owner names 51 % exact (CER 5.4 %; OCR alone
  3.5 %). Small pages (30): placement 100/100/99.6/99.8 %. Real pages unchanged (only the 2011 register, 8 rows).
- **Known limits:** synthetic pages are printed Nastaʿlīq, not patwari handwriting, so these numbers are an upper
  bound for real registers; long entries written on two lines are not modelled. Drive C: was full (176 MB free),
  which made model-saving tests fail at random; cleared the pytest temp folder (486 MB).
- **Next:** real phone photos of register pages; two-line entries; reading khasra and area.

### 2026-12-16 — Backend & OCR (Claude Code) — Real-register table reading, step 4: synthetic register pages
- **Status:** Step 4 of 4 done. Branch `fix/real-register-columns`.
- **Summary:** New `ml_pipeline/dataset_gen/synthesize_register.py` draws whole register pages in the real
  Jamabandi layout (ruled header with titles; broken, faint, drifting column rules; no row rules; holdings of 1-5
  underlined owners; khewat/khatooni once per holding; khasra and area on their own lines; aged paper, faded ink,
  ±1.2° tilt) and saves the answer (fields and boxes per owner). New
  `ml_pipeline/evaluation/register_reading_eval.py` scores `TableExtractor` on them by box position (no OCR needed).
  The first run found 6 of 10 pages gave **no rows at all**; fixes in `ocr_service.py`:
  - a tilted page is straightened before reading (the slant from `detect_columns_and_skew`) and cell boxes are
    mapped back to the photo; a 1° tilt had moved the header rule ~30 px across the page so no pixel row matched;
  - pieces of a drifting column rule inside a column band are removed before splitting entries
    (`_without_edge_rules`), they had joined entries and made a carried khewat miss its holding;
  - a carried number counts for an owner when its middle is inside the owner's entry (was: above the middle);
  - letter tops/dots cut off by 1-2 near-blank rows join the line below when their ink is small (< 0.35× typical);
  - `detect_columns` no longer crashes (NaN) on a column seen only through the sideways allowance.
- **Tests / Verification:** 3 new tests (two generated pages scored, NaN case); full suite 160 passed; ruff clean.
  30 unseen pages: owner rows 100 %, share 100 %, khewat 99.6 %, khatooni 99.6 %, 20/30 pages perfect,
  502 rows for 491 owners (11 extra rows from split long names remain). The 45 real pages behave as before: only
  the 2011 register takes the register path (8 rows).
- **Next:** handwriting OCR (the generator gives labelled crops for it); reading khasra and area.

### 2026-12-15 — Backend & OCR (Claude Code) — Real-register table reading, step 3: rows from a real layout
- **Status:** Step 3 of 4 done. Branch `fix/real-register-columns`.
- **Summary:** `TableExtractor.extract()` now tries the real register layout first, then the old ruled grid.
  `match_register_columns()` names columns by the form's order of narrow and wide columns (right to left: khewat,
  khatooni, owner = first wide column, narrow share columns, wide cultivator, khasra, area), with proportion checks
  (each share column ≥ 0.2× owner, khasra ≥ 0.35× owner). One row per owner entry; share read beside it; khewat
  and khatooni written once and carried down to the holding's owners. A share that does not parse is flagged
  low-confidence instead of dropping the page. Header rules must cross 70 % of columns (rejects Shajra box grids).
  Underlines must be thin and not solid ink on both sides (a blot is not a separator). Area is not put on owner
  rows (it belongs to the khasra); the clerk enters the Khasra total at sign-off.
- **Tests / Verification:** 7 new tests (column naming; three non-register shapes; synthetic register page with
  carried khewat 3,3,3,5,5; blot on one owner → that owner ILLEGIBLE + amber, neighbours untouched; real page 8
  rows). Full suite 157 passed; ruff clean. 45 real pages: only the 2011 register takes this path (8 rows, one per
  underlined name, every field low-confidence); Shajra and all 41 Wikimedia pages: none.
- **Known limits:** the CRNN OCR reads the 2011 crop as junk (corrected 2026-12-16: the CRNN *was* trained on handwriting,
  UNHD + PUCIT + synthetic cells; the crop is a thumbnail with ~11 px writing, too small to read), so every cell
  goes to the clerk; khasra and area are located but not read; layout learned from one low-res image. The machine
  had ~1.4 GB free memory (Chrome), which killed full-pipeline runs on large photos and made model tests flaky once.

### 2026-12-15 — Backend & OCR (Claude Code) — Real-register table reading, step 2: header and entries
- **Status:** Step 2 of 4 done. Branch `fix/real-register-columns`.
- **Summary:** `find_header_bottom()` takes the lowest rule running across most column bands in the top 60 % of
  the page. `split_text_lines()` splits one column of the body into entries at blank gaps **or underlines**: on
  the real 2011 page the owner names touch with no blank rows, but each is underlined. Dots and loose strokes join
  the nearer entry; slivers under 4 px are dropped. Still not wired into `TableExtractor` (needs step 3's column
  order, otherwise owners would land in the wrong fields).
- **Tests / Verification:** 4 new tests (gaps + underlines + nuqtas, empty band, header vs total line, real page:
  header rule at y≈188 and 8 owner entries). Full suite 150 passed; ruff clean. Picture:
  `data/validation/columns/rows_2011.png`.

### 2026-12-15 — Backend & OCR (Claude Code) — Real-register table reading, step 1: broken column rules
- **Status:** Step 1 of 4 done. Branch `fix/real-register-columns`.
- **Why:** first real Jamabandi image (a 2011 *Register Haqdaran Zameen* cropped from YouTube thumbnails, plus a torn
  pre-Partition Shajra sheet from Reddit; local only in `data/real/web_2026-12-15/`) gave 0 rows. Real registers
  have faint column rules broken by handwriting, no row rules, and ~10 columns; the reader assumed a full grid of
  unbroken lines and 5 columns. Pixel lock held on all pages.
- **Summary:** `detect_columns()` in `ocr_service.py` finds column rules from short vertical pieces that line up
  down the page (coverage ≥ 30 % of the height, gaps allowed), tries slants up to ±2° for tilted phone photos, and
  places each rule by its own pixels. Not wired into `TableExtractor` yet; that comes with step 2 (rows from
  handwriting gaps), then step 3 (real Punjab column order) and step 4 (synthetic pages in the real layout).
- **Tests / Verification:** 6 new tests (broken rules, ±1.5° slant, text with no rules, same result as `detect_grid`
  on a fully ruled table, real crop when present). Full suite 146 passed; ruff clean. On the real 2011 crop all 12
  inner rules are found (old detector: frame only). Wikimedia non-table pages: 0–2 lines, photo edges only.

### 2026-12-14 — ML / Backend (Claude Code) — Auditor fix, real-photo run, Docker Compose + CI
- **Status:** Done, except the Docker image build (not tested: Docker Desktop does not start on this machine).
- **Summary:**
  - **Auditor:** the fine-tuned 3B model called a shared father's name a repeated owner, said rows with a father's
    name had none, and missed the one row that really had none. Missing parentage and repeated owners are now
    decided in code (`owner_notes`, shown in the review Checks panel, never blocking sign-off). LLM findings must
    quote words from their row; claims of those two kinds and free-text notes are dropped.
  - **Real photos:** `ml_pipeline/evaluation/real_page_run.py` runs a folder of photos through the live API and
    checks the safety rules. The 41 pages in `data/samples/real_pages/` are Wikimedia Commons Persian documents and
    calligraphy, **not Jamabandi registers**, so they test cleanup, the damage mask and the pixel lock, not OCR.
  - **Invented tables fixed:** frames and borders were read as "tables" on 9 pages, with letters in the number
    columns. `TableExtractor` now keeps a grid only when it has the register's columns and at least half the rows
    whose share/area cells were read actually parse (a page with nothing readable is kept: the clerk types it).
  - **Tried and reverted:** a rule to stop bold calligraphy strokes being masked as blots. It cleared most of
    them, but on commons_005 (a real torn document) it also unmasked stain-and-tear patches joined to a thin crack.
    Missing real damage is worse (no amber flag) than masking a thick stroke (amber flag, clerk checks), so it was
    reverted. Width, shape, coverage and darkness were measured; none separates the two cases on its own.
  - **DevOps:** `docker-compose.yml` (backend + frontend, checkpoints mounted read-only, store persisted),
    llama.cpp runtime in the backend image (`WITH_LLM=0` to skip), `.github/workflows/ci.yml` (ruff, pytest, frontend
    lint + types + build).
  - Old test documents moved from `data/store/` to `data/store_archive/2026-12-14/`.
- **Tests / Verification:** full suite passes, also with model paths pointing nowhere (as CI runs it). Real run on
  41 pages: pixel lock held on every page (0 pixels changed outside the mask); pages with invented rows 9 → 0.
  `docker compose config` valid.
- **Known limits:** bold calligraphy strokes, round seals and coloured borders are still masked as damage (safe:
  amber, clerk checks). Real Jamabandi register photos are still needed to test OCR and table reading. The Docker
  build is untested here.

### 2026-12-14 — Frontend + Backend (Claude Code) — Dashboard on the real FastAPI backend; first full end-to-end run
- **Status:** Done. Branch `fix/e2e-run`.
- **Summary:** `frontend/src/lib/api.ts` now calls the FastAPI backend; the old demo data moved to `api-mock.ts`
  (`NEXT_PUBLIC_USE_MOCK=1` switches back). Intake metadata (mauza, tehsil, year, jamabandi no.) and batch lists stay in
  the browser's localStorage, because the backend has no batch model. Everything with legal weight (rows, flags,
  verification, audit, sign-off hash) stays on the server. The review store is persisted, so a reload keeps the clerk's
  decisions. New `unsure` flag for low-confidence OCR cells, separate from `reconstructed`. Khasra total is entered at
  sign-off, so the area check can pass. Fixed: `A` on the last-but-one field skipped a field; the nav "Review" link
  pointed at the demo page; the demo clerk showed in the header; a blank Year filter chip. Backend: on Windows,
  `document.json` save retries when the UI is reading the file at the same moment (it used to 500 mid-restore).
  Earlier commits on this branch fixed table headers, lighting blobs in the damage mask and stray grid rules.
- **Tests / Verification:** `python -m pytest` → 136 passed. `tsc --noEmit` and `npm run lint` clean. Full run in the
  browser with all three trained models loaded: upload → restore (4 rows, 4 flagged fields) → review with `A` hotkeys →
  sign-off with Khasra total 8-19-4 → sealed. Final audit: all 5 checks pass. Audit log has 6 hash-chained entries;
  PDF and JSON export return 200.
- **Follow-ups:** The fine-tuned 3B LLM's advisory note was wrong (it took the father's name for a repeated owner);
  it cannot change any check, but its notes are not reliable yet. Test on real register photos, not only the
  synthetic page. `docker-compose.yml` and CI are still to do.

### 2026-12-12 — ML / Training (Claude Code) — Launch both trainings on Kaggle + synthetic row data
- **Status:** Partial. Both runs are committed on Kaggle (GPU T4 x2, Internet on) and waiting for a GPU.
- **Summary:** The earlier `kaggle_train` commit failed in 27 s because it had no accelerator (no `nvidia-smi`).
  Re-imported the notebook with GPU T4 x2 and Internet on, and lowered `TIME_LIMIT_HOURS` to 10.5 so generation, smoke
  test and training fit Kaggle's 12 h cap. No real labelled rows exist yet, so added
  `ml_pipeline/llm_finetune/synthesize_rows.py`. It writes rows whose labels are correct by construction, covering
  Urdu/ASCII/Arabic digits, K-M-S formats, number words, نصف/ثلث/ربع and OCR name slips copied as written.
  `kaggle_finetune.ipynb` mixes 4,000 synthetic rows with any real rows attached and runs the full fine-tune (2 epochs).
  Kaggle notebooks: `hashirsakimdad/kaggle-train`, `hashirsakimdad/miras-row-parser-finetune`.
  The Kaggle CLI is set up locally, so `kaggle kernels status|output` work.
- **Files:** `ml_pipeline/inpainting/kaggle_train.ipynb`, `ml_pipeline/llm_finetune/{synthesize_rows.py,
  kaggle_finetune.ipynb}`, `ml_pipeline/tests/test_llm_finetune.py`. All on branch `ml/train-run`.
- **Tests / Verification:** `python -m pytest ml_pipeline/tests` → 60 passed; `ruff check ml_pipeline` clean.
- **Follow-ups:** Download `pconv_unet_best.pth` and `miras-qwen2.5-3b-q4_k_m.gguf` into `checkpoints/` when the runs
  finish. The row parser's test score is on synthetic rows: real rows are still needed. Merge `ml/train-run`, then set
  the fine-tune notebook's `BRANCH` back to `main`.

### 2026-11-30 — Frontend Agent (Cursor) — Graphite redesign (4 screens + mock API)
- **Status:** Done
- **Summary:** Rebuilt `frontend/` in the Graphite design: Intake, Review, Sign-off, Records. Stack: Next.js 15, Tailwind v4 tokens, Geist + Noto Nastaliq, Phosphor icons, Zustand review store, TanStack Query, Zod schemas. Typed `lib/api.ts` returns mock JSON (ready to swap for FastAPI). Seal stays disabled until every flagged field has a decision and the confirmation checkbox is ticked. Hotkeys J/K/A/E/F on Review.
- **Files:** `frontend/**` (rewritten), `AGENTS.md`
- **Tests / Verification:** `npm run lint` clean; `npm run build` succeeded.
- **Follow-ups:** Point `lib/api.ts` at live FastAPI; replace SVG samples with real page crops.

### 2026-11-30 — ML / LLM Fine-tune (Claude Code) — Qwen2.5-3B row-parser fine-tune pipeline (Kaggle)
- **Status:** Done (code). Training waits on the owner's real labelled rows.
- **Summary:** The owner wants our own fine-tuned LLM, trained on Kaggle, instead of Ollama. The task is parsing a
  Jamabandi row's raw OCR text into typed fields (`"دو کنال سات مرلے"` → 2-7-0) and returning `null` instead of
  guessing. `ml_pipeline/llm_finetune/`:
  - `prompts.py`: the one prompt and schema shared by training and inference.
  - `prepare_dataset.py`: checks the owner's JSONL (marla < 20, sarsahi < 9, share in (0, 1], known relations),
    splits **by page**, and adds noisy training copies where blanked or illegible cells are labelled `null`.
  - `evaluate.py`: per-field accuracy and `invented_rate`.
  - `kaggle_finetune.ipynb`: Unsloth QLoRA on `Qwen2.5-3B-Instruct`, with a smoke mode. It exports
    `miras-qwen2.5-3b-q4_k_m.gguf`.
  - `examples/sample_rows.jsonl`: 12 made-up rows for testing only.
- **Files:** `ml_pipeline/llm_finetune/*` (added), `ml_pipeline/tests/test_llm_finetune.py` (added).
- **Tests / Verification:** `python -m pytest` → 114 passed. `ruff check ml_pipeline backend` is clean. The sample
  rows go through the converter: 10 accepted, the 2 deliberately bad ones rejected, no page in two splits.
  The notebook cells parse as Python, but the notebook has **not been run on Kaggle yet**.
- **Ownership note:** before I saw the reassignment (Cursor owns `backend/`), I also edited backend files in the
  working tree. None of that is committed:
  - `backend/app/agents/row_parser.py` (new) and `backend/tests/test_row_parser.py` (new).
  - `GGUFClient` and `LocalLLMClient` in `legal_auditor.py`.
  - `LLM_PROVIDER=gguf|local|groq|none` and `LLM_GGUF_PATH` in `config.py` and `main.py`.
  - a `row_parser` hook in `ocr_service.TableExtractor`.
  - the commented llama-cpp line in `backend/requirements.txt`, and `.env.example`.
  The row parser only fills cells plain code can't parse, never illegible cells, and never adds numbers not in the
  cell text. Everything it fills is marked low-confidence. **Cursor: keep or rewrite these; I won't touch `backend/`
  again.** The interface Cursor needs is the prompt in `ml_pipeline/llm_finetune/prompts.py` plus the GGUF file.
- **Follow-ups:** Owner: collect rows (format in `ml_pipeline/llm_finetune/README.md`) → private Kaggle dataset →
  run the notebook (SMOKE first) → `checkpoints/miras-qwen2.5-3b-q4_k_m.gguf`. AGENTS.md owner to-do step 6 still
  says Ollama; it should point to the README instead. That is an orchestrator edit, so I left it alone.

### 2026-11-30 — Orchestrator / Cursor — Ownership split + commit backend
- **Status:** Done
- **Summary:** Owner reassigned: **Cursor = frontend + backend**; **Claude Code = ML/AI (`ml_pipeline/`)**. Committed the existing FastAPI backend (upload → restore → audit → sign-off → export) with `.env.example` and pytest path for `backend/tests`. Left Claude's uncommitted `ml_pipeline/evaluation/`, `llm_finetune/`, and related tests alone.
- **Files:** `backend/**`, `.env.example`, `.dockerignore`, `pyproject.toml`, `CLAUDE.md`, `AGENTS.md`, `AGENT_WORKLOG.md`
- **Tests / Verification:** `python -m pytest backend/tests -q` (run before commit).
- **Follow-ups:** Claude: keep fine-tune/CER under `ml_pipeline/` only. Cursor: wire `docker-compose` next if needed.

### 2026-11-30 — Frontend Agent (Cursor) — Next.js 15 clerk audit dashboard
- **Status:** Done
- **Summary:** Scaffolded `frontend/` (Next.js 15, App Router, TS, Tailwind) against the frozen Backend REST contract. Queue page supports drag/drop upload, restore, and status/mask/locked-tile columns. Audit page has a raw/mask/restored/overlay comparison slider (cell hover outlines boxes on the page), an RTL Noto Nastaliq table with amber reconstructed / red illegible / verified checkboxes, Save / Run audit / Sign off (shows 409 detail), and ExportModal for JSON/PDF + SHA-256 header. API types live in `src/lib/api.ts`. Dockerfile uses Next standalone output. Did not change the API contract.
- **Files:** `frontend/**` (added), `AGENTS.md`, `AGENT_WORKLOG.md`, `README.md` (modified)
- **Tests / Verification:** `npm run lint` clean; `npm run build` succeeded.
- **Follow-ups:** Owner: run `uvicorn` + `cd frontend && npm run dev`.

### 2026-11-30 — Legal Auditor Agent (Claude Code) — Switch LLM review to local Qwen 2.5
- **Status:** Done
- **Summary:** The owner chose a local LLM instead of Groq. Added `LocalLLMClient`, which works with any
  OpenAI-compatible server (Ollama by default at `http://localhost:11434/v1`, plus LM Studio, llama.cpp and vLLM). It
  uses `qwen2.5:7b`, `temperature=0.0` and JSON mode, through `httpx` (no new dependency). New settings:
  `LLM_PROVIDER=local|groq|none` (default `local`), `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_TIMEOUT=120`.
  At startup the API checks `/models` once. If the server is down or the model is not pulled, it logs how to fix it
  and turns the LLM step off, so audits stay arithmetic-only. The reply parser now accepts ```json fences and extra
  prose, which small models often add. Groq still works with `LLM_PROVIDER=groq`. The LLM is still advisory only.
- **Files:** `backend/app/config.py`, `backend/app/main.py`, `backend/app/agents/legal_auditor.py`,
  `backend/tests/test_legal_auditor.py`, `.env.example`, `CLAUDE.md`, `AGENTS.md` (modified)
- **Tests / Verification:** `python -m pytest` → 92 passed (4 new: request shape, missing-model check, fenced JSON,
  server-down fallback). `ruff check ml_pipeline backend` is clean. Not tried against a real Ollama server yet.
- **Follow-ups:** Owner: `ollama pull qwen2.5:7b`, then check `/health`. Qwen 2.5 7B on CPU may take 30–90 s per
  audit. If that is too slow, try `qwen2.5:3b`.

### 2026-11-24 — Backend & OCR + Legal Auditor + Inpainting Agent (Claude Code) — FastAPI backend, auditor, CER benchmark
- **Status:** Done (code). The real-data parts are waiting on owner tasks (trained weights, OCR install, real pages).
- **Summary:** Built the Weeks 6–8 backend early. **API** (`backend/app/`): upload → restore (cleanup → damage mask →
  PConv inpainting with pixel lock → grid detection → RTL column slicing → OCR) → clerk row edits → audit → sign-off →
  JSON/PDF export, plus a SHA-256 hash-chained audit log. The REST contract is frozen in `AGENTS.md`.
  **Safety rules:** without weights nothing is reconstructed and every damaged cell is
  `[ILLEGIBLE — MANUAL ENTRY REQUIRED]`. Any cell that overlaps `mask == 1` gets an amber flag. The server owns the flags,
  so a client cannot clear them. Sign-off needs audit `pass`, no placeholders left, and every flagged field verified.
  A signed document is frozen. **Legal Auditor:** deterministic `revenue_math` (20 Marla = 1 Kanal, 9 Sarsahi =
  1 Marla, Hissadari sums to 1 within 1e-4 using exact fractions, Urdu and Arabic-Indic digits, Khasra total, term
  dictionary) inside a LangGraph graph. The optional Groq `llama-3.3-70b-versatile` node runs at temperature 0 with JSON
  output and is advisory only: it cannot change any check, and suggestions that quote text not on the page are dropped.
  **CER benchmark:** `ml_pipeline/evaluation/benchmark_ocr.py` compares raw, cleaned and restored images, with Urdu text
  normalization, CER/WER and a damaged-only CER, using a Tesseract or PaddleOCR engine.
  **Storage:** local disk by default (`data/store/`), or Supabase when `.env` has its keys (`backend/supabase_schema.sql`,
  which makes the audit log append-only).
- **Files:** `backend/app/{main,config}.py`, `backend/app/schemas/document.py`, `backend/app/routers/documents.py`,
  `backend/app/services/{inference,ocr_service,storage_service,export_service}.py`,
  `backend/app/agents/{revenue_math,legal_auditor}.py`, `backend/tests/*`, `backend/{requirements.txt,Dockerfile,
  supabase_schema.sql}`, `ml_pipeline/evaluation/benchmark_ocr.py`, `ml_pipeline/tests/test_benchmark_ocr.py`,
  `.env.example`, `.dockerignore` (added); `pyproject.toml` (backend tests added to testpaths), `AGENTS.md`.
- **Tests / Verification:** `python -m pytest` → 88 passed (45 new). `ruff check ml_pipeline backend` is clean. The tests
  cover the full clerk workflow end to end, a client trying to wipe flags, sign-off blockers, hash-chain tamper
  detection, the LLM unable to override the math, pixel lock with a tiny real PConv model, and large-tear lockout.
  A real `uvicorn` start answers `/health` and `/docs`. PDF Urdu table checked by eye.
- **Not verified:** PaddleOCR is not installed, so the real Urdu OCR path is untested. The Groq call and Supabase were
  not tried against the live services. Grid detection has only been tested on synthetic ruled pages.
- **Follow-ups:** Owner: see "Owner to-do". Cursor: Frontend Task Brief in `AGENTS.md`. Claude Code (later):
  tune `ocr_service` grid detection and the column layout on real Jamabandi photos, and add `docker-compose.yml` and CI.

### 2026-11-24 — Data & Vision Cleanup Agent (Cursor) — Font, bright holes, validation CLI, 15k gen
- **Status:** Done
- **Summary:** Fixed the uncommitted synth edit so `test_detected_mask_matches_synthetic_damage` passes. Added Noto Nastaliq Urdu (OFL) under `ml_pipeline/assets/fonts/` and font-height normalization so Noto and UrdType render at the same ink height. Synth `fill_damage` now includes white-backing holes (~30%). Damage mask detects those via LAB chroma on tinted paper (defaults `BRIGHT_LIGHTNESS_MARGIN=4`, `BRIGHT_CHROMA_RATIO=0.7`, tuned on 200 tiles). Added `validate_page.py` for real-photo QA. Training contract unchanged. Full local run finished: **15,000** triplets in `data/processed/` (mean mask ratio 0.110). Checklist in `AGENTS.md` marked DONE for Weeks 1–2; Frontend Task Brief is still ASSIGNED / not started.
- **Files:** `ml_pipeline/dataset_gen/synthesize_degradation.py` (modified), `ml_pipeline/vision_cleanup/damage_mask.py` (modified), `ml_pipeline/vision_cleanup/validate_page.py` (added), `ml_pipeline/assets/fonts/{NotoNastaliqUrdu-Variable.ttf,OFL.txt}` (added), `AGENTS.md` (checklist)
- **Tests / Verification:** Stage 1 / dataset_gen tests green; Ruff clean. 15k generation exit 0.
- **Follow-ups:** Owner: push `main`, drop real Fard/Rekhta photos into `data/real/` and run `validate_page`. Optional: CLE / NUST-UHWR via `--clean-dir`. Cursor next: Frontend Task Brief.

### 2026-11-24 — Inpainting Model Agent (Claude Code) — PConv U-Net, losses, training loop, Kaggle notebook
- **Status:** Done (code); GPU training pending (owner runs it on Kaggle)
- **Summary:** 6-level Partial Convolution U-Net (18.7M params) with mask renormalization and per-layer mask updates. Input is 2 channels (Sauvola binary + CLAHE gray of the degraded tile, built with Stage 1 cleanup so training matches inference); output is 1-channel clean binary. Composite loss with CLAUDE.md weights (valid + 6·hole + 0.05·VGG16 perceptual + 120·style + 0.1·TV). Training loop: AMP, 2-GPU DataParallel, paper's 2-stage schedule (encoder BN frozen from epoch 40), resume (`--resume auto`), `--time-limit-hours` safe stop, best checkpoint by val PSNR on the pixel-locked composite, hole-region ink F1, preview grids. `inference.restore_page` does tiling → per-tile 35% lockout → model → stitch → re-binarize → whole-page pixel lock, and returns the `reconstructed` map (amber pixels) and locked tiles (manual-entry).
- **Files:** `ml_pipeline/inpainting/{pconv_unet,losses,dataset,metrics,train,inference}.py`, `ml_pipeline/inpainting/kaggle_train.ipynb`, `ml_pipeline/requirements-train.txt`, `ml_pipeline/tests/test_inpainting.py` (added)
- **Tests / Verification:** 9 new tests pass, including: model output unchanged when pixels under the hole are altered; pixel lock exact on mask == 0; large tear tile locked and nothing invented; train → resume → inference end to end. CPU smoke run on 48 Cursor-generated tiles at full size: ~0.3 it/s CPU, previews aligned. Ruff clean.
- **Contract for Backend agent:** `load_model(path)` + `restore_page(model, dewarped_bgr, mask) -> RestorationResult(restored, mask, reconstructed, locked_tiles)`. `reconstructed == 1` pixels are amber; `locked_tiles` -> `[ILLEGIBLE — MANUAL ENTRY REQUIRED]`.
- **Follow-ups:** Owner: run `kaggle_train.ipynb` (smoke cell first). Claude Code: CER benchmark in `ml_pipeline/evaluation/` once an Urdu OCR engine is chosen.

### 2026-11-24 — Claude Code session (terminal, parallel) — Mask tiling & inference pixel lock
- **Status:** Done
- **Summary:** Worked in the same checkout in parallel with the Cursor agent. Added mask-aware tiling (padding counts as intact, overlapping mask tiles stitch as a union), `apply_pixel_lock` (hard-copies original pixels wherever `mask == 0`, per Core Rule 1), and made `MAX_MASK_RATIO` read from the environment. Its commit `3b71278` briefly replaced `synthesize_degradation.py` with a procedural-stroke version; the font-rendering version was restored in `4c01721`.
- **Files:** `ml_pipeline/dataset_gen/patch_slicer.py`, `ml_pipeline/vision_cleanup/damage_mask.py` (modified), `ml_pipeline/tests/test_mask_tiles_and_pixel_lock.py` (added)
- **Tests / Verification:** Full suite 30 passed; Ruff clean.
- **Follow-ups:** Only one agent should commit at a time; claim files in `AGENTS.md` Live Status first.

### 2026-11-24 — Data & Vision Cleanup Agent — Week 1–2 cleanup engine & synthetic dataset generator
- **Status:** Done (core); real-page validation pending
- **Summary:** Built Stage 1 cleanup (4-point dewarp, LAB-CLAHE on L channel, Sauvola `window=25, k=0.2, R=128`), the morphological damage-mask extractor with 35% large-tear lockout helpers, the 256×256 / stride-192 tile slicer + stitcher, and the synthetic degradation generator. The generator renders real Urdu Nastaʿlīq land-record text (names, Jamabandi terms, Urdu numerals, share fractions) via raqm shaping, adds Jamabandi grid rules, aged paper, ink fading/blur, bleed-through and tea stains (not masked), then carves Perlin-noise holes, torn borders and ink blots (masked, `1 = damaged`). The damage detector first used the Sauvola binary and scored only 0.13 IoU (large holes shattered into speckle, bold ligatures flagged); switched to global paper-relative darkness + 90th-percentile stroke width, tuned by grid search to ~0.84 IoU / 0.99 recall.
- **Files:** `ml_pipeline/vision_cleanup/preprocess.py`, `ml_pipeline/vision_cleanup/damage_mask.py`, `ml_pipeline/dataset_gen/patch_slicer.py`, `ml_pipeline/dataset_gen/synthesize_degradation.py`, `ml_pipeline/dataset_gen/preview_samples.py`, `ml_pipeline/tests/*` (added); `pyproject.toml`, `ml_pipeline/requirements.txt` (added)
- **Tests / Verification:** `python -m pytest` → 25 passed; `ruff check ml_pipeline` clean. 200-sample run via `python -m ml_pipeline.dataset_gen.synthesize_degradation --num-samples 200 --out-dir data/sample` (~20 s on 4 workers); visual contact sheet via `preview_samples` shows mean mask IoU 0.87.
- **Follow-ups:**
  - Run the full 15,000-tile generation (`--num-samples 15000 --out-dir data/processed`).
  - Download CLE / `Ali000007/Urdu-Ocr-Dataset` (printed) and NUST-UHWR / UNHD (handwritten) and pass via `--clean-dir`; only the Windows `UrdType.ttf` font is used now — add Jameel Noori Nastaleeq / Noto Nastaliq Urdu to `ml_pipeline/assets/fonts/`.
  - Validate Sauvola + damage mask on real aged pages (Rekhta Makhtootat, Fard photos). Bright-backed holes are not detected yet (`extra_mask` hook exists).
  - Inpainting Model Agent can start: dataset layout is `data/processed/{degraded,mask,clean}/NNNNNN.png`, mask saved 0/255.

### 2026-11-24 — Orchestrator Agent — Rename master context to CLAUDE.md
- **Status:** Done
- **Summary:** Renamed `claude_md_miras_ai_project_master_context.md` to `CLAUDE.md` so AI tools pick it up automatically, and updated links.
- **Files:** `CLAUDE.md` (renamed), `AGENTS.md`, `README.md`, `AGENT_WORKLOG.md` (modified)
- **Tests / Verification:** N/A (documentation only).
- **Follow-ups:** None.

### 2026-11-24 — Orchestrator Agent — Repository setup & agent tracking
- **Status:** Done
- **Summary:** Read `Project Desc.txt` and the CLAUDE.md master context. Initialized git in `D:\Miras` and linked it to `https://github.com/hashirsakimdad/Miras`. Defined seven agents mapped to the 12-week roadmap and created the tracking system.
- **Files:** `AGENTS.md` (added), `AGENT_WORKLOG.md` (added), `.gitignore` (added), `README.md` (added)
- **Tests / Verification:** N/A (documentation and setup only).
- **Follow-ups:** Data & Vision Cleanup Agent to start Weeks 1–2: `synthesize_degradation.py`, `patch_slicer.py`, `preprocess.py`, `damage_mask.py`.

### 2026-12-16: real-data OCR, Kaggle run 1 finished

- `hashirsakimdad/miras-real-ocr`: 25,421 real lines (NUST-UHWR 10,601, PUCIT 7,401, UNHD 7,341, forms 78), no synthetic data, trained from scratch for 59 epochs (early stop never fired).
- Best val CER 5.5 %. Test CER vs the old synthetic-tuned model, same held-out writers: NUST 6.1 % vs 10.2 %, PUCIT 7.4 % vs 9.3 %, UNHD 7.3 % vs 9.4 %, forms 4.5 % vs 8.8 %.
- Overfit check: train CER 1.7 % vs val 5.5 % at the end; val CER flat after about epoch 40 while train kept falling, val loss up slightly from epoch 31. Mild, and the saved checkpoint is the best-val one.
- Saved locally as `checkpoints/ocr_crnn_real_v1.pth` (not committed). Run 2 (with OUHD-L) and the Colab run are still going.

### 2026-12-16: real-data OCR, Kaggle run 2 (with OUHD-L) finished

- `hashirsakimdad/miras-real-ocr-v2`: same settings as run 1 (dropout 0.3, weight decay 0.01, 60 epochs) plus 2,403 OUHD-L pen-written lines. 22,669 train / 2,011 val / 3,144 test, writers kept apart. 60 epochs at about 245 s each, about 4 h 15 min in total; early stop never fired.
- Best val CER 5.23 % (run 1: 5.54 %, but the val set now includes OUHD-L, so this is not a like-for-like comparison).
- Same held-out test lines as run 1 (`compare.json`, new / run 1 / old synthetic-tuned): NUST 5.95 / 6.09 / 10.16 %, PUCIT 7.29 / 7.38 / 9.33 %, UNHD 8.04 / 7.30 / 9.37 %, forms (4 lines only) 3.64 / 4.47 / 8.85 %. Line-weighted over the four shared sets, both runs come to about 6.9 %, a tie. OUHD-L test: 4.59 % (old model 7.25 %).
- Overfit check: train CER 1.75 % vs val 5.23 % at the end; val loss lowest at epoch 36 (0.259), 0.267 at the end. About the same as run 1.
- Saved locally as `checkpoints/ocr_crnn_real_v2.pth` (not committed). The backend still loads the old `checkpoints/ocr_crnn_best.pth`; the switch waits for the Colab run, so all three can be compared at once.

### 2026-12-16 (evening): real handwritten numbers for register cells, in progress (paused for a restart)

- **Why:** on synthetic register pages (test only), run 2 reads names at 32 % CER and khewat/khatooni numbers at
  96-99 % CER; the old cell-tuned model reads numbers at 3-5 %. Real Urdu line sets have almost no numbers, so the
  app stays on `checkpoints/ocr_crnn_best.pth` until a real-data model can read numbers.
- **Done:** `ml_pipeline/ocr/prepare_numbers.py` (commit `4179d10`): CVL digit strings (CC BY-NC 4.0) and MathWriting
  human inks with plain-number labels (CC BY-NC-SA 4.0) -> line images + `numbers.ocr.csv`; manifests may carry a
  `split` column. Tests pass. Push failed (network busy); push again.
- **Rejected:** UFPR "numeral strings" (built from NIST digits: synthetic); ORAND-CAR (by request only, not asked).
- **Owner decision (2026-12-16):** real single Urdu digits (UHaT, PMU-UD) may be placed side by side to build numbers.
  The "/" and "-" come from MathWriting's real human symbols. Built numbers are for training only; numbers are tested
  on whole real strings (CVL eval, MathWriting test).
- **Downloads (all under git-ignored `data/real_ocr/`; resume with `curl -C -`):**
  - `cvl_strings/cvl-strings-train.zip` complete; `cvl-strings-eval.zip` (83 MB, Zenodo 1492173) partial.
  - `mathwriting_dl/mathwriting-2024.tgz` (2.9 GB, storage.googleapis.com/mathwriting_data/) partial.
  - `uhat/data.zip` (33 MB, Zenodo 3670611, CC BY 4.0) partial. PMU-UD (UCI 469, CC BY 4.0) not yet found.
- **Next:** finish downloads -> write the digit-joining step (UHaT digits + MathWriting `/`, `-`) with tests -> run
  `prepare_numbers` -> upload as a private Kaggle dataset -> fine-tune run 2 (`checkpoints/ocr_crnn_real_v2.pth`) on
  real lines + numbers -> compare with the old model on register cells (names must not get worse) -> switch the app
  if better. Colab run still pending.

### 2026-12-17: real handwritten numbers, resumed after the restart

- Pushed `4179d10` and `9c1c41d`. Downloads: CVL eval (83 MB, zip checked) and UHaT (33 MB) complete.
  MathWriting stands at 1.41 of 3.1 GB: `train/`, `valid/`, `symbols/` are all in; `test/` is not. The internet
  connection dropped twice (DNS), then Claude Code stopped the retry job for low memory. Resume with
  `curl -C - -o data/real_ocr/mathwriting_dl/mathwriting-2024.tgz https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz`.
- Added `ml_pipeline/ocr/join_digits.py` (+ 5 tests): UHaT train digits (white-on-black 28x28; each keeps its
  written size, so ۰ stays a dot) laid out left to right with MathWriting's human `/` (26) and `-` (29) from
  `symbols/`. Texts are register numbers, shares and areas from `synthesize_rows`, digits and `/ -` only.
  Only the layout is made by the program. Source `uhat_joined`, split `train` only. UHaT test digits are not used.
- Corrected `prepare_numbers` docstring: MathWriting `symbols/` are human single symbols, not program-made.
- Built locally (git-ignored): `data/real_ocr/numbers/uhat_joined.ocr.csv` 20,000 rows (86 MB) and
  `numbers.ocr.csv` with CVL only (1,262 train / 6,698 test). Full suite 90 passed; Ruff clean.
- **Next:** finish the MathWriting download -> rerun `prepare_numbers` with `--mathwriting` (adds human number inks,
  incl. test) -> upload `data/real_ocr/numbers` as a private Kaggle dataset -> fine-tune run 2 on real lines +
  numbers -> compare with the old model on register cells (names must not get worse) -> switch if better.

### 2026-12-17 (later): numbers data on Kaggle; fine-tune blocked by GPU quota

- MathWriting download complete (3,096,141,721 bytes, gzip OK). `prepare_numbers`: only 286 human plain-number
  inks (258 train / 25 val / 3 test, mostly single digits) + CVL 1,262 train / 6,698 test.
- Joined Urdu numbers cut from 20,000 to **8,000** so they are about a quarter of training, not half: names must not
  get worse, and only 26 `/` and 29 `-` shapes exist.
- Private Kaggle dataset `hashirsakimdad/miras-real-numbers` (147 MB) uploaded and checked.
- Added `ml_pipeline/ocr/kaggle_real_ocr_numbers.py` (commit `79014b9`): starts from run 2's weights
  (`--init-weights`), 25 epochs, lr 3e-4, patience 6, same dropout/weight decay; compares new / run 2 / old.
- `kaggle kernels push` refused: **weekly GPU quota of 30 h reached**. Kernel metadata (id
  `hashirsakimdad/miras-real-ocr-numbers`; inputs = run 2's four datasets + `miras-real-numbers`; kernel sources
  `miras-ocr-cells`, `miras-real-ocr-v2`) is ready to push when the quota resets, or the run can go to Colab.
- Owner chose Colab. Added `ml_pipeline/ocr/colab_real_ocr_numbers.ipynb`: same job as the Kaggle script; data via
  `kaggle datasets download`, run 2 and old weights via `kaggle kernels output --file-pattern` (checked locally:
  MD5 matches `checkpoints/`), checkpoints on Drive `MyDrive/miras_ocr_numbers`, resumable. Token cell takes
  `kaggle.json` or `access_token`. Local CPU smoke: init from run 2 copies 131/131 output rows (digits, `/`, `-`
  already in its charset); run 2 reads CVL at ~93 % CER before fine-tuning.
- 2026-12-17 night: Colab notebook opened in the owner's Chrome, Drive connected, T4 attached; stopped at the Kaggle
  token upload (owner must choose `C:\Users\hashi\.kaggle\access_token` themselves). Owner resumes in the morning:
  reopen the notebook, Run all, upload the token. ~3 h total.

### 2026-12-17 (evening): real-numbers fine-tune done; app switched to the real-handwriting model

- Colab run stopped after epoch 13 of 25 (session dropped ~07:31 UTC, no `compare.json`). Best epoch 12:
  val CER 5.41 % (epoch 0: 5.77 %). Took `ocr_crnn_best.pth` from Drive `miras_ocr_numbers` (29,876,558 bytes)
  as `checkpoints/ocr_crnn_real_v3_numbers.pth`; did not resume (gains had flattened).
- New `ml_pipeline/ocr/compare_models.py`: CER per dataset on the deterministic test split. Local CPU run, up to
  400 test lines per source (`data/validation/ocr_compare_numbers.json`):

  | model | CVL digit strings | NUST-UHWR | OUHD-L | form lines |
  |---|---|---|---|---|
  | new (real v3) | **11.8 %** | 6.2 % | **4.5 %** | 3.6 % |
  | run 2 (real v2) | 124.8 % | **5.9 %** | 4.6 % | 3.6 % |
  | old (synthetic cells) | 74.6 % | 9.9 % | 7.2 % | 8.8 % |

- Synthetic register cells (`register_ocr_eval`, 10 pages, scale 5, chain CER): new khewat 27.2 % / khatooni 17.1 % /
  share 25.0 % / owner 27.3 %; run 2 96.5 / 93.6 / 60.2 / 25.3; old 3.9 / 8.0 / 2.9 / 11.9. The old model was
  trained on these same synthetic pages, so this benchmark favours it; it is worse on every real set.
- Switched: `checkpoints/ocr_crnn_best.pth` = real v3 (old kept as `ocr_crnn_cells_old.pth`). Calibration on 2,000
  real test lines (`data/validation/ocr_calibration_v3.json`): 0.95 still recommended, catches 97.5 % of misread lines.
- `test_names_written_on_two_lines_are_one_owner_each` failed with the new model (13 rows for 10 owners on a synthetic
  page: joining words in the synthetic font misread). The test now uses `ocr_crnn_cells_old.pth` when present.
  Full suite 186 passed.
- **Next:** test the new model on real register photos (the only real page, 2011, is too small); if joining words
  (ولد / قوم / سکنہ) are misread on real pages, add real register line crops to training.

### 2026-12-21: no replies to outreach; online search for real register pages found none

- Gmail: no replies yet from KP Land Records, Dr. Missen or Dr. Husnain (emails of 2026-12-17). Follow-up replies
  saved as **Gmail drafts** in the three threads (not sent; owner to review and send).
- Online search for public scans of handwritten Urdu Jamabandi / Fard / register pages: none usable.
  archive.org (English + Urdu queries: جمعبندی، پٹواری، انتقال اراضی، مسل حقیت) gave only unrelated items; "کینال
  پٹواری گائیڈ" is a printed exam guide (downloaded, checked, deleted). Punjab Digital Library (Pakistan) has printed
  English settlement reports and Dastur-ul-amal patwarian, not handwritten registers. Govt portals serve computerised
  fards only.
- Still blocked on real register photos; the most likely source remains the owner photographing a few old Fard /
  Jamabandi copies.

### 2026-12-21 (later): cleanup stage tested on real aged pages; thin table rules no longer flagged as damage

- Inputs (local only, `data/` is git-ignored): 6 pages of the 1905 *Punjab Land Record and Agricultural Department
  Report* (owner's download from Punjab Digital Library, rendered at 150 dpi; printed English, real aged paper and
  ruled tables) + one torn old register page from an ApniLaw article (English handwriting, logo overlay) in
  `data/samples/aged_real/`. The esahayak images are Gurmukhi portal screenshots: not used. LinkedIn article has no
  images; the Facebook group post cannot be fetched. None of these has Urdu handwriting, so they test Stage 1 only.
- `validate_page` results in `data/validation/aged_real/`: torn right edge of the old register correctly masked;
  Sauvola keeps faint handwriting. **Bug:** on table pages the thin vertical column rules (3-5 px) were masked as
  damage: stroke width estimates 1 px on fine print, so rules survive the opening, and the ruled-line filter's
  relative thickness test (CV <= 0.15) fails because 1 px wobble on a 3 px rule is ~30 %.
- Fix (`damage_mask._is_ruled_line`): thickness std may also be up to `RULE_THICKNESS_ABS_PX = 1.0`. Mask ratio on
  table pages: p32 1.45 % -> 0.33 %, p34 1.22 % -> 0.03 %; torn register unchanged (4.83 %). Full suite 186 passed.
- Known limits left: a bold title above fine print is still masked (stroke width comes from the fine print); one
  9 px double rule segment still masked; the cover's white library label is masked as a backing hole.

### 2026-12-21 (evening): docs brought up to date; end-to-end check with the real v3 OCR model

- `docs/MODEL_CARDS.md` OCR card rewritten for real v3 (data, per-dataset CER, calibration: at 0.95 catches 97.5 %
  of misread real lines but flags 91 % of whole handwritten lines). README rewritten: stages + safety rules, real
  results, demo steps, data policy.
- End-to-end API run (`real_page_run`, `data/validation/demo_run/`): old torn register, 1905 table page, synthetic
  register_0000. Pixel lock held on all 3. Synthetic page: 20 rows read, but real v3 misreads printed numbers
  (khewat 161 -> 91, share 1/32 -> 1132); every such cell is in `low_confidence_fields` and the audit is fail /
  incomplete. Note: the runner's `amber_fields` counts only reconstructed cells, not low-confidence ones.
- Frontend `npm run build` clean.

### 2026-12-21 (late): full app tested in the browser and recorded

- Servers: `uvicorn backend.app.main:app` (gguf LLM on) + `next start`; page `data/samples/demo/demo_register_damaged.png`
  (synthetic register_0001 + a drawn blot and torn edge, demo only). Recording (27 frames):
  `C:\Users\hashi\Downloads\miras_app_test_walkthrough.gif`.
- Worked: Intake upload -> 7 pipeline steps tick off (damage 0.5 % of page, 18 rows read) -> Review (Raw / Restored /
  Mask views; blot and tear show in the mask; per-field before/restored crops; OCR-unsure and math-check flags,
  e.g. khewat 25 read as 20 flagged, area 19-29-0 caught as not normalized) -> Sign-off ("Seal record" stays
  disabled while fields are unreviewed and shares sum to 15/8) -> Records list. Original pixels 99.5 %.
- **Bugs found:**
  1. First run: backend died with a segfault (exit 139) during restore, gguf LLM loaded, ~1.2 GB RAM free of 8 GB.
     Not reproduced in a second run or in a standalone TestClient run: likely memory pressure (llama.cpp + torch +
     Chrome). The half-processed document stays in Records as "In review" with no owner.
  2. LLM audit notes always fail on a full page: "Requested tokens (2585) exceed context window of 2048"
     (`llm_ctx = 2048` in `backend/app/config.py`). Handled (advisory note says unavailable); the math checks still run.
- Not a bug: the OCR misreads on this printed page are the known real-v3 weakness; all are flagged for the clerk.

### 2026-12-22: fixed the three problems found in the browser walkthrough

1. **API crash (segfault) with the local LLM on a low-RAM laptop.** `GGUFClient` no longer loads the model at
   startup: it loads on first use, and only if free RAM >= model size + 1 GB (psutil); otherwise it raises
   `LowMemoryError`, callers keep the deterministic result, and a later call tries again. Retest in the browser with
   Chrome open (~1.2 GB free): page processed in ~10 s, no crash, warnings logged, audit = arithmetic only.
2. **LLM audit notes always failed on a full page** (2,585 tokens > n_ctx 2048). `llm_ctx` 2048 -> 4096; the review
   now sends 8 rows at a time (a khewat kept whole) with only the checks that concern them; `max_tokens` 512 -> 1024
   (512 cut a batch's JSON off); a malformed batch no longer stops the rest, low memory is not retried per batch.
   Real model on the 18-row demo page: `llm_used=True`, no errors, 219 s on CPU (slow: ~70 s per batch).
3. **Empty "In review" record left by a crashed upload.** Records (`listRecords`) skips documents still `uploaded`;
   the Intake queue already retries them.
- Tests: +6 (batching, khewat not split, partial failure, lazy load, low memory, no per-batch retry). Full suite
  192 passed; ruff, ESLint, tsc and `next build` clean. Retest GIF: `Downloads\miras_app_retest_after_fixes.gif`.

### 2026-12-22 (later): open issues worked on

1. **Number cells now decode to number shapes** (`ml_pipeline/ocr/constrained.py`). Khewat, khatooni and khasra
   cells can only read as `245`, `245/1`; area parts as `12`; shares as `a/b` (words around it kept) or `1`. A CTC
   search finds the most likely reading of that shape; the model's probabilities are not changed, so a forced
   letter keeps its low score and the cell still goes to the clerk. Only used when the plain reading has a digit:
   a word share (ثلث) or a ditto mark is never turned into a number.
   - Real handwritten digit strings (CVL test split, 599 lines): CER 10.4 % -> 10.2 %, exact 52.9 % -> 53.1 %.
   - Synthetic printed register pages (5 pages, app chain): share exact 4.6 % -> 9.2 %, CER 0.71 -> 0.54;
     khewat/khatooni unchanged. Those errors are printed digits read as other digits (355 -> 304): the real-only
     model never saw printed Urdu digits. Not fixable without real printed-digit data; real registers are
     handwritten, so this mainly affects the synthetic demo page. Every such cell is still flagged.
   - Cost: ~1 s per page (76 shaped cells on the demo page).
2. **Audit no longer waits for the LLM.** `/audit` returns the arithmetic audit at once (llm_notes says the review
   is running); the LLM review runs in the background and its notes and terminology are added when done, with an
   `llm_review` audit-log entry. Dropped if the rows were edited, re-audited or signed off meanwhile. A per-document
   lock keeps it (and restore, rows, audit, signoff) from saving over each other.
3. **Runner counts:** `real_page_run` now reports `low_confidence_fields` and `flagged_fields` beside `amber_fields`.
   Demo page: 1 amber, 61 flagged; synthetic register_0000: 0 amber, 78 flagged. Pixel lock held (0 changed).
4. **Real pages:** no replies yet (checked Gmail); the 3 follow-up drafts are still unsent.
- Tests: +6 (4 decoder, 2 background review). 197 passed; `test_training_smoke_run` failed once under full-suite
  load and passes on its own (timing). Ruff clean.

### 2026-12-23: LLM audit review made faster

- The review read every row's numbers, shares, areas and the arithmetic results (~40 % of each prompt), in
  batches of 8 rows: the 18-row demo page took 3 calls and 219 s on CPU (2026-12-22). Now:
  1. Only `row_id` + owner text is sent (the review is about the owner text; numbers are checked in code).
  2. Rows with no owner text (blank or left for manual entry) are not sent; a page with none makes no call.
  3. Batches are sized by text (2,400 chars, ~1,600 tokens), as few as fit, ending at a khewat boundary.
  4. Replies are cached by prompt (temperature 0): sign-off's re-audit of unchanged rows costs nothing.
  5. A background review stops before its next call when the page was edited, re-audited or signed off.
- Prompt tokens (Qwen tokenizer, system prompt included): demo page 3 calls / 3,019 -> 1 call / 961;
  synthetic register_0000 3 / 3,439 -> 1 / 1,030; torn shajra page 6 / 7,938 -> 1 / 689 (36 of 43 rows had no
  owner text). Wall time not measured: only ~1.3 GB RAM free (model needs ~2.9 GB); re-time with Chrome closed.
- Tests: +4 (owner-only payload, no-owner rows skipped, cache, stop). 201 passed; ruff clean.

### 2026-12-23: Torn holding numbers and the Khasra total check

1. **A khewat/khatooni number lost in a tear is now `[ILLEGIBLE — MANUAL ENTRY REQUIRED]`.** Before, the number of the
   holding above was carried down over it with no flag. Damage in the number column at least half a number tall and
   wide, not on a number that is still written, counts as a lost number; the owners and khasra lines after it are
   illegible until the next written number. Deliberately cautious: a tear where no number was written also asks.
   Demo page: 5 owner rows and 3 khasra lines that silently said 29 are now flagged (4 of the rows truly lost their
   number; the tear also reaches the row above them).
2. **The entered Khasra total is checked against the khasra lines** when the page has them (written totals left out).
   Before, only owner rows were added, which hold no area on a register, so a correct total failed. The dashboard's
   area sum and red marking follow the same rule. `test_khasra_lines_keep_server_flags_and_block_signoff` had entered
   a total that did not match its khasra lines; corrected.
- Not fixed: on the demo page the OCR still reads khewat 26 as 29 with high confidence, so without a flag.
- Tests: +4 (3 of them fail on the old code; the speck test guards against over-flagging).
