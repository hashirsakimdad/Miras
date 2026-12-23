# Miras-AI

Automated Legacy Land Record Recovery & Verification System for Pakistan's revenue offices.
Restores damaged Urdu Nastaʿlīq Patwari register pages, extracts structured Jamabandi records,
audits land-share arithmetic, and flags every AI-reconstructed or uncertain field for clerk sign-off.

- Project description: [`Project Desc.txt`](./Project%20Desc.txt)
- Master engineering context: [`CLAUDE.md`](./CLAUDE.md)
- Model cards (what each model was trained on and how it scores): [`docs/MODEL_CARDS.md`](./docs/MODEL_CARDS.md)
- Agent work history: [`AGENT_WORKLOG.md`](./AGENT_WORKLOG.md)

## What it does

| Stage | How | Safety rule it enforces |
|---|---|---|
| 1. Cleanup | 4-point dewarp, LAB-CLAHE, Sauvola binarization | — |
| 2. Damage mask | Morphological blob finder (tears, holes, blots; skips ink, table rules, soft shadows) | Tiles over 35 % damage → `[ILLEGIBLE — MANUAL ENTRY REQUIRED]` |
| 3. Inpainting | Partial-Convolution U-Net, 256×256 tiles | Pixels outside the mask are copied back unchanged (pixel lock) |
| 4. OCR | Register column slicer + CRNN trained on **real** Urdu handwriting and real handwritten numbers | Low-confidence cells are flagged amber |
| 5. Audit | Deterministic share-sum and Kanal / Marla / Sarsahi checks; local LLM only adds notes | Page cannot pass with a wrong or unreadable share |
| 6. Review | Next.js dashboard: before/after slider, amber cells, RTL Urdu editing, SHA-256 signed export | Clerk signs off every page |

## Current results (real data only)

OCR character error on held-out real test sets (lower is better):

| Test set | Model in use (real v3) | Earlier model (synthetic register cells) |
|---|---|---|
| Handwritten digit strings (CVL) | **11.8 %** | 74.6 % |
| NUST-UHWR handwritten lines | **6.2 %** | 9.9 % |
| OUHD-L handwritten lines | **4.5 %** | 7.2 % |

- Pixel lock: 0 pixels changed outside the damage mask on every page tested.
- Cleanup and damage mask checked on real aged scans (1905 Punjab Land Record report, an old torn register page):
  torn edges are masked, thin table rules are not (a bold printed title still is: a known limit).
- **Not yet tested on a real handwritten Patwari register page** — none has been obtained so far. On the built-in
  sample page (printed, computer-made) the real-handwriting model misreads many numbers; every such cell is flagged
  amber and the audit refuses to pass the page, which is the intended safe behaviour.

## Quick start

```bash
pip install -r ml_pipeline/requirements.txt
python -m pytest                      # 186 tests

# Clean a real page photo: dewarp, normalize, binarize, damage mask, contact sheet
python -m ml_pipeline.vision_cleanup.validate_page page.jpg --out-dir data/validation

# Run a folder of page photos through the whole API (upload -> restore -> audit) and check the safety rules
python -m ml_pipeline.evaluation.real_page_run data/samples/real_pages --out data/validation/real_run

# Compare OCR models per dataset
python -m ml_pipeline.ocr.compare_models --help
```

Model weights live in `checkpoints/` (git-ignored; see the model cards for where to get them).

## Demo (clerk workflow)

```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --port 8000     # API
cd frontend && npm install && npm run dev             # dashboard on http://localhost:3000
```

1. **Intake** — upload a register page photo.
2. **Review** — drag the slider between raw, damage mask and restored page; amber cells are AI-redrawn or
   low-confidence; edit Urdu text right-to-left.
3. **Audit** — share sums and Kanal / Marla / Sarsahi totals are checked; failures point to the rows involved.
4. **Sign-off & export** — the clerk signs; PDF / JSON export carries a SHA-256 hash and the audit log.

### Or run everything with Docker

Needs Docker Desktop running and about 6 GB of free disk space (the images take 3.3 GB, plus build cache).

```bash
docker compose up --build -d      # first build downloads several hundred MB; later starts reuse it
docker compose ps                 # both services should say "healthy"
docker compose logs -f backend    # shows which models were found
docker compose down               # stop; documents stay in data/store
```

Dashboard: http://localhost:3000, API: http://localhost:8000/docs (reachable from this computer only: the API has no
login).

- Model files are read from `checkpoints/`; missing ones are skipped with a warning.
- Settings are optional: copy `.env.example` to `.env`.
- The fine-tuned LLM needs about 3 GB of free RAM inside Docker; with less, audits use the arithmetic checks only.
  To leave it out of the image: `docker compose build --build-arg WITH_LLM=0`.

## Data policy

Models are trained only on real data found online (handwriting and number datasets listed in the model cards).
Synthetic pages are used for tests only. Real register photos received from offices or individuals stay under
`data/` (git-ignored) and are never published.
