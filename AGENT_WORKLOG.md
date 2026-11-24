# AGENT_WORKLOG.md — Miras-AI Agent Work Log

Append-only history of everything each agent has done. Newest entries go at the **top**.
Agent roles and live status are in [`AGENTS.md`](./AGENTS.md).

## Entry Template

```markdown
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
| Data & Vision Cleanup Agent | 2 | 2026-11-24 |
| Inpainting Model Agent | 1 | 2026-11-24 |
| Backend & OCR Agent | 0 | — |
| Legal Auditor Agent | 0 | — |
| Frontend Agent | 0 | — |
| DevOps & QA Agent | 0 | — |

---

## Log

### 2026-11-24 — Data & Vision Cleanup Agent (Cursor) — Font, bright holes, validation CLI, 15k gen
- **Status:** Done (code); 15,000-tile generation running locally to `data/processed/`
- **Summary:** Fixed the uncommitted synth edit so `test_detected_mask_matches_synthetic_damage` passes. Added Noto Nastaliq Urdu (OFL) under `ml_pipeline/assets/fonts/` and font-height normalization so Noto and UrdType render at the same ink height. Synth `fill_damage` now includes white-backing holes (~30%). Damage mask detects those via LAB chroma on tinted paper (defaults `BRIGHT_LIGHTNESS_MARGIN=4`, `BRIGHT_CHROMA_RATIO=0.7`, tuned on 200 tiles). Added `validate_page.py` for real-photo QA. Training contract unchanged.
- **Files:** `ml_pipeline/dataset_gen/synthesize_degradation.py` (modified), `ml_pipeline/vision_cleanup/damage_mask.py` (modified), `ml_pipeline/vision_cleanup/validate_page.py` (added), `ml_pipeline/assets/fonts/{NotoNastaliqUrdu-Variable.ttf,OFL.txt}` (added)
- **Tests / Verification:** `python -m pytest` → 41 passed; `ruff check ml_pipeline` clean. Smoke: `validate_page` on a sample tile.
- **Follow-ups:** Owner: drop real Fard/Rekhta photos into a folder and run `python -m ml_pipeline.vision_cleanup.validate_page <photo>`. Owner/Claude: train on `data/processed` once the 15k run finishes. Optional: add CLE / NUST-UHWR via `--clean-dir`.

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
