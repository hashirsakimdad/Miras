# Miras-AI model cards

One card per trained model: what it is, what it was trained on, how it scored on data it never saw, and where it
is weak. Weights live in `checkpoints/` (git-ignored) and in Google Drive `Miras/checkpoints/`; the training
notebooks are in `ml_pipeline/*/kaggle_*.ipynb`. Re-measure and update a card whenever its model is retrained.

---

## 1. Urdu line OCR — `checkpoints/ocr_crnn_best.pth`

| | |
|---|---|
| Architecture | CRNN: VGG-style CNN (64-px line height) → 2-layer BiLSTM (256) → CTC, 142 characters |
| Code | `ml_pipeline/ocr/` (`train.py`, `recognizer.py`, `calibrate.py`); served by `backend/app/services/ocr_service.py` |
| Training data | UNHD + PUCIT-OHUL handwriting, UrduOCR printed lines: 21,261 train / 1,202 val / 2,342 test lines |
| Split | Writer-disjoint: no test writer appears in training |
| Training | 40 epochs on Kaggle T4 ×2, best validation CER 3.80% |
| Number order | `logical` (trained before the reading-order fix; see limitations) |

**Held-out test results**

| Test set | Lines | Character accuracy | Word accuracy |
|---|---|---|---|
| PUCIT handwritten | 1,513 | 91.5% | 70.3% |
| UNHD handwritten | 313 | 90.8% | 76.7% |
| UrduOCR printed | 516 | 99.4% | 96.5% |

**Amber flag (confidence = lowest per-letter peak probability).** Calibrated on the 2,342 test lines
(`ocr_calibration.json`): at `OCR_MIN_CONFIDENCE = 0.95` the flag catches **95.5%** of misread lines, and 84.4%
of flagged lines really are wrong. 0.80 caught only 85.6%.

**Limitations**
- Trained on full sentences. On 40 synthetic register cells it scored **47% character error**: names are mostly
  right, but numbers and fractions (`914`, `1/16`) often fail. Every one of those cells was below 0.95, so all went
  amber. A fine-tune on 30,000 synthetic register cells, with numbers in reading order, is running
  (`ml_pipeline/ocr/synth_cells.py`, Kaggle `miras-ocr-cells`).
- Multi-digit numbers were trained in writing order while the model reads right-to-left, which CTC cannot reorder.
  Fixed for new checkpoints (`number_order: reading`).
- No real Patwari register handwriting yet. Clerk-typed cells (`*.ocr.csv`) are the most valuable next data.

---

## 2. Row parser LLM — `checkpoints/miras-qwen2.5-3b-q4_k_m.gguf`

| | |
|---|---|
| Base | Qwen2.5-3B-Instruct, LoRA fine-tune, exported to GGUF Q4_K_M (1.93 GB) |
| Code | `ml_pipeline/llm_finetune/`; served by `backend/app/agents/row_parser.py` via llama-cpp-python |
| Task | Turn one OCR'd Jamabandi row into JSON: khewat, khatooni, owner (name / relation / parent / qaum / sakin), share, area |
| Training data | Synthetic rows (`synthesize_rows.py`): Urdu / Arabic-Indic / ASCII digits, areas in words, dashed or shorthand, shares as fractions or نصف / ثلث / ربع, OCR letter slips in names |

**Held-out test results (300 synthetic rows)**

| Measure | Score |
|---|---|
| Valid JSON | 100% |
| Rows exactly right | 99.7% (299 / 300) |
| Khewat, khatooni, share, area | 100% each |
| Owner name, relation | 99.7% |
| Parent, qaum, sakin | 100% |
| **Invented values** | **0%** |

On this laptop's CPU (Windows, 4 threads, ~1 GB free RAM) it loads in 5 s and takes about 30 s per row; a
5-row check was 5 / 5 correct, including `انیس کنال ایک مرلے` → 19 kanal 1 marla and `ربع` → 1/4.

**Safeguards.** The backend only calls it for fields the deterministic parsers could not read, rejects any reply
that contains a number not present in the OCR text, and marks every field it filled as low-confidence (amber).
It can never override the arithmetic audit.

**Limitations.** All test rows are synthetic, so expect lower scores on real registers. 20–50 real rows typed by a
clerk would give the first honest measurement.

---

## 3. Damage inpainting — `checkpoints/pconv_unet_best.pth`

| | |
|---|---|
| Architecture | 6-level Partial-Convolution U-Net, loss L_valid + 6 L_hole + 0.05 L_perc + 120 L_style + 0.1 L_tv |
| Code | `ml_pipeline/inpainting/`; served by `backend/app/services/inference.py` with the pixel lock |
| Training data | 15,000 256×256 triplets: real UNHD / PUCIT handwriting and Noto Nastaliq text, synthetic stains, fading, holes and tears |

**Status: training (Kaggle `kaggle_train` v5).** The first run (v3) never trained: the style loss's Gram matrix
overflowed fp16 under mixed precision, every loss was NaN and the grad scaler skipped every step. Fixed in
`losses.py` (Gram in float32) with a guard in `train.py` that stops a run instead of silently skipping steps.

Results to fill in when it finishes: validation PSNR / SSIM / hole-ink F1; OCR character error on damaged held-out
lines for raw vs cleaned vs restored (`benchmark_ocr.py --engine crnn`, `make_damaged_lines.py`); pixel-lock check
(pixels changed outside the mask must be 0).
