# Miras-AI model cards

One card per trained model: what it is, what it was trained on, how it scored on data it never saw, and where it
is weak. Weights live in `checkpoints/` (git-ignored) and in Google Drive `Miras/checkpoints/`; the training
notebooks are in `ml_pipeline/*/kaggle_*.ipynb`. Re-measure and update a card whenever its model is retrained.

---

## 1. Urdu OCR — `checkpoints/ocr_crnn_best.pth` (real v3, real handwriting + real numbers)

| | |
|---|---|
| Architecture | CRNN: VGG-style CNN (64-px line height) → 2-layer BiLSTM (256) → CTC |
| Code | `ml_pipeline/ocr/` (`train.py`, `recognizer.py`, `calibrate.py`, `compare_models.py`); served by `backend/app/services/ocr_service.py` |
| Training data | **Real data only.** Handwritten lines: NUST-UHWR, PUCIT-OHUL, UNHD, OUHD-L, 78 real form lines (22,669 train / 2,011 val / 3,144 test). Numbers: CVL handwritten digit strings, MathWriting human `/` and `-`, real UHaT Urdu digits placed side by side (training only) |
| Split | Writer-disjoint; numbers are tested only on whole real strings (CVL eval set) |
| Training | Run 2: 60 epochs from scratch on real lines (Kaggle T4). v3: fine-tuned from run 2 on lines + numbers (Colab T4), best epoch 12 of 13, val CER 5.41% |
| Previous models | `ocr_crnn_real_v2.pth` (run 2), `ocr_crnn_cells_old.pth` (trained with synthetic register cells); rename one to `ocr_crnn_best.pth` to switch back |

**Held-out test results (character error; lower is better; up to 400 test lines per source, `data/validation/ocr_compare_numbers.json`)**

| Test set | **real v3 (in use)** | run 2 (real lines only) | old (synthetic cells) |
|---|---|---|---|
| CVL handwritten digit strings | **11.8%** | 124.8% | 74.6% |
| NUST-UHWR handwritten lines | 6.2% | **5.9%** | 9.9% |
| OUHD-L handwritten lines | **4.5%** | 4.6% | 7.2% |
| Real form lines | 3.6% | 3.6% | 8.8% |

The old model still wins on synthetic register pages (it was trained on those same pages), and loses on every real set.

**Amber flag (confidence = lowest per-letter peak probability).** Calibrated on 2,000 real test lines
(`data/validation/ocr_calibration_v3.json`): at `OCR_MIN_CONFIDENCE = 0.95` the flag catches **97.5%** of misread
lines, and 77% of flagged lines really are wrong. Because these are whole handwritten sentences (72% contain at
least one error), 91% of lines are flagged; register cells are much shorter, so far fewer are expected to be.

**Limitations**
- Not yet tested on a real Patwari register page: none has been obtained (requests sent to KP Land Records and the
  IUB handwriting-collection authors). Joining words in owner details (ولد / قوم / سکنہ) are the expected weak spot.
- Numbers were learned from Latin-digit strings (CVL) and single Urdu digits; real Patwari number styles are untested.

---|---|
| Architecture | CRNN: VGG-style CNN (64-px line height) → 2-layer BiLSTM (256) → CTC, 142 characters |
| Code | `ml_pipeline/ocr/` (`train.py`, `synth_cells.py`, `recognizer.py`, `calibrate.py`); served by `backend/app/services/ocr_service.py` |
| Training data | UNHD + PUCIT-OHUL handwriting, UrduOCR printed lines, 30,000 synthetic register cells: 47,211 train / 1,500 val / 4,192 test |
| Split | Writer-disjoint for handwriting; synthetic cells split by 50-cell page |
| Training | v1: 40 epochs from scratch (Kaggle T4 ×2). v2: 12 epochs fine-tuned from v1 on lines + cells, numbers in reading order; best validation CER 2.01% |
| Rollback | v1 is kept as `checkpoints/ocr_crnn_v1.pth`; rename it to `ocr_crnn_best.pth` to switch back |

**Held-out test results (character error; lower is better)**

| Test set | Lines | v1 | **v2 (in use)** | v2 word error |
|---|---|---|---|---|
| Synthetic register cells | 1,850 | 92% of cells misread | **0.9%** (4.3% of cells with any error) | 2.1% |
| UrduOCR printed | 516 | 0.63% | **0.54%** | 3.4% |
| PUCIT handwritten | 1,513 | **8.49%** | 8.85% | 30.8% |
| UNHD handwritten | 313 | **9.20%** | 9.52% | 24.4% |

v2 is in use because the app reads register cells: v1 misread most numbers and fractions (`914`, `1/16` → `177`),
the fields that matter most. The cost is about 0.3 points of character error on full handwritten sentences.

**Amber flag (confidence = lowest per-letter peak probability).** Calibrated on all 4,192 test lines and cells
(`calib_new.json`): at `OCR_MIN_CONFIDENCE = 0.95` the flag catches **95.2%** of misread lines and cells; 78.5%
of flagged ones really are wrong, and 52% of everything is flagged (v1 flagged 88%).

**Limitations**
- The register cells are printed Nastaʿlīq on synthetic aged paper, so they teach cell formats, not Patwari
  handwriting. On handwritten sentences, about 3 in 4 lines still contain at least one error; those are flagged.
- No real register handwriting yet. Clerk-typed cells (`*.ocr.csv` with `image,text`) are the most valuable next
  data and plug straight into `train.py --init-weights`.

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

Trained 22 epochs on Kaggle T4 ×2 (`kaggle_train` v5, 8.9 h after 2.5 h of data generation; batch 16, lr 2e-4,
mixed precision). The best checkpoint is chosen by validation PSNR (740 held-out tiles):

| Epoch | Val loss | PSNR | SSIM | Hole-ink F1 |
|---|---|---|---|---|
| 0 | 8.23 | 22.69 dB | 0.942 | 0.053 |
| 10 | 4.27 | 23.90 dB | 0.945 | 0.122 |
| **20 (in use)** | 4.61 | **24.46 dB** | **0.947** | 0.113 |
| best F1 (19) | 4.84 | 23.77 dB | 0.946 | 0.135 |

**Pixel lock verified.** On this laptop's CPU a damaged register line restores in about 1 s and 0 pixels outside the
damage mask differ from the cleaned page. Every pixel the model draws is inside the mask, and the UI shows it amber.

**Limitations**
- Stroke reconstruction is weak: hole-ink F1 about 0.12 means only a small share of missing ink is redrawn correctly.
  The model is good at clearing stains and filling holes with paper, not at inventing lost Nastaʿlīq strokes, which
  is the safe direction: missing strokes stay missing and amber rather than being guessed.
- 22 epochs is short (the paper trains much longer, with a second stage that freezes encoder BatchNorm).
  `kaggle_jobs/inpaint_data.py` now builds the 15,000 triplets once (`processed.tar`, 1.85 GB, also adds NUST-UHWR
  writers); attach it with `--resume` to train ~30 more epochs per session.
- An earlier run (v3) never trained: the style loss's Gram matrix overflowed fp16, every loss was NaN and the grad
  scaler skipped every step. Fixed in `losses.py` (Gram in float32), with a guard in `train.py`.
- The OCR test lines' clean images were among the real handwriting used to make inpainting tiles, so the
  raw / cleaned / restored benchmark below is slightly optimistic for "restored". Exclude the OCR test split from
  inpainting data in the next run.

**OCR benchmark on damaged held-out lines** (`miras-restore-benchmark`): _pending_.
