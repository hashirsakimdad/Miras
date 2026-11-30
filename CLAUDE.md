 # Miras-AI (Automated Legacy Land Record Recovery & Verification System)

## 1. Project Overview & Domain Context
**Miras-AI** is a full-stack, human-in-the-loop **Legacy Land Record Recovery & Structuring Platform** built for Pakistan's revenue offices (*Katcheries*, Service Delivery Centers, and Arazi Record Centers). 

### Background & Ground Reality
While provincial authorities (Board of Revenue KP, Punjab Land Records Authority) have digitized active citizen services, millions of legacy property records—historical *Jamabandis* (*Register Haqdaran Zameen*), *Intiqal* mutations, and ancestral *Fard* deeds—remain locked inside fragile, cloth-bound *Patwari* registers (*Basta*). Decades of monsoon humidity, tea/water stains, ink bleed-through, tight book-spine curvature, and insect damage have physically broken strokes and diacritical dots (*nuqtas*). In Urdu *Nastaʿlīq* script, losing a single *nuqta* changes a letter completely (e.g., *ب* vs. *پ* vs. *ت* vs. *ن*), altering an owner's name, parentage, or *Khasra* number.

### Problem Statement
Legacy land record digitization in Pakistan is severely bottlenecked because physical degradation—water stains, ink bleed-through, faded iron-gall ink, curved ledger spines, and torn paper—renders standard document scanners and general-purpose Urdu OCR engines unusable. Manual transcription is slow, costly, and vulnerable to human tampering, while passing damaged pages directly into generative AI introduces an unacceptable legal risk of hallucinated names, inheritance shares, or land measurements. Revenue offices lack a domain-specific, auditable recovery system capable of restoring damaged Urdu *Nastaʿlīq* register pages, extracting structured ownership tables, verifying land-share mathematics, and guaranteeing human oversight over every reconstructed character.

### Core Product Rules (Non-Negotiable Engineering Constraints)
1. **Zero Silent Hallucination:** The generative inpainting model is strictly forbidden from altering intact ink. Outside the binary damage mask (`mask == 0`), original cleaned pixels must be hard-copied back verbatim.
2. **Mandatory Visual Audit Trail:** Any word, digit, or cell that overlaps the damage mask (`mask == 1`) must be flagged in **translucent amber** on the frontend UI for human clerk verification.
3. **Large Tear Lockout:** If a tear or stain destroys an entire multi-word name or *Khasra* number with insufficient surrounding stroke context, the system must output `[ILLEGIBLE — MANUAL ENTRY REQUIRED]` rather than guessing.
4. **Domain Arithmetic Validation:** Every extracted *Jamabandi* table must pass automated revenue math checks (`20 Marlas = 1 Kanal`, `9 Sarsahi = 1 Marla`, and co-owner *Hissadari* fractional shares summing accurately).

---

## 2. End-to-End System Architecture

```text
[1. Raw Ledger Photo Upload]
       │  (Curved spine, tea stains, torn holes, uneven shadows)
       ▼
[2. Geometry & Photometric Cleanup Engine]
       ├── 4-Point Contour Perspective Dewarp (flattens curved register page)
       ├── LAB Color-Space CLAHE (neutralizes book-fold shadows)
       ├── Sauvola Local Adaptive Binarization (separates faint ink from stains)
       └── Morphological Damage Masking (outputs binary map of tears & holes)
       │
       ▼
[3. Overlapping Tile Slicer (256×256 Patches)]
       │
       ▼
[4. Masked Stroke Inpainting Engine (PyTorch PConv U-Net)]
       ├── Conditions strictly on unmasked surviving strokes (mask == 0)
       ├── Reconstructs missing Nastaʿlīq ligatures & nuqtas inside mask == 1
       └── Hard-Copies original cleaned pixels outside the mask (prevents tampering)
       │
       ▼
[5. Patch Stitching + Tabular Column Slicer + Urdu OCR]
       │
       ▼
[6. Agentic Legal & Arithmetic Auditor (LangGraph + local Qwen 2.5 LLM)]
       ├── Checks co-owner fractional shares (Hissadari arithmetic)
       ├── Validates Kanal / Marla / Sarsahi unit totals
       └── Flags low-confidence or reconstructed cells
       │
       ▼
[7. Next.js Audit Dashboard + Supabase Storage]
       └── Highlights AI-reconstructed text in AMBER for clerk sign-off & PDF/JSON export
```

---

## 3. Technology Stack & Tooling

| Layer | Technologies | Responsibilities |
| :--- | :--- | :--- |
| **Document Vision & Cleanup** | `Python 3.11`, `OpenCV`, `scikit-image`, `NumPy`, `Pillow` | 4-point contour dewarping, LAB-CLAHE shadow normalization, Sauvola adaptive binarization, morphological damage masking, patch tiling, synthetic dataset generation. |
| **Inpainting Model** | `PyTorch`, `torchvision`, `Albumentations` | Partial Convolution (PConv) U-Net architecture, composite loss (L1 + VGG-16 Perceptual + Total Variation), mixed-precision training & inference. |
| **OCR & Legal Audit Agent** | `PaddleOCR`, `LangGraph`, `LangChain`, local LLM via OpenAI-compatible API (`Ollama` + `qwen2.5:7b`; Groq optional fallback) | Urdu cell transcription, *Hissadari* share & *Kanal/Marla/Sarsahi* arithmetic auditing, structured JSON extraction. |
| **Backend API** | `FastAPI`, `Uvicorn`, `Pydantic v2` | Async REST endpoints for upload, patch orchestration, batch inference, audit state persistence, and PDF/JSON generation. |
| **Database & Storage** | `Supabase` (PostgreSQL + Storage Buckets) | Stores raw scans, damage masks, restored images, extracted JSON records, and SHA-256 hashed clerk audit logs. |
| **Frontend UI** | `Next.js 15` (App Router, TypeScript), `Tailwind CSS` | Interactive before/after comparison slider, amber-highlighted review form, RTL Urdu input support, PDF/JSON export. |
| **DevOps & Deployment** | `Docker`, `Docker Compose`, `GitHub Actions` | Multi-container orchestration (`frontend`, `backend`), automated pytest & ESLint checks, cloud GPU deployment. |

---

## 4. Technical Specifications & Mathematical Formulas

### Stage 1: Geometry & Photometric Cleanup (`ml_pipeline/vision_cleanup/`)
* **Perspective Rectification (`preprocess.py`):** Detect outer page borders via Canny edges + `cv2.findContours`, approximate 4 corners, and warp via `cv2.getPerspectiveTransform`.
* **Illumination Normalization:** Convert RGB $\rightarrow$ `LAB`, apply `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` strictly on the `L` channel, and convert back.
* **Sauvola Local Adaptive Binarization:** Compute pixel-wise thresholds using local window mean $m(x,y)$ and standard deviation $s(x,y)$:
  $$T(x,y) = m(x,y) \cdot \left[1 + k \cdot \left(\frac{s(x,y)}{R} - 1\right)\right]$$
  *(Default parameters: `window_size=25`, `k=0.2`, `R=128`)*.
* **Damage Masking (`damage_mask.py`):** Use morphological opening/closing with elliptical structuring elements and connected-component area/eccentricity filtering to isolate non-stroke artifacts (tears, ink blots, burn holes) into a binary mask (`1` = damaged, `0` = intact).

### Stage 2: Masked Stroke Inpainting (`ml_pipeline/inpainting/`)
* **Architecture (`pconv_unet.py`):** 6-level U-Net using **Partial Convolutions**. Every forward pass computes:
  $$x' = \begin{cases} W^T (X \odot M) \frac{\text{sum}(\mathbf{1})}{\text{sum}(M)} + b, & \text{if } \text{sum}(M) > 0 \\ 0, & \text{otherwise} \end{cases}$$
  updating the binary mask after each layer until holes are filled.
* **Loss Function (`losses.py`):**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{valid}} + 6\mathcal{L}_{\text{hole}} + 0.05\mathcal{L}_{\text{perceptual}} + 120(\mathcal{L}_{\text{style\_out}} + \mathcal{L}_{\text{style\_comp}}) + 0.1\mathcal{L}_{\text{tv}}$$
* **Inference Pixel Lock (`inference.py`):**
  ```python
  final_tile = np.where(damage_mask == 1, inpainted_tile, cleaned_binarized_tile)
  ```

### Stage 3: Tabular Extraction & Agentic Legal Auditor (`backend/app/agents/`)
* **Standard *Jamabandi* Schema:**
  * `khewat_no` (String)
  * `khatooni_no` (String)
  * `owner_details` (Urdu String — Name, *Wald/Bint*, *Qaum*, *Sakin*)
  * `share_fraction` (String & Float — e.g., `"1/4"`, `"3/8"`)
  * `land_area` (Object: `{ "kanal": int, "marla": int, "sarsahi": float }`)
  * `reconstructed_flags` (List of field keys overlapping `damage_mask == 1`)
* **Legal Auditor Graph (`legal_auditor.py`):** A `LangGraph` state machine calling a local Qwen 2.5 model (`qwen2.5:7b` on Ollama or any OpenAI-compatible server; Groq as optional fallback) with `temperature=0.0` and structured JSON output. The checks below are deterministic code; the LLM only adds advisory notes and cannot change them. The graph verifies:
  1. Sum of `share_fraction` across co-owners in a *Khewat* equals `1.0` (within `1e-4` tolerance).
  2. Sub-plot land areas sum cleanly to the total *Khasra* area (`20 Marlas = 1 Kanal`, `9 Sarsahi = 1 Marla`).
  3. Revenue terminology is properly normalized (*Mauza*, *Khasra*, *Intiqal*, *Wirasat*, *Hissadari*).

---

## 5. Datasets & Synthetic Data Generation

1. **Printed *Nastaʿlīq* Corpus:** CLE (Center for Language Engineering, Lahore) Urdu Nastalique OCR Dataset & Hugging Face `Ali000007/Urdu-Ocr-Dataset` (*Jameel Noori Nastaleeq* lines).
2. **Handwritten Urdu Corpus:** **NUST-UHWR** (~10,000 unconstrained handwritten Urdu lines) & **UNHD** (Kaggle) for cursive *Patwari* handwriting generalization.
3. **Synthetic Degradation Generator (`ml_pipeline/dataset_gen/synthesize_degradation.py`):**
   * Blends clean text onto aged/stained paper textures via `cv2.addWeighted`.
   * Applies localized Gaussian blur and alpha attenuation to mimic faded iron-gall ink.
   * Carves organic holes and torn borders using Perlin noise and `cv2.fillPoly`, exporting **15,000+ paired `(Degraded_Tile, Damage_Mask, Clean_Ground_Truth)`** triplets (`256×256`).
4. **Real-World Evaluation Set:** High-resolution historical manuscripts from **Rekhta.org (*Makhtootat*)** + smartphone photos of aged Pakistani stamp papers and *Fard* copies.

---

## 6. Repository Directory Structure

```text
miras-ai/
├── CLAUDE.md                           # Master architectural & coding context (this file)
├── docker-compose.yml
├── ml_pipeline/
│   ├── dataset_gen/
│   │   ├── synthesize_degradation.py   # Stains, ink fading, Perlin-noise tears
│   │   └── patch_slicer.py             # 256×256 overlapping tile generator (stride=192)
│   ├── vision_cleanup/
│   │   ├── preprocess.py               # 4-point dewarp, LAB-CLAHE, Sauvola binarization
│   │   └── damage_mask.py              # Morphological tear & blot mask extractor
│   ├── inpainting/
│   │   ├── pconv_unet.py               # PyTorch Partial Convolution U-Net
│   │   ├── losses.py                   # L1 + VGG16 Perceptual + Style + TV loss
│   │   └── train.py                    # Training loop + PSNR/SSIM checkpointing
│   └── evaluation/
│       └── benchmark_ocr.py            # Raw vs. Cleaned vs. Restored CER benchmark
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI app, CORS, lifespan model loader
│   │   ├── config.py                   # Pydantic BaseSettings (Supabase, local LLM settings)
│   │   ├── schemas/document.py         # Pydantic v2 models for Fard/Jamabandi rows
│   │   ├── routers/documents.py        # /upload, /restore, /audit, /export endpoints
│   │   ├── services/
│   │   │   ├── inference.py            # Tiling -> Cleanup -> PConv U-Net -> Stitching
│   │   │   ├── ocr_service.py          # Column slicing + Urdu OCR wrapper
│   │   │   └── storage_service.py      # Supabase bucket & PostgreSQL persistence
│   │   └── agents/
│   │       └── legal_auditor.py        # LangGraph + local Qwen 2.5 arithmetic audit
│   ├── tests/
│   ├── Dockerfile
│   └── requirements.txt
└── frontend/                           # Next.js 15 + TypeScript + Tailwind CSS
    ├── src/
    │   ├── app/
    │   │   ├── page.tsx                # Document upload & queue dashboard
    │   │   └── audit/[id]/page.tsx     # Side-by-side restoration & clerk sign-off
    │   └── components/
    │       ├── ComparisonSlider.tsx    # Raw vs. Mask vs. Restored interactive slider
    │       ├── AuditTable.tsx          # RTL Urdu table with amber-highlighted fields
    │       └── ExportModal.tsx         # SHA-256 signed PDF & JSON archive generator
    ├── Dockerfile
    └── package.json
```

---

## 7. Coding Conventions & Development Guidelines
* **Python Style:** Python `3.11+`, strict type hints on all functions, `Ruff` for formatting/linting, `Pydantic v2` for all API request/response schemas, and `async/await` for all FastAPI I/O routes.
* **Tensor & Image Conventions:** Keep OpenCV image arrays in `uint8` (`0–255`) during cleanup/masking; normalize to `float32` (`[0.0, 1.0]`) before PyTorch forward passes. Always verify tensor shapes (`[B, C, H, W]`) and mask polarity (`1 = hole/missing`, `0 = valid pixel`) consistently across `dataset_gen`, `inpainting`, and `inference.py`.
* **Frontend & RTL Handling:** Use `dir="rtl"` and *Jameel Noori Nastaleeq* / *Noto Nastaliq Urdu* web fonts on all extracted Urdu text inputs in `AuditTable.tsx` so revenue clerks can read and edit *Nastaʿlīq* naturally.
* **Environment Variables (`.env`):**
  * `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`
  * `LLM_PROVIDER=local`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:7b` (`GROQ_API_KEY` only if `LLM_PROVIDER=groq`)
  * `MODEL_WEIGHTS_PATH` (path to trained `pconv_unet_best.pth`)
  * `MAX_MASK_RATIO=0.35` (tiles exceeding 35% contiguous damage trigger manual-entry lockout)

---

## 8. Common Commands
```bash
# 1. Generate synthetic degraded Urdu dataset (15,000 patches)
python ml_pipeline/dataset_gen/synthesize_degradation.py --num-samples 15000 --out-dir data/processed

# 2. Train Partial Convolution U-Net
python ml_pipeline/inpainting/train.py --data-dir data/processed --epochs 50 --batch-size 16

# 3. Run FastAPI inference & audit server locally
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

# 4. Run Next.js audit dashboard locally
cd frontend && npm run dev

# 5. Start full stack via Docker Compose
docker-compose up --build
```
