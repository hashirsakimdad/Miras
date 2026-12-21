"""Runtime settings read from the environment / ``.env`` (see CLAUDE.md §7)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Supabase (optional: without it documents are stored on local disk under ``local_store_dir``).
    supabase_url: str | None = None
    supabase_service_role_key: str | None = None
    supabase_bucket: str = "miras-documents"
    supabase_table: str = "documents"

    # The project's fine-tuned LLM (Qwen2.5-3B, trained on Kaggle by ml_pipeline/llm_finetune/kaggle_finetune.ipynb).
    # It parses OCR cells plain code cannot read and writes advisory audit notes. The revenue math never uses it.
    #   "gguf":  load the exported .gguf file inside the API with llama-cpp-python (default, no extra server).
    #   "local": the same model served by any OpenAI-compatible server (llama.cpp server, vLLM, LM Studio).
    #   "groq":  Groq cloud (needs GROQ_API_KEY).   "none": no LLM step.
    llm_provider: Literal["gguf", "local", "groq", "none"] = "gguf"
    llm_gguf_path: Path = REPO_ROOT / "checkpoints" / "miras-qwen2.5-3b-q4_k_m.gguf"
    llm_threads: int | None = None  # CPU threads for llama.cpp (None = all cores)
    llm_ctx: int = 4096  # 2048 was too small for a page's audit review (2,585 tokens for 18 rows)
    llm_row_parser: bool = True  # use the model for cells the deterministic parsers cannot read
    llm_base_url: str = "http://localhost:8080/v1"  # only for llm_provider="local"
    llm_model: str = "miras-qwen2.5-3b"
    llm_api_key: str | None = None
    llm_timeout: float = 120.0

    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"

    # Inpainting model (PConv U-Net, ml_pipeline/inpainting). Used when the file exists; without it damaged regions are
    # not reconstructed, they are locked out for manual entry. Restored pixels only ever fill the damage mask.
    model_weights_path: Path | None = REPO_ROOT / "checkpoints" / "pconv_unet_best.pth"
    device: str = "cpu"
    max_mask_ratio: float = 0.35

    # OCR: "auto" uses our handwritten-Urdu CRNN when ocr_weights_path exists, else PaddleOCR if installed,
    # else "none" (clerk types every cell). Force one with "crnn", "paddleocr" or "none".
    ocr_engine: str = "auto"
    ocr_weights_path: Path | None = REPO_ROOT / "checkpoints" / "ocr_crnn_best.pth"
    # Cells read below this confidence go amber for the clerk. 0.95 is from ml_pipeline/ocr/calibrate.py on 2,000
    # held-out real lines (model real v3: run 2 fine-tuned on real handwritten numbers): it catches 97.5% of misread
    # lines (0.80 caught 84.0%). Re-run calibrate.py after every retraining.
    ocr_min_confidence: float = 0.95

    local_store_dir: Path = REPO_ROOT / "data" / "store"
    cors_origins: list[str] = ["http://localhost:3000"]
    max_upload_mb: int = 40

    @property
    def supabase_enabled(self) -> bool:
        return bool(self.supabase_url and self.supabase_service_role_key)

    @property
    def llm_enabled(self) -> bool:
        if self.llm_provider == "groq":
            return bool(self.groq_api_key)
        if self.llm_provider == "gguf":
            return self.llm_gguf_path.is_file()
        return self.llm_provider == "local"


@lru_cache
def get_settings() -> Settings:
    return Settings()
