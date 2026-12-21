"""FastAPI app: CORS, lifespan loading of the model / OCR / storage / LLM, and the documents router."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.agents.legal_auditor import GGUFClient, GroqClient, LLMClient, LocalLLMClient
from backend.app.agents.row_parser import RowParser
from backend.app.config import Settings, get_settings
from backend.app.routers import documents
from backend.app.schemas.document import HealthResponse
from backend.app.services.inference import RestorationService
from backend.app.services.ocr_service import TableExtractor, make_ocr_engine
from backend.app.services.storage_service import LocalStorage, SupabaseStorage

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def init_state(app: FastAPI, settings: Settings) -> None:
    app.state.restoration = RestorationService(settings.model_weights_path, settings.device, settings.max_mask_ratio)
    app.state.llm = make_llm_client(settings)
    row_parser = RowParser(app.state.llm) if app.state.llm is not None and settings.llm_row_parser else None
    app.state.extractor = TableExtractor(
        make_ocr_engine(settings.ocr_engine, settings.ocr_weights_path, settings.device),
        min_confidence=settings.ocr_min_confidence,
        row_parser=row_parser,
    )
    if settings.supabase_enabled:
        app.state.storage = SupabaseStorage(
            settings.supabase_url,
            settings.supabase_service_role_key,  # type: ignore[arg-type]
            settings.supabase_bucket,
            settings.supabase_table,
        )
    else:
        app.state.storage = LocalStorage(settings.local_store_dir)


def make_llm_client(settings: Settings) -> LLMClient | None:
    """The fine-tuned GGUF by default. ``None`` -> no row-parser fallback and an arithmetic-only audit."""
    if settings.llm_provider == "gguf":
        if not settings.llm_gguf_path.is_file():
            log.warning(
                "Fine-tuned LLM not found at %s (train it with ml_pipeline/llm_finetune/kaggle_finetune.ipynb). "
                "Running without it: audits use the arithmetic checks only.",
                settings.llm_gguf_path,
            )
            return None
        try:
            client = GGUFClient(settings.llm_gguf_path, settings.llm_ctx, settings.llm_threads)
        except ImportError:
            log.warning("llama-cpp-python is not installed (see backend/requirements.txt); running without the LLM.")
            return None
        log.info("Fine-tuned LLM found: %s (loaded on first use if RAM allows)", settings.llm_gguf_path)
        return client
    if not settings.llm_enabled:
        return None
    if settings.llm_provider == "groq":
        return GroqClient(settings.groq_api_key, settings.groq_model)  # type: ignore[arg-type]
    client = LocalLLMClient(settings.llm_base_url, settings.llm_model, settings.llm_api_key, settings.llm_timeout)
    ok, reason = client.available()
    if not ok:
        log.warning(
            "LLM server disabled: %s at %s (model %s). Start it and restart the API. "
            "Audits still run the arithmetic checks.",
            reason,
            settings.llm_base_url,
            settings.llm_model,
        )
        return None
    log.info("Local LLM ready: %s at %s", client.model, settings.llm_base_url)
    return client


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not hasattr(app.state, "storage"):  # tests inject their own state
        init_state(app, get_settings())
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Miras-AI", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Content-SHA256", "Content-Disposition"],
    )
    app.include_router(documents.router)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        state = request.app.state
        return HealthResponse(
            status="ok",
            model_loaded=state.restoration.model_loaded,
            ocr_engine=state.extractor.engine.name,
            llm_enabled=state.llm is not None,
            storage=state.storage.name,
        )

    return app


app = create_app()
