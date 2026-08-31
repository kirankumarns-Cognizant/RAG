"""
backend/main.py
FastAPI application entry point.
Configures CORS, routers, lifespan startup/shutdown, and global error handling.
"""

from __future__ import annotations

import os

# Disable SSL verification for corporate proxy environments that intercept TLS.
# Must be set before any network-bound library (huggingface_hub, requests) is imported.
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"       # Prevent HuggingFace from downloading models
os.environ["TRANSFORMERS_OFFLINE"] = "1"  # Prevent transformers from downloading anything

import logging
import traceback
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    - On startup: initialise DB, warm up embedder and reranker.
    - On shutdown: nothing special required (ChromaDB auto-persists).
    """
    logger.info("=== RAG Chatbot starting up ===")

    # Initialise SQLite feedback database
    try:
        from backend.models.database import init_db
        init_db()
        logger.info("Feedback database ready.")
    except Exception as exc:
        logger.error("Failed to initialise database: %s", exc)

    # Warm up embedding model (load into memory once)
    try:
        from backend.core.embedder import warm_up_embedder
        warm_up_embedder()
    except Exception as exc:
        logger.warning("Embedder warm-up failed (non-fatal): %s", exc)

    # Warm up reranker model
    try:
        from backend.core.reranker import warm_up_reranker
        warm_up_reranker()
    except Exception as exc:
        logger.warning("Reranker warm-up failed (non-fatal): %s", exc)

    # Pre-connect to ChromaDB
    try:
        from backend.core.vectorstore import get_vectorstore
        vs = get_vectorstore()
        stats = vs.get_collection_stats()
        logger.info(
            "ChromaDB ready: collection='%s', chunks=%d",
            stats["collection_name"],
            stats["total_chunks"],
        )
    except Exception as exc:
        logger.warning("ChromaDB pre-connect failed (non-fatal): %s", exc)

    logger.info("=== Startup complete. Ready to serve requests. ===")
    yield

    logger.info("=== RAG Chatbot shutting down ===")


# ── Application factory ────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Chatbot API",
        description=(
            "Retrieval-Augmented Generation chatbot with multi-provider LLM support, "
            "agentic re-ranking, and user feedback."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS — allow the Streamlit frontend running on port 8501
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://0.0.0.0:8501",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ────────────────────────────────────────────────────────────────
    from backend.api.ingest import router as ingest_router
    from backend.api.chat import router as chat_router
    from backend.api.feedback import router as feedback_router

    app.include_router(ingest_router, prefix="/api")
    app.include_router(chat_router, prefix="/api")
    app.include_router(feedback_router, prefix="/api")

    # ── Global Exception Handler ───────────────────────────────────────────────

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """
        Catch-all handler for any unhandled exception.
        Returns a generic 500 response so that internal details are not leaked.
        """
        logger.error(
            "Unhandled exception on %s %s:\n%s",
            request.method,
            request.url.path,
            traceback.format_exc(),
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "user_visible": True,
                "ui_treatment": "toast",
                "user_message": "An internal server error occurred. Please try again.",
                "detail": "Internal server error.",
            },
        )

    # ── Health Endpoint ────────────────────────────────────────────────────────

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, Any]:
        """Overall system health check."""
        from backend.config import get_settings
        settings = get_settings()

        components: dict[str, Any] = {}

        # Embedder
        try:
            from backend.core.embedder import get_embedder
            get_embedder()
            components["embedder"] = {"status": "ready", "model": settings.embedding_model}
        except Exception as exc:
            components["embedder"] = {"status": "error", "detail": str(exc)}

        # Reranker
        try:
            from backend.core.reranker import get_reranker
            get_reranker()
            components["reranker"] = {"status": "ready", "model": settings.reranker_model}
        except Exception as exc:
            components["reranker"] = {"status": "error", "detail": str(exc)}

        # VectorStore
        try:
            from backend.core.vectorstore import get_vectorstore
            vs = get_vectorstore()
            stats = vs.get_collection_stats()
            components["vectorstore"] = {
                "status": "ready",
                "total_chunks": stats["total_chunks"],
                "source_count": stats["source_count"],
            }
        except Exception as exc:
            components["vectorstore"] = {"status": "error", "detail": str(exc)}

        # Database
        try:
            from backend.models.database import get_session_factory
            SessionLocal = get_session_factory()
            with SessionLocal() as session:
                session.execute(__import__("sqlalchemy").text("SELECT 1"))
            components["database"] = {"status": "ready"}
        except Exception as exc:
            components["database"] = {"status": "error", "detail": str(exc)}

        # LLM config
        components["llm"] = {
            "provider": settings.llm_provider,
            "model": (
                settings.anthropic_model if settings.llm_provider == "anthropic"
                else settings.openai_model if settings.llm_provider == "openai"
                else settings.ollama_model
            ),
        }

        all_ready = all(
            v.get("status") == "ready"
            for v in components.values()
            if isinstance(v, dict) and "status" in v
        )

        return {
            "status": "healthy" if all_ready else "degraded",
            "components": components,
        }

    return app


# ── Module-level app instance ─────────────────────────────────────────────────
app = create_app()
