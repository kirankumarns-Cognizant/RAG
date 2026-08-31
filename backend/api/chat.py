"""
backend/api/chat.py
Chat query and health-check endpoints.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


# ── Request / Response Models ──────────────────────────────────────────────────

class ChatQueryRequest(BaseModel):
    query: str = Field(..., description="The user's question", min_length=1)
    session_id: str = Field(..., description="UUID identifying the chat session")
    conversation_history: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Previous conversation turns: [{role, content}, ...]",
    )
    knowledge_domain: str = Field(
        default="",
        description="Restrict retrieval to this domain: 'payments' | 'wealth' | '' (no filter)",
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rag_exception_response(exc) -> JSONResponse:
    """Convert a RAGException to a structured JSON error response."""
    return JSONResponse(
        status_code=422,
        content={
            "error": True,
            "user_visible": exc.user_visible,
            "ui_treatment": exc.ui_treatment,
            "user_message": exc.user_message,
            "detail": str(exc),
        },
    )


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/query")
async def chat_query(request: ChatQueryRequest) -> JSONResponse:
    """
    Run the agentic RAG pipeline for a user query.

    Returns the answer, source citations, confidence level, and whether
    a clarification question was generated.
    """
    from backend.core import agent
    from backend.utils.exceptions import RAGException

    try:
        logger.info(
            "Chat query received: session=%s, query=%r",
            request.session_id,
            request.query,
        )

        result = agent.run(
            query=request.query,
            conversation_history=request.conversation_history,
            knowledge_domain=request.knowledge_domain,
        )

        # If the agent set an error but still produced an answer, we log it
        if result.get("error"):
            logger.warning("Agent completed with error: %s", result["error"])

        return JSONResponse(
            status_code=200,
            content={
                "answer": result.get("answer", ""),
                "sources": result.get("sources", []),
                "confidence": result.get("confidence", "medium"),
                "session_id": request.session_id,
                "needs_clarification": result.get("needs_clarification", False),
                "clarification_question": result.get("clarification_question", ""),
                "rewritten_query": result.get("query", request.query),
                "original_query": result.get("original_query", request.query),
                "error": result.get("error", ""),
            },
        )

    except RAGException as exc:
        logger.warning("RAG exception in chat query: %s", exc)
        return _rag_exception_response(exc)

    except Exception as exc:
        logger.error("Unexpected error in chat query: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "user_visible": True,
                "ui_treatment": "toast",
                "user_message": "An unexpected error occurred while processing your query.",
                "detail": str(exc),
            },
        )


@router.get("/health")
async def chat_health() -> JSONResponse:
    """
    Return the health status of the chat subsystem components.
    Checks the embedder, vector store, and LLM provider configuration.
    """
    from backend.config import get_settings

    settings = get_settings()
    status: Dict[str, Any] = {
        "embedder": {"status": "unknown", "model": settings.embedding_model},
        "vectorstore": {"status": "unknown", "collection": settings.chroma_collection_name},
        "llm": {"status": "unknown", "provider": settings.llm_provider, "model": ""},
        "reranker": {"status": "unknown", "model": settings.reranker_model},
        "overall": "healthy",
    }

    # Check embedder
    try:
        from backend.core.embedder import get_embedder
        embedder = get_embedder()
        _ = embedder.embed_query("health check")
        status["embedder"]["status"] = "ready"
        status["embedder"]["embedding_dim"] = embedder.embedding_dim
    except Exception as exc:
        status["embedder"]["status"] = f"error: {exc}"
        status["overall"] = "degraded"

    # Check vectorstore
    try:
        from backend.core.vectorstore import get_vectorstore
        vs = get_vectorstore()
        stats = vs.get_collection_stats()
        status["vectorstore"]["status"] = "ready"
        status["vectorstore"]["total_chunks"] = stats["total_chunks"]
        status["vectorstore"]["source_count"] = stats["source_count"]
    except Exception as exc:
        status["vectorstore"]["status"] = f"error: {exc}"
        status["overall"] = "degraded"

    # Check reranker
    try:
        from backend.core.reranker import get_reranker
        get_reranker()
        status["reranker"]["status"] = "ready"
    except Exception as exc:
        status["reranker"]["status"] = f"error: {exc}"
        status["overall"] = "degraded"

    # Check LLM provider configuration
    provider = settings.llm_provider.lower()
    if provider == "anthropic":
        if settings.anthropic_api_key:
            status["llm"]["status"] = "configured"
            status["llm"]["model"] = settings.anthropic_model
        else:
            status["llm"]["status"] = "not configured (missing ANTHROPIC_API_KEY)"
            status["overall"] = "degraded"

    elif provider == "openai":
        if settings.openai_api_key:
            status["llm"]["status"] = "configured"
            status["llm"]["model"] = settings.openai_model
        else:
            status["llm"]["status"] = "not configured (missing OPENAI_API_KEY)"
            status["overall"] = "degraded"

    elif provider == "ollama":
        status["llm"]["status"] = "configured"
        status["llm"]["model"] = settings.ollama_model
        status["llm"]["base_url"] = settings.ollama_base_url

    else:
        status["llm"]["status"] = f"unknown provider: {provider}"
        status["overall"] = "degraded"

    http_status = 200 if status["overall"] == "healthy" else 207
    return JSONResponse(status_code=http_status, content=status)
