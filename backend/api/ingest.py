"""
backend/api/ingest.py
Document ingestion API endpoints.
Handles file upload, folder ingestion, source listing, and source deletion.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["ingest"])


# ── Request / Response Models ──────────────────────────────────────────────────

class FolderIngestRequest(BaseModel):
    folder_path: str
    knowledge_domain: str = ""


class DeleteSourceRequest(BaseModel):
    source_file: str
    knowledge_domain: str = ""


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


def _classify_domain(documents: list[dict]) -> str:
    """
    Use the LLM to classify document content into 'payments', 'wealth', or 'unknown'.
    Uses the first ~2000 characters of parsed text for speed.
    """
    from backend.core.agent import call_llm

    # Gather up to 2000 chars from document text
    sample_text = ""
    for doc in documents:
        sample_text += doc.get("text", "") + "\n"
        if len(sample_text) >= 2000:
            break
    sample_text = sample_text[:2000]

    if not sample_text.strip():
        return "unknown"

    try:
        response = call_llm(
            messages=[{
                "role": "user",
                "content": (
                    f"Read the following document excerpt and classify it into exactly ONE of these domains:\n"
                    f"- payments (covers: payment processing, transactions, Visa/Mastercard, cards, settlement, fraud, etc.)\n"
                    f"- wealth (covers: wealth management, investments, portfolio, asset management, financial planning, etc.)\n"
                    f"- unknown (if it clearly doesn't belong to either)\n\n"
                    f"Respond with ONLY one word: payments, wealth, or unknown.\n\n"
                    f"Document excerpt:\n{sample_text}"
                ),
            }],
            temperature=0.0,
        )
        predicted = response.strip().lower().split()[0] if response.strip() else "unknown"
        return predicted if predicted in ("payments", "wealth") else "unknown"
    except Exception as exc:
        logger.warning("Domain classification failed: %s", exc)
        return "unknown"


def _process_file(file_path: str, strategy: str = "auto", knowledge_domain: str = "") -> dict:
    """
    Full pipeline: parse → chunk → embed → upsert one file.

    Returns
    -------
    dict
        {"chunks_created": int, "strategy_used": str, "source_file": str}
    """
    from backend.config import get_settings
    from backend.core.chunker import SmartChunker
    from backend.core.embedder import get_embedder
    from backend.core.vectorstore import get_vectorstore

    settings = get_settings()

    from backend.utils.file_parser import FileParser
    parser = FileParser()
    chunker = SmartChunker(
        chunk_size=settings.default_chunk_size,
        chunk_overlap=settings.default_chunk_overlap,
    )
    embedder = get_embedder()
    vectorstore = get_vectorstore()

    # Parse
    documents = parser.parse(file_path)

    # Classify domain from content
    predicted_domain = _classify_domain(documents)

    # Chunk
    chunks = chunker.chunk(documents, strategy=strategy)
    if not chunks:
        return {"chunks_created": 0, "strategy_used": strategy, "source_file": file_path, "predicted_domain": predicted_domain}

    # Detect strategy used (for reporting)
    strategy_used = chunks[0].get("strategy_used", strategy) if chunks else strategy

    # Tag each chunk with knowledge_domain if provided
    if knowledge_domain:
        for chunk in chunks:
            chunk.setdefault("metadata", {})["knowledge_domain"] = knowledge_domain

    # Embed
    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed(texts)

    # Upsert
    vectorstore.upsert(chunks, embeddings)

    return {
        "chunks_created": len(chunks),
        "strategy_used": strategy_used,
        "source_file": file_path,
        "predicted_domain": predicted_domain,
    }


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/file")
async def ingest_file(
    file: UploadFile = File(...),
    knowledge_domain: str = Form(default=""),
) -> JSONResponse:
    """
    Upload and ingest a single file.

    Saves to a temp location, runs the full parse → chunk → embed → upsert
    pipeline, then cleans up the temp file.
    """
    from backend.utils.exceptions import RAGException

    tmp_path: str | None = None
    errors: list[str] = []

    try:
        # Determine file extension from original filename
        original_name = file.filename or "upload.bin"
        suffix = Path(original_name).suffix or ".bin"

        # Save to temp file
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix, prefix="rag_upload_"
        ) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        logger.info("Received file '%s', saved temporarily to '%s'", original_name, tmp_path)

        result = _process_file(tmp_path, strategy="auto", knowledge_domain=knowledge_domain)

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "filename": original_name,
                "chunks_created": result["chunks_created"],
                "strategy_used": result["strategy_used"],
                "predicted_domain": result.get("predicted_domain", "unknown"),
                "errors": errors,
            },
        )

    except RAGException as exc:
        logger.warning("Ingest failed for '%s': %s", file.filename, exc)
        return _rag_exception_response(exc)

    except Exception as exc:
        logger.error("Unexpected error during file ingest: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "user_visible": False,
                "ui_treatment": "toast",
                "user_message": "An internal error occurred during ingestion.",
                "detail": str(exc),
            },
        )

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
                logger.debug("Deleted temp file: %s", tmp_path)
            except OSError as cleanup_err:
                logger.warning("Could not delete temp file %s: %s", tmp_path, cleanup_err)


@router.post("/folder")
async def ingest_folder(request: FolderIngestRequest) -> JSONResponse:
    """
    Ingest all supported files in a directory.
    """
    from backend.utils.exceptions import (
        RAGFileNotFoundError,
        RAGException,
    )
    from backend.utils.file_parser import SUPPORTED_EXTENSIONS

    folder_path = request.folder_path
    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        exc = RAGFileNotFoundError(
            f"Folder does not exist: {folder_path}",
            user_message=f"The folder '{folder_path}' was not found on the server.",
        )
        return _rag_exception_response(exc)

    files_to_process = [
        str(fp) for fp in sorted(folder.rglob("*"))
        if fp.is_file() and fp.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files_to_process:
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "files_processed": 0,
                "files_failed": [],
                "total_chunks": 0,
                "per_file_stats": [],
                "message": f"No supported files found in '{folder_path}'.",
            },
        )

    files_failed: list[dict] = []
    per_file_stats: list[dict] = []
    total_chunks = 0

    for file_path in files_to_process:
        try:
            result = _process_file(file_path, strategy="auto", knowledge_domain=request.knowledge_domain)
            per_file_stats.append({
                "file": file_path,
                "status": "success",
                "chunks_created": result["chunks_created"],
                "strategy_used": result["strategy_used"],
                "predicted_domain": result.get("predicted_domain", "unknown"),
            })
            total_chunks += result["chunks_created"]

        except RAGException as exc:
            logger.warning("Failed to ingest '%s': %s", file_path, exc)
            files_failed.append({
                "file": file_path,
                "error": str(exc),
                "user_message": exc.user_message,
            })
            per_file_stats.append({
                "file": file_path,
                "status": "failed",
                "error": str(exc),
            })

        except Exception as exc:
            logger.error("Unexpected error ingesting '%s': %s", file_path, exc, exc_info=True)
            files_failed.append({
                "file": file_path,
                "error": str(exc),
                "user_message": "An unexpected error occurred.",
            })
            per_file_stats.append({
                "file": file_path,
                "status": "failed",
                "error": str(exc),
            })

    return JSONResponse(
        status_code=200,
        content={
            "status": "success" if not files_failed else "partial",
            "files_processed": len(files_to_process) - len(files_failed),
            "files_failed": files_failed,
            "total_chunks": total_chunks,
            "per_file_stats": per_file_stats,
        },
    )


@router.get("/sources")
async def list_sources(knowledge_domain: str = "") -> JSONResponse:
    """List indexed source files from ChromaDB, filtered by knowledge_domain if provided."""
    from backend.core.vectorstore import get_vectorstore
    from backend.utils.exceptions import RAGException

    try:
        vectorstore = get_vectorstore()
        domain_filter = knowledge_domain if knowledge_domain else None
        stats = vectorstore.get_collection_stats(knowledge_domain=domain_filter)
        return JSONResponse(
            status_code=200,
            content={
                "sources": stats["sources"],
                "total_chunks": stats["total_chunks"],
                "source_count": stats["source_count"],
            },
        )

    except RAGException as exc:
        return _rag_exception_response(exc)

    except Exception as exc:
        logger.error("Failed to list sources: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "user_visible": False,
                "ui_treatment": "toast",
                "user_message": "Failed to retrieve source list.",
                "detail": str(exc),
            },
        )


@router.delete("/source")
async def delete_source(request: DeleteSourceRequest) -> JSONResponse:
    """Remove all indexed chunks for a specific source file."""
    from backend.core.vectorstore import get_vectorstore
    from backend.utils.exceptions import RAGException

    try:
        vectorstore = get_vectorstore()

        # If a domain is provided, verify the document belongs to that domain before deleting
        if request.knowledge_domain:
            domain_sources = vectorstore.list_sources(knowledge_domain=request.knowledge_domain)
            if request.source_file not in domain_sources:
                return JSONResponse(
                    status_code=403,
                    content={
                        "error": True,
                        "user_visible": True,
                        "ui_treatment": "toast",
                        "user_message": "You do not have permission to delete this document.",
                    },
                )

        deleted_count = vectorstore.delete_by_source(request.source_file)
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "source_file": request.source_file,
                "chunks_deleted": deleted_count,
            },
        )

    except RAGException as exc:
        return _rag_exception_response(exc)

    except Exception as exc:
        logger.error("Failed to delete source '%s': %s", request.source_file, exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "user_visible": False,
                "ui_treatment": "toast",
                "user_message": "Failed to delete the specified source.",
                "detail": str(exc),
            },
        )
