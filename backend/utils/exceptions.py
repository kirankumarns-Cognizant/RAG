"""
backend/utils/exceptions.py
Custom exception hierarchy for the RAG chatbot application.
All exceptions carry UI rendering metadata so the frontend
can display them with the correct treatment.
"""

from __future__ import annotations

import builtins
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base Exception
# ---------------------------------------------------------------------------

class RAGException(Exception):
    """
    Base class for all application-level exceptions.

    Attributes
    ----------
    user_visible : bool
        Whether this error should be surfaced to the end-user.
    ui_treatment : str
        How the UI should render the error:
          "toast"   – transient notification (e.g. st.toast)
          "modal"   – blocking dialog or prominent st.error box
          "banner"  – full-width st.warning at the top
          "inline"  – displayed inside the chat stream as an assistant msg
    user_message : str
        A clean, non-technical message suitable for display in the UI.
    """

    user_visible: bool = False
    ui_treatment: str = "toast"
    user_message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: str = "",
        user_message: str | None = None,
        *,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message or self.__class__.__doc__ or "RAG error")
        if user_message is not None:
            self.user_message = user_message
        self.__cause__ = cause

    def to_dict(self) -> dict:
        """Serialise error metadata for JSON API responses."""
        return {
            "error_type": self.__class__.__name__,
            "user_visible": self.user_visible,
            "ui_treatment": self.ui_treatment,
            "user_message": self.user_message,
            "detail": str(self),
        }


# ---------------------------------------------------------------------------
# File / Parsing Errors
# ---------------------------------------------------------------------------

class RAGFileNotFoundError(RAGException):
    """The requested file could not be found on disk."""

    user_visible = True
    ui_treatment = "toast"
    user_message = "The specified file could not be found. Please check the path and try again."


# Expose under both names so callers can do:
#   from backend.utils.exceptions import FileNotFoundError
FileNotFoundError = RAGFileNotFoundError


class UnsupportedFileTypeError(RAGException):
    """The file type is not supported for ingestion."""

    user_visible = True
    ui_treatment = "banner"
    user_message = (
        "This file type is not supported. "
        "Supported formats: PDF, DOCX, TXT, CSV, HTML, Markdown."
    )


class EmptyFileError(RAGException):
    """The file exists but contains no extractable text content."""

    user_visible = True
    ui_treatment = "inline"
    user_message = "The uploaded file appears to be empty or contains no readable text."


class ParsingError(RAGException):
    """An error occurred while parsing the file content (logged internally)."""

    user_visible = False
    ui_treatment = "toast"
    user_message = "Failed to parse the file."


class ChunkingError(RAGException):
    """An error occurred during text chunking (logged internally)."""

    user_visible = False
    ui_treatment = "toast"
    user_message = "Failed to chunk the document."


# ---------------------------------------------------------------------------
# Embedding / Vector Store Errors
# ---------------------------------------------------------------------------

class EmbeddingModelError(RAGException):
    """The embedding or reranker model could not be loaded or used."""

    user_visible = True
    ui_treatment = "modal"
    user_message = (
        "The embedding model encountered an error. "
        "Please check your model configuration and available memory."
    )


class VectorStoreError(RAGException):
    """ChromaDB could not be reached or returned an unexpected error."""

    user_visible = True
    ui_treatment = "modal"
    user_message = (
        "The vector database is unavailable. "
        "Please ensure ChromaDB is running and try again."
    )


# ---------------------------------------------------------------------------
# LLM Errors
# ---------------------------------------------------------------------------

class LLMAPIError(RAGException):
    """The LLM API returned a non-auth error (rate limit, timeout, etc.)."""

    user_visible = True
    ui_treatment = "toast"
    user_message = (
        "The language model API is temporarily unavailable. "
        "Please wait a moment and try again."
    )


class LLMAuthError(RAGException):
    """The LLM API key is missing, invalid, or expired."""

    user_visible = True
    ui_treatment = "modal"
    user_message = (
        "LLM authentication failed. "
        "Please check your API key in the .env file."
    )


# ---------------------------------------------------------------------------
# Retrieval Errors
# ---------------------------------------------------------------------------

class NoResultsError(RAGException):
    """No relevant documents were found for the query."""

    user_visible = True
    ui_treatment = "inline"
    user_message = (
        "No relevant documents were found for your query. "
        "Try rephrasing or upload more documents."
    )


# ---------------------------------------------------------------------------
# Exception Classifier
# ---------------------------------------------------------------------------

def classify_exception(exc: Exception) -> RAGException:
    """
    Map common third-party library exceptions to the appropriate
    RAGException subclass.

    Parameters
    ----------
    exc : Exception
        The raw exception caught from a library call.

    Returns
    -------
    RAGException
        A typed RAGException with UI metadata attached.
    """
    exc_type_name = type(exc).__name__
    exc_module = getattr(type(exc), "__module__", "") or ""
    exc_msg = str(exc)

    # ── Anthropic errors ─────────────────────────────────────────────────────
    if "anthropic" in exc_module:
        if exc_type_name == "AuthenticationError":
            return LLMAuthError(f"Anthropic auth error: {exc_msg}", cause=exc)
        if exc_type_name in (
            "RateLimitError", "APITimeoutError", "APIConnectionError", "APIStatusError"
        ):
            return LLMAPIError(f"Anthropic API error: {exc_msg}", cause=exc)

    # ── OpenAI errors ────────────────────────────────────────────────────────
    if "openai" in exc_module:
        if exc_type_name == "AuthenticationError":
            return LLMAuthError(f"OpenAI auth error: {exc_msg}", cause=exc)
        if exc_type_name in (
            "RateLimitError", "APITimeoutError", "APIConnectionError", "APIStatusError"
        ):
            return LLMAPIError(f"OpenAI API error: {exc_msg}", cause=exc)

    # ── ChromaDB errors ──────────────────────────────────────────────────────
    if "chromadb" in exc_module or exc_type_name in (
        "InvalidCollectionException",
        "ChromaError",
        "InvalidArgumentError",
    ):
        return VectorStoreError(f"ChromaDB error: {exc_msg}", cause=exc)

    # ── Embedding model errors ────────────────────────────────────────────────
    if exc_type_name in ("OSError", "RuntimeError") and any(
        kw in exc_msg.lower()
        for kw in ("model", "cuda", "device", "sentence", "transformer", "load")
    ):
        return EmbeddingModelError(f"Model load error: {exc_msg}", cause=exc)

    # ── File / IO errors ─────────────────────────────────────────────────────
    if isinstance(exc, builtins.FileNotFoundError):
        return RAGFileNotFoundError(f"File not found: {exc_msg}", cause=exc)

    if isinstance(exc, IOError):
        return ParsingError(f"IO error during file parsing: {exc_msg}", cause=exc)

    # ── Fallback ─────────────────────────────────────────────────────────────
    logger.error(
        "Unclassified exception: %s: %s",
        type(exc).__name__,
        exc_msg,
        exc_info=True,
    )
    return RAGException(
        f"Unclassified error: {exc_msg}",
        user_message="An unexpected error occurred. Please try again.",
        cause=exc,
    )
