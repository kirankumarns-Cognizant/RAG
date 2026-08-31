"""
backend/core/embedder.py
Singleton embedder using SentenceTransformers (BAAI/bge-large-en-v1.5 by default).
Automatically uses CUDA if available, otherwise falls back to CPU.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Module-level singleton – loaded once, reused across all requests
_embedder_instance: Optional["Embedder"] = None

# BGE prefix required for query embedding (NOT for document chunks)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """
    Wraps a SentenceTransformer model and provides:
    - ``embed(texts)`` for batch document embedding
    - ``embed_query(query)`` for single query embedding (with BGE prefix)
    """

    def __init__(self, model_name: str, device: str = "auto") -> None:
        from backend.utils.exceptions import EmbeddingModelError

        try:
            from sentence_transformers import SentenceTransformer
            import torch  # noqa: F401

            if device == "auto":
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info("Loading embedding model '%s' on device '%s'", model_name, device)
            self._model = SentenceTransformer(model_name, device=device)
            self._model_name = model_name
            self._device = device
            logger.info("Embedding model loaded successfully.")

        except Exception as exc:
            raise EmbeddingModelError(
                f"Failed to load embedding model '{model_name}': {exc}",
                user_message=(
                    f"Could not load the embedding model '{model_name}'. "
                    "Please check your model name and available resources."
                ),
                cause=exc,
            ) from exc

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Batch-encode a list of document strings.

        Embeddings are L2-normalised before being returned.

        Parameters
        ----------
        texts : list[str]
            Document strings to encode.

        Returns
        -------
        np.ndarray
            Shape (len(texts), embedding_dim), float32, L2-normalised.
        """
        from backend.utils.exceptions import EmbeddingModelError

        if not texts:
            return np.array([], dtype=np.float32).reshape(0, self._model.get_sentence_embedding_dimension())

        try:
            embeddings = self._model.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
                batch_size=32,
                convert_to_numpy=True,
            )
            return embeddings.astype(np.float32)
        except Exception as exc:
            raise EmbeddingModelError(
                f"Embedding generation failed: {exc}",
                cause=exc,
            ) from exc

    def embed_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string.

        For BGE models the query is prefixed with the instruction string
        required by the model before encoding.

        Parameters
        ----------
        query : str
            The user query.

        Returns
        -------
        np.ndarray
            Shape (embedding_dim,), float32, L2-normalised.
        """
        from backend.utils.exceptions import EmbeddingModelError

        try:
            # Apply BGE query prefix if using a BGE model
            input_text = query
            if "bge" in self._model_name.lower():
                input_text = BGE_QUERY_PREFIX + query

            embedding = self._model.encode(
                [input_text],
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return embedding[0].astype(np.float32)
        except Exception as exc:
            raise EmbeddingModelError(
                f"Query embedding failed: {exc}",
                cause=exc,
            ) from exc

    @property
    def embedding_dim(self) -> int:
        """Return the embedding dimension of the loaded model."""
        return self._model.get_sentence_embedding_dimension()


# ── Singleton helpers ─────────────────────────────────────────────────────────

def get_embedder() -> Embedder:
    """
    Return the global Embedder singleton, initializing it on first call.
    Subsequent calls return the cached instance without reloading the model.
    """
    global _embedder_instance

    if _embedder_instance is None:
        from backend.config import get_settings
        settings = get_settings()
        _embedder_instance = Embedder(
            model_name=settings.embedding_model,
            device="auto",
        )

    return _embedder_instance


def warm_up_embedder() -> None:
    """
    Pre-load the embedding model at application startup to avoid cold-start
    latency on the first real request.
    """
    logger.info("Warming up embedder …")
    embedder = get_embedder()
    # Encode a dummy sentence to trigger any lazy initialisation
    embedder.embed(["warmup"])
    logger.info("Embedder ready (dim=%d).", embedder.embedding_dim)
