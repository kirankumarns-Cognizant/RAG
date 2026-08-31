"""
backend/core/reranker.py
Cross-encoder reranker using BAAI/bge-reranker-v2-m3 (or configured model).
Singleton pattern – model loaded once, reused across requests.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Module-level singleton
_reranker_instance: Optional["Reranker"] = None


class Reranker:
    """
    Reranks a list of retrieved candidate chunks using a CrossEncoder model.

    The CrossEncoder takes (query, document) pairs and returns a relevance
    score for each pair.  Candidates are sorted descending by score and
    the top-k are returned.
    """

    def __init__(self, model_name: str) -> None:
        from backend.utils.exceptions import EmbeddingModelError

        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker model '%s' …", model_name)
            self._model = CrossEncoder(model_name, max_length=512)
            self._model_name = model_name
            logger.info("Reranker model loaded successfully.")

        except Exception as exc:
            raise EmbeddingModelError(
                f"Failed to load reranker model '{model_name}': {exc}",
                user_message=(
                    f"Could not load the reranker model '{model_name}'. "
                    "Please check the model name and available system resources."
                ),
                cause=exc,
            ) from exc

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """
        Score all candidates against the query and return the top-k.

        Parameters
        ----------
        query : str
            The user query.
        candidates : list[dict]
            Retrieved chunks, each having at least a "text" key.
        top_k : int
            How many results to return after reranking.

        Returns
        -------
        list[dict]
            Sorted (descending by score) list of up to ``top_k`` candidate
            dicts, each augmented with a ``"rerank_score"`` float field.
        """
        from backend.utils.exceptions import EmbeddingModelError

        if not candidates:
            return []

        try:
            # CrossEncoder expects [[query, doc], [query, doc], ...]
            pairs = [[query, c.get("text", "")] for c in candidates]
            scores = self._model.predict(pairs, show_progress_bar=False)

            # Attach scores to candidates
            scored: list[dict] = []
            for candidate, score in zip(candidates, scores):
                enriched = dict(candidate)
                enriched["rerank_score"] = float(score)
                scored.append(enriched)

            # Sort descending by rerank score
            scored.sort(key=lambda x: x["rerank_score"], reverse=True)

            return scored[:top_k]

        except Exception as exc:
            raise EmbeddingModelError(
                f"Reranking failed: {exc}",
                user_message="An error occurred while reranking search results.",
                cause=exc,
            ) from exc


# ── Singleton helpers ─────────────────────────────────────────────────────────

def get_reranker() -> Reranker:
    """
    Return the global Reranker singleton, initializing it on first call.
    Subsequent calls return the cached instance without reloading the model.
    """
    global _reranker_instance

    if _reranker_instance is None:
        from backend.config import get_settings
        settings = get_settings()
        _reranker_instance = Reranker(model_name=settings.reranker_model)

    return _reranker_instance


def warm_up_reranker() -> None:
    """Pre-load the reranker model at application startup."""
    logger.info("Warming up reranker …")
    reranker = get_reranker()
    # Encode a dummy pair to trigger any lazy initialisation
    reranker.rerank("warmup query", [{"text": "warmup document"}], top_k=1)
    logger.info("Reranker ready.")
