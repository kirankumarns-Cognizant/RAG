"""
backend/core/retriever.py
Orchestrates the full retrieval pipeline:
  1. Embed query
  2. Vector search (ChromaDB)
  3. Rerank (CrossEncoder)
  4. Optional feedback-based query rewriting
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class Retriever:
    """
    High-level retrieval orchestrator that combines embedding, vector search,
    and reranking into a single interface.
    """

    def __init__(self) -> None:
        from backend.core.embedder import get_embedder
        from backend.core.reranker import get_reranker
        from backend.core.vectorstore import get_vectorstore

        self._embedder = get_embedder()
        self._reranker = get_reranker()
        self._vectorstore = get_vectorstore()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        knowledge_domain: str | None = None,
    ) -> list[dict]:
        """
        Run the full retrieval pipeline for a query.

        Steps:
        1. Embed the query with the BGE query prefix.
        2. Retrieve up to ``max_candidates`` chunks from ChromaDB.
        3. Rerank and return top ``top_k`` chunks.

        Parameters
        ----------
        query : str
            The user's natural-language query.
        top_k : int
            Number of final chunks to return after reranking.
        knowledge_domain : str | None
            If provided, restricts retrieval to chunks tagged with this domain.

        Returns
        -------
        list[dict]
            Ranked chunks, each dict containing "text", "metadata",
            "distance", "id", and "rerank_score".
        """
        from backend.config import get_settings
        from backend.utils.exceptions import NoResultsError

        settings = get_settings()
        max_candidates = settings.max_retrieval_candidates

        # Step 1: embed query
        query_embedding = self._embedder.embed_query(query)

        # Step 2: vector search (filtered by domain if provided)
        filter_metadata = {"knowledge_domain": knowledge_domain} if knowledge_domain else None
        candidates = self._vectorstore.query(
            query_embedding=query_embedding,
            n_results=max_candidates,
            filter_metadata=filter_metadata,
        )

        if not candidates:
            raise NoResultsError(
                f"Vector store returned no results for query: {query!r}",
            )

        # Step 3: rerank
        ranked = self._reranker.rerank(query=query, candidates=candidates, top_k=top_k)

        return ranked

    def retrieve_with_feedback_adjustment(
        self,
        query: str,
        feedback_store,  # SQLAlchemy Session or similar
        top_k: int = 5,
    ) -> tuple[list[dict], str]:
        """
        Retrieve with optional query rewriting based on past feedback.

        If similar queries have been rated poorly (rating <= 2), attempt to
        enrich the query using terms from highly-rated (rating >= 4) past
        queries.  Returns both the retrieved chunks and the (possibly
        rewritten) query string.

        Parameters
        ----------
        query : str
            The user's original query.
        feedback_store
            A SQLAlchemy Session used to look up past FeedbackEntry records.
        top_k : int
            Number of final chunks to return.

        Returns
        -------
        tuple[list[dict], str]
            (ranked_chunks, effective_query)
        """
        effective_query = query

        try:
            from sqlalchemy.orm import Session
            from backend.models.feedback import FeedbackEntry

            if isinstance(feedback_store, Session):
                # Find low-rated queries similar to the current one
                low_rated = (
                    feedback_store.query(FeedbackEntry)
                    .filter(FeedbackEntry.rating <= 2)
                    .order_by(FeedbackEntry.created_at.desc())
                    .limit(20)
                    .all()
                )

                # Find high-rated queries
                high_rated = (
                    feedback_store.query(FeedbackEntry)
                    .filter(FeedbackEntry.rating >= 4)
                    .order_by(FeedbackEntry.created_at.desc())
                    .limit(20)
                    .all()
                )

                query_lower = query.lower()

                # Check if current query resembles any low-rated query
                is_low_rated_territory = any(
                    _query_similarity(query_lower, entry.query.lower()) > 0.3
                    for entry in low_rated
                    if entry.query
                )

                if is_low_rated_territory and high_rated:
                    # Extract salient domain terms from high-rated queries
                    domain_terms = _extract_domain_terms(
                        [e.query for e in high_rated if e.query]
                    )
                    if domain_terms:
                        effective_query = f"{' '.join(domain_terms[:3])} {query}"
                        logger.info(
                            "Query rewritten from %r to %r based on feedback.",
                            query,
                            effective_query,
                        )

        except Exception as exc:
            logger.warning("Feedback adjustment skipped due to error: %s", exc)

        chunks = self.retrieve(query=effective_query, top_k=top_k)
        return chunks, effective_query


# ── Singleton ─────────────────────────────────────────────────────────────────

_retriever_instance: Optional[Retriever] = None


def get_retriever() -> Retriever:
    """Return the global Retriever singleton."""
    global _retriever_instance

    if _retriever_instance is None:
        _retriever_instance = Retriever()

    return _retriever_instance


# ── Helper functions ──────────────────────────────────────────────────────────

def _query_similarity(a: str, b: str) -> float:
    """
    Rough token-overlap similarity between two query strings.
    Returns a value in [0, 1].
    """
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


def _extract_domain_terms(queries: list[str], top_n: int = 10) -> list[str]:
    """
    Extract the most common non-stopword tokens from a list of query strings.
    Returns up to ``top_n`` terms sorted by frequency descending.
    """
    import re
    from collections import Counter

    STOPWORDS = {
        "what", "how", "why", "when", "where", "who", "which",
        "is", "are", "was", "were", "do", "does", "did",
        "the", "a", "an", "in", "on", "at", "for", "of", "to",
        "and", "or", "but", "not", "with", "from", "this", "that",
        "can", "will", "should", "would", "could", "may", "might",
        "be", "been", "being", "have", "has", "had",
    }

    counter: Counter = Counter()
    for query in queries:
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", query.lower())
        for token in tokens:
            if token not in STOPWORDS:
                counter[token] += 1

    return [term for term, _ in counter.most_common(top_n)]
