"""
backend/core/vectorstore.py
ChromaDB-backed vector store.
Embeddings are managed externally (not by ChromaDB's built-in functions).
"""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Wraps a ChromaDB PersistentClient and provides CRUD operations
    for document chunks.

    IDs are deterministic, derived from ``source_file + chunk_index``
    so that re-ingesting a file replaces existing chunks cleanly.
    """

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
    ) -> None:
        from backend.utils.exceptions import VectorStoreError

        try:
            import chromadb

            os.makedirs(persist_dir, exist_ok=True)
            self._client = chromadb.PersistentClient(path=persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._collection_name = collection_name
            logger.info(
                "VectorStore ready: collection='%s', persist_dir='%s'",
                collection_name,
                persist_dir,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialise ChromaDB: {exc}",
                cause=exc,
            ) from exc

    # ── Write operations ──────────────────────────────────────────────────────

    def upsert(self, chunks: list[dict], embeddings: np.ndarray) -> None:
        """
        Insert or update chunks with their pre-computed embeddings.

        Parameters
        ----------
        chunks : list[dict]
            Each chunk must have "text", "metadata", and "chunk_index".
        embeddings : np.ndarray
            Shape (len(chunks), embedding_dim), float32.
        """
        from backend.utils.exceptions import VectorStoreError

        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})"
            )

        try:
            ids = [_make_chunk_id(c) for c in chunks]
            documents = [c["text"] for c in chunks]
            metadatas = [_sanitise_metadata(c.get("metadata", {})) for c in chunks]
            embeddings_list = embeddings.tolist()

            # ChromaDB upsert: insert new, replace existing
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings_list,
                documents=documents,
                metadatas=metadatas,
            )
            logger.debug("Upserted %d chunks to collection '%s'.", len(chunks), self._collection_name)

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to upsert chunks: {exc}",
                cause=exc,
            ) from exc

    def delete_by_source(self, source_file: str) -> int:
        """
        Remove all chunks that originated from ``source_file``.

        Returns
        -------
        int
            Number of chunks deleted.
        """
        from backend.utils.exceptions import VectorStoreError

        try:
            results = self._collection.get(
                where={"source_file": source_file},
                include=[],
            )
            ids = results.get("ids", [])
            if ids:
                self._collection.delete(ids=ids)
                logger.info("Deleted %d chunks for source '%s'.", len(ids), source_file)
            return len(ids)

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete chunks for source '{source_file}': {exc}",
                cause=exc,
            ) from exc

    # ── Read operations ───────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: np.ndarray,
        n_results: int = 20,
        filter_metadata: dict | None = None,
    ) -> list[dict]:
        """
        Vector similarity search.

        Parameters
        ----------
        query_embedding : np.ndarray
            1-D array of shape (embedding_dim,).
        n_results : int
            Number of results to retrieve.
        filter_metadata : dict | None
            Optional ChromaDB ``where`` filter dict.

        Returns
        -------
        list[dict]
            Each item: {"text": str, "metadata": dict, "distance": float, "id": str}
        """
        from backend.utils.exceptions import NoResultsError, VectorStoreError

        try:
            count = self._collection.count()
            if count == 0:
                raise NoResultsError(
                    "The vector store is empty. Please ingest documents first.",
                    user_message="No documents have been ingested yet. Please upload documents first.",
                )

            actual_n = min(n_results, count)

            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding.tolist()],
                "n_results": actual_n,
                "include": ["documents", "metadatas", "distances"],
            }
            if filter_metadata:
                kwargs["where"] = filter_metadata

            results = self._collection.query(**kwargs)

            output: list[dict] = []
            ids = results.get("ids", [[]])[0]
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            dists = results.get("distances", [[]])[0]

            for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
                output.append({
                    "text": doc_text,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "id": chunk_id,
                })

            if not output:
                raise NoResultsError(
                    "Query returned no results.",
                    user_message="No relevant documents found for your query.",
                )

            return output

        except NoResultsError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Query failed: {exc}",
                cause=exc,
            ) from exc

    def list_sources(self, knowledge_domain: str | None = None) -> list[str]:
        """Return a sorted list of unique source files indexed in the store.

        If ``knowledge_domain`` is provided, only return sources tagged with that domain.
        """
        from backend.utils.exceptions import VectorStoreError

        try:
            kwargs: dict[str, Any] = {"include": ["metadatas"]}
            if knowledge_domain:
                kwargs["where"] = {"knowledge_domain": knowledge_domain}
            results = self._collection.get(**kwargs)
            metadatas = results.get("metadatas") or []
            sources = sorted({
                m.get("source_file", "")
                for m in metadatas
                if m and m.get("source_file")
            })
            return sources

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to list sources: {exc}",
                cause=exc,
            ) from exc

    def get_collection_stats(self, knowledge_domain: str | None = None) -> dict:
        """
        Return basic stats about the collection.

        Returns
        -------
        dict
            {
                "total_chunks": int,
                "sources": list[str],
                "source_count": int,
                "collection_name": str,
            }
        """
        from backend.utils.exceptions import VectorStoreError

        try:
            count = self._collection.count()
            sources = self.list_sources(knowledge_domain=knowledge_domain)
            return {
                "total_chunks": count,
                "sources": sources,
                "source_count": len(sources),
                "collection_name": self._collection_name,
            }

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to get collection stats: {exc}",
                cause=exc,
            ) from exc


# ── Singleton ─────────────────────────────────────────────────────────────────

_vectorstore_instance: Optional[VectorStore] = None


def get_vectorstore() -> VectorStore:
    """Return the global VectorStore singleton."""
    global _vectorstore_instance

    if _vectorstore_instance is None:
        from backend.config import get_settings
        settings = get_settings()
        _vectorstore_instance = VectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
        )

    return _vectorstore_instance


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_chunk_id(chunk: dict) -> str:
    """
    Generate a deterministic ID from source_file + chunk_index.
    Uses an MD5 hash to keep IDs short and ChromaDB-safe.
    """
    source_file = chunk.get("metadata", {}).get("source_file", "")
    chunk_index = chunk.get("chunk_index", 0)
    raw = f"{source_file}::{chunk_index}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _sanitise_metadata(metadata: dict) -> dict:
    """
    ChromaDB metadata values must be str | int | float | bool.
    Convert None → empty string, and remove unsupported types.
    """
    sanitised: dict = {}
    for key, val in metadata.items():
        if val is None:
            sanitised[key] = ""
        elif isinstance(val, (str, int, float, bool)):
            sanitised[key] = val
        else:
            sanitised[key] = str(val)
    return sanitised
