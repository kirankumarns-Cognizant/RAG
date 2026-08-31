"""
backend/config.py
Application configuration using pydantic-settings.
Reads all values from .env file and environment variables.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Optional

import httpx
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM Provider ──────────────────────────────────────────────────────────
    llm_provider: str = Field(default="anthropic", description="LLM provider: anthropic | openai | ollama")

    # Anthropic
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    anthropic_model: str = Field(default="claude-sonnet-4-6", description="Anthropic model name")

    # OpenAI
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(default="gpt-4o", description="OpenAI model name")

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama base URL")
    ollama_model: str = Field(default="llama3.1", description="Ollama model name")

    # ── Embedding / Reranker ──────────────────────────────────────────────────
    embedding_model: str = Field(default="BAAI/bge-large-en-v1.5", description="SentenceTransformer embedding model")
    reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3", description="CrossEncoder reranker model")

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_persist_dir: str = Field(default="./data/chroma_db", description="ChromaDB persistence directory")
    chroma_collection_name: str = Field(default="rag_documents", description="ChromaDB collection name")

    # ── Chunking ──────────────────────────────────────────────────────────────
    default_chunk_size: int = Field(default=512, description="Default chunk size in tokens")
    default_chunk_overlap: int = Field(default=64, description="Default chunk overlap in tokens")
    max_retrieval_candidates: int = Field(default=20, description="Max candidates before reranking")
    top_k_after_rerank: int = Field(default=5, description="Final top-k after reranking")

    # ── Backend ───────────────────────────────────────────────────────────────
    backend_host: str = Field(default="localhost", description="Backend host")
    backend_port: int = Field(default=8000, description="Backend port")

    # ── Feedback DB ───────────────────────────────────────────────────────────
    feedback_db_url: str = Field(default="sqlite:///./data/feedback.db", description="SQLAlchemy database URL")

    def get_llm_client(self) -> Any:
        """
        Return the appropriate LLM client based on LLM_PROVIDER.
        - anthropic  → anthropic.Anthropic instance
        - openai     → openai.OpenAI instance
        - ollama     → httpx.Client configured for the Ollama REST API
        """
        provider = self.llm_provider.lower()

        if provider == "anthropic":
            import anthropic  # noqa: PLC0415
            if not self.anthropic_api_key:
                raise ValueError("ANTHROPIC_API_KEY is not set in environment.")
            return anthropic.Anthropic(api_key=self.anthropic_api_key)

        elif provider == "openai":
            import openai  # noqa: PLC0415
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY is not set in environment.")
            return openai.OpenAI(api_key=self.openai_api_key)

        elif provider == "ollama":
            # Return a plain httpx client; callers use the Ollama REST API
            return httpx.Client(base_url=self.ollama_base_url, timeout=120.0)

        else:
            raise ValueError(
                f"Unknown LLM_PROVIDER '{self.llm_provider}'. "
                "Choose one of: anthropic, openai, ollama."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton."""
    return Settings()
