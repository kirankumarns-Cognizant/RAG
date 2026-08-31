"""
backend/models/feedback.py
SQLAlchemy ORM model and Pydantic schemas for user feedback.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.models.database import Base


# ── SQLAlchemy ORM Model ──────────────────────────────────────────────────────

class FeedbackEntry(Base):
    """Stores user feedback for each chatbot response."""

    __tablename__ = "feedback_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    session_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
        comment="UUID identifying the chat session",
    )

    query: Mapped[str] = mapped_column(
        String(2048),
        nullable=False,
        comment="The user's original query",
    )

    rewritten_query: Mapped[Optional[str]] = mapped_column(
        String(2048),
        nullable=True,
        comment="Query after agentic rewriting (if applicable)",
    )

    answer: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="The generated answer shown to the user",
    )

    # Store as JSON string (SQLite has no native JSON column)
    _retrieved_chunk_ids: Mapped[Optional[str]] = mapped_column(
        "retrieved_chunk_ids",
        Text,
        nullable=True,
        comment="JSON-encoded list of ChromaDB chunk IDs used in the answer",
    )

    rating: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        comment="User rating 1–5",
    )

    comment: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Optional free-text comment from the user",
    )

    llm_provider: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="unknown",
        comment="LLM provider used for this response",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="Timestamp when the feedback was submitted",
    )

    # ── Property helpers for JSON list field ──────────────────────────────────

    @property
    def retrieved_chunk_ids(self) -> List[str]:
        """Deserialise chunk IDs from JSON string."""
        if self._retrieved_chunk_ids:
            try:
                return json.loads(self._retrieved_chunk_ids)
            except (json.JSONDecodeError, TypeError):
                return []
        return []

    @retrieved_chunk_ids.setter
    def retrieved_chunk_ids(self, value: List[str]) -> None:
        """Serialise chunk IDs to JSON string."""
        self._retrieved_chunk_ids = json.dumps(value) if value is not None else None

    def __repr__(self) -> str:
        return (
            f"<FeedbackEntry id={self.id} session={self.session_id!r} "
            f"rating={self.rating} created_at={self.created_at}>"
        )


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class FeedbackCreate(BaseModel):
    """Schema for submitting new feedback."""

    session_id: str = Field(..., description="UUID of the chat session")
    query: str = Field(..., description="Original user query", max_length=2048)
    rewritten_query: Optional[str] = Field(
        default=None,
        description="Rewritten query if applicable",
        max_length=2048,
    )
    answer: str = Field(..., description="Answer that was shown to the user")
    retrieved_chunk_ids: List[str] = Field(
        default_factory=list,
        description="ChromaDB chunk IDs used in the answer",
    )
    rating: int = Field(
        ...,
        ge=1,
        le=5,
        description="User rating from 1 (poor) to 5 (excellent)",
    )
    comment: Optional[str] = Field(
        default=None,
        description="Optional free-text comment",
    )
    llm_provider: str = Field(
        default="unknown",
        description="LLM provider used",
    )

    @field_validator("rating")
    @classmethod
    def validate_rating(cls, v: int) -> int:
        if not (1 <= v <= 5):
            raise ValueError("Rating must be between 1 and 5.")
        return v


class FeedbackResponse(BaseModel):
    """Schema for the API response after submitting feedback."""

    id: int
    session_id: str
    query: str
    rewritten_query: Optional[str]
    answer: str
    retrieved_chunk_ids: List[str]
    rating: int
    comment: Optional[str]
    llm_provider: str
    created_at: datetime

    model_config = {"from_attributes": True}

    @classmethod
    def from_orm_entry(cls, entry: FeedbackEntry) -> "FeedbackResponse":
        """Build a FeedbackResponse from a FeedbackEntry ORM object."""
        return cls(
            id=entry.id,
            session_id=entry.session_id,
            query=entry.query,
            rewritten_query=entry.rewritten_query,
            answer=entry.answer,
            retrieved_chunk_ids=entry.retrieved_chunk_ids,
            rating=entry.rating,
            comment=entry.comment,
            llm_provider=entry.llm_provider,
            created_at=entry.created_at,
        )
