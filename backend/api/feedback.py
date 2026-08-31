"""
backend/api/feedback.py
Feedback submission and statistics endpoints.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.models.database import get_db
from backend.models.feedback import FeedbackCreate, FeedbackEntry, FeedbackResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/feedback", tags=["feedback"])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rag_exception_response(exc) -> JSONResponse:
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

@router.post("/submit", response_model=None)
async def submit_feedback(
    payload: FeedbackCreate,
    db: Session = Depends(get_db),
) -> JSONResponse:
    """
    Store user feedback for a chatbot response.

    Accepts a FeedbackCreate payload and persists it to SQLite.
    Returns the created FeedbackResponse.
    """
    try:
        entry = FeedbackEntry(
            session_id=payload.session_id,
            query=payload.query,
            rewritten_query=payload.rewritten_query,
            answer=payload.answer,
            rating=payload.rating,
            comment=payload.comment,
            llm_provider=payload.llm_provider,
        )
        entry.retrieved_chunk_ids = payload.retrieved_chunk_ids

        db.add(entry)
        db.commit()
        db.refresh(entry)

        logger.info(
            "Feedback saved: id=%d session=%s rating=%d",
            entry.id,
            entry.session_id,
            entry.rating,
        )

        response = FeedbackResponse.from_orm_entry(entry)
        return JSONResponse(
            status_code=201,
            content=response.model_dump(mode="json"),
        )

    except Exception as exc:
        db.rollback()
        logger.error("Failed to save feedback: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "user_visible": True,
                "ui_treatment": "toast",
                "user_message": "Failed to save your feedback. Please try again.",
                "detail": str(exc),
            },
        )


@router.get("/stats")
async def get_feedback_stats(db: Session = Depends(get_db)) -> JSONResponse:
    """
    Return aggregate statistics about submitted feedback.

    Includes:
    - Overall average rating and total count
    - Low-rated query patterns (rating <= 2)
    - Top queries by frequency
    - Rating distribution
    """
    try:
        total_count = db.query(func.count(FeedbackEntry.id)).scalar() or 0
        avg_rating = db.query(func.avg(FeedbackEntry.rating)).scalar()

        if avg_rating is not None:
            avg_rating = round(float(avg_rating), 2)
        else:
            avg_rating = 0.0

        # Rating distribution
        rating_rows = (
            db.query(FeedbackEntry.rating, func.count(FeedbackEntry.id).label("count"))
            .group_by(FeedbackEntry.rating)
            .all()
        )
        rating_distribution = {str(row.rating): row.count for row in rating_rows}

        # Low-rated queries (rating <= 2) - patterns for improvement
        low_rated_entries = (
            db.query(FeedbackEntry)
            .filter(FeedbackEntry.rating <= 2)
            .order_by(FeedbackEntry.created_at.desc())
            .limit(20)
            .all()
        )
        low_rated_patterns: List[Dict[str, Any]] = []
        for entry in low_rated_entries:
            low_rated_patterns.append({
                "query": entry.query,
                "rating": entry.rating,
                "comment": entry.comment,
                "session_id": entry.session_id,
            })

        # Top queries by frequency
        top_query_rows = (
            db.query(
                FeedbackEntry.query,
                func.count(FeedbackEntry.id).label("count"),
                func.avg(FeedbackEntry.rating).label("avg_rating"),
            )
            .group_by(FeedbackEntry.query)
            .order_by(func.count(FeedbackEntry.id).desc())
            .limit(10)
            .all()
        )
        top_queries: List[Dict[str, Any]] = []
        for row in top_query_rows:
            top_queries.append({
                "query": row.query,
                "count": row.count,
                "avg_rating": round(float(row.avg_rating or 0), 2),
            })

        # Recent feedback
        recent_entries = (
            db.query(FeedbackEntry)
            .order_by(FeedbackEntry.created_at.desc())
            .limit(5)
            .all()
        )
        recent_feedback: List[Dict[str, Any]] = []
        for entry in recent_entries:
            recent_feedback.append({
                "id": entry.id,
                "query": entry.query[:100],
                "rating": entry.rating,
                "comment": entry.comment,
                "llm_provider": entry.llm_provider,
                "created_at": entry.created_at.isoformat() if entry.created_at else None,
            })

        return JSONResponse(
            status_code=200,
            content={
                "total_count": total_count,
                "avg_rating": avg_rating,
                "rating_distribution": rating_distribution,
                "low_rated_patterns": low_rated_patterns,
                "top_queries": top_queries,
                "recent_feedback": recent_feedback,
            },
        )

    except Exception as exc:
        logger.error("Failed to fetch feedback stats: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": True,
                "user_visible": False,
                "ui_treatment": "toast",
                "user_message": "Failed to retrieve feedback statistics.",
                "detail": str(exc),
            },
        )
