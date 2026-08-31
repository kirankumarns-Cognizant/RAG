"""
backend/models/database.py
SQLAlchemy database setup.
Provides Base, engine, SessionLocal, get_db() dependency, and init_db().
"""

from __future__ import annotations

import logging
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)


def _get_db_url() -> str:
    """Load the database URL from settings."""
    try:
        from backend.config import get_settings
        return get_settings().feedback_db_url
    except Exception:
        return "sqlite:///./data/feedback.db"


def _ensure_data_dir(db_url: str) -> None:
    """
    For SQLite URLs, ensure the parent directory exists.
    """
    if db_url.startswith("sqlite:///"):
        path = db_url.replace("sqlite:///", "")
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)


# Build engine lazily so that settings are loaded before the engine is created
def _create_engine():
    db_url = _get_db_url()
    _ensure_data_dir(db_url)

    connect_args = {}
    if db_url.startswith("sqlite"):
        # Required for SQLite used from multiple threads (FastAPI)
        connect_args["check_same_thread"] = False

    return create_engine(
        db_url,
        connect_args=connect_args,
        echo=False,
    )


# Deferred initialisation – populated by init_db()
_engine = None
_SessionLocal = None


def get_engine():
    """Return the SQLAlchemy engine, creating it on first call."""
    global _engine
    if _engine is None:
        _engine = _create_engine()
    return _engine


def get_session_factory():
    """Return the sessionmaker, creating it on first call."""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=get_engine(),
        )
    return _SessionLocal


class Base(DeclarativeBase):
    """Declarative base class for all ORM models."""
    pass


def get_db():
    """
    FastAPI dependency that provides a SQLAlchemy Session per request.
    Usage::

        @router.get("/")
        def endpoint(db: Session = Depends(get_db)):
            ...
    """
    SessionLocal = get_session_factory()
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """
    Create all database tables defined in ORM models.
    Safe to call multiple times (CREATE TABLE IF NOT EXISTS semantics).
    """
    # Import all models so their tables are registered on Base.metadata
    from backend.models import feedback as _  # noqa: F401

    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialised.")
