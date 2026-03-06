"""Async SQLAlchemy engine + session factory."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.core.settings import get_settings
from app.models.db import Base  # noqa: F401 — needed so metadata is populated

logger = logging.getLogger(__name__)


def _get_engine():
    settings = get_settings()
    db_url = settings.database_url

    # Ensure the data directory exists
    if "sqlite" in db_url:
        db_path = db_url.split("///")[-1]
        if db_path and not db_path.startswith(":"):
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    connect_args = {}
    kwargs = {}

    if "sqlite" in db_url:
        connect_args = {"check_same_thread": False}
        kwargs = {
            "poolclass": StaticPool,
            "connect_args": connect_args,
        }

    return create_async_engine(
        db_url,
        echo=False,
        **kwargs,
    )


engine = _get_engine()

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def init_db() -> None:
    """
    Create all tables if they don't exist (idempotent via checkfirst=True).
    Uses SQLAlchemy metadata directly — avoids Alembic executor deadlocks on startup.
    Run `alembic upgrade head` manually for schema migrations after changes.
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables ensured (create_all checkfirst=True)")


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency — yields an async DB session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@asynccontextmanager
async def get_db_context() -> AsyncGenerator[AsyncSession, None]:
    """Context manager version for non-FastAPI code (worker, scripts)."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
