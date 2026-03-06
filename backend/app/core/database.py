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
    Apply any pending Alembic migrations (equivalent to `alembic upgrade head`).
    If the alembic_version table doesn't exist yet, this also creates it and
    stamps the current revision — so `create_all` and Alembic never conflict.
    Falls back to `create_all` only if the Alembic config can't be located.
    """
    from pathlib import Path as _Path

    # Locate alembic.ini relative to this file (backend/alembic.ini)
    alembic_cfg_path = _Path(__file__).parent.parent.parent / "alembic.ini"
    if not alembic_cfg_path.exists():
        # Fallback: plain create_all (safe because checkfirst=True skips existing tables)
        logger.warning("alembic.ini not found at %s — falling back to create_all", alembic_cfg_path)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        return

    try:
        # Run alembic upgrade head in a thread pool (alembic is sync)
        import asyncio
        from alembic.config import Config as AlembicConfig
        from alembic import command as alembic_command

        def _upgrade():
            cfg = AlembicConfig(str(alembic_cfg_path))
            # Override sqlalchemy.url so alembic uses the same DB as the app
            settings = get_settings()
            cfg.set_main_option("sqlalchemy.url", settings.database_url)
            alembic_command.upgrade(cfg, "head")

        await asyncio.get_event_loop().run_in_executor(None, _upgrade)
        logger.info("Alembic migrations applied (upgrade head)")
    except Exception as exc:
        # Tables may already exist (e.g. created by a previous create_all call).
        # Stamp the DB at head so future runs skip this migration cleanly.
        if "already exists" in str(exc):
            logger.warning(
                "Tables already exist — stamping alembic_version at head. (%s)", exc
            )
            import asyncio
            from alembic.config import Config as AlembicConfig
            from alembic import command as alembic_command

            def _stamp():
                cfg = AlembicConfig(str(alembic_cfg_path))
                settings = get_settings()
                cfg.set_main_option("sqlalchemy.url", settings.database_url)
                alembic_command.stamp(cfg, "head")

            await asyncio.get_event_loop().run_in_executor(None, _stamp)
            logger.info("Alembic version stamped at head")
        else:
            raise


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
