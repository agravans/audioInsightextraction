"""Audio Intelligence Studio — FastAPI application entry point."""
from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ─── Logging setup ────────────────────────────────────────────────────────────
# Uvicorn configures its own logger; set our app loggers to INFO so we can
# see worker, pipeline and adapter output in the console.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
    stream=sys.stdout,
    force=True,
)

from app.api.configs import router as configs_router
from app.api.keys import router as keys_router
from app.api.runs import router as runs_router
from app.core.database import init_db
from app.core.settings import get_settings

logger = logging.getLogger(__name__)

# ─── Worker task holder ───────────────────────────────────────────────────────
_worker_task: asyncio.Task | None = None


async def _recover_stale_runs() -> None:
    """
    On startup, find any runs left in 'running' or 'queued' state by a
    now-dead worker and re-queue them.

    Because every pipeline stage is idempotent (guarded by
    _check_stage_already_succeeded), the worker will skip already-finished
    stages and resume from the last checkpoint automatically — no work is
    repeated and no progress is lost across a server restart or hot-reload.
    """
    from sqlalchemy import select, or_
    from app.core.database import AsyncSessionLocal
    from app.models.db import Run, RunStatus

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Run).where(
                or_(Run.status == RunStatus.running, Run.status == RunStatus.queued)
            )
        )
        stale = result.scalars().all()
        if stale:
            for run in stale:
                prev_status = run.status.value
                # Reset to queued so the worker picks it up and resumes
                # from the last completed stage (idempotency handles the rest)
                run.status = RunStatus.queued
                run.started_at = None
                run.finished_at = None
                run.lock_token = None
                run.cancel_requested = False
                run.error_message = None
                logger.warning(
                    "Stale run %s (was %s) → re-queued for resume after server restart",
                    run.id,
                    prev_status,
                )
            await db.commit()
            logger.info(
                "Re-queued %d stale run(s) on startup — pipeline will resume from last checkpoint",
                len(stale),
            )
        else:
            logger.debug("No stale runs found on startup")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    settings = get_settings()
    logger.info("Starting Audio Intelligence Studio v%s", settings.version)

    # Initialize database
    await init_db()
    logger.info("Database initialized")

    # ── Stale-run recovery ──────────────────────────────────────────────────
    # Runs left in "running" or "queued" state from a previous process are
    # re-queued rather than cancelled.  Each pipeline stage is idempotent so
    # the worker resumes from the last completed checkpoint automatically.
    await _recover_stale_runs()

    # Ensure artifact directory exists
    settings.artifacts_path  # triggers mkdir

    # Start background worker in dev mode
    if settings.is_dev:
        from app.workers.worker import WorkerLoop
        global _worker_task
        worker = WorkerLoop()
        _worker_task = asyncio.create_task(worker.run())
        logger.info("Background worker started")

    yield

    # Shutdown
    if _worker_task is not None:
        _worker_task.cancel()
        try:
            await _worker_task
        except asyncio.CancelledError:
            pass
        logger.info("Worker stopped")


# ─── App factory ──────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Audio Intelligence Studio",
        description="YouTube/audio → transcript, topics, highlights, RAG chat",
        version=settings.version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ─── CORS ─────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.frontend_url, "http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )

    # ─── Routers ──────────────────────────────────────────────────────────────
    app.include_router(runs_router, prefix="/api/v1")
    app.include_router(keys_router, prefix="/api/v1")
    app.include_router(configs_router, prefix="/api/v1")

    # ─── Health ───────────────────────────────────────────────────────────────
    @app.get("/health", tags=["health"])
    async def health():
        settings = get_settings()

        # Check Ollama
        ollama_status = "unreachable"
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                resp = await client.get(f"{settings.ollama_base_url}/api/tags")
                if resp.status_code == 200:
                    models = resp.json().get("models", [])
                    ollama_status = f"ok ({len(models)} models)"
        except Exception:
            pass

        # Check DB
        db_status = "unknown"
        try:
            from app.core.database import AsyncSessionLocal
            from sqlalchemy import text
            async with AsyncSessionLocal() as s:
                await s.execute(text("SELECT 1"))
            db_status = "ok"
        except Exception as e:
            db_status = f"error: {e}"

        worker_status = "running" if _worker_task and not _worker_task.done() else "not_running"

        return {
            "status": "ok",
            "version": settings.version,
            "database": db_status,
            "worker": worker_status,
            "ollama": ollama_status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # ─── Error handlers ───────────────────────────────────────────────────────
    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    return app


app = create_app()
