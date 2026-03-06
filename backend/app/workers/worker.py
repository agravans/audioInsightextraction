"""Async SQLite-backed worker with atomic lock_token claim + state machine."""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import time
import traceback
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db_context
from app.core.settings import get_settings
from app.models.db import Run, RunStatus, StageEvent, StageStatus
from app.services.sse_manager import sse_manager

logger = logging.getLogger(__name__)

WORKER_ID = f"worker-{os.getpid()}-{secrets.token_hex(4)}"


class StageEmitter:
    """Helper to emit stage events to DB + SSE simultaneously."""

    def __init__(self, db: AsyncSession, run_id: str):
        self._db = db
        self._run_id = run_id
        self._seq = 0

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    async def start(self, stage_name: str, message: Optional[str] = None) -> StageEvent:
        event = StageEvent(
            run_id=self._run_id,
            stage_name=stage_name,
            status=StageStatus.started,
            message=message,
            started_at=datetime.now(timezone.utc),
            seq=self._next_seq(),
        )
        self._db.add(event)
        await self._db.flush()
        await sse_manager.publish(
            self._run_id,
            event_type="stage_start",
            stage_name=stage_name,
            status="started",
            message=message,
            seq=event.seq,
        )
        return event

    async def update(self, stage_name: str, message: str) -> None:
        """Send a live progress message for a running stage (SSE only, no DB write)."""
        await sse_manager.publish(
            self._run_id,
            event_type="stage_progress",
            stage_name=stage_name,
            status="running",
            message=message,
        )

    async def succeed(
        self,
        event: StageEvent,
        message: Optional[str] = None,
        metrics: Optional[dict] = None,
        cost_usd: float = 0.0,
        billed_units: Optional[float] = None,
        billed_unit_type: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        event.status = StageStatus.succeeded
        event.message = message
        event.finished_at = now
        if event.started_at:
            event.duration_sec = (now - event.started_at).total_seconds()
        event.metrics = metrics
        event.cost_usd = cost_usd
        event.billed_units = billed_units
        event.billed_unit_type = billed_unit_type
        event.seq = self._next_seq()
        await self._db.flush()
        await sse_manager.publish(
            self._run_id,
            event_type="stage_end",
            stage_name=event.stage_name,
            status="succeeded",
            message=message,
            metrics=metrics,
            cost_usd=cost_usd,
            seq=event.seq,
        )

    async def fail(self, event: StageEvent, error: str) -> None:
        now = datetime.now(timezone.utc)
        event.status = StageStatus.failed
        event.message = error
        event.finished_at = now
        if event.started_at:
            event.duration_sec = (now - event.started_at).total_seconds()
        event.seq = self._next_seq()
        await self._db.flush()
        await sse_manager.publish(
            self._run_id,
            event_type="stage_end",
            stage_name=event.stage_name,
            status="failed",
            message=error,
            seq=event.seq,
        )

    async def skip(self, stage_name: str, reason: str) -> None:
        event = StageEvent(
            run_id=self._run_id,
            stage_name=stage_name,
            status=StageStatus.skipped,
            message=reason,
            started_at=datetime.now(timezone.utc),
            finished_at=datetime.now(timezone.utc),
            duration_sec=0,
            seq=self._next_seq(),
        )
        self._db.add(event)
        await self._db.flush()
        await sse_manager.publish(
            self._run_id,
            event_type="stage_end",
            stage_name=stage_name,
            status="skipped",
            message=reason,
            seq=event.seq,
        )

    async def emit_metrics(self, stage_name: str, metrics: dict, cost_usd: float = 0.0) -> None:
        await sse_manager.publish(
            self._run_id,
            event_type="stage_metrics",
            stage_name=stage_name,
            metrics=metrics,
            cost_usd=cost_usd,
        )


async def _check_stage_already_succeeded(db: AsyncSession, run_id: str, stage_name: str) -> bool:
    """Idempotency check — return True if stage already succeeded."""
    result = await db.execute(
        select(StageEvent).where(
            StageEvent.run_id == run_id,
            StageEvent.stage_name == stage_name,
            StageEvent.status == StageStatus.succeeded,
        )
    )
    return result.scalar_one_or_none() is not None


async def _atomic_claim_run(db: AsyncSession) -> Optional[Run]:
    """
    Atomically claim a queued run using lock_token.
    Returns the claimed Run or None if nothing to process.
    """
    # Find oldest queued run
    result = await db.execute(
        select(Run)
        .where(Run.status == RunStatus.queued, Run.lock_token.is_(None))
        .order_by(Run.created_at.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    run = result.scalar_one_or_none()
    if run is None:
        return None

    lock_token = secrets.token_hex(32)
    run.lock_token = lock_token
    run.claimed_by = WORKER_ID
    run.status = RunStatus.running
    run.started_at = datetime.now(timezone.utc)
    await db.flush()
    return run


async def _check_cancel_requested(db: AsyncSession, run_id: str) -> bool:
    """Check if cancellation was requested for this run."""
    result = await db.execute(select(Run.cancel_requested).where(Run.id == run_id))
    row = result.scalar_one_or_none()
    return bool(row)


class WorkerLoop:
    """Main worker loop — polls DB for queued runs and executes them."""

    def __init__(self):
        self._settings = get_settings()
        self._running = True

    async def run(self) -> None:
        logger.info("Worker %s started (poll interval: %.1fs)", WORKER_ID, self._settings.worker_poll_interval_sec)
        while self._running:
            try:
                processed = await self._process_one()
                if not processed:
                    await asyncio.sleep(self._settings.worker_poll_interval_sec)
            except asyncio.CancelledError:
                logger.info("Worker %s cancelled", WORKER_ID)
                break
            except Exception:
                logger.exception("Worker loop error")
                await asyncio.sleep(5)

    async def _process_one(self) -> bool:
        """Try to claim and process one run. Returns True if a run was processed."""
        async with get_db_context() as db:
            run = await _atomic_claim_run(db)
            if run is None:
                return False
            run_id = run.id
            logger.info("Worker %s claimed run %s (profile=%s)", WORKER_ID, run_id, run.profile_id)

        # Process in separate DB session to avoid long-running transactions
        await self._execute_run(run_id)
        return True

    async def _execute_run(self, run_id: str) -> None:
        start_time = time.monotonic()
        try:
            from app.pipelines.runner import PipelineRunner
            runner = PipelineRunner(run_id)
            await runner.execute()
        except Exception:
            error = traceback.format_exc()
            logger.error("Run %s failed:\n%s", run_id, error)
            async with get_db_context() as db:
                result = await db.execute(select(Run).where(Run.id == run_id))
                run = result.scalar_one_or_none()
                if run:
                    run.status = RunStatus.failed
                    run.error_message = error[-2000:]  # truncate
                    run.finished_at = datetime.now(timezone.utc)
                    run.duration_sec = time.monotonic() - start_time
                    await db.flush()
            await sse_manager.publish(run_id, "run_status", status="failed", message="Pipeline failed")
            await sse_manager.close_stream(run_id)
