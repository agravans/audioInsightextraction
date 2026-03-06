"""Run CRUD, transcript, insights, cancel, config, SSE endpoints."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import APIRouter, Depends, HTTPException, Query, Request, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.database import get_db
from app.core.settings import get_settings
from app.models.db import Artifact, ArtifactType, Run, RunStatus, StageEvent, StageStatus
from app.models.schemas import (
    ArtifactOut,
    CancelRunResponse,
    ChatRequest,
    ChatResponseOut,
    CitationOut,
    CostBreakdownItem,
    HighlightOut,
    HighlightScoreComponents,
    InsightsOut,
    ModerationCategories,
    ModerationEntryOut,
    RunConfigOut,
    RunCreateRequest,
    RunListOut,
    RunOut,
    SafetyOut,
    SpeakerMetrics,
    TopicOut,
    TopicWindowOut,
    TranscriptOut,
    UtteranceOut,
    VadMetrics,
)
from app.services.artifact_registry import ArtifactRegistry, get_run_artifacts_dir
from app.services.config_loader import resolve_run_config
from app.services.sse_manager import sse_manager

router = APIRouter(prefix="/runs", tags=["runs"])


def _new_id() -> str:
    from ulid import ULID
    return str(ULID())


# ─── Create Run ───────────────────────────────────────────────────────────────

@router.post("", response_model=RunOut, status_code=201)
async def create_run(
    body: RunCreateRequest,
    db: AsyncSession = Depends(get_db),
):
    if not body.source_url and not body.source_file:
        raise HTTPException(422, "Either source_url or source_file is required")

    resolved = resolve_run_config(body.profile_id, body.config_overrides)
    from app.services.config_loader import load_pricing
    pricing = load_pricing()

    run = Run(
        id=_new_id(),
        title=body.title or body.source_url or body.source_file,
        source_url=body.source_url,
        source_file=body.source_file,
        profile_id=body.profile_id,
        config_overrides=body.config_overrides,
        resolved_config=resolved,
        status=RunStatus.queued,
        cancel_requested=False,
        created_at=datetime.now(timezone.utc),
    )
    db.add(run)
    await db.flush()
    await db.refresh(run, ["stage_events", "artifacts"])
    return _run_to_schema(run)


# ─── List Runs ────────────────────────────────────────────────────────────────

@router.get("", response_model=list[RunListOut])
async def list_runs(
    status: Optional[str] = None,
    limit: int = Query(default=50, le=200),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    q = select(Run).order_by(Run.created_at.desc()).offset(offset).limit(limit)
    if status:
        q = q.where(Run.status == status)
    result = await db.execute(q)
    runs = result.scalars().all()
    return [_run_list_to_schema(r) for r in runs]


# ─── Get Run ──────────────────────────────────────────────────────────────────

@router.get("/{run_id}", response_model=RunOut)
async def get_run(run_id: str, db: AsyncSession = Depends(get_db)):
    run = await _get_run_or_404(run_id, db)
    return _run_to_schema(run)


# ─── Get Run Config ───────────────────────────────────────────────────────────

@router.get("/{run_id}/config", response_model=RunConfigOut)
async def get_run_config(run_id: str, db: AsyncSession = Depends(get_db)):
    run = await _get_run_or_404(run_id, db)
    return RunConfigOut(
        run_id=run_id,
        profile_id=run.profile_id,
        resolved_config=run.resolved_config or resolve_run_config(run.profile_id),
        config_overrides=run.config_overrides,
    )


# ─── Cancel Run ───────────────────────────────────────────────────────────────

@router.post("/{run_id}/cancel", response_model=CancelRunResponse)
async def cancel_run(run_id: str, db: AsyncSession = Depends(get_db)):
    run = await _get_run_or_404(run_id, db)
    if run.status in (RunStatus.succeeded, RunStatus.failed, RunStatus.cancelled):
        return CancelRunResponse(run_id=run_id, status=run.status, message="Run already finished")

    if run.status == RunStatus.queued:
        # Queued runs have no worker holding them — cancel immediately
        run.status = RunStatus.cancelled
        run.finished_at = datetime.now(timezone.utc)
        msg = "Cancelled before worker claimed it"
        sse_status = "cancelled"
    else:
        # Running run: ask the worker to stop at the next stage boundary
        run.cancel_requested = True
        msg = "Cancellation requested — worker will stop at next stage boundary"
        sse_status = "cancelling"

    await db.flush()
    await sse_manager.publish(run_id, "run_status", status=sse_status, message=msg)
    if sse_status == "cancelled":
        await sse_manager.close_stream(run_id)
    return CancelRunResponse(run_id=run_id, status=run.status, message=msg)


# ─── Transcript ───────────────────────────────────────────────────────────────

@router.get("/{run_id}/transcript", response_model=TranscriptOut)
async def get_transcript(
    run_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=100, le=500),
    speaker: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    await _get_run_or_404(run_id, db)
    registry = ArtifactRegistry(db)
    rows = await registry.read_jsonl_artifact(run_id, ArtifactType.utterances)

    if speaker:
        rows = [r for r in rows if r.get("speaker") == speaker]

    total = len(rows)
    start = (page - 1) * page_size
    end = start + page_size
    page_rows = rows[start:end]

    utterances = []
    for r in page_rows:
        utt = UtteranceOut(
            utt_id=r.get("utt_id", ""),
            t0=r.get("t0", 0.0),
            t1=r.get("t1", 0.0),
            speaker=r.get("speaker", "SPEAKER_00"),
            text=r.get("text", ""),
            confidence=r.get("confidence"),
            topic_id=r.get("topic_id"),
            safety_flags=r.get("safety_flags"),
            highlight_id=r.get("highlight_id"),
        )
        utterances.append(utt)

    return TranscriptOut(
        run_id=run_id,
        utterances=utterances,
        total_count=total,
        page=page,
        page_size=page_size,
        has_more=end < total,
    )


# ─── Insights ─────────────────────────────────────────────────────────────────

@router.get("/{run_id}/insights", response_model=InsightsOut)
async def get_insights(run_id: str, db: AsyncSession = Depends(get_db)):
    run = await _get_run_or_404(run_id, db)
    registry = ArtifactRegistry(db)

    # Topics
    topics = []
    topics_artifact = await registry.get_by_type(run_id, ArtifactType.topics)
    if topics_artifact:
        abs_path = registry.get_abs_path(topics_artifact)
        if abs_path.exists():
            async with aiofiles.open(abs_path, "r") as f:
                content = await f.read()
            reader = csv.DictReader(StringIO(content))
            for row in reader:
                topics.append(TopicOut(
                    topic_id=row.get("topic_id", ""),
                    label=row.get("label", ""),
                    keywords=json.loads(row.get("keywords", "[]")),
                    utterance_count=int(row.get("utterance_count", 0)),
                    first_t=float(row.get("first_t", 0)),
                    last_t=float(row.get("last_t", 0)),
                ))

    # Topic windows
    topic_windows = []
    tw_artifact = await registry.get_by_type(run_id, ArtifactType.topic_windows)
    if tw_artifact:
        abs_path = registry.get_abs_path(tw_artifact)
        if abs_path.exists():
            async with aiofiles.open(abs_path, "r") as f:
                content = await f.read()
            reader = csv.DictReader(StringIO(content))
            for row in reader:
                topics_in_window = json.loads(row.get("topics", "{}"))
                topic_windows.append(TopicWindowOut(
                    window_id=row.get("window_id", ""),
                    t0=float(row.get("t0", 0)),
                    t1=float(row.get("t1", 0)),
                    topics=topics_in_window,
                ))

    # Highlights
    highlights = []
    hl_data = await registry.read_json_artifact(run_id, ArtifactType.highlights)
    if hl_data and "highlights" in hl_data:
        for h in hl_data["highlights"]:
            sc = h.get("score_components", {})
            highlights.append(HighlightOut(
                highlight_id=h["highlight_id"],
                t0=h["t0"],
                t1=h["t1"],
                score_total=h.get("score_total", 0.0),
                score_components=HighlightScoreComponents(
                    turn_rate=sc.get("turn_rate", 0.0),
                    novelty=sc.get("novelty", 0.0),
                    safety=sc.get("safety", 0.0),
                    sentiment_spike=sc.get("sentiment_spike", 0.0),
                ),
                reason=h.get("reason", ""),
                snippet_path=h.get("snippet_path"),
                snippet_pending=h.get("snippet_pending", False),
                speaker=h.get("speaker"),
                text_preview=h.get("text_preview"),
            ))

    # Speakers
    speakers = []
    utt_rows = await registry.read_jsonl_artifact(run_id, ArtifactType.utterances)
    if utt_rows:
        speaker_stats: dict = {}
        for u in utt_rows:
            sp = u.get("speaker", "SPEAKER_00")
            dur = u.get("t1", 0) - u.get("t0", 0)
            if sp not in speaker_stats:
                speaker_stats[sp] = {"talk_time": 0, "count": 0, "turns": 0}
            speaker_stats[sp]["talk_time"] += dur
            speaker_stats[sp]["count"] += 1
        for sp, stats in speaker_stats.items():
            speakers.append(SpeakerMetrics(
                speaker_id=sp,
                talk_time_sec=round(stats["talk_time"], 2),
                utterance_count=stats["count"],
                avg_utterance_sec=round(stats["talk_time"] / max(stats["count"], 1), 2),
                turn_count=stats["count"],
            ))

    # VAD metrics from stage events
    vad_metrics = None
    result = await db.execute(
        select(StageEvent).where(
            StageEvent.run_id == run_id,
            StageEvent.stage_name == "vad_segment",
            StageEvent.status == StageStatus.succeeded,
        )
    )
    vad_event = result.scalar_one_or_none()
    if vad_event and vad_event.metrics:
        m = vad_event.metrics
        vad_metrics = VadMetrics(
            audio_minutes_raw=m.get("audio_minutes_raw", 0),
            audio_minutes_after_vad=m.get("audio_minutes_after_vad", 0),
            percent_saved=m.get("percent_saved", 0),
            num_segments=m.get("num_segments", 0),
            avg_segment_sec=m.get("avg_segment_sec", 0),
            p95_segment_sec=m.get("p95_segment_sec", 0),
        )

    # Cost breakdown
    result = await db.execute(
        select(StageEvent).where(
            StageEvent.run_id == run_id,
            StageEvent.status == StageStatus.succeeded,
        ).order_by(StageEvent.seq)
    )
    stage_events = result.scalars().all()
    cost_breakdown = []
    total_cost = 0.0
    total_duration = 0.0
    for ev in stage_events:
        cost = ev.cost_usd or 0.0
        total_cost += cost
        dur = ev.duration_sec or 0.0
        total_duration += dur
        cost_breakdown.append(CostBreakdownItem(
            stage=ev.stage_name,
            cost_usd=cost,
            billed_units=ev.billed_units,
            billed_unit_type=ev.billed_unit_type,
            duration_sec=dur,
        ))

    return InsightsOut(
        run_id=run_id,
        topics=topics,
        topic_windows=topic_windows,
        highlights=highlights,
        speakers=speakers,
        vad_metrics=vad_metrics,
        cost_breakdown=cost_breakdown,
        total_cost_usd=round(total_cost, 6),
        total_duration_sec=round(total_duration, 2),
    )


# ─── Artifacts ────────────────────────────────────────────────────────────────

@router.get("/{run_id}/artifacts", response_model=list[ArtifactOut])
async def list_artifacts(run_id: str, db: AsyncSession = Depends(get_db)):
    await _get_run_or_404(run_id, db)
    registry = ArtifactRegistry(db)
    artifacts = await registry.list_for_run(run_id)
    return [_artifact_to_schema(a) for a in artifacts]


@router.get("/{run_id}/artifact/{artifact_id}")
async def stream_artifact(
    run_id: str,
    artifact_id: str,
    db: AsyncSession = Depends(get_db),
):
    await _get_run_or_404(run_id, db)
    registry = ArtifactRegistry(db)
    artifact = await registry.get(run_id, artifact_id)
    if not artifact:
        raise HTTPException(404, "Artifact not found")

    abs_path = registry.get_abs_path(artifact)
    if not abs_path.exists():
        raise HTTPException(404, "Artifact file not found on disk")

    async def iter_file():
        async for chunk in registry.stream_artifact(artifact):
            yield chunk

    return StreamingResponse(
        iter_file(),
        media_type=artifact.mime_type or "application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{artifact.filename}"',
            "X-Content-Length": str(artifact.size_bytes or 0),
        },
    )


# ─── SSE Stream ───────────────────────────────────────────────────────────────

@router.get("/{run_id}/events/stream")
async def run_events_stream(run_id: str, db: AsyncSession = Depends(get_db)):
    """Server-Sent Events stream for run progress.

    Replays all historical stage events first so clients that connect
    mid-run see the full timeline immediately.
    """
    import json as _json
    run = await _get_run_or_404(run_id, db)

    # Snapshot of past events taken BEFORE subscribing to avoid races
    past_result = await db.execute(
        select(StageEvent).where(StageEvent.run_id == run_id).order_by(StageEvent.seq)
    )
    past_events = past_result.scalars().all()

    async def event_generator():
        # Replay historical events so new clients get the full picture
        for ev in past_events:
            evt_type = "stage_start" if ev.status == "started" else "stage_end"
            payload = {
                "event_type": evt_type,
                "run_id": run_id,
                "stage_name": ev.stage_name,
                "status": ev.status.value if hasattr(ev.status, "value") else str(ev.status),
                "message": ev.message,
                "metrics": ev.metrics,
                "cost_usd": ev.cost_usd,
                "duration_sec": ev.duration_sec,
                "seq": ev.seq,
            }
            yield f"event: {evt_type}\ndata: {_json.dumps(payload)}\n\n"

        # Stream future events via SSE manager
        async for chunk in sse_manager.subscribe(run_id):
            yield chunk

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─── Stage Events (historical) ───────────────────────────────────────────────

@router.get("/{run_id}/events", response_model=list[dict])
async def get_run_events(run_id: str, db: AsyncSession = Depends(get_db)):
    await _get_run_or_404(run_id, db)
    result = await db.execute(
        select(StageEvent)
        .where(StageEvent.run_id == run_id)
        .order_by(StageEvent.seq)
    )
    events = result.scalars().all()
    return [
        {
            "id": e.id,
            "run_id": e.run_id,
            "stage_name": e.stage_name,
            "status": e.status,
            "message": e.message,
            "started_at": e.started_at.isoformat() if e.started_at else None,
            "finished_at": e.finished_at.isoformat() if e.finished_at else None,
            "duration_sec": e.duration_sec,
            "cost_usd": e.cost_usd,
            "billed_units": e.billed_units,
            "billed_unit_type": e.billed_unit_type,
            "metrics": e.metrics,
            "seq": e.seq,
        }
        for e in events
    ]


# ─── Chat ─────────────────────────────────────────────────────────────────────

@router.post("/{run_id}/chat", response_model=ChatResponseOut)
async def chat_with_run(
    run_id: str,
    body: ChatRequest,
    db: AsyncSession = Depends(get_db),
):
    from app.services.rag_service import RagService

    run = await _get_run_or_404(run_id, db)
    if run.status != RunStatus.succeeded:
        raise HTTPException(400, "Run must be in 'succeeded' state to chat")

    rag = RagService(db)
    time_start = None
    time_end = None
    top_k = 6
    if body.retrieval_params:
        top_k = body.retrieval_params.top_k
        if body.retrieval_params.time_range:
            time_start, time_end = body.retrieval_params.time_range
    response = await rag.chat(
        run_id=run_id,
        query=body.message,
        time_filter_start=time_start,
        time_filter_end=time_end,
        top_k=top_k,
    )
    return response


# ─── File Upload ──────────────────────────────────────────────────────────────

@router.post("/upload", status_code=201)
async def upload_and_create_run(
    file: UploadFile = File(...),
    profile_id: str = Form(default="A"),
    title: Optional[str] = Form(default=None),
    db: AsyncSession = Depends(get_db),
):
    """Upload an audio/video file and create a run."""
    settings = get_settings()
    import uuid
    upload_id = str(uuid.uuid4())[:8]
    filename = f"upload_{upload_id}_{file.filename}"
    upload_dir = Path(settings.artifacts_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / filename

    async with aiofiles.open(dest, "wb") as f:
        content = await file.read()
        await f.write(content)

    run_req = RunCreateRequest(
        source_file=str(dest),
        profile_id=profile_id,
        title=title or file.filename,
    )
    return await create_run(run_req, db)


# ─── Helpers ──────────────────────────────────────────────────────────────────

async def _get_run_or_404(run_id: str, db: AsyncSession) -> Run:
    result = await db.execute(
        select(Run)
        .options(selectinload(Run.stage_events), selectinload(Run.artifacts))
        .where(Run.id == run_id)
    )
    run = result.scalar_one_or_none()
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    return run


def _run_to_schema(run: Run) -> RunOut:
    return RunOut(
        id=run.id,
        title=run.title,
        source_url=run.source_url,
        profile_id=run.profile_id,
        status=run.status,
        error_message=run.error_message,
        created_at=run.created_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        duration_sec=run.duration_sec,
        cost_usd_estimate=run.cost_usd_estimate,
        cost_usd_actual=run.cost_usd_actual,
        audio_duration_sec=run.audio_duration_sec,
        audio_title=run.audio_title,
        stage_events=[_stage_event_to_schema(e) for e in (run.stage_events or [])],
        artifacts=[_artifact_to_schema(a) for a in (run.artifacts or [])],
    )


def _run_list_to_schema(run: Run) -> RunListOut:
    return RunListOut(
        id=run.id,
        title=run.title,
        source_url=run.source_url,
        profile_id=run.profile_id,
        status=run.status,
        created_at=run.created_at,
        finished_at=run.finished_at,
        duration_sec=run.duration_sec,
        cost_usd_estimate=run.cost_usd_estimate,
        cost_usd_actual=run.cost_usd_actual,
        audio_title=run.audio_title,
    )


def _stage_event_to_schema(e: StageEvent):
    from app.models.schemas import StageEventOut
    return StageEventOut(
        id=e.id,
        run_id=e.run_id,
        stage_name=e.stage_name,
        status=e.status,
        message=e.message,
        started_at=e.started_at,
        finished_at=e.finished_at,
        duration_sec=e.duration_sec,
        cost_usd=e.cost_usd,
        billed_units=e.billed_units,
        billed_unit_type=e.billed_unit_type,
        metrics=e.metrics,
        seq=e.seq,
    )


def _artifact_to_schema(a: Artifact) -> ArtifactOut:
    return ArtifactOut(
        id=a.id,
        run_id=a.run_id,
        artifact_type=a.artifact_type,
        filename=a.filename,
        mime_type=a.mime_type,
        size_bytes=a.size_bytes,
        created_at=a.created_at,
    )
