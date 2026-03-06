"""PipelineRunner — orchestrates all stages with idempotency and cancel checks."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from sqlalchemy import select

from app.adapters.factory import (
    build_diarization_adapter,
    build_embed_adapter,
    build_llm_adapter,
    build_safety_adapter,
    build_stt_adapter,
)
from app.core.database import get_db_context
from app.models.db import Artifact, ArtifactType, Run, RunStatus, StageEvent, StageStatus
from app.pipelines.stages import (
    PipelineContext,
    stage_asr_transcribe,
    stage_audio_cleaning,
    stage_build_vector_index,
    stage_download_video,
    stage_embeddings_compute,
    stage_extract_audio,
    stage_extract_snippets,
    stage_generate_report,
    stage_highlights_extract,
    stage_llm_insights,
    stage_model_download,
    stage_safety_moderation,
    stage_segment_into_windows,
    stage_stitch_speakers,
    stage_topic_modeling,
    stage_vad_segment,
)
from app.services.artifact_registry import ArtifactRegistry, get_artifact_path, get_run_artifacts_dir
from app.services.cost_service import CostLedger
from app.services.sse_manager import sse_manager
from app.workers.worker import (
    StageEmitter,
    _check_cancel_requested,
    _check_stage_already_succeeded,
)

logger = logging.getLogger(__name__)


class _CancelledError(Exception):
    pass


class PipelineRunner:
    """Runs a full pipeline for a single run with idempotency and cancel support."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.ledger = CostLedger()

    async def execute(self) -> None:
        start_time = time.monotonic()
        logger.info("PipelineRunner starting for run %s", self.run_id)

        async with get_db_context() as db:
            result = await db.execute(select(Run).where(Run.id == self.run_id))
            run = result.scalar_one()

            resolved_config = run.resolved_config or {}
            emitter = StageEmitter(db, self.run_id)
            registry = ArtifactRegistry(db)

            ctx = PipelineContext(
                run_id=self.run_id,
                source_url=run.source_url,
                source_file=run.source_file,
                resolved_config=resolved_config,
                emitter=emitter,
                registry=registry,
                db=db,
            )

            # Build adapters (may raise RequiresApiKeyError)
            stt_adapter = await build_stt_adapter(resolved_config, db)
            embed_adapter = await build_embed_adapter(resolved_config, db)
            llm_adapter = await build_llm_adapter(resolved_config, db)
            safety_adapter = await build_safety_adapter(resolved_config, db)
            diar_adapter = await build_diarization_adapter(resolved_config, db)

            try:
                # ── Stage 0: Model download ──────────────────────────────────
                if not await _check_stage_already_succeeded(db, self.run_id, "model_download"):
                    await self._check_cancel(db)
                    await stage_model_download(ctx)

                # ── Stage 1: Download video or use uploaded file ──────────────
                video_path: Optional[str] = run.source_file
                title: Optional[str] = None

                if run.source_url and not run.source_file:
                    if not await _check_stage_already_succeeded(db, self.run_id, "download_video"):
                        await self._check_cancel(db)
                        dl_result = await stage_download_video(ctx)
                        video_path = dl_result["video_path"]
                        title = dl_result.get("title")
                    else:
                        art = await registry.get_by_type(self.run_id, ArtifactType.audio_raw)
                        if art:
                            video_path = str(registry.get_abs_path(art))

                if not video_path:
                    raise RuntimeError("No source video/audio path available")

                # ── Stage 2: Extract audio ────────────────────────────────────
                audio_raw_path: Optional[str] = None
                if not await _check_stage_already_succeeded(db, self.run_id, "extract_audio"):
                    await self._check_cancel(db)
                    audio_raw_path = await stage_extract_audio(ctx, video_path)
                else:
                    art = await registry.get_by_type(self.run_id, ArtifactType.audio_raw)
                    audio_raw_path = str(registry.get_abs_path(art)) if art else video_path

                # ── Stage 3: Audio cleaning ───────────────────────────────────
                audio_clean_path: Optional[str] = None
                if not await _check_stage_already_succeeded(db, self.run_id, "audio_cleaning"):
                    await self._check_cancel(db)
                    audio_clean_path = await stage_audio_cleaning(ctx, audio_raw_path)
                else:
                    art = await registry.get_by_type(self.run_id, ArtifactType.audio_clean)
                    audio_clean_path = str(registry.get_abs_path(art)) if art else audio_raw_path

                # ── Stage 4: VAD ──────────────────────────────────────────────
                vad_metrics: dict = {}
                segments_for_asr: list[dict] = []

                if not await _check_stage_already_succeeded(db, self.run_id, "vad_segment"):
                    await self._check_cancel(db)
                    segments_for_asr, vad_metrics = await stage_vad_segment(
                        ctx, audio_clean_path, self.ledger
                    )
                else:
                    # Recover VAD metrics from stored stage event
                    r = await db.execute(
                        select(StageEvent).where(
                            StageEvent.run_id == self.run_id,
                            StageEvent.stage_name == "vad_segment",
                            StageEvent.status == StageStatus.succeeded,
                        )
                    )
                    ev = r.scalar_one_or_none()
                    vad_metrics = ev.metrics or {} if ev else {}
                    # Reconstruct segment list from saved VAD JSON
                    vad_json = get_artifact_path(self.run_id, "vad_segments.json")
                    seg_dir = get_run_artifacts_dir(self.run_id) / "vad_segs"
                    if vad_json.exists() and seg_dir.exists():
                        with open(vad_json) as f:
                            vad_data = json.load(f)
                        for idx, seg in enumerate(vad_data.get("segments", [])):
                            p = seg_dir / f"seg_{idx:04d}.wav"
                            if p.exists():
                                segments_for_asr.append(
                                    {"path": str(p), "t0": seg["t0"], "t1": seg["t1"]}
                                )

                # ── Stages 5 + 6: ASR and Diarization run in parallel ─────────
                # Transcription (faster-whisper) and speaker diarization
                # (pyannote) both read from audio_clean_path independently.
                # Firing them concurrently halves the combined wall-clock time.
                transcript_rows: list[dict] = []
                diar_segs: list = []
                diar_error: Optional[str] = None

                asr_done = await _check_stage_already_succeeded(
                    db, self.run_id, "asr_transcribe"
                )
                stitch_done = await _check_stage_already_succeeded(
                    db, self.run_id, "stitch_speakers"
                )

                if asr_done:
                    transcript_rows = await registry.read_jsonl_artifact(
                        self.run_id, ArtifactType.transcript
                    )

                if not stitch_done:
                    await self._check_cancel(db)

                    # Build concurrent task list
                    async def _run_asr():
                        return await stage_asr_transcribe(
                            ctx, segments_for_asr, stt_adapter, self.ledger, vad_metrics
                        )

                    async def _run_diar():
                        if diar_adapter is None:
                            return []
                        return await diar_adapter.diarize(Path(audio_clean_path))

                    tasks = {}
                    if not asr_done:
                        tasks["asr"] = _run_asr()
                    tasks["diar"] = _run_diar()

                    results = await asyncio.gather(*tasks.values(), return_exceptions=True)
                    for key, result in zip(tasks.keys(), results):
                        if key == "asr":
                            if isinstance(result, BaseException):
                                raise result
                            transcript_rows = result
                        elif key == "diar":
                            if isinstance(result, BaseException):
                                diar_error = str(result)
                                logger.warning(
                                    "Diarization prefetch failed: %s — SPEAKER_00 fallback",
                                    result,
                                )
                                diar_segs = []
                            else:
                                diar_segs = result

                    utterances = await stage_stitch_speakers(
                        ctx, transcript_rows, diar_segs, diar_error
                    )
                else:
                    utterances = await registry.read_jsonl_artifact(
                        self.run_id, ArtifactType.utterances
                    )

                if not utterances:
                    raise RuntimeError("No utterances produced by pipeline")

                # ── Stage 7: Segment windows ──────────────────────────────────
                windows: list[dict] = []
                if not await _check_stage_already_succeeded(db, self.run_id, "segment_into_windows"):
                    await self._check_cancel(db)
                    windows = await stage_segment_into_windows(ctx, utterances)

                # ── Stage 8: Embeddings ───────────────────────────────────────
                embeddings: Optional[np.ndarray] = None
                if not await _check_stage_already_succeeded(db, self.run_id, "embeddings_compute"):
                    await self._check_cancel(db)
                    embeddings = await stage_embeddings_compute(
                        ctx, utterances, embed_adapter, self.ledger
                    )
                else:
                    emb_path = get_artifact_path(self.run_id, "embeddings.npy")
                    if emb_path.exists():
                        embeddings = np.load(str(emb_path))
                    else:
                        dim = getattr(embed_adapter, "dims", 384)
                        embeddings = np.zeros((len(utterances), dim), dtype=np.float32)

                # ── Stage 9: Topics ───────────────────────────────────────────
                topics_metrics: dict = {}
                if not await _check_stage_already_succeeded(db, self.run_id, "topic_modeling"):
                    await self._check_cancel(db)
                    topics_metrics = await stage_topic_modeling(
                        ctx, utterances, embeddings, windows
                    )
                    utterances = await registry.read_jsonl_artifact(
                        self.run_id, ArtifactType.utterances
                    )

                # ── Stage 10: Highlights ──────────────────────────────────────
                highlights: list[dict] = []
                if not await _check_stage_already_succeeded(db, self.run_id, "highlights_extract"):
                    await self._check_cancel(db)
                    highlights = await stage_highlights_extract(ctx, utterances, windows)
                    utterances = await registry.read_jsonl_artifact(
                        self.run_id, ArtifactType.utterances
                    )
                else:
                    hl_data = await registry.read_json_artifact(
                        self.run_id, ArtifactType.highlights
                    )
                    highlights = hl_data.get("highlights", []) if hl_data else []

                # ── Stage 11: Safety ──────────────────────────────────────────
                if not await _check_stage_already_succeeded(db, self.run_id, "safety_moderation"):
                    await self._check_cancel(db)
                    await stage_safety_moderation(
                        ctx, utterances, safety_adapter, self.ledger
                    )
                    utterances = await registry.read_jsonl_artifact(
                        self.run_id, ArtifactType.utterances
                    )

                # ── Stage 12: LLM insights ────────────────────────────────────
                llm_summary = ""
                if not await _check_stage_already_succeeded(db, self.run_id, "llm_insights"):
                    await self._check_cancel(db)
                    try:
                        llm_summary = await stage_llm_insights(
                            ctx, utterances, llm_adapter, self.ledger, topics_metrics
                        )
                    except Exception as exc:
                        logger.warning("LLM insights stage failed (non-fatal): %s", exc)
                        await emitter.skip("llm_insights", f"LLM unavailable: {exc}")

                # ── Stage 13: FAISS vector index ──────────────────────────────
                if not await _check_stage_already_succeeded(db, self.run_id, "build_vector_index"):
                    await self._check_cancel(db)
                    await stage_build_vector_index(
                        ctx, utterances, embeddings, embed_adapter
                    )

                # ── Stage 14: Report ──────────────────────────────────────────
                if not await _check_stage_already_succeeded(db, self.run_id, "generate_report"):
                    await self._check_cancel(db)
                    await stage_generate_report(
                        ctx, utterances, highlights, topics_metrics,
                        vad_metrics, llm_summary, self.ledger
                    )

                # ── Stage 15: Extract snippets (audio clips) ──────────────────
                if not await _check_stage_already_succeeded(db, self.run_id, "extract_snippets"):
                    await self._check_cancel(db)
                    await stage_extract_snippets(ctx, highlights, audio_clean_path)

                # ── Finalize ──────────────────────────────────────────────────
                elapsed = time.monotonic() - start_time
                run.status = RunStatus.succeeded
                run.finished_at = datetime.now(timezone.utc)
                run.duration_sec = elapsed
                run.cost_usd_actual = self.ledger.total_usd
                if title and not run.audio_title:
                    run.audio_title = title
                if vad_metrics.get("audio_minutes_after_vad"):
                    run.audio_duration_sec = vad_metrics["audio_minutes_after_vad"] * 60.0
                await db.flush()

                await sse_manager.publish(
                    self.run_id, "run_status",
                    status="succeeded",
                    message=f"Pipeline complete in {elapsed:.1f}s (cost ${self.ledger.total_usd:.4f})",
                )
                await sse_manager.close_stream(self.run_id)
                logger.info(
                    "Run %s succeeded in %.1fs, cost $%.4f",
                    self.run_id, elapsed, self.ledger.total_usd,
                )

            except _CancelledError:
                run.status = RunStatus.cancelled
                run.finished_at = datetime.now(timezone.utc)
                run.duration_sec = time.monotonic() - start_time
                await db.flush()
                await sse_manager.publish(self.run_id, "run_status", status="cancelled", message="Cancelled by user")
                await sse_manager.close_stream(self.run_id)
                logger.info("Run %s cancelled", self.run_id)

            except Exception as exc:
                import traceback as _tb
                error = _tb.format_exc()
                run.status = RunStatus.failed
                run.error_message = str(exc)[:2000]
                run.finished_at = datetime.now(timezone.utc)
                run.duration_sec = time.monotonic() - start_time
                await db.flush()
                await sse_manager.publish(
                    self.run_id, "run_status", status="failed", message=str(exc)[:300]
                )
                await sse_manager.close_stream(self.run_id)
                logger.error("Run %s failed:\n%s", self.run_id, error)
                raise

    async def _check_cancel(self, db) -> None:
        if await _check_cancel_requested(db, self.run_id):
            raise _CancelledError()
