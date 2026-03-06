"""All 17 pipeline stage functions."""
from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import logging
import math
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.adapters.base import BaseDiarizationAdapter, BaseEmbedAdapter, BaseLlmAdapter, BaseSafetyAdapter, BaseSttAdapter, zero_categories
from app.models.db import ArtifactType
from app.services.artifact_registry import ArtifactRegistry, get_artifact_path, get_run_artifacts_dir
from app.services.cost_service import CostLedger

logger = logging.getLogger(__name__)

# ─── Stage 0: Model Download ──────────────────────────────────────────────────

async def stage_model_download(ctx: "PipelineContext") -> None:
    """Check/download local models before pipeline starts."""
    ev = await ctx.emitter.start("model_download", "Checking local models ...")
    issues = []

    # Check Ollama reachability and pull model if needed
    try:
        import httpx
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{ctx.settings.ollama_base_url}/api/tags")
            if resp.status_code == 200:
                existing = [m["name"] for m in resp.json().get("models", [])]
                chat_model = ctx.settings.ollama_default_chat_model
                if not any(chat_model.split(":")[0] in m for m in existing):
                    await ctx.emitter.emit_metrics("model_download", {
                        "action": "pulling_ollama_model",
                        "model": chat_model,
                    })
                    logger.info("Pulling Ollama model: %s", chat_model)
                    proc = await asyncio.create_subprocess_exec(
                        "ollama", "pull", chat_model,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    stdout, stderr = await proc.communicate()
                    if proc.returncode != 0:
                        issues.append(f"Failed to pull {chat_model}: {stderr.decode()[:200]}")
            else:
                issues.append("Ollama not reachable — LLM insights will be skipped")
    except Exception as e:
        issues.append(f"Ollama check failed: {e} — LLM insights may fail")

    # Check faster-whisper model (use profile STT model, fall back to settings default)
    try:
        from faster_whisper import WhisperModel
        import os, pathlib
        profile_stt = ctx.resolved_config.get("stages", {}).get("stt", {})
        model_size = profile_stt.get("model") or ctx.settings.whisper_model_size
        hf_home = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache" / "huggingface")) / "hub"

        # Check for locally-converted model (fast, no network required)
        local_ct2 = hf_home / f"models--Systran--faster-whisper-{model_size}-local" / "snapshots" / "main"
        systran_cache = hf_home / f"models--Systran--faster-whisper-{model_size}"
        model_cached = (
            (local_ct2 / "model.bin").exists()
            or any((snap / "model.bin").exists() for snap in (systran_cache / "snapshots").glob("*") if (systran_cache / "snapshots").exists())
        )

        if model_cached:
            await ctx.emitter.update("model_download", f"Whisper {model_size} model already cached ✓")
        else:
            size_hint = {"base": "74MB", "small": "244MB", "medium": "1.5GB", "large": "3GB"}.get(model_size, "?")
            await ctx.emitter.update("model_download", f"Downloading Whisper {model_size} model (~{size_hint}) from HuggingFace — this may take a few minutes...")
        await ctx.emitter.emit_metrics("model_download", {
            "action": "checking_whisper_model",
            "model": model_size,
            "cached": model_cached,
        })
        # Use local path if available, otherwise let faster-whisper download
        model_path = str(local_ct2) if (local_ct2 / "model.bin").exists() else model_size
        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: WhisperModel(model_path, device="cpu", compute_type="int8")
        )
        await ctx.emitter.update("model_download", f"Whisper {model_size} model ready ✓")
    except ImportError:
        issues.append("faster-whisper not installed — ASR will fail")
    except Exception as e:
        issues.append(f"Whisper model check failed: {e}")

    msg = "Models ready" if not issues else f"Warnings: {'; '.join(issues)}"
    await ctx.emitter.succeed(ev, msg, metrics={"issues": issues, "issue_count": len(issues)})


# ─── Stage 1: Download Video ──────────────────────────────────────────────────

async def stage_download_video(ctx: "PipelineContext") -> dict:
    """Download video from YouTube URL using yt-dlp."""
    ev = await ctx.emitter.start("download_video", f"Downloading: {ctx.source_url}")
    out_dir = get_run_artifacts_dir(ctx.run_id)
    output_template = str(out_dir / "video.%(ext)s")

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--format", "bestaudio/best",
        "--output", output_template,
        "--write-info-json",
        "--no-check-certificates",
        ctx.source_url,
    ]

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        error_msg = stderr.decode()[:500]
        await ctx.emitter.fail(ev, f"yt-dlp failed: {error_msg}")
        raise RuntimeError(f"Download failed: {error_msg}")

    # Find downloaded file
    video_files = list(out_dir.glob("video.*"))
    video_files = [f for f in video_files if not f.suffix == ".json"]
    if not video_files:
        raise RuntimeError("No video file found after download")
    video_path = video_files[0]

    # Parse info.json for title
    title = ctx.run_id
    info_files = list(out_dir.glob("*.info.json"))
    if info_files:
        try:
            with open(info_files[0]) as f:
                info = json.load(f)
            title = info.get("title", title)
        except Exception:
            pass

    await ctx.emitter.succeed(ev, f"Downloaded: {video_path.name}", metrics={
        "video_path": str(video_path),
        "title": title,
    })
    return {"video_path": str(video_path), "title": title}


# ─── Stage 2: Extract Audio ───────────────────────────────────────────────────

async def stage_extract_audio(ctx: "PipelineContext", video_path: str) -> str:
    ev = await ctx.emitter.start("extract_audio", "Extracting mono 16kHz WAV ...")
    out_path = get_artifact_path(ctx.run_id, "audio_raw.wav")

    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1",          # mono
        "-ar", "16000",      # 16kHz
        "-vn",               # no video
        "-f", "wav",
        str(out_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg extract failed: {stderr.decode()[:300]}")

    # Get duration
    duration_sec = await _get_audio_duration(str(out_path))

    await ctx.emitter.succeed(ev, f"Audio extracted ({duration_sec:.1f}s)", metrics={
        "audio_path": str(out_path),
        "duration_sec": duration_sec,
    })
    await ctx.registry.register(ctx.run_id, ArtifactType.audio_raw)
    return str(out_path)


# ─── Stage 3: Audio Cleaning ──────────────────────────────────────────────────

async def stage_audio_cleaning(ctx: "PipelineContext", audio_path: str) -> str:
    ev = await ctx.emitter.start("audio_cleaning", "Applying loudnorm ...")
    out_path = get_artifact_path(ctx.run_id, "audio_clean.wav")

    cmd = [
        "ffmpeg", "-y", "-i", audio_path,
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar", "16000", "-ac", "1",
        str(out_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        # Fallback: just copy
        import shutil
        shutil.copy(audio_path, out_path)
        logger.warning("loudnorm failed, using raw audio: %s", stderr.decode()[:200])

    await ctx.emitter.succeed(ev, "Audio cleaned")
    await ctx.registry.register(ctx.run_id, ArtifactType.audio_clean)
    return str(out_path)


# ─── Stage 4: VAD Segmentation ────────────────────────────────────────────────

async def stage_vad_segment(
    ctx: "PipelineContext",
    audio_path: str,
    ledger: CostLedger,
) -> tuple[list[dict], dict]:
    """
    Run silero-vad to produce speech segments.
    Returns (segments_for_asr, vad_metrics).
    Emits all 6 required VAD metrics.
    """
    ev = await ctx.emitter.start("vad_segment", "Running voice activity detection ...")
    raw_duration_sec = await _get_audio_duration(audio_path)
    raw_minutes = raw_duration_sec / 60.0

    def _run_vad():
        import torch

        # Load silero-vad
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        get_speech_timestamps, _, read_audio, *_ = utils

        wav = read_audio(audio_path, sampling_rate=16000)
        speech_timestamps = get_speech_timestamps(
            wav,
            model,
            sampling_rate=16000,
            threshold=0.5,
            min_silence_duration_ms=250,
            min_speech_duration_ms=100,
        )
        return [(ts["start"] / 16000, ts["end"] / 16000) for ts in speech_timestamps]

    try:
        raw_segs = await asyncio.get_event_loop().run_in_executor(None, _run_vad)
    except Exception as e:
        logger.warning("silero-vad failed (%s) — using full audio as single segment", e)
        raw_segs = [(0.0, raw_duration_sec)]

    # Merge adjacent segments (gap < 250ms) and cap at 40s
    merged_segs = _merge_vad_segments(raw_segs, max_gap_sec=0.25, max_len_sec=40.0)

    # Compute metrics
    speech_secs = sum(t1 - t0 for t0, t1 in merged_segs)
    vad_minutes = speech_secs / 60.0
    percent_saved = max(0.0, (1.0 - vad_minutes / max(raw_minutes, 0.001)) * 100.0)
    seg_durations = [t1 - t0 for t0, t1 in merged_segs]
    avg_seg = float(np.mean(seg_durations)) if seg_durations else 0.0
    p95_seg = float(np.percentile(seg_durations, 95)) if len(seg_durations) >= 2 else (seg_durations[0] if seg_durations else 0.0)

    vad_metrics = {
        "audio_minutes_raw": round(raw_minutes, 4),
        "audio_minutes_after_vad": round(vad_minutes, 4),
        "percent_saved": round(percent_saved, 2),
        "num_segments": len(merged_segs),
        "avg_segment_sec": round(avg_seg, 2),
        "p95_segment_sec": round(p95_seg, 2),
    }

    # Extract each segment as a temp WAV for ASR
    segments_for_asr = []
    out_dir = get_run_artifacts_dir(ctx.run_id)
    seg_dir = out_dir / "vad_segs"
    seg_dir.mkdir(exist_ok=True)

    for i, (t0, t1) in enumerate(merged_segs):
        seg_path = seg_dir / f"seg_{i:04d}.wav"
        dur = t1 - t0
        cmd = [
            "ffmpeg", "-y",
            "-i", audio_path,
            "-ss", str(t0),
            "-t", str(dur),
            "-ar", "16000", "-ac", "1",
            str(seg_path),
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.communicate()
        if seg_path.exists():
            segments_for_asr.append({"path": str(seg_path), "t0": t0, "t1": t1})

    # Save vad_segments.json
    vad_json_path = get_artifact_path(ctx.run_id, "vad_segments.json")
    with open(vad_json_path, "w") as f:
        json.dump({
            "segments": [{"t0": t0, "t1": t1} for t0, t1 in merged_segs],
            "metrics": vad_metrics,
        }, f)
    await ctx.registry.register(ctx.run_id, ArtifactType.vad_segments)

    # Wire billed_minutes into ledger
    ledger.record(
        stage="vad_segment",
        cost_usd=0.0,
        billed_units=round(vad_minutes, 4),
        billed_unit_type="minutes",
    )

    await ctx.emitter.succeed(ev, f"VAD: {len(merged_segs)} segments ({vad_minutes:.2f} billed min)", metrics=vad_metrics,
                               billed_units=round(vad_minutes, 4), billed_unit_type="minutes")
    return segments_for_asr, vad_metrics


def _merge_vad_segments(
    segments: list[tuple[float, float]],
    max_gap_sec: float = 0.25,
    max_len_sec: float = 40.0,
) -> list[tuple[float, float]]:
    if not segments:
        return []
    merged = []
    cur_t0, cur_t1 = segments[0]
    for t0, t1 in segments[1:]:
        if (t0 - cur_t1) <= max_gap_sec and (t1 - cur_t0) <= max_len_sec:
            cur_t1 = t1
        else:
            merged.append((cur_t0, cur_t1))
            cur_t0, cur_t1 = t0, t1
    merged.append((cur_t0, cur_t1))
    return merged


# ─── Stage 5: ASR Transcribe ──────────────────────────────────────────────────

async def stage_asr_transcribe(
    ctx: "PipelineContext",
    segments_for_asr: list[dict],
    stt_adapter: BaseSttAdapter,
    ledger: CostLedger,
    vad_metrics: dict,
) -> list[dict]:
    """Run ASR on VAD segments. Returns list of transcript rows."""
    billed_minutes = vad_metrics.get("audio_minutes_after_vad", 0)
    ev = await ctx.emitter.start(
        "asr_transcribe",
        f"Transcribing {len(segments_for_asr)} segments via {stt_adapter.provider}/{stt_adapter.model_id} ..."
    )

    from app.adapters.base import TranscriptSegment
    segments = await stt_adapter.transcribe(segments_for_asr)

    # Compute cost
    from app.services.cost_service import CostEstimator
    estimator = CostEstimator()
    provider_key_map = {
        "local": "local_whisper",
        "openai": "openai_whisper",
        "deepgram": "deepgram_nova2",
        "assemblyai": "assemblyai_best",
    }
    pk = provider_key_map.get(stt_adapter.provider, "local_whisper")
    cost = estimator.estimate_stt(pk, billed_minutes)
    ledger.record("asr_transcribe", cost, billed_minutes, "minutes", stt_adapter.provider, stt_adapter.model_id)

    # Write transcript.jsonl
    transcript_path = get_artifact_path(ctx.run_id, "transcript.jsonl")
    rows = []
    for seg in segments:
        row = {
            "t0": round(seg.t0, 3),
            "t1": round(seg.t1, 3),
            "text": seg.text,
            "confidence": seg.confidence,
            "language": seg.language,
            "words": seg.words,
        }
        rows.append(row)

    with open(transcript_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    await ctx.registry.register(ctx.run_id, ArtifactType.transcript)
    await ctx.emitter.succeed(ev, f"Transcribed {len(rows)} segments", metrics={
        "segment_count": len(rows),
        "billed_minutes": billed_minutes,
        "provider": stt_adapter.provider,
        "model_id": stt_adapter.model_id,
    }, cost_usd=cost, billed_units=billed_minutes, billed_unit_type="minutes")

    return rows


# ─── Stage 6: Stitch Speakers ─────────────────────────────────────────────────

async def stage_stitch_speakers(
    ctx: "PipelineContext",
    transcript_rows: list[dict],
    diar_adapter: Optional[BaseDiarizationAdapter],
    audio_path: str,
) -> list[dict]:
    """Combine transcript segments with diarization to produce utterances.jsonl."""
    ev = await ctx.emitter.start("stitch_speakers", "Stitching speakers ...")

    diar_segs = []
    diar_error: Optional[str] = None
    if diar_adapter is not None:
        try:
            diar_segs = await diar_adapter.diarize(Path(audio_path))
            logger.info("Diarization produced %d segments", len(diar_segs))
        except Exception as e:
            diar_error = str(e)
            logger.warning("Diarization failed: %s — all utterances will be SPEAKER_00", e)
            diar_segs = []

    # Assign speakers to transcript segments
    utterances = []
    for i, row in enumerate(transcript_rows):
        utt_id = f"utt_{i:06d}"
        t0 = row.get("t0", 0.0)
        t1 = row.get("t1", 0.0)
        text = row.get("text", "")

        if not text.strip():
            continue

        # Find best matching diarization segment
        speaker = "SPEAKER_00"
        if diar_segs:
            best_overlap = 0
            for dseg in diar_segs:
                overlap = min(t1, dseg.t1) - max(t0, dseg.t0)
                if overlap > best_overlap:
                    best_overlap = overlap
                    speaker = dseg.speaker

        utterances.append({
            "utt_id": utt_id,
            "t0": round(t0, 3),
            "t1": round(t1, 3),
            "text": text,
            "speaker": speaker,
            "confidence": row.get("confidence"),
            "topic_id": None,
            "safety_flags": None,
            "highlight_id": None,
        })

    # Write utterances.jsonl
    utt_path = get_artifact_path(ctx.run_id, "utterances.jsonl")
    with open(utt_path, "w") as f:
        for utt in utterances:
            f.write(json.dumps(utt) + "\n")

    await ctx.registry.register(ctx.run_id, ArtifactType.utterances)

    has_diar = len(diar_segs) > 0
    speakers = set(u["speaker"] for u in utterances)
    metrics: dict = {
        "utterance_count": len(utterances),
        "speaker_count": len(speakers),
        "diarization_used": has_diar,
        "diarization_model": "pyannote/speaker-diarization-3.1" if has_diar else None,
    }
    if diar_error:
        metrics["diarization_error"] = diar_error[:200]
    msg = f"{len(utterances)} utterances, {len(speakers)} speaker(s)"
    if diar_error:
        msg += f" (diarization skipped: {diar_error[:80]})"
    elif not has_diar:
        msg += " (no diarization adapter — all assigned SPEAKER_00)"
    await ctx.emitter.succeed(ev, msg, metrics=metrics)
    return utterances


# ─── Stage 7: Segment into Windows ───────────────────────────────────────────

async def stage_segment_into_windows(
    ctx: "PipelineContext",
    utterances: list[dict],
    window_sec: float = 300.0,  # 5 minutes
) -> list[dict]:
    """Assign utterances to 5-min windows for trend analysis."""
    ev = await ctx.emitter.start("segment_into_windows", "Creating 5-min analysis windows ...")
    windows = defaultdict(list)
    for utt in utterances:
        win_idx = int(utt["t0"] // window_sec)
        windows[win_idx].append(utt["utt_id"])

    window_list = [
        {
            "window_id": f"win_{k:04d}",
            "t0": k * window_sec,
            "t1": (k + 1) * window_sec,
            "utt_ids": v,
        }
        for k, v in sorted(windows.items())
    ]

    await ctx.emitter.succeed(ev, f"{len(window_list)} windows", metrics={"window_count": len(window_list)})
    return window_list


# ─── Stage 8: Compute Embeddings ──────────────────────────────────────────────

async def stage_embeddings_compute(
    ctx: "PipelineContext",
    utterances: list[dict],
    embed_adapter: BaseEmbedAdapter,
    ledger: CostLedger,
) -> np.ndarray:
    ev = await ctx.emitter.start("embeddings_compute", f"Computing embeddings via {embed_adapter.model_id} ...")
    texts = [u["text"] for u in utterances]

    BATCH_SIZE = 128
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        batch_embs = await embed_adapter.embed(batch)
        all_embeddings.extend(batch_embs)

    embeddings = np.array(all_embeddings, dtype=np.float32)

    # Save embeddings
    emb_path = get_artifact_path(ctx.run_id, "embeddings.npy")
    np.save(str(emb_path), embeddings)
    await ctx.registry.register(ctx.run_id, ArtifactType.embeddings)

    ledger.record("embeddings_compute", 0.0, len(texts), "embeddings", embed_adapter.provider, embed_adapter.model_id)

    await ctx.emitter.succeed(ev, f"{len(embeddings)} embeddings ({embed_adapter.dims}d)", metrics={
        "num_embeddings": len(embeddings),
        "dims": embed_adapter.dims,
        "model_id": embed_adapter.model_id,
    })
    return embeddings


# ─── Stage 9: Topic Modeling ──────────────────────────────────────────────────

async def stage_topic_modeling(
    ctx: "PipelineContext",
    utterances: list[dict],
    embeddings: np.ndarray,
    windows: list[dict],
) -> dict:
    ev = await ctx.emitter.start("topic_modeling", "Running BERTopic ...")
    texts = [u["text"] for u in utterances]
    topic_model_degraded = False
    topics_data = []
    topic_assignment = []  # topic_id per utterance

    if len(texts) < 5:
        await ctx.emitter.succeed(ev, "Too few utterances for topics", metrics={"degraded": True})
        # Assign topic-0 to all
        for utt in utterances:
            utt["topic_id"] = "topic_0000"
        _write_topics_csv(ctx.run_id, [{"topic_id": "topic_0000", "label": "General", "keywords": [], "utterance_count": len(utterances), "first_t": 0, "last_t": 0}])
        _write_topic_windows_csv(ctx.run_id, windows, utterances)
        await ctx.registry.register(ctx.run_id, ArtifactType.topics)
        await ctx.registry.register(ctx.run_id, ArtifactType.topic_windows)
        return {"num_topics": 1, "degraded": True}

    def _run_bertopic():
        try:
            from bertopic import BERTopic
            from umap import UMAP
            from hdbscan import HDBSCAN

            umap_model = UMAP(n_neighbors=min(15, len(texts) - 1), n_components=5, metric="cosine", random_state=42)
            hdbscan_model = HDBSCAN(min_cluster_size=max(3, len(texts) // 20), metric="euclidean", prediction_data=True)
            topic_model = BERTopic(umap_model=umap_model, hdbscan_model=hdbscan_model, verbose=False)
            topics, _ = topic_model.fit_transform(texts, embeddings)
            topic_info = topic_model.get_topic_info()
            return topics, topic_info, topic_model, False
        except Exception as e:
            logger.warning("BERTopic failed (%s) — falling back to TF-IDF+KMeans", e)
            return _fallback_topic_model(texts, embeddings)

    def _fallback_topic_model(texts, embeddings):
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer

        n_clusters = min(8, max(2, len(texts) // 10))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

        # Get keywords per cluster
        vectorizer = TfidfVectorizer(max_features=20, stop_words="english")
        try:
            tfidf = vectorizer.fit_transform(texts)
            feature_names = vectorizer.get_feature_names_out()
        except Exception:
            feature_names = []
            tfidf = None

        topic_info_list = []
        for c in range(n_clusters):
            cluster_texts_idx = [i for i, l in enumerate(labels) if l == c]
            keywords = []
            if tfidf is not None and len(cluster_texts_idx) > 0:
                cluster_tfidf = tfidf[cluster_texts_idx].toarray().mean(axis=0)
                top_k = cluster_tfidf.argsort()[-5:][::-1]
                keywords = [feature_names[i] for i in top_k] if len(feature_names) > 0 else []
            topic_info_list.append((c, keywords, len(cluster_texts_idx)))

        return labels.tolist(), topic_info_list, None, True

    topics_raw, topic_info_raw, topic_model, topic_model_degraded = await asyncio.get_event_loop().run_in_executor(None, _run_bertopic)

    # Build topics data
    utt_by_topic = defaultdict(list)
    for i, tid in enumerate(topics_raw):
        utt_by_topic[tid].append(i)

    if isinstance(topic_info_raw, list):
        # Fallback format
        for (cluster_id, keywords, count) in topic_info_raw:
            idxs = utt_by_topic.get(cluster_id, [])
            t0s = [utterances[i]["t0"] for i in idxs if i < len(utterances)]
            topic_id = f"topic_{cluster_id:04d}"
            topics_data.append({
                "topic_id": topic_id,
                "label": f"Topic {cluster_id}",
                "keywords": keywords,
                "utterance_count": count,
                "first_t": min(t0s) if t0s else 0,
                "last_t": max(t0s) if t0s else 0,
            })
            for idx in idxs:
                if idx < len(utterances):
                    utterances[idx]["topic_id"] = topic_id
    else:
        # BERTopic format
        for _, row in topic_info_raw.iterrows():
            tid = row["Topic"]
            if tid == -1:
                topic_id = "topic_outlier"
                label = "Outlier"
                keywords = []
            else:
                topic_id = f"topic_{tid:04d}"
                label = row.get("Name", f"Topic {tid}")
                try:
                    words = topic_model.get_topic(tid)
                    keywords = [w for w, _ in (words or [])][:10]
                except Exception:
                    keywords = []
            idxs = utt_by_topic.get(tid, [])
            t0s = [utterances[i]["t0"] for i in idxs if i < len(utterances)]
            topics_data.append({
                "topic_id": topic_id,
                "label": label,
                "keywords": keywords,
                "utterance_count": row.get("Count", len(idxs)),
                "first_t": min(t0s) if t0s else 0,
                "last_t": max(t0s) if t0s else 0,
            })
            for idx in idxs:
                if idx < len(utterances):
                    utterances[idx]["topic_id"] = topic_id

    # Update utterances.jsonl with topic_ids
    utt_path = get_artifact_path(ctx.run_id, "utterances.jsonl")
    with open(utt_path, "w") as f:
        for utt in utterances:
            f.write(json.dumps(utt) + "\n")

    _write_topics_csv(ctx.run_id, topics_data)
    _write_topic_windows_csv(ctx.run_id, windows, utterances)
    await ctx.registry.register(ctx.run_id, ArtifactType.topics)
    await ctx.registry.register(ctx.run_id, ArtifactType.topic_windows)

    metrics = {
        "num_topics": len(topics_data),
        "degraded": topic_model_degraded,
        "topic_model_degraded": topic_model_degraded,
    }
    await ctx.emitter.succeed(ev, f"{len(topics_data)} topics", metrics=metrics)
    return metrics


def _write_topics_csv(run_id: str, topics_data: list[dict]) -> None:
    path = get_artifact_path(run_id, "topics.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["topic_id", "label", "keywords", "utterance_count", "first_t", "last_t"])
        writer.writeheader()
        for t in topics_data:
            writer.writerow({
                **t,
                "keywords": json.dumps(t["keywords"]),
            })


def _write_topic_windows_csv(run_id: str, windows: list[dict], utterances: list[dict]) -> None:
    # Map utt_id → topic_id
    utt_topic = {u["utt_id"]: u.get("topic_id", "topic_0000") for u in utterances}

    path = get_artifact_path(run_id, "topic_windows.csv")
    rows = []
    for win in windows:
        topic_counts = defaultdict(int)
        for uid in win.get("utt_ids", []):
            tid = utt_topic.get(uid, "topic_0000")
            topic_counts[tid] += 1
        rows.append({
            "window_id": win["window_id"],
            "t0": win["t0"],
            "t1": win["t1"],
            "topics": json.dumps(dict(topic_counts)),
        })
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["window_id", "t0", "t1", "topics"])
        writer.writeheader()
        writer.writerows(rows)


# ─── Stage 10: Highlights Extract ────────────────────────────────────────────

async def stage_highlights_extract(
    ctx: "PipelineContext",
    utterances: list[dict],
    windows: list[dict],
) -> list[dict]:
    ev = await ctx.emitter.start("highlights_extract", "Scoring highlights ...")

    if not utterances:
        await ctx.emitter.succeed(ev, "No utterances")
        return []

    # Score each utterance
    scored = []
    win_size = 10  # window for turn-rate

    for i, utt in enumerate(utterances):
        text = utt.get("text", "")
        dur = utt.get("t1", 0) - utt.get("t0", 0)
        if dur <= 0 or not text.strip():
            continue

        # turn_rate: how many speaker changes in nearby window
        nearby = utterances[max(0, i - win_size):i + win_size]
        speakers_nearby = set(u["speaker"] for u in nearby)
        turn_rate = min(1.0, len(speakers_nearby) / 3.0)

        # novelty: length proxy + unique words
        words = set(text.lower().split())
        novelty = min(1.0, len(words) / 30.0)

        # sentiment_spike: rough proxy by punctuation density
        exclaim = text.count("!") + text.count("?")
        sentiment_spike = min(1.0, exclaim / 3.0)

        # safety: from safety_flags if present
        safety_score = 0.0
        if utt.get("safety_flags"):
            safety_score = max(utt["safety_flags"].values())

        score_total = (
            0.35 * turn_rate +
            0.35 * novelty +
            0.15 * sentiment_spike +
            0.15 * safety_score
        )

        scored.append({
            "utt": utt,
            "score_total": round(score_total, 4),
            "score_components": {
                "turn_rate": round(turn_rate, 4),
                "novelty": round(novelty, 4),
                "safety": round(safety_score, 4),
                "sentiment_spike": round(sentiment_spike, 4),
            },
        })

    # Pick top highlights
    scored.sort(key=lambda x: x["score_total"], reverse=True)
    top_n = min(20, max(3, len(scored) // 10))
    highlights = []
    for idx, s in enumerate(scored[:top_n]):
        utt = s["utt"]
        hl_id = f"hl_{idx:04d}"
        utt["highlight_id"] = hl_id
        highlights.append({
            "highlight_id": hl_id,
            "t0": utt["t0"],
            "t1": utt["t1"],
            "score_total": s["score_total"],
            "score_components": s["score_components"],
            "reason": _highlight_reason(s["score_components"]),
            "snippet_path": None,
            "snippet_pending": True,
            "speaker": utt.get("speaker"),
            "text_preview": utt["text"][:200],
        })

    # Update utterances with highlight_ids
    utt_path = get_artifact_path(ctx.run_id, "utterances.jsonl")
    with open(utt_path, "w") as f:
        for utt in utterances:
            f.write(json.dumps(utt) + "\n")

    # Write highlights.json
    hl_path = get_artifact_path(ctx.run_id, "highlights.json")
    with open(hl_path, "w") as f:
        json.dump({"highlights": highlights}, f, indent=2)
    await ctx.registry.register(ctx.run_id, ArtifactType.highlights)

    await ctx.emitter.succeed(ev, f"{len(highlights)} highlights", metrics={"count": len(highlights)})
    return highlights


def _highlight_reason(components: dict) -> str:
    dominant = max(components, key=components.get)
    reasons = {
        "turn_rate": "High speaker turn-taking activity",
        "novelty": "Novel content with many unique concepts",
        "safety": "Content flagged by safety model",
        "sentiment_spike": "Strong emotional expression",
    }
    return reasons.get(dominant, "High engagement score")


# ─── Stage 11: Safety Moderation ─────────────────────────────────────────────

async def stage_safety_moderation(
    ctx: "PipelineContext",
    utterances: list[dict],
    safety_adapter: BaseSafetyAdapter,
    ledger: CostLedger,
) -> list[dict]:
    ev = await ctx.emitter.start("safety_moderation", f"Safety moderation via {safety_adapter.provider} ...")

    results = await safety_adapter.moderate(utterances)
    cost = 0.0
    if safety_adapter.provider == "openai":
        from app.services.cost_service import CostEstimator
        cost = CostEstimator().estimate_safety("openai_moderation", len(utterances))
    ledger.record("safety_moderation", cost, len(utterances), "items", safety_adapter.provider, safety_adapter.model_id)

    # Write moderation.jsonl
    mod_path = get_artifact_path(ctx.run_id, "moderation.jsonl")
    with open(mod_path, "w") as f:
        for r in results:
            entry = {
                "utt_id": r.utt_id,
                "t0": r.t0,
                "t1": r.t1,
                "text_hash": r.text_hash,
                "categories": {
                    "harassment": r.categories.get("harassment", 0.0),
                    "violence": r.categories.get("violence", 0.0),
                    "sexual": r.categories.get("sexual", 0.0),
                    "self-harm": r.categories.get("self-harm", 0.0),
                    "hate": r.categories.get("hate", 0.0),
                    "illicit": r.categories.get("illicit", 0.0),
                },
                "max_score": r.max_score,
                "provider": r.provider,
                "model_id": r.model_id,
                "flagged": r.flagged,
            }
            f.write(json.dumps(entry) + "\n")

    # Update utterances with safety_flags
    mod_by_id = {r.utt_id: r for r in results}
    for utt in utterances:
        mr = mod_by_id.get(utt["utt_id"])
        if mr:
            utt["safety_flags"] = mr.categories

    utt_path = get_artifact_path(ctx.run_id, "utterances.jsonl")
    with open(utt_path, "w") as f:
        for utt in utterances:
            f.write(json.dumps(utt) + "\n")

    await ctx.registry.register(ctx.run_id, ArtifactType.moderation)
    flagged_count = sum(1 for r in results if r.flagged)
    await ctx.emitter.succeed(ev, f"Moderated {len(results)} utterances ({flagged_count} flagged)", metrics={
        "total": len(results),
        "flagged": flagged_count,
        "provider": safety_adapter.provider,
        "safety_enabled": safety_adapter.provider != "stub",
    }, cost_usd=cost, billed_units=len(utterances), billed_unit_type="items")
    return [r.__dict__ for r in results]


# ─── Stage 12: LLM Insights ───────────────────────────────────────────────────

async def stage_llm_insights(
    ctx: "PipelineContext",
    utterances: list[dict],
    llm_adapter: BaseLlmAdapter,
    ledger: CostLedger,
    topics_metrics: dict,
) -> str:
    ev = await ctx.emitter.start("llm_insights", f"Generating insights via {llm_adapter.provider}/{llm_adapter.model_id} ...")

    # Group utterances by topic, pick representatives
    topic_groups = defaultdict(list)
    for utt in utterances:
        tid = utt.get("topic_id", "topic_0000")
        topic_groups[tid].append(utt["text"])

    MAX_CLUSTERS = 5
    MAX_CONTEXT_TOKENS = 2000

    summaries = []
    total_input = 0
    total_output = 0

    for tid, texts in list(topic_groups.items())[:MAX_CLUSTERS]:
        # Truncate to token budget (rough: 4 chars ≈ 1 token)
        context = "\n".join(texts[:10])[:MAX_CONTEXT_TOKENS * 4]
        messages = [
            {"role": "system", "content": "You are an audio content analyst. Provide a concise 2-3 sentence summary."},
            {"role": "user", "content": f"Summarize these transcript segments from topic {tid}:\n{context}"},
        ]
        try:
            response = await llm_adapter.chat(messages, max_tokens=200, temperature=0.3)
            summaries.append(f"**{tid}**: {response.content}")
            total_input += response.input_tokens
            total_output += response.output_tokens
        except Exception as e:
            logger.warning("LLM insights failed for %s: %s", tid, e)
            summaries.append(f"**{tid}**: (summary unavailable)")

    full_summary = "\n\n".join(summaries) if summaries else "No topics available for summarization."

    cost = 0.0
    if llm_adapter.provider == "openai":
        from app.services.cost_service import CostEstimator
        model_key = "openai_gpt4o_mini" if "mini" in llm_adapter.model_id else "openai_gpt4o"
        cost = CostEstimator().estimate_llm(model_key, total_input, total_output)
    ledger.record("llm_insights", cost, total_input + total_output, "tokens", llm_adapter.provider, llm_adapter.model_id)

    await ctx.emitter.succeed(ev, f"Generated {len(summaries)} topic summaries", metrics={
        "topic_count": len(summaries),
        "input_tokens": total_input,
        "output_tokens": total_output,
    }, cost_usd=cost)
    return full_summary


# ─── Stage 13: Build Vector Index ────────────────────────────────────────────

async def stage_build_vector_index(
    ctx: "PipelineContext",
    utterances: list[dict],
    embeddings: np.ndarray,
    embed_adapter: BaseEmbedAdapter,
) -> None:
    ev = await ctx.emitter.start("build_vector_index", "Building FAISS index ...")

    if len(embeddings) == 0:
        await ctx.emitter.succeed(ev, "No embeddings — skipping FAISS")
        return

    import faiss

    n, d = embeddings.shape
    # Use IVFFlat for large corpora, FlatL2 for small
    if n >= 50000:
        nlist = int(4 * math.sqrt(n))
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist)
        index.train(embeddings)
        index_type = "IndexIVFFlat"
    else:
        index = faiss.IndexFlatL2(d)
        index_type = "IndexFlatL2"

    index.add(embeddings)

    # Save index
    idx_dir = get_run_artifacts_dir(ctx.run_id) / "index"
    idx_dir.mkdir(exist_ok=True)
    faiss.write_index(index, str(idx_dir / "faiss.index"))

    # Save utterance lookup
    lookup = {i: utt for i, utt in enumerate(utterances)}
    with open(idx_dir / "lookup.json", "w") as f:
        json.dump(lookup, f)

    # Write rag_index_meta.json
    meta = {
        "embedding_model": embed_adapter.model_id,
        "embedding_provider": embed_adapter.provider,
        "dims": d,
        "num_vectors": n,
        "index_type": index_type,
        "index_path": str(idx_dir / "faiss.index"),
        "lookup_path": str(idx_dir / "lookup.json"),
    }
    meta_path = get_artifact_path(ctx.run_id, "rag_index_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    await ctx.registry.register(ctx.run_id, ArtifactType.rag_index_meta)
    await ctx.registry.register(ctx.run_id, ArtifactType.rag_index, filename="index")

    await ctx.emitter.succeed(ev, f"FAISS index: {n} vectors, {d}d ({index_type})", metrics={
        "num_vectors": n,
        "dims": d,
        "index_type": index_type,
    })


# ─── Stage 14: Generate Report ────────────────────────────────────────────────

async def stage_generate_report(
    ctx: "PipelineContext",
    utterances: list[dict],
    highlights: list[dict],
    topics_metrics: dict,
    vad_metrics: dict,
    llm_summary: str,
    ledger: CostLedger,
) -> None:
    ev = await ctx.emitter.start("generate_report", "Generating markdown report ...")

    total_dur = utterances[-1]["t1"] if utterances else 0
    speakers = set(u["speaker"] for u in utterances)

    lines = [
        f"# Audio Intelligence Report",
        f"",
        f"**Run ID:** {ctx.run_id}",
        f"**Total Duration:** {total_dur:.1f}s ({total_dur/60:.1f} min)",
        f"**Speakers:** {', '.join(sorted(speakers))}",
        f"**Utterances:** {len(utterances)}",
        f"",
        f"## VAD Metrics",
        f"- Raw audio: {vad_metrics.get('audio_minutes_raw', 0):.2f} min",
        f"- After VAD: {vad_metrics.get('audio_minutes_after_vad', 0):.2f} min billed",
        f"- VAD savings: {vad_metrics.get('percent_saved', 0):.1f}%",
        f"- Segments: {vad_metrics.get('num_segments', 0)}",
        f"",
        f"## Topic Summary",
        f"",
        llm_summary or "_No LLM summary available_",
        f"",
        f"## Cost Breakdown",
        f"",
        f"| Stage | Cost USD | Units | Type |",
        f"|-------|----------|-------|------|",
    ]
    for entry in ledger.entries:
        lines.append(f"| {entry.stage} | ${entry.cost_usd:.6f} | {entry.billed_units or '-'} | {entry.billed_unit_type or '-'} |")

    lines += [
        f"",
        f"**Total Cost:** ${ledger.total_usd:.6f}",
        f"",
        f"## Highlights",
        f"",
    ]
    for h in highlights[:5]:
        lines.append(f"- [{h['t0']:.1f}s–{h['t1']:.1f}s] {h.get('text_preview', '')[:100]} (score: {h['score_total']:.3f})")

    report = "\n".join(lines)
    report_path = get_artifact_path(ctx.run_id, "report.md")
    with open(report_path, "w") as f:
        f.write(report)

    await ctx.registry.register(ctx.run_id, ArtifactType.report)
    await ctx.emitter.succeed(ev, "Report generated")


# ─── Stage 15: Extract Snippets ───────────────────────────────────────────────

async def stage_extract_snippets(
    ctx: "PipelineContext",
    highlights: list[dict],
    audio_path: str,
) -> None:
    ev = await ctx.emitter.start("extract_snippets", f"Extracting {len(highlights)} highlight clips ...")

    snippets_dir = get_run_artifacts_dir(ctx.run_id) / "snippets"
    snippets_dir.mkdir(exist_ok=True)

    updated = []
    for h in highlights:
        hl_id = h["highlight_id"]
        t0 = max(0.0, h["t0"] - 0.5)  # 0.5s padding
        duration = (h["t1"] - h["t0"]) + 1.0
        out_path = snippets_dir / f"{hl_id}.wav"

        cmd = [
            "ffmpeg", "-y",
            "-i", audio_path,
            "-ss", str(t0),
            "-t", str(duration),
            "-ar", "16000", "-ac", "1",
            str(out_path),
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.communicate()

        if out_path.exists():
            h["snippet_path"] = str(out_path)
            h["snippet_pending"] = False
        else:
            h["snippet_pending"] = True
        updated.append(h)

    # Rewrite highlights.json with snippet paths
    hl_path = get_artifact_path(ctx.run_id, "highlights.json")
    with open(hl_path, "w") as f:
        json.dump({"highlights": updated}, f, indent=2)

    extracted = sum(1 for h in updated if not h.get("snippet_pending"))
    await ctx.emitter.succeed(ev, f"Extracted {extracted}/{len(highlights)} snippets")


# ─── Audio utility ────────────────────────────────────────────────────────────

async def _get_audio_duration(audio_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        audio_path,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
    )
    stdout, _ = await proc.communicate()
    try:
        return float(stdout.decode().strip())
    except ValueError:
        return 0.0


# ─── Pipeline Context ─────────────────────────────────────────────────────────

class PipelineContext:
    """Container passed to all pipeline stages."""

    def __init__(
        self,
        run_id: str,
        source_url: Optional[str],
        source_file: Optional[str],
        resolved_config: dict,
        emitter: Any,
        registry: ArtifactRegistry,
        db: Any,
    ):
        from app.core.settings import get_settings
        self.run_id = run_id
        self.source_url = source_url
        self.source_file = source_file
        self.resolved_config = resolved_config
        self.emitter = emitter
        self.registry = registry
        self.db = db
        self.settings = get_settings()
