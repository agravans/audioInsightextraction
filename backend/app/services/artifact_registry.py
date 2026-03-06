"""ArtifactRegistry — manages artifact creation, lookup, and streaming."""
from __future__ import annotations

import json
import mimetypes
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Optional

import aiofiles
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import get_settings
from app.models.db import Artifact, ArtifactType


def _new_id() -> str:
    from ulid import ULID
    return str(ULID())


def _get_artifacts_root() -> Path:
    settings = get_settings()
    return Path(settings.artifacts_dir)


def get_run_artifacts_dir(run_id: str) -> Path:
    """Return the artifact directory for a run, creating it if needed."""
    p = _get_artifacts_root() / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_artifact_path(run_id: str, filename: str) -> Path:
    """Construct the canonical path for an artifact file."""
    return get_run_artifacts_dir(run_id) / filename


# ─── Standard filenames ───────────────────────────────────────────────────────

ARTIFACT_FILENAMES = {
    ArtifactType.audio_raw: "audio_raw.wav",
    ArtifactType.audio_clean: "audio_clean.wav",
    ArtifactType.vad_segments: "vad_segments.json",
    ArtifactType.transcript: "transcript.jsonl",
    ArtifactType.diarization: "diarization.jsonl",
    ArtifactType.utterances: "utterances.jsonl",
    ArtifactType.topics: "topics.csv",
    ArtifactType.topic_windows: "topic_windows.csv",
    ArtifactType.highlights: "highlights.json",
    ArtifactType.moderation: "moderation.jsonl",
    ArtifactType.report: "report.md",
    ArtifactType.rag_index_meta: "rag_index_meta.json",
    ArtifactType.embeddings: "embeddings.npy",
    ArtifactType.run_log: "logs/run.jsonl",
}

ARTIFACT_MIMETYPES = {
    ArtifactType.audio_raw: "audio/wav",
    ArtifactType.audio_clean: "audio/wav",
    ArtifactType.vad_segments: "application/json",
    ArtifactType.transcript: "application/x-ndjson",
    ArtifactType.diarization: "application/x-ndjson",
    ArtifactType.utterances: "application/x-ndjson",
    ArtifactType.topics: "text/csv",
    ArtifactType.topic_windows: "text/csv",
    ArtifactType.highlights: "application/json",
    ArtifactType.moderation: "application/x-ndjson",
    ArtifactType.report: "text/markdown",
    ArtifactType.rag_index_meta: "application/json",
    ArtifactType.embeddings: "application/octet-stream",
    ArtifactType.run_log: "application/x-ndjson",
    ArtifactType.snippet: "audio/wav",
}


class ArtifactRegistry:
    """Service for registering and retrieving artifacts."""

    def __init__(self, db: AsyncSession):
        self._db = db

    async def register(
        self,
        run_id: str,
        artifact_type: ArtifactType,
        filename: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> Artifact:
        """Register an artifact that has already been written to disk."""
        filename = filename or ARTIFACT_FILENAMES.get(artifact_type, "artifact")
        abs_path = get_run_artifacts_dir(run_id) / filename
        rel_path = str(Path(run_id) / filename)

        size_bytes: Optional[int] = None
        if abs_path.exists():
            size_bytes = abs_path.stat().st_size

        mime = ARTIFACT_MIMETYPES.get(artifact_type) or mimetypes.guess_type(filename)[0]

        # Check if already registered (idempotent)
        result = await self._db.execute(
            select(Artifact).where(
                Artifact.run_id == run_id,
                Artifact.artifact_type == artifact_type,
                Artifact.filename == filename,
            )
        )
        existing = result.scalar_one_or_none()
        if existing:
            existing.size_bytes = size_bytes
            existing.metadata_ = metadata
            await self._db.flush()
            return existing

        artifact = Artifact(
            id=_new_id(),
            run_id=run_id,
            artifact_type=artifact_type,
            filename=filename,
            path=rel_path,
            mime_type=mime,
            size_bytes=size_bytes,
            created_at=datetime.now(timezone.utc),
            metadata_=metadata,
        )
        self._db.add(artifact)
        await self._db.flush()
        return artifact

    async def get(self, run_id: str, artifact_id: str) -> Optional[Artifact]:
        result = await self._db.execute(
            select(Artifact).where(Artifact.id == artifact_id, Artifact.run_id == run_id)
        )
        return result.scalar_one_or_none()

    async def get_by_type(self, run_id: str, artifact_type: ArtifactType) -> Optional[Artifact]:
        result = await self._db.execute(
            select(Artifact).where(
                Artifact.run_id == run_id,
                Artifact.artifact_type == artifact_type,
            )
        )
        return result.scalar_one_or_none()

    async def list_for_run(self, run_id: str) -> list[Artifact]:
        result = await self._db.execute(
            select(Artifact).where(Artifact.run_id == run_id)
        )
        return list(result.scalars().all())

    def get_abs_path(self, artifact: Artifact) -> Path:
        return _get_artifacts_root() / artifact.path

    async def stream_artifact(
        self, artifact: Artifact, chunk_size: int = 65536
    ) -> AsyncIterator[bytes]:
        """Stream artifact file without loading into memory."""
        abs_path = self.get_abs_path(artifact)
        if not abs_path.exists():
            raise FileNotFoundError(f"Artifact file not found: {abs_path}")
        async with aiofiles.open(abs_path, "rb") as f:
            while True:
                chunk = await f.read(chunk_size)
                if not chunk:
                    break
                yield chunk

    async def read_json_artifact(self, run_id: str, artifact_type: ArtifactType) -> Optional[dict]:
        """Read a JSON artifact into memory (small files only)."""
        artifact = await self.get_by_type(run_id, artifact_type)
        if artifact is None:
            return None
        abs_path = self.get_abs_path(artifact)
        if not abs_path.exists():
            return None
        async with aiofiles.open(abs_path, "r") as f:
            content = await f.read()
        return json.loads(content)

    async def read_jsonl_artifact(self, run_id: str, artifact_type: ArtifactType) -> list[dict]:
        """Read a JSONL artifact line by line."""
        artifact = await self.get_by_type(run_id, artifact_type)
        if artifact is None:
            return []
        abs_path = self.get_abs_path(artifact)
        if not abs_path.exists():
            return []
        rows = []
        async with aiofiles.open(abs_path, "r") as f:
            async for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
