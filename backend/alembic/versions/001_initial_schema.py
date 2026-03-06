"""Initial schema — all tables.

Revision ID: 001
Revises:
Create Date: 2025-01-01 00:00:00.000000
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "runs",
        sa.Column("id", sa.String(26), nullable=False),
        sa.Column("title", sa.String(500), nullable=True),
        sa.Column("source_url", sa.Text, nullable=True),
        sa.Column("source_file", sa.Text, nullable=True),
        sa.Column("profile_id", sa.String(10), nullable=False),
        sa.Column("config_overrides", sa.JSON, nullable=True),
        sa.Column("resolved_config", sa.JSON, nullable=True),
        sa.Column(
            "status",
            sa.Enum("queued", "running", "succeeded", "failed", "cancelled", name="runstatus"),
            nullable=False,
        ),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("lock_token", sa.String(64), nullable=True),
        sa.Column("claimed_by", sa.String(100), nullable=True),
        sa.Column("cancel_requested", sa.Boolean, nullable=False, default=False),
        sa.Column("created_at", sa.DateTime, nullable=False),
        sa.Column("started_at", sa.DateTime, nullable=True),
        sa.Column("finished_at", sa.DateTime, nullable=True),
        sa.Column("cost_usd_estimate", sa.Float, nullable=True),
        sa.Column("cost_usd_actual", sa.Float, nullable=True),
        sa.Column("duration_sec", sa.Float, nullable=True),
        sa.Column("audio_duration_sec", sa.Float, nullable=True),
        sa.Column("audio_title", sa.String(500), nullable=True),
        sa.Column("audio_format", sa.String(50), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.Index("ix_runs_status", "status"),
        sa.Index("ix_runs_created_at", "created_at"),
        sa.Index("ix_runs_lock_token", "lock_token"),
    )

    op.create_table(
        "stage_events",
        sa.Column("id", sa.Integer, nullable=False, autoincrement=True),
        sa.Column("run_id", sa.String(26), nullable=False),
        sa.Column("stage_name", sa.String(100), nullable=False),
        sa.Column(
            "status",
            sa.Enum("started", "succeeded", "failed", "skipped", name="stagestatus"),
            nullable=False,
        ),
        sa.Column("message", sa.Text, nullable=True),
        sa.Column("started_at", sa.DateTime, nullable=True),
        sa.Column("finished_at", sa.DateTime, nullable=True),
        sa.Column("duration_sec", sa.Float, nullable=True),
        sa.Column("cost_usd", sa.Float, nullable=True),
        sa.Column("billed_units", sa.Float, nullable=True),
        sa.Column("billed_unit_type", sa.String(50), nullable=True),
        sa.Column("metrics", sa.JSON, nullable=True),
        sa.Column("seq", sa.Integer, nullable=False, default=0),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.Index("ix_stage_events_run_id", "run_id"),
        sa.Index("ix_stage_events_run_stage", "run_id", "stage_name"),
    )

    op.create_table(
        "artifacts",
        sa.Column("id", sa.String(26), nullable=False),
        sa.Column("run_id", sa.String(26), nullable=False),
        sa.Column(
            "artifact_type",
            sa.Enum(
                "audio_raw", "audio_clean", "vad_segments", "transcript",
                "diarization", "utterances", "topics", "topic_windows",
                "highlights", "moderation", "report", "rag_index_meta",
                "rag_index", "snippet", "embeddings", "run_log",
                name="artifacttype",
            ),
            nullable=False,
        ),
        sa.Column("filename", sa.String(500), nullable=False),
        sa.Column("path", sa.Text, nullable=False),
        sa.Column("mime_type", sa.String(100), nullable=True),
        sa.Column("size_bytes", sa.BigInteger, nullable=True),
        sa.Column("created_at", sa.DateTime, nullable=False),
        sa.Column("metadata", sa.JSON, nullable=True),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.Index("ix_artifacts_run_id", "run_id"),
        sa.Index("ix_artifacts_run_type", "run_id", "artifact_type"),
    )

    op.create_table(
        "api_keys",
        sa.Column("id", sa.Integer, nullable=False, autoincrement=True),
        sa.Column("provider", sa.String(50), nullable=False),
        sa.Column("encrypted_key", sa.Text, nullable=False),
        sa.Column("key_hint", sa.String(20), nullable=True),
        sa.Column(
            "status",
            sa.Enum("missing", "saved", "validated", "error", name="apikeystatus"),
            nullable=False,
        ),
        sa.Column("validated_at", sa.DateTime, nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime, nullable=False),
        sa.Column("updated_at", sa.DateTime, nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("provider"),
        sa.Index("ix_api_keys_provider", "provider"),
    )

    op.create_table(
        "chat_messages",
        sa.Column("id", sa.String(26), nullable=False),
        sa.Column("run_id", sa.String(26), nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("citations", sa.JSON, nullable=True),
        sa.Column("retrieval_params", sa.JSON, nullable=True),
        sa.Column("created_at", sa.DateTime, nullable=False),
        sa.Column("token_count", sa.Integer, nullable=True),
        sa.Column("cost_usd", sa.Float, nullable=True),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.Index("ix_chat_messages_run_id", "run_id"),
    )

    op.create_table(
        "vector_index_meta",
        sa.Column("id", sa.Integer, nullable=False, autoincrement=True),
        sa.Column("run_id", sa.String(26), nullable=False),
        sa.Column("embedding_model", sa.String(200), nullable=False),
        sa.Column("embedding_provider", sa.String(50), nullable=False),
        sa.Column("dims", sa.Integer, nullable=False),
        sa.Column("num_vectors", sa.Integer, nullable=False),
        sa.Column("index_type", sa.String(50), nullable=False),
        sa.Column("index_path", sa.Text, nullable=True),
        sa.Column("meta_path", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime, nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id"),
        sa.Index("ix_vector_index_meta_run_id", "run_id"),
    )


def downgrade() -> None:
    op.drop_table("vector_index_meta")
    op.drop_table("chat_messages")
    op.drop_table("api_keys")
    op.drop_table("artifacts")
    op.drop_table("stage_events")
    op.drop_table("runs")
