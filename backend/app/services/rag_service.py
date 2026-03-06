"""RAG service — FAISS-backed utterance retrieval + LLM synthesis."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db import Run, VectorIndexMeta
from app.models.schemas import ChatRequest, ChatResponseOut, CitationOut
from app.services.artifact_registry import get_artifact_path, get_run_artifacts_dir

logger = logging.getLogger(__name__)


class RagService:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def chat(
        self,
        run_id: str,
        query: str,
        time_filter_start: Optional[float] = None,
        time_filter_end: Optional[float] = None,
        top_k: int = 6,
    ) -> ChatResponseOut:
        """
        1. Embed query
        2. Search FAISS index for nearest utterances
        3. Optionally filter by time range
        4. Synthesise answer with LLM
        """
        from sqlalchemy import select
        from app.models.db import Run, VectorIndexMeta

        result = await self._db.execute(select(Run).where(Run.id == run_id))
        run = result.scalar_one()
        resolved_config = run.resolved_config or {}

        # Load vector index metadata
        meta_path = get_artifact_path(run_id, "rag_index_meta.json")
        if not meta_path.exists():
            return ChatResponseOut(
                answer="No vector index found. The pipeline may not have completed embedding computation.",
                citations=[],
                model_used="none",
            )

        with open(meta_path) as f:
            index_meta = json.load(f)

        # Build embed adapter to query
        from app.adapters.factory import build_embed_adapter
        embed_adapter = await build_embed_adapter(resolved_config, self._db)

        # Encode query — adapter uses .embed(texts) → list[list[float]]
        query_vecs = await embed_adapter.embed([query])  # list of 1 vector
        query_vec = np.asarray(query_vecs, dtype=np.float32)  # shape (1, D)

        # Load FAISS index — path is stored in meta (supports both old and new layouts)
        try:
            import faiss
        except ImportError:
            return ChatResponseOut(
                answer="FAISS not installed. Cannot perform vector search.",
                citations=[],
                model_used="none",
            )

        # Resolve FAISS index path: prefer meta-stored path, fall back to legacy name
        artifacts_dir = get_run_artifacts_dir(run_id)
        raw_index_path = index_meta.get("index_path", "")
        if raw_index_path:
            # index_path may be relative to the backend working dir or absolute
            faiss_path = Path(raw_index_path)
            if not faiss_path.is_absolute():
                from app.core.settings import get_settings
                faiss_path = Path(get_settings().artifacts_dir).parent / raw_index_path
            if not faiss_path.exists():
                faiss_path = artifacts_dir / "index" / "faiss.index"
        else:
            faiss_path = artifacts_dir / "faiss_index.bin"
            if not faiss_path.exists():
                faiss_path = artifacts_dir / "index" / "faiss.index"

        if not faiss_path.exists():
            return ChatResponseOut(
                answer=f"FAISS index file not found (tried {faiss_path}). Please re-run the pipeline.",
                citations=[],
                model_used="none",
            )

        index = faiss.read_index(str(faiss_path))
        n_search = min(top_k * 3, max(index.ntotal, 1))
        D, I = index.search(query_vec, n_search)

        # Load lookup table: maps int index -> utterance dict
        # Format: {str(int): utt_dict}  (from index/lookup.json)
        raw_lookup_path = index_meta.get("lookup_path", "")
        if raw_lookup_path:
            lookup_path = Path(raw_lookup_path)
            if not lookup_path.is_absolute():
                from app.core.settings import get_settings
                lookup_path = Path(get_settings().artifacts_dir).parent / raw_lookup_path
            if not lookup_path.exists():
                lookup_path = artifacts_dir / "index" / "lookup.json"
        else:
            lookup_path = artifacts_dir / "index" / "lookup.json"

        lookup: dict[str, dict] = {}
        if lookup_path.exists():
            with open(lookup_path) as f:
                raw_lookup = json.load(f)
            # Could be {str_int: utt_dict} or {str_int: utt_id_str} (legacy)
            for k, v in raw_lookup.items():
                if isinstance(v, dict):
                    lookup[k] = v
                else:
                    # Legacy: value is just a utt_id string — load utterances as fallback
                    lookup[k] = {"utt_id": v}

        # If lookup is missing, fall back to utt_ids list in meta
        if not lookup:
            utt_ids_list: list[str] = index_meta.get("utt_ids", [])
            for i, uid in enumerate(utt_ids_list):
                lookup[str(i)] = {"utt_id": uid}

        # Load utterances for lookup fallback (when lookup only has utt_id strings)
        utterances_by_id: dict[str, dict] = {}
        has_partial = any(len(v) == 1 and "utt_id" in v for v in lookup.values())
        if has_partial:
            utterances_path = artifacts_dir / "utterances.jsonl"
            if utterances_path.exists():
                with open(utterances_path) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            u = json.loads(line)
                            utterances_by_id[u.get("utt_id", "")] = u
            # Enrich partial lookup entries
            for k, v in lookup.items():
                if len(v) == 1 and "utt_id" in v:
                    full = utterances_by_id.get(v["utt_id"])
                    if full:
                        lookup[k] = full

        retrieved: list[dict] = []
        for idx in I[0]:
            if idx < 0:
                continue
            utt = lookup.get(str(int(idx)))
            if utt is None:
                continue

            # Apply time filter
            if time_filter_start is not None and utt.get("t1", 0) < time_filter_start:
                continue
            if time_filter_end is not None and utt.get("t0", 0) > time_filter_end:
                continue

            retrieved.append(utt)
            if len(retrieved) >= top_k:
                break

        if not retrieved:
            return ChatResponseOut(
                answer="No relevant utterances found for your query.",
                citations=[],
                model_used="none",
            )

        # Build context for LLM
        context_lines = []
        for u in retrieved:
            t0 = u.get("t0", 0)
            t1 = u.get("t1", 0)
            speaker = u.get("speaker", "Unknown")
            text = u.get("text", "")
            context_lines.append(f"[{_fmt_ts(t0)}-{_fmt_ts(t1)} | {speaker}]: {text}")

        context = "\n".join(context_lines)
        prompt = (
            f"You are analyzing an audio transcript. Answer the user's question based only "
            f"on the provided transcript excerpts. Be concise and cite the timestamps.\n\n"
            f"Transcript excerpts:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        # LLM call
        model_used = "none"
        answer = "Unable to generate answer (LLM unavailable)."
        tokens_used = None
        cost_usd = None

        try:
            from app.adapters.factory import build_llm_adapter
            llm = await build_llm_adapter(resolved_config, self._db)
            model_used = getattr(llm, "model_id", "unknown")

            from app.services.cost_service import CostLedger
            ledger = CostLedger()

            response = await llm.chat(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
            )
            answer = response.content
            total_tokens = response.input_tokens + response.output_tokens
            tokens_used = total_tokens if total_tokens > 0 else None
            if tokens_used:
                from app.services.config_loader import load_pricing
                pricing = load_pricing()
                provider_pricing = pricing.get("llm", {})
                model_pricing = provider_pricing.get(
                    getattr(llm, "model_id", "gpt-4o-mini"), {}
                )
                if model_pricing:
                    cost_usd = (tokens_used / 1000) * model_pricing.get("per_1k_tokens_usd", 0)

        except Exception as exc:
            logger.warning("LLM call failed during RAG chat: %s", exc)
            answer = f"Retrieved {len(retrieved)} relevant excerpts but could not generate a synthesized answer (LLM error: {exc}).\n\n" + context

        # Build citations
        citations = [
            CitationOut(
                utt_id=u.get("utt_id", ""),
                t0=u.get("t0", 0.0),
                t1=u.get("t1", 0.0),
                speaker=u.get("speaker", ""),
                text=u.get("text", ""),
            )
            for u in retrieved
        ]

        return ChatResponseOut(
            answer=answer,
            citations=citations,
            model_used=model_used,
            tokens_used=tokens_used,
            cost_usd=cost_usd,
        )


def _fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m}:{s:02d}"
