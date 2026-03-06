"""Safety moderation adapters — SafetyAdapterStub + OpenAIModerationAdapter."""
from __future__ import annotations

import hashlib
import logging
from typing import Optional

from app.adapters.base import (
    BaseSafetyAdapter,
    ModerationResult,
    RequiresApiKeyError,
    zero_categories,
)

logger = logging.getLogger(__name__)

STUB_MODEL_ID = "stub-v1"
OPENAI_MOD_MODEL = "omni-moderation-latest"


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class SafetyAdapterStub(BaseSafetyAdapter):
    """
    Local stub adapter — always emits stable zero-score schema for all 6 categories.
    Used when no API key is present or safety is disabled.
    provider="stub", model_id="stub-v1"
    """

    @property
    def provider(self) -> str:
        return "stub"

    @property
    def model_id(self) -> str:
        return STUB_MODEL_ID

    async def moderate(self, utterances: list[dict]) -> list[ModerationResult]:
        results = []
        for utt in utterances:
            cats = zero_categories()
            results.append(ModerationResult(
                utt_id=utt.get("utt_id", ""),
                t0=utt.get("t0", 0.0),
                t1=utt.get("t1", 0.0),
                text_hash=_text_hash(utt.get("text", "")),
                categories=cats,
                max_score=0.0,
                flagged=False,
                provider="stub",
                model_id=STUB_MODEL_ID,
            ))
        return results


class OpenAIModerationAdapter(BaseSafetyAdapter):
    """
    OpenAI Moderation API adapter — key-gated.
    Raises RequiresApiKeyError if key is absent.
    moderation.jsonl entry schema: {utt_id, t0, t1, text_hash, categories:{harassment,violence,sexual,self-harm,hate,illicit}, max_score, provider, model_id}
    """

    def __init__(self, key: Optional[str] = None, model: str = OPENAI_MOD_MODEL):
        self._key = key
        self._model = model

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model_id(self) -> str:
        return self._model

    async def moderate(self, utterances: list[dict]) -> list[ModerationResult]:
        if not self._key:
            raise RequiresApiKeyError("openai")

        import openai

        client = openai.AsyncOpenAI(api_key=self._key)
        results = []
        BATCH_SIZE = 32

        for i in range(0, len(utterances), BATCH_SIZE):
            batch = utterances[i:i + BATCH_SIZE]
            texts = [u.get("text", "") for u in batch]

            response = await client.moderations.create(
                input=texts,
                model=self._model,
            )

            for utt, result in zip(batch, response.results):
                # OpenAI returns category_scores with slightly different names; normalize
                raw_scores = result.category_scores

                # Map OpenAI category names → our 6 stable categories
                categories = {
                    "harassment": getattr(raw_scores, "harassment", 0.0) or 0.0,
                    "violence": getattr(raw_scores, "violence", 0.0) or 0.0,
                    "sexual": getattr(raw_scores, "sexual", 0.0) or 0.0,
                    "self-harm": getattr(raw_scores, "self_harm", 0.0) or 0.0,
                    "hate": getattr(raw_scores, "hate", 0.0) or 0.0,
                    "illicit": getattr(raw_scores, "illicit", 0.0)
                               or getattr(raw_scores, "illicit_violent", 0.0)
                               or 0.0,
                }
                max_score = max(categories.values())

                results.append(ModerationResult(
                    utt_id=utt.get("utt_id", ""),
                    t0=utt.get("t0", 0.0),
                    t1=utt.get("t1", 0.0),
                    text_hash=_text_hash(utt.get("text", "")),
                    categories=categories,
                    max_score=max_score,
                    flagged=result.flagged,
                    provider="openai",
                    model_id=self._model,
                ))

        return results
