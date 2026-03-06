"""Adapter factory — builds adapters with key gating and auto-fallback logic."""
from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.base import BaseDiarizationAdapter, BaseEmbedAdapter, BaseLlmAdapter, BaseSafetyAdapter, BaseSttAdapter
from app.core.settings import get_settings
from app.services.key_service import get_decrypted_key

logger = logging.getLogger(__name__)


async def build_stt_adapter(
    config: dict,
    db: AsyncSession,
) -> BaseSttAdapter:
    """Build the appropriate STT adapter based on resolved config, with key gating."""
    from app.adapters.stt import (
        AssemblyAISttAdapter, DeepgramSttAdapter, LocalWhisperAdapter, OpenAISttAdapter
    )
    settings = get_settings()
    stt_cfg = config.get("stages", {}).get("stt", {})
    provider = stt_cfg.get("provider", "local")
    model = stt_cfg.get("model", settings.whisper_model_size)
    auto_fallback = config.get("auto_fallback", True)
    requires_key = stt_cfg.get("requires_key")

    if provider == "local":
        return LocalWhisperAdapter(model_size=model)

    # API provider — check key
    key = None
    if requires_key:
        key = await get_decrypted_key(db, requires_key)
        if not key:
            key = getattr(settings, f"{requires_key}_api_key", "") or ""

    if provider == "openai":
        if key:
            return OpenAISttAdapter(key=key, model=model)
        elif auto_fallback:
            fallback_model = stt_cfg.get("fallback_model", settings.whisper_model_size)
            logger.warning("OpenAI STT key missing — falling back to local Whisper (%s)", fallback_model)
            return LocalWhisperAdapter(model_size=fallback_model)
        else:
            from app.adapters.base import RequiresApiKeyError
            raise RequiresApiKeyError("openai")

    elif provider == "deepgram":
        if key:
            return DeepgramSttAdapter(key=key, model=model)
        elif auto_fallback:
            fallback_model = stt_cfg.get("fallback_model", settings.whisper_model_size)
            logger.warning("Deepgram key missing — falling back to local Whisper (%s)", fallback_model)
            return LocalWhisperAdapter(model_size=fallback_model)
        else:
            from app.adapters.base import RequiresApiKeyError
            raise RequiresApiKeyError("deepgram")

    elif provider == "assemblyai":
        if key:
            return AssemblyAISttAdapter(key=key, model=model)
        elif auto_fallback:
            fallback_model = stt_cfg.get("fallback_model", settings.whisper_model_size)
            logger.warning("AssemblyAI key missing — falling back to local Whisper (%s)", fallback_model)
            return LocalWhisperAdapter(model_size=fallback_model)
        else:
            from app.adapters.base import RequiresApiKeyError
            raise RequiresApiKeyError("assemblyai")

    # Default fallback
    return LocalWhisperAdapter(model_size=settings.whisper_model_size)


async def build_embed_adapter(config: dict, db: AsyncSession) -> BaseEmbedAdapter:
    from app.adapters.embeddings import OllamaEmbedAdapter, SentenceTransformersAdapter
    embed_cfg = config.get("stages", {}).get("embeddings", {})
    provider = embed_cfg.get("provider", "local")
    model = embed_cfg.get("model", "all-MiniLM-L6-v2")

    if provider == "local" and "nomic" in model:
        return OllamaEmbedAdapter(model=model)
    return SentenceTransformersAdapter(model_name=model)


async def build_llm_adapter(config: dict, db: AsyncSession) -> BaseLlmAdapter:
    from app.adapters.llm import OllamaChatAdapter, OpenAIChatAdapter
    settings = get_settings()
    llm_cfg = config.get("stages", {}).get("llm", {})
    provider = llm_cfg.get("provider", "local")
    model = llm_cfg.get("model", settings.ollama_default_chat_model)
    auto_fallback = config.get("auto_fallback", True)

    if provider == "local":
        return OllamaChatAdapter(model=model)

    requires_key = llm_cfg.get("requires_key")
    key = None
    if requires_key:
        key = await get_decrypted_key(db, requires_key)
        if not key:
            key = getattr(settings, f"{requires_key}_api_key", "") or ""

    if provider == "openai":
        if key:
            return OpenAIChatAdapter(key=key, model=model)
        elif auto_fallback:
            logger.warning("OpenAI LLM key missing — falling back to local Ollama")
            return OllamaChatAdapter(model=settings.ollama_default_chat_model)
        else:
            from app.adapters.base import RequiresApiKeyError
            raise RequiresApiKeyError("openai")

    return OllamaChatAdapter(model=settings.ollama_default_chat_model)


async def build_safety_adapter(config: dict, db: AsyncSession) -> BaseSafetyAdapter:
    from app.adapters.safety import OpenAIModerationAdapter, SafetyAdapterStub
    settings = get_settings()
    safety_cfg = config.get("stages", {}).get("safety", {})
    provider = safety_cfg.get("provider", "stub")
    model = safety_cfg.get("model", "omni-moderation-latest")
    fallback_to_stub = safety_cfg.get("fallback_to_stub", True)

    if provider == "stub":
        return SafetyAdapterStub()

    requires_key = safety_cfg.get("requires_key")
    key = None
    if requires_key:
        key = await get_decrypted_key(db, requires_key)
        if not key:
            key = getattr(settings, f"{requires_key}_api_key", "") or ""

    if provider == "openai":
        if key:
            return OpenAIModerationAdapter(key=key, model=model)
        elif fallback_to_stub:
            logger.warning("OpenAI moderation key missing — using SafetyAdapterStub (zero scores)")
            return SafetyAdapterStub()
        else:
            from app.adapters.base import RequiresApiKeyError
            raise RequiresApiKeyError("openai")

    return SafetyAdapterStub()


async def build_diarization_adapter(
    config: dict,
    db: AsyncSession,
) -> Optional[BaseDiarizationAdapter]:
    """Returns None if diarization is disabled or unavailable."""
    from app.adapters.diarization import NoDiarizationAdapter, PyannoteAdapter
    settings = get_settings()
    diar_cfg = config.get("stages", {}).get("diarization", {})
    optional = diar_cfg.get("optional", True)
    provider = diar_cfg.get("provider", "local")
    requires_hf = diar_cfg.get("requires_hf_token", True)

    if provider != "local":
        return NoDiarizationAdapter()

    hf_token = settings.hf_token
    if not hf_token:
        hf_token = await get_decrypted_key(db, "huggingface") or ""

    if not hf_token and optional:
        logger.warning("HF_TOKEN not set — skipping diarization. "
                       "Accept pyannote license at https://huggingface.co/pyannote/speaker-diarization-3.1")
        return NoDiarizationAdapter()

    try:
        import pyannote.audio  # noqa: F401
        return PyannoteAdapter(hf_token=hf_token)
    except ImportError:
        if optional:
            logger.warning("pyannote.audio not installed — skipping diarization")
            return NoDiarizationAdapter()
        raise
