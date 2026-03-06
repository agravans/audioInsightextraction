"""Base adapter interfaces and exceptions."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


class RequiresApiKeyError(Exception):
    """Raised when an API adapter is invoked but no key is available."""
    def __init__(self, provider: str):
        self.provider = provider
        super().__init__(
            f"API key required for provider '{provider}'. "
            f"Add it via POST /api/v1/keys or set it in .env."
        )


class PipelineStageError(Exception):
    """General pipeline stage failure."""
    def __init__(self, stage: str, message: str, requires_key: bool = False, provider: Optional[str] = None):
        self.stage = stage
        self.requires_key = requires_key
        self.provider = provider
        super().__init__(f"[{stage}] {message}")


# ─── STT ──────────────────────────────────────────────────────────────────────

@dataclass
class TranscriptSegment:
    t0: float
    t1: float
    text: str
    confidence: Optional[float] = None
    language: Optional[str] = None
    words: list = field(default_factory=list)


class BaseSttAdapter(ABC):
    @abstractmethod
    async def transcribe(
        self,
        audio_segments: list[dict],  # [{path, t0, t1}]
        language: Optional[str] = None,
    ) -> list[TranscriptSegment]:
        """Transcribe VAD audio segments. Returns ordered transcript segments."""
        ...

    @property
    def provider(self) -> str:
        return "base"

    @property
    def model_id(self) -> str:
        return "base"


# ─── Embeddings ───────────────────────────────────────────────────────────────

class BaseEmbedAdapter(ABC):
    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a list of texts."""
        ...

    @property
    def dims(self) -> int:
        return 384

    @property
    def model_id(self) -> str:
        return "base"

    @property
    def provider(self) -> str:
        return "base"


# ─── LLM ──────────────────────────────────────────────────────────────────────

@dataclass
class LlmResponse:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    model_id: str = ""


class BaseLlmAdapter(ABC):
    @abstractmethod
    async def chat(
        self,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> LlmResponse:
        """Run a chat completion."""
        ...

    @property
    def model_id(self) -> str:
        return "base"

    @property
    def provider(self) -> str:
        return "base"


# ─── Safety ───────────────────────────────────────────────────────────────────

MODERATION_CATEGORIES = ["harassment", "violence", "sexual", "self-harm", "hate", "illicit"]


@dataclass
class ModerationResult:
    utt_id: str
    t0: float
    t1: float
    text_hash: str
    categories: dict  # {category: score}
    max_score: float
    flagged: bool
    provider: str
    model_id: str


def zero_categories() -> dict:
    return {cat: 0.0 for cat in MODERATION_CATEGORIES}


class BaseSafetyAdapter(ABC):
    @abstractmethod
    async def moderate(self, utterances: list[dict]) -> list[ModerationResult]:
        """Moderate a list of utterances. Must always return all 6 category keys."""
        ...

    @property
    def provider(self) -> str:
        return "base"

    @property
    def model_id(self) -> str:
        return "base"


# ─── Diarization ──────────────────────────────────────────────────────────────

@dataclass
class DiarizationSegment:
    t0: float
    t1: float
    speaker: str


class BaseDiarizationAdapter(ABC):
    @abstractmethod
    async def diarize(self, audio_path: Path) -> list[DiarizationSegment]:
        """Run speaker diarization on audio file. Returns speaker segments."""
        ...

    @property
    def provider(self) -> str:
        return "base"
