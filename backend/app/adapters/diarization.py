"""Diarization adapter — PyannoteAdapter (optional, requires HF token)."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

from app.adapters.base import BaseDiarizationAdapter, DiarizationSegment

logger = logging.getLogger(__name__)


class PyannoteAdapter(BaseDiarizationAdapter):
    """
    pyannote.audio v3 diarization.
    Requires:
      - pip install pyannote.audio
      - HF token with accepted license at https://huggingface.co/pyannote/speaker-diarization-3.1
    Degrades gracefully if not available.
    """

    MODEL_ID = "pyannote/speaker-diarization-3.1"

    def __init__(self, hf_token: Optional[str] = None):
        self._hf_token = hf_token
        self._pipeline = None

    @property
    def provider(self) -> str:
        return "local"

    def _load_pipeline(self):
        if self._pipeline is None:
            try:
                from pyannote.audio import Pipeline
                logger.info("Loading pyannote diarization pipeline ...")
                self._pipeline = Pipeline.from_pretrained(
                    self.MODEL_ID,
                    use_auth_token=self._hf_token,
                )
                logger.info("pyannote pipeline loaded")
            except ImportError:
                raise RuntimeError(
                    "pyannote.audio not installed. Install with: pip install pyannote.audio"
                )
            except Exception as e:
                if "401" in str(e) or "403" in str(e):
                    raise RuntimeError(
                        f"HuggingFace token rejected for {self.MODEL_ID}. "
                        "Accept model license at https://huggingface.co/pyannote/speaker-diarization-3.1"
                    )
                raise
        return self._pipeline

    async def diarize(self, audio_path: Path) -> list[DiarizationSegment]:
        def _run():
            pipeline = self._load_pipeline()
            diarization = pipeline(str(audio_path))
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append(DiarizationSegment(
                    t0=round(turn.start, 3),
                    t1=round(turn.end, 3),
                    speaker=speaker,
                ))
            return segments

        return await asyncio.get_event_loop().run_in_executor(None, _run)


class NoDiarizationAdapter(BaseDiarizationAdapter):
    """Fallback adapter — assigns all speech to SPEAKER_00."""

    @property
    def provider(self) -> str:
        return "stub"

    async def diarize(self, audio_path: Path) -> list[DiarizationSegment]:
        # Return empty — pipeline will assign SPEAKER_00 to all utterances
        return []
