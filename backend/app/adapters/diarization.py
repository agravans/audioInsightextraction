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

    @staticmethod
    def _best_device() -> str:
        """Return 'cuda', 'mps', or 'cpu' — whichever is available."""
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def _load_pipeline(self):
        if self._pipeline is None:
            try:
                import os
                import torch
                from pyannote.audio import Pipeline

                # Set ALL known HuggingFace auth env vars — different pyannote/hf_hub
                # versions look for different ones
                if self._hf_token:
                    os.environ["HF_TOKEN"] = self._hf_token
                    os.environ["HUGGING_FACE_HUB_TOKEN"] = self._hf_token
                    os.environ["HUGGINGFACE_HUB_TOKEN"] = self._hf_token

                device = self._best_device()
                logger.info(
                    "Loading pyannote diarization pipeline (token=%s…, device=%s)…",
                    self._hf_token[:12] if self._hf_token else "NONE",
                    device,
                )

                # use_auth_token is deprecated in huggingface_hub >=0.23;
                # use `token=` instead. Pass both for maximum compat.
                try:
                    pipeline = Pipeline.from_pretrained(
                        self.MODEL_ID,
                        token=self._hf_token,
                    )
                except TypeError:
                    # Older pyannote.audio uses use_auth_token
                    pipeline = Pipeline.from_pretrained(
                        self.MODEL_ID,
                        use_auth_token=self._hf_token,
                    )

                if pipeline is None:
                    raise RuntimeError(
                        "pyannote returned None for 'pyannote/segmentation-3.0'. "
                        "Accept BOTH model licenses:\n"
                        "  1) https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                        "  2) https://huggingface.co/pyannote/segmentation-3.0\n"
                        "Then restart the backend."
                    )

                # Move model to best available device (GPU if present, else CPU)
                pipeline.to(torch.device(device))
                logger.info(
                    "pyannote/speaker-diarization-3.1 pipeline loaded OK on %s", device
                )
                self._pipeline = pipeline
            except ImportError:
                raise RuntimeError(
                    "pyannote.audio not installed. Run: pip install 'pyannote.audio>=3.1'"
                )
            except RuntimeError:
                raise
            except Exception as e:
                msg = str(e)
                if any(k in msg for k in ("401", "403", "GatedRepo", "segmentation", "NoneType", "eval")):
                    raise RuntimeError(
                        "HuggingFace access error for pyannote models.\n"
                        "You must accept BOTH model licenses:\n"
                        "  1) https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                        "  2) https://huggingface.co/pyannote/segmentation-3.0\n"
                        f"(Original error: {e})"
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

        # Run in thread-pool so the async event loop is never blocked during
        # CPU/GPU-intensive diarization. get_running_loop() is the correct
        # modern API (get_event_loop() is deprecated inside async context).
        return await asyncio.get_running_loop().run_in_executor(None, _run)


class NoDiarizationAdapter(BaseDiarizationAdapter):
    """Fallback adapter — assigns all speech to SPEAKER_00."""

    @property
    def provider(self) -> str:
        return "stub"

    async def diarize(self, audio_path: Path) -> list[DiarizationSegment]:
        # Return empty — pipeline will assign SPEAKER_00 to all utterances
        return []
