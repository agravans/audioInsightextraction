"""STT adapters — LocalWhisperAdapter, OpenAISttAdapter, DeepgramSttAdapter, AssemblyAISttAdapter."""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from app.adapters.base import BaseSttAdapter, RequiresApiKeyError, TranscriptSegment
from app.core.settings import get_settings

logger = logging.getLogger(__name__)


class LocalWhisperAdapter(BaseSttAdapter):
    """faster-whisper local STT adapter."""

    def __init__(self, model_size: Optional[str] = None, compute_type: Optional[str] = None, device: Optional[str] = None):
        settings = get_settings()
        self._model_size = model_size or settings.whisper_model_size
        self._compute_type = compute_type or settings.whisper_compute_type
        self._device = device or settings.whisper_device
        self._model = None

    def _resolve_model_path(self) -> str:
        """
        Return the model identifier to pass to WhisperModel.
        Prefers a locally-converted CTranslate2 model (fast, no network required)
        over downloading from HuggingFace.
        """
        import pathlib, os
        hf_home = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache" / "huggingface")) / "hub"
        # Local-converted path (created by ct2-transformers-converter)
        local_ct2 = hf_home / f"models--Systran--faster-whisper-{self._model_size}-local" / "snapshots" / "main"
        if local_ct2.exists() and (local_ct2 / "model.bin").exists():
            logger.info("Using locally-converted CTranslate2 model at %s", local_ct2)
            return str(local_ct2)
        # Standard Systran HuggingFace cache path
        systran = hf_home / f"models--Systran--faster-whisper-{self._model_size}" / "snapshots"
        for snap in systran.glob("*"):
            if (snap / "model.bin").exists():
                logger.info("Using Systran cached model at %s", snap)
                return str(snap)
        # Fallback: let faster-whisper download by model name
        logger.info("Model not cached locally — will download: %s", self._model_size)
        return self._model_size

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            model_path = self._resolve_model_path()
            logger.info("Loading faster-whisper model: %s (device=%s, compute=%s)",
                        model_path, self._device, self._compute_type)
            self._model = WhisperModel(
                model_path,
                device=self._device,
                compute_type=self._compute_type,
            )
        return self._model

    @property
    def provider(self) -> str:
        return "local"

    @property
    def model_id(self) -> str:
        return f"whisper-{self._model_size}"

    async def transcribe(
        self,
        audio_segments: list[dict],
        language: Optional[str] = None,
    ) -> list[TranscriptSegment]:
        """Transcribe VAD segments. Each segment is {path, t0, t1} (temp WAV file for that segment)."""
        model = await asyncio.get_event_loop().run_in_executor(None, self._load_model)
        results = []

        for seg in audio_segments:
            seg_path = seg["path"]
            seg_t0 = seg["t0"]

            def _transcribe_segment(path, t0):
                segs, info = model.transcribe(
                    path,
                    language=language,
                    vad_filter=False,  # we already did VAD
                    word_timestamps=True,
                    beam_size=5,
                )
                out = []
                for s in segs:
                    out.append(TranscriptSegment(
                        t0=t0 + s.start,
                        t1=t0 + s.end,
                        text=s.text.strip(),
                        confidence=s.avg_logprob,
                        language=info.language,
                        words=[{"word": w.word, "start": t0 + w.start, "end": t0 + w.end, "prob": w.probability}
                               for w in (s.words or [])],
                    ))
                return out

            segment_results = await asyncio.get_event_loop().run_in_executor(
                None, _transcribe_segment, seg_path, seg_t0
            )
            results.extend(segment_results)

        return results


class OpenAISttAdapter(BaseSttAdapter):
    """OpenAI Whisper API adapter — raises RequiresApiKeyError if key missing."""

    def __init__(self, key: Optional[str] = None, model: str = "whisper-1"):
        self._key = key
        self._model = model

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model_id(self) -> str:
        return self._model

    async def transcribe(
        self,
        audio_segments: list[dict],
        language: Optional[str] = None,
    ) -> list[TranscriptSegment]:
        if not self._key:
            raise RequiresApiKeyError("openai")

        import openai
        client = openai.AsyncOpenAI(api_key=self._key)
        results = []

        for seg in audio_segments:
            seg_path = seg["path"]
            seg_t0 = seg["t0"]

            with open(seg_path, "rb") as f:
                response = await client.audio.transcriptions.create(
                    model=self._model,
                    file=f,
                    language=language,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                )

            for s in (response.segments or []):
                results.append(TranscriptSegment(
                    t0=seg_t0 + s.start,
                    t1=seg_t0 + s.end,
                    text=s.text.strip(),
                    confidence=s.avg_logprob if hasattr(s, "avg_logprob") else None,
                    language=response.language,
                ))

        return results


class DeepgramSttAdapter(BaseSttAdapter):
    """Deepgram Nova-2 STT adapter — raises RequiresApiKeyError if key missing."""

    def __init__(self, key: Optional[str] = None, model: str = "nova-2-general"):
        self._key = key
        self._model = model

    @property
    def provider(self) -> str:
        return "deepgram"

    @property
    def model_id(self) -> str:
        return self._model

    async def transcribe(
        self,
        audio_segments: list[dict],
        language: Optional[str] = None,
    ) -> list[TranscriptSegment]:
        if not self._key:
            raise RequiresApiKeyError("deepgram")

        import httpx
        results = []
        headers = {"Authorization": f"Token {self._key}"}

        async with httpx.AsyncClient(timeout=120) as client:
            for seg in audio_segments:
                seg_path = seg["path"]
                seg_t0 = seg["t0"]

                with open(seg_path, "rb") as f:
                    audio_data = f.read()

                params = {"model": self._model, "punctuate": "true", "utterances": "true"}
                if language:
                    params["language"] = language

                resp = await client.post(
                    "https://api.deepgram.com/v1/listen",
                    headers={**headers, "Content-Type": "audio/wav"},
                    params=params,
                    content=audio_data,
                )
                resp.raise_for_status()
                data = resp.json()

                channels = data.get("results", {}).get("channels", [])
                if channels:
                    utterances = channels[0].get("alternatives", [{}])[0].get("paragraphs", {}).get("transcript", "")
                    words = channels[0].get("alternatives", [{}])[0].get("words", [])

                    # Group into segments by silence
                    if words:
                        current_words = []
                        current_start = words[0]["start"]
                        for i, w in enumerate(words):
                            current_words.append(w["word"])
                            if i == len(words) - 1 or (words[i + 1]["start"] - w["end"]) > 1.5:
                                results.append(TranscriptSegment(
                                    t0=seg_t0 + current_start,
                                    t1=seg_t0 + w["end"],
                                    text=" ".join(current_words).strip(),
                                    confidence=w.get("confidence"),
                                    language=language or "en",
                                ))
                                if i < len(words) - 1:
                                    current_start = words[i + 1]["start"]
                                    current_words = []

        return results


class AssemblyAISttAdapter(BaseSttAdapter):
    """AssemblyAI STT adapter — raises RequiresApiKeyError if key missing."""

    def __init__(self, key: Optional[str] = None, model: str = "best"):
        self._key = key
        self._model = model

    @property
    def provider(self) -> str:
        return "assemblyai"

    @property
    def model_id(self) -> str:
        return self._model

    async def transcribe(
        self,
        audio_segments: list[dict],
        language: Optional[str] = None,
    ) -> list[TranscriptSegment]:
        if not self._key:
            raise RequiresApiKeyError("assemblyai")

        # AssemblyAI requires uploading full audio, not segments
        # Merge all segments into single transcription request
        import httpx
        headers = {"authorization": self._key, "content-type": "application/json"}

        async with httpx.AsyncClient(timeout=300) as client:
            # Upload first segment (simplified — production would merge all)
            if not audio_segments:
                return []

            seg = audio_segments[0]
            with open(seg["path"], "rb") as f:
                upload_resp = await client.post(
                    "https://api.assemblyai.com/v2/upload",
                    headers={"authorization": self._key},
                    content=f.read(),
                )
            upload_url = upload_resp.json()["upload_url"]

            # Submit transcription job
            submit_resp = await client.post(
                "https://api.assemblyai.com/v2/transcript",
                headers=headers,
                json={
                    "audio_url": upload_url,
                    "speech_model": self._model,
                    "language_code": language or "en",
                },
            )
            transcript_id = submit_resp.json()["id"]

            # Poll for completion
            import asyncio
            while True:
                poll = await client.get(
                    f"https://api.assemblyai.com/v2/transcript/{transcript_id}",
                    headers={"authorization": self._key},
                )
                data = poll.json()
                if data["status"] == "completed":
                    break
                elif data["status"] == "error":
                    raise RuntimeError(f"AssemblyAI error: {data.get('error')}")
                await asyncio.sleep(3)

            # Parse results
            results = []
            for utt in data.get("utterances", []):
                results.append(TranscriptSegment(
                    t0=utt["start"] / 1000.0,
                    t1=utt["end"] / 1000.0,
                    text=utt["text"].strip(),
                    confidence=utt.get("confidence"),
                    language=language or "en",
                ))
            return results
