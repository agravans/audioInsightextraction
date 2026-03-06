"""LLM adapters — OllamaChatAdapter, OpenAIChatAdapter."""
from __future__ import annotations

import logging
from typing import Optional

from app.adapters.base import BaseLlmAdapter, LlmResponse, RequiresApiKeyError
from app.core.settings import get_settings

logger = logging.getLogger(__name__)


class OllamaChatAdapter(BaseLlmAdapter):
    """Local Ollama chat completion adapter."""

    def __init__(self, model: Optional[str] = None):
        settings = get_settings()
        self._model = model or settings.ollama_default_chat_model
        self._base_url = settings.ollama_base_url

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "local"

    async def chat(
        self,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> LlmResponse:
        import httpx

        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        async with httpx.AsyncClient(base_url=self._base_url, timeout=120) as client:
            resp = await client.post("/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data.get("message", {}).get("content", "")
        usage = data.get("usage", {})
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)

        return LlmResponse(
            content=content,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            model_id=self._model,
        )


class OpenAIChatAdapter(BaseLlmAdapter):
    """OpenAI chat completion adapter — raises RequiresApiKeyError if key missing."""

    def __init__(self, key: Optional[str] = None, model: str = "gpt-4o-mini"):
        self._key = key
        self._model = model

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "openai"

    async def chat(
        self,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> LlmResponse:
        if not self._key:
            raise RequiresApiKeyError("openai")

        import openai
        client = openai.AsyncOpenAI(api_key=self._key)
        response = await client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        content = response.choices[0].message.content or ""
        return LlmResponse(
            content=content,
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
            model_id=self._model,
        )
