"""CostEstimator + CostLedger — tracks per-stage costs using pricing.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.services.config_loader import load_pricing


@dataclass
class CostEntry:
    stage: str
    cost_usd: float
    billed_units: Optional[float] = None
    billed_unit_type: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None


class CostLedger:
    """Accumulates costs for a single run."""

    def __init__(self):
        self._entries: list[CostEntry] = []

    def record(
        self,
        stage: str,
        cost_usd: float,
        billed_units: Optional[float] = None,
        billed_unit_type: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self._entries.append(CostEntry(
            stage=stage,
            cost_usd=cost_usd,
            billed_units=billed_units,
            billed_unit_type=billed_unit_type,
            provider=provider,
            model=model,
        ))

    @property
    def total_usd(self) -> float:
        return sum(e.cost_usd for e in self._entries)

    @property
    def entries(self) -> list[CostEntry]:
        return list(self._entries)

    def as_dict_list(self) -> list[dict]:
        return [
            {
                "stage": e.stage,
                "cost_usd": e.cost_usd,
                "billed_units": e.billed_units,
                "billed_unit_type": e.billed_unit_type,
                "provider": e.provider,
                "model": e.model,
            }
            for e in self._entries
        ]


class CostEstimator:
    """Estimates costs for a profile given audio duration and config."""

    def __init__(self):
        self._pricing = load_pricing()

    def estimate_stt(self, provider_key: str, billed_minutes: float) -> float:
        stt_pricing = self._pricing.get("stt", {})
        rate = stt_pricing.get(provider_key, {}).get("cost_per_minute", 0.0)
        return rate * billed_minutes

    def estimate_llm(self, provider_key: str, input_tokens: int, output_tokens: int) -> float:
        llm_pricing = self._pricing.get("llm", {})
        entry = llm_pricing.get(provider_key, {})
        input_rate = entry.get("cost_per_1k_tokens_input", 0.0)
        output_rate = entry.get("cost_per_1k_tokens_output", 0.0)
        return (input_tokens / 1000 * input_rate) + (output_tokens / 1000 * output_rate)

    def estimate_safety(self, provider_key: str, num_items: int) -> float:
        safety_pricing = self._pricing.get("safety_moderation", {})
        rate = safety_pricing.get(provider_key, {}).get("cost_per_1k_items", 0.0)
        return rate * (num_items / 1000)

    def estimate_run(
        self,
        profile_id: str,
        audio_minutes_raw: float,
        vad_speech_ratio: float = 0.55,
        estimated_utterances: int = 100,
        llm_clusters: int = 5,
    ) -> dict:
        """Top-level estimate for a run before execution."""
        billed_minutes = audio_minutes_raw * vad_speech_ratio
        pricing = self._pricing

        from app.services.config_loader import get_profile
        try:
            profile = get_profile(profile_id)
        except ValueError:
            return {"total_usd": 0.0, "breakdown": [], "billed_minutes": billed_minutes}

        stages_config = profile.get("stages", {})
        breakdown = []
        total = 0.0

        # STT
        stt_stage = stages_config.get("stt", {})
        stt_provider = stt_stage.get("provider", "local")
        if stt_provider == "local":
            cost = 0.0
            key = "local_whisper"
        elif stt_provider == "openai":
            cost = self.estimate_stt("openai_whisper", billed_minutes)
            key = "openai_whisper"
        elif stt_provider == "deepgram":
            cost = self.estimate_stt("deepgram_nova2", billed_minutes)
            key = "deepgram_nova2"
        elif stt_provider == "assemblyai":
            cost = self.estimate_stt("assemblyai_best", billed_minutes)
            key = "assemblyai_best"
        else:
            cost = 0.0
            key = "unknown"
        breakdown.append({"stage": "asr_transcribe", "cost_usd": cost, "provider": stt_provider})
        total += cost

        # LLM insights
        llm_stage = stages_config.get("llm", {})
        llm_provider = llm_stage.get("provider", "local")
        if llm_provider == "local":
            llm_cost = 0.0
        elif llm_provider == "openai":
            model = llm_stage.get("model", "gpt-4o-mini")
            pk = "openai_gpt4o_mini" if "mini" in model else "openai_gpt4o"
            # Rough estimate: 500 input + 200 output tokens per cluster
            llm_cost = self.estimate_llm(pk, 500 * llm_clusters, 200 * llm_clusters)
        else:
            llm_cost = 0.0
        breakdown.append({"stage": "llm_insights", "cost_usd": llm_cost, "provider": llm_provider})
        total += llm_cost

        # Safety
        safety_stage = stages_config.get("safety", {})
        safety_provider = safety_stage.get("provider", "stub")
        if safety_provider == "openai":
            safety_cost = self.estimate_safety("openai_moderation", estimated_utterances)
        else:
            safety_cost = 0.0
        breakdown.append({"stage": "safety_moderation", "cost_usd": safety_cost, "provider": safety_provider})
        total += safety_cost

        return {
            "total_usd": round(total, 6),
            "breakdown": breakdown,
            "billed_minutes": round(billed_minutes, 3),
            "audio_minutes_raw": audio_minutes_raw,
            "vad_speech_ratio": vad_speech_ratio,
        }
