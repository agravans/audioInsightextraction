"""GET /configs — returns approach profiles + model catalog + pricing snapshot."""
from __future__ import annotations

from fastapi import APIRouter

from app.models.schemas import ConfigsOut, ProfileOut
from app.services.config_loader import load_model_catalog, load_pricing, load_profiles

router = APIRouter(tags=["configs"])


@router.get("/configs", response_model=ConfigsOut)
async def get_configs():
    """
    Returns all global configuration data needed by the frontend:
    - approach_profiles (A–E)
    - model_catalog (STT, embeddings, LLM, safety, diarization options)
    - pricing snapshot (for client-side cost estimation)
    """
    profiles_raw = load_profiles()
    pricing = load_pricing()
    model_catalog = load_model_catalog()

    profiles = []
    for pid, p in profiles_raw.items():
        profiles.append(ProfileOut(
            id=pid,
            name=p.get("name", pid),
            description=p.get("description", ""),
            icon=p.get("icon", ""),
            color=p.get("color", "#6b7280"),
            estimated_cost_per_hour_usd=p.get("estimated_cost_per_hour_usd", 0.0),
            stages=p.get("stages", {}),
            auto_fallback=p.get("auto_fallback", False),
            notes=p.get("notes", ""),
            status=p.get("status"),
        ))

    return ConfigsOut(
        profiles=profiles,
        model_catalog={k: v for k, v in model_catalog.items() if k != "version"},
        pricing={k: v for k, v in pricing.items() if k != "version"},
        version=pricing.get("version", "unknown"),
    )
