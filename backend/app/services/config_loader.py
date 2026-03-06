"""Load and merge config files — profiles, pricing, model catalog."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

from app.core.settings import get_settings


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def load_profiles() -> Dict[str, Any]:
    settings = get_settings()
    data = _load_yaml(Path(settings.configs_dir) / "approach_profiles.yaml")
    return data.get("profiles", {})


@lru_cache(maxsize=1)
def load_pricing() -> Dict[str, Any]:
    settings = get_settings()
    return _load_yaml(Path(settings.configs_dir) / "pricing.yaml")


@lru_cache(maxsize=1)
def load_model_catalog() -> Dict[str, Any]:
    settings = get_settings()
    return _load_yaml(Path(settings.configs_dir) / "model_catalog.yaml")


def get_profile(profile_id: str) -> Dict[str, Any]:
    profiles = load_profiles()
    p = profiles.get(profile_id)
    if p is None:
        raise ValueError(f"Unknown profile: {profile_id}. Valid: {list(profiles.keys())}")
    return p


def resolve_run_config(profile_id: str, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Merge profile defaults with per-run overrides into a resolved config."""
    profile = get_profile(profile_id)
    config = dict(profile)
    config["profile_id"] = profile_id

    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(config.get(k), dict):
                config[k] = {**config[k], **v}
            else:
                config[k] = v

    return config


def invalidate_caches() -> None:
    """Call when YAML files change on disk."""
    load_profiles.cache_clear()
    load_pricing.cache_clear()
    load_model_catalog.cache_clear()
