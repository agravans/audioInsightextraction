"""Fernet-based API key encryption/decryption service."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Optional

import httpx
from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import get_settings
from app.models.db import ApiKey, ApiKeyStatus


def _get_fernet() -> Fernet:
    settings = get_settings()
    secret = settings.key_encryption_secret
    if not secret:
        # In dev mode without a key, use a default (NOT for production)
        import base64
        import hashlib
        h = hashlib.sha256(b"audio-intelligence-studio-dev-key").digest()
        secret = base64.urlsafe_b64encode(h).decode()
    return Fernet(secret.encode() if isinstance(secret, str) else secret)


def encrypt_key(plain_key: str) -> str:
    f = _get_fernet()
    return f.encrypt(plain_key.encode()).decode()


def decrypt_key(encrypted_key: str) -> Optional[str]:
    try:
        f = _get_fernet()
        return f.decrypt(encrypted_key.encode()).decode()
    except (InvalidToken, Exception):
        return None


def get_key_hint(plain_key: str) -> str:
    """Return last 4 characters of key for display."""
    if len(plain_key) <= 4:
        return "****"
    return f"...{plain_key[-4:]}"


# ─── DB helpers ───────────────────────────────────────────────────────────────

async def upsert_api_key(db: AsyncSession, provider: str, plain_key: str) -> ApiKey:
    encrypted = encrypt_key(plain_key)
    hint = get_key_hint(plain_key)
    now = datetime.now(timezone.utc)

    result = await db.execute(select(ApiKey).where(ApiKey.provider == provider))
    existing = result.scalar_one_or_none()

    if existing:
        existing.encrypted_key = encrypted
        existing.key_hint = hint
        existing.status = ApiKeyStatus.saved
        existing.error_message = None
        existing.validated_at = None
        existing.updated_at = now
        await db.flush()
        return existing
    else:
        key_rec = ApiKey(
            provider=provider,
            encrypted_key=encrypted,
            key_hint=hint,
            status=ApiKeyStatus.saved,
            created_at=now,
            updated_at=now,
        )
        db.add(key_rec)
        await db.flush()
        return key_rec


async def get_decrypted_key(db: AsyncSession, provider: str) -> Optional[str]:
    """Retrieve and decrypt a stored API key."""
    result = await db.execute(select(ApiKey).where(ApiKey.provider == provider))
    rec = result.scalar_one_or_none()
    if rec is None:
        return None
    return decrypt_key(rec.encrypted_key)


async def list_api_keys(db: AsyncSession) -> list[ApiKey]:
    result = await db.execute(select(ApiKey))
    return list(result.scalars().all())


async def delete_api_key(db: AsyncSession, provider: str) -> bool:
    result = await db.execute(select(ApiKey).where(ApiKey.provider == provider))
    rec = result.scalar_one_or_none()
    if rec:
        await db.delete(rec)
        await db.flush()
        return True
    return False


# ─── Validation ───────────────────────────────────────────────────────────────

async def validate_api_key(
    db: AsyncSession,
    provider: str,
    plain_key: Optional[str] = None,
    live_ping: bool = False,
) -> dict:
    """
    Validate an API key.
    - If plain_key is provided, validates it directly (format check + optional ping).
    - If plain_key is None, validates the stored key.
    Returns dict with: valid, status, message, latency_ms.
    """
    if plain_key is None:
        plain_key = await get_decrypted_key(db, provider)
        if plain_key is None:
            return {"valid": False, "status": "missing", "message": "No key stored for provider", "latency_ms": None}

    # Format validation
    format_check = _check_key_format(provider, plain_key)
    if not format_check["valid"]:
        await _update_key_status(db, provider, ApiKeyStatus.error, format_check["message"])
        return {**format_check, "latency_ms": None}

    if not live_ping:
        await _update_key_status(db, provider, ApiKeyStatus.validated)
        return {"valid": True, "status": "validated", "message": "Format valid", "latency_ms": None}

    # Live ping
    result = await _live_ping(provider, plain_key)
    if result["valid"]:
        await _update_key_status(db, provider, ApiKeyStatus.validated)
    else:
        await _update_key_status(db, provider, ApiKeyStatus.error, result["message"])
    return result


def _check_key_format(provider: str, key: str) -> dict:
    if provider == "openai":
        if key.startswith("sk-") and len(key) > 20:
            return {"valid": True, "status": "format_ok", "message": "OpenAI key format valid"}
        return {"valid": False, "status": "error", "message": "OpenAI keys must start with 'sk-'"}
    elif provider == "deepgram":
        if len(key) >= 30:
            return {"valid": True, "status": "format_ok", "message": "Deepgram key format valid"}
        return {"valid": False, "status": "error", "message": "Deepgram key too short"}
    elif provider == "assemblyai":
        if len(key) >= 20:
            return {"valid": True, "status": "format_ok", "message": "AssemblyAI key format valid"}
        return {"valid": False, "status": "error", "message": "AssemblyAI key too short"}
    elif provider == "huggingface":
        if key.startswith("hf_") and len(key) > 20:
            return {"valid": True, "status": "format_ok", "message": "HuggingFace token format valid"}
        return {"valid": False, "status": "error", "message": "HuggingFace tokens must start with 'hf_'"}
    return {"valid": True, "status": "format_ok", "message": "Key format check passed"}


async def _live_ping(provider: str, key: str) -> dict:
    start = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            if provider == "openai":
                resp = await client.get(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {key}"},
                )
                latency = (time.monotonic() - start) * 1000
                if resp.status_code == 200:
                    return {"valid": True, "status": "validated", "message": "OpenAI key valid", "latency_ms": latency}
                return {"valid": False, "status": "error", "message": f"OpenAI returned {resp.status_code}", "latency_ms": latency}

            elif provider == "deepgram":
                resp = await client.get(
                    "https://api.deepgram.com/v1/projects",
                    headers={"Authorization": f"Token {key}"},
                )
                latency = (time.monotonic() - start) * 1000
                if resp.status_code == 200:
                    return {"valid": True, "status": "validated", "message": "Deepgram key valid", "latency_ms": latency}
                return {"valid": False, "status": "error", "message": f"Deepgram returned {resp.status_code}", "latency_ms": latency}

            elif provider == "huggingface":
                resp = await client.get(
                    "https://huggingface.co/api/whoami-v2",
                    headers={"Authorization": f"Bearer {key}"},
                )
                latency = (time.monotonic() - start) * 1000
                if resp.status_code == 200:
                    username = resp.json().get("name", "unknown")
                    return {"valid": True, "status": "validated", "message": f"HuggingFace token valid (user: {username})", "latency_ms": latency}
                return {"valid": False, "status": "error", "message": f"HuggingFace returned {resp.status_code} — check token permissions", "latency_ms": latency}

            else:
                latency = (time.monotonic() - start) * 1000
                return {"valid": True, "status": "validated", "message": f"{provider}: format check only (no ping)", "latency_ms": latency}

    except Exception as e:
        latency = (time.monotonic() - start) * 1000
        return {"valid": False, "status": "error", "message": f"Network error: {e}", "latency_ms": latency}


async def _update_key_status(
    db: AsyncSession,
    provider: str,
    status: ApiKeyStatus,
    error_message: Optional[str] = None,
) -> None:
    result = await db.execute(select(ApiKey).where(ApiKey.provider == provider))
    rec = result.scalar_one_or_none()
    if rec:
        rec.status = status
        rec.error_message = error_message
        if status == ApiKeyStatus.validated:
            rec.validated_at = datetime.now(timezone.utc)
        await db.flush()
