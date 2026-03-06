"""API key management endpoints."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.models.schemas import ApiKeyOut, ApiKeyUpsertRequest, ApiKeyValidateRequest, ApiKeyValidateResult
from app.services.key_service import (
    delete_api_key,
    list_api_keys,
    upsert_api_key,
    validate_api_key,
)

router = APIRouter(prefix="/keys", tags=["api-keys"])


@router.post("", response_model=ApiKeyOut, status_code=201)
async def save_api_key(body: ApiKeyUpsertRequest, db: AsyncSession = Depends(get_db)):
    key_rec = await upsert_api_key(db, body.provider, body.key)
    return _to_schema(key_rec)


@router.get("", response_model=list[ApiKeyOut])
async def list_keys(db: AsyncSession = Depends(get_db)):
    keys = await list_api_keys(db)
    return [_to_schema(k) for k in keys]


@router.delete("/{provider}", status_code=204)
async def remove_key(provider: str, db: AsyncSession = Depends(get_db)):
    deleted = await delete_api_key(db, provider)
    if not deleted:
        raise HTTPException(404, f"No key stored for provider: {provider}")


@router.post("/validate", response_model=ApiKeyValidateResult)
async def validate_key(body: ApiKeyValidateRequest, db: AsyncSession = Depends(get_db)):
    result = await validate_api_key(
        db,
        body.provider,
        plain_key=body.key,
        live_ping=body.live_ping,
    )
    return ApiKeyValidateResult(
        provider=body.provider,
        valid=result["valid"],
        status=result["status"],
        message=result["message"],
        latency_ms=result.get("latency_ms"),
    )


def _to_schema(k) -> ApiKeyOut:
    return ApiKeyOut(
        provider=k.provider,
        key_hint=k.key_hint,
        status=k.status,
        validated_at=k.validated_at,
        error_message=k.error_message,
        updated_at=k.updated_at,
    )
