"""Authenticated HTTP API for managed TTS providers (Part 2).

Exposes CRUD, active provider switching, connection testing, voice discovery,
live audio preview synthesis, secret reveal, and YAML import under `/tts/providers`.
"""
from __future__ import annotations

import json
import re
import secrets as _secrets
from typing import Any
from uuid import uuid4

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from .config_manager.tts import TTSConfig
from .config_manager.tts_provider import (
    TTSProvider,
    TTSProviderCreate,
    TTSProviderStore,
    TTSProviderType,
)
from .config_manager.tts_provider_connection import (
    TTSConnectionResult,
    TTSPreviewResult,
    TTSProviderConnectionError,
    TTSProviderConnectionManager,
    TTSVoiceInfo,
)
from .config_manager.tts_provider_runtime import (
    import_legacy_tts_provider,
    persist_active_tts_to_conf,
)

security = HTTPBearer(auto_error=False)
MAX_TTS_SETTINGS_BYTES = 32 * 1024
MAX_TTS_PROVIDERS_PER_RESPONSE = 256
MAX_IMPORTED_YAML_BYTES = 512 * 1024


class TTSProviderUpdate(BaseModel):
    """Partial TTS provider update. Omitted API key preserves the stored secret."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=120)
    provider_type: TTSProviderType | None = None
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = None
    voice: str | None = Field(default=None, max_length=512)
    model: str | None = Field(default=None, max_length=512)
    enabled: bool | None = None
    settings: dict[str, Any] | None = None

    @field_validator("name", "voice", "model")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("settings")
    @classmethod
    def validate_settings_size(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if value is None:
            return None
        _validate_settings_payload(value)
        return value


class TTSProviderProbeRequest(BaseModel):
    """Draft or saved TTS provider payload used for connection testing, voice discovery, and audio preview."""

    model_config = ConfigDict(extra="forbid")

    provider_id: str | None = Field(default=None, max_length=128)
    name: str | None = Field(default="TTS Probe", min_length=1, max_length=120)
    provider_type: TTSProviderType | None = None
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = None
    voice: str | None = Field(default=None, max_length=512)
    model: str | None = Field(default=None, max_length=512)
    enabled: bool = True
    settings: dict[str, Any] | None = None
    text: str | None = Field(default=None, max_length=500)

    @field_validator("name", "voice", "model", "text")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("settings")
    @classmethod
    def validate_settings_size(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if value is None:
            return None
        _validate_settings_payload(value)
        return value


class TTSProviderImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_name: str | None = Field(default=None, max_length=120)
    activate: bool = False

    @field_validator("provider_name")
    @classmethod
    def normalize_provider_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class TTSProviderYamlFileImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1, max_length=MAX_IMPORTED_YAML_BYTES)
    provider_name: str | None = Field(default=None, max_length=120)
    activate: bool = False

    @field_validator("filename")
    @classmethod
    def normalize_filename(cls, value: str) -> str:
        value = value.strip()
        if not value or value in {".", ".."} or "/" in value or "\\" in value:
            raise ValueError("filename must be a simple file name")
        return value

    @field_validator("provider_name")
    @classmethod
    def normalize_provider_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


def _validate_settings_payload(value: dict[str, Any]) -> None:
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("settings must contain JSON-compatible values") from exc
    if len(encoded.encode("utf-8")) > MAX_TTS_SETTINGS_BYTES:
        raise ValueError(
            f"settings exceeds the {MAX_TTS_SETTINGS_BYTES // 1024} KiB limit"
        )


def _normalize_api_key(value: str | None) -> str:
    if value is None:
        return ""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1].strip()
    return value


def _auth_dependency(context):
    async def verify_api_key(
        auth: HTTPAuthorizationCredentials = Depends(security),
    ):
        expected = _normalize_api_key(context.system_config.api_key)
        provided = _normalize_api_key(auth.credentials if auth else None)
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server API key is not configured",
            )
        if not auth or not provided or not _secrets.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or Missing API Key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return provided

    return verify_api_key


def _public_provider(provider: TTSProvider) -> dict[str, Any]:
    return provider.to_public_dict()


def _serialized_voices(voices: list[TTSVoiceInfo]) -> list[dict[str, Any]]:
    return [
        {
            "voice_id": v.voice_id,
            "name": v.name or v.voice_id,
            "language": v.language,
            "gender": v.gender,
            "preview_url": v.preview_url,
        }
        for v in voices
    ]


async def _validated_body(request: Request, model_type: type[BaseModel]) -> BaseModel:
    try:
        raw = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    try:
        return model_type.model_validate(raw)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422, detail="Invalid TTS provider configuration"
        ) from exc


def _probe_provider(
    store: TTSProviderStore,
    payload: TTSProviderProbeRequest,
) -> TTSProvider:
    requested = payload.model_dump(exclude_unset=True)
    requested.pop("text", None)
    provider_id = requested.pop("provider_id", None)

    if provider_id:
        existing = store.get(provider_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="TTS provider not found")
        merged = existing.model_dump()
        if "api_key" not in requested:
            requested["api_key"] = existing.api_key
        same_type = (
            requested.get("provider_type") is None
            or requested.get("provider_type") == existing.provider_type
        )
        if "settings" in requested and isinstance(requested["settings"], dict) and same_type:
            merged_settings = dict(existing.settings)
            merged_settings.update(requested["settings"])
            requested["settings"] = merged_settings
        merged.update(requested)
        if merged.get("provider_type") is None:
            merged["provider_type"] = existing.provider_type
        if merged.get("name") is None:
            merged["name"] = existing.name
        if merged.get("settings") is None:
            merged["settings"] = existing.settings if same_type else {}
        return TTSProvider.model_validate(merged)

    provider_type = requested.pop("provider_type", None) or TTSProviderType.HANA_TTS
    name = requested.pop("name", None) or "TTS Probe"
    settings = requested.pop("settings", None) or {}
    return TTSProvider(
        provider_id=f"probe-{uuid4().hex}",
        name=name,
        provider_type=provider_type,
        settings=settings,
        **requested,
    )


def _safe_connection_error(exc: Exception) -> str:
    if isinstance(exc, TTSProviderConnectionError):
        return str(exc)
    return "Could not contact the TTS provider"


async def _refresh_runtime(context) -> bool:
    refresh = getattr(context, "refresh_managed_tts_provider", None)
    if not callable(refresh):
        return False
    try:
        return bool(await refresh())
    except Exception:
        logger.error("Managed TTS provider was saved but runtime refresh failed")
        return False


def init_tts_provider_routes(default_context_cache) -> APIRouter:
    """Create authenticated CRUD, test, voice discovery, preview, and secret-reveal routes for TTS."""
    router = APIRouter(prefix="/tts/providers", tags=["tts-providers"])
    verify_api_key = _auth_dependency(default_context_cache)

    def open_store() -> TTSProviderStore:
        return TTSProviderStore()

    @router.get("", dependencies=[Depends(verify_api_key)])
    async def list_tts_providers() -> dict[str, Any]:
        with open_store() as store:
            providers = store.list()
            if len(providers) > MAX_TTS_PROVIDERS_PER_RESPONSE:
                raise HTTPException(
                    status_code=413,
                    detail="Too many configured TTS providers",
                )
            return {
                "providers": [_public_provider(item) for item in providers],
                "active_provider_id": store.get_active_id(),
                "supported_types": [t.value for t in TTSProviderType],
            }

    @router.post("", dependencies=[Depends(verify_api_key)])
    async def create_tts_provider(request: Request) -> dict[str, Any]:
        payload = await _validated_body(request, TTSProviderCreate)
        try:
            _validate_settings_payload(payload.settings)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        with open_store() as store:
            try:
                provider = store.create(payload)
            except (ValueError, ValidationError) as exc:
                raise HTTPException(
                    status_code=409, detail="Could not create TTS provider"
                ) from exc
            return {"provider": _public_provider(provider)}

    @router.patch("/{provider_id}", dependencies=[Depends(verify_api_key)])
    async def update_tts_provider(provider_id: str, request: Request) -> dict[str, Any]:
        payload = await _validated_body(request, TTSProviderUpdate)
        with open_store() as store:
            was_active = store.get_active_id() == provider_id
            try:
                changes = payload.model_dump(exclude_unset=True)
                provider = store.update(provider_id, changes)
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail="TTS provider not found"
                ) from exc
            except (ValueError, ValidationError) as exc:
                raise HTTPException(
                    status_code=422, detail="Invalid TTS provider configuration"
                ) from exc
            if was_active:
                persist_active_tts_to_conf(provider)
            runtime_applied = (
                await _refresh_runtime(default_context_cache) if was_active else False
            )
            return {
                "provider": _public_provider(provider),
                "active_provider_id": store.get_active_id(),
                "runtime_applied": runtime_applied,
                "requires_reconnect": False,
            }

    @router.delete("/{provider_id}", dependencies=[Depends(verify_api_key)])
    async def delete_tts_provider(provider_id: str) -> dict[str, Any]:
        with open_store() as store:
            was_active = store.get_active_id() == provider_id
            if not store.delete(provider_id):
                raise HTTPException(status_code=404, detail="TTS provider not found")
            runtime_applied = (
                await _refresh_runtime(default_context_cache) if was_active else False
            )
            return {
                "success": True,
                "provider_id": provider_id,
                "active_provider_id": store.get_active_id(),
                "runtime_applied": runtime_applied,
                "requires_reconnect": False,
            }

    @router.post("/{provider_id}/activate", dependencies=[Depends(verify_api_key)])
    async def activate_tts_provider(provider_id: str) -> dict[str, Any]:
        with open_store() as store:
            try:
                provider = store.set_active(provider_id)
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail="TTS provider not found"
                ) from exc
            except ValueError as exc:
                raise HTTPException(
                    status_code=409, detail="TTS provider is disabled"
                ) from exc
            persist_active_tts_to_conf(provider)
            runtime_applied = await _refresh_runtime(default_context_cache)
            return {
                "provider": _public_provider(provider),
                "active_provider_id": provider.provider_id,
                "runtime_applied": runtime_applied,
                "requires_reconnect": False,
            }

    @router.post("/deactivate", dependencies=[Depends(verify_api_key)])
    async def deactivate_tts_provider() -> dict[str, Any]:
        with open_store() as store:
            store.set_active(None)
            runtime_applied = await _refresh_runtime(default_context_cache)
            return {
                "active_provider_id": None,
                "runtime_applied": runtime_applied,
                "requires_reconnect": False,
            }

    @router.post("/test", dependencies=[Depends(verify_api_key)])
    async def test_tts_provider(request: Request) -> Response:
        payload = await _validated_body(request, TTSProviderProbeRequest)
        with open_store() as store:
            try:
                provider = _probe_provider(store, payload)
            except HTTPException:
                raise
            except (ValueError, ValidationError) as exc:
                raise HTTPException(
                    status_code=422, detail="Invalid TTS provider configuration"
                ) from exc

        try:
            result = await TTSProviderConnectionManager().test_connection(provider)
        except Exception:
            logger.error("TTS provider connection test failed")
            result = TTSConnectionResult(
                ok=False,
                provider_id=provider.provider_id,
                provider_name=provider.name,
                provider_type=provider.provider_type.value,
                message="Could not contact the TTS provider",
            )
        return Response(
            content=json.dumps(result.__dict__, ensure_ascii=False),
            media_type="application/json",
            status_code=200 if result.ok else 502,
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/voices/{provider_id}", dependencies=[Depends(verify_api_key)])
    async def discover_saved_provider_voices(provider_id: str) -> Response:
        with open_store() as store:
            try:
                provider = store.require(provider_id)
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail="TTS provider not found"
                ) from exc
        try:
            voices = await TTSProviderConnectionManager().discover_voices(provider)
        except Exception as exc:
            return Response(
                content=json.dumps(
                    {"error": _safe_connection_error(exc)}, ensure_ascii=False
                ),
                media_type="application/json",
                status_code=502,
                headers={"Cache-Control": "no-store"},
            )
        return Response(
            content=json.dumps(
                {"voices": _serialized_voices(voices)}, ensure_ascii=False
            ),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/voices", dependencies=[Depends(verify_api_key)])
    async def discover_unsaved_or_draft_voices(request: Request) -> Response:
        payload = await _validated_body(request, TTSProviderProbeRequest)
        with open_store() as store:
            try:
                provider = _probe_provider(store, payload)
            except HTTPException:
                raise
            except (ValueError, ValidationError) as exc:
                raise HTTPException(
                    status_code=422, detail="Invalid TTS provider configuration"
                ) from exc

        try:
            voices = await TTSProviderConnectionManager().discover_voices(provider)
        except Exception as exc:
            return Response(
                content=json.dumps(
                    {"error": _safe_connection_error(exc)}, ensure_ascii=False
                ),
                media_type="application/json",
                status_code=502,
                headers={"Cache-Control": "no-store"},
            )
        return Response(
            content=json.dumps(
                {"voices": _serialized_voices(voices)}, ensure_ascii=False
            ),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/preview", dependencies=[Depends(verify_api_key)])
    async def preview_tts_voice(request: Request) -> Response:
        payload = await _validated_body(request, TTSProviderProbeRequest)
        with open_store() as store:
            try:
                provider = _probe_provider(store, payload)
            except HTTPException:
                raise
            except (ValueError, ValidationError) as exc:
                raise HTTPException(
                    status_code=422, detail="Invalid TTS provider configuration"
                ) from exc

        sample_text = payload.text or "Hello! This is a voice preview test."
        try:
            result = await TTSProviderConnectionManager().synthesize_preview(
                provider, text=sample_text
            )
        except Exception:
            logger.error("TTS voice preview synthesis failed")
            result = TTSPreviewResult(
                ok=False,
                provider_id=provider.provider_id,
                provider_type=provider.provider_type.value,
                message="Voice preview synthesis failed",
            )
        return Response(
            content=json.dumps(result.__dict__, ensure_ascii=False),
            media_type="application/json",
            status_code=200 if result.ok else 502,
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/{provider_id}/reveal-secret", dependencies=[Depends(verify_api_key)])
    async def reveal_tts_secret(provider_id: str) -> Response:
        with open_store() as store:
            try:
                provider = store.require(provider_id)
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail="TTS provider not found"
                ) from exc
            secret = provider.secret_value()

        if not secret:
            raise HTTPException(
                status_code=404,
                detail="No API key is configured for this TTS provider",
            )

        return Response(
            content=json.dumps({"api_key": secret}, ensure_ascii=False),
            media_type="application/json",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, private",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.post("/import-file", dependencies=[Depends(verify_api_key)])
    async def import_tts_provider_from_yaml_file(request: Request) -> dict[str, Any]:
        payload = await _validated_body(request, TTSProviderYamlFileImportRequest)
        filename = payload.filename.strip()
        if not re.search(r"\.(?:ya?ml)$", filename, re.IGNORECASE):
            raise HTTPException(
                status_code=422, detail="Only .yaml or .yml files can be imported"
            )
        encoded_size = len(payload.content.encode("utf-8"))
        if encoded_size > MAX_IMPORTED_YAML_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Configuration file exceeds the {MAX_IMPORTED_YAML_BYTES // 1024} KiB limit",
            )
        try:
            raw = yaml.safe_load(payload.content)
        except yaml.YAMLError as exc:
            raise HTTPException(
                status_code=422, detail="Invalid YAML configuration"
            ) from exc
        if not isinstance(raw, dict):
            raise HTTPException(
                status_code=422,
                detail="YAML configuration must contain an object at the top level",
            )

        character = raw.get("character_config")
        if not isinstance(character, dict):
            raise HTTPException(
                status_code=422, detail="YAML file does not contain character_config"
            )
        tts_raw = character.get("tts_config")
        if not isinstance(tts_raw, dict):
            raise HTTPException(
                status_code=422,
                detail="YAML file does not contain character_config.tts_config",
            )
        try:
            tts_config = TTSConfig.model_validate(tts_raw)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail="The uploaded tts_config is invalid"
            ) from exc

        with open_store() as store:
            try:
                provider = import_legacy_tts_provider(
                    tts_config,
                    store,
                    provider_name=payload.provider_name or f"Imported {filename}",
                    activate=payload.activate,
                )
            except (ValueError, ValidationError) as exc:
                raise HTTPException(
                    status_code=422, detail="Could not import the TTS configuration"
                ) from exc
            if provider is None:
                raise HTTPException(
                    status_code=409,
                    detail="The uploaded YAML TTS configuration cannot be imported",
                )
            if payload.activate:
                persist_active_tts_to_conf(provider)
            runtime_applied = (
                await _refresh_runtime(default_context_cache)
                if payload.activate
                else False
            )
            return {
                "provider": _public_provider(provider),
                "active_provider_id": store.get_active_id(),
                "runtime_applied": runtime_applied,
            }

    @router.post("/import-current", dependencies=[Depends(verify_api_key)])
    async def import_current_tts_provider(request: Request) -> dict[str, Any]:
        payload = await _validated_body(request, TTSProviderImportRequest)
        if not getattr(default_context_cache, "character_config", None):
            raise HTTPException(
                status_code=503, detail="Character configuration is not loaded"
            )
        tts_config = getattr(default_context_cache.character_config, "tts_config", None)
        if tts_config is None:
            raise HTTPException(
                status_code=503, detail="TTS configuration is not loaded"
            )

        with open_store() as store:
            try:
                provider = import_legacy_tts_provider(
                    tts_config,
                    store,
                    provider_name=payload.provider_name,
                    activate=payload.activate,
                )
            except (ValueError, ValidationError) as exc:
                raise HTTPException(
                    status_code=422, detail="Could not import current TTS configuration"
                ) from exc
            if provider is None:
                raise HTTPException(
                    status_code=409,
                    detail="The current TTS configuration cannot be imported",
                )
            if payload.activate:
                persist_active_tts_to_conf(provider)
            runtime_applied = (
                await _refresh_runtime(default_context_cache)
                if payload.activate
                else False
            )
            return {
                "provider": _public_provider(provider),
                "active_provider_id": store.get_active_id(),
                "runtime_applied": runtime_applied,
            }

    return router

