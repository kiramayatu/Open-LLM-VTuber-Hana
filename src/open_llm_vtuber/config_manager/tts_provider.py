"""Persistent TTS provider configuration foundation (Part 1).

Mirrors the managed LLM provider registry (`llm_provider.py`) for Text-to-Speech
engines. API keys and sensitive settings are encrypted at rest with AES-256-GCM
via `llm_provider_secrets.py` before being written to `.tts_providers.sqlite3`.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from .llm_provider import (
    _protect_sensitive_settings,
    _redact_sensitive_settings,
    _unprotect_sensitive_settings,
)
from .llm_provider_secrets import (
    LLMProviderSecretError,
    decrypt_text,
    encrypt_text,
    is_encrypted,
    load_encryption_key,
)

DEFAULT_TTS_PROVIDER_DB = ".tts_providers.sqlite3"
_PROVIDER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class TTSProviderType(str, Enum):
    """Supported local, self-hosted, and cloud TTS engines."""

    HANA_TTS = "hana_tts"
    EDGE_TTS = "edge_tts"
    OPENAI_TTS = "openai_tts"
    ELEVENLABS_TTS = "elevenlabs_tts"
    GPT_SOVITS_TTS = "gpt_sovits_tts"
    COSYVOICE_TTS = "cosyvoice_tts"
    COSYVOICE2_TTS = "cosyvoice2_tts"
    GRADIO_VITS = "gradio_vits"
    AZURE_TTS = "azure_tts"
    CARTESIA_TTS = "cartesia_tts"
    FISH_API_TTS = "fish_api_tts"
    SILICONFLOW_TTS = "siliconflow_tts"
    MINIMAX_TTS = "minimax_tts"
    PIPER_TTS = "piper_tts"
    MELO_TTS = "melo_tts"
    X_TTS = "x_tts"
    SHERPA_ONNX_TTS = "sherpa_onnx_tts"
    COQUI_TTS = "coqui_tts"
    BARK_TTS = "bark_tts"
    SPARK_TTS = "spark_tts"
    PYTTSX3_TTS = "pyttsx3_tts"


def _validate_http_url(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    parsed = urlparse(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError("base_url must be a valid HTTP or HTTPS URL")
    if parsed.username or parsed.password:
        raise ValueError("base_url must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain query parameters or fragments")
    return value.rstrip("/")


class TTSProvider(BaseModel):
    """User-managed TTS voice engine profile with encrypted-at-rest API key."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    provider_id: str = Field(default_factory=lambda: uuid4().hex)
    name: str = Field(min_length=1, max_length=120)
    provider_type: TTSProviderType = TTSProviderType.HANA_TTS
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = None
    voice: str | None = Field(default=None, max_length=512)
    model: str | None = Field(default=None, max_length=512)
    enabled: bool = True
    settings: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: _utc_now())
    updated_at: str = Field(default_factory=lambda: _utc_now())

    @field_validator("provider_id")
    @classmethod
    def validate_provider_id(cls, value: str) -> str:
        value = value.strip()
        if not _PROVIDER_ID_RE.fullmatch(value):
            raise ValueError("provider_id must contain only letters, numbers, '.', '_' or '-'")
        return value

    @field_validator("name", "voice", "model")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        return _validate_http_url(value)

    def secret_value(self) -> str | None:
        return self.api_key.get_secret_value() if self.api_key else None

    def to_public_dict(self) -> dict[str, Any]:
        """Return a frontend-safe representation with secrets masked."""
        return {
            "provider_id": self.provider_id,
            "name": self.name,
            "provider_type": self.provider_type.value,
            "base_url": self.base_url,
            "api_key_configured": bool(self.api_key and self.secret_value()),
            "api_key_masked": "••••••••" if self.api_key and self.secret_value() else "",
            "voice": self.voice,
            "model": self.model,
            "enabled": self.enabled,
            "settings": _redact_sensitive_settings(self.settings),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class TTSProviderCreate(BaseModel):
    """Input model for creating a new TTS provider profile."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    provider_type: TTSProviderType = TTSProviderType.HANA_TTS
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = None
    voice: str | None = Field(default=None, max_length=512)
    model: str | None = Field(default=None, max_length=512)
    enabled: bool = True
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "voice", "model")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        return _validate_http_url(value)


class TTSProviderStore:
    """SQLite-backed CRUD store for user-managed TTS providers."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        configured_path = (
            db_path or os.getenv("TTS_PROVIDER_STORE_PATH") or DEFAULT_TTS_PROVIDER_DB
        )
        self.db_path = Path(configured_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA secure_delete = ON")
        self._harden_file_permissions()
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tts_providers (
                provider_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                provider_type TEXT NOT NULL,
                base_url TEXT,
                api_key TEXT,
                voice TEXT,
                model TEXT,
                enabled INTEGER NOT NULL,
                settings_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tts_providers_updated_at "
            "ON tts_providers(updated_at DESC)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tts_provider_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self._encryption_key = load_encryption_key(self.db_path)
        self._migrate_plaintext_secrets()
        self._conn.commit()
        self._harden_file_permissions()

    def _migrate_plaintext_secrets(self) -> None:
        """Encrypt any plaintext secrets or sensitive settings in-place on startup."""
        rows = self._conn.execute(
            "SELECT provider_id, api_key, settings_json FROM tts_providers"
        ).fetchall()
        changed = False
        for row in rows:
            provider_id = row["provider_id"]
            stored_api_key = row["api_key"]
            stored_settings = row["settings_json"]

            encrypted_api_key = (
                stored_api_key
                if not stored_api_key or is_encrypted(stored_api_key)
                else self._encrypt_api_key(stored_api_key)
            )

            try:
                settings = json.loads(stored_settings) if stored_settings else {}
            except (TypeError, ValueError) as exc:
                raise LLMProviderSecretError(
                    f"TTS provider '{provider_id}' has invalid settings data"
                ) from exc
            if not isinstance(settings, dict):
                raise LLMProviderSecretError(
                    f"TTS provider '{provider_id}' has invalid settings data"
                )
            protected_settings = _protect_sensitive_settings(
                settings, self._encryption_key
            )
            encoded_settings = json.dumps(
                protected_settings, ensure_ascii=False, sort_keys=True
            )

            if encrypted_api_key != stored_api_key or encoded_settings != stored_settings:
                with self._conn:
                    self._conn.execute(
                        "UPDATE tts_providers SET api_key = ?, settings_json = ? "
                        "WHERE provider_id = ?",
                        (encrypted_api_key, encoded_settings, provider_id),
                    )
                changed = True

        if changed:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self._conn.execute("VACUUM")
            except sqlite3.Error:
                pass

    def _harden_file_permissions(self) -> None:
        paths = (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        )
        for path in paths:
            try:
                if path.exists():
                    path.chmod(0o600)
            except OSError:
                continue

    def _encrypt_api_key(self, secret: str | None) -> str | None:
        if not secret:
            return None
        return encrypt_text(secret, self._encryption_key)

    def _decrypt_api_key(self, stored: str | None) -> str | None:
        if not stored:
            return None
        if not is_encrypted(stored):
            raise LLMProviderSecretError(
                "Plaintext TTS provider secret encountered in database"
            )
        return decrypt_text(stored, self._encryption_key)

    def create(self, provider: TTSProviderCreate | TTSProvider) -> TTSProvider:
        with self._lock:
            if isinstance(provider, TTSProviderCreate):
                now = _utc_now()
                record = TTSProvider(
                    name=provider.name,
                    provider_type=provider.provider_type,
                    base_url=provider.base_url,
                    api_key=provider.api_key,
                    voice=provider.voice,
                    model=provider.model,
                    enabled=provider.enabled,
                    settings=dict(provider.settings),
                    created_at=now,
                    updated_at=now,
                )
            else:
                record = provider

            try:
                with self._conn:
                    self._conn.execute(
                        """
                        INSERT INTO tts_providers
                          (provider_id, name, provider_type, base_url, api_key,
                           voice, model, enabled, settings_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.provider_id,
                            record.name,
                            record.provider_type.value,
                            record.base_url,
                            self._encrypt_api_key(record.secret_value()),
                            record.voice,
                            record.model,
                            int(record.enabled),
                            json.dumps(
                                _protect_sensitive_settings(
                                    record.settings, self._encryption_key
                                ),
                                ensure_ascii=False,
                                sort_keys=True,
                            ),
                            record.created_at,
                            record.updated_at,
                        ),
                    )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    f"TTS provider '{record.provider_id}' already exists"
                ) from exc
            self._harden_file_permissions()
            return record

    def get(self, provider_id: str) -> TTSProvider | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tts_providers WHERE provider_id = ?",
                (provider_id,),
            ).fetchone()
        return self._row_to_provider(row) if row else None

    def require(self, provider_id: str) -> TTSProvider:
        provider = self.get(provider_id)
        if provider is None:
            raise KeyError(f"TTS provider '{provider_id}' not found")
        return provider

    def list(self, *, enabled_only: bool = False) -> list[TTSProvider]:
        query = "SELECT * FROM tts_providers"
        params: tuple[Any, ...] = ()
        if enabled_only:
            query += " WHERE enabled = 1"
        query += " ORDER BY updated_at DESC, name COLLATE NOCASE ASC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_provider(row) for row in rows]

    def update(self, provider_id: str, changes: Mapping[str, Any]) -> TTSProvider:
        with self._lock:
            existing = self.require(provider_id)
            payload = {
                "provider_id": existing.provider_id,
                "name": existing.name,
                "provider_type": existing.provider_type,
                "base_url": existing.base_url,
                "api_key": existing.api_key,
                "voice": existing.voice,
                "model": existing.model,
                "enabled": existing.enabled,
                "settings": dict(existing.settings),
                "created_at": existing.created_at,
                "updated_at": existing.updated_at,
            }
            payload.update(dict(changes))
            payload["provider_id"] = existing.provider_id
            payload["created_at"] = existing.created_at
            payload["updated_at"] = _utc_now()
            updated = TTSProvider.model_validate(payload)

            with self._conn:
                self._conn.execute(
                    """
                    UPDATE tts_providers
                    SET name = ?, provider_type = ?, base_url = ?, api_key = ?,
                        voice = ?, model = ?, enabled = ?, settings_json = ?, updated_at = ?
                    WHERE provider_id = ?
                    """,
                    (
                        updated.name,
                        updated.provider_type.value,
                        updated.base_url,
                        self._encrypt_api_key(updated.secret_value()),
                        updated.voice,
                        updated.model,
                        int(updated.enabled),
                        json.dumps(
                            _protect_sensitive_settings(
                                updated.settings, self._encryption_key
                            ),
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        updated.updated_at,
                        updated.provider_id,
                    ),
                )
            self._harden_file_permissions()
            return updated

    def get_active_id(self) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM tts_provider_state WHERE key = ?",
                ("active_provider_id",),
            ).fetchone()
        return str(row["value"]) if row and row["value"] else None

    def get_active(self) -> TTSProvider | None:
        provider_id = self.get_active_id()
        if not provider_id:
            return None
        provider = self.get(provider_id)
        if provider is None or not provider.enabled:
            return None
        return provider

    def set_active(self, provider_id: str | None) -> TTSProvider | None:
        with self._lock:
            if provider_id is None:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM tts_provider_state WHERE key = ?",
                        ("active_provider_id",),
                    )
                self._harden_file_permissions()
                return None

            provider = self.require(provider_id)
            if not provider.enabled:
                raise ValueError(f"TTS provider '{provider_id}' is disabled")
            with self._conn:
                self._conn.execute(
                    "INSERT INTO tts_provider_state(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    ("active_provider_id", provider.provider_id),
                )
            self._harden_file_permissions()
            return provider

    def delete(self, provider_id: str) -> bool:
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "DELETE FROM tts_providers WHERE provider_id = ?",
                    (provider_id,),
                )
                if cursor.rowcount > 0:
                    self._conn.execute(
                        "DELETE FROM tts_provider_state WHERE key = ? AND value = ?",
                        ("active_provider_id", provider_id),
                    )
            self._harden_file_permissions()
            return cursor.rowcount > 0

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "TTSProviderStore":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def _row_to_provider(self, row: sqlite3.Row) -> TTSProvider:
        stored_api_key = row["api_key"]
        api_key_value = self._decrypt_api_key(stored_api_key)
        api_key = SecretStr(api_key_value) if api_key_value is not None else None
        stored_settings = (
            json.loads(row["settings_json"]) if row["settings_json"] else {}
        )
        settings = _unprotect_sensitive_settings(
            stored_settings, self._encryption_key
        )
        return TTSProvider(
            provider_id=row["provider_id"],
            name=row["name"],
            provider_type=TTSProviderType(row["provider_type"]),
            base_url=row["base_url"],
            api_key=api_key,
            voice=row["voice"],
            model=row["model"],
            enabled=bool(row["enabled"]),
            settings=settings,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

