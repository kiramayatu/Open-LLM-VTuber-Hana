"""Encrypted SQLite store for Managed MCP Servers (stdio, SSE, Streamable HTTP).

Stores MCP server definitions with AES-256-GCM encrypted ``env`` and ``headers``
secrets (reusing the application's ``llm_provider_secrets`` key manager),
strict command/URL validation, per-server tool allowlists, and one-time import
from legacy ``mcp_servers.json``.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse
from uuid import uuid4

from loguru import logger

from ..mcpp.types import MCPServer
from .llm_provider_secrets import decrypt_text, encrypt_text, load_encryption_key

DEFAULT_MCP_STORE_PATH = os.getenv("MCP_STORE_PATH", ".mcp_servers.sqlite3")
VALID_MCP_TRANSPORTS = {"stdio", "sse", "streamable_http"}
ALLOWED_STDIO_COMMANDS = {"npx", "uvx", "node", "python", "python3", "docker"}
BLOCKED_ENV_KEYS = {
    "PATH",
    "HOME",
    "PYTHONHOME",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "NODE_OPTIONS",
    "NODE_PATH",
    "DOCKER_HOST",
    "BASH_ENV",
    "ENV",
    "IFS",
}
_BLOCKED_METADATA_HOSTS = {
    "169.254.169.254",
    "metadata.google.internal",
    "100.100.100.200",
    "fd00:ec2::254",
}
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\- ]{0,63}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_HEADER_KEY_RE = re.compile(r"^[A-Za-z0-9\-_]{1,64}$")
_MASKED_VALUE = "***"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_mcp_server_input(
    *,
    name: str,
    transport: str,
    command: str = "",
    args: Sequence[str] = (),
    url: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    headers: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    timeout_seconds: float = 30.0,
    allowed_tools: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate and normalize MCP server configuration before persisting."""
    clean_name = str(name or "").strip()
    if not clean_name or not _NAME_RE.fullmatch(clean_name):
        raise ValueError(
            "Server name must be 1-64 characters using letters, numbers, spaces, '.', '-', or '_'."
        )

    clean_transport = str(transport or "stdio").strip().lower()
    if clean_transport not in VALID_MCP_TRANSPORTS:
        raise ValueError(
            f"Unsupported transport '{clean_transport}'. Must be one of: {', '.join(sorted(VALID_MCP_TRANSPORTS))}."
        )

    clean_command = str(command or "").strip()
    clean_args: List[str] = []
    clean_url: Optional[str] = str(url or "").strip() or None
    clean_env: Dict[str, str] = {}
    clean_headers: Dict[str, str] = {}
    clean_cwd: Optional[str] = str(cwd or "").strip() or None

    if clean_transport == "stdio":
        if not clean_command:
            raise ValueError("Stdio MCP servers require a command (e.g. npx, uvx, node, python3).")
        if any(ch in clean_command for ch in ("\x00", "\n", "\r", ";", "|", "&", "`", "$", "/", "\\")):
            raise ValueError("Stdio command must be a bare executable name without path separators.")
        if clean_command not in ALLOWED_STDIO_COMMANDS:
            raise ValueError(
                f"Command '{clean_command}' is not permitted. Allowed commands: {', '.join(sorted(ALLOWED_STDIO_COMMANDS))}."
            )
        if clean_cwd:
            if "\x00" in clean_cwd or ".." in Path(clean_cwd).parts:
                raise ValueError("Invalid working directory path.")
        if not isinstance(args, (list, tuple)):
            raise ValueError("args must be a list of strings.")
        if len(args) > 40:
            raise ValueError("Too many command arguments (maximum 40).")
        for item in args:
            s = str(item)
            if "\x00" in s:
                raise ValueError("Null bytes are not allowed in command arguments.")
            clean_args.append(s)
        clean_url = None
        if env:
            if not isinstance(env, dict):
                raise ValueError("env must be a key-value object.")
            for k, v in env.items():
                key = str(k).strip()
                if not _ENV_KEY_RE.fullmatch(key):
                    raise ValueError(f"Invalid environment variable name: '{key}'.")
                if key.upper() in BLOCKED_ENV_KEYS:
                    raise ValueError(f"Environment variable '{key}' is blocked for security.")
                val = str(v)
                if "\x00" in val:
                    raise ValueError(f"Null byte not permitted in env '{key}'.")
                clean_env[key] = val
    else:
        if not clean_url:
            raise ValueError(f"'{clean_transport}' MCP servers require an http:// or https:// URL.")
        if any(ch in clean_url for ch in ("\x00", "\n", "\r")):
            raise ValueError("Invalid control characters in URL.")
        parsed = urlparse(clean_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("MCP server URL must start with http:// or https:// and include a valid host.")
        if parsed.hostname.lower() in _BLOCKED_METADATA_HOSTS:
            raise ValueError("Cloud metadata host is blocked for security.")
        clean_command = ""
        clean_args = []
        clean_cwd = None
        if headers:
            if not isinstance(headers, dict):
                raise ValueError("headers must be a key-value object.")
            for k, v in headers.items():
                key = str(k).strip()
                if not _HEADER_KEY_RE.fullmatch(key):
                    raise ValueError(f"Invalid HTTP header name: '{key}'.")
                val = str(v)
                if any(ch in val for ch in ("\x00", "\n", "\r")):
                    raise ValueError(f"Invalid characters in header '{key}'.")
                clean_headers[key] = val

    try:
        clean_timeout = float(timeout_seconds or 30.0)
    except (TypeError, ValueError):
        clean_timeout = 30.0
    clean_timeout = max(5.0, min(120.0, clean_timeout))

    clean_tools: List[str] = []
    seen_tools: set[str] = set()
    for t in allowed_tools or ():
        ts = str(t or "").strip()
        if ts and ts not in seen_tools:
            seen_tools.add(ts)
            clean_tools.append(ts)

    return {
        "name": clean_name,
        "transport": clean_transport,
        "command": clean_command,
        "args": clean_args,
        "url": clean_url,
        "env": clean_env,
        "headers": clean_headers,
        "cwd": clean_cwd,
        "timeout_seconds": clean_timeout,
        "allowed_tools": clean_tools,
    }


@dataclass(slots=True)
class ManagedMCPServer:
    server_id: str
    name: str
    transport: str = "stdio"
    enabled: bool = True
    command: str = ""
    args: List[str] = field(default_factory=list)
    url: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    cwd: Optional[str] = None
    timeout_seconds: float = 30.0
    allowed_tools: List[str] = field(default_factory=list)
    description: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize for API responses with all env/header secret values masked."""
        return {
            "server_id": self.server_id,
            "name": self.name,
            "transport": self.transport,
            "enabled": self.enabled,
            "command": self.command,
            "args": list(self.args),
            "url": self.url,
            "env_keys": sorted(self.env.keys()),
            "header_keys": sorted(self.headers.keys()),
            "masked_env": {k: _MASKED_VALUE for k in self.env},
            "masked_headers": {k: _MASKED_VALUE for k in self.headers},
            "cwd": self.cwd,
            "timeout_seconds": self.timeout_seconds,
            "allowed_tools": list(self.allowed_tools),
            "description": self.description,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_runtime_server(self) -> MCPServer:
        return MCPServer(
            name=self.name,
            command=self.command,
            args=list(self.args),
            env=dict(self.env) if self.env else None,
            cwd=self.cwd,
            timeout=timedelta(seconds=self.timeout_seconds),
            description=self.description or "No description available.",
            transport=self.transport,
            url=self.url,
            headers=dict(self.headers) if self.headers else None,
        )


class MCPConfigStore:
    """SQLite-backed encrypted store for managed MCP servers."""

    def __init__(self, db_path: str | Path = DEFAULT_MCP_STORE_PATH) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._key = load_encryption_key(self.db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mcp_servers (
                server_id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                transport TEXT NOT NULL DEFAULT 'stdio',
                enabled INTEGER NOT NULL DEFAULT 1,
                command TEXT NOT NULL DEFAULT '',
                args_json TEXT NOT NULL DEFAULT '[]',
                url TEXT,
                env_enc TEXT NOT NULL DEFAULT '',
                headers_enc TEXT NOT NULL DEFAULT '',
                cwd TEXT,
                timeout_seconds REAL NOT NULL DEFAULT 30.0,
                allowed_tools_json TEXT NOT NULL DEFAULT '[]',
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()
        self._harden_permissions()

    def _harden_permissions(self) -> None:
        for p in (self.db_path, Path(f"{self.db_path}-wal"), Path(f"{self.db_path}-shm")):
            try:
                if p.exists():
                    p.chmod(0o600)
            except OSError:
                continue

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "MCPConfigStore":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def _encrypt_dict(self, data: Dict[str, str]) -> str:
        if not data:
            return ""
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return encrypt_text(raw, self._key)

    def _decrypt_dict(self, enc: str) -> Dict[str, str]:
        if not enc:
            return {}
        try:
            raw = decrypt_text(enc, self._key)
            parsed = json.loads(raw)
            return {str(k): str(v) for k, v in parsed.items()} if isinstance(parsed, dict) else {}
        except Exception as exc:
            logger.warning(f"Failed to decrypt MCP server secret dictionary: {exc}")
            return {}

    def _row_to_server(self, row: sqlite3.Row) -> ManagedMCPServer:
        return ManagedMCPServer(
            server_id=str(row["server_id"]),
            name=str(row["name"]),
            transport=str(row["transport"] or "stdio"),
            enabled=bool(row["enabled"]),
            command=str(row["command"] or ""),
            args=json.loads(row["args_json"] or "[]"),
            url=str(row["url"]) if row["url"] else None,
            env=self._decrypt_dict(str(row["env_enc"] or "")),
            headers=self._decrypt_dict(str(row["headers_enc"] or "")),
            cwd=str(row["cwd"]) if row["cwd"] else None,
            timeout_seconds=float(row["timeout_seconds"] or 30.0),
            allowed_tools=json.loads(row["allowed_tools_json"] or "[]"),
            description=str(row["description"] or ""),
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
        )

    def list_servers(self) -> List[ManagedMCPServer]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mcp_servers ORDER BY created_at ASC, name ASC"
            ).fetchall()
        return [self._row_to_server(r) for r in rows]

    def get_enabled_servers(self) -> List[ManagedMCPServer]:
        return [s for s in self.list_servers() if s.enabled]

    def get_all_allowed_tools(self) -> List[str]:
        seen: set[str] = set()
        tools: List[str] = []
        for s in self.get_enabled_servers():
            for t in s.allowed_tools:
                if t not in seen:
                    seen.add(t)
                    tools.append(t)
        return tools

    def get_server(self, server_id: str) -> Optional[ManagedMCPServer]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM mcp_servers WHERE server_id = ?", (server_id,)
            ).fetchone()
        return self._row_to_server(row) if row else None

    def get_server_by_name(self, name: str) -> Optional[ManagedMCPServer]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM mcp_servers WHERE lower(name) = lower(?)", (name.strip(),)
            ).fetchone()
        return self._row_to_server(row) if row else None

    def create_server(
        self,
        *,
        name: str,
        transport: str = "stdio",
        enabled: bool = True,
        command: str = "",
        args: Sequence[str] = (),
        url: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        headers: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout_seconds: float = 30.0,
        allowed_tools: Sequence[str] = (),
        description: str = "",
    ) -> ManagedMCPServer:
        clean = validate_mcp_server_input(
            name=name,
            transport=transport,
            command=command,
            args=args,
            url=url,
            env=env,
            headers=headers,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            allowed_tools=allowed_tools,
        )
        if self.get_server_by_name(clean["name"]) is not None:
            raise ValueError(f"MCP server '{clean['name']}' already exists.")

        server_id = f"mcp_{uuid4().hex[:12]}"
        now = _utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO mcp_servers (
                    server_id, name, transport, enabled, command, args_json, url,
                    env_enc, headers_enc, cwd, timeout_seconds, allowed_tools_json,
                    description, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    server_id,
                    clean["name"],
                    clean["transport"],
                    int(bool(enabled)),
                    clean["command"],
                    json.dumps(clean["args"]),
                    clean["url"],
                    self._encrypt_dict(clean["env"]),
                    self._encrypt_dict(clean["headers"]),
                    clean["cwd"],
                    clean["timeout_seconds"],
                    json.dumps(clean["allowed_tools"]),
                    str(description or "").strip()[:300],
                    now,
                    now,
                ),
            )
        return self.get_server(server_id)  # type: ignore[return-value]

    def update_server(
        self,
        server_id: str,
        *,
        name: Optional[str] = None,
        transport: Optional[str] = None,
        enabled: Optional[bool] = None,
        command: Optional[str] = None,
        args: Optional[Sequence[str]] = None,
        url: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        headers: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        allowed_tools: Optional[Sequence[str]] = None,
        description: Optional[str] = None,
    ) -> ManagedMCPServer:
        existing = self.get_server(server_id)
        if existing is None:
            raise KeyError(f"MCP server not found: {server_id}")

        # Merge masked secret updates so editing other fields preserves existing secrets
        merged_env = dict(existing.env)
        if env is not None:
            new_env: Dict[str, str] = {}
            for k, v in env.items():
                key = str(k).strip()
                val = str(v)
                if val == _MASKED_VALUE and key in existing.env:
                    new_env[key] = existing.env[key]
                else:
                    new_env[key] = val
            merged_env = new_env

        merged_headers = dict(existing.headers)
        if headers is not None:
            new_headers: Dict[str, str] = {}
            for k, v in headers.items():
                key = str(k).strip()
                val = str(v)
                if val == _MASKED_VALUE and key in existing.headers:
                    new_headers[key] = existing.headers[key]
                else:
                    new_headers[key] = val
            merged_headers = new_headers

        clean = validate_mcp_server_input(
            name=existing.name if name is None else name,
            transport=existing.transport if transport is None else transport,
            command=existing.command if command is None else command,
            args=existing.args if args is None else args,
            url=existing.url if url is None else url,
            env=merged_env,
            headers=merged_headers,
            cwd=existing.cwd if cwd is None else cwd,
            timeout_seconds=existing.timeout_seconds if timeout_seconds is None else timeout_seconds,
            allowed_tools=existing.allowed_tools if allowed_tools is None else allowed_tools,
        )
        other = self.get_server_by_name(clean["name"])
        if other is not None and other.server_id != server_id:
            raise ValueError(f"MCP server '{clean['name']}' already exists.")

        new_enabled = existing.enabled if enabled is None else bool(enabled)
        new_desc = existing.description if description is None else str(description).strip()[:300]
        now = _utc_now_iso()

        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE mcp_servers SET
                    name = ?, transport = ?, enabled = ?, command = ?, args_json = ?,
                    url = ?, env_enc = ?, headers_enc = ?, cwd = ?, timeout_seconds = ?,
                    allowed_tools_json = ?, description = ?, updated_at = ?
                WHERE server_id = ?
                """,
                (
                    clean["name"],
                    clean["transport"],
                    int(new_enabled),
                    clean["command"],
                    json.dumps(clean["args"]),
                    clean["url"],
                    self._encrypt_dict(clean["env"]),
                    self._encrypt_dict(clean["headers"]),
                    clean["cwd"],
                    clean["timeout_seconds"],
                    json.dumps(clean["allowed_tools"]),
                    new_desc,
                    now,
                    server_id,
                ),
            )
        return self.get_server(server_id)  # type: ignore[return-value]

    def delete_server(self, server_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM mcp_servers WHERE server_id = ?", (server_id,)
            )
            return cur.rowcount > 0

    def import_legacy_json(self, json_path: str | Path = "mcp_servers.json") -> int:
        """Import servers from legacy ``mcp_servers.json`` without overwriting existing rows."""
        path = Path(json_path)
        if not path.exists() or not path.is_file():
            return 0
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"Could not parse legacy MCP config '{path}': {exc}")
            return 0

        servers_map = raw.get("mcp_servers")
        if not isinstance(servers_map, dict):
            return 0

        imported = 0
        for srv_name, cfg in servers_map.items():
            if not isinstance(cfg, dict) or self.get_server_by_name(str(srv_name)) is not None:
                continue
            try:
                transport = str(
                    cfg.get("transport") or ("sse" if cfg.get("url") else "stdio")
                ).lower()
                self.create_server(
                    name=str(srv_name),
                    transport=transport,
                    enabled=bool(cfg.get("enabled", True)),
                    command=str(cfg.get("command") or ""),
                    args=list(cfg.get("args") or []),
                    url=cfg.get("url"),
                    env=cfg.get("env") if isinstance(cfg.get("env"), dict) else None,
                    headers=cfg.get("headers") if isinstance(cfg.get("headers"), dict) else None,
                    cwd=cfg.get("cwd"),
                    timeout_seconds=float(cfg.get("timeout", 30.0) or 30.0),
                    allowed_tools=list(cfg.get("allowed_tools") or []),
                    description=str(cfg.get("description") or ""),
                )
                imported += 1
            except Exception as exc:
                logger.warning(f"Skipping legacy MCP server '{srv_name}': {exc}")
        return imported

