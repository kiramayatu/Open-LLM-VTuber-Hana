"""FastAPI routes for the MCP Server Manager & live tool discovery."""
from __future__ import annotations

import asyncio
import secrets
import shutil
from typing import Any, Callable, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger

from .config_manager.mcp_store import DEFAULT_MCP_STORE_PATH, MCPConfigStore
from .mcpp.mcp_client import MCPClient
from .mcpp.server_registry import ServerRegistry


def _normalize_api_key(value: str | None) -> str:
    return (value or "").strip().strip("'\"")


def _make_verify_api_key(context: Any) -> Callable:
    security = HTTPBearer(auto_error=False)

    def verify_api_key(
        auth: HTTPAuthorizationCredentials = Depends(security),
    ):
        expected = _normalize_api_key(
            getattr(getattr(context, "system_config", None), "api_key", None)
        )
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server API key is not configured",
            )
        provided = _normalize_api_key(auth.credentials if auth else None)
        if not provided or not secrets.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or Missing API Key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return provided

    return verify_api_key


async def _read_json_object(request: Request, *, allow_empty: bool = False) -> dict[str, Any]:
    raw = await request.body()
    if not raw or not raw.strip():
        if allow_empty:
            return {}
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    try:
        parsed = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON request body")
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=422, detail="JSON body must be an object")
    return parsed


def _detect_local_runtimes() -> dict[str, bool]:
    return {
        cmd: bool(shutil.which(cmd))
        for cmd in ("npx", "uvx", "node", "python3", "docker")
    }


def init_mcp_routes(
    default_context_cache: Any,
    *,
    store_factory: Optional[Callable[[], MCPConfigStore]] = None,
    legacy_json_path: str | None = "mcp_servers.json",
) -> APIRouter:
    """Create FastAPI router for managing MCP servers, tool discovery, and hot-reload."""
    router = APIRouter()
    verify_api_key = _make_verify_api_key(default_context_cache)
    cached_runtimes = _detect_local_runtimes()
    reload_lock = asyncio.Lock()

    def _open_store() -> MCPConfigStore:
        if store_factory is not None:
            return store_factory()
        return MCPConfigStore(DEFAULT_MCP_STORE_PATH)

    async def _trigger_reload() -> dict[str, Any]:
        fn = getattr(default_context_cache, "refresh_mcp_servers", None)
        if callable(fn):
            async with reload_lock:
                try:
                    res = await fn()
                    return res if isinstance(res, dict) else {"reloaded": bool(res)}
                except Exception as exc:
                    logger.warning(f"MCP hot-reload warning: {exc}")
                    return {"reloaded": False, "error": "Failed to reload MCP sessions"}
        return {"reloaded": False}

    @router.get("/api/mcp/servers", dependencies=[Depends(verify_api_key)])
    async def list_mcp_servers():
        with _open_store() as store:
            servers = store.list_servers()
            if not servers and legacy_json_path:
                store.import_legacy_json(legacy_json_path)
                servers = store.list_servers()
            enabled_count = sum(1 for s in servers if s.enabled)
            allowed_count = len(store.get_all_allowed_tools())
            return {
                "servers": [s.to_public_dict() for s in servers],
                "runtimes": cached_runtimes,
                "enabled_count": enabled_count,
                "allowed_tools_count": allowed_count,
            }

    @router.post("/api/mcp/servers", dependencies=[Depends(verify_api_key)])
    async def create_mcp_server(request: Request, background_tasks: BackgroundTasks):
        body = await _read_json_object(request)
        try:
            with _open_store() as store:
                srv = store.create_server(
                    name=str(body.get("name") or ""),
                    transport=str(body.get("transport") or "stdio"),
                    enabled=bool(body.get("enabled", True)),
                    command=str(body.get("command") or ""),
                    args=body.get("args") or [],
                    url=body.get("url"),
                    env=body.get("env"),
                    headers=body.get("headers"),
                    cwd=body.get("cwd"),
                    timeout_seconds=body.get("timeout_seconds", 30.0),
                    allowed_tools=body.get("allowed_tools") or [],
                    description=str(body.get("description") or ""),
                )
                pub = srv.to_public_dict()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        background_tasks.add_task(_trigger_reload)
        return {"server": pub, "reload": {"scheduled": True}}

    @router.patch("/api/mcp/servers/{server_id}", dependencies=[Depends(verify_api_key)])
    async def update_mcp_server(
        server_id: str, request: Request, background_tasks: BackgroundTasks
    ):
        body = await _read_json_object(request)
        try:
            with _open_store() as store:
                srv = store.update_server(
                    server_id,
                    name=body["name"] if "name" in body else None,
                    transport=body["transport"] if "transport" in body else None,
                    enabled=body["enabled"] if "enabled" in body else None,
                    command=body["command"] if "command" in body else None,
                    args=body["args"] if "args" in body else None,
                    url=body["url"] if "url" in body else None,
                    env=body["env"] if "env" in body else None,
                    headers=body["headers"] if "headers" in body else None,
                    cwd=body["cwd"] if "cwd" in body else None,
                    timeout_seconds=body["timeout_seconds"] if "timeout_seconds" in body else None,
                    allowed_tools=body["allowed_tools"] if "allowed_tools" in body else None,
                    description=body["description"] if "description" in body else None,
                )
                pub = srv.to_public_dict()
        except KeyError:
            raise HTTPException(status_code=404, detail="MCP server not found")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        background_tasks.add_task(_trigger_reload)
        return {"server": pub, "reload": {"scheduled": True}}

    @router.delete("/api/mcp/servers/{server_id}", dependencies=[Depends(verify_api_key)])
    async def delete_mcp_server(server_id: str, background_tasks: BackgroundTasks):
        with _open_store() as store:
            deleted = store.delete_server(server_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="MCP server not found")
        background_tasks.add_task(_trigger_reload)
        return {"deleted": True, "server_id": server_id, "reload": {"scheduled": True}}

    @router.post("/api/mcp/servers/{server_id}/test", dependencies=[Depends(verify_api_key)])
    async def test_mcp_server(server_id: str):
        """Connect to one MCP server with a bounded timeout and discover its tools."""
        with _open_store() as store:
            srv = store.get_server(server_id)
        if srv is None:
            raise HTTPException(status_code=404, detail="MCP server not found")

        runtime_srv = srv.to_runtime_server()
        registry = ServerRegistry.from_servers([runtime_srv])
        if registry.get_server(runtime_srv.name) is None:
            return {
                "ok": False,
                "server_id": server_id,
                "error": f"Required runtime '{runtime_srv.command}' is not installed on this host.",
                "tools": [],
                "tool_count": 0,
            }

        allowed_set = set(srv.allowed_tools)
        try:
            async def _discover():
                async with MCPClient(registry) as client:
                    return await client.list_tools(runtime_srv.name)

            raw_tools = await asyncio.wait_for(_discover(), timeout=15.0)
            tools = [
                {
                    "name": t.name,
                    "description": str(getattr(t, "description", "") or ""),
                    "input_schema": getattr(t, "inputSchema", {}) or {},
                    "allowed": t.name in allowed_set,
                }
                for t in raw_tools
            ]
            return {
                "ok": True,
                "server_id": server_id,
                "tools": tools,
                "tool_count": len(tools),
            }
        except asyncio.TimeoutError:
            return {
                "ok": False,
                "server_id": server_id,
                "error": "Timed out after 15s while connecting to MCP server.",
                "tools": [],
                "tool_count": 0,
            }
        except Exception as exc:
            root = exc.__cause__ or exc
            logger.warning(f"MCP test connection failed for '{srv.name}': {root}")
            root_str = str(root)
            if "404" in root_str:
                msg = "HTTP 404 Not Found — make sure the n8n workflow is Published/Active and using the Production URL."
            elif "401" in root_str or "403" in root_str:
                msg = f"HTTP Auth error ({type(root).__name__}) — check your Bearer token / HTTP headers."
            elif "ConnectError" in type(root).__name__ or "Connection refused" in root_str:
                msg = "Could not reach MCP server (connection refused — is the service running?)."
            else:
                msg = f"Connection failed: {type(root).__name__}"
            return {
                "ok": False,
                "server_id": server_id,
                "error": msg,
                "tools": [],
                "tool_count": 0,
            }

    @router.post("/api/mcp/reload", dependencies=[Depends(verify_api_key)])
    async def reload_mcp_servers():
        reload_info = await _trigger_reload()
        return reload_info

    return router
