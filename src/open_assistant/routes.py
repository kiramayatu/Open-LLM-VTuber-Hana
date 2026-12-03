import os
import io
import json
import wave
import asyncio
import secrets
from uuid import uuid4
from pathlib import Path
import numpy as np
from datetime import datetime
from fastapi import APIRouter, WebSocket, UploadFile, File, Form, Request, Response, Depends, HTTPException, status, Query
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from starlette.responses import JSONResponse, FileResponse
from starlette.websockets import WebSocketDisconnect
from starlette.background import BackgroundTask
from loguru import logger
from .service_context import ServiceContext
from .websocket_handler import WebSocketHandler
from .proxy_handler import ProxyHandler
from .artifacts.manager import ArtifactManager
from .artifacts.types import ArtifactType
from .artifacts.workspace import WorkspaceManager
from .artifacts.skills import AssistantKnowledgeStore
from .agent.document_ocr import (
    ALLOWED_IMAGE_EXTENSIONS,
    MAX_DOCUMENT_UPLOAD_BYTES,
    build_translated_zip_bundle,
    extract_document,
    is_supported_extension,
    optimize_image_to_webp,
    refine_boxes_with_manga_ocr,
    render_translated_manga_image,
    should_bundle_as_zip,
    translate_ocr_boxes_with_llm,
)

security = HTTPBearer(auto_error=False)


def _normalize_api_key(value: str | None) -> str:
    """Normalize a user-supplied API key without changing its configured value.

    Browsers/settings can preserve surrounding quotes when users paste a YAML-style
    value such as 'olv_...'. Authentication should treat only matching outer quotes
    as formatting noise; embedded quotes remain part of the credential.
    """
    if value is None:
        return ""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1].strip()
    return value

# TTS WebSocket limits to prevent unauthenticated/abusive clients from
# exhausting CPU/GPU resources with huge text or request bursts.
MAX_TTS_TEXT_LENGTH = 16 * 1024
MAX_TTS_SENTENCES = 64
MAX_TTS_REQUESTS_PER_MINUTE = 20
MAX_TTS_WS_MESSAGE_BYTES = 128 * 1024
MAX_TTS_CONNECTIONS = 8
MAX_CLIENT_CONNECTIONS = 32

# Artifact download/export limits. Keep downloads authenticated and bounded.
MAX_ARTIFACT_DOWNLOAD_BYTES = 100 * 1024 * 1024
MAX_WORKSPACE_ZIP_FILES = 1000
MAX_WORKSPACE_ZIP_BYTES = 500 * 1024 * 1024
ARTIFACT_DOWNLOAD_TEMP_DIR = "cache/artifact-downloads"


async def get_current_api_key(
    default_context_cache: ServiceContext,
    auth: HTTPAuthorizationCredentials = Depends(security),
):
    """Dependency to validate the API key from the Authorization header"""
    expected_api_key = _normalize_api_key(default_context_cache.system_config.api_key)
    if not expected_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server API key is not configured",
        )

    provided = _normalize_api_key(auth.credentials if auth else None)
    if not auth or not secrets.compare_digest(provided, expected_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or Missing API Key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return auth.credentials


def init_client_ws_route(default_context_cache: ServiceContext) -> APIRouter:
    """
    Create and return API routes for handling the `/client-ws` WebSocket connections.

    Args:
        default_context_cache: Default service context cache for new sessions.

    Returns:
        APIRouter: Configured router with WebSocket endpoint.
    """

    router = APIRouter()
    ws_handler = WebSocketHandler(default_context_cache)
    proactive_rate_timestamps: list[float] = []

    def _verify_proactive_api_key(
        auth: HTTPAuthorizationCredentials = Depends(HTTPBearer(auto_error=False)),
    ):
        expected = _normalize_api_key(default_context_cache.system_config.api_key)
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

    @router.post("/api/proactive/speak", dependencies=[Depends(_verify_proactive_api_key)])
    async def proactive_speak_webhook(request: Request):
        """Authenticated webhook for n8n / external automations to trigger spoken reminders."""
        import re as _re
        import time as _time

        now = _time.monotonic()
        proactive_rate_timestamps[:] = [t for t in proactive_rate_timestamps if now - t < 60.0]
        if len(proactive_rate_timestamps) >= 15:
            raise HTTPException(
                status_code=429,
                detail="Proactive speak rate limit exceeded (max 15 requests/minute).",
            )

        raw = await request.body()
        if not raw or not raw.strip():
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON request body")
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")

        message = str(body.get("message") or "").strip()
        if not message:
            raise HTTPException(status_code=422, detail="'message' is required")
        if len(message) > 500:
            raise HTTPException(status_code=422, detail="'message' exceeds 500 characters")

        source = str(body.get("source") or "n8n").strip()[:40]
        if not _re.fullmatch(r"[A-Za-z0-9._\- ]{1,40}", source):
            raise HTTPException(status_code=422, detail="Invalid 'source' value")

        mode = str(body.get("mode") or "in_character").strip().lower()
        if mode not in {"in_character", "direct"}:
            raise HTTPException(
                status_code=422, detail="'mode' must be 'in_character' or 'direct'"
            )

        proactive_rate_timestamps.append(now)
        result = await ws_handler.trigger_proactive_reminder(
            message, source=source, mode=mode
        )
        return {"ok": True, "source": source, "mode": mode, **result}

    @router.get("/api/proactive/pending", dependencies=[Depends(_verify_proactive_api_key)])
    async def list_pending_proactive_reminders():
        """List reminders queued while no client session was connected."""
        items = ws_handler.get_pending_reminders()
        return {"pending": items, "count": len(items)}

    @router.websocket("/client-ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket endpoint for client connections"""
        if len(ws_handler.client_connections) >= MAX_CLIENT_CONNECTIONS:
            await websocket.close(code=status.WS_1013_TRY_AGAIN_LATER)
            return

        await websocket.accept()

        # Handle authentication (fail closed; an empty API key never disables auth)
        expected_api_key = _normalize_api_key(default_context_cache.system_config.api_key)
        if not expected_api_key:
            logger.error("WebSocket connection rejected: server API key is not configured")
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        try:
            # Prefer the API key supplied in the WebSocket URL. This makes the
            # authentication flow robust against frontend message-ordering issues.
            query_api_key = websocket.query_params.get("api_key")
            if query_api_key:
                supplied_api_key = _normalize_api_key(query_api_key)
            else:
                # Backward-compatible fallback: require the first frame to be auth.
                auth_msg = await asyncio.wait_for(websocket.receive_json(), timeout=5.0)
                supplied_api_key = _normalize_api_key(auth_msg.get("api_key")) if auth_msg.get("type") == "auth" else None

            if not supplied_api_key or not secrets.compare_digest(supplied_api_key, expected_api_key):
                logger.warning("WebSocket authentication failed")
                await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                return
            logger.info("WebSocket authenticated successfully")
        except asyncio.TimeoutError:
            logger.warning("WebSocket authentication timed out")
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return
        except WebSocketDisconnect:
            return
        except Exception as e:
            logger.error(f"Error during WebSocket authentication: {e}")
            try:
                await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            except Exception:
                pass
            return

        client_uid = str(uuid4())

        try:
            await ws_handler.handle_new_connection(websocket, client_uid)
            await ws_handler.handle_websocket_communication(websocket, client_uid)
        except WebSocketDisconnect:
            await ws_handler.handle_disconnect(client_uid)
        except Exception as e:
            logger.error(f"Error in WebSocket connection: {e}")
            await ws_handler.handle_disconnect(client_uid)
            raise

    return router


def init_proxy_route(default_context_cache: ServiceContext) -> APIRouter:
    """
    Create and return API routes for handling proxy connections.

    Args:
        default_context_cache: Default service context cache for new sessions.

    Returns:
        APIRouter: Configured router with proxy WebSocket endpoint
    """
    router = APIRouter()
    server_config = default_context_cache.system_config
    server_url = f"ws://{server_config.host}:{server_config.port}/client-ws"
    proxy_handler = ProxyHandler(server_url, api_key=server_config.api_key)

    @router.websocket("/proxy-ws")
    async def proxy_endpoint(websocket: WebSocket):
        """WebSocket endpoint for proxy connections"""
        try:
            await proxy_handler.handle_client_connection(websocket)
        except Exception as e:
            logger.error(f"Error in proxy connection: {e}")
            raise

    return router


def _artifact_managers() -> tuple[WorkspaceManager, ArtifactManager]:
    """Open the shared artifact metadata/storage managers used by artifact agents."""
    workspace_manager = WorkspaceManager("generated_files")
    artifact_manager = ArtifactManager(workspace_manager._db_path)
    return workspace_manager, artifact_manager


def _cleanup_temp_file(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _conversation_created_at(conversation_id: str | None) -> str | None:
    """Best-effort creation time from the app's timestamp-prefixed history UID.

    History IDs are created with the server's local clock and do not include a timezone,
    so keep the value timezone-naive rather than incorrectly labeling it as UTC.
    """
    if not conversation_id or len(conversation_id) < 19:
        return None
    raw = conversation_id[:19]
    try:
        datetime.strptime(raw, "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None
    return raw.replace("_", " ")


def _friendly_workspace_name(artifact_manager: ArtifactManager, workspace) -> str:
    artifacts = artifact_manager.list(workspace_id=workspace.workspace_id)
    for artifact in artifacts:
        metadata = artifact.metadata if isinstance(artifact.metadata, dict) else {}
        project_name = metadata.get("project_name")
        if isinstance(project_name, str) and project_name.strip():
            return " ".join(project_name.strip().split())[:60]
    if len(artifacts) == 1:
        stem = Path(artifacts[0].name).stem.replace("_", " ").replace("-", " ").strip()
        return (stem[:1].upper() + stem[1:])[:60] if stem else "General Files"
    exts = {Path(a.name).suffix.lower() for a in artifacts}
    if {".html", ".css", ".js"} & exts:
        return "Web Project"
    if {".xlsx", ".csv"} & exts:
        return "Spreadsheet"
    if {".docx", ".pdf"} & exts:
        return "Documents"
    if ".pptx" in exts:
        return "Presentation"
    return "File Collection" if artifacts else "General Files"


def init_artifact_download_routes(default_context_cache: ServiceContext) -> APIRouter:
    router = APIRouter()

    async def verify_api_key(
        auth: HTTPAuthorizationCredentials = Depends(security),
    ):
        expected = _normalize_api_key(default_context_cache.system_config.api_key)
        if not expected:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Server API key is not configured")
        provided = _normalize_api_key(auth.credentials if auth else None)
        if not provided or not secrets.compare_digest(provided, expected):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or Missing API Key", headers={"WWW-Authenticate": "Bearer"})
        return provided

    @router.get("/artifacts/{artifact_id}/download", dependencies=[Depends(verify_api_key)])
    async def download_artifact(artifact_id: str):
        """Download one managed artifact without exposing its filesystem path."""
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            artifact = artifact_manager.require(artifact_id)
            if artifact.workspace_id is None or not artifact.path:
                raise HTTPException(status_code=404, detail="Artifact file not found")
            path = workspace_manager._resolve_file(artifact.workspace_id, artifact.path)
            if path.is_symlink() or not path.exists() or not path.is_file():
                raise HTTPException(status_code=404, detail="Artifact file not found")
            size = path.stat().st_size
            if size > MAX_ARTIFACT_DOWNLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Artifact exceeds the download size limit")
            return FileResponse(
                path,
                media_type=artifact.mime_type or "application/octet-stream",
                filename=artifact.name,
            )
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.get("/workspaces", dependencies=[Depends(verify_api_key)])
    async def list_artifact_workspaces():
        """List managed artifact workspaces with bounded storage metadata."""
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            items = []
            workspaces = sorted(
                workspace_manager.list(),
                key=lambda w: str(w.created_at or ""),
                reverse=True,
            )
            for workspace in workspaces:
                display_name = workspace.name
                if display_name.strip().lower() in {"vtuber artifacts", "untitled project", "general files"}:
                    display_name = _friendly_workspace_name(artifact_manager, workspace)
                    if display_name and display_name != workspace.name:
                        try:
                            workspace_manager.rename(workspace.workspace_id, display_name, touch_updated=False)
                        except Exception:
                            pass
                items.append({
                    "workspace_id": workspace.workspace_id,
                    "name": display_name,
                    "conversation_id": workspace.conversation_id,
                    "conversation_created_at": _conversation_created_at(workspace.conversation_id),
                    "created_at": workspace.created_at,
                    "updated_at": workspace.updated_at,
                    "size": workspace_manager.size(workspace.workspace_id),
                    "file_count": workspace_manager.file_count(workspace.workspace_id),
                    "artifacts": len(artifact_manager.list(workspace_id=workspace.workspace_id)),
                })
            return {
                "workspaces": items,
                "total_size": workspace_manager.total_size(),
                "max_total_size": workspace_manager.max_total_size,
                "max_workspace_size": workspace_manager.max_workspace_size,
                "max_files_per_workspace": workspace_manager.max_files_per_workspace,
            }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.get("/workspaces/{workspace_id}/files", dependencies=[Depends(verify_api_key)])
    async def list_artifact_workspace_files(workspace_id: str):
        """List regular files and managed artifacts belonging to one workspace."""
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            if workspace_id == "default":
                existing = workspace_manager.list()
                if not existing:
                    return {
                        "workspace": {
                            "workspace_id": "default",
                            "name": "default",
                            "created_at": None,
                            "updated_at": None,
                            "size": 0,
                            "file_count": 0,
                        },
                        "files": [],
                    }
                workspace = existing[0]
                workspace_id = workspace.workspace_id
            else:
                workspace = workspace_manager.require(workspace_id)
            artifacts = {a.path: a for a in artifact_manager.list(workspace_id=workspace_id) if a.path}
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                indexed = {
                    rec["artifact_id"]: rec
                    for rec in kstore.list_indexed_documents(workspace_id=workspace_id)
                }
                skill_artifact_ids = {
                    s.source_artifact_id
                    for s in kstore.list_skills()
                    if s.source_artifact_id and s.enabled
                }
            files = []
            for rel in workspace_manager.list_files(workspace_id):
                artifact = artifacts.get(rel)
                aid = artifact.artifact_id if artifact else None
                idx_meta = indexed.get(aid) if aid else None
                fname = artifact.name if artifact else Path(rel).name
                fsize = Path(workspace.root_path, rel).stat().st_size
                files.append({
                    "artifact_id": aid,
                    "workspace_id": workspace.workspace_id,
                    "name": fname,
                    "filename": fname,
                    "path": rel,
                    "mime_type": artifact.mime_type if artifact else None,
                    "size": fsize,
                    "size_bytes": fsize,
                    "created_at": artifact.created_at if artifact else None,
                    "updated_at": artifact.updated_at if artifact else None,
                    "kind": idx_meta["kind"] if idx_meta else (artifact.artifact_type.value if artifact else None),
                    "ocr_used": idx_meta["ocr_used"] if idx_meta else False,
                    "page_count": idx_meta["page_count"] if idx_meta else 1,
                    "char_count": idx_meta["char_count"] if idx_meta else 0,
                    "is_long_strip": idx_meta["is_long_strip"] if idx_meta else False,
                    "is_skill": bool(aid and aid in skill_artifact_ids),
                    "source": (artifact.metadata or {}).get("source", "ai") if artifact else "ai",
                })
            files.sort(
                key=lambda f: str(f.get("created_at") or f.get("updated_at") or ""),
                reverse=True,
            )
            return {
                "workspace": {
                    "workspace_id": workspace.workspace_id,
                    "name": workspace.name,
                    "created_at": workspace.created_at,
                    "updated_at": workspace.updated_at,
                    "conversation_id": workspace.conversation_id,
                    "conversation_created_at": _conversation_created_at(workspace.conversation_id),
                    "size": workspace_manager.size(workspace_id),
                    "file_count": workspace_manager.file_count(workspace_id),
                },
                "files": files,
            }
        except KeyError:
            raise HTTPException(status_code=404, detail="Workspace not found")
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.delete("/artifacts/{artifact_id}", dependencies=[Depends(verify_api_key)])
    async def delete_artifact(artifact_id: str):
        """Delete one managed artifact with rollback-safe file staging."""
        workspace_manager, artifact_manager = _artifact_managers()
        staged_path: Path | None = None
        original_path: Path | None = None
        try:
            artifact = artifact_manager.require(artifact_id)
            if artifact.workspace_id is None or not artifact.path:
                raise HTTPException(status_code=404, detail="Artifact file not found")
            original_path = workspace_manager._resolve_file(artifact.workspace_id, artifact.path)
            if original_path.is_symlink() or not original_path.exists() or not original_path.is_file():
                raise HTTPException(status_code=404, detail="Artifact file not found")
            staged_path = original_path.with_name(f".{original_path.name}.delete-{uuid4().hex}")
            os.replace(original_path, staged_path)
            try:
                artifact_manager.delete(artifact_id)
            except Exception:
                os.replace(staged_path, original_path)
                staged_path = None
                raise
            try:
                staged_path.unlink(missing_ok=True)
            finally:
                staged_path = None
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                kstore.delete_document_index(artifact_id)
            return {"success": True, "artifact_id": artifact_id}
        except KeyError:
            raise HTTPException(status_code=404, detail="Artifact not found")
        finally:
            if staged_path is not None and original_path is not None:
                try:
                    os.replace(staged_path, original_path)
                except OSError:
                    pass
            artifact_manager.close()
            workspace_manager.close()

    @router.delete("/workspaces/{workspace_id}", dependencies=[Depends(verify_api_key)])
    async def delete_artifact_workspace(workspace_id: str):
        """Delete one workspace transactionally with rollback-safe filesystem staging."""
        workspace_manager, artifact_manager = _artifact_managers()
        staged_root: Path | None = None
        original_root: Path | None = None
        artifact_ids: list[str] = []
        committed = False
        try:
            workspace = workspace_manager.require(workspace_id)
            original_root = workspace.root_path
            staged_root = original_root.with_name(f".{original_root.name}.delete-{uuid4().hex}")
            os.replace(original_root, staged_root)
            try:
                artifact_ids = workspace_manager.delete_workspace_metadata(workspace_id)
                committed = True
            except Exception:
                os.replace(staged_root, original_root)
                staged_root = None
                raise
            # Keep the in-memory artifact cache consistent with the committed DB transaction.
            for artifact_id in artifact_ids:
                artifact_manager._artifacts.pop(artifact_id, None)
            import shutil
            # Cleanup is best-effort after the durable DB transaction commits. If the OS refuses
            # deletion, leave the staged trash directory outside managed workspace metadata; never
            # recreate a workspace that has already been committed as deleted.
            try:
                shutil.rmtree(staged_root, ignore_errors=False)
            except OSError:
                logger.warning(f"Deferred cleanup needed for deleted workspace temp directory: {staged_root}")
            staged_root = None
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                kstore.delete_workspace_index(workspace_id)
            return {"success": True, "workspace_id": workspace_id}
        except KeyError:
            raise HTTPException(status_code=404, detail="Workspace not found")
        finally:
            if staged_root is not None and original_root is not None and not committed:
                try:
                    os.replace(staged_root, original_root)
                except OSError:
                    pass
            artifact_manager.close()
            workspace_manager.close()

    @router.get("/workspaces/{workspace_id}/download.zip", dependencies=[Depends(verify_api_key)])
    async def download_workspace_zip(workspace_id: str):
        """Create a bounded temporary ZIP of one managed workspace and delete it after response."""
        import tempfile
        import zipfile

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            workspace_manager.require(workspace_id)
            files = workspace_manager.list_files(workspace_id)
            if len(files) > MAX_WORKSPACE_ZIP_FILES:
                raise HTTPException(status_code=413, detail="Workspace contains too many files to export")
            total = sum(workspace_manager.require(workspace_id).root_path.joinpath(rel).stat().st_size for rel in files)
            if total > MAX_WORKSPACE_ZIP_BYTES:
                raise HTTPException(status_code=413, detail="Workspace exceeds the ZIP export limit")

            temp_dir = Path(ARTIFACT_DOWNLOAD_TEMP_DIR)
            temp_dir.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix="artifact-", suffix=".zip", dir=temp_dir)
            os.close(fd)
            try:
                with zipfile.ZipFile(temp_name, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=False) as archive:
                    for rel in files:
                        src = workspace_manager._resolve_file(workspace_id, rel)
                        if src.is_symlink() or not src.is_file():
                            raise HTTPException(status_code=404, detail="Workspace contains an invalid file")
                        fd = os.open(src, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                        try:
                            before = os.fstat(fd)
                            if before.st_size > MAX_WORKSPACE_ZIP_BYTES:
                                raise HTTPException(status_code=413, detail="Workspace file exceeds the ZIP export limit")
                            info = zipfile.ZipInfo(rel)
                            info.compress_type = zipfile.ZIP_DEFLATED
                            with os.fdopen(fd, "rb", closefd=True) as source, archive.open(info, "w") as target:
                                fd = -1
                                import shutil
                                shutil.copyfileobj(source, target, length=1024 * 1024)
                                after = os.fstat(source.fileno())
                            if after.st_size != before.st_size:
                                raise HTTPException(status_code=409, detail=f"File changed during ZIP export: {rel}")
                        finally:
                            if fd != -1:
                                os.close(fd)
            except Exception:
                _cleanup_temp_file(temp_name)
                raise

            return FileResponse(
                temp_name,
                media_type="application/zip",
                filename=f"{workspace_id}.zip",
                background=BackgroundTask(_cleanup_temp_file, temp_name),
            )
        finally:
            artifact_manager.close()
            workspace_manager.close()

    async def _read_json_object(request: Request, *, allow_empty: bool = False) -> dict:
        raw = await request.body()
        if not raw.strip():
            if allow_empty:
                return {}
            raise HTTPException(status_code=422, detail="JSON request body is required")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")
        return parsed

    def _sanitize_upload_filename(raw_filename: str | None) -> str:
        import re as _re

        normalized = str(raw_filename or "upload.bin").replace("\\", "/").split("/")[-1]
        normalized = normalized.replace("\x00", "").strip().lstrip(".")
        stem = _re.sub(r"[^A-Za-z0-9._-]+", "_", Path(normalized).stem)
        stem = _re.sub(r"_+", "_", stem).strip("._")
        ext = Path(normalized).suffix.lower()
        if not stem:
            stem = f"file_{uuid4().hex[:8]}"
        return f"{stem[:100]}{ext}"

    @router.post("/workspaces", dependencies=[Depends(verify_api_key)])
    async def create_artifact_workspace(request: Request):
        """Create a new named workspace."""
        body = await _read_json_object(request)
        name = str(body.get("name") or "").strip()[:80]
        if not name:
            raise HTTPException(status_code=422, detail="Workspace name is required")
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            ws = workspace_manager.create(name=name)
            return {
                "workspace": {
                    "workspace_id": ws.workspace_id,
                    "name": ws.name,
                    "created_at": ws.created_at,
                    "updated_at": ws.updated_at,
                    "size": 0,
                    "file_count": 0,
                    "artifacts": 0,
                }
            }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.get("/workspaces/search", dependencies=[Depends(verify_api_key)])
    async def search_workspace_documents(
        q: str = Query(default="", max_length=200),
        workspace_id: str | None = Query(default=None),
    ):
        """Search uploaded workspace documents by filename and compressed OCR/extracted text."""
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                if not q.strip():
                    hits = kstore.list_indexed_documents(workspace_id=workspace_id)[:30]
                else:
                    hits = kstore.search_documents(q, workspace_id=workspace_id, limit=30)
            return {"query": q, "results": hits}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/workspaces/{workspace_id}/upload", dependencies=[Depends(verify_api_key)])
    async def upload_workspace_files(
        workspace_id: str,
        files: list[UploadFile] = File(...),
        ocr_mode: str = Form("auto"),
        compress_images: bool = Form(True),
    ):
        """Upload one or more work docs/images, compress images to WebP, and run Document/OCR extraction."""
        import mimetypes

        if len(files) > 25:
            raise HTTPException(
                status_code=413,
                detail="Too many files in a single upload (maximum 25 files per batch)",
            )
        if ocr_mode not in {"auto", "ocr_only", "manga"}:
            ocr_mode = "auto"

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            if workspace_id == "default":
                existing = sorted(
                    workspace_manager.list(),
                    key=lambda w: str(w.created_at or ""),
                    reverse=True,
                )
                ws = existing[0] if existing else workspace_manager.create(name="Documents & Manga")
            else:
                ws = workspace_manager.require(workspace_id)

            uploaded_items = []
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                for up in files:
                    raw_name = _sanitize_upload_filename(up.filename)
                    if not is_supported_extension(raw_name):
                        raise HTTPException(
                            status_code=422,
                            detail=f"Unsupported file type: {raw_name}",
                        )
                    chunks: list[bytes] = []
                    total_bytes = 0
                    while True:
                        chunk = await up.read(1024 * 1024)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > MAX_DOCUMENT_UPLOAD_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail=f"File '{raw_name}' exceeds {MAX_DOCUMENT_UPLOAD_BYTES // (1024 * 1024)} MiB limit",
                            )
                        chunks.append(chunk)
                    raw_bytes = b"".join(chunks)

                    # Extract text / OCR boxes from original quality bytes first
                    extraction = await extract_document(raw_bytes, raw_name, ocr_mode=ocr_mode)
                    if not extraction.ok:
                        raise HTTPException(
                            status_code=422,
                            detail=extraction.error or f"Could not process {raw_name}",
                        )

                    # Compress uploaded images to WebP to save disk space (~60-80% smaller)
                    ext = Path(raw_name).suffix.lower()
                    store_name = raw_name
                    store_bytes = raw_bytes
                    mime_type = up.content_type or mimetypes.guess_type(raw_name)[0] or "application/octet-stream"
                    if compress_images and ext in ALLOWED_IMAGE_EXTENSIONS and ext != ".webp":
                        try:
                            store_bytes, _, _ = await asyncio.to_thread(
                                optimize_image_to_webp, raw_bytes, quality=85
                            )
                            store_name = f"{Path(raw_name).stem}.webp"
                            mime_type = "image/webp"
                        except Exception:
                            store_bytes = raw_bytes
                            store_name = raw_name

                    # Ensure unique filename inside workspace
                    candidate_name = store_name
                    existing_files = set(workspace_manager.list_files(ws.workspace_id))
                    suffix_idx = 1
                    while candidate_name in existing_files:
                        stem = Path(store_name).stem
                        suf = Path(store_name).suffix
                        candidate_name = f"{stem}_{suffix_idx}{suf}"
                        suffix_idx += 1

                    workspace_manager.write_bytes(ws.workspace_id, candidate_name, store_bytes)
                    art = artifact_manager.create(
                        name=candidate_name,
                        artifact_type=ArtifactType.IMAGE if extraction.kind == "image" else ArtifactType.DOCUMENT,
                        mime_type=mime_type,
                        workspace_id=ws.workspace_id,
                        path=candidate_name,
                        size=len(store_bytes),
                        metadata={
                            "source": "upload",
                            "kind": extraction.kind,
                            "ocr_used": extraction.ocr_used,
                            "page_count": extraction.page_count,
                        },
                    )
                    kstore.upsert_document_index(
                        artifact_id=art.artifact_id,
                        workspace_id=ws.workspace_id,
                        filename=candidate_name,
                        kind=extraction.kind,
                        text=extraction.text,
                        page_count=extraction.page_count,
                        ocr_used=extraction.ocr_used,
                        boxes=extraction.boxes,
                        image_width=extraction.image_width,
                        image_height=extraction.image_height,
                        is_long_strip=extraction.is_long_strip,
                    )
                    try:
                        from .artifacts.memory_store import PersonalMemoryStore
                        from .artifacts.skill_distiller import (
                            extract_distilled_skills_heuristic,
                            has_unsafe_directive,
                        )

                        with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                            mstore.extract_from_upload_background(
                                filename=candidate_name,
                                kind=extraction.kind,
                                text=extraction.text,
                                workspace_id=ws.workspace_id,
                            )
                            b_settings = mstore.get_settings()
                        # Auto-distill 1 reviewable skill from uploaded documents/guides
                        if (
                            b_settings.get("learn_from_docs", True)
                            and extraction.kind in {"pdf", "docx", "pptx", "text"}
                            and len(extraction.text or "") >= 250
                        ):
                            cands = extract_distilled_skills_heuristic(
                                extraction.text, candidate_name, max_skills=1
                            )
                            if cands:
                                c = cands[0]
                                safe = not has_unsafe_directive(c.content)
                                auto_ok = bool(b_settings.get("auto_approve_doc_skills", False)) and safe
                                kstore.create_skill_smart(
                                    title=c.title,
                                    content=c.content,
                                    source_artifact_id=art.artifact_id,
                                    triggers=c.triggers,
                                    trigger_mode="auto_trigger" if auto_ok else "pending_review",
                                    enabled=auto_ok,
                                )
                    except Exception:
                        pass
                    uploaded_items.append(
                        {
                            "artifact_id": art.artifact_id,
                            "workspace_id": ws.workspace_id,
                            "name": candidate_name,
                            "filename": candidate_name,
                            "kind": extraction.kind,
                            "page_count": extraction.page_count,
                            "is_long_strip": extraction.is_long_strip,
                            "mime_type": mime_type,
                            "size": len(store_bytes),
                            "size_bytes": len(store_bytes),
                            "original_size": len(raw_bytes),
                            "extraction": extraction.to_metadata_dict(),
                            "preview": extraction.text[:600],
                        }
                    )
            return {
                "workspace_id": ws.workspace_id,
                "uploaded": uploaded_items,
                "files": uploaded_items,
            }
        except KeyError:
            raise HTTPException(status_code=404, detail="Workspace not found")
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.get("/artifacts/{artifact_id}/preview", dependencies=[Depends(verify_api_key)])
    async def preview_artifact(artifact_id: str):
        """Return extracted/OCR text preview and metadata for inline Workspace reading."""
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            art = artifact_manager.require(artifact_id)
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                rec = kstore.get_document_record(artifact_id)
            text = ""
            if rec:
                text = rec["text"]
            elif art.workspace_id and art.path:
                fpath = workspace_manager._resolve_file(art.workspace_id, art.path)
                if fpath.exists() and fpath.is_file() and fpath.stat().st_size <= 2 * 1024 * 1024:
                    ext = fpath.suffix.lower()
                    if ext in {".txt", ".md", ".csv", ".json", ".py", ".js", ".ts", ".html", ".css", ".yaml", ".yml"}:
                        text = fpath.read_text(encoding="utf-8", errors="replace")[:24000]
            return {
                "artifact_id": art.artifact_id,
                "workspace_id": art.workspace_id,
                "name": art.name,
                "mime_type": art.mime_type,
                "size": art.size,
                "kind": rec["kind"] if rec else art.artifact_type.value,
                "ocr_used": rec["ocr_used"] if rec else False,
                "page_count": rec["page_count"] if rec else 1,
                "is_long_strip": rec["is_long_strip"] if rec else False,
                "text": text,
                "download_url": f"/artifacts/{art.artifact_id}/download",
            }
        except KeyError:
            raise HTTPException(status_code=404, detail="Artifact not found")
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post(
        "/workspaces/{workspace_id}/files/{artifact_id}/translate-manga",
        dependencies=[Depends(verify_api_key)],
    )
    async def translate_workspace_manga_page(
        workspace_id: str,
        artifact_id: str,
        request: Request,
    ):
        """Translate a manga/manhwa image in-place and return inline image or ZIP bundle."""
        import re as _re

        body = await _read_json_object(request, allow_empty=True)
        target_language = str(body.get("target_language") or "English").strip()[:40]
        if not _re.fullmatch(r"[A-Za-z0-9 _()-]{1,40}", target_language):
            raise HTTPException(status_code=422, detail="Invalid target_language value")

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            ws = workspace_manager.require(workspace_id)
            art = artifact_manager.require(artifact_id)
            if art.workspace_id != ws.workspace_id or not art.path:
                raise HTTPException(status_code=404, detail="Artifact not found in workspace")
            img_path = workspace_manager._resolve_file(ws.workspace_id, art.path)
            if not img_path.exists() or not img_path.is_file():
                raise HTTPException(status_code=404, detail="Image file not found")
            img_bytes = img_path.read_bytes()

            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                rec = kstore.get_document_record(artifact_id)
                extraction = await extract_document(img_bytes, art.name, ocr_mode="manga")
                if extraction.boxes:
                    boxes = extraction.boxes
                    is_long_strip = extraction.is_long_strip
                    img_height = extraction.image_height
                    kstore.upsert_document_index(
                        artifact_id=artifact_id,
                        workspace_id=ws.workspace_id,
                        filename=art.name,
                        kind="image",
                        text=extraction.text,
                        page_count=1,
                        ocr_used=True,
                        boxes=boxes,
                        image_width=extraction.image_width,
                        image_height=img_height,
                        is_long_strip=is_long_strip,
                    )
                else:
                    boxes = rec["boxes"] if rec and rec.get("boxes") else []
                    is_long_strip = bool(rec["is_long_strip"]) if rec else False
                    img_height = int(rec["image_height"]) if rec else 0
                    if boxes:
                        boxes = await asyncio.to_thread(
                            refine_boxes_with_manga_ocr, img_bytes, boxes
                        )

                if not boxes:
                    raise HTTPException(
                        status_code=422,
                        detail="No readable speech-bubble text was detected in this image.",
                    )

                main_llm = getattr(getattr(default_context_cache, "agent_engine", None), "_llm", None)
                for sess_ctx in list(getattr(default_context_cache, "_session_contexts", []) or []):
                    sess_llm = getattr(getattr(sess_ctx, "agent_engine", None), "_llm", None)
                    if sess_llm is not None:
                        main_llm = sess_llm
                        break
                lt_endpoint = None
                lt_api_key = None
                try:
                    t_cfg = default_context_cache.character_config.tts_preprocessor_config.translator_config
                    if t_cfg and getattr(t_cfg, "libretranslate", None):
                        lt_endpoint = getattr(t_cfg.libretranslate, "api_endpoint", None)
                        lt_api_key = getattr(t_cfg.libretranslate, "api_key", None)
                except Exception:
                    pass
                translations = await translate_ocr_boxes_with_llm(
                    boxes,
                    target_language,
                    main_llm,
                    libretranslate_endpoint=lt_endpoint,
                    libretranslate_api_key=lt_api_key,
                )
                translated_webp, transcript_md = await asyncio.to_thread(
                    render_translated_manga_image, img_bytes, boxes, translations
                )

                stem = Path(art.name).stem
                out_img_name = f"{stem}_translated.webp"
                out_md_name = f"{stem}_transcript.md"

                def _replace_artifact(
                    *,
                    name: str,
                    artifact_type: ArtifactType,
                    mime_type: str,
                    size: int,
                    metadata: dict,
                ):
                    for attempt in range(2):
                        for existing_art in artifact_manager.list(workspace_id=ws.workspace_id):
                            if existing_art.path == name:
                                try:
                                    artifact_manager.delete(existing_art.artifact_id)
                                except KeyError:
                                    pass
                                kstore.delete_document_index(existing_art.artifact_id)
                        try:
                            return artifact_manager.create(
                                name=name,
                                artifact_type=artifact_type,
                                mime_type=mime_type,
                                workspace_id=ws.workspace_id,
                                path=name,
                                size=size,
                                metadata=metadata,
                            )
                        except FileExistsError:
                            if attempt == 1:
                                raise
                            # Reload from DB in case a concurrent request created it
                            _, fresh_am = _artifact_managers()
                            try:
                                for existing_art in fresh_am.list(workspace_id=ws.workspace_id):
                                    if existing_art.path == name:
                                        fresh_am.delete(existing_art.artifact_id)
                                        kstore.delete_document_index(existing_art.artifact_id)
                            finally:
                                fresh_am.close()

                workspace_manager.write_bytes(ws.workspace_id, out_img_name, translated_webp)
                workspace_manager.write_bytes(
                    ws.workspace_id, out_md_name, transcript_md.encode("utf-8")
                )

                img_art = _replace_artifact(
                    name=out_img_name,
                    artifact_type=ArtifactType.IMAGE,
                    mime_type="image/webp",
                    size=len(translated_webp),
                    metadata={"source": "manga_translation", "source_artifact_id": artifact_id},
                )
                md_art = _replace_artifact(
                    name=out_md_name,
                    artifact_type=ArtifactType.DOCUMENT,
                    mime_type="text/markdown",
                    size=len(transcript_md.encode("utf-8")),
                    metadata={"source": "manga_translation", "source_artifact_id": artifact_id},
                )
                kstore.upsert_document_index(
                    artifact_id=md_art.artifact_id,
                    workspace_id=ws.workspace_id,
                    filename=out_md_name,
                    kind="text",
                    text=transcript_md,
                    page_count=1,
                    ocr_used=True,
                )

                use_zip = should_bundle_as_zip(image_count=1, max_image_height=img_height) or is_long_strip
                zip_art_id = None
                if use_zip:
                    zip_bytes = build_translated_zip_bundle(
                        [(out_img_name, translated_webp)], transcript_md
                    )
                    zip_name = f"{stem}_translated.zip"
                    workspace_manager.write_bytes(ws.workspace_id, zip_name, zip_bytes)
                    zip_art = _replace_artifact(
                        name=zip_name,
                        artifact_type=ArtifactType.FILE,
                        mime_type="application/zip",
                        size=len(zip_bytes),
                        metadata={"source": "manga_translation", "source_artifact_id": artifact_id},
                    )
                    zip_art_id = zip_art.artifact_id

            return {
                "workspace_id": ws.workspace_id,
                "target_language": target_language,
                "delivery_mode": "zip_bundle" if use_zip else "inline",
                "translated_image_artifact_id": img_art.artifact_id,
                "translated_image_url": f"/artifacts/{img_art.artifact_id}/download",
                "translated_artifact": {
                    "artifact_id": img_art.artifact_id,
                    "filename": out_img_name,
                    "download_url": f"/artifacts/{img_art.artifact_id}/download",
                },
                "transcript_artifact_id": md_art.artifact_id,
                "zip_artifact_id": zip_art_id,
                "zip_download_url": f"/artifacts/{zip_art_id}/download" if zip_art_id else None,
                "bubble_count": len(boxes),
                "transcript": transcript_md,
            }
        except KeyError:
            raise HTTPException(status_code=404, detail="Workspace or artifact not found")
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post(
        "/workspaces/{workspace_id}/translate-manga-batch",
        dependencies=[Depends(verify_api_key)],
    )
    async def translate_manga_batch(
        workspace_id: str,
        request: Request,
    ):
        """Translate multiple manga/manhwa/manhua pages sequentially and ZIP-bundle when >2 pages."""
        import re as _re

        payload = await _read_json_object(request, allow_empty=True)
        raw_ids = payload.get("artifact_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise HTTPException(status_code=400, detail="artifact_ids must be a non-empty list")
        artifact_ids = [str(x).strip() for x in raw_ids if str(x).strip()][:25]
        if not artifact_ids:
            raise HTTPException(status_code=400, detail="artifact_ids must be a non-empty list")
        target_language = str(payload.get("target_language") or "English").strip()[:40] or "English"
        if not _re.fullmatch(r"[A-Za-z0-9 _()-]{1,40}", target_language):
            raise HTTPException(status_code=422, detail="Invalid target_language value")

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            ws = (
                workspace_manager.get_or_create_default()
                if workspace_id == "default"
                else workspace_manager.require(workspace_id)
            )
            main_llm = getattr(getattr(default_context_cache, "agent_engine", None), "_llm", None)
            for sess_ctx in list(getattr(default_context_cache, "_session_contexts", []) or []):
                sess_llm = getattr(getattr(sess_ctx, "agent_engine", None), "_llm", None)
                if sess_llm is not None:
                    main_llm = sess_llm
                    break
            lt_endpoint = None
            lt_api_key = None
            try:
                t_cfg = default_context_cache.character_config.tts_preprocessor_config.translator_config
                if t_cfg and getattr(t_cfg, "libretranslate", None):
                    lt_endpoint = getattr(t_cfg.libretranslate, "api_endpoint", None)
                    lt_api_key = getattr(t_cfg.libretranslate, "api_key", None)
            except Exception:
                pass

            translated_pages_for_zip: list[tuple[str, bytes]] = []
            combined_transcript_parts: list[str] = []
            page_results: list[dict] = []
            total_bubbles = 0
            max_img_height = 0
            any_long_strip = False

            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                def _replace_batch_artifact(
                    *,
                    name: str,
                    artifact_type: ArtifactType,
                    mime_type: str,
                    size: int,
                    metadata: dict,
                ):
                    for attempt in range(2):
                        for existing_art in artifact_manager.list(workspace_id=ws.workspace_id):
                            if existing_art.path == name:
                                try:
                                    artifact_manager.delete(existing_art.artifact_id)
                                except KeyError:
                                    pass
                                kstore.delete_document_index(existing_art.artifact_id)
                        try:
                            return artifact_manager.create(
                                name=name,
                                artifact_type=artifact_type,
                                mime_type=mime_type,
                                workspace_id=ws.workspace_id,
                                path=name,
                                size=size,
                                metadata=metadata,
                            )
                        except FileExistsError:
                            if attempt == 1:
                                raise
                            _, fresh_am = _artifact_managers()
                            try:
                                for existing_art in fresh_am.list(workspace_id=ws.workspace_id):
                                    if existing_art.path == name:
                                        fresh_am.delete(existing_art.artifact_id)
                                        kstore.delete_document_index(existing_art.artifact_id)
                            finally:
                                fresh_am.close()

                # Process pages SEQUENTIALLY so local LLMs (Ollama/llama.cpp) never queue & timeout
                for idx, art_id in enumerate(artifact_ids, 1):
                    try:
                        art = artifact_manager.require(art_id)
                    except KeyError:
                        continue
                    if art.workspace_id != ws.workspace_id:
                        continue
                    img_path = workspace_manager._resolve_file(ws.workspace_id, art.path)
                    if not img_path.exists() or not img_path.is_file():
                        continue
                    img_bytes = img_path.read_bytes()

                    extraction = await extract_document(img_bytes, art.name, ocr_mode="manga")
                    boxes = extraction.boxes or []
                    if not boxes:
                        rec = kstore.get_document_record(art_id)
                        if rec and rec.get("boxes"):
                            boxes = await asyncio.to_thread(
                                refine_boxes_with_manga_ocr, img_bytes, rec["boxes"]
                            )
                    if not boxes:
                        continue

                    img_h = extraction.image_height or 0
                    max_img_height = max(max_img_height, img_h)
                    if extraction.is_long_strip:
                        any_long_strip = True

                    kstore.upsert_document_index(
                        artifact_id=art_id,
                        workspace_id=ws.workspace_id,
                        filename=art.name,
                        kind="image",
                        text=extraction.text,
                        page_count=1,
                        ocr_used=True,
                        boxes=boxes,
                        image_width=extraction.image_width,
                        image_height=img_h,
                        is_long_strip=extraction.is_long_strip,
                    )

                    translations = await translate_ocr_boxes_with_llm(
                        boxes,
                        target_language,
                        main_llm,
                        libretranslate_endpoint=lt_endpoint,
                        libretranslate_api_key=lt_api_key,
                    )
                    translated_webp, transcript_md = await asyncio.to_thread(
                        render_translated_manga_image, img_bytes, boxes, translations
                    )

                    stem = Path(art.name).stem
                    out_img_name = f"{stem}_translated.webp"
                    out_md_name = f"{stem}_transcript.md"
                    workspace_manager.write_bytes(ws.workspace_id, out_img_name, translated_webp)
                    workspace_manager.write_bytes(
                        ws.workspace_id, out_md_name, transcript_md.encode("utf-8")
                    )

                    img_art = _replace_batch_artifact(
                        name=out_img_name,
                        artifact_type=ArtifactType.IMAGE,
                        mime_type="image/webp",
                        size=len(translated_webp),
                        metadata={"source": "manga_translation", "source_artifact_id": art_id},
                    )
                    md_art = _replace_batch_artifact(
                        name=out_md_name,
                        artifact_type=ArtifactType.DOCUMENT,
                        mime_type="text/markdown",
                        size=len(transcript_md.encode("utf-8")),
                        metadata={"source": "manga_translation", "source_artifact_id": art_id},
                    )
                    kstore.upsert_document_index(
                        artifact_id=md_art.artifact_id,
                        workspace_id=ws.workspace_id,
                        filename=out_md_name,
                        kind="text",
                        text=transcript_md,
                        page_count=1,
                        ocr_used=True,
                    )

                    translated_pages_for_zip.append((f"{idx:02d}_{out_img_name}", translated_webp))
                    combined_transcript_parts.append(f"## Page {idx}: {art.name}\n\n{transcript_md}")
                    total_bubbles += len(boxes)
                    page_results.append(
                        {
                            "source_artifact_id": art_id,
                            "filename": art.name,
                            "translated_artifact": {
                                "artifact_id": img_art.artifact_id,
                                "filename": out_img_name,
                                "download_url": f"/artifacts/{img_art.artifact_id}/download",
                            },
                            "transcript_artifact_id": md_art.artifact_id,
                            "bubble_count": len(boxes),
                            "transcript": transcript_md,
                        }
                    )

                if not page_results:
                    raise HTTPException(
                        status_code=422,
                        detail="No readable speech-bubble text was detected in the selected images.",
                    )

                combined_transcript = "\n\n---\n\n".join(combined_transcript_parts).strip() + "\n"
                use_zip = (
                    should_bundle_as_zip(
                        image_count=len(page_results),
                        max_image_height=max_img_height,
                    )
                    or any_long_strip
                )
                zip_art_id = None
                zip_name = None
                if use_zip:
                    zip_bytes = build_translated_zip_bundle(
                        translated_pages_for_zip, combined_transcript
                    )
                    lang_slug = _re.sub(r"[^a-z0-9]+", "_", target_language.lower()).strip("_") or "en"
                    zip_name = f"translated_manga_{len(page_results)}pages_{lang_slug}.zip"
                    workspace_manager.write_bytes(ws.workspace_id, zip_name, zip_bytes)
                    zip_art = _replace_batch_artifact(
                        name=zip_name,
                        artifact_type=ArtifactType.FILE,
                        mime_type="application/zip",
                        size=len(zip_bytes),
                        metadata={
                            "source": "manga_translation_batch",
                            "page_count": len(page_results),
                        },
                    )
                    zip_art_id = zip_art.artifact_id

            return {
                "workspace_id": ws.workspace_id,
                "target_language": target_language,
                "delivery_mode": "zip_bundle" if use_zip else "inline",
                "page_count": len(page_results),
                "total_bubbles": total_bubbles,
                "zip_artifact_id": zip_art_id,
                "zip_filename": zip_name,
                "zip_download_url": f"/artifacts/{zip_art_id}/download" if zip_art_id else None,
                "transcript": combined_transcript,
                "pages": page_results,
            }
        except KeyError:
            raise HTTPException(status_code=404, detail="Workspace not found")
        finally:
            artifact_manager.close()
            workspace_manager.close()

    # ------------------------------------------------------------------
    # Assistant Skills / Knowledge Endpoints
    # ------------------------------------------------------------------
    async def _refresh_skills() -> bool:
        fn = getattr(default_context_cache, "refresh_assistant_skills", None)
        if callable(fn):
            try:
                return bool(await fn())
            except Exception:
                return False
        return False

    @router.get("/api/skills", dependencies=[Depends(verify_api_key)])
    async def list_assistant_skills():
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                skills = kstore.list_skills()
                _, used_chars, max_chars = kstore.build_active_skills_prompt()
            return {
                "skills": [s.to_dict() for s in skills],
                "budget_used_chars": used_chars,
                "budget_max_chars": max_chars,
            }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    def _resolve_artifact_text(
        kstore: AssistantKnowledgeStore,
        artifact_manager: ArtifactManager,
        workspace_manager: WorkspaceManager,
        source_artifact_id: str,
    ) -> tuple[str, str]:
        rec = kstore.get_document_record(str(source_artifact_id))
        if rec and rec.get("text"):
            return str(rec["filename"]), str(rec["text"])
        try:
            art = artifact_manager.require(str(source_artifact_id))
        except KeyError:
            return "", ""
        if art and art.workspace_id and art.path:
            fpath = workspace_manager._resolve_file(art.workspace_id, art.path)
            if fpath.exists() and fpath.is_file():
                if fpath.suffix.lower() in {
                    ".txt", ".md", ".csv", ".json", ".py", ".js", ".ts",
                    ".html", ".css", ".yaml", ".yml",
                }:
                    return art.name, fpath.read_text(encoding="utf-8", errors="replace")[:24000]
                try:
                    from .artifacts.document_ocr import extract_document

                    ext_res = extract_document(fpath.read_bytes(), art.name, ocr_mode="auto")
                    return art.name, ext_res.text
                except Exception:
                    return art.name, ""
        return "", ""

    @router.post("/api/skills", dependencies=[Depends(verify_api_key)])
    async def create_assistant_skill(request: Request):
        from .artifacts.skill_distiller import (
            extract_distilled_skills_heuristic,
            has_unsafe_directive,
        )

        body = await _read_json_object(request)
        title = str(body.get("title") or "").strip()
        content = str(body.get("content") or "").strip()
        source_artifact_id = body.get("source_artifact_id")
        enabled = bool(body.get("enabled", True))
        distill = bool(body.get("distill", bool(source_artifact_id and not content)))
        trigger_mode = str(body.get("trigger_mode") or "always_on")
        scope = str(body.get("scope") or "global")
        triggers = body.get("triggers") if isinstance(body.get("triggers"), list) else []
        dedup_mode = str(body.get("dedup_mode") or "merge")

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                if source_artifact_id and not content:
                    fname, doc_text = _resolve_artifact_text(
                        kstore, artifact_manager, workspace_manager, str(source_artifact_id)
                    )
                    if not doc_text or not doc_text.strip():
                        raise HTTPException(
                            status_code=404,
                            detail="Source document text not found for pinning as skill",
                        )
                    if distill:
                        cands = extract_distilled_skills_heuristic(doc_text, fname, max_skills=1)
                        if cands:
                            if not title:
                                title = cands[0].title
                            content = cands[0].content
                            if not triggers:
                                triggers = cands[0].triggers
                    if not content:
                        content = doc_text[:2400]
                    if not title:
                        title = Path(fname).stem.replace("_", " ").replace("-", " ")
                    # THREAT_MODEL guardrail: skills distilled from untrusted docs that contain
                    # URLs, shell/MCP commands, or prompt-injection phrases require explicit approval
                    if has_unsafe_directive(f"{title}\n{content}"):
                        trigger_mode = "pending_review"
                        enabled = False
                try:
                    skill, dedup_status = kstore.create_skill_smart(
                        title=title,
                        content=content,
                        source_artifact_id=str(source_artifact_id) if source_artifact_id else None,
                        enabled=enabled,
                        trigger_mode=trigger_mode,
                        scope=scope,
                        triggers=triggers,
                        dedup_mode=dedup_mode,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                _, used_chars, max_chars = kstore.build_active_skills_prompt()
            applied = await _refresh_skills()
            return {
                "skill": skill.to_dict(),
                "dedup_status": dedup_status,
                "budget_used_chars": used_chars,
                "budget_max_chars": max_chars,
                "runtime_applied": applied,
            }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/api/skills/distill-preview", dependencies=[Depends(verify_api_key)])
    async def distill_skill_preview(request: Request):
        from .artifacts.skill_distiller import (
            classify_candidates_against_existing,
            extract_distilled_skills_heuristic,
        )

        body = await _read_json_object(request)
        source_artifact_id = body.get("source_artifact_id")
        raw_text = str(body.get("text") or "").strip()
        filename = str(body.get("filename") or "notes.txt").strip()

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                if source_artifact_id and not raw_text:
                    fname, doc_text = _resolve_artifact_text(
                        kstore, artifact_manager, workspace_manager, str(source_artifact_id)
                    )
                    filename = fname or filename
                    raw_text = doc_text
                if not raw_text:
                    raise HTTPException(status_code=404, detail="No text available to distill")
                existing = kstore.list_skills()
                cands = extract_distilled_skills_heuristic(raw_text, filename)
                classified = classify_candidates_against_existing(cands, existing)
                return {
                    "filename": filename,
                    "candidates": [c.to_dict() for c in classified],
                }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/api/skills/tidy", dependencies=[Depends(verify_api_key)])
    async def tidy_assistant_skills():
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                result = kstore.tidy_skills()
                _, used_chars, max_chars = kstore.build_active_skills_prompt()
            await _refresh_skills()
            return {**result, "budget_used_chars": used_chars, "budget_max_chars": max_chars}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.get("/api/skills/export", dependencies=[Depends(verify_api_key)])
    async def export_assistant_skills():
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                return {"markdown": kstore.export_skills_markdown()}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/api/skills/import", dependencies=[Depends(verify_api_key)])
    async def import_assistant_skills(request: Request):
        body = await _read_json_object(request)
        markdown = str(body.get("markdown") or "")
        if not markdown.strip():
            raise HTTPException(status_code=422, detail="markdown cannot be empty")
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                res = kstore.import_skills_markdown(markdown)
            await _refresh_skills()
            return res
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.patch("/api/skills/{skill_id}", dependencies=[Depends(verify_api_key)])
    async def update_assistant_skill(skill_id: str, request: Request):
        body = await _read_json_object(request)
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                try:
                    skill = kstore.update_skill(
                        skill_id,
                        title=body.get("title") if "title" in body else None,
                        content=body.get("content") if "content" in body else None,
                        enabled=body.get("enabled") if "enabled" in body else None,
                        summary=body.get("summary") if "summary" in body else None,
                        trigger_mode=body.get("trigger_mode") if "trigger_mode" in body else None,
                        scope=body.get("scope") if "scope" in body else None,
                        triggers=body.get("triggers") if isinstance(body.get("triggers"), list) else None,
                    )
                except KeyError as exc:
                    raise HTTPException(status_code=404, detail="Skill not found") from exc
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                _, used_chars, max_chars = kstore.build_active_skills_prompt()
            applied = await _refresh_skills()
            return {
                "skill": skill.to_dict(),
                "budget_used_chars": used_chars,
                "budget_max_chars": max_chars,
                "runtime_applied": applied,
            }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.delete("/api/skills/{skill_id}", dependencies=[Depends(verify_api_key)])
    async def delete_assistant_skill(skill_id: str):
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                if not kstore.delete_skill(skill_id):
                    raise HTTPException(status_code=404, detail="Skill not found")
                _, used_chars, max_chars = kstore.build_active_skills_prompt()
            applied = await _refresh_skills()
            return {
                "success": True,
                "skill_id": skill_id,
                "budget_used_chars": used_chars,
                "budget_max_chars": max_chars,
                "runtime_applied": applied,
            }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    # ------------------------------------------------------------------
    # Brain: 3-Tier Personal Memory, Habit Evolution & RAG Settings
    # ------------------------------------------------------------------
    @router.get("/api/brain/memories", dependencies=[Depends(verify_api_key)])
    async def list_brain_memories(
        q: str = Query(default="", max_length=200),
        scope: str | None = Query(default=None),
        category: str | None = Query(default=None),
        sort_by: str = Query(default="newest"),
    ):
        from .artifacts.memory_store import PersonalMemoryStore

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                items = mstore.list_memories(
                    scope=scope or None,
                    category=category or None,
                    query=q or None,
                    sort_by=sort_by,
                )
                observations = mstore.list_observations()
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                settings = kstore.get_public_brain_settings()
                rag_stats = kstore.get_rag_stats()
            return {
                "memories": [m.to_dict() for m in items],
                "observations": observations,
                "settings": settings,
                "rag_stats": rag_stats,
            }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/api/brain/memories", dependencies=[Depends(verify_api_key)])
    async def create_brain_memory(request: Request):
        from .artifacts.memory_store import PersonalMemoryStore

        body = await _read_json_object(request)
        content = str(body.get("content") or "").strip()
        category = str(body.get("category") or "episodic")
        scope = str(body.get("scope") or "global")
        pinned = bool(body.get("pinned", False))
        ttl_days = body.get("ttl_days")
        override_conflicts = bool(body.get("override_conflicts", category == "correction"))

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                try:
                    mem, status = mstore.add_memory(
                        content,
                        category=category,
                        scope=scope,
                        pinned=pinned,
                        ttl_days=int(ttl_days) if ttl_days is not None else None,
                        override_conflicts=override_conflicts,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
            return {"memory": mem.to_dict() if mem else None, "status": status}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.patch("/api/brain/memories/{memory_id}", dependencies=[Depends(verify_api_key)])
    async def update_brain_memory(memory_id: str, request: Request):
        from .artifacts.memory_store import PersonalMemoryStore

        body = await _read_json_object(request)
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                try:
                    mem = mstore.update_memory(
                        memory_id,
                        content=body.get("content") if "content" in body else None,
                        category=body.get("category") if "category" in body else None,
                        scope=body.get("scope") if "scope" in body else None,
                        pinned=body.get("pinned") if "pinned" in body else None,
                    )
                except KeyError as exc:
                    raise HTTPException(status_code=404, detail="Memory not found") from exc
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
            return {"memory": mem.to_dict()}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.delete("/api/brain/memories/{memory_id}", dependencies=[Depends(verify_api_key)])
    async def delete_brain_memory(memory_id: str):
        from .artifacts.memory_store import PersonalMemoryStore

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                if not mstore.delete_memory(memory_id):
                    raise HTTPException(status_code=404, detail="Memory not found")
            return {"success": True, "memory_id": memory_id}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/api/brain/memories/tidy", dependencies=[Depends(verify_api_key)])
    async def tidy_brain_memories():
        from .artifacts.memory_store import PersonalMemoryStore

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                return mstore.tidy_memories()
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/api/brain/blacklist", dependencies=[Depends(verify_api_key)])
    async def blacklist_brain_pattern(request: Request):
        from .artifacts.memory_store import PersonalMemoryStore

        body = await _read_json_object(request)
        pattern = str(body.get("pattern") or "").strip()
        if not pattern:
            raise HTTPException(status_code=422, detail="pattern is required")
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                mstore.add_blacklist_pattern(pattern)
            return {"success": True, "pattern": pattern}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.patch("/api/brain/settings", dependencies=[Depends(verify_api_key)])
    async def update_brain_settings_route(request: Request):
        body = await _read_json_object(request)
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                try:
                    kstore.update_brain_settings(body)
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                return {
                    "settings": kstore.get_public_brain_settings(),
                    "rag_stats": kstore.get_rag_stats(),
                }
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/api/brain/reindex", dependencies=[Depends(verify_api_key)])
    async def reindex_brain_rag():
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                res = kstore.reindex_all_documents()
                return {**res, "rag_stats": kstore.get_rag_stats()}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.get("/api/brain/export", dependencies=[Depends(verify_api_key)])
    async def export_brain_backup():
        from .artifacts.memory_store import PersonalMemoryStore

        workspace_manager, artifact_manager = _artifact_managers()
        try:
            with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                mem_export = mstore.export_memories_json()
            with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                skills_md = kstore.export_skills_markdown()
            return {**mem_export, "skills_markdown": skills_md}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    @router.post("/api/brain/import", dependencies=[Depends(verify_api_key)])
    async def import_brain_backup(request: Request):
        from .artifacts.memory_store import PersonalMemoryStore

        body = await _read_json_object(request)
        workspace_manager, artifact_manager = _artifact_managers()
        try:
            mem_res = {"created": 0, "updated": 0, "skipped": 0}
            skill_res = {"created": 0, "merged": 0, "duplicate_skipped": 0}
            if isinstance(body.get("memories"), list):
                with PersonalMemoryStore(workspace_manager.root_dir) as mstore:
                    mem_res = mstore.import_memories_json(body)
            if isinstance(body.get("skills_markdown"), str) and body["skills_markdown"].strip():
                with AssistantKnowledgeStore(workspace_manager.root_dir) as kstore:
                    skill_res = kstore.import_skills_markdown(body["skills_markdown"])
                await _refresh_skills()
            return {"memories": mem_res, "skills": skill_res}
        finally:
            artifact_manager.close()
            workspace_manager.close()

    return router


def init_webtool_routes(default_context_cache: ServiceContext) -> APIRouter:
    """
    Create and return API routes for handling web tool interactions.

    Args:
        default_context_cache: Default service context cache for new sessions.

    Returns:
        APIRouter: Configured router with WebSocket endpoint.
    """

    router = APIRouter()
    tts_connections = 0

    # Pass default_context_cache to dependencies
    async def verify_api_key(
        auth: HTTPAuthorizationCredentials = Depends(security),
        query_api_key: str | None = Query(default=None, alias="api_key"),
    ):
        expected = _normalize_api_key(default_context_cache.system_config.api_key)
        if not expected:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Server API key is not configured")
        provided = _normalize_api_key(auth.credentials if auth else query_api_key)
        if not provided or not secrets.compare_digest(provided, expected):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or Missing API Key", headers={"WWW-Authenticate": "Bearer"})
        return provided

    @router.get("/web-tool")
    async def web_tool_redirect():
        """Redirect /web-tool to /web_tool/index.html"""
        return Response(status_code=302, headers={"Location": "/web-tool/index.html"})

    @router.get("/web_tool")
    async def web_tool_redirect_alt():
        """Redirect /web_tool to /web_tool/index.html"""
        return Response(status_code=302, headers={"Location": "/web-tool/index.html"})

    @router.get("/live2d-models/info", dependencies=[Depends(verify_api_key)])
    async def get_live2d_folder_info():
        """Get information about available Live2D and multi-format VTuber models"""
        from .avatar_manager import load_model_dict, detect_model_format_from_entry, _find_preview_image

        live2d_dir = "live2d-models"
        valid_characters = []
        seen_names = set()

        try:
            for item in load_model_dict():
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "")
                url = str(item.get("url") or "")
                if not name or not url:
                    continue
                avatar_file = item.get("avatar")
                if not avatar_file:
                    candidate_dir = Path(live2d_dir) / name
                    if candidate_dir.is_dir():
                        avatar_file = _find_preview_image(candidate_dir, name)
                valid_characters.append(
                    {
                        "name": name,
                        "avatar": avatar_file,
                        "model_path": url.lstrip("/"),
                        "url": url,
                        "format": detect_model_format_from_entry(item),
                    }
                )
                seen_names.add(name)
        except Exception as e:
            logger.warning(f"Failed to read model_dict.json in /live2d-models/info: {e}")

        if os.path.exists(live2d_dir):
            supported_extensions = [".png", ".jpg", ".jpeg", ".webp"]
            for entry in os.scandir(live2d_dir):
                if entry.is_dir() and entry.name not in seen_names:
                    folder_name = entry.name.replace("\\", "/")
                    model3_file = os.path.join(
                        live2d_dir, folder_name, f"{folder_name}.model3.json"
                    ).replace("\\", "/")

                    if os.path.isfile(model3_file):
                        avatar_file = None
                        for ext in supported_extensions:
                            avatar_path = os.path.join(
                                live2d_dir, folder_name, f"{folder_name}{ext}"
                            )
                            if os.path.isfile(avatar_path):
                                avatar_file = avatar_path.replace("\\", "/")
                                break

                        valid_characters.append(
                            {
                                "name": folder_name,
                                "avatar": avatar_file,
                                "model_path": model3_file,
                                "url": "/" + model3_file.lstrip("/"),
                                "format": "cubism3",
                            }
                        )
        return JSONResponse(
            {
                "type": "live2d-models/info",
                "count": len(valid_characters),
                "characters": valid_characters,
            }
        )

    @router.post("/asr", dependencies=[Depends(verify_api_key)])
    async def transcribe_audio(file: UploadFile = File(...)):
        """
        Endpoint for transcribing audio using the ASR engine
        """
        logger.info(f"Received audio file for transcription: {file.filename}")

        # Limit file size to 10MB to prevent OOM
        MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
        
        try:
            contents = await file.read(MAX_FILE_SIZE + 1)
            
            if len(contents) > MAX_FILE_SIZE:
                logger.error(f"File too large: {len(contents)} bytes")
                return Response(
                    content=json.dumps({"error": "File too large. Maximum size is 10MB."}),
                    status_code=413,
                    media_type="application/json",
                )

            # Validate minimum file size
            if len(contents) < 44:  # Minimum WAV header size
                raise ValueError("Invalid WAV file: File too small")

            # Parse WAV chunks safely using the standard wave module, falling back
            # to a 44-byte header offset if the container uses non-standard tags
            # while still carrying raw 16-bit PCM frames.
            try:
                with wave.open(io.BytesIO(contents), "rb") as wf:
                    if wf.getsampwidth() != 2:
                        raise ValueError(
                            f"Audio format error: Unsupported sample width ({wf.getsampwidth()} bytes). Please ensure the file is 16-bit PCM WAV format."
                        )
                    audio_data = wf.readframes(wf.getnframes())
            except wave.Error:
                wav_header_size = 44  # Standard WAV header size fallback
                audio_data = contents[wav_header_size:]

            # Validate audio data size
            if len(audio_data) % 2 != 0:
                raise ValueError("Invalid audio data: Buffer size must be even")

            # Convert to 16-bit PCM samples to float32
            try:
                audio_array = (
                    np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
                    / 32768.0
                )
            except ValueError as e:
                raise ValueError(
                    f"Audio format error: {str(e)}. Please ensure the file is 16-bit PCM WAV format."
                )

            # Validate audio data
            if len(audio_array) == 0:
                raise ValueError("Empty audio data")

            text = await default_context_cache.asr_engine.async_transcribe_np(
                audio_array
            )
            logger.info(f"Transcription result: {text}")
            return {"text": text}

        except ValueError as e:
            logger.error(f"Audio format error: {e}")
            return Response(
                content=json.dumps({"error": str(e)}),
                status_code=400,
                media_type="application/json",
            )
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            return Response(
                content=json.dumps(
                    {"error": "Internal server error during transcription"}
                ),
                status_code=500,
                media_type="application/json",
            )

    @router.websocket("/tts-ws")
    async def tts_endpoint(websocket: WebSocket):
        """WebSocket endpoint for TTS generation"""
        nonlocal tts_connections
        await websocket.accept()

        # Handle authentication (fail closed; an empty API key never disables auth)
        expected_api_key = _normalize_api_key(default_context_cache.system_config.api_key)
        if not expected_api_key:
            logger.error("TTS WebSocket connection rejected: server API key is not configured")
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        try:
            # Prefer the API key supplied in the WebSocket URL.
            query_api_key = websocket.query_params.get("api_key")
            if query_api_key:
                supplied_api_key = _normalize_api_key(query_api_key)
            else:
                auth_msg = await asyncio.wait_for(websocket.receive_json(), timeout=5.0)
                supplied_api_key = _normalize_api_key(auth_msg.get("api_key")) if auth_msg.get("type") == "auth" else None

            if not supplied_api_key or not secrets.compare_digest(supplied_api_key, expected_api_key):
                logger.warning("TTS WebSocket authentication failed")
                await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                return
            logger.info("TTS WebSocket authenticated successfully")
        except asyncio.TimeoutError:
            logger.warning("TTS WebSocket authentication timed out")
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return
        except Exception as e:
            logger.error(f"Error during TTS WebSocket authentication: {e}")
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        if tts_connections >= MAX_TTS_CONNECTIONS:
            await websocket.close(code=1013)
            return

        tts_connections += 1
        logger.info("TTS WebSocket connection established")
        request_times = []

        try:
            while True:
                raw_message = await websocket.receive()
                if raw_message.get("type") == "websocket.disconnect":
                    raise WebSocketDisconnect(code=raw_message.get("code", 1000))

                raw_text = raw_message.get("text")
                if raw_text is None:
                    await websocket.close(code=1003)
                    raise WebSocketDisconnect(code=1003)

                if len(raw_text.encode("utf-8")) > MAX_TTS_WS_MESSAGE_BYTES:
                    await websocket.send_json({"status": "error", "message": "TTS request too large"})
                    await websocket.close(code=1009)
                    raise WebSocketDisconnect(code=1009)

                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    await websocket.send_json({"status": "error", "message": "Invalid JSON"})
                    continue

                text = data.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue

                if len(text) > MAX_TTS_TEXT_LENGTH:
                    await websocket.send_json({"status": "error", "message": "TTS text too large"})
                    continue

                now = datetime.now().timestamp()
                request_times = [t for t in request_times if now - t < 60]
                if len(request_times) >= MAX_TTS_REQUESTS_PER_MINUTE:
                    await websocket.send_json({"status": "error", "message": "TTS rate limit exceeded"})
                    await websocket.close(code=1013)
                    raise WebSocketDisconnect(code=1013)
                request_times.append(now)

                logger.info(f"Received text for TTS ({len(text)} chars)")

                # Split text into sentences
                sentences = [s.strip() for s in text.split(".") if s.strip()]
                if len(sentences) > MAX_TTS_SENTENCES:
                    await websocket.send_json({"status": "error", "message": "Too many TTS sentences"})
                    continue

                try:
                    # Generate and send audio for each sentence
                    for sentence in sentences:
                        sentence = sentence + "."  # Add back the period
                        file_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid4())[:8]}"
                        audio_path = (
                            await default_context_cache.tts_engine.async_generate_audio(
                                text=sentence, file_name_no_ext=file_name
                            )
                        )
                        logger.info(
                            f"Generated audio for sentence: {sentence} at: {audio_path}"
                        )

                        await websocket.send_json(
                            {
                                "status": "partial",
                                "audioPath": audio_path,
                                "text": sentence,
                            }
                        )

                    # Send completion signal
                    await websocket.send_json({"status": "complete"})

                except Exception as e:
                    logger.error(f"Error generating TTS: {e}")
                    await websocket.send_json({"status": "error", "message": str(e)})

        except WebSocketDisconnect:
            logger.info("TTS WebSocket client disconnected")
        except Exception as e:
            logger.error(f"Error in TTS WebSocket connection: {e}")
            await websocket.close()
        finally:
            tts_connections = max(0, tts_connections - 1)

    @router.post("/api/tts/reaction")
    async def synthesize_reaction_tts(
        request: Request,
        auth: HTTPAuthorizationCredentials = Depends(security),
    ):
        """Synthesize (and disk-cache) a short desktop companion voice reaction via the active TTS engine."""
        expected_api_key = _normalize_api_key(default_context_cache.system_config.api_key)
        if expected_api_key:
            provided = _normalize_api_key(auth.credentials if auth else None)
            if not auth or not secrets.compare_digest(provided, expected_api_key):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or Missing API Key",
                    headers={"WWW-Authenticate": "Bearer"},
                )

        if not default_context_cache.tts_engine:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="TTS engine is not initialized",
            )

        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

        text = str((body or {}).get("text", "")).strip()
        if not text:
            raise HTTPException(status_code=400, detail="Missing 'text'")
        if len(text) > 180:
            text = text[:180]

        import hashlib
        import shutil
        from fastapi.responses import FileResponse

        translator = getattr(default_context_cache, "translate_engine", None)
        trans_cfg = getattr(
            getattr(default_context_cache.character_config, "tts_preprocessor_config", None),
            "translator_config",
            None,
        )
        translate_enabled = bool(translator and getattr(trans_cfg, "translate_audio", False))
        tts_model_tag = str(
            getattr(default_context_cache.character_config.tts_config, "tts_model", "default")
        )
        tts_lang = str(
            getattr(default_context_cache.tts_engine, "language", "")
            or getattr(
                getattr(default_context_cache.character_config.tts_config, "hana_tts", None),
                "language",
                "",
            )
            or ""
        )
        target_lang_tag = str(getattr(translator, "target_lang", "") or tts_lang)

        # Check disk cache BEFORE calling translator/TTS so replays take <5ms!
        cache_key = hashlib.sha256(
            f"{tts_model_tag}::{target_lang_tag}::{int(translate_enabled)}::{text}".encode("utf-8")
        ).hexdigest()[:20]
        cache_dir = os.path.join("cache", "reactions")
        os.makedirs(cache_dir, exist_ok=True)

        for ext, mime in ((".wav", "audio/wav"), (".mp3", "audio/mpeg"), (".ogg", "audio/ogg")):
            cached = os.path.join(cache_dir, f"{cache_key}{ext}")
            if os.path.isfile(cached) and os.path.getsize(cached) > 128:
                return FileResponse(cached, media_type=mime)

        # Expressive native Japanese anime lines for built-in desktop companion reactions
        # (checked BEFORE LibreTranslate so formal MT never turns casual slang like "Poke, poke!" into "お問い合わせ")
        jp_map = {
            "Hehe, hey! That tickles!": "えへへっ、くすぐったいよ〜！",
            "Eek! You surprised me!": "ひゃっ！びっくりしたぁ…！",
            "Poke, poke! Do you need something?": "もうっ、つんつんしないでよ〜！なあに？",
            "I'm right here, you know!": "えへへ、ちゃんとここにいるよ〜？",
            "Hey! That really tickles me!": "ちょっとぉ！ほんとにくすぐったいよ〜！",
            "Hey! Please stop touching me like that!": "もうっ！あんまり触らないでよ〜！",
            "Stop poking me, that tickles way too much!": "やめてってばぁ！くすぐったすぎるよ〜！",
            "Okay, okay! You got my attention, please stop poking me!": "わかったわかった！ちゃんと聞いてるから、もうつつかないでよ〜！",
            "Whoa! Hey, put me down!": "わわわっ！ちょ、降ろしてよ〜！",
            "Eek! Why are you picking me up?!": "きゃあっ！なんで急に持ち上げるのぉ！？",
            "Careful! I'm dangling up here!": "うわぁっ、ぶらぶらして落ちちゃうよ〜！",
            "Where are you taking me?!": "えっ、ちょっとどこに連れていくのぉ！？",
            "Whoa, oof! That was a bumpy landing!": "うわっ、おっとっと…！びっくりしたぁ。",
            "Kyaa! Don't just drop me like that!": "きゃあっ！急に離さないでよ〜！",
            "Phew, safe landing!": "ふぅ〜…びっくりしたけど、無事着地できたよ！",
            "Hey! Be gentler when you put me down!": "もうっ、もっと優しく降ろしてよ〜！",
        }

        wants_jp = any(
            tok in f"{target_lang_tag} {tts_lang}".lower()
            for tok in ("日本", "ja", "jp", "japanese")
        )
        spoken_text = text
        if wants_jp and text in jp_map:
            spoken_text = jp_map[text]
            logger.info(f"Reaction TTS native JP: '{text}' -> '{spoken_text}'")
        elif translate_enabled:
            try:
                translated = await asyncio.to_thread(translator.translate, text)
                cleaned = str(translated or "").strip()
                if cleaned and cleaned.lower() != text.strip().lower():
                    spoken_text = cleaned
                    logger.info(f"Reaction TTS translated: '{text}' -> '{spoken_text}'")
            except Exception as te:
                logger.warning(f"Reaction translate_engine failed ({te}); using original text.")

        try:
            tmp_name = f"react_{cache_key}_{str(uuid4())[:6]}"
            audio_path = await default_context_cache.tts_engine.async_generate_audio(
                text=spoken_text, file_name_no_ext=tmp_name
            )
            if not audio_path or not os.path.isfile(audio_path):
                raise RuntimeError("TTS engine did not produce an audio file")

            _, ext = os.path.splitext(audio_path)
            ext = ext.lower() if ext else ".wav"
            cached_dst = os.path.join(cache_dir, f"{cache_key}{ext}")
            shutil.copyfile(audio_path, cached_dst)
            try:
                os.remove(audio_path)
            except OSError:
                pass

            mime = "audio/mpeg" if ext == ".mp3" else ("audio/ogg" if ext == ".ogg" else "audio/wav")
            return FileResponse(cached_dst, media_type=mime)
        except Exception as e:
            logger.warning(f"Desktop reaction TTS failed: {e}")
            raise HTTPException(status_code=500, detail=f"TTS generation failed: {e}")

    return router
