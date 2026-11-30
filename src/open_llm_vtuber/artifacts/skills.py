"""Compressed Document/OCR Search Index & Assistant Skills / Knowledge Store.

Stores:
1. ``document_index``: zlib-compressed extracted text and OCR bounding boxes for
   uploaded workspace documents and manga/manhwa images (saves disk space and
   enables instant full-text search & AI lookup without re-running OCR).
2. ``assistant_skills``: user-pinned knowledge documents / rules that are
   injected into BasicMemoryAgent's system prompt within a safe character budget.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence
from uuid import uuid4

from ..agent.document_ocr import OCRBox

DEFAULT_SKILLS_BUDGET_CHARS = 8000
MAX_SINGLE_SKILL_CHARS = 6000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class AssistantSkill:
    skill_id: str
    title: str
    content: str
    source_artifact_id: Optional[str] = None
    enabled: bool = True
    char_count: int = 0
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "title": self.title,
            "content": self.content,
            "source_artifact_id": self.source_artifact_id,
            "enabled": self.enabled,
            "char_count": self.char_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class AssistantKnowledgeStore:
    """SQLite store for compressed OCR/document text indexes and active assistant skills."""

    def __init__(self, root_dir: str | Path = "generated_files") -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / ".assistant_knowledge.sqlite3"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_index (
                artifact_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                kind TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 1,
                ocr_used INTEGER NOT NULL DEFAULT 0,
                char_count INTEGER NOT NULL DEFAULT 0,
                image_width INTEGER NOT NULL DEFAULT 0,
                image_height INTEGER NOT NULL DEFAULT 0,
                is_long_strip INTEGER NOT NULL DEFAULT 0,
                text_zlib BLOB NOT NULL,
                boxes_zlib BLOB,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_doc_index_workspace "
            "ON document_index(workspace_id)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS assistant_skills (
                skill_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source_artifact_id TEXT,
                enabled INTEGER NOT NULL DEFAULT 1,
                char_count INTEGER NOT NULL DEFAULT 0,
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

    def __enter__(self) -> "AssistantKnowledgeStore":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Compressed Document / OCR Index
    # ------------------------------------------------------------------
    def upsert_document_index(
        self,
        *,
        artifact_id: str,
        workspace_id: str,
        filename: str,
        kind: str,
        text: str,
        page_count: int = 1,
        ocr_used: bool = False,
        boxes: Optional[Sequence[OCRBox]] = None,
        image_width: int = 0,
        image_height: int = 0,
        is_long_strip: bool = False,
    ) -> None:
        clean_text = text or ""
        text_blob = zlib.compress(clean_text.encode("utf-8"), level=6)
        boxes_blob: Optional[bytes] = None
        if boxes:
            serialized = json.dumps(
                [
                    {
                        "bbox": list(b.bbox),
                        "text": b.text,
                        "confidence": b.confidence,
                    }
                    for b in boxes
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            boxes_blob = zlib.compress(serialized.encode("utf-8"), level=6)

        now = _utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO document_index (
                    artifact_id, workspace_id, filename, kind, page_count,
                    ocr_used, char_count, image_width, image_height,
                    is_long_strip, text_zlib, boxes_zlib, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artifact_id) DO UPDATE SET
                    workspace_id = excluded.workspace_id,
                    filename = excluded.filename,
                    kind = excluded.kind,
                    page_count = excluded.page_count,
                    ocr_used = excluded.ocr_used,
                    char_count = excluded.char_count,
                    image_width = excluded.image_width,
                    image_height = excluded.image_height,
                    is_long_strip = excluded.is_long_strip,
                    text_zlib = excluded.text_zlib,
                    boxes_zlib = excluded.boxes_zlib,
                    updated_at = excluded.updated_at
                """,
                (
                    artifact_id,
                    workspace_id,
                    filename,
                    kind,
                    int(page_count),
                    int(bool(ocr_used)),
                    len(clean_text),
                    int(image_width),
                    int(image_height),
                    int(bool(is_long_strip)),
                    text_blob,
                    boxes_blob,
                    now,
                ),
            )

    def get_document_record(self, artifact_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM document_index WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            return None
        return self._decode_doc_row(row, include_boxes=True)

    def get_document_by_name(self, filename: str) -> Optional[dict[str, Any]]:
        clean = Path(str(filename or "")).name.lower()
        if not clean:
            return None
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM document_index ORDER BY updated_at DESC"
            ).fetchall()
        for row in rows:
            if str(row["filename"]).lower() == clean:
                return self._decode_doc_row(row, include_boxes=False)
        for row in rows:
            if clean in str(row["filename"]).lower():
                return self._decode_doc_row(row, include_boxes=False)
        return None

    def list_indexed_documents(
        self, workspace_id: Optional[str] = None
    ) -> List[dict[str, Any]]:
        with self._lock:
            if workspace_id:
                rows = self._conn.execute(
                    "SELECT artifact_id, workspace_id, filename, kind, page_count, "
                    "ocr_used, char_count, image_width, image_height, is_long_strip, updated_at "
                    "FROM document_index WHERE workspace_id = ? ORDER BY updated_at DESC",
                    (workspace_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT artifact_id, workspace_id, filename, kind, page_count, "
                    "ocr_used, char_count, image_width, image_height, is_long_strip, updated_at "
                    "FROM document_index ORDER BY updated_at DESC"
                ).fetchall()
        return [
            {
                "artifact_id": str(r["artifact_id"]),
                "workspace_id": str(r["workspace_id"]),
                "filename": str(r["filename"]),
                "kind": str(r["kind"]),
                "page_count": int(r["page_count"]),
                "ocr_used": bool(r["ocr_used"]),
                "char_count": int(r["char_count"]),
                "image_width": int(r["image_width"]),
                "image_height": int(r["image_height"]),
                "is_long_strip": bool(r["is_long_strip"]),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    def search_documents(
        self, query: str, *, workspace_id: Optional[str] = None, limit: int = 20
    ) -> List[dict[str, Any]]:
        q = (query or "").strip().lower()
        if not q:
            return []
        with self._lock:
            if workspace_id:
                rows = self._conn.execute(
                    "SELECT * FROM document_index WHERE workspace_id = ? ORDER BY updated_at DESC",
                    (workspace_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM document_index ORDER BY updated_at DESC"
                ).fetchall()

        hits: List[dict[str, Any]] = []
        for row in rows:
            decoded = self._decode_doc_row(row, include_boxes=False)
            fname = decoded["filename"].lower()
            text = decoded["text"]
            lower_text = text.lower()
            pos = lower_text.find(q)
            if q in fname or pos != -1:
                if pos != -1:
                    start = max(0, pos - 90)
                    end = min(len(text), pos + len(q) + 150)
                    snippet = text[start:end].replace("\n", " ").strip()
                else:
                    snippet = text[:200].replace("\n", " ").strip()
                hits.append(
                    {
                        "artifact_id": decoded["artifact_id"],
                        "workspace_id": decoded["workspace_id"],
                        "filename": decoded["filename"],
                        "kind": decoded["kind"],
                        "page_count": decoded["page_count"],
                        "ocr_used": decoded["ocr_used"],
                        "char_count": decoded["char_count"],
                        "snippet": snippet,
                        "updated_at": decoded["updated_at"],
                    }
                )
                if len(hits) >= limit:
                    break
        return hits

    def delete_document_index(self, artifact_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM document_index WHERE artifact_id = ?", (artifact_id,)
            )

    def delete_workspace_index(self, workspace_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM document_index WHERE workspace_id = ?", (workspace_id,)
            )

    @staticmethod
    def _decode_doc_row(row: sqlite3.Row, *, include_boxes: bool) -> dict[str, Any]:
        raw_text = ""
        if row["text_zlib"]:
            try:
                raw_text = zlib.decompress(row["text_zlib"]).decode("utf-8", errors="replace")
            except Exception:
                raw_text = ""
        boxes: List[OCRBox] = []
        if include_boxes and row["boxes_zlib"]:
            try:
                raw_boxes = json.loads(zlib.decompress(row["boxes_zlib"]).decode("utf-8"))
                for item in raw_boxes:
                    bb = item.get("bbox")
                    if isinstance(bb, list) and len(bb) == 4:
                        boxes.append(
                            OCRBox(
                                bbox=(int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])),
                                text=str(item.get("text") or ""),
                                confidence=float(item.get("confidence", 1.0)),
                            )
                        )
            except Exception:
                boxes = []
        return {
            "artifact_id": str(row["artifact_id"]),
            "workspace_id": str(row["workspace_id"]),
            "filename": str(row["filename"]),
            "kind": str(row["kind"]),
            "page_count": int(row["page_count"]),
            "ocr_used": bool(row["ocr_used"]),
            "char_count": int(row["char_count"]),
            "image_width": int(row["image_width"]),
            "image_height": int(row["image_height"]),
            "is_long_strip": bool(row["is_long_strip"]),
            "text": raw_text,
            "boxes": boxes,
            "updated_at": str(row["updated_at"]),
        }

    # ------------------------------------------------------------------
    # Assistant Skills / Knowledge CRUD
    # ------------------------------------------------------------------
    def list_skills(self) -> List[AssistantSkill]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM assistant_skills ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_skill(r) for r in rows]

    def get_skill(self, skill_id: str) -> Optional[AssistantSkill]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM assistant_skills WHERE skill_id = ?", (skill_id,)
            ).fetchone()
        return self._row_to_skill(row) if row else None

    def create_skill(
        self,
        *,
        title: str,
        content: str,
        source_artifact_id: Optional[str] = None,
        enabled: bool = True,
    ) -> AssistantSkill:
        clean_title = (title or "").strip()[:120]
        clean_content = (content or "").strip()[:MAX_SINGLE_SKILL_CHARS]
        if not clean_title:
            raise ValueError("Skill title cannot be empty")
        if not clean_content:
            raise ValueError("Skill content cannot be empty")
        now = _utc_now_iso()
        skill = AssistantSkill(
            skill_id=uuid4().hex,
            title=clean_title,
            content=clean_content,
            source_artifact_id=source_artifact_id,
            enabled=bool(enabled),
            char_count=len(clean_content),
            created_at=now,
            updated_at=now,
        )
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO assistant_skills (
                    skill_id, title, content, source_artifact_id,
                    enabled, char_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    skill.skill_id,
                    skill.title,
                    skill.content,
                    skill.source_artifact_id,
                    int(skill.enabled),
                    skill.char_count,
                    skill.created_at,
                    skill.updated_at,
                ),
            )
        return skill

    def update_skill(
        self,
        skill_id: str,
        *,
        title: Optional[str] = None,
        content: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> AssistantSkill:
        existing = self.get_skill(skill_id)
        if existing is None:
            raise KeyError(f"Skill '{skill_id}' not found")
        next_title = existing.title if title is None else title.strip()[:120]
        next_content = (
            existing.content if content is None else content.strip()[:MAX_SINGLE_SKILL_CHARS]
        )
        next_enabled = existing.enabled if enabled is None else bool(enabled)
        if not next_title or not next_content:
            raise ValueError("Skill title and content cannot be empty")
        now = _utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE assistant_skills
                SET title = ?, content = ?, enabled = ?, char_count = ?, updated_at = ?
                WHERE skill_id = ?
                """,
                (
                    next_title,
                    next_content,
                    int(next_enabled),
                    len(next_content),
                    now,
                    skill_id,
                ),
            )
        return AssistantSkill(
            skill_id=skill_id,
            title=next_title,
            content=next_content,
            source_artifact_id=existing.source_artifact_id,
            enabled=next_enabled,
            char_count=len(next_content),
            created_at=existing.created_at,
            updated_at=now,
        )

    def delete_skill(self, skill_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM assistant_skills WHERE skill_id = ?", (skill_id,)
            )
        return cur.rowcount > 0

    def build_active_skills_prompt(
        self, *, max_chars: int = DEFAULT_SKILLS_BUDGET_CHARS
    ) -> tuple[str, int, int]:
        """Build a bounded system-prompt block from all enabled Assistant Skills."""
        skills = [s for s in self.list_skills() if s.enabled]
        if not skills:
            return "", 0, max_chars
        blocks: list[str] = []
        used = 0
        for skill in skills:
            remaining = max_chars - used
            if remaining <= 40:
                break
            chunk = skill.content[:remaining]
            blocks.append(f"### Skill: {skill.title}\n{chunk}")
            used += len(chunk)
        if not blocks:
            return "", 0, max_chars
        prompt = (
            "\n\n[Active Assistant Skills & Knowledge — user-pinned guidelines and reference docs]\n"
            + "\n\n".join(blocks)
            + "\n"
        )
        return prompt, used, max_chars

    @staticmethod
    def _row_to_skill(row: sqlite3.Row) -> AssistantSkill:
        return AssistantSkill(
            skill_id=str(row["skill_id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            source_artifact_id=row["source_artifact_id"],
            enabled=bool(row["enabled"]),
            char_count=int(row["char_count"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

