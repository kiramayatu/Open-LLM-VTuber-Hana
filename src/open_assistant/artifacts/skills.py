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
import re
import sqlite3
import threading
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence
from uuid import uuid4

from ..agent.document_ocr import OCRBox
from ..config_manager.llm_provider_secrets import (
    decrypt_text,
    encrypt_text,
    load_encryption_key,
)
from .embeddings import (
    EmbeddingProvider,
    chunk_document_text,
    cosine_similarity,
    embed_offline_lexical,
    pack_vector,
    unpack_vector,
    validate_embedding_base_url,
)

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
    summary: str = ""
    trigger_mode: str = "always_on"  # always_on | auto_trigger | pending_review
    scope: str = "global"  # global | workspace:<id>
    triggers: tuple[str, ...] = ()
    usage_count: int = 0
    last_used_at: str = ""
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
            "summary": self.summary,
            "trigger_mode": self.trigger_mode,
            "scope": self.scope,
            "triggers": list(self.triggers),
            "usage_count": self.usage_count,
            "last_used_at": self.last_used_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class AssistantKnowledgeStore:
    """SQLite store for compressed OCR/document text indexes and active assistant skills."""

    def __init__(self, root_dir: str | Path = "generated_files") -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / ".assistant_knowledge.sqlite3"
        self._enc_key = load_encryption_key(self.db_path)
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
                summary TEXT NOT NULL DEFAULT '',
                trigger_mode TEXT NOT NULL DEFAULT 'always_on',
                scope TEXT NOT NULL DEFAULT 'global',
                triggers_json TEXT NOT NULL DEFAULT '[]',
                content_hash TEXT NOT NULL DEFAULT '',
                usage_count INTEGER NOT NULL DEFAULT 0,
                last_used_at TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._ensure_skill_columns()
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                chunk_id TEXT PRIMARY KEY,
                artifact_id TEXT NOT NULL,
                workspace_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_label TEXT NOT NULL DEFAULT '',
                section_heading TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                embedding BLOB,
                embedding_dim INTEGER NOT NULL DEFAULT 0,
                embedding_provider TEXT NOT NULL DEFAULT 'offline',
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_doc_chunks_artifact "
            "ON document_chunks(artifact_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_doc_chunks_workspace "
            "ON document_chunks(workspace_id)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS brain_settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._fts5_available = False
        try:
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    artifact_id UNINDEXED,
                    workspace_id UNINDEXED,
                    filename,
                    section_heading,
                    content
                )
                """
            )
            self._fts5_available = True
        except sqlite3.OperationalError:
            self._fts5_available = False
        self._conn.commit()
        self._harden_permissions()

    def _ensure_skill_columns(self) -> None:
        existing = {
            str(r[1])
            for r in self._conn.execute("PRAGMA table_info(assistant_skills)").fetchall()
        }
        migrations = {
            "summary": "TEXT NOT NULL DEFAULT ''",
            "trigger_mode": "TEXT NOT NULL DEFAULT 'always_on'",
            "scope": "TEXT NOT NULL DEFAULT 'global'",
            "triggers_json": "TEXT NOT NULL DEFAULT '[]'",
            "content_hash": "TEXT NOT NULL DEFAULT ''",
            "usage_count": "INTEGER NOT NULL DEFAULT 0",
            "last_used_at": "TEXT NOT NULL DEFAULT ''",
        }
        for col, ddl in migrations.items():
            if col not in existing:
                self._conn.execute(f"ALTER TABLE assistant_skills ADD COLUMN {col} {ddl}")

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
        self._index_document_chunks(
            artifact_id=artifact_id,
            workspace_id=workspace_id,
            filename=filename,
            text=clean_text,
        )

    def get_brain_settings(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "embedding_provider": "offline",
            "embedding_model": "nomic-embed-text",
            "embedding_base_url": "http://127.0.0.1:11434",
            "embedding_api_key": "",
            "memories_enabled": True,
            "learn_from_chat": True,
            "learn_from_docs": True,
            "learn_from_vision": True,
            "auto_approve_doc_skills": False,
            "recall_limit": 6,
            "dedup_threshold": 0.86,
            "proactive_cooldown_minutes": 180,
        }
        with self._lock:
            rows = self._conn.execute("SELECT key, value_json FROM brain_settings").fetchall()
        for r in rows:
            key = str(r["key"])
            try:
                val = json.loads(r["value_json"])
            except Exception:
                continue
            if key == "embedding_api_key_enc" and isinstance(val, str) and val:
                try:
                    defaults["embedding_api_key"] = decrypt_text(val, self._enc_key)
                except Exception:
                    defaults["embedding_api_key"] = ""
            elif key in defaults and key != "embedding_api_key":
                defaults[key] = val
        return defaults

    def get_public_brain_settings(self) -> dict[str, Any]:
        """Return brain settings safe for HTTP responses with secrets masked."""
        raw = self.get_brain_settings()
        has_key = bool(raw.get("embedding_api_key"))
        raw["embedding_api_key"] = "***" if has_key else ""
        raw["has_embedding_api_key"] = has_key
        return raw

    def update_brain_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        allowed_bools = {
            "memories_enabled",
            "learn_from_chat",
            "learn_from_docs",
            "learn_from_vision",
            "auto_approve_doc_skills",
        }
        now = _utc_now_iso()
        to_write: dict[str, Any] = {}

        for k, v in (updates or {}).items():
            if k == "embedding_provider":
                prov = str(v or "offline").strip().lower()
                if prov not in {"offline", "ollama", "openai"}:
                    raise ValueError(f"Unsupported embedding_provider '{prov}'")
                to_write[k] = prov
            elif k == "embedding_model":
                to_write[k] = str(v or "nomic-embed-text").strip()[:120]
            elif k == "embedding_base_url":
                to_write[k] = validate_embedding_base_url(str(v or ""))
            elif k == "embedding_api_key":
                raw_key = str(v or "").strip()
                if raw_key == "***":
                    continue
                to_write["embedding_api_key_enc"] = (
                    encrypt_text(raw_key, self._enc_key) if raw_key else ""
                )
            elif k in allowed_bools:
                to_write[k] = bool(v)
            elif k == "recall_limit":
                to_write[k] = max(1, min(20, int(v)))
            elif k == "dedup_threshold":
                to_write[k] = max(0.30, min(0.99, float(v)))
            elif k == "proactive_cooldown_minutes":
                to_write[k] = max(5, min(1440, int(v)))

        with self._lock, self._conn:
            # Remove any legacy plaintext key if present
            self._conn.execute("DELETE FROM brain_settings WHERE key = 'embedding_api_key'")
            for k, v in to_write.items():
                self._conn.execute(
                    """
                    INSERT INTO brain_settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (k, json.dumps(v), now),
                )
        return self.get_brain_settings()

    def _get_embedder(self) -> EmbeddingProvider:
        return EmbeddingProvider.from_settings(self.get_brain_settings())

    def _index_document_chunks(
        self,
        *,
        artifact_id: str,
        workspace_id: str,
        filename: str,
        text: str,
    ) -> int:
        chunks = chunk_document_text(text)
        embedder = self._get_embedder()
        now = _utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM document_chunks WHERE artifact_id = ?", (artifact_id,))
            if self._fts5_available:
                self._conn.execute("DELETE FROM document_chunks_fts WHERE artifact_id = ?", (artifact_id,))
            for ch in chunks:
                chunk_id = f"{artifact_id}:{ch.chunk_index}"
                vec, used_provider = embedder.embed_text(ch.content)
                blob = pack_vector(vec)
                self._conn.execute(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, artifact_id, workspace_id, filename, chunk_index,
                        page_label, section_heading, content, embedding,
                        embedding_dim, embedding_provider, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        artifact_id,
                        workspace_id,
                        filename,
                        ch.chunk_index,
                        ch.page_label,
                        ch.section_heading,
                        ch.content,
                        blob,
                        len(vec),
                        used_provider,
                        now,
                    ),
                )
                if self._fts5_available:
                    self._conn.execute(
                        """
                        INSERT INTO document_chunks_fts (
                            chunk_id, artifact_id, workspace_id, filename, section_heading, content
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            artifact_id,
                            workspace_id,
                            filename,
                            ch.section_heading,
                            ch.content,
                        ),
                    )
        return len(chunks)

    def reindex_all_documents(self) -> dict[str, int]:
        """Rebuild chunk & vector index for all documents in document_index."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM document_index").fetchall()
        docs = 0
        total_chunks = 0
        for row in rows:
            decoded = self._decode_doc_row(row, include_boxes=False)
            total_chunks += self._index_document_chunks(
                artifact_id=decoded["artifact_id"],
                workspace_id=decoded["workspace_id"],
                filename=decoded["filename"],
                text=decoded["text"],
            )
            docs += 1
        return {"documents_indexed": docs, "chunks_indexed": total_chunks}

    def get_rag_stats(self) -> dict[str, Any]:
        with self._lock:
            doc_cnt = int(self._conn.execute("SELECT COUNT(*) FROM document_index").fetchone()[0])
            chunk_cnt = int(self._conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0])
            providers = [
                str(r[0])
                for r in self._conn.execute(
                    "SELECT DISTINCT embedding_provider FROM document_chunks"
                ).fetchall()
            ]
        return {
            "documents_count": doc_cnt,
            "chunks_count": chunk_cnt,
            "fts5_enabled": self._fts5_available,
            "embedding_providers": providers,
        }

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

    @staticmethod
    def _build_fts_query(query: str) -> str:
        tokens = re.findall(r"[A-Za-z0-9_\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]{2,}", query or "")
        if not tokens:
            return ""
        return " OR ".join(f'"{t}"' for t in tokens[:10])

    def search_documents(
        self, query: str, *, workspace_id: Optional[str] = None, limit: int = 20
    ) -> List[dict[str, Any]]:
        raw_q = (query or "").strip()
        q = raw_q.lower()
        if not q:
            return []

        capped = max(1, min(int(limit or 20), 30))

        # 1. Check if chunks exist; lazily backfill if legacy docs exist without chunks
        with self._lock:
            chunk_total = int(self._conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0])
            doc_total = int(self._conn.execute("SELECT COUNT(*) FROM document_index").fetchone()[0])
        if doc_total > 0 and chunk_total == 0:
            self.reindex_all_documents()

        # 2. Hybrid Search over document_chunks (FTS5 BM25 + Vector Cosine + RRF)
        fts_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}
        chunk_rows_by_id: dict[str, sqlite3.Row] = {}

        if self._fts5_available:
            fts_q = self._build_fts_query(raw_q)
            if fts_q:
                try:
                    with self._lock:
                        if workspace_id:
                            fts_rows = self._conn.execute(
                                """
                                SELECT c.* FROM document_chunks_fts f
                                JOIN document_chunks c ON c.chunk_id = f.chunk_id
                                WHERE document_chunks_fts MATCH ? AND c.workspace_id = ?
                                ORDER BY bm25(document_chunks_fts)
                                LIMIT 40
                                """,
                                (fts_q, workspace_id),
                            ).fetchall()
                        else:
                            fts_rows = self._conn.execute(
                                """
                                SELECT c.* FROM document_chunks_fts f
                                JOIN document_chunks c ON c.chunk_id = f.chunk_id
                                WHERE document_chunks_fts MATCH ?
                                ORDER BY bm25(document_chunks_fts)
                                LIMIT 40
                                """,
                                (fts_q,),
                            ).fetchall()
                    for rank, r in enumerate(fts_rows, start=1):
                        cid = str(r["chunk_id"])
                        fts_ranks[cid] = rank
                        chunk_rows_by_id[cid] = r
                except sqlite3.OperationalError:
                    pass

        embedder = self._get_embedder()
        q_vec, q_provider = embedder.embed_text(raw_q)
        with self._lock:
            if workspace_id:
                all_chunks = self._conn.execute(
                    "SELECT * FROM document_chunks WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchall()
            else:
                all_chunks = self._conn.execute("SELECT * FROM document_chunks").fetchall()

        vec_scored: List[tuple[float, sqlite3.Row]] = []
        q_lex_vec: Optional[List[float]] = None
        for r in all_chunks:
            cid = str(r["chunk_id"])
            chunk_rows_by_id.setdefault(cid, r)
            blob = r["embedding"]
            c_vec = unpack_vector(blob) if blob else []
            if c_vec and len(c_vec) == len(q_vec):
                sim = cosine_similarity(q_vec, c_vec)
            else:
                if q_lex_vec is None:
                    q_lex_vec = embed_offline_lexical(raw_q)
                sim = cosine_similarity(q_lex_vec, embed_offline_lexical(str(r["content"] or "")))
            # Boost exact filename or substring matches gently
            fname = str(r["filename"]).lower()
            content_l = str(r["content"]).lower()
            if q in fname:
                sim += 0.35
            elif q in content_l:
                sim += 0.2
            if sim > 0.08 or q in fname or q in content_l:
                vec_scored.append((sim, r))

        vec_scored.sort(key=lambda item: item[0], reverse=True)
        for rank, (_, r) in enumerate(vec_scored[:40], start=1):
            vec_ranks[str(r["chunk_id"])] = rank

        # Fuse rankings via Reciprocal Rank Fusion (RRF, k=60)
        rrf_scores: dict[str, float] = {}
        all_candidate_ids = set(fts_ranks.keys()) | set(vec_ranks.keys())
        for cid in all_candidate_ids:
            score = 0.0
            if cid in fts_ranks:
                score += 1.0 / (60.0 + fts_ranks[cid])
            if cid in vec_ranks:
                score += 1.0 / (60.0 + vec_ranks[cid])
            rrf_scores[cid] = score

        ranked_cids = sorted(all_candidate_ids, key=lambda cid: rrf_scores[cid], reverse=True)

        # Deduplicate to best chunk(s) while preserving top diversity across documents
        hits: List[dict[str, Any]] = []
        seen_artifacts: dict[str, int] = {}
        with self._lock:
            meta_rows = self._conn.execute(
                "SELECT artifact_id, kind, page_count, ocr_used, char_count, updated_at FROM document_index"
            ).fetchall()
        meta_map = {str(m["artifact_id"]): m for m in meta_rows}

        for cid in ranked_cids:
            r = chunk_rows_by_id[cid]
            aid = str(r["artifact_id"])
            if seen_artifacts.get(aid, 0) >= 2:
                continue
            seen_artifacts[aid] = seen_artifacts.get(aid, 0) + 1
            content = str(r["content"] or "")
            pos = content.lower().find(q)
            if pos != -1:
                start = max(0, pos - 90)
                end = min(len(content), pos + len(q) + 180)
                snippet = content[start:end].replace("\n", " ").strip()
            else:
                snippet = content[:240].replace("\n", " ").strip()
            meta = meta_map.get(aid)
            hits.append(
                {
                    "artifact_id": aid,
                    "workspace_id": str(r["workspace_id"]),
                    "filename": str(r["filename"]),
                    "kind": str(meta["kind"]) if meta else "document",
                    "page_count": int(meta["page_count"]) if meta else 1,
                    "ocr_used": bool(meta["ocr_used"]) if meta else False,
                    "char_count": int(meta["char_count"]) if meta else len(content),
                    "page_label": str(r["page_label"] or ""),
                    "section_heading": str(r["section_heading"] or ""),
                    "snippet": snippet,
                    "score": round(rrf_scores[cid], 5),
                    "updated_at": str(r["updated_at"]),
                }
            )
            if len(hits) >= capped:
                break
        return hits

    def delete_document_index(self, artifact_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM document_index WHERE artifact_id = ?", (artifact_id,)
            )
            self._conn.execute(
                "DELETE FROM document_chunks WHERE artifact_id = ?", (artifact_id,)
            )
            if self._fts5_available:
                self._conn.execute(
                    "DELETE FROM document_chunks_fts WHERE artifact_id = ?", (artifact_id,)
                )

    def delete_workspace_index(self, workspace_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM document_index WHERE workspace_id = ?", (workspace_id,)
            )
            self._conn.execute(
                "DELETE FROM document_chunks WHERE workspace_id = ?", (workspace_id,)
            )
            if self._fts5_available:
                self._conn.execute(
                    "DELETE FROM document_chunks_fts WHERE workspace_id = ?", (workspace_id,)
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
        summary: str = "",
        trigger_mode: str = "always_on",
        scope: str = "global",
        triggers: Optional[Sequence[str]] = None,
    ) -> AssistantSkill:
        from .skill_distiller import compute_content_hash

        clean_title = (title or "").strip()[:120]
        clean_content = (content or "").strip()[:MAX_SINGLE_SKILL_CHARS]
        if not clean_title:
            raise ValueError("Skill title cannot be empty")
        if not clean_content:
            raise ValueError("Skill content cannot be empty")

        mode = trigger_mode if trigger_mode in {"always_on", "auto_trigger", "pending_review"} else "always_on"
        clean_scope = (scope or "global").strip()[:80] or "global"
        clean_triggers = tuple(str(t).strip()[:60] for t in (triggers or []) if str(t).strip())[:12]
        clean_summary = (summary or clean_content.splitlines()[0]).strip()[:160]
        c_hash = compute_content_hash(clean_content)
        now = _utc_now_iso()
        skill = AssistantSkill(
            skill_id=uuid4().hex,
            title=clean_title,
            content=clean_content,
            source_artifact_id=source_artifact_id,
            enabled=bool(enabled) and mode != "pending_review",
            char_count=len(clean_content),
            summary=clean_summary,
            trigger_mode=mode,
            scope=clean_scope,
            triggers=clean_triggers,
            usage_count=0,
            last_used_at="",
            created_at=now,
            updated_at=now,
        )
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO assistant_skills (
                    skill_id, title, content, source_artifact_id,
                    enabled, char_count, summary, trigger_mode, scope,
                    triggers_json, content_hash, usage_count, last_used_at,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    skill.skill_id,
                    skill.title,
                    skill.content,
                    skill.source_artifact_id,
                    int(skill.enabled),
                    skill.char_count,
                    skill.summary,
                    skill.trigger_mode,
                    skill.scope,
                    json.dumps(list(skill.triggers)),
                    c_hash,
                    0,
                    "",
                    skill.created_at,
                    skill.updated_at,
                ),
            )
        return skill

    def create_skill_smart(
        self,
        *,
        title: str,
        content: str,
        source_artifact_id: Optional[str] = None,
        enabled: bool = True,
        summary: str = "",
        trigger_mode: str = "always_on",
        scope: str = "global",
        triggers: Optional[Sequence[str]] = None,
        dedup_mode: str = "merge",
        duplicate_threshold: float = 0.86,
        merge_threshold: float = 0.60,
    ) -> tuple[AssistantSkill, str]:
        """Create a skill while preventing duplicates or merging overlapping skills."""
        from .skill_distiller import (
            compute_content_hash,
            merge_skill_contents,
            skill_similarity,
        )

        clean_title = (title or "").strip()[:120]
        clean_content = (content or "").strip()[:MAX_SINGLE_SKILL_CHARS]
        if not clean_title or not clean_content:
            raise ValueError("Skill title and content cannot be empty")

        if dedup_mode != "allow":
            c_hash = compute_content_hash(clean_content)
            existing_skills = self.list_skills()
            best_sim = 0.0
            best_skill: Optional[AssistantSkill] = None
            for sk in existing_skills:
                if compute_content_hash(sk.content) == c_hash:
                    return sk, "duplicate_skipped"
                sim = skill_similarity(f"{clean_title}\n{clean_content}", f"{sk.title}\n{sk.content}")
                if sim > best_sim:
                    best_sim = sim
                    best_skill = sk

            if best_skill is not None and best_sim >= merge_threshold:
                merged_content = merge_skill_contents(best_skill.content, clean_content)
                has_new_info = compute_content_hash(merged_content) != compute_content_hash(best_skill.content)
                if best_sim >= duplicate_threshold and not has_new_info:
                    return best_skill, "duplicate_skipped"
                if dedup_mode == "merge":
                    merged_triggers = list(
                        dict.fromkeys([*best_skill.triggers, *(triggers or [])])
                    )[:12]
                    updated = self.update_skill(
                        best_skill.skill_id,
                        content=merged_content,
                        triggers=merged_triggers,
                    )
                    return updated, "merged"
                if best_sim >= duplicate_threshold:
                    return best_skill, "duplicate_skipped"

        created = self.create_skill(
            title=clean_title,
            content=clean_content,
            source_artifact_id=source_artifact_id,
            enabled=enabled,
            summary=summary,
            trigger_mode=trigger_mode,
            scope=scope,
            triggers=triggers,
        )
        return created, "created"

    def update_skill(
        self,
        skill_id: str,
        *,
        title: Optional[str] = None,
        content: Optional[str] = None,
        enabled: Optional[bool] = None,
        summary: Optional[str] = None,
        trigger_mode: Optional[str] = None,
        scope: Optional[str] = None,
        triggers: Optional[Sequence[str]] = None,
    ) -> AssistantSkill:
        from .skill_distiller import compute_content_hash

        existing = self.get_skill(skill_id)
        if existing is None:
            raise KeyError(f"Skill '{skill_id}' not found")
        next_title = existing.title if title is None else title.strip()[:120]
        next_content = (
            existing.content if content is None else content.strip()[:MAX_SINGLE_SKILL_CHARS]
        )
        next_mode = (
            existing.trigger_mode
            if trigger_mode is None
            else (trigger_mode if trigger_mode in {"always_on", "auto_trigger", "pending_review"} else existing.trigger_mode)
        )
        next_enabled = existing.enabled if enabled is None else bool(enabled)
        if next_enabled and next_mode == "pending_review" and trigger_mode is None:
            next_mode = "auto_trigger"
        if next_mode == "pending_review":
            next_enabled = False
        next_summary = existing.summary if summary is None else summary.strip()[:160]
        next_scope = existing.scope if scope is None else (scope.strip()[:80] or "global")
        next_triggers = (
            existing.triggers
            if triggers is None
            else tuple(str(t).strip()[:60] for t in triggers if str(t).strip())[:12]
        )
        if not next_title or not next_content:
            raise ValueError("Skill title and content cannot be empty")
        now = _utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE assistant_skills
                SET title = ?, content = ?, enabled = ?, char_count = ?,
                    summary = ?, trigger_mode = ?, scope = ?, triggers_json = ?,
                    content_hash = ?, updated_at = ?
                WHERE skill_id = ?
                """,
                (
                    next_title,
                    next_content,
                    int(next_enabled),
                    len(next_content),
                    next_summary,
                    next_mode,
                    next_scope,
                    json.dumps(list(next_triggers)),
                    compute_content_hash(next_content),
                    now,
                    skill_id,
                ),
            )
        return self.get_skill(skill_id)  # type: ignore[return-value]

    def record_skill_usage(self, skill_ids: Sequence[str]) -> None:
        clean_ids = [sid for sid in skill_ids if sid]
        if not clean_ids:
            return
        now = _utc_now_iso()
        with self._lock, self._conn:
            for sid in clean_ids:
                self._conn.execute(
                    """
                    UPDATE assistant_skills
                    SET usage_count = usage_count + 1, last_used_at = ?
                    WHERE skill_id = ?
                    """,
                    (now, sid),
                )

    def tidy_skills(self, *, similarity_threshold: float = 0.80) -> dict[str, Any]:
        """Merge duplicate or overlapping skills and return tidy summary."""
        from .skill_distiller import (
            compute_content_hash,
            merge_skill_contents,
            skill_similarity,
        )

        skills = self.list_skills()
        if len(skills) <= 1:
            return {"merged_count": 0, "removed_ids": [], "remaining_count": len(skills)}

        removed_ids: list[str] = []
        merged_pairs: list[dict[str, str]] = []
        kept: list[AssistantSkill] = []

        for sk in skills:
            sk_hash = compute_content_hash(sk.content)
            matched: Optional[AssistantSkill] = None
            for target in kept:
                if compute_content_hash(target.content) == sk_hash:
                    matched = target
                    break
                sim = skill_similarity(f"{sk.title}\n{sk.content}", f"{target.title}\n{target.content}")
                if sim >= similarity_threshold:
                    matched = target
                    break

            if matched is not None:
                merged_content = merge_skill_contents(matched.content, sk.content)
                merged_triggers = list(dict.fromkeys([*matched.triggers, *sk.triggers]))[:12]
                updated = self.update_skill(
                    matched.skill_id,
                    content=merged_content,
                    triggers=merged_triggers,
                )
                for idx, item in enumerate(kept):
                    if item.skill_id == matched.skill_id:
                        kept[idx] = updated
                        break
                self.delete_skill(sk.skill_id)
                removed_ids.append(sk.skill_id)
                merged_pairs.append({"removed": sk.title, "merged_into": matched.title})
            else:
                kept.append(sk)

        return {
            "merged_count": len(removed_ids),
            "removed_ids": removed_ids,
            "merged_pairs": merged_pairs,
            "remaining_count": len(kept),
        }

    def export_skills_markdown(self) -> str:
        """Export all skills as a portable SKILL.md bundle."""
        skills = self.list_skills()
        parts = ["# Open Anime Assistant — Skills Bundle\n"]
        for sk in skills:
            parts.append(
                f"## {sk.title}\n"
                f"<!-- mode: {sk.trigger_mode} | scope: {sk.scope} | enabled: {sk.enabled} | triggers: {', '.join(sk.triggers)} -->\n\n"
                f"{sk.content.strip()}\n"
            )
        return "\n---\n\n".join(parts)

    def import_skills_markdown(self, md_text: str) -> dict[str, Any]:
        """Import skills from a Markdown bundle with deduplication & unsafe-directive review gating."""
        from .skill_distiller import has_unsafe_directive

        capped_md = (md_text or "")[:500_000]
        blocks = re.split(r"^##\s+(.+?)\s*$", capped_md, flags=re.MULTILINE)
        created = 0
        merged = 0
        skipped = 0
        count = 0
        for i in range(1, len(blocks) - 1, 2):
            if count >= 100:
                break
            title = blocks[i].strip()[:120]
            body = re.sub(r"^---\s*$", "", blocks[i + 1], flags=re.MULTILINE).strip()
            body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL).strip()
            if not title or not body:
                continue
            count += 1
            unsafe = has_unsafe_directive(f"{title}\n{body}")
            _, status = self.create_skill_smart(
                title=title,
                content=body,
                trigger_mode="pending_review" if unsafe else "auto_trigger",
                enabled=not unsafe,
                dedup_mode="merge",
            )
            if status == "created":
                created += 1
            elif status == "merged":
                merged += 1
            else:
                skipped += 1
        return {"created": created, "merged": merged, "duplicate_skipped": skipped}

    def delete_skill(self, skill_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM assistant_skills WHERE skill_id = ?", (skill_id,)
            )
        return cur.rowcount > 0

    def build_matched_ondemand_skills_block(
        self,
        user_query: str,
        *,
        workspace_id: str = "",
        max_chars: int = 3500,
    ) -> str:
        """Expand matching auto_trigger skills for a live turn and record usage_count."""
        from .skill_distiller import sanitize_framed_text

        q_lower = (user_query or "").strip().lower()
        if not q_lower:
            return ""
        skills = [
            s
            for s in self.list_skills()
            if s.enabled and s.trigger_mode == "auto_trigger"
        ]
        if workspace_id:
            skills = [
                s for s in skills if s.scope == "global" or s.scope == f"workspace:{workspace_id}"
            ]
        matched_blocks: list[str] = []
        matched_ids: list[str] = []
        used = 0
        for sk in skills:
            if any(t.lower() in q_lower for t in sk.triggers) or sk.title.lower() in q_lower:
                rem = max_chars - used
                if rem <= 40:
                    break
                safe_body = sanitize_framed_text(sk.content[:rem])
                matched_blocks.append(f"### Skill: {sanitize_framed_text(sk.title)}\n{safe_body}")
                matched_ids.append(sk.skill_id)
                used += len(safe_body)
        if matched_ids:
            self.record_skill_usage(matched_ids)
        if not matched_blocks:
            return ""
        return (
            "<assistant_skill note=\"Matched user-approved workflow for this turn.\">\n"
            + "\n\n".join(matched_blocks)
            + "\n</assistant_skill>"
        )

    def build_active_skills_prompt(
        self,
        *,
        max_chars: int = DEFAULT_SKILLS_BUDGET_CHARS,
        user_query: str = "",
        workspace_id: str = "",
    ) -> tuple[str, int, int]:
        """Build a bounded system-prompt block with progressive disclosure & scope filtering."""
        from .skill_distiller import sanitize_framed_text

        skills = [
            s
            for s in self.list_skills()
            if s.enabled and s.trigger_mode != "pending_review"
        ]
        if workspace_id:
            skills = [
                s for s in skills if s.scope == "global" or s.scope == f"workspace:{workspace_id}"
            ]
        if not skills:
            return "", 0, max_chars

        q_lower = (user_query or "").strip().lower()
        blocks: list[str] = []
        directory_lines: list[str] = []
        expanded_ids: list[str] = []
        used = 0

        for skill in skills:
            should_expand = skill.trigger_mode == "always_on"
            if skill.trigger_mode == "auto_trigger" and q_lower:
                if any(t.lower() in q_lower for t in skill.triggers) or skill.title.lower() in q_lower:
                    should_expand = True

            if should_expand:
                remaining = max_chars - used
                if remaining <= 40:
                    break
                chunk = sanitize_framed_text(skill.content[:remaining])
                blocks.append(f"### Skill: {sanitize_framed_text(skill.title)}\n{chunk}")
                expanded_ids.append(skill.skill_id)
                used += len(chunk)
            else:
                summary = sanitize_framed_text(skill.summary or skill.content.splitlines()[0][:100])
                directory_lines.append(f"- {sanitize_framed_text(skill.title)}: {summary}")

        if q_lower and expanded_ids:
            self.record_skill_usage(expanded_ids)

        if not blocks and not directory_lines:
            return "", 0, max_chars

        sections: list[str] = []
        if blocks:
            sections.append(
                "[Active Assistant Skills — reusable user-approved workflows]\n"
                + "\n\n".join(blocks)
            )
        if directory_lines:
            sections.append(
                "[Available On-Demand Skills]\n" + "\n".join(directory_lines[:15])
            )
        prompt = "\n\n" + "\n\n".join(sections) + "\n"
        return prompt, used, max_chars

    @staticmethod
    def _row_to_skill(row: sqlite3.Row) -> AssistantSkill:
        keys = set(row.keys())
        triggers_raw = row["triggers_json"] if "triggers_json" in keys else "[]"
        try:
            triggers_list = tuple(str(x) for x in json.loads(triggers_raw or "[]"))
        except Exception:
            triggers_list = ()
        return AssistantSkill(
            skill_id=str(row["skill_id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            source_artifact_id=row["source_artifact_id"],
            enabled=bool(row["enabled"]),
            char_count=int(row["char_count"]),
            summary=str(row["summary"] or "") if "summary" in keys else "",
            trigger_mode=str(row["trigger_mode"] or "always_on") if "trigger_mode" in keys else "always_on",
            scope=str(row["scope"] or "global") if "scope" in keys else "global",
            triggers=triggers_list,
            usage_count=int(row["usage_count"] or 0) if "usage_count" in keys else 0,
            last_used_at=str(row["last_used_at"] or "") if "last_used_at" in keys else "",
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

