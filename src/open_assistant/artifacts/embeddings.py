"""Pluggable local/API embeddings and structure-aware document chunking."""
from __future__ import annotations

import hashlib
import math
import re
import struct
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence
from urllib.parse import urlparse

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None  # type: ignore

OFFLINE_EMBED_DIM = 256
_BLOCKED_EMBED_HOSTS = {
    "169.254.169.254",
    "metadata.google.internal",
    "100.100.100.200",
    "fd00:ec2::254",
}


def validate_embedding_base_url(url: str) -> str:
    """Validate http(s) embedding endpoint URL and reject SSRF metadata/credential targets."""
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return "http://127.0.0.1:11434"
    if any(ch in clean for ch in ("\x00", "\n", "\r", " ")):
        raise ValueError("Invalid characters in embedding_base_url")
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("embedding_base_url must start with http:// or https:// and include a host")
    if parsed.username or parsed.password:
        raise ValueError("embedding_base_url must not contain embedded credentials")
    if parsed.hostname.lower() in _BLOCKED_EMBED_HOSTS:
        raise ValueError("Cloud metadata host is blocked for security")
    return clean
_PAGE_MARKER_RE = re.compile(
    r"^(?:---\s*(?:Page|page|p\.?)\s*(\d+)\s*---|\[(?:Page|page|p\.?)\s*(\d+)\]|Page\s+(\d+)\s*:)\s*$"
)
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_WORD_RE = re.compile(r"[A-Za-z0-9_\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]{2,}")


@dataclass(frozen=True)
class DocumentChunk:
    """Structured chunk extracted from a document or OCR transcript."""

    chunk_index: int
    page_label: str
    section_heading: str
    content: str


def chunk_document_text(
    text: str,
    *,
    chunk_chars: int = 1200,
    overlap_chars: int = 180,
) -> List[DocumentChunk]:
    """Split document text into overlapping, structure-aware chunks."""
    clean = (text or "").strip()
    if not clean:
        return []

    cap = max(200, int(chunk_chars))
    overlap = max(0, min(int(overlap_chars), cap // 2))

    # First group lines into (page_label, section_heading, paragraph_text) segments
    segments: List[tuple[str, str, str]] = []
    current_page = ""
    current_heading = ""
    buf_lines: List[str] = []

    def _flush_buf() -> None:
        nonlocal buf_lines
        joined = "\n".join(buf_lines).strip()
        buf_lines = []
        if joined:
            segments.append((current_page, current_heading, joined))

    for raw_line in clean.splitlines():
        stripped = raw_line.strip()
        pm = _PAGE_MARKER_RE.match(stripped)
        if pm:
            _flush_buf()
            page_num = next((g for g in pm.groups() if g), "")
            current_page = f"p.{page_num}" if page_num else ""
            continue
        hm = _HEADING_RE.match(stripped)
        if hm:
            _flush_buf()
            current_heading = hm.group(2).strip()[:120]
            buf_lines.append(stripped)
            continue
        if not stripped:
            _flush_buf()
            continue
        buf_lines.append(raw_line.rstrip())
    _flush_buf()

    if not segments:
        return [DocumentChunk(chunk_index=0, page_label="", section_heading="", content=clean[:cap])]

    chunks: List[DocumentChunk] = []
    acc_text = ""
    acc_page = segments[0][0]
    acc_heading = segments[0][1]

    def _emit_chunk(body: str, page: str, heading: str) -> None:
        trimmed = body.strip()
        if not trimmed:
            return
        chunks.append(
            DocumentChunk(
                chunk_index=len(chunks),
                page_label=page,
                section_heading=heading,
                content=trimmed,
            )
        )

    for seg_page, seg_heading, seg_text in segments:
        # Handle oversized single paragraphs by slicing cleanly
        if len(seg_text) > cap:
            if acc_text:
                _emit_chunk(acc_text, acc_page, acc_heading)
                acc_text = ""
            start = 0
            while start < len(seg_text):
                piece = seg_text[start : start + cap]
                _emit_chunk(piece, seg_page, seg_heading)
                if start + cap >= len(seg_text):
                    break
                start += max(1, cap - overlap)
            acc_page = seg_page
            acc_heading = seg_heading
            continue

        candidate = f"{acc_text}\n\n{seg_text}".strip() if acc_text else seg_text
        same_page = (not acc_page) or (not seg_page) or (acc_page == seg_page)
        if same_page and len(candidate) <= cap:
            if not acc_text:
                acc_page = seg_page
                acc_heading = seg_heading
            elif not acc_page and seg_page:
                acc_page = seg_page
            acc_text = candidate
        else:
            _emit_chunk(acc_text, acc_page, acc_heading)
            tail = acc_text[-overlap:].strip() if (same_page and overlap and acc_text) else ""
            acc_text = f"{tail}\n\n{seg_text}".strip() if tail and len(tail) + len(seg_text) + 2 <= cap else seg_text
            acc_page = seg_page
            acc_heading = seg_heading

    if acc_text:
        _emit_chunk(acc_text, acc_page, acc_heading)

    return chunks


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def embed_offline_lexical(text: str, dim: int = OFFLINE_EMBED_DIM) -> List[float]:
    """Deterministic, zero-dependency dense vector from word tokens & char trigrams."""
    vec = [0.0] * dim
    lower = (text or "").lower().strip()
    if not lower:
        return vec

    tokens = _WORD_RE.findall(lower)
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * 1.5

    compact = re.sub(r"\s+", " ", lower)
    if len(compact) >= 3:
        for i in range(len(compact) - 2):
            tri = compact[i : i + 3]
            digest = hashlib.blake2b(tri.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * 0.45

    return _l2_normalize(vec)


def pack_vector(vec: Sequence[float]) -> bytes:
    """Serialize float vector into compact little-endian float32 bytes."""
    if not vec:
        return b""
    if np is not None:
        return np.asarray(vec, dtype=np.float32).tobytes()
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> List[float]:
    """Deserialize float32 bytes back into a Python float list."""
    if not blob:
        return []
    count = len(blob) // 4
    if count <= 0:
        return []
    if np is not None:
        return np.frombuffer(blob, dtype=np.float32).tolist()
    return list(struct.unpack(f"<{count}f", blob[: count * 4]))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    if np is not None:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom <= 1e-12:
            return 0.0
        return float(np.dot(va, vb) / denom)
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


class EmbeddingProvider:
    """Pluggable embedding client supporting offline, Ollama, and OpenAI-compatible APIs."""

    def __init__(
        self,
        *,
        provider: str = "offline",
        model: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
        api_key: str = "",
        timeout_seconds: float = 8.0,
    ) -> None:
        clean = (provider or "offline").strip().lower()
        self.provider = clean if clean in {"offline", "ollama", "openai"} else "offline"
        self.model = (model or "nomic-embed-text").strip()[:120]
        try:
            self.base_url = validate_embedding_base_url(base_url or "http://127.0.0.1:11434")
        except ValueError:
            self.base_url = "http://127.0.0.1:11434"
            self.provider = "offline"
        self.api_key = (api_key or "").strip()
        self.timeout_seconds = max(1.0, min(30.0, float(timeout_seconds or 8.0)))

    @classmethod
    def from_settings(cls, settings: Optional[dict[str, Any]]) -> "EmbeddingProvider":
        cfg = settings or {}
        return cls(
            provider=str(cfg.get("embedding_provider") or "offline"),
            model=str(cfg.get("embedding_model") or "nomic-embed-text"),
            base_url=str(cfg.get("embedding_base_url") or "http://127.0.0.1:11434"),
            api_key=str(cfg.get("embedding_api_key") or ""),
        )

    def embed_text(self, text: str) -> tuple[List[float], str]:
        """Return (normalized_vector, actual_provider_used)."""
        clean = (text or "").strip()
        if not clean:
            return [0.0] * OFFLINE_EMBED_DIM, "offline"

        if self.provider == "ollama":
            vec = self._embed_ollama(clean)
            if vec is not None:
                return vec, f"ollama:{self.model}"
        elif self.provider == "openai":
            vec = self._embed_openai(clean)
            if vec is not None:
                return vec, f"openai:{self.model}"

        return embed_offline_lexical(clean), "offline"

    def _embed_ollama(self, text: str) -> Optional[List[float]]:
        try:
            import httpx

            with httpx.Client(timeout=self.timeout_seconds, follow_redirects=False) as client:
                resp = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text[:6000]},
                )
                resp.raise_for_status()
                data = resp.json()
                emb = data.get("embedding")
                if isinstance(emb, list) and emb:
                    return _l2_normalize([float(x) for x in emb])
        except Exception:
            return None
        return None

    def _embed_openai(self, text: str) -> Optional[List[float]]:
        try:
            import httpx

            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            url = (
                f"{self.base_url}/embeddings"
                if self.base_url.endswith("/v1")
                else f"{self.base_url}/v1/embeddings"
            )
            with httpx.Client(timeout=self.timeout_seconds, follow_redirects=False) as client:
                resp = client.post(
                    url,
                    headers=headers,
                    json={"model": self.model, "input": text[:6000]},
                )
                resp.raise_for_status()
                data = resp.json()
                items = data.get("data") or []
                if items and isinstance(items[0], dict):
                    emb = items[0].get("embedding")
                    if isinstance(emb, list) and emb:
                        return _l2_normalize([float(x) for x in emb])
        except Exception:
            return None
        return None
