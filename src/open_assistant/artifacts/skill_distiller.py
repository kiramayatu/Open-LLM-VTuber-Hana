"""Smart Skill Distillation & Anti-Bloat Deduplication.

Filters raw uploaded documents/notes so full reference text stays in Hybrid RAG
while only concise, reusable step-by-step workflows/rules are distilled into
Assistant Skills (with duplicate/overlap detection and THREAT_MODEL review flags).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence

from .embeddings import cosine_similarity, embed_offline_lexical

_ACTION_LINE_RE = re.compile(
    r"^(?:\d+[.)]\s+|[-*•]\s+|(?:always|never|must|should|ensure|verify|check|use|avoid|run|step\s+\d+)\b)",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_UNSAFE_DIRECTIVE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+|previous\s+)|disregard\s+previous|system\s+(?:prompt|override)|</?\s*(?:system|user_memory|rag_excerpt|instructions)|https?://|mcp__|curl\s+|wget\s+|rm\s+-rf|eval\(|exec\(|subprocess)",
    re.IGNORECASE,
)


def has_unsafe_directive(text: str) -> bool:
    """Return True if text contains prompt-injection or external tool/shell/URL directives."""
    return bool(_UNSAFE_DIRECTIVE_RE.search(text or ""))


def sanitize_framed_text(text: str) -> str:
    """Neutralize XML/bracket tag-breakout sequences inside untrusted memory/skill blocks."""
    if not text:
        return ""
    cleaned = re.sub(
        r"</?\s*(user_memory|rag_excerpt|system|instructions|assistant_skill)[^>]*>",
        "[tag-stripped]",
        text,
        flags=re.IGNORECASE,
    )
    return cleaned.replace("[Active Assistant Skills", "[Assistant Note").replace(
        "[System", "[Note"
    )


@dataclass
class DistilledSkillCandidate:
    title: str
    summary: str
    content: str
    triggers: List[str] = field(default_factory=list)
    status: str = "new"  # new | merge | duplicate_skipped
    matched_skill_id: Optional[str] = None
    matched_skill_title: Optional[str] = None
    similarity: float = 0.0
    requires_review: bool = True
    unsafe_flagged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "summary": self.summary,
            "content": self.content,
            "triggers": self.triggers,
            "status": self.status,
            "matched_skill_id": self.matched_skill_id,
            "matched_skill_title": self.matched_skill_title,
            "similarity": round(self.similarity, 3),
            "requires_review": self.requires_review,
            "unsafe_flagged": self.unsafe_flagged,
        }


def compute_content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def token_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9_]{2,}", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9_]{2,}", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def skill_similarity(a_text: str, b_text: str) -> float:
    """Combined lexical Jaccard + dense cosine similarity in [0, 1]."""
    va = embed_offline_lexical(a_text)
    vb = embed_offline_lexical(b_text)
    cos = max(0.0, cosine_similarity(va, vb))
    jac = token_jaccard(a_text, b_text)
    return max(cos, jac)


def extract_distilled_skills_heuristic(
    text: str,
    filename: str = "document",
    *,
    max_skills: int = 3,
    max_chars_per_skill: int = 1200,
) -> List[DistilledSkillCandidate]:
    """Extract concise, actionable step-by-step rules/workflows from raw document text."""
    clean = (text or "").strip()
    if not clean:
        return []

    base_title = Path(filename).stem.replace("_", " ").replace("-", " ").strip() or "Document"

    # Group actionable lines under headings
    sections: List[tuple[str, List[str]]] = []
    cur_heading = f"{base_title} Workflow"
    cur_lines: List[str] = []

    for raw in clean.splitlines():
        line = raw.strip()
        if not line or line.startswith("--- Page"):
            continue
        hm = _HEADING_RE.match(line)
        if hm:
            if cur_lines:
                sections.append((cur_heading, cur_lines))
                cur_lines = []
            cur_heading = hm.group(2).strip()[:90]
            continue
        if _ACTION_LINE_RE.match(line) or (
            18 <= len(line) <= 220
            and any(k in line.lower() for k in ("must ", "you should ", "always ", "never ", "verify ", "ensure "))
        ):
            # Deduplicate identical lines inside the same section
            if line not in cur_lines:
                cur_lines.append(line)

    if cur_lines:
        sections.append((cur_heading, cur_lines))

    # If no explicit checklist/rule lines found, distill top key sentences instead of dumping 24k chars
    if not sections:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", clean))
            if 25 <= len(s.strip()) <= 240
        ]
        if not sentences:
            return []
        bullets = [f"- {s}" for s in sentences[:5]]
        sections = [(f"{base_title} Key Guidelines", bullets)]

    candidates: List[DistilledSkillCandidate] = []
    for heading, lines in sections[:max_skills]:
        body_lines: List[str] = []
        total = 0
        for ln in lines:
            formatted = ln if ln.startswith(("-", "*", "•")) or re.match(r"^\d+[.)]\s", ln) else f"- {ln}"
            if total + len(formatted) + 1 > max_chars_per_skill:
                break
            body_lines.append(formatted)
            total += len(formatted) + 1
        if not body_lines:
            continue
        body = "\n".join(body_lines)
        words = [
            w for w in re.findall(r"[a-z0-9_]{3,}", f"{heading} {body}".lower())
            if w not in {"the", "and", "for", "with", "that", "this", "from", "should", "must"}
        ]
        triggers = list(dict.fromkeys(words[:6]))
        summary = body_lines[0].lstrip("-*•0123456789.) ").strip()[:140]
        unsafe_flagged = has_unsafe_directive(f"{heading}\n{body}")
        candidates.append(
            DistilledSkillCandidate(
                title=heading[:100],
                summary=summary,
                content=body,
                triggers=triggers,
                requires_review=True,
                unsafe_flagged=unsafe_flagged,
            )
        )
    return candidates


def classify_candidates_against_existing(
    candidates: Sequence[DistilledSkillCandidate],
    existing_skills: Sequence[Any],
    *,
    duplicate_threshold: float = 0.86,
    merge_threshold: float = 0.60,
) -> List[DistilledSkillCandidate]:
    """Annotate candidates with duplicate/merge status against existing skills."""
    out: List[DistilledSkillCandidate] = []
    for cand in candidates:
        cand_hash = compute_content_hash(cand.content)
        best_sim = 0.0
        best_skill = None
        for sk in existing_skills:
            sk_content = getattr(sk, "content", "") or ""
            sk_title = getattr(sk, "title", "") or ""
            if compute_content_hash(sk_content) == cand_hash:
                best_sim = 1.0
                best_skill = sk
                break
            sim = skill_similarity(f"{cand.title}\n{cand.content}", f"{sk_title}\n{sk_content}")
            if sim > best_sim:
                best_sim = sim
                best_skill = sk

        cand.similarity = best_sim
        if best_skill is not None and best_sim >= duplicate_threshold:
            cand.status = "duplicate_skipped"
            cand.matched_skill_id = getattr(best_skill, "skill_id", None)
            cand.matched_skill_title = getattr(best_skill, "title", None)
        elif best_skill is not None and best_sim >= merge_threshold:
            cand.status = "merge"
            cand.matched_skill_id = getattr(best_skill, "skill_id", None)
            cand.matched_skill_title = getattr(best_skill, "title", None)
        else:
            cand.status = "new"
        out.append(cand)
    return out


def merge_skill_contents(existing_content: str, incoming_content: str, *, max_chars: int = 6000) -> str:
    """Merge non-duplicate lines from incoming_content into existing_content."""
    existing_lines = [ln.rstrip() for ln in (existing_content or "").splitlines() if ln.strip()]
    seen_norm = {re.sub(r"\s+", " ", ln.strip().lower()) for ln in existing_lines}
    merged = list(existing_lines)
    for raw in (incoming_content or "").splitlines():
        ln = raw.rstrip()
        norm = re.sub(r"\s+", " ", ln.strip().lower())
        if norm and norm not in seen_norm:
            seen_norm.add(norm)
            merged.append(ln)
    return "\n".join(merged)[:max_chars]
