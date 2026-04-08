from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import re

from .schemas import DiffBundle, EvidenceRecord


def _norm(text: str) -> str:
    return " ".join(str(text or "").replace("\u3000", " ").split()).strip()


def _uniq_keep_order(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        val = _norm(item)
        if not val or val in seen:
            continue
        seen.add(val)
        out.append(val)
    return out


def _ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _extract_keywords(*chunks: str, limit: int = 24) -> List[str]:
    text = " ".join(_norm(c) for c in chunks if c)
    if not text:
        return []

    toks: List[str] = []
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9_\-.]{1,}|\d+(?:\.\d+)*|[\u4e00-\u9fff]{2,20}", text):
        tok = m.group(0)
        toks.append(tok)
        if re.fullmatch(r"[\u4e00-\u9fff]{4,20}", tok):
            max_n = min(4, len(tok))
            for n in range(max_n, 1, -1):
                for i in range(0, len(tok) - n + 1):
                    toks.append(tok[i:i+n])
    return _uniq_keep_order(toks)[:limit]


def _as_str_enum(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(getattr(value, "value", value))


@dataclass
class DiffEvidenceIndex:
    evidences: List[EvidenceRecord] = field(default_factory=list)

    def add(self, evidence: EvidenceRecord) -> None:
        self.evidences.append(evidence)

    def extend(self, evidences: Iterable[EvidenceRecord]) -> None:
        self.evidences.extend(evidences)

    def query(
        self,
        alignment_levels: Optional[Sequence[str]] = None,
        modalities: Optional[Sequence[str]] = None,
        edit_ops: Optional[Sequence[str]] = None,
    ) -> List[EvidenceRecord]:
        out = list(self.evidences)
        if alignment_levels:
            allowed = set(alignment_levels)
            out = [e for e in out if e.alignment_level in allowed]
        if modalities:
            allowed = set(modalities)
            out = [e for e in out if e.modality in allowed]
        if edit_ops:
            allowed = set(edit_ops)
            out = [e for e in out if e.edit_op in allowed]
        return out

    @classmethod
    def from_diff_bundle(cls, bundle: DiffBundle) -> "DiffEvidenceIndex":
        idx = cls()
        idx.extend(cls._from_section_alignments(bundle.section_alignments))
        idx.extend(cls._from_block_matches(bundle.block_matches))
        idx.extend(cls._from_span_matches(bundle.span_matches))
        idx.extend(cls._from_multimodal_matches(bundle.multimodal_matches))
        return idx

    @staticmethod
    def _strength_for(alignment_level: str, edit_op: str, base_score: float) -> str:
        op = edit_op.lower()
        if alignment_level == "multimodal" and op in {"modified", "add", "match", "moved"}:
            return "strong"
        if alignment_level in {"block", "span"} and op in {"rewrite", "add", "delete", "modified"}:
            return "strong"
        if alignment_level == "section" and op in {"matched", "renamed", "moved"}:
            return "weak"
        if base_score >= 0.85:
            return "medium"
        return "weak"

    @classmethod
    def _from_section_alignments(cls, items: Sequence[object]) -> List[EvidenceRecord]:
        out: List[EvidenceRecord] = []
        for i, s in enumerate(items or []):
            old_title = _norm(getattr(s, "old_title", ""))
            new_title = _norm(getattr(s, "new_title", ""))
            old_path = _norm(getattr(s, "old_path", ""))
            new_path = _norm(getattr(s, "new_path", ""))
            score = float(getattr(s, "score", 0.0) or 0.0)
            edit_op = _as_str_enum(getattr(s, "status", "matched"), "matched")
            out.append(EvidenceRecord(
                evidence_id=f"SEC-{i + 1}",
                alignment_level="section",
                modality="text",
                edit_op=edit_op,
                score=score,
                confidence=0.95,
                strength=cls._strength_for("section", edit_op, score),
                old_id=getattr(s, "old_section_id", None),
                new_id=getattr(s, "new_section_id", None),
                old_text=old_title,
                new_text=new_title,
                section_title_old=old_title,
                section_title_new=new_title,
                heading_path_old=_ensure_list(old_path) if old_path else [],
                heading_path_new=_ensure_list(new_path) if new_path else [],
                keywords=_extract_keywords(old_title, new_title, old_path, new_path, getattr(s, "reason", "")),
                notes=_uniq_keep_order([getattr(s, "reason", "")]),
                raw_details={
                    "title_score": getattr(s, "title_score", 0.0),
                    "number_score": getattr(s, "number_score", 0.0),
                    "path_score": getattr(s, "path_score", 0.0),
                    "order_score": getattr(s, "order_score", 0.0),
                    "page_score": getattr(s, "page_score", 0.0),
                    "subtree_score": getattr(s, "subtree_score", 0.0),
                },
            ))
        return out

    @classmethod
    def _from_block_matches(cls, items: Sequence[object]) -> List[EvidenceRecord]:
        out: List[EvidenceRecord] = []
        for i, b in enumerate(items or []):
            edit_op = _as_str_enum(getattr(b, "edit_type", "rewrite"), "rewrite")
            score = float(getattr(b, "score", 0.0) or 0.0)
            out.append(EvidenceRecord(
                evidence_id=f"BLK-{i + 1}",
                alignment_level="block",
                modality="text",
                edit_op=edit_op,
                score=score,
                confidence=float(getattr(b, "confidence", 1.0) or 1.0),
                strength=cls._strength_for("block", edit_op, score),
                old_id="|".join(getattr(b, "old_block_ids", []) or []),
                new_id="|".join(getattr(b, "new_block_ids", []) or []),
                old_text=_norm(getattr(b, "old_text", "")),
                new_text=_norm(getattr(b, "new_text", "")),
                block_span_old=getattr(b, "order_span_old", None),
                block_span_new=getattr(b, "order_span_new", None),
                keywords=_extract_keywords(getattr(b, "old_text", ""), getattr(b, "new_text", "")),
                notes=list(getattr(b, "notes", []) or []),
                raw_details=dict(getattr(b, "score_breakdown", {}) or {}),
            ))
        return out

    @classmethod
    def _from_span_matches(cls, items: Sequence[object]) -> List[EvidenceRecord]:
        out: List[EvidenceRecord] = []
        for i, sp in enumerate(items or []):
            edit_op = _as_str_enum(getattr(sp, "edit_type", "rewrite"), "rewrite")
            score = float(getattr(sp, "score", 0.0) or 0.0)
            out.append(EvidenceRecord(
                evidence_id=f"SPN-{i + 1}",
                alignment_level="span",
                modality="text",
                edit_op=edit_op,
                score=score,
                confidence=float(getattr(sp, "confidence", 1.0) or 1.0),
                strength=cls._strength_for("span", edit_op, score),
                old_id="|".join(getattr(sp, "old_span_ids", []) or []),
                new_id="|".join(getattr(sp, "new_span_ids", []) or []),
                old_text=_norm(getattr(sp, "old_text", "")),
                new_text=_norm(getattr(sp, "new_text", "")),
                block_span_old=getattr(sp, "local_span_old", None),
                block_span_new=getattr(sp, "local_span_new", None),
                keywords=_extract_keywords(getattr(sp, "old_text", ""), getattr(sp, "new_text", "")),
                notes=list(getattr(sp, "notes", []) or []),
                raw_details=dict(getattr(sp, "score_breakdown", {}) or {}),
            ))
        return out

    @classmethod
    def _from_multimodal_matches(cls, items: Sequence[object]) -> List[EvidenceRecord]:
        out: List[EvidenceRecord] = []
        for i, mm in enumerate(items or []):
            modality = _as_str_enum(getattr(mm, "modality", "text"), "text")
            edit_op = _as_str_enum(getattr(mm, "relation", "modified"), "modified")
            score = float(getattr(mm, "score", 0.0) or 0.0)
            details = dict(getattr(mm, "details", {}) or {})
            heading_old = _ensure_list(details.get("heading_path_old") or details.get("old_heading_path") or [])
            heading_new = _ensure_list(details.get("heading_path_new") or details.get("new_heading_path") or [])
            explicit_refs = _ensure_list(details.get("explicit_refs") or [])
            topic_refs = _ensure_list(details.get("topic_refs") or [])
            notes = _uniq_keep_order([
                str(details.get("reason", "")),
                str(details.get("caption_old", "")),
                str(details.get("caption_new", "")),
            ])
            out.append(EvidenceRecord(
                evidence_id=f"MM-{i + 1}",
                alignment_level="multimodal",
                modality=modality,
                edit_op=edit_op,
                score=score,
                confidence=0.98,
                strength=cls._strength_for("multimodal", edit_op, score),
                old_id=getattr(mm, "old_id", None),
                new_id=getattr(mm, "new_id", None),
                old_text=_norm(details.get("caption_old", "") or details.get("old_text", "") or ""),
                new_text=_norm(details.get("caption_new", "") or details.get("new_text", "") or ""),
                heading_path_old=heading_old,
                heading_path_new=heading_new,
                explicit_refs=_uniq_keep_order(explicit_refs),
                topic_refs=_uniq_keep_order(topic_refs),
                keywords=_extract_keywords(
                    details.get("caption_old", ""),
                    details.get("caption_new", ""),
                    str(details.get("breakdown", "")),
                    str(details.get("changes", "")),
                ),
                notes=notes,
                raw_details=details,
            ))
        return out
