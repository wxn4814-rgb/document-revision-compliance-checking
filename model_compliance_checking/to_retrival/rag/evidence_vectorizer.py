from __future__ import annotations

import re
from dataclasses import dataclass

from ..schemas import EvidenceUnit
from ..text import normalize_text, unique_keep_order
from .evidence_propositionizer import evidence_propositions


@dataclass(frozen=True)
class EvidenceUnitTextView:
    name: str
    text: str


@dataclass(frozen=True)
class VectorizedEvidenceUnit:
    evidence_unit: EvidenceUnit
    views: tuple[EvidenceUnitTextView, ...]


class EvidenceUnitVectorizer:
    def vectorize(self, evidence_unit: EvidenceUnit, *, include_proposition_views: bool = True) -> VectorizedEvidenceUnit:
        content_text = normalize_text(" ".join([evidence_unit.new_text, evidence_unit.old_text]))
        path_text = normalize_text(" ".join(unique_keep_order([*evidence_unit.old_path, *evidence_unit.new_path])))
        operation_text = normalize_text(
            " ".join(
                unique_keep_order(
                    [
                        evidence_unit.edit_type,
                        evidence_unit.alignment_type,
                        "changed" if _has_observed_change(evidence_unit) else "matched",
                        *_structure_terms(evidence_unit),
                    ]
                )
            )
        )
        diff_text = normalize_text(
            " | ".join(
                text
                for text in [
                    f"old: {evidence_unit.old_text}" if normalize_text(evidence_unit.old_text) else "",
                    f"new: {evidence_unit.new_text}" if normalize_text(evidence_unit.new_text) else "",
                ]
                if text
            )
        )
        anchor_text = normalize_text(
            " ".join(
                unique_keep_order(
                    [
                        evidence_unit.evidence_id,
                        evidence_unit.old_id,
                        evidence_unit.new_id,
                        path_text,
                        evidence_unit.edit_type,
                        evidence_unit.alignment_type,
                    ]
                )
            )
        )
        proposition_text = ""
        state_text = ""
        signal_text = ""
        if include_proposition_views:
            propositions = evidence_propositions(evidence_unit)
            proposition_text = normalize_text(" ".join(item.text for item in propositions))
            state_text = normalize_text(
                " ".join(
                    item.text
                    for item in propositions
                    if item.kind
                    in {
                        "old_to_new_change",
                        "unchanged_state",
                        "addition_state",
                        "deletion_state",
                        "post_revision_state",
                        "pre_revision_only_state",
                    }
                )
            )
            signal_text = normalize_text(
                " ".join(item.text for item in propositions if item.kind == "text_signal_profile")
            )
        joint_text = normalize_text(
            " ".join(
                unique_keep_order(
                    [
                        anchor_text,
                        path_text,
                        operation_text,
                        content_text,
                        diff_text,
                        proposition_text,
                        signal_text,
                    ]
                )
            )
        )

        view_specs = [
            ("content", content_text),
            ("path", path_text),
            ("operation", operation_text),
            ("diff", diff_text),
            ("evidence_state", state_text),
            ("evidence_signal", signal_text),
            ("proposition", proposition_text),
            ("anchor", anchor_text),
            ("joint", joint_text),
        ]
        views: list[EvidenceUnitTextView] = []
        seen: set[str] = set()
        for name, text in view_specs:
            clean = normalize_text(text)
            if not clean or clean in seen:
                continue
            seen.add(clean)
            views.append(EvidenceUnitTextView(name=name, text=clean))
        return VectorizedEvidenceUnit(evidence_unit=evidence_unit, views=tuple(views))


def evidence_family_key(evidence_unit: EvidenceUnit) -> str:
    values = [
        evidence_unit.old_id,
        evidence_unit.new_id,
        *evidence_unit.old_path,
        *evidence_unit.new_path,
    ]
    block_ids: list[str] = []
    for value in values:
        text = normalize_text(value).lower()
        if not text:
            continue
        for match in re.finditer(r"(?:blk|block)[_-]?([0-9]+)", text, flags=re.IGNORECASE):
            block_ids.append(f"blk_{match.group(1)}")
    return sorted(set(block_ids))[0] if block_ids else ""


def _structure_terms(evidence_unit: EvidenceUnit) -> list[str]:
    terms: list[str] = []
    alignment = normalize_text(evidence_unit.alignment_type).lower()
    if alignment == "block":
        terms.extend(["paragraph", "block"])
    elif alignment == "span":
        terms.extend(["sentence", "span"])
    elif alignment == "section":
        terms.extend(["title", "heading", "section"])

    position_text = normalize_text(" ".join([str(evidence_unit.old_id or ""), str(evidence_unit.new_id or ""), *evidence_unit.old_path, *evidence_unit.new_path])).lower()
    if re.search(r"(?:blk|block)[_-]?0*1\b", position_text):
        terms.extend(["start", "opening", "first"])
    return unique_keep_order(terms)


def _has_observed_change(evidence_unit: EvidenceUnit) -> bool:
    edit_type = normalize_text(evidence_unit.edit_type).lower()
    if edit_type not in {"match", "matched"}:
        return True
    return normalize_text(evidence_unit.old_text) != normalize_text(evidence_unit.new_text)
