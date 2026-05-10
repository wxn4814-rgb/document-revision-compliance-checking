from __future__ import annotations

import re
from dataclasses import dataclass

from ..schemas import EvidenceUnit
from ..text import normalize_text, unique_keep_order


_ZH_EVIDENCE = "\u8bc1\u636e"
_ZH_CHANGED_FROM_TO = "\u663e\u793a\u6587\u672c\u4ece\u4fee\u6539\u524d\u53d8\u4e3a\u4fee\u6539\u540e"
_ZH_AFTER_STATE = "\u4fee\u8ba2\u540e\u6587\u672c\u72b6\u6001"
_ZH_BEFORE_STATE = "\u4fee\u8ba2\u524d\u6587\u672c\u72b6\u6001"
_ZH_UNCHANGED = "\u4fee\u8ba2\u524d\u540e\u4fdd\u6301\u4e0d\u53d8"
_ZH_ADDED = "\u65b0\u589e\u6587\u672c"
_ZH_DELETED = "\u5220\u9664\u6587\u672c"
_ZH_LOCATION = "\u4f4d\u7f6e\u4e0a\u4e0b\u6587"
_ZH_TEXT_SIGNAL = "\u6587\u672c\u8bc1\u636e\u4fe1\u53f7"


@dataclass(frozen=True)
class EvidenceProposition:
    """A grounded retrieval-side proposition derived only from one EvidenceUnit."""

    kind: str
    text: str
    grounded_quote: str = ""


def evidence_propositions(evidence_unit: EvidenceUnit) -> list[EvidenceProposition]:
    """Build stable, grounded proposition views for semantic recall.

    This layer does not decide support/contradiction and does not depend on the
    current request text. It only verbalizes observable old/new text, path, edit
    operation, and generic document-quality signals so abstract review requests
    can be matched to evidence without hard location anchors.
    """

    old_text = normalize_text(evidence_unit.old_text)
    new_text = normalize_text(evidence_unit.new_text)
    edit_type = normalize_text(evidence_unit.edit_type).lower()
    alignment_type = normalize_text(evidence_unit.alignment_type).lower()
    path_text = _path_text(evidence_unit)

    propositions: list[EvidenceProposition] = []

    if old_text and new_text and old_text != new_text:
        propositions.append(
            EvidenceProposition(
                kind="old_to_new_change",
                text=_join_parts(
                    [
                        _ZH_EVIDENCE,
                        evidence_unit.evidence_id,
                        alignment_type,
                        edit_type,
                        _ZH_CHANGED_FROM_TO,
                        f"old: {_clip(old_text)}",
                        f"new: {_clip(new_text)}",
                    ]
                ),
                grounded_quote=new_text,
            )
        )
    elif old_text and new_text:
        propositions.append(
            EvidenceProposition(
                kind="unchanged_state",
                text=_join_parts(
                    [
                        _ZH_EVIDENCE,
                        evidence_unit.evidence_id,
                        alignment_type,
                        edit_type,
                        _ZH_UNCHANGED,
                        _ZH_AFTER_STATE,
                        _clip(new_text),
                    ]
                ),
                grounded_quote=new_text,
            )
        )
    elif new_text:
        propositions.append(
            EvidenceProposition(
                kind="addition_state",
                text=_join_parts(
                    [
                        _ZH_EVIDENCE,
                        evidence_unit.evidence_id,
                        alignment_type,
                        edit_type,
                        _ZH_ADDED,
                        _ZH_AFTER_STATE,
                        _clip(new_text),
                    ]
                ),
                grounded_quote=new_text,
            )
        )
    elif old_text:
        propositions.append(
            EvidenceProposition(
                kind="deletion_state",
                text=_join_parts(
                    [
                        _ZH_EVIDENCE,
                        evidence_unit.evidence_id,
                        alignment_type,
                        edit_type,
                        _ZH_DELETED,
                        _ZH_BEFORE_STATE,
                        _clip(old_text),
                    ]
                ),
                grounded_quote=old_text,
            )
        )

    if new_text:
        propositions.append(
            EvidenceProposition(
                kind="post_revision_state",
                text=_join_parts([_ZH_EVIDENCE, evidence_unit.evidence_id, _ZH_AFTER_STATE, _clip(new_text)]),
                grounded_quote=new_text,
            )
        )
    elif old_text:
        propositions.append(
            EvidenceProposition(
                kind="pre_revision_only_state",
                text=_join_parts([_ZH_EVIDENCE, evidence_unit.evidence_id, _ZH_BEFORE_STATE, _clip(old_text)]),
                grounded_quote=old_text,
            )
        )

    if path_text:
        propositions.append(
            EvidenceProposition(
                kind="location_context",
                text=_join_parts([_ZH_EVIDENCE, evidence_unit.evidence_id, _ZH_LOCATION, path_text]),
                grounded_quote=path_text,
            )
        )

    signal_text = evidence_signal_profile(evidence_unit)
    if signal_text:
        propositions.append(
            EvidenceProposition(
                kind="text_signal_profile",
                text=signal_text,
                grounded_quote=_clip(new_text or old_text, limit=180),
            )
        )

    return _dedupe_propositions(propositions)


def evidence_signal_profile(evidence_unit: EvidenceUnit) -> str:
    old_text = normalize_text(evidence_unit.old_text)
    new_text = normalize_text(evidence_unit.new_text)
    path_text = _path_text(evidence_unit)
    observed_text = normalize_text(" ".join([new_text, old_text, path_text]))
    if not observed_text:
        return ""

    salient_terms = _salient_terms(observed_text)
    if not salient_terms:
        return ""
    return _join_parts(
        [
            _ZH_TEXT_SIGNAL,
            evidence_unit.evidence_id,
            "salient:",
            " ".join(salient_terms),
        ]
    )


def _salient_terms(text: str) -> list[str]:
    terms: list[str] = []
    terms.extend(re.findall(r"[A-Za-z][A-Za-z0-9_\-/]{1,}", text))
    terms.extend(re.findall(r"\b\d+(?:\.\d+)?%?\b", text))
    terms.extend(re.findall(r"[\u03b1-\u03c9\u0391-\u03a9][_\u2080-\u2089A-Za-z0-9]*", text))
    terms.extend(re.findall(r"[\u4e00-\u9fff]{2,12}", text))
    terms.extend(re.findall(r"[\"'`]\s*([^\"'`]{2,80})\s*[\"'`]", text))
    cleaned: list[str] = []
    for term in terms:
        item = normalize_text(term).strip("()[]{}<>.,;:!? \t\r\n")
        if not item:
            continue
        if len(item) > 40:
            item = item[:40]
        cleaned.append(item)
    return unique_keep_order(cleaned)[:28]


def _path_text(evidence_unit: EvidenceUnit) -> str:
    return normalize_text(" > ".join(unique_keep_order([*evidence_unit.old_path, *evidence_unit.new_path])))


def _clip(text: str, *, limit: int = 280) -> str:
    clean = normalize_text(text)
    if len(clean) <= limit:
        return clean
    return clean[:limit].rstrip() + "..."


def _join_parts(parts: list[object]) -> str:
    return normalize_text(" ".join(str(part or "") for part in parts if normalize_text(part)))


def _dedupe_propositions(propositions: list[EvidenceProposition]) -> list[EvidenceProposition]:
    out: list[EvidenceProposition] = []
    seen: set[tuple[str, str]] = set()
    for item in propositions:
        clean = normalize_text(item.text)
        if not clean:
            continue
        key = (item.kind, clean)
        if key in seen:
            continue
        out.append(EvidenceProposition(kind=item.kind, text=clean, grounded_quote=normalize_text(item.grounded_quote)))
        seen.add(key)
    return out
