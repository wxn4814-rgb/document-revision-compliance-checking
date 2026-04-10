from __future__ import annotations

from typing import Iterable, List
import re

from .schemas import ComplianceCheckConfig, ComplianceProfile, Obligation

try:
    from models import RequestUnit
except Exception:  # pragma: no cover
    from ..models import RequestUnit  # type: ignore


_STOPWORDS_ZH = {
    "作者", "需要", "应该", "可以", "以及", "进行", "对于", "一个", "一些", "没有", "存在", "部分",
    "这个", "那个", "更加", "进一步", "相关", "其中", "由于", "因此", "但是", "同时", "建议",
    "说明", "解释", "讨论",
}
_STOPWORDS_EN = {
    "the", "and", "for", "with", "that", "this", "those", "these", "should", "need", "needs", "more",
    "discussion", "explanation", "clarify", "revise", "update", "author", "authors", "paper", "figure", "table",
}
_QUOTE_PATTERNS = [
    r'"([^"\n]{1,160})"',
    r"'([^'\n]{1,160})'",
    "\u201c([^\u201c\u201d\n]{1,160})\u201d",
    "\u2018([^\u2018\u2019\n]{1,160})\u2019",
    "\u300c([^\u300c\u300d\n]{1,160})\u300d",
    "\u300e([^\u300e\u300f\n]{1,160})\u300f",
]
_CITATION_TERMS = {
    "\u6587\u732e",
    "\u5f15\u7528",
    "\u53c2\u8003\u6587\u732e",
    "\u4f9d\u636e",
    "citation",
    "citations",
    "reference",
    "references",
    "cite",
    "cited",
}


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


def _extract_phrases(text: str, limit: int) -> List[str]:
    norm = _norm(text)
    if not norm:
        return []

    norm = re.sub(r"^(请|请在|请于|建议|需要|需|应|应该)\s*", "", norm)
    norm = re.sub(r"(例如|比如|并说明|并请|并|并且|以及|同时|是否|尤其是)", "；", norm)
    phrases: List[str] = []
    parts = re.split(r"[，。！？；：\n]+", norm)
    for part in parts:
        part = part.strip(" :;,.!?")
        if not part or len(part) <= 2:
            continue
        phrases.append(part)
        if len(phrases) >= limit:
            break
    return _uniq_keep_order(phrases)


def _extract_terms(text: str, limit: int) -> List[str]:
    toks: List[str] = []
    norm = _norm(text)
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9_\-.]{1,}|\d+(?:\.\d+)*|[\u4e00-\u9fff]{2,16}", norm):
        tok = m.group(0)
        low = tok.lower()
        if tok in _STOPWORDS_ZH or low in _STOPWORDS_EN:
            continue
        toks.append(tok)
        if re.fullmatch(r"[\u4e00-\u9fff]{4,16}", tok):
            for n in range(min(4, len(tok)), 1, -1):
                for i in range(0, len(tok) - n + 1):
                    sub = tok[i:i + n]
                    if sub in _STOPWORDS_ZH:
                        continue
                    toks.append(sub)
        if len(toks) >= limit * 5:
            break
    return _uniq_keep_order(toks)[:limit]


def _extract_quoted_terms(*texts: str) -> List[str]:
    out: List[str] = []
    for text in texts:
        raw = str(text or "")
        for pattern in _QUOTE_PATTERNS:
            out.extend(match.strip() for match in re.findall(pattern, raw))
    return _uniq_keep_order(out)


def _is_phrase_sensitive_request(request_unit: RequestUnit) -> bool:
    return (
        request_unit.target_kind in {"language", "section", "line"}
        or request_unit.action_demand in {"\u4fee\u6b63", "\u5220\u9664", "\u6821\u5bf9"}
    )


def _is_citation_request(request_unit: RequestUnit) -> bool:
    hay = _norm(
        " ".join(
            [
                request_unit.request_text,
                request_unit.target_entity,
                " ".join(request_unit.topic_refs),
                request_unit.expected_evidence_type,
            ]
        )
    ).lower()
    if request_unit.target_kind == "related_work":
        return True
    if request_unit.action_demand not in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1"}:
        return False
    return any(term.lower() in hay for term in _CITATION_TERMS if term not in {"\u5f15\u7528", "reference", "references"})


class ObligationBuilder:
    def __init__(self, config: ComplianceCheckConfig | None = None):
        self.config = config or ComplianceCheckConfig()

    def build(self, request_unit: RequestUnit, profile: ComplianceProfile) -> List[Obligation]:
        obligations: List[Obligation] = []
        citation_request = _is_citation_request(request_unit)

        target_values = _uniq_keep_order(
            [request_unit.target_entity] + list(request_unit.explicit_refs) + list(request_unit.topic_refs)
        )
        obligations.append(
            Obligation(
                obligation_id=f"{request_unit.id}:target",
                obligation_type="target_anchor",
                description=f"Hit the request target: {request_unit.target_entity or request_unit.request_text}",
                weight=self.config.target_weight,
                expected_values=target_values,
                required=True,
                notes=[f"target_kind={request_unit.target_kind}"],
            )
        )

        location_values = [] if (citation_request or request_unit.target_kind == "section") else self._build_location_values(request_unit)
        if location_values:
            obligations.append(
                Obligation(
                    obligation_id=f"{request_unit.id}:location",
                    obligation_type="location_anchor",
                    description="Hit the structural location or explicit locator of the request",
                    weight=self.config.location_weight,
                    expected_values=location_values,
                    required=(request_unit.target_location != "\u5168\u5c40" and not citation_request),
                    notes=[f"target_location={request_unit.target_location}"],
                )
            )
        locator_values = [] if citation_request else self._build_explicit_locator_values(request_unit)
        for idx, locator in enumerate(locator_values, start=1):
            obligations.append(
                Obligation(
                    obligation_id=f"{request_unit.id}:location_ref:{idx}",
                    obligation_type="location_anchor",
                    description=f"Hit explicit locator {locator}",
                    weight=self.config.location_weight,
                    expected_values=[locator],
                    required=True,
                    notes=["explicit_locator_guard"],
                )
            )

        if profile.candidate_diff_ops:
            obligations.append(
                Obligation(
                    obligation_id=f"{request_unit.id}:edit",
                    obligation_type="edit_intent",
                    description=f"Edit operation matches the request intent: {request_unit.action_demand}",
                    weight=self.config.edit_weight,
                    expected_values=list(profile.candidate_diff_ops),
                    required=True,
                )
            )

        if profile.candidate_modalities:
            obligations.append(
                Obligation(
                    obligation_id=f"{request_unit.id}:modality",
                    obligation_type="modality_expectation",
                    description=f"Evidence modality matches the expected set: {','.join(profile.candidate_modalities)}",
                    weight=self.config.modality_weight,
                    expected_values=list(profile.candidate_modalities),
                    required=False,
                )
            )

        phrase_targets = self._build_phrase_targets(request_unit)
        semantic_phrases = self._build_semantic_aspects(request_unit, profile.semantic_aspect_limit)
        for idx, phrase in enumerate(semantic_phrases, start=1):
            obligations.append(
                Obligation(
                    obligation_id=f"{request_unit.id}:semantic:{idx}",
                    obligation_type="semantic_aspect",
                    description=f"Cover the semantic aspect: {phrase}",
                    weight=self.config.semantic_weight,
                    expected_values=_uniq_keep_order([phrase] + _extract_terms(phrase, self.config.semantic_phrase_limit)),
                    required=(
                        idx == 1
                        and not phrase_targets
                        and not citation_request
                        and request_unit.action_demand in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1", "\u6bd4\u8f83"}
                    ),
                    notes=["derived_from_issue_or_reason"],
                )
            )

        if phrase_targets and _is_phrase_sensitive_request(request_unit):
            obligations.append(
                Obligation(
                    obligation_id=f"{request_unit.id}:phrase",
                    obligation_type="phrase_change",
                    description="Local phrase target should be directly edited",
                    weight=self.config.edit_weight,
                    expected_values=phrase_targets,
                    required=True,
                    notes=["exact_or_near_exact_phrase_guard"],
                )
            )

        if citation_request:
            obligations.append(
                Obligation(
                    obligation_id=f"{request_unit.id}:citation",
                    obligation_type="citation_signal",
                    description="Citation or reference signal should be added near the target statement",
                    weight=self.config.semantic_weight,
                    expected_values=_uniq_keep_order(
                        _extract_quoted_terms(request_unit.request_text, request_unit.target_entity)
                        + list(request_unit.explicit_refs)
                        + list(request_unit.topic_refs)
                    ),
                    required=True,
                    notes=["citation_aware_guard"],
                )
            )

        return obligations

    def _build_location_values(self, ru: RequestUnit) -> List[str]:
        vals: List[str] = []
        vals.extend([loc.locator_text for loc in ru.explicit_locators])
        if ru.heading_hint:
            vals.append(ru.heading_hint)
        if ru.primary_block_index is not None:
            vals.append(f"block:{ru.primary_block_index}")
        if ru.block_span is not None:
            vals.append(f"block_span:{ru.block_span[0]}-{ru.block_span[1]}")
        if ru.paragraph_span is not None:
            vals.append(f"paragraph_span:{ru.paragraph_span[0]}-{ru.paragraph_span[1]}")
        return _uniq_keep_order(vals)

    def _build_semantic_aspects(self, ru: RequestUnit, limit: int) -> List[str]:
        phrases: List[str] = []
        for src in (ru.issue_texts, ru.reason_texts):
            for text in src:
                phrases.extend(_extract_phrases(text, limit=limit))
                if len(phrases) >= limit:
                    break
            if len(phrases) >= limit:
                break

        if not phrases and ru.evidence_hint:
            phrases.extend(_extract_phrases(ru.evidence_hint, limit=limit))
        if not phrases and ru.request_text:
            phrases.extend(_extract_phrases(ru.request_text, limit=limit))

        return _uniq_keep_order(phrases)[:limit]

    def _build_phrase_targets(self, ru: RequestUnit) -> List[str]:
        return _extract_quoted_terms(ru.request_text, ru.target_entity, ru.evidence_hint)

    def _build_explicit_locator_values(self, ru: RequestUnit) -> List[str]:
        vals = [loc.locator_text for loc in ru.explicit_locators if loc.locator_text]
        vals.extend(ref for ref in ru.explicit_refs if ref)
        # Avoid exploding global/body locators into hard constraints.
        cleaned = [val for val in _uniq_keep_order(vals) if val not in {"\u5168\u6587", "\u6b63\u6587"}]
        return cleaned[:3]
