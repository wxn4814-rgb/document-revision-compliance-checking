from __future__ import annotations

from typing import Iterable, List
import re

from .schemas import ComplianceCheckConfig, ComplianceProfile, Obligation

try:
    from models import RequestUnit
except Exception:  # pragma: no cover
    from ..models import RequestUnit  # type: ignore


_STOPWORDS_ZH = {
    "作者", "需要", "应该", "可以", "以及", "进行", "对于", "一个", "一些", "没有", "存在", "部分", "这个", "那个",
    "更加", "进一步", "相关", "其中", "由于", "因此", "然而", "此外", "但是", "同时", "建议", "说明", "解释", "讨论",
}
_STOPWORDS_EN = {
    "the", "and", "for", "with", "that", "this", "those", "these", "should", "need", "needs", "more",
    "discussion", "explanation", "clarify", "revise", "update", "author", "authors", "paper", "figure", "table",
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

    phrases: List[str] = []
    parts = re.split(r"[；;。！？!?，,、\n]+", norm)
    for part in parts:
        part = part.strip(" :：-—")
        if not part:
            continue
        if len(part) <= 2:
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
            # 面向中文短语做轻量子串展开，提高“定义/解释/图例/颜色含义”等语义方面的泛化性
            max_n = min(4, len(tok))
            min_n = 2
            for n in range(max_n, min_n - 1, -1):
                for i in range(0, len(tok) - n + 1):
                    sub = tok[i:i+n]
                    if sub in _STOPWORDS_ZH:
                        continue
                    toks.append(sub)
        if len(toks) >= limit * 5:
            break
    return _uniq_keep_order(toks)[:limit]


class ObligationBuilder:
    def __init__(self, config: ComplianceCheckConfig | None = None):
        self.config = config or ComplianceCheckConfig()

    def build(self, request_unit: RequestUnit, profile: ComplianceProfile) -> List[Obligation]:
        obligations: List[Obligation] = []

        target_values = _uniq_keep_order(
            [request_unit.target_entity] + list(request_unit.explicit_refs) + list(request_unit.topic_refs)
        )
        obligations.append(Obligation(
            obligation_id=f"{request_unit.id}:target",
            obligation_type="target_anchor",
            description=f"命中请求目标：{request_unit.target_entity or request_unit.request_text}",
            weight=self.config.target_weight,
            expected_values=target_values,
            required=True,
            notes=[f"target_kind={request_unit.target_kind}"]
        ))

        location_values = self._build_location_values(request_unit)
        if location_values:
            obligations.append(Obligation(
                obligation_id=f"{request_unit.id}:location",
                obligation_type="location_anchor",
                description="命中请求的结构位置或显式定位对象",
                weight=self.config.location_weight,
                expected_values=location_values,
                required=request_unit.target_location != "全局",
                notes=[f"target_location={request_unit.target_location}"]
            ))

        if profile.candidate_diff_ops:
            obligations.append(Obligation(
                obligation_id=f"{request_unit.id}:edit",
                obligation_type="edit_intent",
                description=f"修改类型与请求意图一致：{request_unit.action_demand}",
                weight=self.config.edit_weight,
                expected_values=list(profile.candidate_diff_ops),
                required=True,
            ))

        if profile.candidate_modalities:
            obligations.append(Obligation(
                obligation_id=f"{request_unit.id}:modality",
                obligation_type="modality_expectation",
                description=f"证据模态符合预期：{','.join(profile.candidate_modalities)}",
                weight=self.config.modality_weight,
                expected_values=list(profile.candidate_modalities),
                required=False,
            ))

        semantic_phrases = self._build_semantic_aspects(request_unit, profile.semantic_aspect_limit)
        for idx, phrase in enumerate(semantic_phrases, start=1):
            obligations.append(Obligation(
                obligation_id=f"{request_unit.id}:semantic:{idx}",
                obligation_type="semantic_aspect",
                description=f"覆盖关键语义方面：{phrase}",
                weight=self.config.semantic_weight,
                expected_values=_uniq_keep_order([phrase] + _extract_terms(phrase, self.config.semantic_phrase_limit)),
                required=False,
                notes=["derived_from_issue_or_reason"],
            ))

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
