from __future__ import annotations

from typing import Dict, Iterable, List, Sequence
import difflib
import re

from .schemas import CandidateEvidence, ComplianceProfile, EvidenceRecord, Obligation

try:
    from models import RequestUnit
except Exception:  # pragma: no cover
    from ..models import RequestUnit  # type: ignore


_QUOTE_PATTERNS = [
    r'"([^"\n]{1,160})"',
    r"'([^'\n]{1,160})'",
    "\u201c([^\u201c\u201d\n]{1,160})\u201d",
    "\u2018([^\u2018\u2019\n]{1,160})\u2019",
    "\u300c([^\u300c\u300d\n]{1,160})\u300d",
    "\u300e([^\u300e\u300f\n]{1,160})\u300f",
]
_CITATION_PATTERNS = [
    r"\[\d+(?:\s*[-,]\s*\d+)*\]",
    r"\([A-Z][A-Za-z]+(?:\s+et\s+al\.)?(?:\s+and\s+[A-Z][A-Za-z]+)?,\s*(?:19|20)\d{2}[a-z]?\)",
    r"\bdoi\s*:",
]


def _norm(text: str) -> str:
    return " ".join(str(text or "").replace("\u3000", " ").split()).strip().lower()


def _contains_any(haystack: str, needles: Sequence[str]) -> bool:
    norm_hay = _norm(haystack)
    return any(_norm(n) and _norm(n) in norm_hay for n in needles)


def _contains_locator_strict(haystack: str, locator: str) -> bool:
    hay = _norm(haystack)
    loc = _norm(locator)
    if not hay or not loc:
        return False
    numeric = re.search(r"\d+(?:\.\d+)*", loc)
    if numeric:
        pattern = rf"(?<![\d.]){re.escape(numeric.group(0))}(?![\d.])"
        return re.search(pattern, hay) is not None
    return loc in hay


def _structural_hay(ev: EvidenceRecord) -> str:
    return " ".join(
        x for x in [
            ev.section_title_old,
            ev.section_title_new,
            " ".join(ev.heading_path_old),
            " ".join(ev.heading_path_new),
            " ".join(ev.explicit_refs),
        ] if x
    ).strip()


def _jaccard_terms(a: Iterable[str], b: Iterable[str]) -> float:
    sa = {_norm(x) for x in a if _norm(x)}
    sb = {_norm(x) for x in b if _norm(x)}
    if not sa and not sb:
        return 0.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def _span_overlap(a, b) -> float:
    if not a or not b:
        return 0.0
    a0, a1 = a
    b0, b1 = b
    inter = max(0, min(a1, b1) - max(a0, b0) + 1)
    union = max(a1, b1) - min(a0, b0) + 1
    return inter / union if union > 0 else 0.0


def _char_ngram_overlap(a: str, b: str, n: int = 2) -> float:
    a = _norm(a).replace(" ", "")
    b = _norm(b).replace(" ", "")
    if len(a) < n or len(b) < n:
        return 0.0
    sa = {a[i:i + n] for i in range(len(a) - n + 1)}
    sb = {b[i:i + n] for i in range(len(b) - n + 1)}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def _semantic_alias_score(expected_values: Sequence[str], hay: str) -> float:
    groups = [
        {"\u89e3\u91ca", "\u8bf4\u660e", "\u5b9a\u4e49", "\u542b\u4e49", "\u8868\u793a", "\u4ee3\u8868", "meaning"},
        {"\u8865\u5145", "\u65b0\u589e", "\u589e\u52a0", "\u52a0\u5165", "add"},
        {"\u8ba8\u8bba", "\u5206\u6790", "\u539f\u56e0", "\u5f52\u56e0", "\u5bf9\u7167", "\u6bd4\u8f83"},
        {"\u56fe\u4f8b", "\u56fe\u6ce8", "\u8868\u6ce8", "\u989c\u8272", "caption", "legend"},
        {"\u5f15\u7528", "\u6587\u732e", "\u53c2\u8003\u6587\u732e", "citation", "reference"},
    ]
    norm_vals = [_norm(v) for v in expected_values if _norm(v)]
    norm_hay = _norm(hay)
    best = 0.0
    for group in groups:
        val_hit = any(any(g in v for g in group) for v in norm_vals)
        hay_hit = any(g in norm_hay for g in group)
        if val_hit and hay_hit:
            best = max(best, 0.65)
    return best


def _extract_quoted_terms(*texts: str) -> List[str]:
    out: List[str] = []
    for text in texts:
        raw = str(text or "")
        for pattern in _QUOTE_PATTERNS:
            out.extend(match.strip() for match in re.findall(pattern, raw))
    return [term for term in dict.fromkeys(out) if _norm(term)]


def _extract_symbol_terms(*texts: str) -> List[str]:
    out: List[str] = []
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(?:[A-Za-z\u0370-\u03ff](?:[A-Za-z0-9_\u0370-\u03ff]{0,6})?)(?![A-Za-z0-9_])"
    )
    for text in texts:
        for token in pattern.findall(text or ""):
            norm = _norm(token)
            if not norm:
                continue
            if len(norm) == 1 and norm not in {"x", "y", "z", "p", "q", "k", "t", "n"}:
                continue
            out.append(token)
    return [term for term in dict.fromkeys(out) if _norm(term)]


def _extract_focus_terms(ru: RequestUnit) -> List[str]:
    out: List[str] = []
    out.extend(_extract_quoted_terms(ru.request_text, ru.target_entity, ru.evidence_hint))
    out.extend(_extract_symbol_terms(ru.request_text, ru.target_entity, *ru.topic_refs))
    out.extend(term for term in ru.topic_refs if term and len(term) <= 24)
    return [term for term in dict.fromkeys(out) if _norm(term)]


def _local_text(ev: EvidenceRecord) -> str:
    return " ".join(x for x in [ev.old_text, ev.new_text, ev.section_title_old, ev.section_title_new] if x).strip()


def _content_text(ev: EvidenceRecord) -> str:
    if ev.alignment_level == "section":
        return " ".join(x for x in [ev.old_text, ev.new_text, ev.section_title_old, ev.section_title_new] if x).strip()
    return " ".join(x for x in [ev.old_text, ev.new_text] if x).strip()


def _precise_target_hay(ru: RequestUnit, ev: EvidenceRecord) -> str:
    if ru.target_kind == "section" and ev.alignment_level != "section":
        return _content_text(ev)
    return _local_text(ev)


def _surface_terms(text: str) -> List[str]:
    return [m.group(0) for m in re.finditer(r"[A-Za-z][A-Za-z0-9_\-.]{1,}|\d+(?:\.\d+)*|[\u4e00-\u9fff]{2,16}", text or "")]


def _focus_overlap(ru: RequestUnit, ev: EvidenceRecord) -> float:
    terms = _extract_focus_terms(ru)
    if not terms:
        return 0.0
    hay = _norm(_local_text(ev))
    if not hay:
        return 0.0
    hits = sum(1 for term in terms if _norm(term) in hay)
    return hits / max(1, len(terms))


def _phrase_sensitive_request(ru: RequestUnit) -> bool:
    return ru.target_kind in {"language", "section", "line"} or ru.action_demand in {
        "\u4fee\u6b63",
        "\u5220\u9664",
        "\u6821\u5bf9",
    }


def _citation_request(ru: RequestUnit) -> bool:
    hay = _norm(
        " ".join([ru.request_text, ru.target_entity, " ".join(ru.topic_refs), ru.expected_evidence_type])
    )
    if ru.target_kind == "related_work":
        return True
    if ru.action_demand not in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1"}:
        return False
    for term in (
        "\u6587\u732e",
        "\u53c2\u8003\u6587\u732e",
        "\u4f9d\u636e",
        "citation",
        "citations",
        "cite",
        "cited",
    ):
        if _norm(term) in hay:
            return True
    return False


def _strip_citation_markers(text: str) -> str:
    raw = str(text or "")
    for pattern in _CITATION_PATTERNS:
        raw = re.sub(pattern, " ", raw)
    raw = re.sub(r"\b(?:19|20)\d{2}\b", " ", raw)
    return raw


def _canonical_phrase(text: str) -> str:
    text = _strip_citation_markers(text)
    text = _norm(text)
    text = re.sub(r"[\s,.;:!?()\[\]{}<>\"'“”‘’\-_/\\，。！？；：（）【】《》]+", "", text)
    return text


def _partial_ratio(shorter: str, longer: str) -> float:
    if not shorter or not longer:
        return 0.0
    if len(shorter) > len(longer):
        shorter, longer = longer, shorter
    matcher = difflib.SequenceMatcher(None, shorter, longer)
    best = 0.0
    for block in matcher.get_matching_blocks():
        start = max(0, block[1] - block[0])
        window = longer[start:start + len(shorter) + 8]
        if not window:
            continue
        best = max(best, difflib.SequenceMatcher(None, shorter, window).ratio())
    return best


def _phrase_present(text: str, phrase: str) -> bool:
    target = _canonical_phrase(phrase)
    raw = str(text or "")
    if not raw or not target:
        return False
    segments = [raw]
    segments.extend(seg for seg in re.split(r"[，。！？；:\n]+", raw) if seg.strip())
    for segment in segments:
        cand = _canonical_phrase(segment)
        if not cand:
            continue
        if target in cand:
            return True
        shorter = min(len(target), len(cand))
        if shorter >= 8:
            longer = max(len(target), len(cand))
            if longer > max(24, int(shorter * 2.2)):
                continue
            ngram = _char_ngram_overlap(target, cand, n=2)
            ratio = difflib.SequenceMatcher(None, target, cand).ratio()
            partial = _partial_ratio(target, cand)
            if ratio >= 0.84 or (ratio >= 0.76 and ngram >= 0.72) or (partial >= 0.82 and ngram >= 0.45):
                return True
    return False


def _definition_cue_score(ru: RequestUnit, ev: EvidenceRecord) -> float:
    if ru.target_kind != "equation":
        return 0.0
    raw_hay = _local_text(ev)
    hay = _norm(raw_hay)
    if not hay or not raw_hay:
        return 0.0
    symbol_terms = _extract_symbol_terms(ru.target_entity, ru.request_text, *ru.topic_refs)
    if not symbol_terms:
        return 0.0
    raw_lower = raw_hay.lower()
    patterns = []
    for term in symbol_terms:
        esc = re.escape(term.lower())
        patterns.extend([
            rf"(?:where|其中)?\s*{esc}\s*(?:为|是|表示|指|means|denotes|represents)",
            rf"(?:input variable|variable|\u8f93\u5165\u53d8\u91cf|\u53d8\u91cf)\s*{esc}",
            rf"{esc}\s*(?:的)?(?:\u542b\u4e49|\u5b9a\u4e49|\u8bf4\u660e|meaning)",
        ])
    if any(re.search(pattern, raw_lower) for pattern in patterns):
        return 1.0
    symbol_hit = any(_norm(term) in hay for term in symbol_terms)
    if not symbol_hit:
        return 0.0
    cues = [
        "\u542b\u4e49", "\u8bf4\u660e", "\u5b9a\u4e49", "\u8868\u793a", "\u6307",
        "\u8f93\u5165\u53d8\u91cf", "\u53d8\u91cf", "denote", "denotes", "represent",
        "represents", "meaning", "input variable",
    ]
    cue_hit = any(_norm(cue) in hay for cue in cues)
    return 0.45 if cue_hit else 0.0


def _phrase_change_score(values: Sequence[str], ev: EvidenceRecord) -> float:
    if not values:
        return 0.0
    old_hay = _norm(" ".join(x for x in [ev.old_text, ev.section_title_old] if x))
    new_hay = _norm(" ".join(x for x in [ev.new_text, ev.section_title_new] if x))
    if not old_hay and not new_hay:
        return 0.0

    changed = 0
    any_seen = False
    for value in values:
        if not _norm(value):
            continue
        old_has = _phrase_present(old_hay, value)
        new_has = _phrase_present(new_hay, value)
        any_seen = any_seen or old_has or new_has
        if old_has != new_has:
            changed += 1

    if changed > 0:
        return min(1.0, 0.78 + 0.22 * (changed / max(1, len(values))))
    if any_seen:
        return 0.15
    return 0.0


def _citation_marker_count(text: str) -> int:
    raw = str(text or "")
    matches = set()
    for pattern in _CITATION_PATTERNS:
        matches.update(re.findall(pattern, raw))
    matches.update(re.findall(r"\b(?:19|20)\d{2}\b", raw))
    return len(matches)


def _citation_change_score(ru: RequestUnit, ev: EvidenceRecord) -> float:
    old_count = _citation_marker_count(ev.old_text)
    new_count = _citation_marker_count(ev.new_text)
    delta = new_count - old_count
    if delta <= 0:
        return 0.0

    base = min(1.0, 0.76 + 0.12 * min(delta, 2))
    precise_terms = _extract_quoted_terms(ru.request_text, ru.target_entity)
    if precise_terms and _contains_any(_local_text(ev), precise_terms):
        return min(1.0, base + 0.12)
    if ru.explicit_refs and _contains_any(ev.combined_text(), ru.explicit_refs):
        return min(1.0, base + 0.06)
    return base


def _request_evidence_prior(ru: RequestUnit, ev: EvidenceRecord, phrase_support: float, citation_support: float) -> float:
    prior = 0.0
    if ru.target_kind == "section":
        if ev.alignment_level == "section" and ev.edit_op in {"renamed", "rewrite", "moved"}:
            prior += 0.16
        elif ev.alignment_level != "section" and ev.edit_op == "match":
            prior -= 0.12
    if ru.target_kind in {"language", "line"} or ru.action_demand in {"\u4fee\u6b63", "\u5220\u9664", "\u6821\u5bf9"}:
        if ev.alignment_level == "span":
            prior += 0.05
        if ev.alignment_level == "block" and phrase_support < 0.55:
            prior -= 0.08
        if ev.edit_op == "match" and phrase_support < 0.55:
            prior -= 0.14
    if _citation_request(ru):
        if citation_support >= 0.55:
            prior += 0.10
        elif ev.edit_op == "match":
            prior -= 0.08
        if ev.alignment_level == "span":
            prior += 0.04
    if ru.target_kind == "equation" and ev.alignment_level == "span":
        prior += 0.04
    return prior


class EvidenceRetriever:
    def retrieve(
        self,
        request_unit: RequestUnit,
        profile: ComplianceProfile,
        obligations: Sequence[Obligation],
        evidence_pool: Sequence[EvidenceRecord],
        limit: int,
    ) -> List[CandidateEvidence]:
        candidates: List[CandidateEvidence] = []
        phrase_ob_ids = [ob.obligation_id for ob in obligations if ob.obligation_type == "phrase_change"]
        citation_ob_ids = [ob.obligation_id for ob in obligations if ob.obligation_type == "citation_signal"]

        for ev in evidence_pool:
            comps = self._component_scores(request_unit, profile, obligations, ev)
            obligation_scores = {
                ob.obligation_id: self._obligation_match_score(ob, request_unit, ev)
                for ob in obligations
            }
            phrase_support = max((obligation_scores.get(ob_id, 0.0) for ob_id in phrase_ob_ids), default=0.0)
            citation_support = max((obligation_scores.get(ob_id, 0.0) for ob_id in citation_ob_ids), default=0.0)
            focus_support = _focus_overlap(request_unit, ev)

            total = (
                0.30 * comps["target"]
                + 0.22 * comps["location"]
                + 0.18 * comps["edit"]
                + 0.10 * comps["modality"]
                + 0.20 * comps["semantic"]
            )
            total += 0.08 * focus_support
            total += 0.12 * phrase_support
            total += 0.12 * citation_support
            total += 0.10 * _definition_cue_score(request_unit, ev)
            total += 0.05 * max(0.0, min(1.0, ev.score))
            total += 0.03 if ev.strength == "strong" else (0.01 if ev.strength == "medium" else 0.0)
            total += _request_evidence_prior(request_unit, ev, phrase_support, citation_support)
            semantic_support = max(
                (
                    score
                    for ob_id, score in obligation_scores.items()
                    if ":semantic:" in ob_id
                ),
                default=0.0,
            )

            if phrase_ob_ids and _phrase_sensitive_request(request_unit) and phrase_support < 0.45:
                total -= 0.18
            if citation_ob_ids and _citation_request(request_unit) and citation_support < 0.45:
                total -= 0.18
            if (
                request_unit.action_demand in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1", "\u6bd4\u8f83"}
                and semantic_support < 0.35
                and phrase_support < 0.45
                and citation_support < 0.45
            ):
                total -= 0.16
            if (
                request_unit.action_demand in {"\u8865\u5145", "\u6f84\u6e05", "\u8bba\u8bc1", "\u6bd4\u8f83"}
                and focus_support < 0.20
                and phrase_support < 0.45
                and citation_support < 0.45
            ):
                total -= 0.14

            matched_ids = [ob_id for ob_id, sc in obligation_scores.items() if sc >= 0.45]
            candidates.append(
                CandidateEvidence(
                    evidence=ev,
                    retrieval_score=round(max(0.0, min(1.0, total)), 6),
                    component_scores=comps,
                    obligation_scores=obligation_scores,
                    matched_obligation_ids=matched_ids,
                    notes=[
                        f"focus={focus_support:.3f}",
                        f"phrase={phrase_support:.3f}",
                        f"citation={citation_support:.3f}",
                    ],
                )
            )

        candidates.sort(key=lambda x: (x.retrieval_score, x.evidence.score, x.evidence.confidence), reverse=True)
        return candidates[:limit]

    def _component_scores(
        self,
        ru: RequestUnit,
        profile: ComplianceProfile,
        obligations: Sequence[Obligation],
        ev: EvidenceRecord,
    ) -> Dict[str, float]:
        return {
            "target": self._target_score(ru, ev),
            "location": self._location_score(ru, ev),
            "edit": self._edit_score(profile, ev),
            "modality": self._modality_score(profile, ev),
            "semantic": self._semantic_score(obligations, ru, ev),
        }

    def _target_score(self, ru: RequestUnit, ev: EvidenceRecord) -> float:
        target_values = [ru.target_entity] + list(ru.explicit_refs) + list(ru.topic_refs)
        target_values = [x for x in target_values if x]
        hay = ev.combined_text()
        local_hay = _local_text(ev)

        precise_terms = _extract_quoted_terms(ru.target_entity, ru.request_text)
        if precise_terms:
            precise_hay = _precise_target_hay(ru, ev)
            if any(_phrase_present(precise_hay, term) for term in precise_terms):
                return max(0.95, 0.95 + 0.05 * _focus_overlap(ru, ev))
            if ru.action_demand in {"\u4fee\u6b63", "\u5220\u9664", "\u6821\u5bf9"} or ru.target_kind in {"language", "section"}:
                return 0.0

        base = 0.15
        if ru.explicit_refs and _contains_any(hay, ru.explicit_refs):
            base = max(base, 1.0)
        if ru.target_entity and _contains_any(hay, [ru.target_entity]):
            base = max(base, 0.92)
        if ru.topic_refs and _contains_any(hay, ru.topic_refs):
            base = max(base, 0.72)

        sim = _jaccard_terms(target_values, ev.explicit_refs + ev.topic_refs + ev.keywords)
        if sim > 0:
            base = max(base, min(0.75, 0.45 + 0.35 * sim))

        focus_support = _focus_overlap(ru, ev)
        if focus_support > 0:
            base = max(base, min(1.0, 0.42 + 0.56 * focus_support))

        symbol_terms = _extract_symbol_terms(ru.target_entity, ru.request_text, *ru.topic_refs)
        if ru.target_kind == "equation" and symbol_terms:
            cue_score = _definition_cue_score(ru, ev)
            if cue_score >= 1.0:
                base = max(base, 0.96)
            elif _contains_any(local_hay, symbol_terms):
                base = max(base, 0.60)
            else:
                base = min(base, 0.38)
        return base

    def _location_score(self, ru: RequestUnit, ev: EvidenceRecord) -> float:
        hay = " ".join(ev.heading_path_old + ev.heading_path_new + ev.explicit_refs + ev.keywords + ev.notes)
        locators = [loc.locator_text for loc in ru.explicit_locators if loc.locator_text]
        if locators and _contains_any(hay, locators):
            return 1.0
        if ru.heading_hint and _contains_any(hay, [ru.heading_hint]):
            return 0.85

        block_ov = max(_span_overlap(ru.block_span, ev.block_span_old), _span_overlap(ru.block_span, ev.block_span_new))
        para_ov = max(_span_overlap(ru.paragraph_span, ev.paragraph_span_old), _span_overlap(ru.paragraph_span, ev.paragraph_span_new))
        if block_ov > 0 or para_ov > 0:
            return min(0.80, 0.35 + 0.30 * block_ov + 0.25 * para_ov)

        if ru.target_location == "\u5168\u5c40":
            return 0.55
        return 0.1

    def _edit_score(self, profile: ComplianceProfile, ev: EvidenceRecord) -> float:
        if ev.edit_op in profile.candidate_diff_ops:
            return 1.0
        neighbors = {
            "rewrite": {"modified", "add"},
            "modified": {"rewrite", "add"},
            "add": {"rewrite", "modified"},
            "move": {"moved", "regroup", "split", "merge"},
            "moved": {"move", "regroup"},
            "regroup": {"move", "split", "merge", "rewrite"},
            "split": {"merge", "regroup", "rewrite"},
            "merge": {"split", "regroup", "rewrite"},
            "delete": {"rewrite"},
        }
        for op in profile.candidate_diff_ops:
            if ev.edit_op in neighbors.get(op, set()):
                return 0.72
        return 0.18

    def _modality_score(self, profile: ComplianceProfile, ev: EvidenceRecord) -> float:
        if ev.modality in profile.candidate_modalities:
            return 1.0
        if ev.modality == "text" and "text" in profile.candidate_modalities:
            return 0.80
        return 0.15

    def _semantic_score(self, obligations: Sequence[Obligation], ru: RequestUnit, ev: EvidenceRecord) -> float:
        sem_obs = [ob for ob in obligations if ob.obligation_type == "semantic_aspect"]
        if not sem_obs:
            return 0.55 if ev.strength != "weak" else 0.35
        scores = [self._obligation_match_score(ob, ru, ev) for ob in sem_obs]
        return max(scores) if scores else 0.25

    def _obligation_match_score(self, ob: Obligation, ru: RequestUnit, ev: EvidenceRecord) -> float:
        hay = ev.combined_text()
        vals = ob.expected_values

        if ob.obligation_type == "target_anchor":
            precise_terms = _extract_quoted_terms(ru.target_entity, ru.request_text)
            if precise_terms:
                if any(_phrase_present(_precise_target_hay(ru, ev), term) for term in precise_terms):
                    return 1.0
                if ru.action_demand in {"\u4fee\u6b63", "\u5220\u9664", "\u6821\u5bf9"} or ru.target_kind in {"language", "section"}:
                    return 0.0
            if ru.target_kind == "equation":
                if ru.target_entity and _contains_any(hay, [ru.target_entity]):
                    return 1.0
                return max(
                    _definition_cue_score(ru, ev),
                    _focus_overlap(ru, ev),
                    _jaccard_terms(vals, ev.explicit_refs + ev.topic_refs + ev.keywords),
                )
            if vals and _contains_any(hay, vals):
                return 1.0
            return max(
                _jaccard_terms(vals, ev.explicit_refs + ev.topic_refs + ev.keywords),
                _focus_overlap(ru, ev),
                _definition_cue_score(ru, ev),
            )

        if ob.obligation_type == "location_anchor":
            if "explicit_locator_guard" in ob.notes:
                structural_hay = _structural_hay(ev)
                local_hay = _local_text(ev)
                if vals and any(
                    _contains_locator_strict(structural_hay, val)
                    or (not re.search(r"\d+(?:\.\d+)*", _norm(val)) and _contains_locator_strict(local_hay, val))
                    for val in vals
                ):
                    return 1.0
                return 0.0
            if vals and _contains_any(hay, vals):
                return 1.0
            return max(
                _span_overlap(ru.block_span, ev.block_span_old),
                _span_overlap(ru.block_span, ev.block_span_new),
                _span_overlap(ru.paragraph_span, ev.paragraph_span_old),
                _span_overlap(ru.paragraph_span, ev.paragraph_span_new),
            )

        if ob.obligation_type == "edit_intent":
            return 1.0 if ev.edit_op in vals else 0.0

        if ob.obligation_type == "modality_expectation":
            return 1.0 if ev.modality in vals else 0.0

        if ob.obligation_type == "semantic_aspect":
            content_hay = _content_text(ev)
            if vals and _contains_any(content_hay, vals):
                return 1.0
            term_overlap = _jaccard_terms(vals, _surface_terms(content_hay))
            char_overlap = _char_ngram_overlap(" ".join(vals), content_hay, n=2)
            alias_overlap = _semantic_alias_score(vals, content_hay)
            proxy = 0.0
            if (
                ev.strength == "strong"
                and self._target_score(ru, ev) >= 0.7
                and ev.edit_op in {"rewrite", "add", "modified"}
                and (_focus_overlap(ru, ev) >= 0.35 or term_overlap >= 0.18 or char_overlap >= 0.28)
            ):
                proxy = 0.42
            return max(term_overlap, min(1.0, 0.75 * char_overlap + 0.25 * alias_overlap), alias_overlap, proxy)

        if ob.obligation_type == "phrase_change":
            return _phrase_change_score(vals, ev)

        if ob.obligation_type == "citation_signal":
            return _citation_change_score(ru, ev)

        return 0.0
