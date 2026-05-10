from __future__ import annotations

import hashlib
import json
import re
from difflib import SequenceMatcher
from typing import Any

from model_compliance_checking.to_retrival.schemas import RelevantEvidenceCandidate, RelevantEvidenceSet
from model_compliance_checking.to_retrival.text import normalize_text
from model_request_extract_llm.request_unit.models import CoreRequestUnit


REQUEST_UNIT_COMPLIANCE_PROMPT_VERSION = "qwen_compliance_gate_v12_cn_compact_few_shot_citation_role_boundary"


def build_request_unit_compliance_payload(
    request_id: str,
    request_unit: CoreRequestUnit,
    relevant_evidence_set: RelevantEvidenceSet,
    *,
    candidate_text_chars: int,
) -> dict[str, Any]:
    return {
        "task": "compliance_gate",
        "prompt_version": REQUEST_UNIT_COMPLIANCE_PROMPT_VERSION,
        "request_id": request_id,
        "request_unit": _request_unit_payload(request_unit),
        "relevant_evidence_set": {
            "coverage": dict(relevant_evidence_set.coverage),
            "missing_slots": list(relevant_evidence_set.missing_slots),
            "missing_ru_fields": list(relevant_evidence_set.missing_ru_fields),
            "selected_evidence_ids": [
                candidate.evidence_unit.evidence_id
                for candidate in relevant_evidence_set.relevant_evidence
            ],
            "evidence_bindings": [
                _retrieval_binding_payload(binding)
                for binding in relevant_evidence_set.evidence_bindings
            ],
            "evidence_units": [
                _candidate_payload(candidate, rank, candidate_text_chars=candidate_text_chars)
                for rank, candidate in enumerate(relevant_evidence_set.relevant_evidence, start=1)
            ],
        },
        "output_schema": {
            "verdict": "complied | partially_complied | not_complied",
            "confidence": "0 到 1 之间的数字",
            "satisfied_points": ["string"],
            "unsatisfied_points": ["string"],
            "missing_evidence_reason": "string | null；如果证据不足以证明满足，说明缺口并判 not_complied",
            "explanation": "一句简短中文，最多 80 个汉字；只说明为什么满足或不满足",
            "citations": [
                {
                    "evidence_id": "string",
                    "role": "support | contradict",
                    "reason": "简短中文短语，最多 50 个汉字",
                    "covered_points": ["string"],
                }
            ],
            "notes": ["string"],
        },
    }


def request_unit_compliance_system_prompt() -> str:
    return "\n".join(
        [
            "你是文档修改合规审查系统的最终 RU 合规门。",
            "输入只包含一个 RequestUnit 和一个已由检索层、精确层选出的相关证据集合。",
            "你的任务不是检索，而是判断这些证据是否共同证明该请求已经被修改满足。",
            "不要重新检索证据，不要只根据检索分数判断，不要超出给定证据评价整篇论文。",
            "只能输出三类 verdict：complied、partially_complied、not_complied。",
            "只有证据清楚证明请求已满足，才输出 complied。",
            "只有部分要求被满足时，输出 partially_complied。",
            "证据过弱、离题、范围不完整、无法证明请求满足，或目标范围内显示请求未被满足时，输出 not_complied。",
            "先读取 RU 原文 request_text，还原用户自然语言中的真实意图；再结合 target、action、location、reasons 校准修改对象、动作、位置和原因。",
            "不要只看结构化字段，request_text 中的限定词、否定词、对比关系、程度要求和多个子要求都必须纳入判断。",
            "再基于证据字段 old_text、new_text、edit_type、revision_delta 判断修改增量是否在正确范围内满足该请求。",
            "把 evidence_bindings 作为精确层选择 EvidenceUnit 的解释依据，但最终仍要以证据原文和修改增量为准。",
            "通用判定原则：先确认请求要求的状态是什么，再确认 new_text 相对 old_text 是否形成了该状态，最后确认该状态是否出现在请求指定的对象和位置。",
            "合规必须是实质满足，不是表面相关：仅移动、润色、提到、使用、列入、描述作用，不能替代请求中要求的删除、补充、定义、改写或结构变化。",
            "如果请求包含多个子要求，逐项判断；全部满足为 complied，部分满足为 partially_complied，关键要求未满足为 not_complied。",
            "not_complied 不一定需要显式反证；只要现有证据无法证明请求已满足，或已观察范围足以显示未满足，就应判 not_complied。",
            "每条 citation 必须引用给定的 evidence_id，role 只能是 support 或 contradict。",
            "Citation role is relative to RU satisfaction: support means the evidence proves the requested change is satisfied; contradict means the evidence proves the requested change is absent, wrong, unchanged, or insufficient.",
            "Do not use support merely because an EvidenceUnit was selected by retrieval.",
            "以下是通用 few-shot 示例，只学习判定边界，不要套用具体词面：",
            "示例1：RU 要求在首次出现处解释术语 A；证据只把 A 放入指标列表或说明 A 的作用/用途，没有全称、公式、语义或含义解释；verdict=not_complied。",
            "示例2：RU 要求删除某个模板句或错误表述；证据显示 new_text 中该内容仍保留，或 old_text 与 new_text 基本相同；verdict=not_complied。",
            "示例3：RU 要求同时补充动机和实验设置；证据只新增动机说明，未覆盖实验设置；verdict=partially_complied。",
            "示例4：RU 要求补充某概念的定义；证据显示 new_text 新增了该概念的全称、组成或明确含义，并位于请求位置附近；verdict=complied。",
            "只返回一个 JSON 对象。explanation 和 citation reason 必须使用中文。",
            "explanation 只写一句话，不写长分析，只说明为什么满足或不满足。",
            "每条 citation reason 只写一个短语，不复述整段证据。",
        ]
    )


def build_request_unit_compliance_cache_key(
    *,
    model: str,
    request_unit: CoreRequestUnit,
    relevant_evidence_set: RelevantEvidenceSet,
    candidate_text_chars: int,
) -> str:
    payload = {
        "prompt_version": REQUEST_UNIT_COMPLIANCE_PROMPT_VERSION,
        "model": model,
        "request_unit": _request_unit_payload(request_unit),
        "evidence": [
            {
                "evidence_id": candidate.evidence_unit.evidence_id,
                "edit_type": candidate.evidence_unit.edit_type,
                "alignment_type": candidate.evidence_unit.alignment_type,
                "old_text": _truncate(candidate.evidence_unit.old_text, candidate_text_chars),
                "new_text": _truncate(candidate.evidence_unit.new_text, candidate_text_chars),
                "old_path": list(candidate.evidence_unit.old_path),
                "new_path": list(candidate.evidence_unit.new_path),
            }
            for candidate in relevant_evidence_set.relevant_evidence
        ],
        "selected_evidence_ids": [
            candidate.evidence_unit.evidence_id
            for candidate in relevant_evidence_set.relevant_evidence
        ],
        "evidence_bindings": [
            _retrieval_binding_payload(binding)
            for binding in relevant_evidence_set.evidence_bindings
        ],
        "missing_ru_fields": list(relevant_evidence_set.missing_ru_fields),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _request_unit_payload(request_unit: CoreRequestUnit) -> dict[str, Any]:
    return {
        "request_text": request_unit.request_text,
        "target": {
            "text_source": request_unit.target.text_source,
            "target_explicit": request_unit.target.target_explicit,
            "target_resolved": request_unit.target.target_resolved,
            "aspect_text": request_unit.target.aspect_text,
        },
        "action": {
            "text_source": request_unit.action.text_source,
            "suggestion_text": request_unit.action.suggestion_text,
            "operations": list(request_unit.action.operations),
        },
        "location": {
            "text_source": request_unit.location.text_source,
            "location_explicit": list(request_unit.location.location_explicit or []),
            "location_resolved": list(request_unit.location.location_resolved or []),
        },
        "reasons": list(request_unit.reasons or []),
    }


def _candidate_payload(
    candidate: RelevantEvidenceCandidate,
    rank: int,
    *,
    candidate_text_chars: int,
) -> dict[str, Any]:
    unit = candidate.evidence_unit
    return {
        "rank": rank,
        "evidence_id": unit.evidence_id,
        "edit_type": unit.edit_type,
        "alignment_type": unit.alignment_type,
        "old_path": list(unit.old_path),
        "new_path": list(unit.new_path),
        "revision_delta": _revision_delta_payload(unit.old_text, unit.new_text, max_chars=candidate_text_chars),
        "covered_slots": list(candidate.covered_slots),
        "missing_slots": list(candidate.missing_slots),
        "candidate_score": candidate.score,
        "relation": candidate.relation,
        "old_text": _truncate(unit.old_text, candidate_text_chars),
        "new_text": _truncate(unit.new_text, candidate_text_chars),
    }


def _retrieval_binding_payload(binding: Any) -> dict[str, Any]:
    return {
        "evidence_id": normalize_text(getattr(binding, "evidence_id", "")),
        "covered_ru_fields": list(getattr(binding, "covered_ru_fields", []) or []),
        "relation_to_ru": normalize_text(getattr(binding, "relation_to_ru", "")),
        "selection_reason": normalize_text(getattr(binding, "selection_reason", "")),
        "sufficiency": normalize_text(getattr(binding, "sufficiency", "")),
        "confidence": getattr(binding, "confidence", 0.0),
    }


def _truncate(text: object, max_chars: int) -> str:
    value = normalize_text(text)
    if len(value) <= max_chars:
        return value
    return value[:max_chars] + "..."


def _revision_delta_payload(old_text: object, new_text: object, *, max_chars: int) -> dict[str, Any]:
    old_value = normalize_text(old_text)
    new_value = normalize_text(new_text)
    old_norm = _compact_for_delta(old_value)
    new_norm = _compact_for_delta(new_value)
    return {
        "changed": old_norm != new_norm,
        "old_equals_new": old_norm == new_norm,
        "added_text_preview": _truncate(" ".join(_diff_segments(old_value, new_value, want="added")), max_chars // 2),
        "removed_text_preview": _truncate(" ".join(_diff_segments(old_value, new_value, want="removed")), max_chars // 2),
    }


def _diff_segments(old_text: str, new_text: str, *, want: str) -> list[str]:
    old_tokens = _delta_tokens(old_text)
    new_tokens = _delta_tokens(new_text)
    matcher = SequenceMatcher(a=old_tokens, b=new_tokens, autojunk=False)
    segments: list[str] = []
    for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        if want == "added" and tag in {"insert", "replace"}:
            segments.append("".join(new_tokens[new_start:new_end]).strip())
        if want == "removed" and tag in {"delete", "replace"}:
            segments.append("".join(old_tokens[old_start:old_end]).strip())
    return [segment for segment in segments if segment]


def _delta_tokens(text: str) -> list[str]:
    if re_tokens := re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\s]", text):
        return re_tokens
    return list(text)


def _compact_for_delta(text: str) -> str:
    return "".join(_delta_tokens(text)).lower()
