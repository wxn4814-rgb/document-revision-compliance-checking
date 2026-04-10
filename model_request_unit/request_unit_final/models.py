from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple


DiscourseRole = Literal["complaint", "request", "reason", "context"]
ActionType = Literal[
    "add", "clarify", "revise", "delete", "reorganize", "proofread", "justify", "compare", "unknown"
]
ObjectKind = Literal[
    "figure", "table", "section", "line", "equation", "method", "claim", "result",
    "concept", "framework", "related_work", "dataset", "language", "other"
]
EdgeType = Literal["same_target", "request_for", "supports", "elaborates", "same_block_related"]

Explicitness = Literal["显式", "隐式"]
TargetLocation = Literal["显式", "弱定位", "全局"]
ExpectedRevisionType = Literal[
    "新增内容", "改写内容", "删除内容", "重组结构", "图表修改", "方法补充",
    "讨论补充", "校对修正", "论证补充", "相关工作补充", "未知"
]
ExpectedEvidenceType = Literal[
    "正文文本", "图表内容", "图注表注", "方法描述", "实验结果",
    "讨论分析", "公式定义", "行文表述", "相关工作", "response letter", "未知"
]
Verifiability = Literal["high", "medium", "low"]
AlignmentLevel = Literal["section", "block", "span", "multimodal"]
LocatorType = Literal["figure", "table", "section", "line", "equation", "related_work", "other"]


@dataclass
class ObjectRef:
    ref_id: str
    kind: ObjectKind
    explicit_refs: List[str] = field(default_factory=list)
    topic_refs: List[str] = field(default_factory=list)
    carrier: str = ""
    facet: str = ""
    resolved_target: str = ""
    confidence: float = 0.0
    inherited: bool = False

    @property
    def resolved_name(self) -> str:
        return self.resolved_target

    def is_concrete(self) -> bool:
        return bool(self.resolved_target and self.resolved_target not in {"未解析对象", "说明", "方法", "排序", "结果", "结论"})


@dataclass
class DiscourseUnit:
    unit_id: str
    text: str
    block_index: int
    paragraph_index: int
    order_index: int
    discourse_marker: str = ""

    explicit_refs: List[str] = field(default_factory=list)
    topic_refs: List[str] = field(default_factory=list)

    role_probs: Dict[DiscourseRole, float] = field(default_factory=dict)
    action_probs: Dict[ActionType, float] = field(default_factory=dict)

    object_candidates: List[ObjectRef] = field(default_factory=list)
    inherited_target_from: Optional[str] = None
    notes: List[str] = field(default_factory=list)
    confidence: float = 0.0

    def best_role(self) -> DiscourseRole:
        if not self.role_probs:
            return "context"
        return max(self.role_probs.items(), key=lambda x: x[1])[0]

    def best_action(self) -> ActionType:
        if not self.action_probs:
            return "unknown"
        return max(self.action_probs.items(), key=lambda x: x[1])[0]


@dataclass
class RequestGraphEdge:
    source_id: str
    target_id: str
    edge_type: EdgeType
    score: float


@dataclass
class SourceUnitRef:
    unit_id: str
    text: str
    block_index: int
    paragraph_index: int
    order_index: int
    discourse_role: str
    action_type: str
    explicit_refs: List[str] = field(default_factory=list)
    topic_refs: List[str] = field(default_factory=list)


@dataclass
class ExplicitLocator:
    locator_type: LocatorType
    locator_text: str
    from_unit_id: Optional[str] = None
    block_index: Optional[int] = None
    paragraph_index: Optional[int] = None
    order_index: Optional[int] = None
    confidence: float = 1.0


@dataclass
class DiffEvidenceBinding:
    alignment_level: AlignmentLevel
    modalities: List[str] = field(default_factory=list)
    allowed_edit_ops: List[str] = field(default_factory=list)
    priority: int = 1
    rationale: str = ""


@dataclass
class RequestUnit:
    id: str
    head_unit_id: str
    member_unit_ids: List[str] = field(default_factory=list)

    raw_text: str = ""
    request_text: str = ""
    issue_texts: List[str] = field(default_factory=list)
    reason_texts: List[str] = field(default_factory=list)
    context_texts: List[str] = field(default_factory=list)

    explicitness: Explicitness = "隐式"
    action_demand: str = "修改"

    target_kind: str = "other"
    target_entity: str = ""
    target_location: TargetLocation = "全局"

    explicit_refs: List[str] = field(default_factory=list)
    topic_refs: List[str] = field(default_factory=list)

    # === 新增：面向 document-diff / compliance 的结构定位 ===
    source_units: List[SourceUnitRef] = field(default_factory=list)
    explicit_locators: List[ExplicitLocator] = field(default_factory=list)
    primary_block_index: Optional[int] = None
    primary_paragraph_index: Optional[int] = None
    block_span: Optional[Tuple[int, int]] = None
    paragraph_span: Optional[Tuple[int, int]] = None
    order_span: Optional[Tuple[int, int]] = None
    heading_hint: str = ""

    # === 新增：面向 diff / compliance 的检查计划 ===
    preferred_alignment_levels: List[AlignmentLevel] = field(default_factory=list)
    candidate_modalities: List[str] = field(default_factory=list)
    candidate_diff_ops: List[str] = field(default_factory=list)
    evidence_bindings: List[DiffEvidenceBinding] = field(default_factory=list)

    expected_revision_type: ExpectedRevisionType = "未知"
    expected_evidence_type: ExpectedEvidenceType = "未知"
    verifiability: Verifiability = "medium"

    evidence_hint: str = ""
    confidence: float = 0.0

    def normalize(self) -> "RequestUnit":
        self.member_unit_ids = list(dict.fromkeys(self.member_unit_ids))
        self.explicit_refs = list(dict.fromkeys([x for x in self.explicit_refs if x]))
        self.topic_refs = list(dict.fromkeys([x for x in self.topic_refs if x]))
        self.preferred_alignment_levels = list(dict.fromkeys(self.preferred_alignment_levels))
        self.candidate_modalities = list(dict.fromkeys([x for x in self.candidate_modalities if x]))
        self.candidate_diff_ops = list(dict.fromkeys([x for x in self.candidate_diff_ops if x]))

        self.issue_texts = [x.strip() for x in self.issue_texts if x and x.strip()]
        self.reason_texts = [x.strip() for x in self.reason_texts if x and x.strip()]
        self.context_texts = [x.strip() for x in self.context_texts if x and x.strip()]

        self.raw_text = self.raw_text.strip()
        self.request_text = self.request_text.strip()
        self.target_entity = self.target_entity.strip()
        self.evidence_hint = self.evidence_hint.strip()
        self.heading_hint = self.heading_hint.strip()

        # dedupe source units and locators
        src_seen = set()
        src_out = []
        for s in self.source_units:
            k = (s.unit_id, s.block_index, s.paragraph_index, s.order_index)
            if k not in src_seen:
                src_out.append(s)
                src_seen.add(k)
        self.source_units = src_out

        loc_seen = set()
        loc_out = []
        for loc in self.explicit_locators:
            k = (loc.locator_type, loc.locator_text, loc.from_unit_id, loc.block_index, loc.paragraph_index, loc.order_index)
            if k not in loc_seen:
                loc_out.append(loc)
                loc_seen.add(k)
        self.explicit_locators = loc_out

        if self.primary_block_index is None and self.source_units:
            self.primary_block_index = self.source_units[0].block_index
        if self.primary_paragraph_index is None and self.source_units:
            self.primary_paragraph_index = self.source_units[0].paragraph_index
        if self.block_span is None and self.source_units:
            vals = [s.block_index for s in self.source_units]
            self.block_span = (min(vals), max(vals))
        if self.paragraph_span is None and self.source_units:
            vals = [s.paragraph_index for s in self.source_units]
            self.paragraph_span = (min(vals), max(vals))
        if self.order_span is None and self.source_units:
            vals = [s.order_index for s in self.source_units]
            self.order_span = (min(vals), max(vals))

        if self.explicit_locators or self.explicit_refs:
            self.target_location = "显式"
        elif self.topic_refs:
            self.target_location = "弱定位"
        else:
            self.target_location = "全局"

        if not self.request_text:
            fallback = self.issue_texts[:1] or self.reason_texts[:1] or self.context_texts[:1]
            self.request_text = fallback[0] if fallback else self.raw_text[:80]

        if not self.evidence_hint:
            hint_parts = []
            hint_parts.extend(self.issue_texts[:2])
            hint_parts.extend(self.reason_texts[:2])
            self.evidence_hint = "；".join(hint_parts)[:220]
        return self

    def build_diff_query(self) -> Dict[str, object]:
        return {
            "request_id": self.id,
            "target_entity": self.target_entity,
            "target_kind": self.target_kind,
            "action_demand": self.action_demand,
            "target_location": self.target_location,
            "explicit_locators": [
                {
                    "locator_type": loc.locator_type,
                    "locator_text": loc.locator_text,
                    "block_index": loc.block_index,
                    "paragraph_index": loc.paragraph_index,
                    "order_index": loc.order_index,
                }
                for loc in self.explicit_locators
            ],
            "preferred_alignment_levels": list(self.preferred_alignment_levels),
            "candidate_modalities": list(self.candidate_modalities),
            "candidate_diff_ops": list(self.candidate_diff_ops),
            "expected_revision_type": self.expected_revision_type,
            "expected_evidence_type": self.expected_evidence_type,
            "primary_block_index": self.primary_block_index,
            "block_span": self.block_span,
            "paragraph_span": self.paragraph_span,
            "order_span": self.order_span,
        }
