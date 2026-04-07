from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional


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

    expected_revision_type: ExpectedRevisionType = "未知"
    expected_evidence_type: ExpectedEvidenceType = "未知"
    verifiability: Verifiability = "medium"

    evidence_hint: str = ""
    confidence: float = 0.0

    def normalize(self) -> "RequestUnit":
        self.member_unit_ids = list(dict.fromkeys(self.member_unit_ids))
        self.explicit_refs = list(dict.fromkeys([x for x in self.explicit_refs if x]))
        self.topic_refs = list(dict.fromkeys([x for x in self.topic_refs if x]))

        self.issue_texts = [x.strip() for x in self.issue_texts if x and x.strip()]
        self.reason_texts = [x.strip() for x in self.reason_texts if x and x.strip()]
        self.context_texts = [x.strip() for x in self.context_texts if x and x.strip()]

        self.raw_text = self.raw_text.strip()
        self.request_text = self.request_text.strip()
        self.target_entity = self.target_entity.strip()
        self.evidence_hint = self.evidence_hint.strip()

        if self.explicit_refs:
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
