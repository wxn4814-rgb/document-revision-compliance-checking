from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal


Explicitness = Literal["显式", "隐式"]
ActionDemand = Literal["补充", "澄清", "修改", "删除", "重组", "修正"]
TargetType = Literal["清晰性", "证据", "论断", "结构", "图表", "语言", "方法", "范围"]
TargetLocation = Literal["显式", "弱定位", "全局"]
RoleType = Literal["request", "issue", "reason", "background"]

ExpectedRevisionType = Literal[
    "新增内容",
    "改写内容",
    "删除内容",
    "重组结构",
    "图表修改",
    "方法补充",
    "讨论补充",
    "未知",
]

ExpectedEvidenceType = Literal[
    "正文文本",
    "图表内容",
    "图注表注",
    "方法描述",
    "实验结果",
    "讨论分析",
    "response letter",
    "未知",
]

Verifiability = Literal["high", "medium", "low"]


@dataclass
class CandidateSpan:
    span_id: str
    text: str
    paragraph_index: int
    order_index: int

    explicit_anchors: List[str] = field(default_factory=list)
    weak_anchors: List[str] = field(default_factory=list)

    discourse_marker: str = ""
    is_request_candidate: bool = False
    is_reason_candidate: bool = False


@dataclass
class SpanExtraction:
    span_id: str
    raw_text: str
    paragraph_index: int
    order_index: int

    role: RoleType
    explicitness: Explicitness
    action_demand: ActionDemand
    target_type: TargetType
    target_location: TargetLocation

    anchor_text: str
    weak_anchors: List[str] = field(default_factory=list)

    target_entity: str = ""
    evidence_hint: str = ""

    confidence: float = 0.0
    explicit_anchors: List[str] = field(default_factory=list)


@dataclass
class RequestUnit:
    """
    审稿意见的最小可审核单元：
    不是普通句子，而是后续 revision compliance 检查的接口对象。
    """

    id: str

    raw_text: str
    source_span_ids: List[str] = field(default_factory=list)

    request_text: str = ""
    issue_texts: List[str] = field(default_factory=list)
    reason_texts: List[str] = field(default_factory=list)
    background_texts: List[str] = field(default_factory=list)

    explicitness: Explicitness = "隐式"
    action_demand: ActionDemand = "修改"
    target_type: TargetType = "清晰性"

    target_entity: str = ""
    target_location: TargetLocation = "全局"
    anchor_text: str = ""
    weak_anchors: List[str] = field(default_factory=list)

    expected_revision_type: ExpectedRevisionType = "未知"
    expected_evidence_type: ExpectedEvidenceType = "未知"
    verifiability: Verifiability = "medium"

    evidence_hint: str = ""
    polarity: str = "must"   # must / suggest / question
    confidence: float = 0.0

    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_minimally_valid(self) -> bool:
        if not self.action_demand:
            return False
        if not self.target_type:
            return False
        if not (self.request_text or self.anchor_text or self.evidence_hint):
            return False
        return True

    def normalize(self) -> "RequestUnit":
        self.raw_text = self.raw_text.strip()
        self.request_text = self.request_text.strip()
        self.target_entity = self.target_entity.strip()
        self.anchor_text = self.anchor_text.strip()
        self.evidence_hint = self.evidence_hint.strip()

        self.issue_texts = [x.strip() for x in self.issue_texts if x and x.strip()]
        self.reason_texts = [x.strip() for x in self.reason_texts if x and x.strip()]
        self.background_texts = [x.strip() for x in self.background_texts if x and x.strip()]
        self.weak_anchors = list(dict.fromkeys([x.strip() for x in self.weak_anchors if x and x.strip()]))
        self.source_span_ids = list(dict.fromkeys([x for x in self.source_span_ids if x]))

        if not self.request_text:
            self.request_text = self.raw_text[:80]

        if self.anchor_text:
            self.target_location = "显式"
        elif self.weak_anchors and self.target_location == "全局":
            self.target_location = "弱定位"

        hints = []
        if self.evidence_hint:
            hints.append(self.evidence_hint)
        hints.extend(self.issue_texts[:2])
        hints.extend(self.reason_texts[:2])

        merged_hints = [h for h in hints if h]
        self.evidence_hint = "；".join(list(dict.fromkeys(merged_hints)))[:200]

        return self

    def merge_key(self) -> tuple:
        return (
            self.anchor_text or tuple(self.weak_anchors),
            self.target_type,
            self.target_entity,
            self.action_demand,
        )

    def dedup_key(self) -> tuple:
        return (
            self.anchor_text,
            tuple(self.weak_anchors),
            self.target_type,
            self.target_entity,
            self.action_demand,
            self.request_text,
        )

    def build_check_query(self) -> str:
        parts = [
            f"动作={self.action_demand}",
            f"对象类型={self.target_type}",
        ]
        if self.target_entity:
            parts.append(f"对象={self.target_entity}")
        if self.anchor_text:
            parts.append(f"锚点={self.anchor_text}")
        elif self.weak_anchors:
            parts.append(f"弱锚点={','.join(self.weak_anchors[:3])}")
        if self.evidence_hint:
            parts.append(f"线索={self.evidence_hint}")
        return " | ".join(parts)

    def infer_verifiability(self) -> "RequestUnit":
        abstract_targets = {"论断", "清晰性"}
        abstract_entities = {"", "结果讨论", "结论", "解释"}

        if (
            self.anchor_text
            and self.target_entity not in abstract_entities
            and self.expected_revision_type != "未知"
        ):
            self.verifiability = "high"
        elif self.target_type in abstract_targets and self.target_entity in abstract_entities:
            self.verifiability = "low"
        else:
            self.verifiability = "medium"
        return self