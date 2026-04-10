from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple


ComplianceVerdict = Literal[
    "fully_satisfied",
    "partially_satisfied",
    "not_satisfied",
    "not_checkable",
]

EvidenceStrength = Literal["strong", "medium", "weak"]
ObligationType = Literal[
    "target_anchor",
    "location_anchor",
    "edit_intent",
    "modality_expectation",
    "semantic_aspect",
    "phrase_change",
    "citation_signal",
]


@dataclass(frozen=True)
class Obligation:
    obligation_id: str
    obligation_type: ObligationType
    description: str
    weight: float = 1.0
    expected_values: List[str] = field(default_factory=list)
    required: bool = True
    satisfiable_by_any: bool = True
    notes: List[str] = field(default_factory=list)


@dataclass
class EvidenceRecord:
    evidence_id: str
    alignment_level: str                   # section / block / span / multimodal
    modality: str                          # text / table / image / formula
    edit_op: str                           # rewrite / add / modified / moved / ...

    score: float = 0.0
    confidence: float = 1.0
    strength: EvidenceStrength = "weak"

    old_id: Optional[str] = None
    new_id: Optional[str] = None

    old_text: str = ""
    new_text: str = ""

    heading_path_old: List[str] = field(default_factory=list)
    heading_path_new: List[str] = field(default_factory=list)
    section_title_old: str = ""
    section_title_new: str = ""

    block_span_old: Optional[Tuple[int, int]] = None
    block_span_new: Optional[Tuple[int, int]] = None
    paragraph_span_old: Optional[Tuple[int, int]] = None
    paragraph_span_new: Optional[Tuple[int, int]] = None

    explicit_refs: List[str] = field(default_factory=list)
    topic_refs: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    raw_details: Dict[str, object] = field(default_factory=dict)

    def combined_text(self) -> str:
        chunks = [
            self.old_text,
            self.new_text,
            self.section_title_old,
            self.section_title_new,
            " ".join(self.heading_path_old),
            " ".join(self.heading_path_new),
            " ".join(self.explicit_refs),
            " ".join(self.topic_refs),
            " ".join(self.keywords),
            " ".join(self.notes),
        ]
        return " ".join(x for x in chunks if x).strip()


@dataclass
class CandidateEvidence:
    evidence: EvidenceRecord
    retrieval_score: float
    component_scores: Dict[str, float] = field(default_factory=dict)
    obligation_scores: Dict[str, float] = field(default_factory=dict)
    matched_obligation_ids: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class CoverageResult:
    obligation_coverage: Dict[str, float] = field(default_factory=dict)
    selected_evidence_ids: List[str] = field(default_factory=list)
    selected_alignment_levels: List[str] = field(default_factory=list)
    selected_modalities: List[str] = field(default_factory=list)
    selected_edit_ops: List[str] = field(default_factory=list)
    global_score: float = 0.0
    structural_only: bool = False
    contradictory: bool = False
    joint_target_edit: bool = False
    local_phrase_edit: bool = False
    citation_change: bool = False
    notes: List[str] = field(default_factory=list)


@dataclass
class ComplianceResult:
    request_id: str
    verdict: ComplianceVerdict
    score: float
    confidence: float

    matched_evidence_ids: List[str] = field(default_factory=list)
    matched_alignment_levels: List[str] = field(default_factory=list)
    matched_modalities: List[str] = field(default_factory=list)
    matched_edit_ops: List[str] = field(default_factory=list)

    rationale: str = ""
    missing_aspects: List[str] = field(default_factory=list)
    obligation_coverage: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


@dataclass
class ComplianceCheckConfig:
    # verdict thresholds
    full_threshold: float = 0.78
    partial_threshold: float = 0.45

    # retrieval / coverage
    max_candidate_pool: int = 32
    max_selected_evidence: int = 5
    min_gain: float = 0.035

    # score shaping
    strong_evidence_bonus: float = 0.06
    multimodal_bonus: float = 0.04
    contradictory_penalty: float = 0.14
    structural_only_cap: float = 0.62
    low_verifiability_cap: float = 0.68

    # obligation default weights
    target_weight: float = 1.0
    location_weight: float = 0.85
    edit_weight: float = 0.9
    modality_weight: float = 0.7
    semantic_weight: float = 0.75

    semantic_aspect_limit: int = 3
    semantic_phrase_limit: int = 5


@dataclass
class ComplianceProfile:
    preferred_alignment_levels: List[str]
    candidate_modalities: List[str]
    candidate_diff_ops: List[str]
    allow_structural_proxy: bool
    min_high_quality_evidence_for_full: int
    semantic_aspect_limit: int
    profile_notes: List[str] = field(default_factory=list)


@dataclass
class DiffBundle:
    section_alignments: Sequence[object] = field(default_factory=list)
    block_matches: Sequence[object] = field(default_factory=list)
    span_matches: Sequence[object] = field(default_factory=list)
    multimodal_matches: Sequence[object] = field(default_factory=list)
