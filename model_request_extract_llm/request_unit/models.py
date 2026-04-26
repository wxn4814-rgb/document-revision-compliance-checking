from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal


OperationLabel = Literal["add", "rewrite", "delete", "move", "other"]


DELETE_CUES = ("删除", "去掉", "移除", "删去", "删掉", "去除", "清理")
ADD_CUES = ("补充", "新增", "增加", "加入", "补一句", "给出", "写出", "说明", "定义", "交代")
MOVE_CUES = ("移动", "挪到", "移到", "提前", "后移", "调整顺序", "顺序调整", "放到", "移至")
REWRITE_CUES = (
    "改写",
    "改成",
    "改为",
    "统一",
    "澄清",
    "梳理",
    "明确",
    "压缩",
    "展开",
    "整理",
    "写成",
    "拆成",
    "改",
)

LOCATION_LIKE_TARGET_PATTERN = re.compile(
    r"^(?:第?\d+(?:\.\d+)*节(?:标题|首段|结果段|首句|开头|末尾|小节|总述段)?|.+(?:标题|首段|结果段|首句|开头|末尾|总述段))$"
)


def _norm_text(value: str | None) -> str | None:
    text = (value or "").strip()
    return text or None


def _norm_list(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = (value or "").strip()
        if not text or text in seen:
            continue
        out.append(text)
        seen.add(text)
    return out


def _norm_optional_list(values: list[str] | None) -> list[str] | None:
    normalized = _norm_list(values)
    return normalized or None


def _infer_operations_from_text(text: str) -> list[OperationLabel]:
    content = (text or "").strip()
    if not content:
        return []

    inferred: list[OperationLabel] = []
    if any(cue in content for cue in DELETE_CUES):
        inferred.append("delete")
    if any(cue in content for cue in MOVE_CUES):
        inferred.append("move")
    if any(cue in content for cue in ADD_CUES):
        inferred.append("add")
    if any(cue in content for cue in REWRITE_CUES):
        inferred.append("rewrite")
    return inferred


def _norm_operations(values: list[str] | None) -> list[OperationLabel]:
    normalized = _norm_list(values)
    operations: list[OperationLabel] = []
    for value in normalized:
        operation = value if value in {"add", "rewrite", "delete", "move", "other"} else "other"
        if operation not in operations:
            operations.append(operation)
    # Delete requests are often realized as "remove the old content and rewrite the carrier text".
    # Keep rewrite alongside delete so retrieval does not miss rewrite-shaped deletion evidence.
    if "delete" in operations and "rewrite" not in operations:
        operations.insert(operations.index("delete") + 1, "rewrite")
    return operations or ["other"]


def _refine_operations(values: list[OperationLabel], *, text_source: str | None, suggestion_text: str | None) -> list[OperationLabel]:
    inferred = _infer_operations_from_text(" ".join(part for part in [text_source or "", suggestion_text or ""] if part).strip())
    if not inferred:
        return values

    refined: list[OperationLabel] = []
    for operation in inferred:
        if operation not in refined:
            refined.append(operation)

    if "rewrite" in values and "rewrite" not in refined and any(op in refined for op in ("add", "delete", "move")):
        refined.append("rewrite")

    if "delete" in refined and "rewrite" not in refined:
        refined.append("rewrite")

    if not refined:
        return values

    return refined


def _same_text_key(value: str | None) -> str:
    return re.sub(r"\s+", "", (value or "").strip())


def _looks_like_location_target(target: str | None, *, location_texts: list[str]) -> bool:
    normalized_target = _same_text_key(target)
    if not normalized_target:
        return False
    target_text = (target or "").strip()
    if LOCATION_LIKE_TARGET_PATTERN.match(target_text) and any(
        normalized_target == _same_text_key(value) for value in location_texts if value
    ):
        return True
    return bool(LOCATION_LIKE_TARGET_PATTERN.match(target_text))


@dataclass
class RequestTarget:
    text_source: str | None = None
    target_explicit: str | None = None
    target_resolved: str | None = None
    aspect_text: str | None = None

    def normalize(self) -> "RequestTarget":
        # Keep target fields in a compact, model-friendly form for downstream validation.
        self.text_source = _norm_text(self.text_source)
        self.target_explicit = _norm_text(self.target_explicit)
        self.target_resolved = _norm_text(self.target_resolved)
        self.aspect_text = _norm_text(self.aspect_text)
        return self

    @property
    def primary_target(self) -> str:
        return self.target_resolved or self.target_explicit or ""


@dataclass
class RequestAction:
    text_source: str | None = None
    suggestion_text: str | None = None
    operations: list[OperationLabel] = field(default_factory=lambda: ["other"])

    def normalize(self) -> "RequestAction":
        self.text_source = _norm_text(self.text_source)
        self.suggestion_text = _norm_text(self.suggestion_text)
        # Preserve a ranked candidate set instead of forcing one edit type too early.
        self.operations = _refine_operations(
            _norm_operations(self.operations),
            text_source=self.text_source,
            suggestion_text=self.suggestion_text,
        )
        return self


@dataclass
class RequestLocation:
    text_source: str | None = None
    location_explicit: list[str] | None = None
    location_resolved: list[str] | None = None

    def normalize(self) -> "RequestLocation":
        # Explicit anchors are deduplicated because LLM outputs often repeat the same ref.
        self.text_source = _norm_text(self.text_source)
        self.location_explicit = _norm_optional_list(self.location_explicit)
        self.location_resolved = _norm_optional_list(self.location_resolved)
        return self


@dataclass
class CoreRequestUnit:
    request_text: str = ""
    target: RequestTarget = field(default_factory=RequestTarget)
    action: RequestAction = field(default_factory=RequestAction)
    location: RequestLocation = field(default_factory=RequestLocation)
    reasons: list[str] | None = None

    def normalize(self) -> "CoreRequestUnit":
        # This is the single normalization gate before units enter the rest of the pipeline.
        self.request_text = (self.request_text or "").strip()
        self.target.normalize()
        if self.target.target_explicit:
            # Explicit and resolved targets are mutually exclusive in the current schema.
            self.target.target_resolved = None
        self.action.normalize()
        self.location.normalize()
        location_texts = list(self.location.location_explicit or []) + list(self.location.location_resolved or [])
        if self.location.text_source:
            location_texts.append(self.location.text_source)
        if self.target.target_explicit and _looks_like_location_target(self.target.target_explicit, location_texts=location_texts):
            replacement = self.target.aspect_text
            if replacement and replacement != self.target.target_explicit:
                self.target.target_resolved = replacement
                self.target.target_explicit = None
        # Reasons preserve review-relevant rationale snippets without mixing them into target/action/location.
        self.reasons = _norm_optional_list(self.reasons)
        return self

    @property
    def primary_target(self) -> str:
        return self.target.primary_target

    @property
    def explicit_refs(self) -> list[str]:
        return list(self.location.location_explicit or [])

    def has_meaningful_content(self) -> bool:
        # Drop empty shells so fallback/LLM noise does not leak into later stages.
        return any(
            [
                self.request_text,
                self.target.target_explicit,
                self.target.target_resolved,
                self.target.aspect_text,
                self.action.text_source,
                self.action.suggestion_text,
                self.location.text_source,
                self.location.location_explicit,
                self.location.location_resolved,
                self.reasons,
            ]
        )
