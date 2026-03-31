from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

BBox = Tuple[float, float, float, float]


class SourceType(str, Enum):
    DOCX = "docx"
    PDF = "pdf"


class RegionType(str, Enum):
    COVER = "cover"
    PREFACE = "preface"
    TOC = "toc"
    BODY = "body"
    APPENDIX = "appendix"
    UNRESOLVED = "unresolved"


class TitleSource(str, Enum):
    WORD_STYLE = "word_style"
    NUMBER_PATTERN = "number_pattern"
    FONT_HEURISTIC = "font_heuristic"
    SEMANTIC_GUESS = "semantic_guess"
    FORWARD_INFERENCE = "forward_inference"
    MANUAL = "manual"
    UNKNOWN = "unknown"


class BlockType(str, Enum):
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    IMAGE = "image"
    FORMULA = "formula"
    CAPTION = "caption"
    UNKNOWN = "unknown"


class SpanType(str, Enum):
    SENTENCE = "sentence"
    ENUMERATION_ITEM = "enumeration_item"
    CLAUSE = "clause"
    INLINE_FORMULA_REF = "inline_formula_ref"


class FormulaType(str, Enum):
    INLINE = "inline"
    DISPLAY = "display"


class AttachReason(str, Enum):
    DIRECT_UNDER_SECTION = "direct_under_section"
    FALLBACK_TO_NEAREST_SECTION = "fallback_to_nearest_section"
    CAPTION_LINKED = "caption_linked"
    LAYOUT_GUESS = "layout_guess"
    UNRESOLVED_STRUCTURE = "unresolved_structure"
    FALLBACK_TO_REGION = "fallback_to_region"
    DIRECT_UNDER_REGION = "direct_under_region"


class SplitReason(str, Enum):
    TERMINAL_PUNCTUATION = "terminal_punctuation"
    ENUMERATION_BOUNDARY = "enumeration_boundary"
    CLAUSE_BOUNDARY = "clause_boundary"
    FALLBACK_NO_SPLIT = "fallback_no_split"
    MANUAL = "manual"



def _unique_str_list_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


@dataclass
class TableNode:
    table_id: str
    parent_block_id: Optional[str]
    parent_section_id: Optional[str]
    rows: List[List[str]]
    page: Optional[int]
    order_index: int

    caption: Optional[str] = None
    heading_path: List[str] = field(default_factory=list)
    bbox: Optional[BBox] = None
    confidence: float = 1.0

    raw_meta: Dict[str, Any] = field(default_factory=dict)
    parse_notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.table_id:
            raise ValueError("table_id 不能为空")
        if self.order_index < 0:
            raise ValueError("order_index 不能小于 0")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence 必须在 [0,1] 范围内")


@dataclass
class ImageNode:
    image_id: str
    parent_block_id: Optional[str]
    parent_section_id: Optional[str]
    page: Optional[int]
    order_index: int

    caption: Optional[str] = None
    image_name: Optional[str] = None
    bbox: Optional[BBox] = None
    heading_path: List[str] = field(default_factory=list)
    confidence: float = 1.0

    raw_meta: Dict[str, Any] = field(default_factory=dict)
    parse_notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.image_id:
            raise ValueError("image_id 不能为空")
        if self.order_index < 0:
            raise ValueError("order_index 不能小于 0")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence 必须在 [0,1] 范围内")


@dataclass
class FormulaNode:
    formula_id: str
    parent_block_id: Optional[str]
    parent_section_id: Optional[str]
    text: str
    page: Optional[int]
    order_index: int

    formula_type: FormulaType = FormulaType.INLINE
    caption: Optional[str] = None
    heading_path: List[str] = field(default_factory=list)
    confidence: float = 1.0

    raw_text: str = ""
    normalized_text: str = ""
    parse_notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.formula_id:
            raise ValueError("formula_id 不能为空")
        if not self.text.strip():
            raise ValueError("FormulaNode.text 不能为空")
        if self.order_index < 0:
            raise ValueError("order_index 不能小于 0")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence 必须在 [0,1] 范围内")


@dataclass
class SpanNode:
    span_id: str
    span_type: SpanType
    parent_block_id: str
    text: str
    local_index: int

    char_start: Optional[int] = None
    char_end: Optional[int] = None
    confidence: float = 1.0
    split_reason: SplitReason = SplitReason.FALLBACK_NO_SPLIT

    prev_text: Optional[str] = None
    next_text: Optional[str] = None
    is_semantic_risk_split: bool = False

    def __post_init__(self) -> None:
        if not self.span_id:
            raise ValueError("span_id 不能为空")
        if not self.parent_block_id:
            raise ValueError("parent_block_id 不能为空")
        if not self.text.strip():
            raise ValueError("SpanNode.text 不能为空")
        if self.local_index < 0:
            raise ValueError("local_index 不能小于 0")
        if self.char_start is not None and self.char_end is not None and self.char_start > self.char_end:
            raise ValueError("char_start 不能大于 char_end")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence 必须在 [0,1] 范围内")


@dataclass
class BlockNode:
    block_id: str
    block_type: BlockType
    parent_section_id: Optional[str]
    text: str
    order_index: int
    page: Optional[int]
    spans: List[SpanNode] = field(default_factory=list)

    paragraph_id: Optional[int] = None
    block_index: Optional[int] = None
    bbox: Optional[BBox] = None
    confidence: float = 1.0
    attach_reason: AttachReason = AttachReason.UNRESOLVED_STRUCTURE
    object_ref_ids: List[str] = field(default_factory=list)

    raw_text: str = ""
    normalized_text: str = ""
    split_notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.block_id:
            raise ValueError("block_id 不能为空")
        if self.order_index < 0:
            raise ValueError("order_index 不能小于 0")
        if self.text is None:
            raise ValueError("BlockNode.text 不能为 None")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence 必须在 [0,1] 范围内")

    def add_span(self, span: SpanNode) -> None:
        if span.parent_block_id != self.block_id:
            raise ValueError(
                f"SpanNode.parent_block_id={span.parent_block_id} 与当前 block_id={self.block_id} 不一致"
            )
        self.spans.append(span)
        self.spans.sort(key=lambda x: x.local_index)

    def set_object_refs(self, object_ids: List[str]) -> None:
        self.object_ref_ids = _unique_str_list_keep_order(object_ids)


@dataclass
class SectionNode:
    section_id: str
    title_text: str
    level: int
    parent_id: Optional[str]
    children_sections: List["SectionNode"] = field(default_factory=list)
    children_blocks: List[BlockNode] = field(default_factory=list)
    heading_path: List[str] = field(default_factory=list)
    order_index: int = 0

    number_prefix: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    block_start: Optional[int] = None
    block_end: Optional[int] = None
    confidence: float = 1.0
    title_style: Optional[str] = None
    title_source: TitleSource = TitleSource.UNKNOWN

    title_candidates: List[Dict[str, Any]] = field(default_factory=list)
    rejected_level_candidates: List[Dict[str, Any]] = field(default_factory=list)
    attach_reason: str = ""

    def __post_init__(self) -> None:
        if not self.section_id:
            raise ValueError("section_id 不能为空")
        if not self.title_text.strip():
            raise ValueError("SectionNode.title_text 不能为空")
        if self.level < 1:
            raise ValueError("SectionNode.level 必须 >= 1")
        if self.order_index < 0:
            raise ValueError("order_index 不能小于 0")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence 必须在 [0,1] 范围内")

    def add_child_section(self, child: "SectionNode") -> None:
        if child.parent_id != self.section_id:
            raise ValueError(
                f"子 section 的 parent_id={child.parent_id} 与当前 section_id={self.section_id} 不一致"
            )
        self.children_sections.append(child)
        self.children_sections.sort(key=lambda x: x.order_index)
        self._refresh_ranges_with_section(child)

    def add_block(self, block: BlockNode) -> None:
        if block.parent_section_id != self.section_id:
            raise ValueError(
                f"BlockNode.parent_section_id={block.parent_section_id} 与当前 section_id={self.section_id} 不一致"
            )
        self.children_blocks.append(block)
        self.children_blocks.sort(key=lambda x: x.order_index)
        self._refresh_ranges_with_block(block)

    def _refresh_ranges_with_block(self, block: BlockNode) -> None:
        if block.page is not None:
            if self.page_start is None or block.page < self.page_start:
                self.page_start = block.page
            if self.page_end is None or block.page > self.page_end:
                self.page_end = block.page
        idx = block.block_index if block.block_index is not None else block.order_index
        if self.block_start is None or idx < self.block_start:
            self.block_start = idx
        if self.block_end is None or idx > self.block_end:
            self.block_end = idx

    def _refresh_ranges_with_section(self, child: "SectionNode") -> None:
        if child.page_start is not None:
            if self.page_start is None or child.page_start < self.page_start:
                self.page_start = child.page_start
        if child.page_end is not None:
            if self.page_end is None or child.page_end > self.page_end:
                self.page_end = child.page_end
        if child.block_start is not None:
            if self.block_start is None or child.block_start < self.block_start:
                self.block_start = child.block_start
        if child.block_end is not None:
            if self.block_end is None or child.block_end > self.block_end:
                self.block_end = child.block_end

    @property
    def is_leaf(self) -> bool:
        return len(self.children_sections) == 0

    @property
    def full_path_text(self) -> str:
        return " > ".join(self.heading_path) if self.heading_path else self.title_text


@dataclass
class RegionNode:
    region_id: str
    region_type: RegionType
    children_sections: List[SectionNode] = field(default_factory=list)
    children_blocks: List[BlockNode] = field(default_factory=list)
    order_start: int = 0
    order_end: int = 0

    page_start: Optional[int] = None
    page_end: Optional[int] = None
    confidence: float = 1.0
    title_hint: Optional[str] = None

    trigger_rules: List[str] = field(default_factory=list)
    raw_block_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.region_id:
            raise ValueError("region_id 不能为空")
        if self.order_start < 0 or self.order_end < 0:
            raise ValueError("order_start / order_end 不能小于 0")
        if self.order_end < self.order_start:
            raise ValueError("order_end 不能小于 order_start")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence 必须在 [0,1] 范围内")

    def add_section(self, section: SectionNode) -> None:
        self.children_sections.append(section)
        self.children_sections.sort(key=lambda x: x.order_index)
        self._refresh_ranges_with_section(section)

    def add_block(self, block: BlockNode) -> None:
        self.children_blocks.append(block)
        self.children_blocks.sort(key=lambda x: x.order_index)
        self.raw_block_ids.append(block.block_id)
        self._refresh_ranges_with_block(block)

    def _refresh_ranges_with_block(self, block: BlockNode) -> None:
        self.order_end = max(self.order_end, block.order_index)
        if block.page is not None:
            if self.page_start is None or block.page < self.page_start:
                self.page_start = block.page
            if self.page_end is None or block.page > self.page_end:
                self.page_end = block.page

    def _refresh_ranges_with_section(self, section: SectionNode) -> None:
        self.order_end = max(self.order_end, section.order_index)
        if section.page_start is not None:
            if self.page_start is None or section.page_start < self.page_start:
                self.page_start = section.page_start
        if section.page_end is not None:
            if self.page_end is None or section.page_end > self.page_end:
                self.page_end = section.page_end


@dataclass
class DocumentRoot:
    doc_id: str
    title: str
    regions: List[RegionNode] = field(default_factory=list)

    source_path: str = ""
    source_type: SourceType = SourceType.DOCX
    language: str = "zh"
    meta: Dict[str, Any] = field(default_factory=dict)
    global_block_count: int = 0
    page_count: Optional[int] = None

    parse_notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.doc_id:
            raise ValueError("doc_id 不能为空")
        if self.title is None:
            raise ValueError("title 不能为 None")
        if self.global_block_count < 0:
            raise ValueError("global_block_count 不能小于 0")
        if self.page_count is not None and self.page_count < 0:
            raise ValueError("page_count 不能小于 0")

    def add_region(self, region: RegionNode) -> None:
        self.regions.append(region)
        self.regions.sort(key=lambda x: x.order_start)

    @property
    def body_region(self) -> Optional[RegionNode]:
        return next((r for r in self.regions if r.region_type == RegionType.BODY), None)

    @property
    def appendix_region(self) -> Optional[RegionNode]:
        return next((r for r in self.regions if r.region_type == RegionType.APPENDIX), None)

    def all_sections(self) -> List[SectionNode]:
        out: List[SectionNode] = []

        def dfs(sec: SectionNode) -> None:
            out.append(sec)
            for child in sec.children_sections:
                dfs(child)

        for region in self.regions:
            for sec in region.children_sections:
                dfs(sec)
        return out

    def all_blocks(self) -> List[BlockNode]:
        blocks: List[BlockNode] = []

        def dfs(sec: SectionNode) -> None:
            blocks.extend(sec.children_blocks)
            for child in sec.children_sections:
                dfs(child)

        for region in self.regions:
            blocks.extend(region.children_blocks)
            for sec in region.children_sections:
                dfs(sec)
        return sorted(blocks, key=lambda x: x.order_index)
