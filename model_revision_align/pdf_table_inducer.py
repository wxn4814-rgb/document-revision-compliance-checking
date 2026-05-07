from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

BBox = Tuple[float, float, float, float]
NormalizeText = Callable[[str], str]
SanitizeText = Callable[[str], str]


@dataclass
class PdfTableCandidate:
    page: int
    page_height: float
    bbox: BBox
    rows: List[List[str]]
    confidence: float
    source: str = "pymupdf_find_tables"
    parse_notes: List[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def col_count(self) -> int:
        return max((len(row) for row in self.rows), default=0)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    def append_continuation(self, other: "PdfTableCandidate") -> None:
        self.rows.extend(other.rows)
        self.bbox = (
            min(self.bbox[0], other.bbox[0]),
            self.bbox[1],
            max(self.bbox[2], other.bbox[2]),
            self.bbox[3],
        )
        self.confidence = min(self.confidence, other.confidence)
        self.parse_notes.append(f"continued_on_page_{other.page}")


def extract_pdf_table_candidates(
    pdf_doc: object,
    *,
    normalize_text: NormalizeText,
    sanitize_text: SanitizeText,
) -> List[PdfTableCandidate]:
    """Extract high-precision PDF tables from page layout.

    PyMuPDF provides good table proposals, but its cell text extraction can miss
    words in merged-looking rows. We therefore use its geometry as a proposal and
    rebuild each cell from page words. Filtering is intentionally conservative:
    only multi-row, multi-column tables are emitted, with one-row candidates kept
    only when they continue a table from the previous page.
    """

    candidates: List[PdfTableCandidate] = []
    for page_idx, page in enumerate(_iter_pages(pdf_doc), start=1):
        candidates.extend(
            _extract_page_table_candidates(
                page,
                page_number=page_idx,
                normalize_text=normalize_text,
                sanitize_text=sanitize_text,
            )
        )

    accepted: List[PdfTableCandidate] = []
    for cand in sorted(candidates, key=lambda item: (item.page, item.bbox[1], item.bbox[0])):
        if accepted and _can_merge_continuation(accepted[-1], cand):
            accepted[-1].append_continuation(cand)
            continue
        if _is_substantive_table(cand):
            accepted.append(cand)
    return accepted


def _iter_pages(pdf_doc: object) -> Iterable[object]:
    try:
        for page in pdf_doc:  # type: ignore[operator]
            yield page
    except TypeError:
        page_count = int(getattr(pdf_doc, "page_count", 0) or 0)
        for idx in range(page_count):
            yield pdf_doc[idx]  # type: ignore[index]


def _extract_page_table_candidates(
    page: object,
    *,
    page_number: int,
    normalize_text: NormalizeText,
    sanitize_text: SanitizeText,
) -> List[PdfTableCandidate]:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            finder = page.find_tables()  # type: ignore[attr-defined]
    except Exception:
        return []

    tables = list(getattr(finder, "tables", finder) or [])
    out: List[PdfTableCandidate] = []
    page_height = _page_height(page)
    for table in tables:
        bbox = _coerce_bbox(getattr(table, "bbox", None))
        if bbox is None:
            continue
        col_edges = _axis_edges(table, axis="x", bbox=bbox, expected_count=int(getattr(table, "col_count", 0) or 0))
        row_edges = _axis_edges(table, axis="y", bbox=bbox, expected_count=int(getattr(table, "row_count", 0) or 0))
        if len(col_edges) < 3 or len(row_edges) < 2:
            continue
        rows = _rebuild_rows_from_words(
            page,
            bbox=bbox,
            row_edges=row_edges,
            col_edges=col_edges,
            normalize_text=normalize_text,
            sanitize_text=sanitize_text,
        )
        rows = _trim_empty_outer_rows(rows)
        if not rows:
            continue
        out.append(
            PdfTableCandidate(
                page=page_number,
                page_height=page_height,
                bbox=bbox,
                rows=rows,
                confidence=_candidate_confidence(rows, bbox),
            )
        )
    return out


def _coerce_bbox(value: object) -> Optional[BBox]:
    if not value:
        return None
    try:
        parts = [float(item) for item in value]  # type: ignore[arg-type]
    except Exception:
        return None
    if len(parts) != 4:
        return None
    return (parts[0], parts[1], parts[2], parts[3])


def _page_height(page: object) -> float:
    rect = getattr(page, "rect", None)
    if rect is None:
        return 0.0
    return float(getattr(rect, "height", 0.0) or 0.0)


def _axis_edges(table: object, *, axis: str, bbox: BBox, expected_count: int) -> List[float]:
    edges: List[float] = [bbox[0], bbox[2]] if axis == "x" else [bbox[1], bbox[3]]
    for cell in getattr(table, "cells", None) or []:
        box = _coerce_bbox(cell)
        if box is None:
            continue
        if axis == "x":
            edges.extend([box[0], box[2]])
        else:
            edges.extend([box[1], box[3]])
    clustered = _cluster_numeric_edges(edges)
    if expected_count > 0 and len(clustered) < expected_count + 1:
        start, end = (bbox[0], bbox[2]) if axis == "x" else (bbox[1], bbox[3])
        step = (end - start) / expected_count
        return [start + step * idx for idx in range(expected_count + 1)]
    return clustered


def _cluster_numeric_edges(values: Sequence[float], *, tolerance: float = 2.0) -> List[float]:
    if not values:
        return []
    values = sorted(values)
    groups: List[List[float]] = [[values[0]]]
    for value in values[1:]:
        if abs(value - groups[-1][-1]) <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [sum(group) / len(group) for group in groups]


def _rebuild_rows_from_words(
    page: object,
    *,
    bbox: BBox,
    row_edges: List[float],
    col_edges: List[float],
    normalize_text: NormalizeText,
    sanitize_text: SanitizeText,
) -> List[List[str]]:
    cell_words: List[List[List[Tuple[float, float, str]]]] = [
        [[] for _ in range(len(col_edges) - 1)] for _ in range(len(row_edges) - 1)
    ]
    try:
        words = page.get_text("words")  # type: ignore[attr-defined]
    except Exception:
        words = []

    for word in words or []:
        if len(word) < 5:
            continue
        x0, y0, x1, y1, text = word[:5]
        text = sanitize_text(str(text or ""))
        if not text:
            continue
        cx = (float(x0) + float(x1)) / 2.0
        cy = (float(y0) + float(y1)) / 2.0
        if not _point_in_bbox(cx, cy, bbox, pad=3.0):
            continue
        row_idx = _find_interval(cy, row_edges)
        col_idx = _find_interval(cx, col_edges)
        if row_idx is None or col_idx is None:
            continue
        cell_words[row_idx][col_idx].append((float(y0), float(x0), text))

    rows: List[List[str]] = []
    for row in cell_words:
        rows.append([_join_cell_words(cell, normalize_text=normalize_text) for cell in row])
    return rows


def _point_in_bbox(x: float, y: float, bbox: BBox, *, pad: float = 0.0) -> bool:
    return bbox[0] - pad <= x <= bbox[2] + pad and bbox[1] - pad <= y <= bbox[3] + pad


def _find_interval(value: float, edges: List[float]) -> Optional[int]:
    for idx in range(len(edges) - 1):
        if edges[idx] - 1.0 <= value <= edges[idx + 1] + 1.0:
            return idx
    return None


def _join_cell_words(words: List[Tuple[float, float, str]], *, normalize_text: NormalizeText) -> str:
    if not words:
        return ""
    words = sorted(words, key=lambda item: (round(item[0] / 3.0), item[1]))
    lines: List[List[str]] = []
    current: List[str] = []
    current_y: Optional[float] = None
    for y0, _x0, text in words:
        if current_y is None or abs(y0 - current_y) <= 4.0:
            current.append(text)
            current_y = y0 if current_y is None else current_y
        else:
            lines.append(current)
            current = [text]
            current_y = y0
    if current:
        lines.append(current)
    return normalize_text("\n".join(_join_inline_parts(line) for line in lines))


def _join_inline_parts(parts: List[str]) -> str:
    out = ""
    for part in parts:
        if not part:
            continue
        if not out:
            out = part
        elif _is_cjk(out[-1]) or _is_cjk(part[0]):
            out += part
        else:
            out += " " + part
    return out


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _trim_empty_outer_rows(rows: List[List[str]]) -> List[List[str]]:
    start = 0
    end = len(rows)
    while start < end and not any(cell for cell in rows[start]):
        start += 1
    while end > start and not any(cell for cell in rows[end - 1]):
        end -= 1
    return rows[start:end]


def _is_substantive_table(cand: PdfTableCandidate) -> bool:
    if cand.col_count < 2 or cand.row_count < 3:
        return False
    if cand.width < 100.0 or cand.height < 35.0:
        return False
    non_empty = sum(1 for row in cand.rows for cell in row if cell)
    total_chars = sum(len(cell) for row in cand.rows for cell in row)
    density = non_empty / max(1, cand.row_count * cand.col_count)
    return non_empty >= 4 and total_chars >= 8 and density >= 0.28


def _candidate_confidence(rows: List[List[str]], bbox: BBox) -> float:
    col_count = max((len(row) for row in rows), default=0)
    non_empty = sum(1 for row in rows for cell in row if cell)
    density = non_empty / max(1, len(rows) * col_count)
    width = max(0.0, bbox[2] - bbox[0])
    if len(rows) >= 4 and col_count >= 3 and width >= 180:
        return 0.94 if density >= 0.45 else 0.88
    return 0.82


def _can_merge_continuation(prev: PdfTableCandidate, cand: PdfTableCandidate) -> bool:
    if cand.page != prev.page + 1:
        return False
    if prev.col_count < 2 or cand.col_count != prev.col_count:
        return False
    if prev.page_height and prev.bbox[3] < prev.page_height - 120.0:
        return False
    if cand.bbox[1] > 160.0:
        return False
    width_delta = abs(prev.width - cand.width) / max(prev.width, cand.width, 1.0)
    if width_delta > 0.20:
        return False
    non_empty = sum(1 for row in cand.rows for cell in row if cell)
    return non_empty >= 1
