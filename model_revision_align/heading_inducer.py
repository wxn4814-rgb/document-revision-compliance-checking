from __future__ import annotations

from typing import Callable, Dict, List, Optional, Pattern, Tuple, TYPE_CHECKING

from document_tree_nodes import RegionType, TitleSource

if TYPE_CHECKING:
    from document_tree_nodes import SectionNode

NormalizeText = Callable[[str], str]


def infer_heading_levels(candidates: List[dict]) -> None:
    for cand in candidates:
        if cand.get("numbered_level") is not None:
            cand["final_level"] = cand["numbered_level"]
        elif cand.get("is_major"):
            cand["final_level"] = 1
        else:
            cand["final_level"] = None

    def next_numbered_level(idx: int, max_ahead: int = 8) -> Optional[int]:
        for j in range(idx + 1, min(len(candidates), idx + 1 + max_ahead)):
            nxt = candidates[j]
            if nxt.get("numbered_level") is None and (nxt.get("style_level") is not None or nxt.get("is_major")):
                break
            lv = nxt.get("numbered_level")
            if lv is not None:
                return lv
        return None

    def prev_final_level(idx: int, max_back: int = 8) -> Optional[int]:
        for j in range(idx - 1, max(-1, idx - 1 - max_back), -1):
            lv = candidates[j].get("final_level")
            if lv is not None:
                return lv
        return None

    for i, cand in enumerate(candidates):
        if cand.get("final_level") is not None:
            continue
        style_lv = cand.get("style_level")
        next_num = next_numbered_level(i)
        prev_lv = prev_final_level(i) or 1

        if style_lv is not None:
            if style_lv == 1:
                if next_num and next_num > 1:
                    cand["final_level"] = max(1, next_num - 1)
                    cand["title_source"] = TitleSource.FORWARD_INFERENCE
                else:
                    cand["final_level"] = 1
            else:
                if prev_lv >= style_lv and next_num is None:
                    cand["final_level"] = prev_lv
                    cand["title_source"] = TitleSource.FORWARD_INFERENCE
                elif next_num and next_num > style_lv:
                    cand["final_level"] = next_num - 1
                    cand["title_source"] = TitleSource.FORWARD_INFERENCE
                else:
                    cand["final_level"] = style_lv
            continue

        if next_num and next_num > 1:
            cand["final_level"] = next_num - 1
            cand["title_source"] = TitleSource.FORWARD_INFERENCE
        else:
            cand["final_level"] = prev_lv
            cand["title_source"] = TitleSource.FORWARD_INFERENCE

    for i, cand in enumerate(candidates[:-1]):
        if cand.get("numbered_level") is None and not cand.get("is_major") and cand.get("style_level") in (None, 1):
            nxt = candidates[i + 1]
            if nxt.get("numbered_level") is not None and cand["final_level"] > max(1, nxt["numbered_level"] - 1):
                cand["final_level"] = max(1, nxt["numbered_level"] - 1)


def find_doc_title_indices(raw_items: List[dict]) -> List[int]:
    for i, item in enumerate(raw_items[:8]):
        if item.get("kind") != "paragraph" or not item.get("is_title_candidate") or not item.get("text"):
            continue

        indices = [i]
        base_page = item.get("page")
        base_font_size = float(item.get("font_size", 0.0) or 0.0)
        for j in range(i + 1, min(len(raw_items), i + 4)):
            nxt = raw_items[j]
            if nxt.get("kind") != "paragraph" or not nxt.get("text"):
                break
            if nxt.get("heading_candidate"):
                break
            if base_page is not None and nxt.get("page") != base_page:
                break
            if not nxt.get("is_title_candidate"):
                break
            nxt_font_size = float(nxt.get("font_size", 0.0) or 0.0)
            if base_font_size and nxt_font_size and abs(nxt_font_size - base_font_size) > 1.5:
                break
            indices.append(j)
        return indices
    return []


def find_doc_title(raw_items: List[dict], *, normalize_text: NormalizeText) -> Tuple[str, Optional[int]]:
    title_indices = find_doc_title_indices(raw_items)
    if not title_indices:
        return "", None
    title = normalize_text(" ".join(raw_items[idx].get("text", "") for idx in title_indices))
    return title, title_indices[-1]


def assign_regions(
    raw_items: List[dict],
    *,
    normalize_text: NormalizeText,
    toc_anchor_re: Pattern[str],
    toc_entry_re: Pattern[str],
    appendix_re: Pattern[str],
) -> Dict[int, RegionType]:
    _, title_idx = find_doc_title(raw_items, normalize_text=normalize_text)
    guide_idx = find_guide_anchor(raw_items, toc_anchor_re=toc_anchor_re)
    toc_start, toc_end = find_toc_span(raw_items, guide_idx, toc_entry_re=toc_entry_re)

    if toc_end is not None:
        body_search_start = toc_end + 1
    elif guide_idx is not None:
        body_search_start = guide_idx + 1
    elif title_idx is not None:
        body_search_start = title_idx + 1
    else:
        body_search_start = 0

    body_start = find_first_body_heading(raw_items, body_search_start)
    if body_start is None:
        body_start = find_first_body_heading(raw_items, 0)

    appendix_start = None
    if body_start is not None:
        for i in range(body_start, len(raw_items)):
            item = raw_items[i]
            if item.get("kind") == "paragraph" and appendix_re.match(item.get("text", "")):
                appendix_start = i
                break

    region_map: Dict[int, RegionType] = {}
    for i in range(len(raw_items)):
        if body_start is None:
            region_map[i] = RegionType.UNRESOLVED
            continue
        if title_idx is not None and i <= title_idx:
            region_map[i] = RegionType.COVER
        elif guide_idx is not None and i < guide_idx:
            region_map[i] = RegionType.COVER
        elif guide_idx is not None and i == guide_idx:
            region_map[i] = RegionType.PREFACE
        elif toc_start is not None and toc_start <= i <= toc_end:
            region_map[i] = RegionType.TOC
        elif i < body_start:
            region_map[i] = RegionType.PREFACE
        elif appendix_start is not None and i >= appendix_start:
            region_map[i] = RegionType.APPENDIX
        else:
            region_map[i] = RegionType.BODY
    return region_map


def is_toc_entry_item(item: dict, *, toc_entry_re: Pattern[str]) -> bool:
    if item.get("kind") != "paragraph":
        return False
    txt = item.get("text", "")
    if not txt:
        return False
    style_name = item.get("style_name", "") or ""
    return style_name.startswith("List") or bool(toc_entry_re.match(txt))


def find_guide_anchor(raw_items: List[dict], *, toc_anchor_re: Pattern[str]) -> Optional[int]:
    for i, item in enumerate(raw_items[:40]):
        if item.get("kind") == "paragraph" and toc_anchor_re.match(item.get("text", "")):
            return i
    return None


def find_toc_span(
    raw_items: List[dict],
    guide_idx: Optional[int],
    *,
    toc_entry_re: Pattern[str],
) -> Tuple[Optional[int], Optional[int]]:
    if guide_idx is None:
        return None, None
    toc_indices = [
        i
        for i in range(guide_idx + 1, min(len(raw_items), guide_idx + 30))
        if is_toc_entry_item(raw_items[i], toc_entry_re=toc_entry_re)
    ]
    if not toc_indices:
        return None, None
    runs = []
    run = [toc_indices[0]]
    for x in toc_indices[1:]:
        if x == run[-1] + 1:
            run.append(x)
        else:
            runs.append(run)
            run = [x]
    runs.append(run)
    best = max(runs, key=len)
    return (best[0], best[-1]) if len(best) >= 4 else (None, None)


def find_first_body_heading(raw_items: List[dict], search_start: int = 0) -> Optional[int]:
    best_idx, best_score = None, -999
    for i in range(search_start, len(raw_items)):
        item = raw_items[i]
        if item.get("kind") != "paragraph" or not item.get("text"):
            continue
        cand = item.get("heading_candidate")
        if not cand:
            continue
        sc = _body_heading_score(raw_items, i)
        if sc > best_score:
            best_idx, best_score = i, sc
        if sc >= 7:
            return i
    return best_idx if best_score >= 4 else None


def build_heading_path(section: "SectionNode", section_map: Dict[str, "SectionNode"]) -> List[str]:
    path = [section.title_text]
    cur_parent = section.parent_id
    while cur_parent:
        parent = section_map[cur_parent]
        path.append(parent.title_text)
        cur_parent = parent.parent_id
    return list(reversed(path))


def choose_attach_section(section_stack: List["SectionNode"]) -> Optional["SectionNode"]:
    return section_stack[-1] if section_stack else None


def _body_heading_score(raw_items: List[dict], i: int) -> int:
    item = raw_items[i]
    cand = item.get("heading_candidate")
    if not cand:
        return -999
    score = 0
    if cand.get("numbered_level") == 1 or cand.get("is_major"):
        score += 4
    if cand.get("style_level") == 1:
        score += 2

    long_para = 0
    for j in range(i + 1, min(len(raw_items), i + 8)):
        nxt = raw_items[j]
        if nxt.get("kind") == "table":
            score += 1
        elif nxt.get("kind") == "paragraph":
            ntxt = nxt.get("text", "")
            if not ntxt:
                continue
            nc = nxt.get("heading_candidate")
            if nc and nc.get("numbered_level") in (2, 3):
                score += 2
            elif not nc and len(ntxt) >= 20:
                long_para += 1
    score += min(long_para, 3)
    return score
