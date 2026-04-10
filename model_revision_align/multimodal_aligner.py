
from __future__ import annotations

"""
tree_multimodal_aligner.py

基于文档树（DocumentRoot.meta["tables"/"images"/"formulas"]）的多模态对比模块。
保留旧版的两个成熟思路：
1. 表格：先 exact hash，再 cell-diff
2. 图片：先高置信配对，再序列对齐
并补一个轻量的公式对齐。

用法示例：
    from document_tree_builder_multimodal_enhanced import build_document_tree
    from tree_multimodal_aligner import align_multimodal

    old_root = build_document_tree("v1.docx")
    new_root = build_document_tree("v2.docx")
    result = align_multimodal(old_root, new_root)
"""

import hashlib
import math
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
import io


# -------------------------
# 数据结构
# -------------------------

@dataclass
class MultiModalMatch:
    modality: str                  # table / image / formula
    relation: str                  # match / modified / moved / add / delete
    old_id: Optional[str]
    new_id: Optional[str]
    score: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiModalResult:
    table_matches: List[MultiModalMatch] = field(default_factory=list)
    image_matches: List[MultiModalMatch] = field(default_factory=list)
    formula_matches: List[MultiModalMatch] = field(default_factory=list)

    def all_matches(self) -> List[MultiModalMatch]:
        return self.table_matches + self.image_matches + self.formula_matches


# -------------------------
# 通用工具
# -------------------------

def _norm(text: str) -> str:
    if text is None:
        return ""
    return " ".join(str(text).replace("\u3000", " ").split()).strip()


def _ratio(a: str, b: str) -> float:
    a = _norm(a)
    b = _norm(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _heading_sim(h1: Sequence[str], h2: Sequence[str]) -> float:
    s1 = " > ".join(h1 or [])
    s2 = " > ".join(h2 or [])
    return _ratio(s1, s2)


def _text_hash(text: str) -> str:
    return hashlib.md5(_norm(text).encode("utf-8")).hexdigest()


def _avg_best_match(strings_a: Sequence[str], strings_b: Sequence[str]) -> float:
    if not strings_a and not strings_b:
        return 1.0
    if not strings_a or not strings_b:
        return 0.0
    vals = []
    for a in strings_a:
        vals.append(max((_ratio(a, b) for b in strings_b), default=0.0))
    return sum(vals) / max(len(vals), 1)


# -------------------------
# 表格对齐
# -------------------------

def _heading_key(path: Sequence[str]) -> str:
    return " > ".join([_norm(x) for x in (path or []) if _norm(x)])


def _section_anchor(path: Sequence[str]) -> str:
    if not path:
        return ""
    last = _norm((path or [""])[-1])
    if not last:
        return ""
    m = re.match(r"^([0-9]+(?:\.[0-9A-Za-z]+)*)", last)
    if m:
        return m.group(1)
    return last


def _same_table_section(t1, t2) -> bool:
    a1 = _section_anchor(getattr(t1, "heading_path", []) or [])
    a2 = _section_anchor(getattr(t2, "heading_path", []) or [])
    if a1 and a2 and a1 == a2:
        return True
    sim = _heading_sim(getattr(t1, "heading_path", []) or [], getattr(t2, "heading_path", []) or [])
    return sim >= 0.97


def table_hash(rows: List[List[str]]) -> str:
    text = "|".join(["#".join(map(lambda x: _norm(str(x)), row)) for row in rows])
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def table_cell_diff(t1: List[List[str]], t2: List[List[str]]) -> List[Dict[str, Any]]:
    changes = []
    rows = max(len(t1), len(t2))
    for i in range(rows):
        r1 = t1[i] if i < len(t1) else []
        r2 = t2[i] if i < len(t2) else []
        cols = max(len(r1), len(r2))
        for j in range(cols):
            c1 = _norm(r1[j]) if j < len(r1) else ""
            c2 = _norm(r2[j]) if j < len(r2) else ""
            if c1 != c2:
                changes.append({"row": i, "col": j, "old": c1, "new": c2})
    return changes


def _table_shape_sim(t1, t2) -> float:
    r1, r2 = len(t1.rows), len(t2.rows)
    c1 = max((len(r) for r in t1.rows), default=0)
    c2 = max((len(r) for r in t2.rows), default=0)
    if max(r1, r2, c1, c2) == 0:
        return 1.0
    row_sim = 1 - abs(r1 - r2) / max(r1, r2, 1)
    col_sim = 1 - abs(c1 - c2) / max(c1, c2, 1)
    return 0.5 * row_sim + 0.5 * col_sim


def _table_header_sim(t1, t2) -> float:
    h1 = t1.rows[0] if t1.rows else []
    h2 = t2.rows[0] if t2.rows else []
    return _avg_best_match(list(map(str, h1)), list(map(str, h2)))


def _table_caption_sim(t1, t2) -> float:
    return _ratio(getattr(t1, "caption", "") or "", getattr(t2, "caption", "") or "")


def _table_position_shift(t1, t2) -> float:
    o1 = getattr(t1, "order_index", 0) or 0
    o2 = getattr(t2, "order_index", 0) or 0
    return abs(o1 - o2)


def _table_caption_changed(t1, t2) -> bool:
    c1 = _norm(getattr(t1, "caption", "") or "")
    c2 = _norm(getattr(t2, "caption", "") or "")
    return bool(c1 or c2) and c1 != c2


def _table_score(t1, t2) -> Tuple[float, Dict[str, float], List[Dict[str, Any]]]:
    hsim = 1.0 if table_hash(t1.rows) == table_hash(t2.rows) else 0.0
    diffs = table_cell_diff(t1.rows, t2.rows)
    total_cells = max(len(t1.rows) * max((len(r) for r in t1.rows), default=1), len(t2.rows) * max((len(r) for r in t2.rows), default=1), 1)
    cell_sim = 1.0 - len(diffs) / total_cells
    shape_sim = _table_shape_sim(t1, t2)
    header_sim = _table_header_sim(t1, t2)
    caption_sim = _table_caption_sim(t1, t2)
    path_sim = _heading_sim(getattr(t1, "heading_path", []) or [], getattr(t2, "heading_path", []) or [])
    same_section = 1.0 if _same_table_section(t1, t2) else 0.0
    pos_bonus = 1.0 if _table_position_shift(t1, t2) <= 5 else max(0.0, 1.0 - (_table_position_shift(t1, t2) - 5) / 20.0)
    score = (
        0.40 * hsim +
        0.22 * cell_sim +
        0.12 * shape_sim +
        0.10 * header_sim +
        0.08 * caption_sim +
        0.06 * path_sim +
        0.02 * same_section
    )
    if hsim < 1.0:
        score += 0.04 * pos_bonus
    return min(score, 1.0), {
        "hash": hsim,
        "cell": cell_sim,
        "shape": shape_sim,
        "header": header_sim,
        "caption": caption_sim,
        "path": path_sim,
        "same_section": same_section,
        "position_bonus": pos_bonus,
    }, diffs


def align_tables(old_tables: List[Any], new_tables: List[Any],
                 exact_diff_threshold: int = 3,
                 loose_diff_threshold: int = 10,
                 modified_threshold: float = 0.72,
                 moved_threshold: float = 0.88) -> List[MultiModalMatch]:
    matches: List[MultiModalMatch] = []
    used_new: set[int] = set()
    matched_old_ids: set[str] = set()

    def add_pair(t1, t2, relation: str, score: float, details: Dict[str, Any]):
        matches.append(MultiModalMatch(
            modality="table",
            relation=relation,
            old_id=t1.table_id if t1 else None,
            new_id=t2.table_id if t2 else None,
            score=float(score),
            details=details or {},
        ))
        if t2 is not None:
            for idx, cand in enumerate(new_tables):
                if cand.table_id == t2.table_id:
                    used_new.add(idx)
                    break
        if t1 is not None:
            matched_old_ids.add(t1.table_id)

    # 1) exact hash，先在同 section 内匹配，避免跨章节误绑和伪 moved
    for t1 in old_tables:
        candidates = []
        for j, t2 in enumerate(new_tables):
            if j in used_new:
                continue
            if table_hash(t1.rows) != table_hash(t2.rows):
                continue
            if not _same_table_section(t1, t2):
                continue
            candidates.append((j, _table_position_shift(t1, t2), _table_caption_sim(t1, t2)))
        if candidates:
            candidates.sort(key=lambda x: (x[1], -x[2]))
            j = candidates[0][0]
            t2 = new_tables[j]
            rel = "modified" if _table_caption_changed(t1, t2) else "match"
            add_pair(t1, t2, rel, 1.0, {"changes": [], "reason": "exact_hash_same_section"})

    # 2) exact hash 全局兜底：只在 section 真变化时输出 moved
    for t1 in old_tables:
        if t1.table_id in matched_old_ids:
            continue
        candidates = []
        for j, t2 in enumerate(new_tables):
            if j in used_new:
                continue
            if table_hash(t1.rows) != table_hash(t2.rows):
                continue
            candidates.append((j, _heading_sim(t1.heading_path, t2.heading_path), _table_position_shift(t1, t2), _table_caption_sim(t1, t2)))
        if candidates:
            candidates.sort(key=lambda x: (-x[1], x[2], -x[3]))
            j = candidates[0][0]
            t2 = new_tables[j]
            rel = "modified" if _table_caption_changed(t1, t2) else ("match" if _same_table_section(t1, t2) else "moved")
            add_pair(t1, t2, rel, 1.0, {"changes": [], "reason": "exact_hash_global"})

    # 3) modified / near-match。优先同 section 候选，再做全局兜底
    for t1 in old_tables:
        if t1.table_id in matched_old_ids:
            continue

        local_candidates = []
        global_candidates = []
        for j, t2 in enumerate(new_tables):
            if j in used_new:
                continue
            score, breakdown, diffs = _table_score(t1, t2)
            if len(diffs) <= exact_diff_threshold:
                score = max(score, 0.96)
            elif len(diffs) <= loose_diff_threshold:
                score = max(score, 0.84)
            item = (score, j, breakdown, diffs)
            if _same_table_section(t1, t2):
                local_candidates.append(item)
            else:
                global_candidates.append(item)

        candidate_pool = local_candidates if local_candidates else global_candidates
        if not candidate_pool:
            add_pair(t1, None, "delete", 0.0, {})
            continue

        candidate_pool.sort(key=lambda x: x[0], reverse=True)
        best, best_j, best_breakdown, best_diffs = candidate_pool[0]
        if best < modified_threshold:
            add_pair(t1, None, "delete", 0.0, {})
            continue

        t2 = new_tables[best_j]
        same_section = _same_table_section(t1, t2)
        caption_changed = _table_caption_changed(t1, t2)
        if len(best_diffs or []) == 0:
            if caption_changed:
                rel = "modified"
            else:
                rel = "match" if same_section else ("moved" if best >= moved_threshold else "modified")
        else:
            rel = "modified"
        add_pair(t1, t2, rel, best, {"changes": best_diffs or [], "breakdown": best_breakdown or {}})

    # 4) add
    for j, t2 in enumerate(new_tables):
        if j not in used_new:
            matches.append(MultiModalMatch(
                modality="table",
                relation="add",
                old_id=None,
                new_id=t2.table_id,
                score=0.0,
                details={}
            ))

    return matches


# -------------------------
# 图片对齐
# -------------------------

def _extract_image_bytes(img: Any) -> Optional[bytes]:
    raw = getattr(img, "raw_meta", {}) or {}
    img_bytes = raw.get("image_bytes")
    if isinstance(img_bytes, (bytes, bytearray)) and img_bytes:
        return bytes(img_bytes)
    return None


def _open_image_from_bytes(b: bytes) -> Optional[Image.Image]:
    try:
        im = Image.open(io.BytesIO(b))
        return im.convert("RGB")
    except Exception:
        return None


def _dhash(im: Image.Image, hash_size: int = 16) -> int:
    gray = im.resize((hash_size + 1, hash_size)).convert("L")
    pixels = list(gray.getdata())
    width = hash_size + 1
    bits = 0
    bit_index = 0
    for y in range(hash_size):
        row = y * width
        for x in range(hash_size):
            left = pixels[row + x]
            right = pixels[row + x + 1]
            if left > right:
                bits |= (1 << bit_index)
            bit_index += 1
    return bits


def _hamming_ratio(h1: int, h2: int, bit_len: int = 256) -> float:
    dist = (h1 ^ h2).bit_count()
    return 1.0 - dist / bit_len


def _hist_sim(im1: Image.Image, im2: Image.Image) -> float:
    h1 = im1.resize((128, 128)).histogram()
    h2 = im2.resize((128, 128)).histogram()
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0
    num = 0.0
    den1 = 0.0
    den2 = 0.0
    for a, b in zip(h1, h2):
        num += a * b
        den1 += a * a
        den2 += b * b
    if den1 <= 0 or den2 <= 0:
        return 0.0
    return num / ((den1 ** 0.5) * (den2 ** 0.5))


def _visual_sim(i1: Any, i2: Any) -> Tuple[float, Dict[str, float]]:
    b1 = _extract_image_bytes(i1)
    b2 = _extract_image_bytes(i2)
    if not b1 or not b2:
        return 0.0, {"exact": 0.0, "dhash": 0.0, "hist": 0.0}

    md5_1 = hashlib.md5(b1).hexdigest()
    md5_2 = hashlib.md5(b2).hexdigest()
    if md5_1 == md5_2:
        return 1.0, {"exact": 1.0, "dhash": 1.0, "hist": 1.0}

    im1 = _open_image_from_bytes(b1)
    im2 = _open_image_from_bytes(b2)
    if im1 is None or im2 is None:
        return 0.0, {"exact": 0.0, "dhash": 0.0, "hist": 0.0}

    dh = _hamming_ratio(_dhash(im1), _dhash(im2), bit_len=256)
    hs = _hist_sim(im1, im2)
    score = 0.7 * dh + 0.3 * hs
    return score, {"exact": 0.0, "dhash": dh, "hist": hs}


def _image_exact_signature(img: Any) -> str:
    raw = getattr(img, "raw_meta", {}) or {}
    img_bytes = raw.get("image_bytes")
    if isinstance(img_bytes, (bytes, bytearray)) and img_bytes:
        return hashlib.md5(bytes(img_bytes)).hexdigest()
    parts = [
        _norm(getattr(img, "image_name", "") or ""),
        _norm(getattr(img, "caption", "") or ""),
        str(raw.get("byte_size", "")),
    ]
    return _text_hash("|".join(parts))


def _caption_equal_strict(i1: Any, i2: Any) -> bool:
    c1 = _norm(getattr(i1, "caption", "") or "")
    c2 = _norm(getattr(i2, "caption", "") or "")
    return c1 == c2


def _image_section_sim(i1: Any, i2: Any) -> float:
    return _heading_sim(getattr(i1, "heading_path", []), getattr(i2, "heading_path", []))


def _image_exact_match_candidates(old_images: List[Any], new_images: List[Any]) -> List[Tuple[float, float, float, int, int]]:
    pairs: List[Tuple[float, float, float, int, int]] = []
    for i, old_img in enumerate(old_images):
        old_sig = _image_exact_signature(old_img)
        for j, new_img in enumerate(new_images):
            if old_sig != _image_exact_signature(new_img):
                continue
            path_sim = _image_section_sim(old_img, new_img)
            order_shift = abs((getattr(old_img, "order_index", 0) or 0) - (getattr(new_img, "order_index", 0) or 0))
            order_score = 1.0 if order_shift <= 2 else max(0.0, 1.0 - (order_shift - 2) / 40.0)
            caption_score = 1.0 if _caption_equal_strict(old_img, new_img) else 0.0
            pairs.append((path_sim, caption_score, order_score, i, j))
    pairs.sort(reverse=True)
    return pairs


def _classify_exact_image_relation(i1: Any, i2: Any, bd: Dict[str, float]) -> str:
    path_sim = bd["path"]
    order_shift = abs((getattr(i1, "order_index", 0) or 0) - (getattr(i2, "order_index", 0) or 0))
    if path_sim >= 0.97:
        return "match"
    if path_sim >= 0.60 or order_shift > 2:
        return "moved"
    return "match"


def _image_score(i1: Any, i2: Any) -> Tuple[float, Dict[str, float]]:
    raw1 = getattr(i1, "raw_meta", {}) or {}
    raw2 = getattr(i2, "raw_meta", {}) or {}

    visual, visual_breakdown = _visual_sim(i1, i2)
    exact = 1.0 if _image_exact_signature(i1) == _image_exact_signature(i2) else 0.0
    name_sim = _ratio(getattr(i1, "image_name", "") or "", getattr(i2, "image_name", "") or "")
    caption_sim = _ratio(getattr(i1, "caption", "") or "", getattr(i2, "caption", "") or "")
    path_sim = _heading_sim(getattr(i1, "heading_path", []), getattr(i2, "heading_path", []))

    size1 = raw1.get("byte_size", 0) or 0
    size2 = raw2.get("byte_size", 0) or 0
    if size1 == 0 and size2 == 0:
        size_sim = 0.5
    else:
        size_sim = 1.0 - abs(size1 - size2) / max(size1, size2, 1)

    order_shift = abs((getattr(i1, "order_index", 0) or 0) - (getattr(i2, "order_index", 0) or 0))
    order_sim = 1.0 if order_shift <= 1 else (0.85 if order_shift <= 3 else 0.55)

    # 图片本体优先，caption 只做第二优先级，path/order/name/size 只做弱辅助
    score = (
        0.78 * max(visual, exact) +
        0.12 * caption_sim +
        0.04 * path_sim +
        0.03 * name_sim +
        0.02 * size_sim +
        0.01 * order_sim
    )
    return score, {
        "visual": visual,
        "dhash": visual_breakdown["dhash"],
        "hist": visual_breakdown["hist"],
        "exact": exact,
        "name": name_sim,
        "caption": caption_sim,
        "path": path_sim,
        "size": size_sim,
        "order": order_sim,
    }


def _build_image_matrices(old_images: List[Any], new_images: List[Any]):
    scores: List[List[float]] = []
    breakdowns: List[List[Dict[str, float]]] = []
    visuals: List[List[float]] = []
    for i1 in old_images:
        row_s = []
        row_b = []
        row_v = []
        for i2 in new_images:
            s, b = _image_score(i1, i2)
            row_s.append(s)
            row_b.append(b)
            row_v.append(max(b["visual"], b["exact"]))
        scores.append(row_s)
        breakdowns.append(row_b)
        visuals.append(row_v)
    return scores, breakdowns, visuals


def _row_col_best(matrix: List[List[float]]) -> Tuple[List[float], List[float]]:
    n = len(matrix)
    m = len(matrix[0]) if n else 0
    row_best = [max(row, default=0.0) for row in matrix]
    col_best = [0.0] * m
    for j in range(m):
        col_best[j] = max((matrix[i][j] for i in range(n)), default=0.0)
    return row_best, col_best


def _admissible_image_pairs(
    visuals: List[List[float]],
    scores: List[List[float]],
    min_visual: float,
    row_margin: float = 0.05,
    col_margin: float = 0.05,
    score_margin: float = 0.08,
) -> List[List[bool]]:
    n = len(visuals)
    m = len(visuals[0]) if n else 0
    row_best_v, col_best_v = _row_col_best(visuals)
    row_best_s, col_best_s = _row_col_best(scores)
    admissible = [[False] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            v = visuals[i][j]
            s = scores[i][j]
            if v < min_visual:
                continue
            if v + 1e-9 < row_best_v[i] - row_margin:
                continue
            if v + 1e-9 < col_best_v[j] - col_margin:
                continue
            # 如果融合分明显不是两边的优质候选，也不允许进入配对
            if s + 1e-9 < row_best_s[i] - score_margin and s + 1e-9 < col_best_s[j] - score_margin:
                continue
            admissible[i][j] = True
    return admissible


def _classify_image_relation(
    i1: Any,
    i2: Any,
    bd: Dict[str, float],
    modify_threshold: float,
    unchanged_threshold: float
) -> str:
    visual = max(bd["visual"], bd["exact"])
    path_sim = bd["path"]
    order_sim = bd["order"]
    caption_equal = _caption_equal_strict(i1, i2)

    if bd["exact"] >= 1.0:
        return _classify_exact_image_relation(i1, i2, bd)

    fused = (
        0.78 * visual +
        0.12 * bd["caption"] +
        0.04 * path_sim +
        0.03 * bd["name"] +
        0.02 * bd["size"] +
        0.01 * order_sim
    )

    # 先由视觉判断能否认为是同一图片对象
    if visual < modify_threshold:
        return "unpairable"

    # caption 只要不严格一致，就不能是 match / moved
    if not caption_equal:
        return "modified"

    # 只有视觉高 + caption严格一致，才允许 match / moved
    if fused >= unchanged_threshold:
        if path_sim < 0.99 or order_sim < 0.45:
            return "moved"
        return "match"

    return "modified"

def _seq_align(scores: list[list[float]], gap_penalty: float = -0.45):
    n = len(scores)
    m = len(scores[0]) if n else 0
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    path = [[0] * (m + 1) for _ in range(n + 1)]  # 0 diag, 1 up, 2 left

    for i in range(1, n + 1):
        dp[i][0] = i * gap_penalty
        path[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j * gap_penalty
        path[0][j] = 2

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = dp[i - 1][j - 1] + scores[i - 1][j - 1]
            delete = dp[i - 1][j] + gap_penalty
            insert = dp[i][j - 1] + gap_penalty
            best = max(match, delete, insert)
            dp[i][j] = best
            path[i][j] = 0 if best == match else (1 if best == delete else 2)

    out = []
    i, j = n, m
    while i > 0 or j > 0:
        move = path[i][j] if i > 0 and j > 0 else (1 if i > 0 else 2)
        if move == 0:
            out.append(("match", i - 1, j - 1, scores[i - 1][j - 1]))
            i -= 1
            j -= 1
        elif move == 1:
            out.append(("delete", i - 1, -1, 0.0))
            i -= 1
        else:
            out.append(("add", -1, j - 1, 0.0))
            j -= 1

    out.reverse()
    return out

def align_images(old_images: List[Any], new_images: List[Any],
                 pre_match_threshold: float = 0.6,
                 modify_threshold: float = 0.65,
                 unchanged_threshold: float = 0.88,
                 visual_gate: float = 0.65,
                 visual_margin: float = 0.08,
                 score_margin: float = 0.08) -> List[MultiModalMatch]:
    matches: List[MultiModalMatch] = []

    if not old_images and not new_images:
        return matches
    if not old_images:
        return [MultiModalMatch("image", "add", None, img.image_id, 0.0, {}) for img in new_images]
    if not new_images:
        return [MultiModalMatch("image", "delete", img.image_id, None, 0.0, {}) for img in old_images]

    scores, breakdown, visuals = _build_image_matrices(old_images, new_images)
    admissible = _admissible_image_pairs(
        visuals, scores, min_visual=visual_gate,
        row_margin=visual_margin, col_margin=visual_margin, score_margin=score_margin
    )

    used_i: set[int] = set()
    used_j: set[int] = set()

    for _path_sim, _caption_score, _order_score, i, j in _image_exact_match_candidates(old_images, new_images):
        if i in used_i or j in used_j:
            continue
        _, bd = _image_score(old_images[i], new_images[j])
        rel = _classify_exact_image_relation(old_images[i], new_images[j], bd)
        used_i.add(i)
        used_j.add(j)
        matches.append(MultiModalMatch(
            modality="image",
            relation=rel,
            old_id=old_images[i].image_id,
            new_id=new_images[j].image_id,
            score=float(max(bd["visual"], bd["exact"])),
            details={"breakdown": bd, "reason": "exact_signature"}
        ))

    pairs = []
    for i in range(len(old_images)):
        for j in range(len(new_images)):
            if i in used_i or j in used_j:
                continue
            if not admissible[i][j]:
                continue
            bd = breakdown[i][j]
            visual = max(bd["visual"], bd["exact"])
            pairs.append((bd["path"], visual, bd["caption"], scores[i][j], -abs(i - j), i, j))
    pairs.sort(reverse=True)

    for path, visual, cap, score, neg_dist, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        if visual < pre_match_threshold:
            continue
        used_i.add(i)
        used_j.add(j)
        bd = breakdown[i][j]
        rel = _classify_image_relation(old_images[i], new_images[j], bd, modify_threshold=modify_threshold, unchanged_threshold=unchanged_threshold)
        if rel == "unpairable":
            used_i.remove(i)
            used_j.remove(j)
            continue
        matches.append(MultiModalMatch(
            modality="image",
            relation=rel,
            old_id=old_images[i].image_id,
            new_id=new_images[j].image_id,
            score=float(scores[i][j]),
            details={"breakdown": bd}
        ))

    rem_i = [i for i in range(len(old_images)) if i not in used_i]
    rem_j = [j for j in range(len(new_images)) if j not in used_j]

    rem_scores: List[List[float]] = []
    for i in rem_i:
        row = []
        for j in rem_j:
            row.append(scores[i][j] if admissible[i][j] else -1e6)
        rem_scores.append(row)

    aligned = _seq_align(rem_scores) if rem_i or rem_j else []

    matched_rem_i = set()
    matched_rem_j = set()

    for typ, ii, jj, score in aligned:
        if typ == "match":
            i = rem_i[ii]
            j = rem_j[jj]
            if not admissible[i][j]:
                continue
            bd = breakdown[i][j]
            rel = _classify_image_relation(old_images[i], new_images[j], bd, modify_threshold=modify_threshold, unchanged_threshold=unchanged_threshold)
            if rel == "unpairable":
                continue
            matches.append(MultiModalMatch(
                modality="image",
                relation=rel,
                old_id=old_images[i].image_id,
                new_id=new_images[j].image_id,
                score=float(scores[i][j]),
                details={"breakdown": bd}
            ))
            matched_rem_i.add(i)
            matched_rem_j.add(j)

    for i in rem_i:
        if i not in matched_rem_i:
            matches.append(MultiModalMatch("image", "delete", old_images[i].image_id, None, 0.0, {}))
    for j in rem_j:
        if j not in matched_rem_j:
            matches.append(MultiModalMatch("image", "add", None, new_images[j].image_id, 0.0, {}))

    return matches


def _formula_norm(f: Any) -> str:
    txt = _norm(getattr(f, "text", "") or "")
    txt = txt.replace(" ", "")
    return txt


def _formula_score(f1: Any, f2: Any) -> Tuple[float, Dict[str, float]]:
    t1 = _formula_norm(f1)
    t2 = _formula_norm(f2)
    text_sim = _ratio(t1, t2)
    type_sim = 1.0 if str(getattr(f1, "formula_type", "")) == str(getattr(f2, "formula_type", "")) else 0.5
    path_sim = _heading_sim(getattr(f1, "heading_path", []), getattr(f2, "heading_path", []))
    order_shift = abs((getattr(f1, "order_index", 0) or 0) - (getattr(f2, "order_index", 0) or 0))
    order_sim = 1.0 if order_shift <= 1 else (0.8 if order_shift <= 3 else 0.5)
    score = 0.55 * text_sim + 0.15 * type_sim + 0.15 * path_sim + 0.15 * order_sim
    return score, {"text": text_sim, "type": type_sim, "path": path_sim, "order": order_sim}


def align_formulas(old_formulas: List[Any], new_formulas: List[Any],
                   match_threshold: float = 0.98,
                   modify_threshold: float = 0.72) -> List[MultiModalMatch]:
    matches: List[MultiModalMatch] = []
    used_new: set[int] = set()

    # 先 exact
    norm_to_new: Dict[str, List[int]] = {}
    for j, f2 in enumerate(new_formulas):
        norm_to_new.setdefault(_formula_norm(f2), []).append(j)

    for f1 in old_formulas:
        key = _formula_norm(f1)
        if key in norm_to_new:
            picked = None
            for j in norm_to_new[key]:
                if j not in used_new:
                    picked = j
                    break
            if picked is not None:
                f2 = new_formulas[picked]
                used_new.add(picked)
                rel = "moved" if _heading_sim(f1.heading_path, f2.heading_path) < 0.99 or abs((f1.order_index or 0) - (f2.order_index or 0)) > 2 else "match"
                matches.append(MultiModalMatch("formula", rel, f1.formula_id, f2.formula_id, 1.0, {"reason": "exact"}))

    # 再 modified
    for f1 in old_formulas:
        if any(m.old_id == f1.formula_id for m in matches):
            continue
        best = None
        best_j = None
        best_breakdown = None
        for j, f2 in enumerate(new_formulas):
            if j in used_new:
                continue
            score, breakdown = _formula_score(f1, f2)
            if best is None or score > best:
                best = score
                best_j = j
                best_breakdown = breakdown
        if best_j is not None and best is not None and best >= modify_threshold:
            used_new.add(best_j)
            f2 = new_formulas[best_j]
            rel = "modified" if best < match_threshold else "match"
            if rel == "match" and (best_breakdown["path"] < 0.99 or best_breakdown["order"] < 0.8):
                rel = "moved"
            matches.append(MultiModalMatch("formula", rel, f1.formula_id, f2.formula_id, float(best), {"breakdown": best_breakdown}))
        else:
            matches.append(MultiModalMatch("formula", "delete", f1.formula_id, None, 0.0, {}))

    for j, f2 in enumerate(new_formulas):
        if j not in used_new:
            matches.append(MultiModalMatch("formula", "add", None, f2.formula_id, 0.0, {}))

    return matches


# -------------------------
# 总入口
# -------------------------

def _safe_meta_list(root: Any, key: str) -> List[Any]:
    meta = getattr(root, "meta", {}) or {}
    vals = meta.get(key, [])
    return list(vals) if vals is not None else []


def align_multimodal(old_root: Any, new_root: Any) -> MultiModalResult:
    old_tables = _safe_meta_list(old_root, "tables")
    new_tables = _safe_meta_list(new_root, "tables")
    old_images = _safe_meta_list(old_root, "images")
    new_images = _safe_meta_list(new_root, "images")
    old_formulas = _safe_meta_list(old_root, "formulas")
    new_formulas = _safe_meta_list(new_root, "formulas")

    return MultiModalResult(
        table_matches=align_tables(old_tables, new_tables),
        image_matches=align_images(old_images, new_images),
        formula_matches=align_formulas(old_formulas, new_formulas),
    )


def format_multimodal_result(result: MultiModalResult) -> str:
    out: List[str] = []
    out.append("MultiModal Alignment")
    out.append("=" * 80)

    def dump(title: str, items: List[MultiModalMatch]):
        out.append(f"[{title}]")
        if not items:
            out.append("  (none)")
            return
        for m in items:
            out.append(
                f"- {m.relation.upper():8s} | old={m.old_id or '-'} -> new={m.new_id or '-'} | score={m.score:.3f}"
            )
            if m.details:
                keys = ", ".join(sorted(m.details.keys()))
                out.append(f"  details: {keys}")

    dump("Tables", result.table_matches)
    out.append("")
    dump("Images", result.image_matches)
    out.append("")
    dump("Formulas", result.formula_matches)

    return "\n".join(out) + "\n"
