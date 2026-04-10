
from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re

# Try local import first
try:
    from node.document_tree_nodes import DocumentRoot, RegionNode, RegionType, SectionNode
except Exception:
    import sys
    here = Path(__file__).resolve().parent
    candidate = here.parent / 'final_tree_builder'
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
    from document_tree_nodes import DocumentRoot, RegionNode, RegionType, SectionNode  # type: ignore


# -----------------------------
# Result data structures
# -----------------------------

@dataclass
class RegionAlignment:
    old_region_type: str
    new_region_type: str
    status: str  # matched / added / deleted


@dataclass
class SectionAlignment:
    old_section_id: Optional[str]
    new_section_id: Optional[str]
    status: str  # matched / renamed / moved / added / deleted
    level_old: Optional[int]
    level_new: Optional[int]
    score: float = 0.0
    title_score: float = 0.0
    number_score: float = 0.0
    path_score: float = 0.0
    order_score: float = 0.0
    page_score: float = 0.0
    subtree_score: float = 0.0
    old_title: str = ""
    new_title: str = ""
    old_path: str = ""
    new_path: str = ""
    reason: str = ""
    children: List["SectionAlignment"] = field(default_factory=list)


@dataclass
class TreeAlignmentResult:
    doc_old: str
    doc_new: str
    region_alignments: List[RegionAlignment] = field(default_factory=list)
    section_alignments: List[SectionAlignment] = field(default_factory=list)
    unmatched_old_regions: List[str] = field(default_factory=list)
    unmatched_new_regions: List[str] = field(default_factory=list)

    def flatten_sections(self) -> List[SectionAlignment]:
        out: List[SectionAlignment] = []
        def dfs(items: List[SectionAlignment]):
            for x in items:
                out.append(x)
                dfs(x.children)
        dfs(self.section_alignments)
        return out


# -----------------------------
# Text normalization helpers
# -----------------------------

APPENDIX_PREFIX_RE = re.compile(r"^附录\s*[A-ZＡ-Ｚ一二三四五六七八九十]?\s*")
NUM_PREFIX_RE = re.compile(r"^(第[一二三四五六七八九十百千万\d]+章\s*|\d+(?:\.\d+){0,5}\s*)")
WS_RE = re.compile(r"\s+")


def normalize_title(text: str) -> str:
    text = text or ""
    text = text.replace("\u3000", " ")
    text = WS_RE.sub(" ", text).strip()
    text = APPENDIX_PREFIX_RE.sub("", text)
    text = NUM_PREFIX_RE.sub("", text)
    return text.strip(" :：-—")


def extract_number_prefix(section: SectionNode) -> str:
    if getattr(section, "number_prefix", None):
        return str(section.number_prefix).strip()
    text = section.title_text or ""
    m = re.match(r"^(第[一二三四五六七八九十百千万\d]+章|\d+(?:\.\d+){0,5}|附录\s*[A-ZＡ-Ｚ一二三四五六七八九十]?)", text)
    return m.group(1).strip() if m else ""


def tokenize_mixed(text: str) -> List[str]:
    text = normalize_title(text).lower()
    toks = re.findall(r"[a-z]+|\d+(?:\.\d+)*", text)
    zh = re.sub(r"[^\u4e00-\u9fff]", "", text)
    if len(zh) == 1:
        toks.append(zh)
    elif len(zh) >= 2:
        toks.extend(zh[i:i+2] for i in range(len(zh)-1))
    return toks


def token_jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize_mixed(a)), set(tokenize_mixed(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def seq_ratio(a: str, b: str) -> float:
    a = normalize_title(a)
    b = normalize_title(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def title_similarity(a: str, b: str) -> float:
    s1 = seq_ratio(a, b)
    s2 = token_jaccard(a, b)
    na, nb = normalize_title(a), normalize_title(b)
    contain = 1.0 if (na and nb and (na in nb or nb in na)) else 0.0
    return min(1.0, 0.55 * s1 + 0.35 * s2 + 0.10 * contain)


def leading_prefix_similarity(a: str, b: str) -> float:
    na = re.sub(r"\s+", "", normalize_title(a))
    nb = re.sub(r"\s+", "", normalize_title(b))
    if not na or not nb:
        return 0.0
    common = 0
    for ca, cb in zip(na, nb):
        if ca != cb:
            break
        common += 1
    if common == 0:
        return 0.0
    return common / max(len(na), len(nb))


def number_similarity(a: str, b: str) -> float:
    a = (a or "").strip()
    b = (b or "").strip()
    if not a and not b:
        return 0.5
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a.startswith(b + ".") or b.startswith(a + "."):
        return 0.75
    if a.split(".")[0] == b.split(".")[0]:
        return 0.35
    return 0.0


def path_similarity(old_sec: SectionNode, new_sec: SectionNode) -> float:
    op = [normalize_title(x) for x in (old_sec.heading_path or [])[:-1] if normalize_title(x)]
    np = [normalize_title(x) for x in (new_sec.heading_path or [])[:-1] if normalize_title(x)]
    if not op and not np:
        return 0.7
    if not op or not np:
        return 0.0
    root_match = 0
    for a, b in zip(op, np):
        if a == b:
            root_match += 1
        else:
            break
    suffix_match = 0
    for a, b in zip(reversed(op), reversed(np)):
        if a == b:
            suffix_match += 1
        else:
            break
    denom = max(len(op), len(np))
    base = max(root_match / denom, suffix_match / denom)
    if suffix_match == 0:
        base = max(base, title_similarity(op[-1], np[-1]) * 0.6)
    return min(1.0, base)


def order_similarity(i: int, n_old: int, j: int, n_new: int) -> float:
    if n_old <= 1 and n_new <= 1:
        return 1.0
    po = i / max(1, n_old - 1) if n_old > 1 else 0.0
    pn = j / max(1, n_new - 1) if n_new > 1 else 0.0
    return max(0.0, 1.0 - abs(po - pn))


def page_similarity(old_sec: SectionNode, new_sec: SectionNode) -> float:
    if old_sec.page_start is None or new_sec.page_start is None:
        return 0.5
    diff = abs(old_sec.page_start - new_sec.page_start)
    return max(0.0, 1.0 - diff / 10.0)


def _safe_block_texts(sec: SectionNode, max_blocks: int = 3) -> List[str]:
    texts = []
    for blk in getattr(sec, "children_blocks", [])[:max_blocks]:
        t = getattr(blk, "text", "") or ""
        t = normalize_title(t)[:80]
        if t:
            texts.append(t)
    return texts


def subtree_summary(sec: SectionNode) -> str:
    parts: List[str] = [normalize_title(sec.title_text)]
    child_secs = getattr(sec, "children_sections", [])[:4]
    parts.extend(normalize_title(c.title_text) for c in child_secs if normalize_title(c.title_text))
    parts.extend(_safe_block_texts(sec, max_blocks=3))
    return " | ".join([p for p in parts if p])


def subtree_similarity(old_sec: SectionNode, new_sec: SectionNode) -> float:
    a = subtree_summary(old_sec)
    b = subtree_summary(new_sec)
    if not a and not b:
        return 0.5
    return min(1.0, 0.55 * title_similarity(a, b) + 0.45 * token_jaccard(a, b))


# -----------------------------
# Stable section scoring
# -----------------------------

def score_section_pair(old_sec: SectionNode, new_sec: SectionNode, i: int, n_old: int, j: int, n_new: int) -> Dict[str, float]:
    old_num = extract_number_prefix(old_sec)
    new_num = extract_number_prefix(new_sec)
    t_score = title_similarity(old_sec.title_text, new_sec.title_text)
    prefix_score = leading_prefix_similarity(old_sec.title_text, new_sec.title_text)
    n_score = number_similarity(old_num, new_num)
    p_score = path_similarity(old_sec, new_sec)
    o_score = order_similarity(i, n_old, j, n_new)
    g_score = page_similarity(old_sec, new_sec)
    s_score = subtree_similarity(old_sec, new_sec)

    level_penalty = 0.0 if old_sec.level == new_sec.level else 0.08 * abs(old_sec.level - new_sec.level)

    fused = (
        0.34 * t_score
        + 0.18 * n_score
        + 0.14 * p_score
        + 0.10 * o_score
        + 0.08 * g_score
        + 0.16 * s_score
        - level_penalty
    )

    # Same section numbering with a shared leading topic usually indicates a rename,
    # not an add+delete split. Keep the boost small so unrelated same-number sections
    # still rely on title/subtree evidence.
    if old_num and new_num and old_num == new_num and prefix_score >= 0.20:
        fused += 0.12 * prefix_score

    if old_num and new_num and n_score == 0.0 and t_score < 0.45:
        fused = min(fused, 0.28)
    if old_num.startswith("附录") != new_num.startswith("附录") and (old_num or new_num):
        fused = min(fused, 0.25)

    return {
        "score": max(0.0, min(1.0, fused)),
        "title_score": t_score,
        "number_score": n_score,
        "path_score": p_score,
        "order_score": o_score,
        "page_score": g_score,
        "subtree_score": s_score,
    }




# -----------------------------
# Candidate filtering to avoid chain misalignment
# -----------------------------

def build_admissible_pairs(
    old_sections: List[SectionNode],
    new_sections: List[SectionNode],
    min_match_score: float = 0.54,
    row_margin: float = 0.06,
    col_margin: float = 0.06,
) -> Tuple[List[List[Dict[str, float]]], List[List[bool]], List[float], List[float]]:
    """
    Build pairwise scores plus an admissibility mask.

    Goal:
    - keep only pairs that are not just globally acceptable,
      but also close to each side's local best candidate;
    - prevent DP from creating long rename chains when many sections
      share similar template text.

    This is intentionally conservative but non-breaking:
    exact title equality always remains admissible if it passes the
    base threshold; rows/cols without any admissible pair will still
    be handled by add/delete and later move recovery.
    """
    n, m = len(old_sections), len(new_sections)
    metas: List[List[Dict[str, float]]] = [[{} for _ in range(m)] for _ in range(n)]
    row_best = [0.0] * n
    col_best = [0.0] * m

    for i in range(n):
        for j in range(m):
            meta = score_section_pair(old_sections[i], new_sections[j], i, n, j, m)
            metas[i][j] = meta
            s = meta["score"]
            if s > row_best[i]:
                row_best[i] = s
            if s > col_best[j]:
                col_best[j] = s

    admissible = [[False] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            meta = metas[i][j]
            s = meta["score"]

            # Base threshold
            if s < min_match_score:
                continue

            # Exact normalized title match should remain usable.
            exact_title = normalize_title(old_sections[i].title_text) == normalize_title(new_sections[j].title_text)

            # Candidate must be close to each side's local optimum.
            close_to_row_best = s >= (row_best[i] - row_margin)
            close_to_col_best = s >= (col_best[j] - col_margin)

            # Very strong content/title similarity can relax one side slightly,
            # but never both sides together.
            strong_pair = meta["title_score"] >= 0.90 or meta.get("subtree_score", 0.0) >= 0.94

            if exact_title and (close_to_row_best or close_to_col_best):
                admissible[i][j] = True
            elif close_to_row_best and close_to_col_best:
                admissible[i][j] = True
            elif strong_pair and (close_to_row_best or close_to_col_best):
                admissible[i][j] = True

    return metas, admissible, row_best, col_best
# -----------------------------
# Helpers to keep old behavior
# -----------------------------

def _mk_pair_alignment(old_sec: SectionNode, new_sec: SectionNode, meta: Dict[str, float], min_match_score: float) -> SectionAlignment:
    score = meta["score"]
    status = "matched" if normalize_title(old_sec.title_text) == normalize_title(new_sec.title_text) else "renamed"
    child_align = align_section_lists(old_sec.children_sections, new_sec.children_sections, min_match_score=min_match_score)
    return SectionAlignment(
        old_section_id=old_sec.section_id,
        new_section_id=new_sec.section_id,
        status=status,
        level_old=old_sec.level,
        level_new=new_sec.level,
        score=score,
        title_score=meta["title_score"],
        number_score=meta["number_score"],
        path_score=meta["path_score"],
        order_score=meta["order_score"],
        page_score=meta["page_score"],
        subtree_score=meta.get("subtree_score", 0.0),
        old_title=old_sec.title_text,
        new_title=new_sec.title_text,
        old_path=old_sec.full_path_text,
        new_path=new_sec.full_path_text,
        reason="score>=threshold",
        children=child_align,
    )


def _mk_deleted(old_sec: SectionNode, reason: str = "dp_delete") -> SectionAlignment:
    return SectionAlignment(
        old_section_id=old_sec.section_id,
        new_section_id=None,
        status="deleted",
        level_old=old_sec.level,
        level_new=None,
        old_title=old_sec.title_text,
        old_path=old_sec.full_path_text,
        reason=reason,
    )


def _mk_added(new_sec: SectionNode, reason: str = "dp_add") -> SectionAlignment:
    return SectionAlignment(
        old_section_id=None,
        new_section_id=new_sec.section_id,
        status="added",
        level_old=None,
        level_new=new_sec.level,
        new_title=new_sec.title_text,
        new_path=new_sec.full_path_text,
        reason=reason,
    )


# -----------------------------
# Move recovery (2nd phase, non-breaking)
# -----------------------------

def _can_be_move(old_sec: SectionNode, new_sec: SectionNode, i: int, n_old: int, j: int, n_new: int,
                 min_move_score: float) -> Optional[Dict[str, float]]:
    meta = score_section_pair(old_sec, new_sec, i, n_old, j, n_new)
    old_parent = normalize_title((old_sec.heading_path or [])[-2] if len(old_sec.heading_path or []) >= 2 else "")
    new_parent = normalize_title((new_sec.heading_path or [])[-2] if len(new_sec.heading_path or []) >= 2 else "")

    path_changed = old_parent != new_parent
    order_gap = abs((i / max(1, n_old - 1) if n_old > 1 else 0.0) - (j / max(1, n_new - 1) if n_new > 1 else 0.0))
    significant_relocation = path_changed or order_gap >= 0.20

    # Move should be strong in content/title but not already a straightforward in-order match.
    if meta["score"] < min_move_score:
        return None
    if not significant_relocation:
        return None
    if meta["title_score"] < 0.60 and meta["subtree_score"] < 0.70:
        return None

    return meta


def recover_moves(
    aligns: List[SectionAlignment],
    old_sections: List[SectionNode],
    new_sections: List[SectionNode],
    min_match_score: float,
    min_move_score: float = 0.72,
) -> List[SectionAlignment]:
    old_index = {s.section_id: idx for idx, s in enumerate(old_sections)}
    new_index = {s.section_id: idx for idx, s in enumerate(new_sections)}
    old_map = {s.section_id: s for s in old_sections}
    new_map = {s.section_id: s for s in new_sections}

    deleted_positions = []
    added_positions = []
    for pos, a in enumerate(aligns):
        if a.status == "deleted" and a.old_section_id in old_map:
            deleted_positions.append(pos)
        elif a.status == "added" and a.new_section_id in new_map:
            added_positions.append(pos)

    used_del = set()
    used_add = set()
    pairs: List[Tuple[int, int, Dict[str, float]]] = []

    for di in deleted_positions:
        old_sec = old_map[aligns[di].old_section_id]
        i = old_index[old_sec.section_id]
        best = None
        for aj in added_positions:
            if aj in used_add:
                continue
            new_sec = new_map[aligns[aj].new_section_id]
            j = new_index[new_sec.section_id]
            meta = _can_be_move(old_sec, new_sec, i, len(old_sections), j, len(new_sections), min_move_score)
            if meta is None:
                continue
            key = (meta["score"], meta["title_score"], meta["subtree_score"])
            if best is None or key > best[0]:
                best = (key, aj, meta)
        if best is not None:
            _, aj, meta = best
            used_del.add(di)
            used_add.add(aj)
            pairs.append((di, aj, meta))

    if not pairs:
        return aligns

    pair_by_del = {d: (a, meta) for d, a, meta in pairs}
    consumed_add = {a for _, a, _ in pairs}
    rebuilt: List[SectionAlignment] = []

    for pos, a in enumerate(aligns):
        if pos in consumed_add:
            continue
        if pos in pair_by_del:
            add_pos, meta = pair_by_del[pos]
            old_sec = old_map[a.old_section_id]
            new_sec = new_map[aligns[add_pos].new_section_id]
            children = align_section_lists(old_sec.children_sections, new_sec.children_sections, min_match_score=min_match_score)
            rebuilt.append(
                SectionAlignment(
                    old_section_id=old_sec.section_id,
                    new_section_id=new_sec.section_id,
                    status="moved",
                    level_old=old_sec.level,
                    level_new=new_sec.level,
                    score=meta["score"],
                    title_score=meta["title_score"],
                    number_score=meta["number_score"],
                    path_score=meta["path_score"],
                    order_score=meta["order_score"],
                    page_score=meta["page_score"],
                    subtree_score=meta.get("subtree_score", 0.0),
                    old_title=old_sec.title_text,
                    new_title=new_sec.title_text,
                    old_path=old_sec.full_path_text,
                    new_path=new_sec.full_path_text,
                    reason="move_recovery",
                    children=children,
                )
            )
        else:
            rebuilt.append(a)

    return rebuilt


# -----------------------------
# DP aligner for sibling section lists
# -----------------------------

def align_section_lists(old_sections: List[SectionNode], new_sections: List[SectionNode], min_match_score: float = 0.54) -> List[SectionAlignment]:
    n, m = len(old_sections), len(new_sections)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    back: List[List[Tuple[str, Optional[Dict[str, float]]]]] = [[("", None)] * (m + 1) for _ in range(n + 1)]
    delete_cost = 0.40
    add_cost = 0.40

    metas, admissible, _row_best, _col_best = build_admissible_pairs(
        old_sections,
        new_sections,
        min_match_score=min_match_score,
        row_margin=0.06,
        col_margin=0.06,
    )

    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] - delete_cost
        back[i][0] = ("del", None)
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] - add_cost
        back[0][j] = ("add", None)

    NEG_INF = -1e9

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = metas[i - 1][j - 1]
            if admissible[i - 1][j - 1]:
                # Favor strong admissible pairs, but keep exact title matches stable.
                exact_title = normalize_title(old_sections[i - 1].title_text) == normalize_title(new_sections[j - 1].title_text)
                bonus = 0.03 if exact_title else 0.0
                match_gain = s["score"] + bonus
            else:
                match_gain = NEG_INF

            cands = [
                (dp[i - 1][j] - delete_cost, ("del", None)),
                (dp[i][j - 1] - add_cost, ("add", None)),
                (dp[i - 1][j - 1] + match_gain, ("match", s) if match_gain > NEG_INF / 2 else ("forbid", None)),
            ]
            best = max(cands, key=lambda x: x[0])
            dp[i][j] = best[0]
            back[i][j] = best[1]

    aligns: List[SectionAlignment] = []
    i, j = n, m
    while i > 0 or j > 0:
        op, meta = back[i][j]
        if op == "match":
            old_sec = old_sections[i - 1]
            new_sec = new_sections[j - 1]
            score = meta["score"] if meta else 0.0
            aligns.append(_mk_pair_alignment(old_sec, new_sec, meta, min_match_score))
            i -= 1
            j -= 1
        elif op == "del":
            old_sec = old_sections[i - 1]
            aligns.append(_mk_deleted(old_sec, reason="dp_delete"))
            i -= 1
        elif op == "add":
            new_sec = new_sections[j - 1]
            aligns.append(_mk_added(new_sec, reason="dp_add"))
            j -= 1
        else:
            # forbidden diagonal should degrade to add/delete at boundaries
            if i > 0 and (j == 0 or dp[i - 1][j] >= dp[i][j - 1]):
                old_sec = old_sections[i - 1]
                aligns.append(_mk_deleted(old_sec, reason="forbidden_match"))
                i -= 1
            else:
                new_sec = new_sections[j - 1]
                aligns.append(_mk_added(new_sec, reason="forbidden_match"))
                j -= 1

    aligns.reverse()
    aligns = recover_moves(aligns, old_sections, new_sections, min_match_score=min_match_score)
    return aligns


# -----------------------------
# Document-level alignment
# -----------------------------

def align_document_trees(old_doc: DocumentRoot, new_doc: DocumentRoot, min_match_score: float = 0.48) -> TreeAlignmentResult:
    result = TreeAlignmentResult(doc_old=old_doc.doc_id, doc_new=new_doc.doc_id)

    old_regions = {r.region_type: r for r in old_doc.regions}
    new_regions = {r.region_type: r for r in new_doc.regions}
    all_types = list(RegionType)
    for rt in all_types:
        o = old_regions.get(rt)
        n = new_regions.get(rt)
        if o and n:
            result.region_alignments.append(RegionAlignment(rt.value, rt.value, "matched"))
            result.section_alignments.extend(
                align_section_lists(o.children_sections, n.children_sections, min_match_score=min_match_score)
            )
        elif o and not n:
            result.region_alignments.append(RegionAlignment(rt.value, rt.value, "deleted"))
            result.unmatched_old_regions.append(rt.value)
        elif n and not o:
            result.region_alignments.append(RegionAlignment(rt.value, rt.value, "added"))
            result.unmatched_new_regions.append(rt.value)
    return result


# -----------------------------
# Pretty printer
# -----------------------------

def format_alignment(result: TreeAlignmentResult) -> str:
    lines: List[str] = []
    lines.append(f"Tree alignment: {result.doc_old}  <->  {result.doc_new}")
    lines.append("=" * 100)
    lines.append("[Regions]")
    for rg in result.region_alignments:
        lines.append(f"- {rg.old_region_type}: {rg.status}")
    lines.append("")
    lines.append("[Sections]")

    def rec(items: List[SectionAlignment], indent: int = 0):
        pad = "  " * indent
        for a in items:
            if a.status in {"matched", "renamed", "moved"}:
                tag = a.status.upper()
                extra = f" (title={a.title_score:.3f}, num={a.number_score:.3f}, path={a.path_score:.3f}, order={a.order_score:.3f}"
                if a.subtree_score:
                    extra += f", subtree={a.subtree_score:.3f}"
                extra += ")"
                lines.append(
                    f"{pad}- {tag} | {a.old_title}  ->  {a.new_title} | score={a.score:.3f}{extra}"
                )
                if a.children:
                    rec(a.children, indent + 1)
            elif a.status == "deleted":
                lines.append(f"{pad}- DELETE | {a.old_title} | path={a.old_path}")
            else:
                lines.append(f"{pad}- ADD    | {a.new_title} | path={a.new_path}")

    rec(result.section_alignments)
    return "\n".join(lines)
