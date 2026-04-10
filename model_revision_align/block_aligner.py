from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import math
import re

from document_tree_nodes import BlockNode, BlockType, SectionNode


class BlockEditType(str, Enum):
    MATCH = "match"
    REWRITE = "rewrite"
    SPLIT = "split"
    MERGE = "merge"
    REGROUP = "regroup"
    MOVE = "move"
    ADD = "add"
    DELETE = "delete"


@dataclass
class BlockMatch:
    match_id: str
    old_block_ids: List[str]
    new_block_ids: List[str]
    edit_type: BlockEditType
    section_old_id: Optional[str]
    section_new_id: Optional[str]
    score: float
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    old_block_types: List[str] = field(default_factory=list)
    new_block_types: List[str] = field(default_factory=list)
    old_text: str = ""
    new_text: str = ""
    order_span_old: Optional[Tuple[int, int]] = None
    order_span_new: Optional[Tuple[int, int]] = None
    page_span_old: Optional[Tuple[int, int]] = None
    page_span_new: Optional[Tuple[int, int]] = None
    confidence: float = 1.0
    notes: List[str] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BlockAlignConfig:
    max_window_old: int = 3
    max_window_new: int = 3
    min_keep_score: float = 0.58
    min_regroup_score: float = 0.64
    delete_penalty: float = 0.42
    add_penalty: float = 0.42
    # 综合打分权重
    w_sem: float = 0.28
    w_lex: float = 0.20
    w_type: float = 0.12
    w_order: float = 0.12
    w_page: float = 0.08
    w_contain: float = 0.12
    w_structure: float = 0.08
    # 对 merge/split 略做鼓励，避免一律退化成 add/delete
    split_merge_bonus: float = 0.03


class BlockAligner:
    """
    Block 层对齐器。

    设计目标：
    1. 先在已对齐的 Section 内处理 block 序列；
    2. 原生支持 1:1 / 1:2 / 2:1 / 2:2 / 1:3 / 3:1；
    3. 输出显式编辑类型，而不是只给 matched / added / deleted；
    4. 用可解释的规则融合打分，而不是黑盒分类器。
    """

    def __init__(self, config: Optional[BlockAlignConfig] = None):
        self.config = config or BlockAlignConfig()
        self._match_counter = 0

    # ======================
    # Public API
    # ======================
    def align_sections(self, old_section: SectionNode, new_section: SectionNode) -> List[BlockMatch]:
        old_blocks = self.collect_blocks(old_section)
        new_blocks = self.collect_blocks(new_section)
        return self.align_block_sequences(old_blocks, new_blocks, old_section.section_id, new_section.section_id)

    def align_block_sequences(
        self,
        old_blocks: Sequence[BlockNode],
        new_blocks: Sequence[BlockNode],
        old_section_id: Optional[str],
        new_section_id: Optional[str],
    ) -> List[BlockMatch]:
        n, m = len(old_blocks), len(new_blocks)
        dp = [[-10**9 for _ in range(m + 1)] for _ in range(n + 1)]
        back: List[List[Optional[Tuple[str, Any]]]] = [[None for _ in range(m + 1)] for _ in range(n + 1)]
        dp[0][0] = 0.0

        for i in range(n + 1):
            for j in range(m + 1):
                cur = dp[i][j]
                if cur <= -10**8:
                    continue

                # 删除一个旧 block
                if i < n:
                    cand = cur - self.config.delete_penalty
                    if cand > dp[i + 1][j]:
                        dp[i + 1][j] = cand
                        back[i + 1][j] = ("delete", (i,))

                # 新增一个新 block
                if j < m:
                    cand = cur - self.config.add_penalty
                    if cand > dp[i][j + 1]:
                        dp[i][j + 1] = cand
                        back[i][j + 1] = ("add", (j,))

                # 匹配窗口
                for wo in range(1, self.config.max_window_old + 1):
                    if i + wo > n:
                        break
                    for wn in range(1, self.config.max_window_new + 1):
                        if j + wn > m:
                            break
                        old_win = old_blocks[i:i + wo]
                        new_win = new_blocks[j:j + wn]
                        score, breakdown = self.score_block_window(old_win, new_win)
                        threshold = self.config.min_keep_score if (wo == 1 and wn == 1) else self.config.min_regroup_score
                        if score < threshold:
                            continue
                        cand = cur + score
                        if cand > dp[i + wo][j + wn]:
                            dp[i + wo][j + wn] = cand
                            back[i + wo][j + wn] = ("match", (i, i + wo, j, j + wn, score, breakdown))

        matches: List[BlockMatch] = []
        i, j = n, m
        while i > 0 or j > 0:
            step = back[i][j]
            if step is None:
                # 极端情况下回退
                if i > 0:
                    step = ("delete", (i - 1,))
                    i -= 1
                elif j > 0:
                    step = ("add", (j - 1,))
                    j -= 1
                else:
                    break
            action, payload = step
            if action == "delete":
                (idx,) = payload
                blk = old_blocks[idx]
                matches.append(self._make_single_side_match(
                    edit_type=BlockEditType.DELETE,
                    old_blocks=[blk],
                    new_blocks=[],
                    old_section_id=old_section_id,
                    new_section_id=new_section_id,
                    score=0.0,
                    notes=["DP 删除转移"],
                ))
                # if step refers to state i+1,j then current i is already moved; here payload idx uses original index
                if i > 0:
                    i -= 1
            elif action == "add":
                (idx,) = payload
                blk = new_blocks[idx]
                matches.append(self._make_single_side_match(
                    edit_type=BlockEditType.ADD,
                    old_blocks=[],
                    new_blocks=[blk],
                    old_section_id=old_section_id,
                    new_section_id=new_section_id,
                    score=0.0,
                    notes=["DP 新增转移"],
                ))
                if j > 0:
                    j -= 1
            else:
                i0, i1, j0, j1, score, breakdown = payload
                old_win = list(old_blocks[i0:i1])
                new_win = list(new_blocks[j0:j1])
                matches.append(self._make_pair_match(
                    old_blocks=old_win,
                    new_blocks=new_win,
                    old_section_id=old_section_id,
                    new_section_id=new_section_id,
                    score=score,
                    score_breakdown=breakdown,
                ))
                i = i0
                j = j0

        matches.reverse()
        return matches

    def collect_blocks(self, section: SectionNode, allowed_types: Optional[Iterable[BlockType]] = None) -> List[BlockNode]:
        allowed = set(allowed_types) if allowed_types is not None else {
            BlockType.PARAGRAPH,
            BlockType.LIST,
            BlockType.CAPTION,
            BlockType.UNKNOWN,
            BlockType.FORMULA,
        }
        blocks = [b for b in section.children_blocks if b.block_type in allowed]
        blocks.sort(key=lambda x: x.order_index)
        return blocks

    # ======================
    # Scoring
    # ======================

    def score_block_window(self, old_blocks: Sequence[BlockNode], new_blocks: Sequence[BlockNode]) -> Tuple[float, Dict[str, float]]:
        old_text = self._window_text(old_blocks)
        new_text = self._window_text(new_blocks)

        sem = self._semantic_similarity(old_text, new_text)
        lex = self._lexical_overlap(old_text, new_text)
        type_score = self._type_compatibility(old_blocks, new_blocks)
        order_score, order_delta = self._order_compatibility(old_blocks, new_blocks)
        page_score = self._page_compatibility(old_blocks, new_blocks)
        contain = self._containment_score(old_text, new_text)
        structure = self._structure_similarity(old_blocks, new_blocks)
        member_cov = self._member_coverage_score(old_blocks, new_blocks)
        length_penalty = self._length_penalty(old_text, new_text, len(old_blocks), len(new_blocks))

        positive = (
            self.config.w_sem * sem
            + self.config.w_lex * lex
            + self.config.w_type * type_score
            + self.config.w_order * order_score
            + self.config.w_page * page_score
            + self.config.w_contain * contain
            + self.config.w_structure * structure
            + 0.10 * member_cov
        )
        score = positive / (
            self.config.w_sem + self.config.w_lex + self.config.w_type + self.config.w_order
            + self.config.w_page + self.config.w_contain + self.config.w_structure + 0.10
        )
        score -= length_penalty

        # merge/split 只在所有成员都“基本沾边”时才奖励，避免把无关尾句吞进窗口
        if ((len(old_blocks) == 1 and len(new_blocks) > 1) or (len(old_blocks) > 1 and len(new_blocks) == 1)) and member_cov >= 0.58:
            score += self.config.split_merge_bonus

        # 对疑似“吞尾句”的窗口给一个额外惩罚
        if (len(old_blocks) > 1 or len(new_blocks) > 1) and member_cov < 0.42:
            score -= 0.10

        score = max(0.0, min(1.0, score))
        breakdown = {
            "sem": round(sem, 4),
            "lex": round(lex, 4),
            "type": round(type_score, 4),
            "order": round(order_score, 4),
            "order_delta": round(float(order_delta), 4),
            "page": round(page_score, 4),
            "contain": round(contain, 4),
            "structure": round(structure, 4),
            "member_cov": round(member_cov, 4),
            "length_penalty": round(length_penalty, 4),
        }
        return score, breakdown

    # ======================
    # Internal builders
    # ======================
    def _make_pair_match(
        self,
        old_blocks: List[BlockNode],
        new_blocks: List[BlockNode],
        old_section_id: Optional[str],
        new_section_id: Optional[str],
        score: float,
        score_breakdown: Dict[str, float],
    ) -> BlockMatch:
        edit_type = self._infer_edit_type(old_blocks, new_blocks, score, score_breakdown)
        display_score = self._calibrate_display_score(score, edit_type, old_blocks, new_blocks, score_breakdown)
        self._match_counter += 1
        return BlockMatch(
            match_id=f"bm_{self._match_counter:05d}",
            old_block_ids=[b.block_id for b in old_blocks],
            new_block_ids=[b.block_id for b in new_blocks],
            edit_type=edit_type,
            section_old_id=old_section_id,
            section_new_id=new_section_id,
            score=round(display_score, 4),
            score_breakdown=score_breakdown,
            old_block_types=[b.block_type.value for b in old_blocks],
            new_block_types=[b.block_type.value for b in new_blocks],
            old_text=self._window_text(old_blocks),
            new_text=self._window_text(new_blocks),
            order_span_old=self._order_span(old_blocks),
            order_span_new=self._order_span(new_blocks),
            page_span_old=self._page_span(old_blocks),
            page_span_new=self._page_span(new_blocks),
            confidence=round(display_score, 4),
            notes=[f"{len(old_blocks)}:{len(new_blocks)} block window"],
            debug={'raw_score': round(score, 4), 'display_score': round(display_score, 4)},
        )

    def _make_single_side_match(
        self,
        edit_type: BlockEditType,
        old_blocks: List[BlockNode],
        new_blocks: List[BlockNode],
        old_section_id: Optional[str],
        new_section_id: Optional[str],
        score: float,
        notes: Optional[List[str]] = None,
    ) -> BlockMatch:
        self._match_counter += 1
        return BlockMatch(
            match_id=f"bm_{self._match_counter:05d}",
            old_block_ids=[b.block_id for b in old_blocks],
            new_block_ids=[b.block_id for b in new_blocks],
            edit_type=edit_type,
            section_old_id=old_section_id,
            section_new_id=new_section_id,
            score=score,
            old_block_types=[b.block_type.value for b in old_blocks],
            new_block_types=[b.block_type.value for b in new_blocks],
            old_text=self._window_text(old_blocks),
            new_text=self._window_text(new_blocks),
            order_span_old=self._order_span(old_blocks),
            order_span_new=self._order_span(new_blocks),
            page_span_old=self._page_span(old_blocks),
            page_span_new=self._page_span(new_blocks),
            confidence=1.0 if edit_type in (BlockEditType.ADD, BlockEditType.DELETE) else 0.0,
            notes=notes or [],
        )

    def _infer_edit_type(
        self,
        old_blocks: Sequence[BlockNode],
        new_blocks: Sequence[BlockNode],
        score: float,
        score_breakdown: Dict[str, float],
    ) -> BlockEditType:
        o, n = len(old_blocks), len(new_blocks)
        sem = score_breakdown.get("sem", 0.0)
        lex = score_breakdown.get("lex", 0.0)
        contain = score_breakdown.get("contain", 0.0)
        order = score_breakdown.get("order", 0.0)
        order_delta = score_breakdown.get("order_delta", 0.0)
        type_score = score_breakdown.get("type", 0.0)
        member_cov = score_breakdown.get("member_cov", 0.0)
        length_penalty = score_breakdown.get("length_penalty", 0.0)

        if o == 1 and n == 1:
            exactish = sem >= 0.985 and lex >= 0.96 and contain >= 0.98 and type_score >= 0.95 and length_penalty <= 0.01
            near_exact = sem >= 0.965 and lex >= 0.90 and contain >= 0.95 and type_score >= 0.95
            if exactish or near_exact:
                if exactish and order < 0.10 and order_delta >= 6:
                    return BlockEditType.MOVE
                return BlockEditType.MATCH
            return BlockEditType.REWRITE

        if self._soft_split_should_be_rewrite(old_blocks, new_blocks, score_breakdown) or self._soft_split_should_be_rewrite(new_blocks, old_blocks, score_breakdown):
            return BlockEditType.REWRITE

        if o == 1 and n > 1:
            return BlockEditType.SPLIT if member_cov >= 0.58 else BlockEditType.REWRITE
        if o > 1 and n == 1:
            return BlockEditType.MERGE if member_cov >= 0.58 else BlockEditType.REWRITE
        if o > 1 and n > 1:
            if contain >= 0.72 and sem >= 0.72 and member_cov >= 0.50:
                return BlockEditType.REGROUP
            return BlockEditType.REWRITE
        return BlockEditType.REWRITE

    def _soft_split_should_be_rewrite(
        self,
        primary_blocks: Sequence[BlockNode],
        grouped_blocks: Sequence[BlockNode],
        score_breakdown: Dict[str, float],
    ) -> bool:
        if len(primary_blocks) != 1 or len(grouped_blocks) <= 1:
            return False
        sem = score_breakdown.get("sem", 0.0)
        lex = score_breakdown.get("lex", 0.0)
        member_cov = score_breakdown.get("member_cov", 0.0)
        length_penalty = score_breakdown.get("length_penalty", 0.0)
        if sem < 0.93 or lex < 0.88 or member_cov < 0.68 or length_penalty > 0.05:
            return False
        base = self._compact_rewrite_text(self._window_text(primary_blocks))
        merged = self._compact_rewrite_text(self._window_text(grouped_blocks))
        if not base or not merged:
            return False
        if SequenceMatcher(None, base, merged).ratio() < 0.95:
            return False
        first = (grouped_blocks[0].text or '').strip()
        others = '\n'.join((b.text or '').strip() for b in grouped_blocks[1:])
        short_first = len(first) <= 32
        continuation = bool(re.match(r'^(定义|其中|记为|表示为|则|可写为|写为)', others.strip()))
        titleish = bool(re.match(r'^(Gate|Stage|步骤|阶段|定义)\b|^Gate-[A-Z]|^Stage\s*\d+', first, re.I)) or first.endswith('）')
        return (short_first and continuation) or titleish

    def _compact_rewrite_text(self, text: str) -> str:
        text = re.sub(r'\s+', '', text or '')
        text = text.replace('：', ':').replace(':', '').replace('。', '').replace('为', '')
        return text

    def _calibrate_display_score(
        self,
        raw_score: float,
        edit_type: BlockEditType,
        old_blocks: Sequence[BlockNode],
        new_blocks: Sequence[BlockNode],
        score_breakdown: Dict[str, float],
    ) -> float:
        sem = score_breakdown.get('sem', 0.0)
        lex = score_breakdown.get('lex', 0.0)
        contain = score_breakdown.get('contain', 0.0)
        length_penalty = score_breakdown.get('length_penalty', 0.0)
        exact_identity = (
            len(old_blocks) == len(new_blocks) == 1
            and sem >= 0.999 and lex >= 0.999 and contain >= 0.999 and length_penalty <= 0.001
            and self._compact_rewrite_text(self._window_text(old_blocks)) == self._compact_rewrite_text(self._window_text(new_blocks))
        )
        if exact_identity and edit_type == BlockEditType.MATCH:
            return min(1.0, raw_score)
        cap = {
            BlockEditType.MATCH: 0.995,
            BlockEditType.REWRITE: 0.985,
            BlockEditType.SPLIT: 0.970,
            BlockEditType.MERGE: 0.970,
            BlockEditType.REGROUP: 0.965,
            BlockEditType.MOVE: 0.955,
            BlockEditType.ADD: 0.0,
            BlockEditType.DELETE: 0.0,
        }[edit_type]
        return min(cap, raw_score)

    # ======================
    # Similarity helpers
    # ======================
    def _window_text(self, blocks: Sequence[BlockNode]) -> str:
        return "\n".join((b.text or "").strip() for b in blocks if (b.text or "").strip())

    def _order_span(self, blocks: Sequence[BlockNode]) -> Optional[Tuple[int, int]]:
        if not blocks:
            return None
        idxs = [b.order_index for b in blocks]
        return min(idxs), max(idxs)

    def _page_span(self, blocks: Sequence[BlockNode]) -> Optional[Tuple[int, int]]:
        pages = [b.page for b in blocks if b.page is not None]
        if not pages:
            return None
        return min(pages), max(pages)

    def _semantic_similarity(self, a: str, b: str) -> float:
        # 第一版用字符串相似度 + token overlap 的可解释近似；
        # 后续可替换为 embedding / cross-encoder。
        if not a.strip() or not b.strip():
            return 0.0
        return SequenceMatcher(None, a, b).ratio()

    def _tokenize(self, text: str) -> List[str]:
        text = text.strip().lower()
        if not text:
            return []
        tokens = re.findall(r"[a-zA-Z]+|\d+(?:\.\d+)?|[\u4e00-\u9fff]{1}", text)
        return tokens

    def _lexical_overlap(self, a: str, b: str) -> float:
        ta = self._tokenize(a)
        tb = self._tokenize(b)
        if not ta or not tb:
            return 0.0
        sa, sb = set(ta), set(tb)
        inter = len(sa & sb)
        union = len(sa | sb)
        return inter / union if union else 0.0

    def _type_compatibility(self, old_blocks: Sequence[BlockNode], new_blocks: Sequence[BlockNode]) -> float:
        def profile(blocks: Sequence[BlockNode]) -> Dict[BlockType, int]:
            d: Dict[BlockType, int] = {}
            for b in blocks:
                d[b.block_type] = d.get(b.block_type, 0) + 1
            return d

        po = profile(old_blocks)
        pn = profile(new_blocks)
        # 高优先：完全同型
        if po == pn:
            return 1.0

        # 允许 paragraph/list 之间较高兼容
        compatible_pairs = {
            (BlockType.PARAGRAPH, BlockType.LIST),
            (BlockType.LIST, BlockType.PARAGRAPH),
            (BlockType.PARAGRAPH, BlockType.UNKNOWN),
            (BlockType.UNKNOWN, BlockType.PARAGRAPH),
            (BlockType.LIST, BlockType.UNKNOWN),
            (BlockType.UNKNOWN, BlockType.LIST),
        }
        score = 0.0
        pairs = 0
        for bo in old_blocks:
            for bn in new_blocks:
                pairs += 1
                if bo.block_type == bn.block_type:
                    score += 1.0
                elif (bo.block_type, bn.block_type) in compatible_pairs:
                    score += 0.75
                else:
                    score += 0.2
        return score / pairs if pairs else 0.0

    def _order_compatibility(self, old_blocks: Sequence[BlockNode], new_blocks: Sequence[BlockNode]) -> Tuple[float, int]:
        if not old_blocks or not new_blocks:
            return 0.0, 0
        # 在 block align 阶段，order 只看“section 内局部顺序”，不再看全文 order_index
        old_center = (len(old_blocks) - 1) / 2.0
        new_center = (len(new_blocks) - 1) / 2.0
        delta = abs(old_center - new_center)
        return math.exp(-delta / 1.2), int(round(delta))

    def _page_compatibility(self, old_blocks: Sequence[BlockNode], new_blocks: Sequence[BlockNode]) -> float:
        op = [b.page for b in old_blocks if b.page is not None]
        np = [b.page for b in new_blocks if b.page is not None]
        if not op or not np:
            return 0.5  # 没有页码时给中性分
        oc = sum(op) / len(op)
        nc = sum(np) / len(np)
        delta = abs(oc - nc)
        return math.exp(-delta / 2.0)

    def _containment_score(self, a: str, b: str) -> float:
        ta = self._tokenize(a)
        tb = self._tokenize(b)
        if not ta or not tb:
            return 0.0
        sa, sb = set(ta), set(tb)
        inter = len(sa & sb)
        return max(inter / len(sa), inter / len(sb))

    def _structure_similarity(self, old_blocks: Sequence[BlockNode], new_blocks: Sequence[BlockNode]) -> float:
        def features(blocks: Sequence[BlockNode]) -> Dict[str, int]:
            text = self._window_text(blocks)
            return {
                "has_formula_ref": int("[FORMULA_" in text),
                "has_enum": int(bool(re.search(r"(^|[：:；;。.!?])\s*[（(]?\d+[)）]", text))),
                "has_colon": int("：" in text or ":" in text),
                "has_percent": int("%" in text or "％" in text),
            }

        fo = features(old_blocks)
        fn = features(new_blocks)
        same = sum(1 for k in fo if fo[k] == fn[k])
        return same / len(fo) if fo else 0.0


    def _member_coverage_score(self, old_blocks: Sequence[BlockNode], new_blocks: Sequence[BlockNode]) -> float:
        if not old_blocks or not new_blocks:
            return 0.0
        new_text = self._window_text(new_blocks)
        old_text = self._window_text(old_blocks)

        def one_to_group(block: BlockNode, group_text: str) -> float:
            t = (block.text or '').strip()
            if not t or not group_text.strip():
                return 0.0
            sem = self._semantic_similarity(t, group_text)
            contain = self._containment_score(t, group_text)
            lex = self._lexical_overlap(t, group_text)
            return 0.5 * contain + 0.3 * sem + 0.2 * lex

        old_scores = [one_to_group(b, new_text) for b in old_blocks]
        new_scores = [one_to_group(b, old_text) for b in new_blocks]
        # 用最小成员覆盖和平均成员覆盖结合，避免某个成员完全不相干却被整体窗口“吞掉”
        min_cov = min(old_scores + new_scores)
        avg_cov = sum(old_scores + new_scores) / len(old_scores + new_scores)
        return 0.6 * min_cov + 0.4 * avg_cov

    def _length_penalty(self, a: str, b: str, old_n: int, new_n: int) -> float:
        la = max(1, len(a.strip()))
        lb = max(1, len(b.strip()))
        ratio_pen = 1.0 - (min(la, lb) / max(la, lb))
        # 对 1:1 更严格；对 split/merge 适中；对 n:m regroup 更宽
        if old_n == 1 and new_n == 1:
            lam = 0.14
        elif old_n == 1 or new_n == 1:
            lam = 0.09
        else:
            lam = 0.06
        return min(0.22, ratio_pen * lam * 1.8)


def format_block_matches(matches: Sequence[BlockMatch]) -> str:
    lines: List[str] = []
    lines.append("[Block Alignment]")
    for m in matches:
        if m.edit_type == BlockEditType.MATCH:
            continue
        lines.append(
            f"- {m.edit_type.value.upper():8s} | "
            f"old={m.old_block_ids or '-'} -> new={m.new_block_ids or '-'} | "
            f"score={m.score:.3f}"
        )
        if m.old_text or m.new_text:
            if m.old_text:
                lines.append(f"    OLD: {m.old_text}")
            if m.new_text:
                lines.append(f"    NEW: {m.new_text}")
        if m.score_breakdown:
            br = ", ".join(f"{k}={v:.3f}" for k, v in m.score_breakdown.items())
            lines.append(f"    scores: {br}")
        if m.notes:
            lines.append(f"    notes: {'; '.join(m.notes)}")
    return "\n".join(lines)
