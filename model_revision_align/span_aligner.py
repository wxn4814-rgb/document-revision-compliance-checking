from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import math
import re

# Robust imports to fit the user's existing module layout
try:
    from document_tree_nodes import BlockNode, SpanNode, SpanType, BlockType
except Exception:
    import sys
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here.parent / 'final_tree_builder',
        Path('/mnt/data/final_tree_builder'),
        Path('/mnt/data/compare_improved'),
    ]
    for c in candidates:
        if str(c) not in sys.path:
            sys.path.insert(0, str(c))
    from document_tree_nodes import BlockNode, SpanNode, SpanType, BlockType  # type: ignore

try:
    from block_aligner import BlockMatch, BlockEditType
except Exception:
    import sys
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here.parent / 'compare_improved_v4',
        here.parent / 'compare_improved_v3',
        Path('/mnt/data/compare_improved_v4'),
        Path('/mnt/data/compare_improved_v3'),
        Path('/mnt/data/compare_improved'),
    ]
    for c in candidates:
        if str(c) not in sys.path:
            sys.path.insert(0, str(c))
    from block_aligner import BlockMatch, BlockEditType  # type: ignore


class SpanEditType(str, Enum):
    MATCH = 'match'
    REWRITE = 'rewrite'
    SPLIT = 'split'
    MERGE = 'merge'
    REGROUP = 'regroup'
    ADD = 'add'
    DELETE = 'delete'


@dataclass
class SpanMatch:
    match_id: str
    old_span_ids: List[str]
    new_span_ids: List[str]
    edit_type: SpanEditType
    parent_old_block_ids: List[str] = field(default_factory=list)
    parent_new_block_ids: List[str] = field(default_factory=list)
    parent_old_section_id: Optional[str] = None
    parent_new_section_id: Optional[str] = None
    score: float = 0.0
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    old_span_types: List[str] = field(default_factory=list)
    new_span_types: List[str] = field(default_factory=list)
    old_text: str = ''
    new_text: str = ''
    local_span_old: Optional[Tuple[int, int]] = None
    local_span_new: Optional[Tuple[int, int]] = None
    confidence: float = 1.0
    notes: List[str] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SpanAlignConfig:
    max_window_old: int = 3
    max_window_new: int = 3
    min_keep_score: float = 0.56
    min_regroup_score: float = 0.64
    delete_penalty: float = 0.40
    add_penalty: float = 0.40
    w_sem: float = 0.28
    w_lex: float = 0.19
    w_type: float = 0.10
    w_order: float = 0.13
    w_contain: float = 0.16
    w_structure: float = 0.06
    w_member_cov: float = 0.08
    split_merge_bonus: float = 0.04
    anchor_exact_sem: float = 0.992
    anchor_exact_lex: float = 0.985
    anchor_near_sem: float = 0.978
    anchor_near_lex: float = 0.94
    anchor_contain: float = 0.975
    bilateral_single_floor: float = 0.46
    bilateral_multi_floor: float = 0.42
    bilateral_cov_single: float = 0.62
    bilateral_cov_multi: float = 0.58
    fragment_match_floor: float = 0.72


class SpanAligner:
    """
    Span 层对齐器。

    相比旧版本，增加了：
    1. 先锁定高置信 1:1 锚点，再对剩余局部片段做窗口 DP；
    2. 对多成员 rewrite/split/merge/regroup 增加成员最小覆盖约束，避免高相似前缀吞掉无关尾句；
    3. 过滤纯标点、极短噪声 span。
    """

    def __init__(self, config: Optional[SpanAlignConfig] = None):
        self.config = config or SpanAlignConfig()
        self._match_counter = 0

    # ======================
    # Public API
    # ======================
    def align_blocks(self, old_block: BlockNode, new_block: BlockNode) -> List[SpanMatch]:
        old_spans = self.collect_spans(old_block)
        new_spans = self.collect_spans(new_block)
        return self.align_span_sequences(
            old_spans,
            new_spans,
            parent_old_blocks=[old_block],
            parent_new_blocks=[new_block],
            parent_old_section_id=old_block.parent_section_id,
            parent_new_section_id=new_block.parent_section_id,
        )

    def align_block_match(
        self,
        block_match: BlockMatch,
        old_block_lookup: Dict[str, BlockNode],
        new_block_lookup: Dict[str, BlockNode],
    ) -> List[SpanMatch]:
        if block_match.edit_type in {BlockEditType.ADD, BlockEditType.DELETE}:
            old_blocks = [old_block_lookup[x] for x in block_match.old_block_ids if x in old_block_lookup]
            new_blocks = [new_block_lookup[x] for x in block_match.new_block_ids if x in new_block_lookup]
            return self._make_add_delete_from_blocks(
                edit_type=SpanEditType.DELETE if block_match.edit_type == BlockEditType.DELETE else SpanEditType.ADD,
                old_blocks=old_blocks,
                new_blocks=new_blocks,
                old_section_id=block_match.section_old_id,
                new_section_id=block_match.section_new_id,
                note=f'propagated_from_block_{block_match.edit_type.value}',
            )

        old_blocks = [old_block_lookup[x] for x in block_match.old_block_ids if x in old_block_lookup]
        new_blocks = [new_block_lookup[x] for x in block_match.new_block_ids if x in new_block_lookup]
        old_spans: List[SpanNode] = []
        new_spans: List[SpanNode] = []
        for b in old_blocks:
            old_spans.extend(self.collect_spans(b))
        for b in new_blocks:
            new_spans.extend(self.collect_spans(b))

        matches = self.align_span_sequences(
            old_spans,
            new_spans,
            parent_old_blocks=old_blocks,
            parent_new_blocks=new_blocks,
            parent_old_section_id=block_match.section_old_id,
            parent_new_section_id=block_match.section_new_id,
        )

        for m in matches:
            m.debug['source_block_match_id'] = block_match.match_id
            m.debug['source_block_edit_type'] = block_match.edit_type.value
        return matches

    def align_block_matches(
        self,
        block_matches: Sequence[BlockMatch],
        old_block_lookup: Dict[str, BlockNode],
        new_block_lookup: Dict[str, BlockNode],
        allowed_block_edit_types: Optional[Iterable[BlockEditType]] = None,
    ) -> List[SpanMatch]:
        allowed = set(allowed_block_edit_types) if allowed_block_edit_types is not None else {
            BlockEditType.MATCH,
            BlockEditType.REWRITE,
            BlockEditType.SPLIT,
            BlockEditType.MERGE,
            BlockEditType.REGROUP,
            BlockEditType.MOVE,
            BlockEditType.ADD,
            BlockEditType.DELETE,
        }
        out: List[SpanMatch] = []
        for bm in block_matches:
            if bm.edit_type not in allowed:
                continue
            out.extend(self.align_block_match(bm, old_block_lookup, new_block_lookup))
        return out

    def collect_spans(self, block: BlockNode) -> List[SpanNode]:
        spans = list(block.spans or [])
        cleaned: List[SpanNode] = []
        for s in spans:
            txt = (s.text or '').strip()
            if not txt:
                continue
            if self._is_noise_span_text(txt):
                continue
            cleaned.append(s)
        cleaned.sort(key=lambda x: x.local_index)
        if cleaned:
            return cleaned
        text = (block.text or '').strip()
        if not text or self._is_noise_span_text(text):
            return []
        synthetic_type = SpanType.SENTENCE
        if block.block_type == BlockType.FORMULA:
            synthetic_type = SpanType.INLINE_FORMULA_REF
        elif block.block_type == BlockType.LIST:
            synthetic_type = SpanType.ENUMERATION_ITEM
        return [
            SpanNode(
                span_id=f'{block.block_id}__synthetic_span',
                span_type=synthetic_type,
                parent_block_id=block.block_id,
                text=text,
                local_index=0,
            )
        ]

    def _is_noise_span_text(self, text: str) -> bool:
        t = text.strip()
        if not t:
            return True
        if re.fullmatch(r"[\s\.,，。;；:：!！?？\-—_()（）\[\]{}<>\"“”'']+", t):
            return True
        t_wo_formula = re.sub(r"\[FORMULA_\d+:.*?\]", "FORMULA", t)
        if len(t_wo_formula) <= 2 and not re.search(r"[A-Za-z0-9一-鿿]", t_wo_formula):
            return True
        if t in {'。', '，', ',', ';', '；', ':', '：'}:
            return True
        return False

    def align_span_sequences(
        self,
        old_spans: Sequence[SpanNode],
        new_spans: Sequence[SpanNode],
        parent_old_blocks: Sequence[BlockNode],
        parent_new_blocks: Sequence[BlockNode],
        parent_old_section_id: Optional[str],
        parent_new_section_id: Optional[str],
    ) -> List[SpanMatch]:
        parent_old_block_ids = [b.block_id for b in parent_old_blocks]
        parent_new_block_ids = [b.block_id for b in parent_new_blocks]

        # 1) 先锁定高置信 1:1 锚点，避免高相似前缀吞掉缺失尾句
        anchors = self._anchor_exact_matches(old_spans, new_spans)

        matches: List[SpanMatch] = []
        oi, nj = 0, 0
        for i, j, match_type, score, breakdown in anchors:
            # 对锚点前的片段做局部 DP
            if oi < i or nj < j:
                matches.extend(self._align_segment(
                    old_spans[oi:i],
                    new_spans[nj:j],
                    parent_old_block_ids,
                    parent_new_block_ids,
                    parent_old_section_id,
                    parent_new_section_id,
                    old_offset=oi,
                    new_offset=nj,
                ))
            # 直接产出锚点 match
            matches.append(self._make_pair_match(
                old_spans=[old_spans[i]],
                new_spans=[new_spans[j]],
                parent_old_block_ids=parent_old_block_ids,
                parent_new_block_ids=parent_new_block_ids,
                parent_old_section_id=parent_old_section_id,
                parent_new_section_id=parent_new_section_id,
                score=score,
                score_breakdown=breakdown,
                forced_edit_type=match_type,
                extra_note='anchored_exact_1to1',
            ))
            oi, nj = i + 1, j + 1

        # 处理尾部剩余片段
        if oi < len(old_spans) or nj < len(new_spans):
            matches.extend(self._align_segment(
                old_spans[oi:],
                new_spans[nj:],
                parent_old_block_ids,
                parent_new_block_ids,
                parent_old_section_id,
                parent_new_section_id,
                old_offset=oi,
                new_offset=nj,
            ))
        matches = self._refine_fragment_support(matches)
        return matches

    def _anchor_exact_matches(
        self,
        old_spans: Sequence[SpanNode],
        new_spans: Sequence[SpanNode],
    ) -> List[Tuple[int, int, SpanEditType, float, Dict[str, float]]]:
        candidates: List[Tuple[int, int, float, Dict[str, float], SpanEditType]] = []
        for i, o in enumerate(old_spans):
            for j, n in enumerate(new_spans):
                score, br = self.score_span_window([o], [n])
                sem = br['sem']
                lex = br['lex']
                contain = br['contain']
                type_score = br['type']
                length_penalty = br['length_penalty']
                same_compact = self._compact_rewrite_text(o.text) == self._compact_rewrite_text(n.text)
                exactish = sem >= self.config.anchor_exact_sem and lex >= self.config.anchor_exact_lex and contain >= self.config.anchor_contain and type_score >= 0.95 and length_penalty <= 0.01
                near_exact = sem >= self.config.anchor_near_sem and lex >= self.config.anchor_near_lex and contain >= 0.95 and type_score >= 0.95
                if exactish or (near_exact and same_compact):
                    cov_fwd, cov_bwd, min_fwd, min_bwd = self._bilateral_member_support([o], [n])
                    if min(min_fwd, min_bwd) >= self.config.bilateral_single_floor:
                        mtype = SpanEditType.MATCH if same_compact else SpanEditType.REWRITE
                        candidates.append((i, j, score, br, mtype))

        # 贪心选择不交叉的一对一锚点（按分数降序，再按位置）
        candidates.sort(key=lambda x: (-x[2], x[0], x[1]))
        used_old = set()
        used_new = set()
        selected: List[Tuple[int, int, SpanEditType, float, Dict[str, float]]] = []
        for i, j, score, br, mtype in candidates:
            if i in used_old or j in used_new:
                continue
            used_old.add(i)
            used_new.add(j)
            selected.append((i, j, mtype, score, br))
        selected.sort(key=lambda x: (x[0], x[1]))

        # 保证单调，不允许交叉；若发现交叉，只保留单调子序列
        monotonic: List[Tuple[int, int, SpanEditType, float, Dict[str, float]]] = []
        last_i, last_j = -1, -1
        for item in selected:
            i, j = item[0], item[1]
            if i > last_i and j > last_j:
                monotonic.append(item)
                last_i, last_j = i, j
        return monotonic

    def _align_segment(
        self,
        old_spans: Sequence[SpanNode],
        new_spans: Sequence[SpanNode],
        parent_old_block_ids: List[str],
        parent_new_block_ids: List[str],
        parent_old_section_id: Optional[str],
        parent_new_section_id: Optional[str],
        old_offset: int,
        new_offset: int,
    ) -> List[SpanMatch]:
        n, m = len(old_spans), len(new_spans)
        if n == 0 and m == 0:
            return []
        dp = [[-10**9 for _ in range(m + 1)] for _ in range(n + 1)]
        back: List[List[Optional[Tuple[str, Any]]]] = [[None for _ in range(m + 1)] for _ in range(n + 1)]
        dp[0][0] = 0.0

        for i in range(n + 1):
            for j in range(m + 1):
                cur = dp[i][j]
                if cur <= -10**8:
                    continue

                if i < n:
                    cand = cur - self.config.delete_penalty
                    if cand > dp[i + 1][j]:
                        dp[i + 1][j] = cand
                        back[i + 1][j] = ('delete', (i,))

                if j < m:
                    cand = cur - self.config.add_penalty
                    if cand > dp[i][j + 1]:
                        dp[i][j + 1] = cand
                        back[i][j + 1] = ('add', (j,))

                for wo in range(1, self.config.max_window_old + 1):
                    if i + wo > n:
                        break
                    for wn in range(1, self.config.max_window_new + 1):
                        if j + wn > m:
                            break
                        old_win = old_spans[i:i + wo]
                        new_win = new_spans[j:j + wn]
                        score, breakdown = self.score_span_window(old_win, new_win)
                        threshold = self.config.min_keep_score if (wo == 1 and wn == 1) else self.config.min_regroup_score
                        # 更严格：多成员窗口必须每个成员都不太差
                        member_min = breakdown.get('member_min', 1.0)
                        if (wo > 1 or wn > 1) and member_min < 0.42:
                            continue
                        if score < threshold:
                            continue
                        cand = cur + score
                        if cand > dp[i + wo][j + wn]:
                            dp[i + wo][j + wn] = cand
                            back[i + wo][j + wn] = ('match', (i, i + wo, j, j + wn, score, breakdown))

        matches: List[SpanMatch] = []
        i, j = n, m
        while i > 0 or j > 0:
            step = back[i][j]
            if step is None:
                if i > 0:
                    step = ('delete', (i - 1,))
                    i -= 1
                elif j > 0:
                    step = ('add', (j - 1,))
                    j -= 1
                else:
                    break
            action, payload = step
            if action == 'delete':
                (idx,) = payload
                sp = old_spans[idx]
                matches.append(self._make_single_side_match(
                    edit_type=SpanEditType.DELETE,
                    old_spans=[sp],
                    new_spans=[],
                    parent_old_block_ids=parent_old_block_ids,
                    parent_new_block_ids=parent_new_block_ids,
                    parent_old_section_id=parent_old_section_id,
                    parent_new_section_id=parent_new_section_id,
                    score=0.0,
                    notes=['DP 删除转移'],
                ))
                if i > 0:
                    i -= 1
            elif action == 'add':
                (idx,) = payload
                sp = new_spans[idx]
                matches.append(self._make_single_side_match(
                    edit_type=SpanEditType.ADD,
                    old_spans=[],
                    new_spans=[sp],
                    parent_old_block_ids=parent_old_block_ids,
                    parent_new_block_ids=parent_new_block_ids,
                    parent_old_section_id=parent_old_section_id,
                    parent_new_section_id=parent_new_section_id,
                    score=0.0,
                    notes=['DP 新增转移'],
                ))
                if j > 0:
                    j -= 1
            else:
                i0, i1, j0, j1, score, breakdown = payload
                old_win = list(old_spans[i0:i1])
                new_win = list(new_spans[j0:j1])
                matches.append(self._make_pair_match(
                    old_spans=old_win,
                    new_spans=new_win,
                    parent_old_block_ids=parent_old_block_ids,
                    parent_new_block_ids=parent_new_block_ids,
                    parent_old_section_id=parent_old_section_id,
                    parent_new_section_id=parent_new_section_id,
                    score=score,
                    score_breakdown=breakdown,
                ))
                i = i0
                j = j0

        matches.reverse()
        return matches

    # ======================
    # Scoring
    # ======================
    def score_span_window(self, old_spans: Sequence[SpanNode], new_spans: Sequence[SpanNode]) -> Tuple[float, Dict[str, float]]:
        old_text = self._window_text(old_spans)
        new_text = self._window_text(new_spans)
        sem = self._semantic_similarity(old_text, new_text)
        lex = self._lexical_overlap(old_text, new_text)
        type_score = self._type_compatibility(old_spans, new_spans)
        order_score = self._order_compatibility(old_spans, new_spans)
        contain = self._containment_score(old_text, new_text)
        structure = self._structure_similarity(old_spans, new_spans)
        member_cov, member_min = self._member_coverage_scores(old_spans, new_spans)
        cov_fwd, cov_bwd, min_fwd, min_bwd = self._bilateral_member_support(old_spans, new_spans)
        unsupported_penalty = self._unsupported_penalty(cov_fwd, cov_bwd, min_fwd, min_bwd)
        length_penalty = self._length_penalty(old_text, new_text, len(old_spans), len(new_spans))

        # 双向逐成员支撑是窗口成立的硬约束，而不是弱惩罚项
        if len(old_spans) == 1 and len(new_spans) == 1:
            if min(min_fwd, min_bwd) < self.config.bilateral_single_floor:
                return 0.0, {
                    'sem': round(sem, 4), 'lex': round(lex, 4), 'type': round(type_score, 4),
                    'order': round(order_score, 4), 'contain': round(contain, 4), 'structure': round(structure, 4),
                    'member_cov': round(member_cov, 4), 'member_min': round(member_min, 4),
                    'cov_fwd': round(cov_fwd, 4), 'cov_bwd': round(cov_bwd, 4),
                    'min_fwd': round(min_fwd, 4), 'min_bwd': round(min_bwd, 4),
                    'unsupported_penalty': round(unsupported_penalty, 4),
                    'length_penalty': round(length_penalty, 4),
                }
        else:
            cov_floor = self.config.bilateral_cov_single if (len(old_spans) == 1 or len(new_spans) == 1) else self.config.bilateral_cov_multi
            if min(min_fwd, min_bwd) < self.config.bilateral_multi_floor or min(cov_fwd, cov_bwd) < cov_floor:
                return 0.0, {
                    'sem': round(sem, 4), 'lex': round(lex, 4), 'type': round(type_score, 4),
                    'order': round(order_score, 4), 'contain': round(contain, 4), 'structure': round(structure, 4),
                    'member_cov': round(member_cov, 4), 'member_min': round(member_min, 4),
                    'cov_fwd': round(cov_fwd, 4), 'cov_bwd': round(cov_bwd, 4),
                    'min_fwd': round(min_fwd, 4), 'min_bwd': round(min_bwd, 4),
                    'unsupported_penalty': round(unsupported_penalty, 4),
                    'length_penalty': round(length_penalty, 4),
                }

        positive = (
            self.config.w_sem * sem
            + self.config.w_lex * lex
            + self.config.w_type * type_score
            + self.config.w_order * order_score
            + self.config.w_contain * contain
            + self.config.w_structure * structure
            + self.config.w_member_cov * member_cov
        )
        denom = (
            self.config.w_sem + self.config.w_lex + self.config.w_type + self.config.w_order
            + self.config.w_contain + self.config.w_structure + self.config.w_member_cov
        )
        score = positive / denom
        score -= unsupported_penalty
        score -= length_penalty
        if ((len(old_spans) == 1 and len(new_spans) > 1) or (len(old_spans) > 1 and len(new_spans) == 1)) and min(cov_fwd, cov_bwd) >= 0.72 and min(min_fwd, min_bwd) >= 0.58:
            score += self.config.split_merge_bonus
        if (len(old_spans) > 1 or len(new_spans) > 1) and min(min_fwd, min_bwd) < 0.45:
            score -= 0.10
        score = max(0.0, min(1.0, score))
        return score, {
            'sem': round(sem, 4), 'lex': round(lex, 4), 'type': round(type_score, 4),
            'order': round(order_score, 4), 'contain': round(contain, 4), 'structure': round(structure, 4),
            'member_cov': round(member_cov, 4), 'member_min': round(member_min, 4),
            'cov_fwd': round(cov_fwd, 4), 'cov_bwd': round(cov_bwd, 4),
            'min_fwd': round(min_fwd, 4), 'min_bwd': round(min_bwd, 4),
            'unsupported_penalty': round(unsupported_penalty, 4),
            'length_penalty': round(length_penalty, 4),
        }

    # ======================
    # Internal builders
    # ======================
    def _make_pair_match(
        self,
        old_spans: List[SpanNode],
        new_spans: List[SpanNode],
        parent_old_block_ids: List[str],
        parent_new_block_ids: List[str],
        parent_old_section_id: Optional[str],
        parent_new_section_id: Optional[str],
        score: float,
        score_breakdown: Dict[str, float],
        forced_edit_type: Optional[SpanEditType] = None,
        extra_note: Optional[str] = None,
    ) -> SpanMatch:
        edit_type = forced_edit_type or self._infer_edit_type(old_spans, new_spans, score, score_breakdown)
        display_score = self._calibrate_display_score(score, edit_type, old_spans, new_spans, score_breakdown)
        self._match_counter += 1
        notes = [f'{len(old_spans)}:{len(new_spans)} span window']
        if extra_note:
            notes.append(extra_note)
        return SpanMatch(
            match_id=f'sm_{self._match_counter:05d}',
            old_span_ids=[s.span_id for s in old_spans],
            new_span_ids=[s.span_id for s in new_spans],
            edit_type=edit_type,
            parent_old_block_ids=parent_old_block_ids,
            parent_new_block_ids=parent_new_block_ids,
            parent_old_section_id=parent_old_section_id,
            parent_new_section_id=parent_new_section_id,
            score=round(display_score, 4),
            score_breakdown=score_breakdown,
            old_span_types=[s.span_type.value for s in old_spans],
            new_span_types=[s.span_type.value for s in new_spans],
            old_text=self._window_text(old_spans),
            new_text=self._window_text(new_spans),
            local_span_old=self._local_span(old_spans),
            local_span_new=self._local_span(new_spans),
            confidence=round(display_score, 4),
            notes=notes,
            debug={'raw_score': round(score, 4), 'display_score': round(display_score, 4)},
        )

    def _make_single_side_match(
        self,
        edit_type: SpanEditType,
        old_spans: List[SpanNode],
        new_spans: List[SpanNode],
        parent_old_block_ids: List[str],
        parent_new_block_ids: List[str],
        parent_old_section_id: Optional[str],
        parent_new_section_id: Optional[str],
        score: float,
        notes: Optional[List[str]] = None,
    ) -> SpanMatch:
        self._match_counter += 1
        return SpanMatch(
            match_id=f'sm_{self._match_counter:05d}',
            old_span_ids=[s.span_id for s in old_spans],
            new_span_ids=[s.span_id for s in new_spans],
            edit_type=edit_type,
            parent_old_block_ids=parent_old_block_ids,
            parent_new_block_ids=parent_new_block_ids,
            parent_old_section_id=parent_old_section_id,
            parent_new_section_id=parent_new_section_id,
            score=score,
            old_span_types=[s.span_type.value for s in old_spans],
            new_span_types=[s.span_type.value for s in new_spans],
            old_text=self._window_text(old_spans),
            new_text=self._window_text(new_spans),
            local_span_old=self._local_span(old_spans),
            local_span_new=self._local_span(new_spans),
            confidence=1.0 if edit_type in (SpanEditType.ADD, SpanEditType.DELETE) else 0.0,
            notes=notes or [],
        )

    def _make_add_delete_from_blocks(
        self,
        edit_type: SpanEditType,
        old_blocks: Sequence[BlockNode],
        new_blocks: Sequence[BlockNode],
        old_section_id: Optional[str],
        new_section_id: Optional[str],
        note: str,
    ) -> List[SpanMatch]:
        out: List[SpanMatch] = []
        if edit_type == SpanEditType.DELETE:
            for b in old_blocks:
                spans = self.collect_spans(b)
                for sp in spans:
                    out.append(self._make_single_side_match(
                        edit_type=SpanEditType.DELETE,
                        old_spans=[sp],
                        new_spans=[],
                        parent_old_block_ids=[b.block_id],
                        parent_new_block_ids=[],
                        parent_old_section_id=old_section_id,
                        parent_new_section_id=new_section_id,
                        score=0.0,
                        notes=[note],
                    ))
        else:
            for b in new_blocks:
                spans = self.collect_spans(b)
                for sp in spans:
                    out.append(self._make_single_side_match(
                        edit_type=SpanEditType.ADD,
                        old_spans=[],
                        new_spans=[sp],
                        parent_old_block_ids=[],
                        parent_new_block_ids=[b.block_id],
                        parent_old_section_id=old_section_id,
                        parent_new_section_id=new_section_id,
                        score=0.0,
                        notes=[note],
                    ))
        return out

    def _infer_edit_type(
        self,
        old_spans: Sequence[SpanNode],
        new_spans: Sequence[SpanNode],
        score: float,
        score_breakdown: Dict[str, float],
    ) -> SpanEditType:
        o, n = len(old_spans), len(new_spans)
        sem = score_breakdown.get('sem', 0.0)
        lex = score_breakdown.get('lex', 0.0)
        contain = score_breakdown.get('contain', 0.0)
        type_score = score_breakdown.get('type', 0.0)
        member_cov = score_breakdown.get('member_cov', 0.0)
        member_min = score_breakdown.get('member_min', 0.0)
        length_penalty = score_breakdown.get('length_penalty', 0.0)

        if o == 1 and n == 1:
            exactish = sem >= 0.99 and lex >= 0.97 and contain >= 0.98 and type_score >= 0.95 and length_penalty <= 0.01
            near_exact = sem >= 0.97 and lex >= 0.90 and contain >= 0.95 and type_score >= 0.95
            if exactish or near_exact:
                return SpanEditType.MATCH
            return SpanEditType.REWRITE

        if self._soft_split_should_be_rewrite(old_spans, new_spans, score_breakdown) or self._soft_split_should_be_rewrite(new_spans, old_spans, score_breakdown):
            return SpanEditType.REWRITE

        if o == 1 and n > 1:
            return SpanEditType.SPLIT if member_cov >= 0.72 and member_min >= 0.58 else SpanEditType.REWRITE
        if o > 1 and n == 1:
            return SpanEditType.MERGE if member_cov >= 0.72 and member_min >= 0.58 else SpanEditType.REWRITE
        if o > 1 and n > 1:
            if contain >= 0.76 and sem >= 0.74 and member_cov >= 0.68 and member_min >= 0.52:
                return SpanEditType.REGROUP
            return SpanEditType.REWRITE
        return SpanEditType.REWRITE

    def _soft_split_should_be_rewrite(
        self,
        primary_spans: Sequence[SpanNode],
        grouped_spans: Sequence[SpanNode],
        score_breakdown: Dict[str, float],
    ) -> bool:
        if len(primary_spans) != 1 or len(grouped_spans) <= 1:
            return False
        sem = score_breakdown.get('sem', 0.0)
        lex = score_breakdown.get('lex', 0.0)
        member_cov = score_breakdown.get('member_cov', 0.0)
        length_penalty = score_breakdown.get('length_penalty', 0.0)
        if sem < 0.93 or lex < 0.88 or member_cov < 0.68 or length_penalty > 0.08:
            return False
        base = self._compact_rewrite_text(self._window_text(primary_spans))
        merged = self._compact_rewrite_text(self._window_text(grouped_spans))
        if not base or not merged:
            return False
        if SequenceMatcher(None, base, merged).ratio() < 0.95:
            return False
        first = (grouped_spans[0].text or '').strip()
        others = '\n'.join((s.text or '').strip() for s in grouped_spans[1:])
        short_first = len(first) <= 36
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
        edit_type: SpanEditType,
        old_spans: Sequence[SpanNode],
        new_spans: Sequence[SpanNode],
        score_breakdown: Dict[str, float],
    ) -> float:
        sem = score_breakdown.get('sem', 0.0)
        lex = score_breakdown.get('lex', 0.0)
        contain = score_breakdown.get('contain', 0.0)
        length_penalty = score_breakdown.get('length_penalty', 0.0)
        exact_identity = (
            len(old_spans) == len(new_spans) == 1
            and sem >= 0.999 and lex >= 0.999 and contain >= 0.999 and length_penalty <= 0.001
            and self._compact_rewrite_text(self._window_text(old_spans)) == self._compact_rewrite_text(self._window_text(new_spans))
        )
        if exact_identity and edit_type == SpanEditType.MATCH:
            return min(1.0, raw_score)
        cap = {
            SpanEditType.MATCH: 0.995,
            SpanEditType.REWRITE: 0.985,
            SpanEditType.SPLIT: 0.970,
            SpanEditType.MERGE: 0.970,
            SpanEditType.REGROUP: 0.965,
            SpanEditType.ADD: 0.0,
            SpanEditType.DELETE: 0.0,
        }[edit_type]
        return min(cap, raw_score)

    # ======================
    # Similarity helpers
    # ======================
    def _window_text(self, spans: Sequence[SpanNode]) -> str:
        return '\n'.join((s.text or '').strip() for s in spans if (s.text or '').strip())

    def _local_span(self, spans: Sequence[SpanNode]) -> Optional[Tuple[int, int]]:
        if not spans:
            return None
        idxs = [s.local_index for s in spans]
        return min(idxs), max(idxs)

    def _semantic_similarity(self, a: str, b: str) -> float:
        if not a.strip() or not b.strip():
            return 0.0
        return SequenceMatcher(None, a, b).ratio()

    def _tokenize(self, text: str) -> List[str]:
        text = text.strip().lower()
        if not text:
            return []
        return re.findall(r"[a-zA-Z]+|\d+(?:\.\d+)?|[\u4e00-\u9fff]{1}", text)

    def _lexical_overlap(self, a: str, b: str) -> float:
        ta = self._tokenize(a)
        tb = self._tokenize(b)
        if not ta or not tb:
            return 0.0
        sa, sb = set(ta), set(tb)
        inter = len(sa & sb)
        union = len(sa | sb)
        return inter / union if union else 0.0

    def _type_compatibility(self, old_spans: Sequence[SpanNode], new_spans: Sequence[SpanNode]) -> float:
        score = 0.0
        pairs = 0
        for o in old_spans:
            for n in new_spans:
                pairs += 1
                if o.span_type == n.span_type:
                    score += 1.0
                elif {o.span_type, n.span_type} <= {SpanType.SENTENCE, SpanType.CLAUSE}:
                    score += 0.8
                elif {o.span_type, n.span_type} <= {SpanType.SENTENCE, SpanType.ENUMERATION_ITEM}:
                    score += 0.7
                else:
                    score += 0.4
        return score / pairs if pairs else 0.0

    def _order_compatibility(self, old_spans: Sequence[SpanNode], new_spans: Sequence[SpanNode]) -> float:
        if not old_spans or not new_spans:
            return 0.0
        old_center = sum(s.local_index for s in old_spans) / len(old_spans)
        new_center = sum(s.local_index for s in new_spans) / len(new_spans)
        delta = abs(old_center - new_center)
        return math.exp(-delta / 2.5)

    def _containment_score(self, a: str, b: str) -> float:
        ta = self._tokenize(a)
        tb = self._tokenize(b)
        if not ta or not tb:
            return 0.0
        sa, sb = set(ta), set(tb)
        inter = len(sa & sb)
        return max(inter / len(sa), inter / len(sb))

    def _structure_similarity(self, old_spans: Sequence[SpanNode], new_spans: Sequence[SpanNode]) -> float:
        def features(text: str) -> Dict[str, int]:
            return {
                'has_formula_ref': int('[FORMULA_' in text),
                'has_enum': int(bool(re.search(r'(^|[：:；;。.!?])\s*[（(]?\d+[)）]', text))),
                'has_colon': int('：' in text or ':' in text),
                'has_percent': int('%' in text or '％' in text),
            }
        fo = features(self._window_text(old_spans))
        fn = features(self._window_text(new_spans))
        same = sum(1 for k in fo if fo[k] == fn[k])
        return same / len(fo) if fo else 0.0

    def _member_coverage_scores(self, old_spans: Sequence[SpanNode], new_spans: Sequence[SpanNode]) -> Tuple[float, float]:
        if not old_spans or not new_spans:
            return 0.0, 0.0
        new_text = self._window_text(new_spans)
        old_text = self._window_text(old_spans)

        def one_to_group(sp: SpanNode, group_text: str) -> float:
            t = (sp.text or '').strip()
            if not t or not group_text.strip():
                return 0.0
            sem = self._semantic_similarity(t, group_text)
            contain = self._containment_score(t, group_text)
            lex = self._lexical_overlap(t, group_text)
            return 0.5 * contain + 0.3 * sem + 0.2 * lex

        old_scores = [one_to_group(s, new_text) for s in old_spans]
        new_scores = [one_to_group(s, old_text) for s in new_spans]
        all_scores = old_scores + new_scores
        min_cov = min(all_scores)
        avg_cov = sum(all_scores) / len(all_scores)
        member_cov = 0.6 * min_cov + 0.4 * avg_cov
        return member_cov, min_cov

    def _best_pair_support(self, a: str, b: str) -> float:
        if not a.strip() or not b.strip():
            return 0.0
        sem = self._semantic_similarity(a, b)
        contain = self._containment_score(a, b)
        lex = self._lexical_overlap(a, b)
        return 0.45 * contain + 0.35 * sem + 0.20 * lex

    def _bilateral_member_support(self, old_spans: Sequence[SpanNode], new_spans: Sequence[SpanNode]) -> Tuple[float, float, float, float]:
        if not old_spans or not new_spans:
            return 0.0, 0.0, 0.0, 0.0
        fwd = []
        for o in old_spans:
            best = 0.0
            for n in new_spans:
                best = max(best, self._best_pair_support(o.text, n.text))
            fwd.append(best)
        bwd = []
        for n in new_spans:
            best = 0.0
            for o in old_spans:
                best = max(best, self._best_pair_support(n.text, o.text))
            bwd.append(best)
        cov_fwd = sum(fwd) / len(fwd)
        cov_bwd = sum(bwd) / len(bwd)
        min_fwd = min(fwd)
        min_bwd = min(bwd)
        return cov_fwd, cov_bwd, min_fwd, min_bwd

    def _unsupported_penalty(self, cov_fwd: float, cov_bwd: float, min_fwd: float, min_bwd: float) -> float:
        # 即便窗口可行，也对边缘支撑不足做少量惩罚
        weak_cov = (1.0 - cov_fwd) + (1.0 - cov_bwd)
        weak_min = max(0.0, 0.60 - min_fwd) + max(0.0, 0.60 - min_bwd)
        return min(0.18, 0.06 * weak_cov + 0.10 * weak_min)

    def _micro_units(self, text: str) -> List[str]:
        t = (text or '').strip()
        if not t:
            return []
        parts = re.split(r'(?<=[。！？!?])\s+|(?<=[。！？!?])(?=[A-Za-z])|(?<=[a-zA-Z0-9\)])\.\s+(?=[A-Z])', t)
        units = []
        for p in parts:
            p = p.strip()
            if not p or self._is_noise_span_text(p):
                continue
            units.append(p)
        return units or [t]

    def _fragment_bilateral_refine(self, delete_match: SpanMatch, add_match: SpanMatch) -> Optional[List[SpanMatch]]:
        old_text = (delete_match.old_text or '').strip()
        new_text = (add_match.new_text or '').strip()
        if not old_text or not new_text:
            return None
        old_units = self._micro_units(old_text)
        new_units = self._micro_units(new_text)
        if len(old_units) <= 1 and len(new_units) <= 1:
            return None
        pairs = []
        for i, ou in enumerate(old_units):
            for j, nu in enumerate(new_units):
                s = self._best_pair_support(ou, nu)
                if s >= self.config.fragment_match_floor:
                    pairs.append((i, j, s))
        if not pairs:
            return None
        pairs.sort(key=lambda x: (-x[2], x[0], x[1]))
        used_i, used_j = set(), set()
        chosen = []
        for i, j, s in pairs:
            if i in used_i or j in used_j:
                continue
            used_i.add(i)
            used_j.add(j)
            chosen.append((i, j, s))
        if not chosen:
            return None
        out = []
        # emit in original order of old micro-units, inserting matches where supported
        for i, ou in enumerate(old_units):
            match_pair = next((x for x in chosen if x[0] == i), None)
            if match_pair is None:
                out.append(self._make_fragment_single_side(delete_match, SpanEditType.DELETE, old_text=ou, new_text='', note='micro_delete'))
            else:
                _, j, s = match_pair
                out.append(self._make_fragment_pair_match(delete_match, add_match, old_text=ou, new_text=new_units[j], note='micro_fragment_match', raw_score=s))
        for j, nu in enumerate(new_units):
            if j not in used_j:
                out.append(self._make_fragment_single_side(add_match, SpanEditType.ADD, old_text='', new_text=nu, note='micro_add'))
        return out

    def _make_fragment_pair_match(self, old_base: SpanMatch, new_base: SpanMatch, old_text: str, new_text: str, note: str, raw_score: float = 0.97) -> SpanMatch:
        self._match_counter += 1
        same = self._compact_rewrite_text(old_text) == self._compact_rewrite_text(new_text)
        edit_type = SpanEditType.MATCH if same else SpanEditType.REWRITE
        display = min(0.995 if same else 0.985, raw_score)
        return SpanMatch(
            match_id=f'sm_{self._match_counter:05d}',
            old_span_ids=old_base.old_span_ids,
            new_span_ids=new_base.new_span_ids,
            edit_type=edit_type,
            parent_old_block_ids=old_base.parent_old_block_ids,
            parent_new_block_ids=new_base.parent_new_block_ids,
            parent_old_section_id=old_base.parent_old_section_id,
            parent_new_section_id=new_base.parent_new_section_id,
            score=round(display, 4),
            score_breakdown={'fragment_support': round(raw_score, 4)},
            old_span_types=old_base.old_span_types,
            new_span_types=new_base.new_span_types,
            old_text=old_text,
            new_text=new_text,
            local_span_old=old_base.local_span_old,
            local_span_new=new_base.local_span_new,
            confidence=round(display, 4),
            notes=[note],
            debug={'raw_score': round(raw_score, 4), 'display_score': round(display, 4)},
        )

    def _make_fragment_single_side(self, base: SpanMatch, edit_type: SpanEditType, old_text: str, new_text: str, note: str) -> SpanMatch:
        self._match_counter += 1
        return SpanMatch(
            match_id=f'sm_{self._match_counter:05d}',
            old_span_ids=base.old_span_ids if old_text else [],
            new_span_ids=base.new_span_ids if new_text else [],
            edit_type=edit_type,
            parent_old_block_ids=base.parent_old_block_ids,
            parent_new_block_ids=base.parent_new_block_ids,
            parent_old_section_id=base.parent_old_section_id,
            parent_new_section_id=base.parent_new_section_id,
            score=0.0,
            old_span_types=base.old_span_types,
            new_span_types=base.new_span_types,
            old_text=old_text,
            new_text=new_text,
            local_span_old=base.local_span_old,
            local_span_new=base.local_span_new,
            confidence=1.0,
            notes=[note],
        )

    def _refine_fragment_support(self, matches: List[SpanMatch]) -> List[SpanMatch]:
        refined = []
        i = 0
        while i < len(matches):
            if i + 1 < len(matches):
                a = matches[i]
                b = matches[i + 1]
                if a.edit_type == SpanEditType.DELETE and b.edit_type == SpanEditType.ADD:
                    rr = self._fragment_bilateral_refine(a, b)
                    if rr is not None:
                        refined.extend(rr)
                        i += 2
                        continue
                if a.edit_type == SpanEditType.ADD and b.edit_type == SpanEditType.DELETE:
                    rr = self._fragment_bilateral_refine(b, a)
                    if rr is not None:
                        refined.extend(rr)
                        i += 2
                        continue
            refined.append(matches[i])
            i += 1
        return refined

    def _length_penalty(self, a: str, b: str, old_n: int, new_n: int) -> float:
        la = max(1, len(a.strip()))
        lb = max(1, len(b.strip()))
        ratio_pen = 1.0 - (min(la, lb) / max(la, lb))
        if old_n == 1 and new_n == 1:
            lam = 0.20
        elif old_n == 1 or new_n == 1:
            lam = 0.13
        else:
            lam = 0.08
        return min(0.28, ratio_pen * lam * 2.6)


def format_span_matches(matches: Sequence[SpanMatch]) -> str:
    lines: List[str] = []
    lines.append('[Span Alignment]')
    for m in matches:
        if m.edit_type == SpanEditType.MATCH:
            continue
        lines.append(
            f"- {m.edit_type.value.upper():8s} | "
            f"old={m.old_span_ids or '-'} -> new={m.new_span_ids or '-'} | "
            f"score={m.score:.3f}"
        )
        if m.old_text or m.new_text:
            if m.old_text:
                lines.append(f'    OLD: {m.old_text}')
            if m.new_text:
                lines.append(f'    NEW: {m.new_text}')
        if m.score_breakdown:
            br = ', '.join(f'{k}={v:.3f}' for k, v in m.score_breakdown.items())
            lines.append(f'    scores: {br}')
        if m.notes:
            lines.append(f"    notes: {'; '.join(m.notes)}")
    return '\n'.join(lines)
