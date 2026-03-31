from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

# --- project paths ---
FTB = Path('/mnt/data/final_tree_builder')
SEC = Path('/mnt/data/tree_compare_stable')
BLK = Path('/mnt/data/block_aligner_design')
for p in [FTB, SEC, BLK]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from document_tree_builder import build_document_tree  # type: ignore
from node.document_tree_nodes import DocumentRoot, SectionNode  # type: ignore
from section_aligner import align_document_trees, format_alignment, SectionAlignment  # type: ignore
from block_aligner import BlockAligner, format_block_matches  # type: ignore


KEY_EXPECTATIONS = [
    ('研究问题与总体框架（待定）', '研究问题与总体框架（待定）'),
    ('2.1机理模型校准与风险评估', '2.1机理模型校准与风险评估'),
    ('2.1.1完美校准与零误差检验', '2.1.1完美校准与零误差检验'),
    ('偏差刻画与门控纠偏（Gated Rectification）', '偏差分析与门控纠偏（Gated Rectification）'),
    ('2.2.1偏差刻画', '2.2.1 偏差分析'),
    ('2.2.2 门控纠偏', '2.2.2 门控纠偏'),
    ('Mechanistic-Driven Transfer Learning', 'Mechanistic-Driven Transfer Learning'),
    ('2.3.1数据定义', '2.3.1数据定义'),
    ('Results & Discussion', 'Results & Discussion'),
]


def flatten_sections(tree: DocumentRoot) -> Dict[str, SectionNode]:
    out: Dict[str, SectionNode] = {}
    for s in tree.all_sections():
        out[s.section_id] = s
    return out


def flatten_alignments(items: List[SectionAlignment]) -> List[SectionAlignment]:
    out: List[SectionAlignment] = []
    def dfs(xs: List[SectionAlignment]) -> None:
        for x in xs:
            out.append(x)
            if x.children:
                dfs(x.children)
    dfs(items)
    return out


def assert_real_section_alignment(flat: List[SectionAlignment]) -> None:
    pairs = {(x.old_title, x.new_title, x.status) for x in flat}
    missing = []
    for old_title, new_title in KEY_EXPECTATIONS:
        ok = any((x.old_title == old_title and x.new_title == new_title and x.status in {'matched', 'renamed'}) for x in flat)
        if not ok:
            missing.append((old_title, new_title))
    if missing:
        msg = '以下关键 section 对齐未找到：\n' + '\n'.join([f'- {a} -> {b}' for a, b in missing])
        raise AssertionError(msg)


def pick_body_or_appendix_sections(flat: List[SectionAlignment], old_map: Dict[str, SectionNode], new_map: Dict[str, SectionNode]) -> List[SectionAlignment]:
    keep: List[SectionAlignment] = []
    for x in flat:
        if x.status not in {'matched', 'renamed'}:
            continue
        if not x.old_section_id or not x.new_section_id:
            continue
        old_sec = old_map.get(x.old_section_id)
        new_sec = new_map.get(x.new_section_id)
        if not old_sec or not new_sec:
            continue
        old_path = ' > '.join(old_sec.heading_path)
        new_path = ' > '.join(new_sec.heading_path)
        # 过滤掉 cover/preface/toc 之类非正文标题；简单启发式够用
        if any(tok in old_path.lower() for tok in ['abstract', 'introduction', 'conclusion']) or any(tok in new_path.lower() for tok in ['abstract', 'introduction', 'conclusion']):
            keep.append(x)  # 保留学术论文正文章节标题
        else:
            keep.append(x)
    return keep


def main() -> None:
    if len(sys.argv) >= 3:
        old_path = Path(sys.argv[1])
        new_path = Path(sys.argv[2])
    else:
        old_path = Path('E:\pythonProjects\documnet_compare\docs/test03-tables-images/v1.docx')
        new_path = Path('E:\pythonProjects\documnet_compare\docs/test03-tables-images/v2.docx')

    if not old_path.exists() or not new_path.exists():
        raise FileNotFoundError(f'找不到测试文档: {old_path} / {new_path}')

    out_dir = Path('E:\pythonProjects\documnet_compare/test/test_document_tree_align/report')
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) build real trees
    old_tree = build_document_tree(str(old_path))
    new_tree = build_document_tree(str(new_path))

    # 2) real section align
    result = align_document_trees(old_tree, new_tree, min_match_score=0.54)
    section_report = format_alignment(result)
    (out_dir / '01_section_alignment.txt').write_text(section_report, encoding='utf-8')
    print('[OK] wrote', out_dir / 'section_alignment_v1_v2.txt')

    flat = flatten_alignments(result.section_alignments)
    assert_real_section_alignment(flat)
    print('[OK] 关键 section 对齐检查通过')

    # 3) then block align for each aligned section
    old_map = flatten_sections(old_tree)
    new_map = flatten_sections(new_tree)
    aligner = BlockAligner()
    parts: List[str] = []
    parts.append(f'Block alignment after real section alignment: {old_path.name} <-> {new_path.name}')
    parts.append('=' * 100)

    for sec_align in pick_body_or_appendix_sections(flat, old_map, new_map):
        if sec_align.status not in {'matched', 'renamed'}:
            continue
        old_sec = old_map.get(sec_align.old_section_id or '')
        new_sec = new_map.get(sec_align.new_section_id or '')
        if not old_sec or not new_sec:
            continue
        matches = aligner.align_sections(old_sec, new_sec)
        parts.append(f'\n[SECTION] {sec_align.old_title}  ->  {sec_align.new_title}  ({sec_align.status}, score={sec_align.score:.3f})')
        parts.append(format_block_matches(matches))

    block_report = '\n'.join(parts)
    (out_dir / '02_block_alignment_after_section_alignment.txt').write_text(block_report, encoding='utf-8')
    print('[OK] wrote', out_dir / '02_block_alignment_after_section_alignment.txt')
    print('[DONE] real tree -> section align -> block align 流程通过')


if __name__ == '__main__':
    main()
