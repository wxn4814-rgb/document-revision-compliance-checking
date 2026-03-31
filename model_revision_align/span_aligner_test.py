from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/mnt/data/tree_compare_stable')

from document_tree_builder import build_document_tree
import section_aligner
from block_aligner import BlockAligner, format_block_matches
from span_aligner import SpanAligner, format_span_matches


def main(old_path: str, new_path: str) -> int:
    old_root = build_document_tree(old_path)
    new_root = build_document_tree(new_path)
    result = section_aligner.align_document_trees(old_root, new_root)

    old_secs = {s.section_id: s for s in old_root.all_sections()}
    new_secs = {s.section_id: s for s in new_root.all_sections()}

    lines = []
    lines.append(f'Tree/Block/Span alignment: {Path(old_path).name}  <->  {Path(new_path).name}')
    lines.append('=' * 100)
    lines.append('[Sections]')
    for s in result.flatten_sections():
        if s.status in {'matched','renamed'}:
            lines.append(f'- {s.status.upper():8s} | {s.old_title} -> {s.new_title} | score={s.score:.3f}')
        elif s.status == 'deleted':
            lines.append(f'- DELETE   | {s.old_title} | path={s.old_path}')
        elif s.status == 'added':
            lines.append(f'- ADD      | {s.new_title} | path={s.new_path}')
    lines.append('')

    ba = BlockAligner()
    sa = SpanAligner()
    for s in result.flatten_sections():
        if s.status not in {'matched','renamed'} or not s.old_section_id or not s.new_section_id:
            continue
        old_sec = old_secs[s.old_section_id]
        new_sec = new_secs[s.new_section_id]
        bms = ba.align_sections(old_sec, new_sec)
        old_block_lookup = {b.block_id: b for b in old_sec.children_blocks}
        new_block_lookup = {b.block_id: b for b in new_sec.children_blocks}
        sms = sa.align_block_matches(bms, old_block_lookup, new_block_lookup)
        lines.append(f'### Section: {s.old_title} -> {s.new_title}')
        lines.append(format_block_matches(bms))
        lines.append('')
        lines.append('--- span alignment on top of block matches ---')
        lines.append(format_span_matches(sms))
        lines.append('')

    out = '\n'.join(lines)
    out_path = HERE / 'real_pipeline_v5_output.txt'
    out_path.write_text(out, encoding='utf-8')
    print(out)
    print(f'\n[INFO] wrote {out_path}')
    return 0


if __name__ == '__main__':
    if len(sys.argv) >= 3:
        raise SystemExit(main(sys.argv[1], sys.argv[2]))
    raise SystemExit(main('E:\pythonProjects\documnet_compare\docs/test03-tables-images/v1.docx',
                          'E:\pythonProjects\documnet_compare\docs/test03-tables-images/v2.docx'))
