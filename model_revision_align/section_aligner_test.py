from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FTB = Path('/mnt/data/final_tree_builder')
if str(FTB) not in sys.path:
    sys.path.insert(0, str(FTB))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from document_tree_builder import build_document_tree  # type: ignore
from section_aligner import align_document_trees, format_alignment


def run_real_doc_test(old_path: Path, new_path: Path, out_path: Path) -> None:
    old_tree = build_document_tree(str(old_path))
    new_tree = build_document_tree(str(new_path))
    result = align_document_trees(old_tree, new_tree, min_match_score=0.54)
    text = format_alignment(result)
    out_path.write_text(text, encoding='utf-8')
    print(f"[OK] wrote {out_path}")


def smoke_asserts_v1_v2(result_text: str) -> None:
    # Stable expectations for current real docs
    assert '研究问题与总体框架（待定）' in result_text
    assert '2.1机理模型校准与风险评估' in result_text
    assert 'Mechanistic-Driven Transfer Learning' in result_text
    assert 'Results & Discussion' in result_text


def smoke_asserts_longdoc(result_text: str) -> None:
    assert '[Regions]' in result_text
    # longdoc should at least keep body/appendix distinction if builder exposes it
    assert 'body: matched' in result_text or 'body: added' in result_text or 'body: deleted' in result_text


if __name__ == '__main__':
    jobs = []
    p1 = Path('E:\pythonProjects\documnet_compare\docs\multimodal_testset_20groups\group_06\original.docx')
    p2 = Path('E:\pythonProjects\documnet_compare\docs\multimodal_testset_20groups\group_06/revised.docx')
    longdoc = Path('/mnt/data/50299466-8f6b-4b69-84fe-29da0f289151.docx')

    if p1.exists() and p2.exists():
        out = HERE / 'report/section_alignment_v1_v2.txt'
        run_real_doc_test(p1, p2, out)
        txt = out.read_text(encoding='utf-8')
        smoke_asserts_v1_v2(txt)
        jobs.append(out)

    if longdoc.exists():
        out2 = HERE / 'alignment_longdoc_self.txt'
        run_real_doc_test(longdoc, longdoc, out2)
        txt2 = out2.read_text(encoding='utf-8')
        smoke_asserts_longdoc(txt2)
        jobs.append(out2)

    if not jobs:
        print('No test documents found.')
    else:
        print('[DONE] self-tests passed')
