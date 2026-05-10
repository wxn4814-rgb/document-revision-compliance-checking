# -*- coding: utf-8 -*-
"""
批量测试脚本：遍历测试集目录中的每一组(original.docx / revised.docx)，
并将每组测试结果单独输出到当前脚本所在目录下的 report/<group_name>/ 目录中。

目录结构示例：
    dataset_root/
        group_01/
            original.docx
            revised.docx
            expected_result.json
            case_notes.md
        group_02/
            ...

输出结构：
    report/
        group_01/
            full_compare_output.txt
            text_change_report.txt
            multimodal_report.txt
            diff_images/
                run_xxx/...
        group_02/
            ...
        batch_summary.txt

用法：
    1) 将本文件与项目模块放在同一目录下；
    2) 修改 DATASET_ROOT；
    3) 运行 python run_compare_pipeline_project_multimodal_batch.py
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Dict, List, Tuple

from model_revision_align.block_aligner import BlockAligner
from model_revision_align.document_tree_builder import build_document_tree
from model_revision_align.multimodal_aligner import align_multimodal
from model_revision_align.output_immultimodal import build_text_change_report_from_structured
from model_revision_align.output_multimodal import export_image_results, format_multimodal_text_report
from model_revision_align.section_aligner import align_document_trees, format_alignment
from model_revision_align.span_aligner import SpanAligner


# =========================================================
# 你只需要改这里：测试集根目录
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = str(PROJECT_ROOT / "docs" / "multimodal_testset_20groups")

# 统一输出到“当前脚本目录/report”下
REPORT_ROOT = PROJECT_ROOT / "report" / "revision_alignment_batch"
FULL_OUTPUT_NAME = "full_compare_output.txt"
TEXT_REPORT_NAME = "text_change_report.txt"
MULTIMODAL_REPORT_NAME = "multimodal_report.txt"
DIFF_IMAGES_DIRNAME = "diff_images"
BATCH_SUMMARY_NAME = "batch_summary.txt"


def collect_sections(doc_root):
    sec_map = {}

    def dfs(sec):
        sid = getattr(sec, "section_id", None)
        if sid:
            sec_map[sid] = sec
        for child in getattr(sec, "children_sections", []) or []:
            dfs(child)

    for region in getattr(doc_root, "regions", []) or []:
        for sec in getattr(region, "children_sections", []) or []:
            dfs(sec)
    return sec_map


def collect_blocks(doc_root):
    blk_map = {}

    def dfs(sec):
        for blk in getattr(sec, "children_blocks", []) or []:
            bid = getattr(blk, "block_id", None)
            if bid:
                blk_map[bid] = blk
        for child in getattr(sec, "children_sections", []) or []:
            dfs(child)

    for region in getattr(doc_root, "regions", []) or []:
        for blk in getattr(region, "children_blocks", []) or []:
            bid = getattr(blk, "block_id", None)
            if bid:
                blk_map[bid] = blk
        for sec in getattr(region, "children_sections", []) or []:
            dfs(sec)

    return blk_map


def flatten_section_alignments(tree_alignment_result):
    if hasattr(tree_alignment_result, "flatten_sections"):
        return tree_alignment_result.flatten_sections()

    out = []

    def dfs(items):
        for item in items:
            out.append(item)
            dfs(getattr(item, "children", []) or [])

    dfs(getattr(tree_alignment_result, "section_alignments", []) or [])
    return out


def format_block_match(bm) -> str:
    rel = getattr(getattr(bm, "edit_type", None), "value", None) or getattr(bm, "edit_type", "")
    score = getattr(bm, "score", None)
    old_ids = getattr(bm, "old_block_ids", [])
    new_ids = getattr(bm, "new_block_ids", [])
    old_text = getattr(bm, "old_text", "")
    new_text = getattr(bm, "new_text", "")

    lines = []
    if score is None:
        lines.append(f"- {str(rel).upper()} | old={old_ids} -> new={new_ids}")
    else:
        lines.append(f"- {str(rel).upper()} | old={old_ids} -> new={new_ids} | score={score:.3f}")
    if old_text:
        lines.append(f"  OLD: {old_text}")
    if new_text:
        lines.append(f"  NEW: {new_text}")
    return "\n".join(lines)


def format_span_match(sm) -> str:
    rel = getattr(getattr(sm, "edit_type", None), "value", None) or getattr(sm, "edit_type", "")
    score = getattr(sm, "score", None)
    old_ids = getattr(sm, "old_span_ids", [])
    new_ids = getattr(sm, "new_span_ids", [])
    old_text = getattr(sm, "old_text", "")
    new_text = getattr(sm, "new_text", "")

    lines = []
    if score is None:
        lines.append(f"- {str(rel).upper()} | old={old_ids} -> new={new_ids}")
    else:
        lines.append(f"- {str(rel).upper()} | old={old_ids} -> new={new_ids} | score={score:.3f}")
    if old_text:
        lines.append(f"  OLD: {old_text}")
    if new_text:
        lines.append(f"  NEW: {new_text}")
    return "\n".join(lines)


def find_docx_pair(group_dir: Path) -> Tuple[Path, Path]:
    """优先找 original/revised；否则回退到 *_v1 / *_v2；再否则取两个 docx。"""
    original = group_dir / "v1.docx"
    revised = group_dir / "v2.docx"
    if original.exists() and revised.exists():
        return original, revised

    docx_files = sorted(group_dir.glob("*.docx"))
    if not docx_files:
        raise FileNotFoundError(f"目录下找不到 docx 文件: {group_dir}")

    v1_candidates = [p for p in docx_files if "_v1" in p.stem.lower() or "original" in p.stem.lower()]
    v2_candidates = [p for p in docx_files if "_v2" in p.stem.lower() or "revised" in p.stem.lower() or "modified" in p.stem.lower()]

    if v1_candidates and v2_candidates:
        return sorted(v1_candidates)[0], sorted(v2_candidates)[0]

    if len(docx_files) == 2:
        return docx_files[0], docx_files[1]

    raise ValueError(f"无法唯一确定原版/修改版文档: {group_dir}")


def run_single_case(file1: Path, file2: Path, case_report_dir: Path) -> Dict[str, str]:
    case_report_dir.mkdir(parents=True, exist_ok=True)

    # 1) 文档树建模
    old_doc = build_document_tree(str(file1))
    new_doc = build_document_tree(str(file2))

    # 2) Section 对齐
    tree_result = align_document_trees(old_doc, new_doc)

    old_sections = collect_sections(old_doc)
    new_sections = collect_sections(new_doc)
    old_blocks = collect_blocks(old_doc)
    new_blocks = collect_blocks(new_doc)

    # 3) Block / Span 对齐
    block_aligner = BlockAligner()
    span_aligner = SpanAligner()

    block_matches_by_section = {}
    span_matches_by_blockpair = {}

    flat_sections = flatten_section_alignments(tree_result)
    for sec_align in flat_sections:
        status = getattr(sec_align, "status", "")
        old_sid = getattr(sec_align, "old_section_id", None)
        new_sid = getattr(sec_align, "new_section_id", None)

        if status not in {"matched", "renamed", "moved"}:
            continue
        if not old_sid or not new_sid:
            continue
        if old_sid not in old_sections or new_sid not in new_sections:
            continue

        old_sec = old_sections[old_sid]
        new_sec = new_sections[new_sid]

        block_matches = block_aligner.align_sections(old_sec, new_sec)
        sec_key = f"{old_sid}->{new_sid}"
        block_matches_by_section[sec_key] = block_matches

        for bm in block_matches:
            old_ids = list(getattr(bm, "old_block_ids", []) or [])
            new_ids = list(getattr(bm, "new_block_ids", []) or [])
            if not old_ids or not new_ids:
                continue

            if hasattr(span_aligner, "align_block_match"):
                span_matches = span_aligner.align_block_match(bm, old_blocks, new_blocks)
            elif hasattr(span_aligner, "align_block_matches"):
                span_matches = span_aligner.align_block_matches([bm], old_blocks, new_blocks)
            else:
                if len(old_ids) == 1 and len(new_ids) == 1:
                    span_matches = span_aligner.align_blocks(old_blocks[old_ids[0]], new_blocks[new_ids[0]])
                else:
                    span_matches = []

            pair_key = ",".join(old_ids) + "->" + ",".join(new_ids)
            span_matches_by_blockpair[pair_key] = span_matches

    # 4) 总对比结果
    lines = [format_alignment(tree_result)]

    for sec_align in flat_sections:
        status = getattr(sec_align, "status", "")
        old_sid = getattr(sec_align, "old_section_id", None)
        new_sid = getattr(sec_align, "new_section_id", None)

        if status not in {"matched", "renamed", "moved"}:
            continue
        if not old_sid or not new_sid:
            continue

        old_sec = old_sections.get(old_sid)
        new_sec = new_sections.get(new_sid)
        if old_sec is None or new_sec is None:
            continue

        lines.append("")
        lines.append(f"### Section: {getattr(old_sec, 'title_text', old_sid)} -> {getattr(new_sec, 'title_text', new_sid)}")
        lines.append("[Block Alignment]")

        sec_key = f"{old_sid}->{new_sid}"
        for bm in block_matches_by_section.get(sec_key, []):
            lines.append(format_block_match(bm))

        lines.append("[Span Alignment]")
        for bm in block_matches_by_section.get(sec_key, []):
            old_ids = list(getattr(bm, "old_block_ids", []) or [])
            new_ids = list(getattr(bm, "new_block_ids", []) or [])
            if not old_ids or not new_ids:
                continue
            pair_key = ",".join(old_ids) + "->" + ",".join(new_ids)
            for sm in span_matches_by_blockpair.get(pair_key, []):
                lines.append(format_span_match(sm))

    full_text = "\n".join(lines) + "\n"
    (case_report_dir / FULL_OUTPUT_NAME).write_text(full_text, encoding="utf-8")

    # 5) 文本修改报告
    text_report = build_text_change_report_from_structured(
        tree_alignment_result=tree_result,
        block_matches_by_section=block_matches_by_section,
        span_matches_by_blockpair=span_matches_by_blockpair,
    )
    (case_report_dir / TEXT_REPORT_NAME).write_text(text_report, encoding="utf-8")

    # 6) 多模态对齐
    mm_result = align_multimodal(old_doc, new_doc)

    # 7) 多模态文本报告
    mm_text = format_multimodal_text_report(mm_result, old_doc, new_doc)
    (case_report_dir / MULTIMODAL_REPORT_NAME).write_text(mm_text, encoding="utf-8")

    # 8) 图片差异目录（每组单独放在自己的 report 目录下）
    image_error_path = None
    try:
        image_summary = export_image_results(
            mm_result,
            old_doc,
            new_doc,
            old_docx_path=str(file1),
            new_docx_path=str(file2),
            output_root=str(case_report_dir / DIFF_IMAGES_DIRNAME),
        )
        image_run_dir = str(image_summary["run_dir"] if isinstance(image_summary, dict) else image_summary.run_dir)
    except Exception:
        image_summary = None
        image_run_dir = ""
        image_error_path = case_report_dir / "image_export_error.txt"
        image_error_path.write_text(traceback.format_exc(), encoding="utf-8")

    return {
        "full_output": str(case_report_dir / FULL_OUTPUT_NAME),
        "text_report": str(case_report_dir / TEXT_REPORT_NAME),
        "multimodal_report": str(case_report_dir / MULTIMODAL_REPORT_NAME),
        "image_run_dir": image_run_dir,
        "image_export_error": str(image_error_path) if image_error_path else "",
    }


def discover_group_dirs(dataset_root: Path) -> List[Path]:
    groups = [p for p in sorted(dataset_root.iterdir()) if p.is_dir()]
    valid_groups = []
    for g in groups:
        try:
            find_docx_pair(g)
            valid_groups.append(g)
        except Exception:
            continue
    return valid_groups


def main():
    dataset_root = Path(DATASET_ROOT)
    report_root = REPORT_ROOT
    report_root.mkdir(parents=True, exist_ok=True)

    if not dataset_root.exists():
        raise FileNotFoundError(f"找不到测试集根目录: {dataset_root}")

    group_dirs = discover_group_dirs(dataset_root)
    if not group_dirs:
        raise RuntimeError(f"在 {dataset_root} 下没有发现可运行的测试组目录")

    summary_lines = []
    success_count = 0
    fail_count = 0

    print(f"发现测试组数量: {len(group_dirs)}")
    print(f"总输出目录: {report_root}")

    for idx, group_dir in enumerate(group_dirs, start=1):
        group_name = group_dir.name
        case_report_dir = report_root / group_name
        print(f"\n[{idx}/{len(group_dirs)}] 开始处理: {group_name}")

        try:
            file1, file2 = find_docx_pair(group_dir)
            result_paths = run_single_case(file1, file2, case_report_dir)

            success_count += 1
            summary_lines.append(f"[SUCCESS] {group_name}")
            summary_lines.append(f"  original: {file1}")
            summary_lines.append(f"  revised : {file2}")
            summary_lines.append(f"  full    : {result_paths['full_output']}")
            summary_lines.append(f"  text    : {result_paths['text_report']}")
            summary_lines.append(f"  multi   : {result_paths['multimodal_report']}")
            summary_lines.append(f"  images  : {result_paths['image_run_dir']}")
        except Exception as e:
            fail_count += 1
            err_file = case_report_dir / "error_traceback.txt"
            case_report_dir.mkdir(parents=True, exist_ok=True)
            err_text = traceback.format_exc()
            err_file.write_text(err_text, encoding="utf-8")

            summary_lines.append(f"[FAILED] {group_name}")
            summary_lines.append(f"  error: {e}")
            summary_lines.append(f"  traceback: {err_file}")
            print(f"处理失败: {group_name}")
            print(e)



    summary_lines.append("")
    summary_lines.append(f"总计: {len(group_dirs)}")
    summary_lines.append(f"成功: {success_count}")
    summary_lines.append(f"失败: {fail_count}")

    summary_path = report_root / BATCH_SUMMARY_NAME
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n批量测试完成")
    print(f"成功: {success_count} | 失败: {fail_count}")
    print(f"汇总文件: {summary_path}")


if __name__ == "__main__":
    main()
