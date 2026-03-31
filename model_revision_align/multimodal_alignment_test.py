
from __future__ import annotations
from document_tree_builder import build_document_tree
from multimodal_aligner import align_multimodal
# =========================================================
# 只改这里的两个路径
# =========================================================
old_docx_path = r"E:\pythonProjects\documnet_compare\docs\multimodal_testset_20groups\group_04\original.docx"
new_docx_path = r"E:\pythonProjects\documnet_compare\docs\multimodal_testset_20groups\group_04\revised.docx"

# =========================================================
# 导入：按你的当前代码文件名做最小适配
# 如果你后面改了文件名，只需要改这里两行 import
# =========================================================


def _safe(v):
    return "-" if v is None else v


def _norm(text):
    if text is None:
        return ""
    return " ".join(str(text).replace("\u3000", " ").split()).strip()


def _short(text, n=100):
    text = _norm(text)
    return text if len(text) <= n else text[:n - 1] + "…"


def _heading_path(obj):
    return " > ".join(getattr(obj, "heading_path", []) or [])


def _table_label(t):
    if t is None:
        return "-"
    return _short(getattr(t, "caption", "") or getattr(t, "table_id", "") or "unknown", 80)


def _image_label(img):
    if img is None:
        return "-"
    return _short(
        getattr(img, "caption", "") or getattr(img, "image_name", "") or getattr(img, "image_id", "") or "unknown",
        80
    )


def _formula_label(f):
    if f is None:
        return "-"
    return _short(getattr(f, "text", "") or getattr(f, "formula_id", "") or "unknown", 80)


def print_title(title):
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


def print_tables(result, old_root, new_root):
    old_tables = {t.table_id: t for t in (old_root.meta.get("tables", []) or [])}
    new_tables = {t.table_id: t for t in (new_root.meta.get("tables", []) or [])}

    print_title("[表格对比结果]")
    items = result.table_matches or []
    if not items:
        print("无表格结果。")
        return

    for i, m in enumerate(items, 1):
        old_t = old_tables.get(m.old_id) if m.old_id else None
        new_t = new_tables.get(m.new_id) if m.new_id else None
        print(f"[{i}] relation={m.relation} | score={m.score:.3f}")
        print(f"  old_id: {_safe(m.old_id)}")
        print(f"  new_id: {_safe(m.new_id)}")
        print(f"  old_label: {_table_label(old_t)}")
        print(f"  new_label: {_table_label(new_t)}")
        if old_t:
            print(f"  old_path: {_heading_path(old_t)}")
        if new_t:
            print(f"  new_path: {_heading_path(new_t)}")

        changes = (m.details or {}).get("changes", []) if getattr(m, "details", None) else []
        if changes:
            print(f"  cell_changes: {len(changes)}")
            for ch in changes[:8]:
                print(f"    - cell(r={ch['row']}, c={ch['col']}): '{ch['old']}' -> '{ch['new']}'")

        breakdown = (m.details or {}).get("breakdown", {}) if getattr(m, "details", None) else {}
        if breakdown:
            print(f"  breakdown: {breakdown}")
        print()


def print_images(result, old_root, new_root):
    old_images = {x.image_id: x for x in (old_root.meta.get("images", []) or [])}
    new_images = {x.image_id: x for x in (new_root.meta.get("images", []) or [])}

    print_title("[图片对比结果]")
    items = result.image_matches or []
    if not items:
        print("无图片结果。")
        return

    for i, m in enumerate(items, 1):
        old_img = old_images.get(m.old_id) if m.old_id else None
        new_img = new_images.get(m.new_id) if m.new_id else None
        print(f"[{i}] relation={m.relation} | score={m.score:.3f}")
        print(f"  old_id: {_safe(m.old_id)}")
        print(f"  new_id: {_safe(m.new_id)}")
        print(f"  old_label: {_image_label(old_img)}")
        print(f"  new_label: {_image_label(new_img)}")
        if old_img:
            print(f"  old_path: {_heading_path(old_img)}")
        if new_img:
            print(f"  new_path: {_heading_path(new_img)}")

        breakdown = (m.details or {}).get("breakdown", {}) if getattr(m, "details", None) else {}
        if breakdown:
            print(f"  breakdown: {breakdown}")
        print()


def print_formulas(result, old_root, new_root):
    old_formulas = {x.formula_id: x for x in (old_root.meta.get("formulas", []) or [])}
    new_formulas = {x.formula_id: x for x in (new_root.meta.get("formulas", []) or [])}

    print_title("[公式对比结果]")
    items = result.formula_matches or []
    if not items:
        print("无公式结果。")
        return

    for i, m in enumerate(items, 1):
        old_f = old_formulas.get(m.old_id) if m.old_id else None
        new_f = new_formulas.get(m.new_id) if m.new_id else None
        print(f"[{i}] relation={m.relation} | score={m.score:.3f}")
        print(f"  old_id: {_safe(m.old_id)}")
        print(f"  new_id: {_safe(m.new_id)}")
        print(f"  old_text: {_formula_label(old_f)}")
        print(f"  new_text: {_formula_label(new_f)}")
        if old_f:
            print(f"  old_path: {_heading_path(old_f)}")
        if new_f:
            print(f"  new_path: {_heading_path(new_f)}")

        breakdown = (m.details or {}).get("breakdown", {}) if getattr(m, "details", None) else {}
        if breakdown:
            print(f"  breakdown: {breakdown}")
        print()


def main():
    if old_docx_path == r"your_old_docx_path_here.docx" or new_docx_path == r"your_new_docx_path_here.docx":
        raise ValueError("请先修改脚本顶部的 old_docx_path 和 new_docx_path")

    old_root = build_document_tree(old_docx_path)
    new_root = build_document_tree(new_docx_path)
    result = align_multimodal(old_root, new_root)

    print_title("[运行信息]")
    print(f"old_docx_path = {old_docx_path}")
    print(f"new_docx_path = {new_docx_path}")
    print(f"old tables/images/formulas = {len(old_root.meta.get('tables', []) or [])} / {len(old_root.meta.get('images', []) or [])} / {len(old_root.meta.get('formulas', []) or [])}")
    print(f"new tables/images/formulas = {len(new_root.meta.get('tables', []) or [])} / {len(new_root.meta.get('images', []) or [])} / {len(new_root.meta.get('formulas', []) or [])}")

    print_tables(result, old_root, new_root)
    print_images(result, old_root, new_root)
    print_formulas(result, old_root, new_root)


if __name__ == "__main__":
    main()
