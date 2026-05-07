from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union
import re

import heading_inducer
import pdf_table_inducer
from docx import Document
from docx.oxml.ns import qn
from lxml import etree
from docx.table import Table
from docx.text.paragraph import Paragraph

from document_tree_nodes import (
    AttachReason,
    BlockNode,
    BlockType,
    DocumentRoot,
    FormulaNode,
    FormulaType,
    ImageNode,
    RegionNode,
    RegionType,
    SectionNode,
    SourceType,
    SpanNode,
    SpanType,
    SplitReason,
    TableNode,
    TitleSource,
)
from layout_tree_inducer import reconstruct_paragraph_items

# -----------------------------
# Regex & heuristics
# -----------------------------
PURE_YEAR_PREFIX_RE = re.compile(r"^(19|20)\d{2}年")
CHAPTER_CN_RE = re.compile(r"^第[一二三四五六七八九十百千万\d]+章(?:[\s\u3000:：\-—]+|$)")
NUM_HEADING_RE = re.compile(r"^(?P<num>\d+(?:\.\d+){0,5})(?P<sep>[\s\u3000:：\-—]+)?(?P<rest>.*)$")
APPENDIX_RE = re.compile(r"^附录\s*[A-ZＡ-Ｚ一二三四五六七八九十]?.*")
MAJOR_HEADING_RE = re.compile(
    r"^(abstract|introduction|conclusion|results?\s*&\s*discussion|related work|materials? and methods?|methodology|discussion|摘要|引言|结论|结果与讨论)$",
    re.I,
)
CAPTION_RE = re.compile(r"^(?:figure|fig\.?|table)\s*(?:[A-Z]?[- ]?)?\d+[A-Z]?\b|^表\s*[A-ZＡ-Ｚ]?\s*[- ]?\d+[A-Z]?\b|^图\s*[A-ZＡ-Ｚ]?\s*[- ]?\d+[A-Z]?\b|^表[A-ZＡ-Ｚ]\d+\b|^图[A-ZＡ-Ｚ]\d+\b|^【\s*(?:table|figure|fig\.?)\s*(?:[A-Z]?[- ]?)?\d+[A-Z]?\s*】", re.I)
TOC_ANCHOR_RE = re.compile(r"^(文档结构导览|目录|contents?)$", re.I)
TOC_ENTRY_RE = re.compile(r"^(?:\d{1,2}(?:\.\d+)?\s+\S.+|附录\s*[A-ZＡ-Ｚ一二三四五六七八九十]\s*\S.*)$")
LIST_PREFIX_RE = re.compile(r"^((?:\(?\d+[\)）.、])|(?:[（(]?[一二三四五六七八九十]+[)）.、])|(?:[-•●▪◦]))\s*")
FORMULA_LIKE_RE = re.compile(r"[=≈≤≥∈∑∏√□−⋅∣]|\b(?:min|max|argmin|argmax|clip|median|Var|IQR|Spearman)\b", re.I)
PDF_MATH_PLACEHOLDER = "□"
PDF_FORMULA_ARTIFACT_CHARS = {"ᇣ", "ᇤ", "ᇥ", "ᇧ"}
PDF_PRIVATE_USE_REPLACEMENTS = {
    "\uf075": "•",
}
ENUM_BOUNDARY_RE = re.compile(r"(?:(?<=^)|(?<=[；;。！？!?]))\s*(?=(?:\(\d+\)|（\d+）|\([ivx]+\)|[（(]?[一二三四五六七八九十]+[)）.、]))", re.I)


# -----------------------------
# Low-level extraction
# -----------------------------
def iter_block_items(parent: Document) -> Iterable[Union[Paragraph, Table]]:
    for child in parent.element.body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, parent)
        elif child.tag.endswith("}tbl"):
            yield Table(child, parent)



def _localname(node) -> str:
    try:
        return etree.QName(node).localname
    except Exception:
        tag = getattr(node, "tag", "")
        return tag.split("}")[-1] if "}" in tag else tag


def _collapse_spaces(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _first_child(node, tag_name: str):
    for c in node:
        if _localname(c) == tag_name:
            return c
    return None


def _descendant_texts(node, tag_name: str = "t") -> List[str]:
    vals: List[str] = []
    for c in node.iter():
        if _localname(c) == tag_name and getattr(c, "text", None):
            vals.append(c.text)
    return vals


def omml_to_text(node) -> str:
    tag = _localname(node)
    if tag == "t":
        return node.text or ""
    if tag in {"r", "e", "sub", "sup", "num", "den", "fName", "lim", "nor", "oMath", "oMathPara", "scr"}:
        return "".join(omml_to_text(c) for c in node)
    if tag == "sSub":
        base_node = _first_child(node, "e")
        sub_node = _first_child(node, "sub")
        base = omml_to_text(base_node) if base_node is not None else ""
        sub = omml_to_text(sub_node) if sub_node is not None else ""
        return f"{base}_{sub}" if sub else base
    if tag == "sSup":
        base_node = _first_child(node, "e")
        sup_node = _first_child(node, "sup")
        base = omml_to_text(base_node) if base_node is not None else ""
        sup = omml_to_text(sup_node) if sup_node is not None else ""
        return f"{base}^{sup}" if sup else base
    if tag == "sSubSup":
        base_node = _first_child(node, "e")
        sub_node = _first_child(node, "sub")
        sup_node = _first_child(node, "sup")
        base = omml_to_text(base_node) if base_node is not None else ""
        sub = omml_to_text(sub_node) if sub_node is not None else ""
        sup = omml_to_text(sup_node) if sup_node is not None else ""
        out = base
        if sub:
            out += f"_{sub}"
        if sup:
            out += f"^{sup}"
        return out
    if tag == "f":
        num_node = _first_child(node, "num")
        den_node = _first_child(node, "den")
        num = omml_to_text(num_node) if num_node is not None else ""
        den = omml_to_text(den_node) if den_node is not None else ""
        if num and den:
            return f"({num})/({den})"
        return num or den
    if tag == "func":
        fname_node = _first_child(node, "fName")
        expr_node = _first_child(node, "e")
        fname = omml_to_text(fname_node) if fname_node is not None else ""
        expr = omml_to_text(expr_node) if expr_node is not None else ""
        return f"{fname}({expr})" if fname and expr else (fname or expr)
    if tag == "limLow":
        expr_node = _first_child(node, "e")
        lim_node = _first_child(node, "lim")
        expr = omml_to_text(expr_node) if expr_node is not None else ""
        lim = omml_to_text(lim_node) if lim_node is not None else ""
        return f"{expr}_{lim}" if expr and lim else (expr or lim)
    if tag == "nary":
        sym = "∑"
        nary_pr = _first_child(node, "naryPr")
        if nary_pr is not None:
            chr_node = _first_child(nary_pr, "chr")
            if chr_node is not None:
                sym = chr_node.get(qn("m:val")) or sym
        sub_node = _first_child(node, "sub")
        sup_node = _first_child(node, "sup")
        expr_node = _first_child(node, "e")
        sub = omml_to_text(sub_node) if sub_node is not None else ""
        sup = omml_to_text(sup_node) if sup_node is not None else ""
        expr = omml_to_text(expr_node) if expr_node is not None else ""
        out = sym
        if sub:
            out += f"_{sub}"
        if sup:
            out += f"^{sup}"
        out += expr
        return out
    if tag == "d":
        expr_node = _first_child(node, "e")
        expr = omml_to_text(expr_node) if expr_node is not None else ""
        return f"({expr})" if expr else ""
    if tag in {"rPr", "ctrlPr", "sSubPr", "sSupPr", "sSubSupPr", "fPr", "funcPr", "dPr", "naryPr", "groupChrPr", "sty", "grow", "limLoc", "sepChr", "chr"}:
        return ""
    return "".join(omml_to_text(c) for c in node)


_SIMPLE_TOKEN_RE = re.compile(r"^[A-Za-zΑ-Ωα-ωθλετρμσβγδΔΘΛΜΠΣΩ]+(?:_[A-Za-z0-9Α-Ωα-ωθλετρμσβγδΔΘΛΜΠΣΩ]+)?(?:\^[A-Za-z0-9*]+)?$")
_SIMPLE_LIST_RE = re.compile(r"^[A-Za-zΑ-Ωα-ωθλετρμσβγδΔΘΛΜΠΣΩ](?:\s*[,/×·]\s*[A-Za-zΑ-Ωα-ωθλετρμσβγδΔΘΛΜΠΣΩ]){1,3}$")
_KEEP_OPERATORS_RE = re.compile(r"[=≈≤≥∈+\-*/⋅±]|→|<-|->")
_FUNCTION_RE = re.compile(r"[A-Za-zΑ-Ωα-ωθλετρμσβγδΔΘΛΜΠΣΩ]{2,}\s*\(")
_INTERVAL_RE = re.compile(r"\[[^\]]+\]")


def should_keep_as_formula(expr: str, is_display: bool = False) -> bool:
    expr = _collapse_spaces(expr)
    if not expr:
        return False
    expr_core = expr.strip()
    while len(expr_core) >= 2 and expr_core[0] == "(" and expr_core[-1] == ")":
        expr_core = expr_core[1:-1].strip()
    if len(expr_core) <= 3:
        return False
    if _SIMPLE_TOKEN_RE.fullmatch(expr_core):
        return False
    if _SIMPLE_LIST_RE.fullmatch(expr_core):
        return False
    if re.fullmatch(r"[A-Za-zΑ-Ωα-ω]+(?:\s*[/×·]\s*[A-Za-zΑ-Ωα-ω]+){1,3}", expr_core):
        return False
    if re.fullmatch(r"[A-Za-zΑ-Ωα-ω0-9_\^→←]+", expr_core):
        return False
    has_operator = bool(_KEEP_OPERATORS_RE.search(expr_core))
    if is_display and len(expr_core) >= 5 and (has_operator or len(expr_core) >= 12):
        return True
    if has_operator and len(expr_core) >= 5:
        return True
    if not is_display and not has_operator:
        return False
    if _FUNCTION_RE.search(expr_core) and len(expr_core) >= 8 and any(sym in expr_core for sym in [',',';','=','+','-','/','×','·','[',']']):
        return True
    if _INTERVAL_RE.search(expr_core) and len(expr_core) >= 6:
        return True
    if "(" in expr_core and ")" in expr_core and len(expr_core) >= 10:
        inner = expr_core[expr_core.find("(")+1:expr_core.rfind(")")]
        if any(sym in inner for sym in [",",";","=","+","-","/","×","·"]):
            return True
    complex_marks = sum(expr_core.count(ch) for ch in ["_","^","(",")","[","]"])
    if complex_marks >= 3 and len(expr_core) >= 12 and re.search(r"\d", expr_core):
        return True
    return False


def extract_paragraph_content(paragraph: Paragraph, formula_marker_template="[FORMULA_{id}: {text}]") -> dict:
    parts: List[str] = []
    formulas: List[dict] = []
    formula_id = 0

    def _append_formula(formula_text: str, is_display: bool, raw_tag: str):
        nonlocal formula_id
        formula_text = _collapse_spaces(formula_text)
        if not formula_text:
            return
        if should_keep_as_formula(formula_text, is_display=is_display):
            formula_id += 1
            marker = formula_marker_template.format(id=formula_id, text=formula_text)
            parts.append(marker)
            formulas.append({"id": formula_id, "text": formula_text, "is_display": is_display, "raw_tag": raw_tag})
        else:
            parts.append(formula_text)

    for child in paragraph._element.iterchildren():
        tag = _localname(child)
        if tag == "r":
            texts = _descendant_texts(child, "t")
            if texts:
                parts.append("".join(texts))
            continue
        if tag in {"oMath", "oMathPara"}:
            _append_formula(omml_to_text(child), tag == "oMathPara", tag)
            continue
        texts = _descendant_texts(child, "t")
        if texts:
            parts.append("".join(texts))
        for m in child.iter():
            if _localname(m) in {"oMath", "oMathPara"}:
                _append_formula(omml_to_text(m), _localname(m) == "oMathPara", _localname(m))
    return {"text": _collapse_spaces("".join(parts)), "formulas": formulas}


def extract_full_text(paragraph: Paragraph) -> str:
    return extract_paragraph_content(paragraph)["text"]


def extract_cell_text(cell) -> str:
    parts: List[str] = []
    for p in cell.paragraphs:
        txt = normalize_text(extract_full_text(p))
        if txt:
            parts.append(txt)
    return "\n".join(parts)

def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\xa0", " ")
    text = re.sub(r"[\t\r\f]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def count_natural_chars(text: str) -> int:
    return len(re.findall(r"[A-Za-z\u4e00-\u9fff]", text or ""))


def extract_cell_text(cell) -> str:
    parts = []
    for p in cell.paragraphs:
        txt = normalize_text(extract_full_text(p))
        if txt:
            parts.append(txt)
    return "\n".join(parts)


def extract_images(paragraph: Paragraph, doc_part) -> List[dict]:
    images = []
    blips = paragraph._element.xpath(".//a:blip")
    for blip in blips:
        rId = blip.get(qn("r:embed"))
        if not rId or rId not in doc_part.related_parts:
            continue
        part = doc_part.related_parts[rId]
        images.append({"image_bytes": part.blob, "image_name": str(part.partname)})
    return images




def is_caption_like(text: str) -> bool:
    text = normalize_text(text)
    if not text:
        return False
    if CAPTION_RE.match(text):
        return True
    # appendix-style captions like 表A1 / 图B2 / Table A1
    if re.match(r"^(?:table|figure|fig\.?)\s+[A-Z]\d+\b", text, re.I):
        return True
    if re.match(r"^[表图][A-ZＡ-Ｚ]\d+\b", text):
        return True
    return False

CAPTION_PREFIX_RE = re.compile(
    r"^(?:图|表|Figure|Fig\.?|Table)\s*"
    r"[A-Za-z０-９0-9一二三四五六七八九十]+"
    r"(?:[-—–．.、][A-Za-z０-９0-9一二三四五六七八九十]+)*"
    r"\s*",
    re.I
)


def is_strict_image_caption(text: str) -> bool:
    text = normalize_text(text)
    if not text:
        return False
    if not re.match(r"^(?:图|Figure|Fig\.?)", text, re.I):
        return False
    if count_natural_chars(text) > 40:
        return False
    # 避免把句子正文误判成图注：图注通常很短、几乎不含句末标点和连接词
    if re.search(r"[。！？；;]", text):
        return False
    if re.search(r"(?:因此|所以|同时|但是|并且|以及|如果|通过|为了|对于)", text):
        return False
    return bool(CAPTION_PREFIX_RE.match(text) or is_caption_like(text))


def split_inline_image_caption(text: str, has_images: bool = False) -> Tuple[str, Optional[str]]:
    """拆分同一段中的正文 + 图注尾巴。

    只在存在图片对象时才激活强拆分，避免把正文中的普通“见图1”引用误切掉。
    兼容：
    - 图1.1 标题
    - 图1.1标题
    - Figure 2.3 Title
    - Figure 2.3Title
    """
    text = normalize_text(text)
    if not text:
        return "", None
    if is_strict_image_caption(text):
        return "", text
    if not has_images:
        return text, None

    for pat in [
        r"(?P<body>.*?)(?P<cap>(?:图|Figure|Fig\.?)\s*[A-Za-z０-９0-9一二三四五六七八九十]+(?:[-—–．.、][A-Za-z０-９0-9一二三四五六七八九十]+)*(?:\s*[:：]\s*|\s*)[^。！？；;]{1,40})$",
        r"(?P<body>.*?)(?P<cap>(?:图|Figure|Fig\.?)\s*[A-Za-z０-９0-9一二三四五六七八九十]+(?:[-—–．.、][A-Za-z０-９0-9一二三四五六七八九十]+)*)$",
    ]:
        m = re.match(pat, text, re.I)
        if not m:
            continue

        cap = normalize_text(m.group("cap"))
        body = normalize_text(m.group("body"))

        if is_strict_image_caption(cap):
            # 避免把纯正文误拆；但允许“图片段 + 紧跟图注尾巴”这种情况
            if not body or count_natural_chars(body) >= 8:
                return body, cap

    return text, None


def find_nearby_image_caption(raw_items: List[dict], idx: int) -> Optional[Tuple[int, str]]:
    """给图片寻找相邻独立图注，只看前后 1 段，且中间不能有表格。"""
    candidates = []
    for off in (-1, 1):
        j = idx + off
        if j < 0 or j >= len(raw_items):
            continue
        it = raw_items[j]
        if it.get("kind") != "paragraph":
            continue
        if it.get("images"):
            continue

        txt = normalize_text(it.get("text", "")) or normalize_text(it.get("full_text", ""))
        if is_strict_image_caption(txt):
            candidates.append((j, txt))

    return candidates[0] if candidates else None


def is_strict_table_caption(text: str) -> bool:
    text = normalize_text(text)
    if not text:
        return False
    if not re.match(r"^(?:表|Table)", text, re.I):
        return False
    if count_natural_chars(text) > 42:
        return False
    if re.search(r"[。！？；;]", text):
        return False
    if re.search(r"(?:因此|所以|同时|但是|并且|以及|如果|通过|为了|对于)", text):
        return False
    return bool(CAPTION_PREFIX_RE.match(text) or is_caption_like(text))


def split_inline_table_caption(text: str, near_table: bool = False) -> Tuple[str, Optional[str]]:
    """拆分同一段中的正文 + 表题尾巴。仅在相邻存在表格时启用，避免误切正文引用。"""
    text = normalize_text(text)
    if not text:
        return "", None
    if is_strict_table_caption(text):
        return "", text
    if not near_table:
        return text, None
    m = None
    for pat in [
        r"(?P<body>.*?)(?P<cap>(?:表|Table)\s*[A-Za-z０-９0-9一二三四五六七八九十]+(?:[-—–．.、][A-Za-z０-９0-9一二三四五六七八九十]+)*\s+[^。！？；;]{1,26})$",
        r"(?P<body>.*?)(?P<cap>(?:表|Table)\s*[A-Za-z０-９0-9一二三四五六七八九十]+(?:[-—–．.、][A-Za-z０-９0-9一二三四五六七八九十]+)*)$",
    ]:
        m = re.match(pat, text, re.I)
        if m:
            cap = normalize_text(m.group('cap'))
            body = normalize_text(m.group('body'))
            if is_strict_table_caption(cap):
                if not body or count_natural_chars(body) >= 12:
                    return body, cap
    return text, None


def find_nearby_table_caption(raw_items: List[dict], idx: int) -> Optional[Tuple[int, str]]:
    """给表格寻找相邻独立表题，只看前后 1 段。优先前一段。"""
    candidates = []
    for off in (-1, 1):
        j = idx + off
        if j < 0 or j >= len(raw_items):
            continue
        it = raw_items[j]
        if it.get('kind') != 'paragraph':
            continue
        txt = normalize_text(it.get('text', '')) or normalize_text(it.get('inline_table_caption', ''))
        if txt and is_strict_table_caption(txt) and not it.get('images'):
            candidates.append((j, txt))
    return candidates[0] if candidates else None

def paragraph_style_level(paragraph: Paragraph) -> Optional[int]:
    style_name = getattr(getattr(paragraph, "style", None), "name", "") or ""
    m = re.match(r"Heading\s*(\d+)$", style_name, re.I)
    return int(m.group(1)) if m else None


def paragraph_bold_ratio(paragraph: Paragraph) -> float:
    if not paragraph.runs:
        return 0.0
    total = sum(len(r.text or "") for r in paragraph.runs)
    if total <= 0:
        return 0.0
    bold = sum(len(r.text or "") for r in paragraph.runs if getattr(r, "bold", False))
    return bold / total


def is_probable_doc_title(text: str, paragraph: Paragraph) -> bool:
    text = normalize_text(text)
    if not text or is_caption_like(text):
        return False
    style_level = paragraph_style_level(paragraph)
    align = getattr(getattr(paragraph, "paragraph_format", None), "alignment", None)
    br = paragraph_bold_ratio(paragraph)
    return style_level is None and len(text) <= 220 and count_natural_chars(text) >= 10 and (br >= 0.55 or str(align).endswith("CENTER (1)"))


def is_formula_like(text: str) -> bool:
    text = normalize_text(text)
    if not text:
        return False
    if PDF_MATH_PLACEHOLDER in text and count_natural_chars(text) <= max(18, len(text) // 2):
        return True
    return bool(FORMULA_LIKE_RE.search(text) and count_natural_chars(text) <= max(14, len(text) // 3))


def classify_paragraph_block(text: str) -> BlockType:
    text = normalize_text(text)
    if not text:
        return BlockType.UNKNOWN
    if is_caption_like(text):
        return BlockType.CAPTION
    if LIST_PREFIX_RE.match(text):
        return BlockType.LIST
    if is_formula_like(text):
        return BlockType.FORMULA
    return BlockType.PARAGRAPH


# -----------------------------
# Span splitting
# -----------------------------

def split_spans(text: str, parent_block_id: str) -> Tuple[List[SpanNode], List[str]]:
    text = normalize_text(text)
    if not text:
        return [], []

    split_notes: List[str] = []
    coarse: List[Tuple[str, SplitReason]] = []
    buf: List[str] = []
    quote_depth = 0
    paren_depth = 0
    bracket_depth = 0

    def flush(reason: SplitReason):
        piece = "".join(buf).strip()
        if piece:
            coarse.append((piece, reason))

    for ch in text:
        buf.append(ch)
        if ch in "“‘":
            quote_depth += 1
        elif ch in "”’":
            quote_depth = max(0, quote_depth - 1)
        elif ch in "（(":
            paren_depth += 1
        elif ch in "）)":
            paren_depth = max(0, paren_depth - 1)
        elif ch in "【[":
            bracket_depth += 1
        elif ch in "】]":
            bracket_depth = max(0, bracket_depth - 1)

        if ch in "。！？!?；;" and quote_depth == 0 and paren_depth == 0 and bracket_depth == 0:
            flush(SplitReason.TERMINAL_PUNCTUATION)
            buf = []

    if buf:
        flush(SplitReason.FALLBACK_NO_SPLIT)

    refined: List[Tuple[str, SplitReason, bool]] = []
    for piece, reason in coarse:
        starts = [m.start() for m in ENUM_BOUNDARY_RE.finditer(piece)]
        starts = [0] + [s for s in starts if s != 0]
        if len(starts) <= 1:
            refined.append((piece, reason, False))
        else:
            starts = sorted(set(starts))
            for a, b in zip(starts, starts[1:] + [len(piece)]):
                sub = piece[a:b].strip()
                if sub:
                    refined.append((sub, SplitReason.ENUMERATION_BOUNDARY, False))
            split_notes.append(f"枚举边界切分: {piece[:40]}")

    spans: List[SpanNode] = []
    running_offset = 0
    for idx, (part, reason, risk) in enumerate(refined):
        span_type = SpanType.ENUMERATION_ITEM if (LIST_PREFIX_RE.match(part) or re.match(r"^(?:\(\d+\)|（\d+）)", part)) else SpanType.SENTENCE
        if "[FORMULA_" in part and count_natural_chars(part) < 20:
            span_type = SpanType.INLINE_FORMULA_REF
        elif FORMULA_LIKE_RE.search(part) and len(part) < 80 and count_natural_chars(part) < 12:
            span_type = SpanType.INLINE_FORMULA_REF

        char_start = text.find(part, running_offset)
        char_end = char_start + len(part) if char_start >= 0 else None
        if char_start >= 0:
            running_offset = char_end or running_offset
        spans.append(
            SpanNode(
                span_id=f"{parent_block_id}_span_{idx}",
                span_type=span_type,
                parent_block_id=parent_block_id,
                text=part,
                local_index=idx,
                char_start=char_start if char_start >= 0 else None,
                char_end=char_end,
                confidence=0.95 if span_type != SpanType.INLINE_FORMULA_REF else 0.85,
                split_reason=reason,
                is_semantic_risk_split=risk,
            )
        )
    for i, sp in enumerate(spans):
        sp.prev_text = spans[i - 1].text if i > 0 else None
        sp.next_text = spans[i + 1].text if i + 1 < len(spans) else None
    return spans, split_notes

# -----------------------------
# Heading detection
# -----------------------------
def get_heading_candidate(paragraph: Paragraph) -> Optional[dict]:
    raw = normalize_text(extract_full_text(paragraph))
    if not raw or is_caption_like(raw):
        return None

    # Never upgrade figure/table captions to sections, even if Word styles are noisy
    if is_caption_like(raw):
        return None
    # Hard reject obvious body paragraphs
    if PURE_YEAR_PREFIX_RE.match(raw) and len(raw) > 18:
        return None
    if raw.endswith("。") or raw.endswith("；") or raw.endswith(";"):
        return None
    if len(raw) > 120:
        return None
    if re.match(r"^(stage\s*\d+|gate[-\s][A-Z])", raw, re.I):
        return None
    if is_formula_like(raw):
        return None
    if ":" in raw or "：" in raw:
        # 非样式标题中，带冒号的行更可能是正文/列表项，而不是 section 标题
        if paragraph_style_level(paragraph) is None:
            return None

    style_name = getattr(getattr(paragraph, "style", None), "name", "") or ""
    style_level = paragraph_style_level(paragraph)
    bold_ratio = paragraph_bold_ratio(paragraph)
    align = getattr(getattr(paragraph, "paragraph_format", None), "alignment", None)

    numbered_level: Optional[int] = None
    number_prefix: Optional[str] = None
    confidence = 0.0
    reason = ""
    title_source = TitleSource.UNKNOWN

    if APPENDIX_RE.match(raw):
        numbered_level = 1
        number_prefix = re.match(r"^附录\s*[A-ZＡ-Ｚ一二三四五六七八九十]?", raw).group(0)
        confidence = 0.98
        reason = "appendix"
        title_source = TitleSource.NUMBER_PATTERN
    elif CHAPTER_CN_RE.match(raw):
        numbered_level = 1
        number_prefix = CHAPTER_CN_RE.match(raw).group(0).strip()
        confidence = 0.98
        reason = "chapter_numbered"
        title_source = TitleSource.NUMBER_PATTERN
    else:
        m = NUM_HEADING_RE.match(raw)
        if m:
            candidate_num = m.group("num")
            rest = (m.group("rest") or "").strip()
            sep = m.group("sep")
            # Conservative rules: don't treat long year-led sentences as headings
            if PURE_YEAR_PREFIX_RE.match(raw):
                m = None
            elif "." not in candidate_num:
                # 一级编号标题，要求必须有正文内容，且不是普通长句
                if rest and len(candidate_num) <= 2 and len(raw) <= 70 and count_natural_chars(rest) >= 2:
                    numbered_level = 1
                    number_prefix = candidate_num
                    confidence = 0.97
                    reason = "numbered_l1"
                    title_source = TitleSource.NUMBER_PATTERN
            else:
                # 允许 2.1机理... / 2.1.1完美... 这种无空格标题
                if rest and len(raw) <= 90 and count_natural_chars(rest) >= 2 and not re.match(r"^\d", rest):
                    numbered_level = candidate_num.count(".") + 1
                    number_prefix = candidate_num
                    confidence = 0.97
                    reason = "numbered"
                    title_source = TitleSource.NUMBER_PATTERN

    is_major = bool(MAJOR_HEADING_RE.match(raw))
    punct_count = len(re.findall(r"[，。！？；,:;]", raw))
    heuristic_title = False
    if numbered_level is None:
        looks_short = len(raw) <= 60
        no_sentence_punct = punct_count == 0 or (punct_count == 1 and raw.endswith(":"))
        natural = count_natural_chars(raw)
        if looks_short and natural >= 4 and no_sentence_punct and not is_formula_like(raw):
            # conservative: only if style heading or visually strong/major
            if style_level is not None or bold_ratio >= 0.6 or is_major:
                heuristic_title = True
                confidence = max(confidence, 0.88 if style_level is not None else (0.84 if is_major else 0.72))
                reason = "heuristic_title"
                title_source = TitleSource.WORD_STYLE if style_level is not None else (TitleSource.SEMANTIC_GUESS if is_major else TitleSource.FONT_HEURISTIC)

    if numbered_level is None and style_level is None and not heuristic_title and not is_major:
        return None

    if is_major and numbered_level is None:
        confidence = max(confidence, 0.92)
        reason = reason or "major_heading"
        title_source = TitleSource.SEMANTIC_GUESS

    return {
        "title_text": raw,
        "style_level": style_level,
        "numbered_level": numbered_level,
        "number_prefix": number_prefix,
        "is_major": is_major,
        "bold_ratio": bold_ratio,
        "align": str(align) if align is not None else None,
        "confidence": confidence if confidence > 0 else 0.6,
        "reason": reason or ("style" if style_level else "heuristic"),
        "style_name": style_name,
        "title_source": title_source,
    }


def make_span_block(item: dict, block_counter: int, parent_section: Optional[SectionNode]) -> Optional[BlockNode]:
    text = item.get("text", "")
    if not text:
        return None
    block_id = f"blk_{block_counter}"
    block_type = classify_paragraph_block(text)
    spans, split_notes = split_spans(text, block_id)
    # drop punctuation-only garbage
    if count_natural_chars(text) == 0 and not item.get("images"):
        return None
    conf = 0.95 if block_type != BlockType.UNKNOWN else 0.5
    return BlockNode(
        block_id=block_id,
        block_type=block_type,
        parent_section_id=parent_section.section_id if parent_section else None,
        text=text,
        order_index=item["block_index"],
        page=item.get("page"),
        spans=spans,
        paragraph_id=item.get("paragraph_id"),
        block_index=item["block_index"],
        confidence=conf,
        attach_reason=AttachReason.DIRECT_UNDER_SECTION if parent_section else AttachReason.DIRECT_UNDER_REGION,
        raw_text=item.get("raw_text", text),
        normalized_text=text,
        split_notes=split_notes,
    )


def _median(values: List[float]) -> float:
    nums = sorted(value for value in values if value > 0)
    if not nums:
        return 0.0
    mid = len(nums) // 2
    if len(nums) % 2:
        return nums[mid]
    return (nums[mid - 1] + nums[mid]) / 2.0


def _pdf_visual_heading_level(font_size: float, body_font_size: float) -> int:
    delta = font_size - body_font_size
    if delta >= 5.0:
        return 1
    if delta >= 3.0:
        return 2
    return 3


def _get_pdf_heading_candidate(text: str, font_size: float, body_font_size: float, bold_ratio: float) -> Optional[dict]:
    raw = normalize_text(text)
    if not raw or is_caption_like(raw):
        return None
    if PURE_YEAR_PREFIX_RE.match(raw) and len(raw) > 18:
        return None
    if raw.endswith("。") or raw.endswith("；") or raw.endswith(";"):
        return None
    if len(raw) > 120:
        return None
    if re.match(r"^(stage\s*\d+|gate[-\s][A-Z])", raw, re.I):
        return None
    if is_formula_like(raw):
        return None
    if (":" in raw or "：" in raw) and font_size < body_font_size + 1.2 and bold_ratio < 0.6:
        return None

    numbered_level: Optional[int] = None
    number_prefix: Optional[str] = None
    confidence = 0.0
    reason = ""
    title_source = TitleSource.UNKNOWN
    style_level: Optional[int] = None

    if APPENDIX_RE.match(raw):
        numbered_level = 1
        number_prefix = re.match(r"^附录\s*[A-ZＡ-Ｚ一二三四五六七八九十]?", raw).group(0)
        confidence = 0.98
        reason = "appendix"
        title_source = TitleSource.NUMBER_PATTERN
    elif CHAPTER_CN_RE.match(raw):
        numbered_level = 1
        number_prefix = CHAPTER_CN_RE.match(raw).group(0).strip()
        confidence = 0.98
        reason = "chapter_numbered"
        title_source = TitleSource.NUMBER_PATTERN
    else:
        m = NUM_HEADING_RE.match(raw)
        if m and not PURE_YEAR_PREFIX_RE.match(raw):
            candidate_num = m.group("num")
            rest = (m.group("rest") or "").strip()
            if "." not in candidate_num:
                if rest and len(candidate_num) <= 2 and len(raw) <= 70 and count_natural_chars(rest) >= 2:
                    numbered_level = 1
                    number_prefix = candidate_num
                    confidence = 0.97
                    reason = "numbered_l1"
                    title_source = TitleSource.NUMBER_PATTERN
            elif rest and len(raw) <= 90 and count_natural_chars(rest) >= 2 and not re.match(r"^\d", rest):
                numbered_level = candidate_num.count(".") + 1
                number_prefix = candidate_num
                confidence = 0.97
                reason = "numbered"
                title_source = TitleSource.NUMBER_PATTERN

    is_major = bool(MAJOR_HEADING_RE.match(raw))
    punct_count = len(re.findall(r"[，。！？；,:;]", raw))
    visual_heading = font_size >= body_font_size + 1.2 or bold_ratio >= 0.6
    if numbered_level is None and not is_major:
        looks_short = len(raw) <= 60
        no_sentence_punct = punct_count == 0 or (punct_count == 1 and raw.endswith(":"))
        if looks_short and count_natural_chars(raw) >= 4 and no_sentence_punct and not is_formula_like(raw) and visual_heading:
            style_level = _pdf_visual_heading_level(font_size, body_font_size)
            confidence = max(confidence, 0.78 if bold_ratio >= 0.6 else 0.72)
            reason = "pdf_visual_heading"
            title_source = TitleSource.FONT_HEURISTIC

    if is_major and numbered_level is None:
        confidence = max(confidence, 0.92)
        reason = reason or "major_heading"
        title_source = TitleSource.SEMANTIC_GUESS

    if numbered_level is None and style_level is None and not is_major:
        return None

    return {
        "title_text": raw,
        "style_level": style_level,
        "numbered_level": numbered_level,
        "number_prefix": number_prefix,
        "is_major": is_major,
        "bold_ratio": bold_ratio,
        "align": None,
        "confidence": confidence if confidence > 0 else 0.6,
        "reason": reason or ("pdf_style" if style_level else "pdf_heuristic"),
        "style_name": "PDF",
        "title_source": title_source,
    }


def _is_probable_pdf_title(item: dict, body_font_size: float) -> bool:
    text = normalize_text(item.get("text", ""))
    if not text or is_caption_like(text):
        return False
    if item.get("page") not in (None, 1):
        return False
    if NUM_HEADING_RE.match(text) or MAJOR_HEADING_RE.match(text):
        return False
    font_size = float(item.get("font_size", 0.0) or 0.0)
    bold_ratio = float(item.get("bold_ratio", 0.0) or 0.0)
    return (
        len(text) <= 220
        and count_natural_chars(text) >= 8
        and (font_size >= body_font_size + 2.0 or bold_ratio >= 0.55)
    )


def _sanitize_pdf_text(text: str, normalize_output: bool = True) -> Tuple[str, int, int]:
    if not text:
        return "", 0, 0
    out: List[str] = []
    replaced = 0
    removed_artifacts = 0
    for ch in text:
        code = ord(ch)
        if ch in PDF_PRIVATE_USE_REPLACEMENTS:
            out.append(PDF_PRIVATE_USE_REPLACEMENTS[ch])
            continue
        if ch in PDF_FORMULA_ARTIFACT_CHARS:
            removed_artifacts += 1
            continue
        if ch == "\ufffd" or 0xD800 <= code <= 0xDFFF:
            if not out or out[-1] != PDF_MATH_PLACEHOLDER:
                out.append(PDF_MATH_PLACEHOLDER)
            replaced += 1
            continue
        out.append(ch)
    text = "".join(out)
    if normalize_output:
        text = normalize_text(text)
    text = re.sub(rf"{re.escape(PDF_MATH_PLACEHOLDER)}{{2,}}", PDF_MATH_PLACEHOLDER, text)
    return text, replaced, removed_artifacts


def _extract_pdf_raw_line_text(line: dict) -> Tuple[str, int, int, int, int, List[float]]:
    line_texts: List[str] = []
    replaced = 0
    removed_artifacts = 0
    char_count = 0
    bold_chars = 0
    sizes: List[float] = []

    for span in line.get("spans", []) or []:
        chars = span.get("chars")
        if chars:
            span_text = "".join(str(ch.get("c") or "") for ch in chars)
        else:
            span_text = str(span.get("text") or "")

        span_text, repl_count, artifact_count = _sanitize_pdf_text(span_text, normalize_output=False)
        if not span_text:
            continue

        line_texts.append(span_text)
        replaced += repl_count
        removed_artifacts += artifact_count

        size = float(span.get("size", 0.0) or 0.0)
        if size > 0:
            sizes.append(size)
        chars_len = len(span_text.strip())
        char_count += chars_len
        font_name = str(span.get("font") or "").lower()
        if "bold" in font_name or "black" in font_name or "heavy" in font_name:
            bold_chars += chars_len

    return normalize_text("".join(line_texts)), replaced, removed_artifacts, char_count, bold_chars, sizes


def _sanitize_pdf_table_text(text: str) -> str:
    return _sanitize_pdf_text(text, normalize_output=True)[0]


def _pdf_table_to_raw_item(table: pdf_table_inducer.PdfTableCandidate) -> dict:
    text_rows = [" | ".join(row) for row in table.rows if any(cell for cell in row)]
    table_text = "\n".join(text_rows)
    return {
        "kind": "table",
        "rows": table.rows,
        "text": table_text,
        "raw_text": table_text,
        "full_text": table_text,
        "block_index": 0,
        "paragraph_id": 0,
        "style_name": "PDFTable",
        "page": table.page,
        "bbox": table.bbox,
        "heading_candidate": None,
        "is_title_candidate": False,
        "inline_image_caption": None,
        "inline_table_caption": None,
        "images": [],
        "is_empty": not bool(table_text),
        "pdf_table_meta": {
            "source": table.source,
            "row_count": table.row_count,
            "col_count": table.col_count,
            "confidence": table.confidence,
            "parse_notes": list(table.parse_notes),
        },
    }


def _remove_items_covered_by_pdf_tables(raw_items: List[dict], tables: List[pdf_table_inducer.PdfTableCandidate]) -> List[dict]:
    if not tables:
        return raw_items
    out: List[dict] = []
    for item in raw_items:
        if item.get("kind") != "paragraph":
            out.append(item)
            continue
        if any(_pdf_item_overlaps_table(item, table) for table in tables):
            continue
        out.append(item)
    return out


def _pdf_item_overlaps_table(item: dict, table: pdf_table_inducer.PdfTableCandidate) -> bool:
    if item.get("page") != table.page:
        return False
    bbox = _coerce_pdf_bbox(item)
    if bbox is None:
        return False
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    if table.bbox[0] - 2.0 <= cx <= table.bbox[2] + 2.0 and table.bbox[1] - 2.0 <= cy <= table.bbox[3] + 2.0:
        return True
    intersection = _bbox_intersection_area(bbox, table.bbox)
    item_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    return intersection / item_area >= 0.55


def _bbox_intersection_area(left: Tuple[float, float, float, float], right: Tuple[float, float, float, float]) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _sort_and_reindex_pdf_items(raw_items: List[dict]) -> List[dict]:
    def key(item: dict) -> Tuple[int, float, float, int]:
        bbox = _coerce_pdf_bbox(item)
        kind_order = {"paragraph": 0, "table": 1, "image": 2}.get(item.get("kind"), 3)
        return (
            int(item.get("page") or 0),
            bbox[1] if bbox else float(item.get("block_index", 0) or 0),
            bbox[0] if bbox else 0.0,
            kind_order,
        )

    sorted_items = sorted(raw_items, key=key)
    for idx, item in enumerate(sorted_items):
        item["block_index"] = idx
        item["paragraph_id"] = idx
    return sorted_items


def _repair_pdf_math_from_companion_docx(raw_items: List[dict], file_path: str, warnings: List[str]) -> List[dict]:
    companion_docx = Path(file_path).with_suffix(".docx")
    if not companion_docx.exists():
        return raw_items
    if not any(PDF_MATH_PLACEHOLDER in str(item.get("text") or "") for item in raw_items):
        return raw_items

    try:
        docx_tree = _build_docx_document_tree(str(companion_docx))
    except Exception as exc:
        warnings.append(f"PDF math repair skipped: failed to parse companion DOCX {companion_docx.name}: {exc}")
        return raw_items

    docx_blocks = [
        block
        for block in docx_tree.all_blocks()
        if normalize_text(getattr(block, "text", "") or "")
    ]
    repaired = 0
    for item in raw_items:
        if item.get("kind") != "paragraph":
            continue
        pdf_text = normalize_text(item.get("text", ""))
        if PDF_MATH_PLACEHOLDER not in pdf_text:
            continue
        best_text, best_ratio = _best_docx_math_repair_text(pdf_text, docx_blocks)
        if not best_text or best_ratio < 0.62:
            continue
        if _math_richness(best_text) <= _math_richness(pdf_text):
            continue
        item["raw_text"] = best_text
        item["text"] = best_text
        item["full_text"] = best_text
        item["pdf_math_repaired_from_docx"] = str(companion_docx)
        item["pdf_math_repair_score"] = round(best_ratio, 6)
        repaired += 1

    if repaired:
        warnings.append(
            f"PDF math symbols repaired from companion DOCX {companion_docx.name} for {repaired} paragraph(s)."
        )
    return raw_items


def _best_docx_math_repair_text(pdf_text: str, docx_blocks: List[BlockNode]) -> Tuple[str, float]:
    pdf_key = _math_repair_key(pdf_text)
    if not pdf_key:
        return "", 0.0
    best_text = ""
    best_ratio = 0.0
    for block in docx_blocks:
        docx_text = normalize_text(block.text)
        docx_key = _math_repair_key(docx_text)
        if not docx_key:
            continue
        ratio = SequenceMatcher(None, pdf_key[:900], docx_key[:900]).ratio()
        if pdf_key[:80] and pdf_key[:80] in docx_key:
            ratio = max(ratio, 0.74)
        if ratio > best_ratio:
            best_text = docx_text
            best_ratio = ratio
    return best_text, best_ratio


def _math_repair_key(text: str) -> str:
    text = normalize_text(text or "")
    text = re.sub(r"\[FORMULA_\d+:[^\]]+\]", PDF_MATH_PLACEHOLDER, text)
    text = re.sub(r"[\U0001D400-\U0001D7FF\u0370-\u03FF]", PDF_MATH_PLACEHOLDER, text)
    text = re.sub(r"[A-Za-z]_[A-Za-z0-9]+(?:\^[A-Za-z0-9]+)?", PDF_MATH_PLACEHOLDER, text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(rf"{re.escape(PDF_MATH_PLACEHOLDER)}+", PDF_MATH_PLACEHOLDER, text)
    return text


def _math_richness(text: str) -> int:
    text = normalize_text(text or "")
    return (
        len(re.findall(r"[\U0001D400-\U0001D7FF\u0370-\u03FF]", text)) * 3
        + len(re.findall(r"\[FORMULA_\d+:[^\]]+\]", text)) * 6
        - text.count(PDF_MATH_PLACEHOLDER) * 2
    )


def _extract_pdf_raw_items(file_path: str) -> Tuple[List[dict], int, List[str]]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("PDF parsing requires PyMuPDF. Install package 'pymupdf' to parse .pdf files.") from exc

    raw_items: List[dict] = []
    warnings: List[str] = []
    font_sizes: List[float] = []
    try:
        pdf_doc = fitz.open(file_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to open PDF file: {file_path}") from exc

    try:
        page_count = int(getattr(pdf_doc, "page_count", 0) or len(pdf_doc))
        block_index = 0
        paragraph_id = 0
        glyph_replacement_count = 0
        formula_artifact_count = 0
        for page_number, page in enumerate(pdf_doc, start=1):
            page_dict = page.get_text("rawdict")
            for block in page_dict.get("blocks", []) or []:
                if block.get("type") == 1:
                    image_ext = str(block.get("ext") or "bin").strip(".") or "bin"
                    image_number = block.get("number", paragraph_id)
                    image_name = f"pdf_page_{page_number}_image_{image_number}.{image_ext}"
                    image_bytes = block.get("image") or b""
                    raw_items.append(
                        {
                            "kind": "image",
                            "raw_text": image_name,
                            "text": image_name,
                            "images": [
                                {
                                    "image_name": image_name,
                                    "image_bytes": image_bytes,
                                    "byte_size": int(block.get("size", 0) or len(image_bytes or b"")),
                                    "width": block.get("width"),
                                    "height": block.get("height"),
                                    "ext": image_ext,
                                }
                            ],
                            "inline_image_caption": None,
                            "inline_table_caption": None,
                            "full_text": image_name,
                            "heading_candidate": None,
                            "paragraph_id": paragraph_id,
                            "block_index": block_index,
                            "is_empty": False,
                            "is_title_candidate": False,
                            "style_name": "PDFImage",
                            "page": page_number,
                            "font_size": 0.0,
                            "bold_ratio": 0.0,
                            "bbox": block.get("bbox"),
                            "pdf_image_meta": {
                                "width": block.get("width"),
                                "height": block.get("height"),
                                "ext": image_ext,
                                "size": block.get("size"),
                            },
                        }
                    )
                    paragraph_id += 1
                    block_index += 1
                    continue
                if block.get("type") != 0:
                    continue
                line_texts: List[str] = []
                sizes: List[float] = []
                char_count = 0
                bold_chars = 0
                for line in block.get("lines", []) or []:
                    line_text, repl_count, artifact_count, line_chars, line_bold_chars, line_sizes = _extract_pdf_raw_line_text(line)
                    if line_text:
                        line_texts.append(line_text)
                    glyph_replacement_count += repl_count
                    formula_artifact_count += artifact_count
                    char_count += line_chars
                    bold_chars += line_bold_chars
                    sizes.extend(line_sizes)
                    font_sizes.extend(line_sizes)
                raw_text = " ".join(line_texts)
                text = normalize_text(raw_text)
                if not text:
                    continue
                font_size = max(sizes) if sizes else 0.0
                bold_ratio = bold_chars / char_count if char_count > 0 else 0.0
                raw_items.append(
                    {
                        "kind": "paragraph",
                        "raw_text": raw_text,
                        "text": text,
                        "images": [],
                        "inline_image_caption": None,
                        "inline_table_caption": None,
                        "full_text": text,
                        "heading_candidate": None,
                        "paragraph_id": paragraph_id,
                        "block_index": block_index,
                        "is_empty": False,
                        "is_title_candidate": False,
                        "style_name": "PDF",
                        "page": page_number,
                        "font_size": font_size,
                        "bold_ratio": bold_ratio,
                        "bbox": block.get("bbox"),
                        "pdf_glyph_replacements": glyph_replacement_count,
                    }
                )
                paragraph_id += 1
                block_index += 1
        table_candidates = pdf_table_inducer.extract_pdf_table_candidates(
            pdf_doc,
            normalize_text=normalize_text,
            sanitize_text=_sanitize_pdf_table_text,
        )
        if table_candidates:
            raw_items = _remove_items_covered_by_pdf_tables(raw_items, table_candidates)
            raw_items.extend(_pdf_table_to_raw_item(table) for table in table_candidates)
            raw_items = _sort_and_reindex_pdf_items(raw_items)
    finally:
        pdf_doc.close()

    if glyph_replacement_count:
        warnings.append(
            f"PDF 数学字体中有 {glyph_replacement_count} 个不可还原字形，已用 {PDF_MATH_PLACEHOLDER} 占位，避免输出 U+FFFD。"
        )
    if formula_artifact_count:
        warnings.append(f"PDF 公式装饰字形中有 {formula_artifact_count} 个布局伪字符已移除。")
    body_font_size = _median(font_sizes)
    for item in raw_items:
        if item.get("kind") == "paragraph":
            item["heading_candidate"] = _get_pdf_heading_candidate(
                item.get("text", ""),
                float(item.get("font_size", 0.0) or 0.0),
                body_font_size,
                float(item.get("bold_ratio", 0.0) or 0.0),
            )
            item["is_title_candidate"] = _is_probable_pdf_title(item, body_font_size)
        else:
            item["heading_candidate"] = None
            item["is_title_candidate"] = False
    raw_items = reconstruct_paragraph_items(
        raw_items,
        body_font_size=body_font_size,
        normalize_text=normalize_text,
        is_caption_like=is_caption_like,
        text_kind="paragraph",
    )
    raw_items = _repair_pdf_math_from_companion_docx(raw_items, file_path, warnings)
    for item in raw_items:
        if item.get("kind") == "paragraph":
            item["heading_candidate"] = _get_pdf_heading_candidate(
                item.get("text", ""),
                float(item.get("font_size", 0.0) or 0.0),
                body_font_size,
                float(item.get("bold_ratio", 0.0) or 0.0),
            )
            item["is_title_candidate"] = _is_probable_pdf_title(item, body_font_size)
        else:
            item["heading_candidate"] = None
            item["is_title_candidate"] = False
    if not raw_items:
        warnings.append("PDF 未提取到文本块；如果是扫描件，需要先做 OCR。")
    return raw_items, page_count, warnings


def _init_region_nodes(root: DocumentRoot) -> Dict[RegionType, RegionNode]:
    region_nodes: Dict[RegionType, RegionNode] = {}
    for rt in [RegionType.COVER, RegionType.PREFACE, RegionType.TOC, RegionType.BODY, RegionType.APPENDIX, RegionType.UNRESOLVED]:
        region_nodes[rt] = RegionNode(
            region_id=f"region_{rt.value}",
            region_type=rt,
            order_start=0,
            order_end=0,
            confidence=1.0,
            title_hint=None,
            trigger_rules=[],
            raw_block_ids=[],
        )
        root.add_region(region_nodes[rt])
    return region_nodes


def _coerce_pdf_bbox(item: dict) -> Optional[Tuple[float, float, float, float]]:
    if item.get("bbox") is None:
        return None
    try:
        return tuple(float(value) for value in item.get("bbox"))  # type: ignore[return-value]
    except Exception:
        return None


def _add_pdf_image_blocks(
    *,
    item: dict,
    block_counter: int,
    region: RegionNode,
    attach_parent: Optional[SectionNode],
    image_objs: List[ImageNode],
    image_caption: Optional[str] = None,
) -> int:
    text = item.get("text", "")
    bidx = item["block_index"]
    bbox = _coerce_pdf_bbox(item)
    for img in item.get("images", []) or []:
        block_id = f"blk_{block_counter}"
        img_id = f"img_{len(image_objs)}"
        img_node = ImageNode(
            image_id=img_id,
            parent_block_id=block_id,
            parent_section_id=attach_parent.section_id if attach_parent else None,
            page=item.get("page"),
            order_index=bidx,
            image_name=img.get("image_name") or text,
            bbox=bbox,
            heading_path=attach_parent.heading_path.copy() if attach_parent else [],
            confidence=0.95,
            caption=image_caption,
            raw_meta={
                "byte_size": img.get("byte_size"),
                "width": img.get("width"),
                "height": img.get("height"),
                "ext": img.get("ext"),
            },
        )
        if image_caption:
            img_node.parse_notes.append("caption_attached")
        image_objs.append(img_node)
        blk = BlockNode(
            block_id=block_id,
            block_type=BlockType.IMAGE,
            parent_section_id=attach_parent.section_id if attach_parent else None,
            text=img_node.image_name or text,
            order_index=bidx,
            page=item.get("page"),
            paragraph_id=item.get("paragraph_id"),
            block_index=bidx,
            bbox=bbox,
            confidence=0.95,
            attach_reason=AttachReason.DIRECT_UNDER_SECTION if attach_parent else AttachReason.DIRECT_UNDER_REGION,
            object_ref_ids=[img_id],
            raw_text=img_node.image_name or text,
            normalized_text=img_node.image_name or text,
        )
        if attach_parent is None:
            region.add_block(blk)
        else:
            attach_parent.add_block(blk)
        block_counter += 1
    return block_counter


def _add_pdf_table_block(
    *,
    item: dict,
    block_counter: int,
    region: RegionNode,
    attach_parent: Optional[SectionNode],
    table_objs: List[TableNode],
    table_caption: Optional[str] = None,
) -> int:
    block_id = f"blk_{block_counter}"
    table_id = f"table_{len(table_objs)}"
    bbox = _coerce_pdf_bbox(item)
    rows = item.get("rows", []) or []
    table_meta = item.get("pdf_table_meta", {}) or {}
    confidence = float(table_meta.get("confidence", 0.9) or 0.9)
    tnode = TableNode(
        table_id=table_id,
        parent_block_id=block_id,
        parent_section_id=attach_parent.section_id if attach_parent else None,
        rows=rows,
        page=item.get("page"),
        order_index=item["block_index"],
        caption=table_caption,
        heading_path=attach_parent.heading_path.copy() if attach_parent else [],
        bbox=bbox,
        confidence=confidence,
        raw_meta={
            "row_count": len(rows),
            "col_count": max((len(row) for row in rows), default=0),
            "caption": table_caption or "",
            **table_meta,
        },
    )
    if table_caption:
        tnode.parse_notes.append("caption_attached")
    table_objs.append(tnode)
    blk = BlockNode(
        block_id=block_id,
        block_type=BlockType.TABLE,
        parent_section_id=attach_parent.section_id if attach_parent else None,
        text=item.get("text", ""),
        order_index=item["block_index"],
        page=item.get("page"),
        paragraph_id=item.get("paragraph_id"),
        block_index=item["block_index"],
        bbox=bbox,
        confidence=confidence,
        attach_reason=AttachReason.DIRECT_UNDER_SECTION if attach_parent else AttachReason.DIRECT_UNDER_REGION,
        object_ref_ids=[table_id],
        raw_text=item.get("raw_text", item.get("text", "")),
        normalized_text=item.get("text", ""),
    )
    if attach_parent is None:
        region.add_block(blk)
    else:
        attach_parent.add_block(blk)
    return block_counter + 1


def _add_pdf_formula_meta(root: DocumentRoot, block: BlockNode, item: dict, attach_parent: Optional[SectionNode]) -> None:
    if block.block_type != BlockType.FORMULA or not block.text.strip():
        return
    formula_id = f"formula_{len(root.meta.get('formulas', []))}"
    fn = FormulaNode(
        formula_id=formula_id,
        parent_block_id=block.block_id,
        parent_section_id=attach_parent.section_id if attach_parent else None,
        text=block.text,
        page=block.page,
        order_index=block.order_index,
        formula_type=FormulaType.DISPLAY,
        heading_path=attach_parent.heading_path.copy() if attach_parent else [],
        confidence=block.confidence,
        raw_text=item.get("raw_text", block.text),
        normalized_text=block.normalized_text,
    )
    root.meta.setdefault("formulas", []).append(fn)
    block.object_ref_ids.append(fn.formula_id)


def _build_pdf_document_tree(file_path: str) -> DocumentRoot:
    raw_items, page_count, warnings = _extract_pdf_raw_items(file_path)
    root = DocumentRoot(
        doc_id=Path(file_path).stem,
        title="",
        source_path=file_path,
        source_type=SourceType.PDF,
        page_count=page_count,
    )
    root.parse_notes.append("PDF 文本由 PyMuPDF 提取，并归一化为 paragraph/block/span 文档树。")
    root.warnings.extend(warnings)
    root.global_block_count = len(raw_items)

    title_indices = heading_inducer.find_doc_title_indices(raw_items)
    title, title_idx = heading_inducer.find_doc_title(raw_items, normalize_text=normalize_text)
    root.title = title or root.doc_id
    if title_idx is not None:
        for idx in title_indices or [title_idx]:
            raw_items[idx]["consumed_as_doc_title"] = True
        root.parse_notes.append(f"PDF 文档标题来自 block#{title_idx}: {root.title}")
    else:
        root.warnings.append("未可靠识别 PDF 文档标题，使用文件名作为 title")

    region_map = heading_inducer.assign_regions(
        raw_items,
        normalize_text=normalize_text,
        toc_anchor_re=TOC_ANCHOR_RE,
        toc_entry_re=TOC_ENTRY_RE,
        appendix_re=APPENDIX_RE,
    )
    if raw_items and not any(value in (RegionType.BODY, RegionType.APPENDIX) for value in region_map.values()):
        for idx, item in enumerate(raw_items):
            region_map[idx] = RegionType.COVER if item.get("consumed_as_doc_title") else RegionType.BODY
        root.warnings.append("PDF 未识别到明确正文起点，已将非标题文本作为 BODY 处理。")
    root.meta["region_map"] = {k: v.value for k, v in region_map.items()}
    region_nodes = _init_region_nodes(root)

    heading_items = []
    for idx, item in enumerate(raw_items):
        if region_map.get(idx) not in (RegionType.BODY, RegionType.APPENDIX):
            continue
        if item["kind"] == "paragraph" and not item.get("consumed_as_doc_title") and item.get("heading_candidate") and item["text"]:
            cand = dict(item["heading_candidate"])
            cand["item_index"] = idx
            heading_items.append(cand)
    heading_inducer.infer_heading_levels(heading_items)
    heading_by_idx = {cand["item_index"]: cand for cand in heading_items}

    stacks: Dict[RegionType, List[SectionNode]] = {RegionType.BODY: [], RegionType.APPENDIX: []}
    sec_counters = {RegionType.BODY: 0, RegionType.APPENDIX: 0}
    block_counter = 0
    section_map: Dict[str, SectionNode] = {}
    table_objs: List[TableNode] = []
    image_objs: List[ImageNode] = []
    root.meta["tables"] = table_objs
    root.meta["images"] = image_objs
    root.meta.setdefault("formulas", [])

    if not heading_items:
        first_body_idx = next(
            (
                idx
                for idx, item in enumerate(raw_items)
                if region_map.get(idx) == RegionType.BODY and not item.get("consumed_as_doc_title")
            ),
            None,
        )
        if first_body_idx is not None:
            first_item = raw_items[first_body_idx]
            sec = SectionNode(
                section_id="sec_body_0",
                title_text=root.title or "Document Body",
                level=1,
                parent_id=None,
                order_index=first_item["block_index"],
                number_prefix=None,
                page_start=first_item.get("page"),
                page_end=first_item.get("page"),
                block_start=first_item["block_index"],
                block_end=first_item["block_index"],
                confidence=0.45,
                title_style="PDF",
                title_source=TitleSource.UNKNOWN,
                title_candidates=[],
                rejected_level_candidates=[],
                attach_reason="pdf_fallback_body_section",
            )
            sec.heading_path = [sec.title_text]
            region_nodes[RegionType.BODY].add_section(sec)
            stacks[RegionType.BODY].append(sec)
            section_map[sec.section_id] = sec
            sec_counters[RegionType.BODY] = 1
            root.parse_notes.append("PDF 未识别到章节标题，创建 fallback BODY section 以供对齐。")

    for idx, item in enumerate(raw_items):
        region_type = region_map.get(idx, RegionType.UNRESOLVED)
        region = region_nodes[region_type]
        if item.get("consumed_as_doc_title") or item.get("consumed_as_image_caption") or item.get("consumed_as_table_caption"):
            continue
        text = item.get("text", "")
        bidx = item["block_index"]

        if region_type in (RegionType.BODY, RegionType.APPENDIX):
            if item.get("kind") == "image":
                attach_parent = heading_inducer.choose_attach_section(stacks[region_type])
                nearby = find_nearby_image_caption(raw_items, idx)
                image_caption = nearby[1] if nearby is not None else None
                if nearby is not None:
                    raw_items[nearby[0]]["consumed_as_image_caption"] = True
                block_counter = _add_pdf_image_blocks(
                    item=item,
                    block_counter=block_counter,
                    region=region,
                    attach_parent=attach_parent,
                    image_objs=image_objs,
                    image_caption=image_caption,
                )
                continue
            if item.get("kind") == "table":
                attach_parent = heading_inducer.choose_attach_section(stacks[region_type])
                nearby_table_cap = find_nearby_table_caption(raw_items, idx)
                table_caption = nearby_table_cap[1] if nearby_table_cap is not None else None
                if nearby_table_cap is not None:
                    raw_items[nearby_table_cap[0]]["consumed_as_table_caption"] = True
                block_counter = _add_pdf_table_block(
                    item=item,
                    block_counter=block_counter,
                    region=region,
                    attach_parent=attach_parent,
                    table_objs=table_objs,
                    table_caption=table_caption,
                )
                continue

            cand = heading_by_idx.get(idx)
            final_level = cand.get("final_level") if cand else None
            if final_level is not None and text:
                section_stack = stacks[region_type]
                while section_stack and section_stack[-1].level >= final_level:
                    section_stack.pop()
                parent = section_stack[-1] if section_stack else None
                sec_id = f"sec_{region_type.value}_{sec_counters[region_type]}"
                sec = SectionNode(
                    section_id=sec_id,
                    title_text=text,
                    level=final_level,
                    parent_id=parent.section_id if parent else None,
                    order_index=bidx,
                    number_prefix=cand.get("number_prefix"),
                    page_start=item.get("page"),
                    page_end=item.get("page"),
                    block_start=bidx,
                    block_end=bidx,
                    confidence=cand.get("confidence", 0.8),
                    title_style=cand.get("style_name"),
                    title_source=cand.get("title_source", TitleSource.UNKNOWN),
                    title_candidates=[cand],
                    rejected_level_candidates=[],
                    attach_reason=cand.get("reason", "pdf_inferred"),
                )
                section_map[sec_id] = sec
                sec.heading_path = heading_inducer.build_heading_path(sec, section_map)
                if parent is None:
                    region.add_section(sec)
                else:
                    parent.add_child_section(sec)
                section_stack.append(sec)
                sec_counters[region_type] += 1
                continue

            attach_parent = heading_inducer.choose_attach_section(stacks[region_type])
            blk = make_span_block(item, block_counter, attach_parent)
            if blk is None:
                continue
            blk.raw_text = item.get("raw_text", blk.raw_text)
            blk.normalized_text = item.get("text", blk.normalized_text)
            if item.get("bbox") is not None:
                try:
                    blk.bbox = tuple(float(value) for value in item.get("bbox"))
                except Exception:
                    blk.bbox = None
            if attach_parent is None:
                blk.attach_reason = AttachReason.FALLBACK_TO_REGION
                region.add_block(blk)
            else:
                blk.attach_reason = AttachReason.DIRECT_UNDER_SECTION
                attach_parent.add_block(blk)
            _add_pdf_formula_meta(root, blk, item, attach_parent)
        else:
            if item.get("kind") == "image":
                block_counter = _add_pdf_image_blocks(
                    item=item,
                    block_counter=block_counter,
                    region=region,
                    attach_parent=None,
                    image_objs=image_objs,
                    image_caption=None,
                )
                continue
            if item.get("kind") == "table":
                block_counter = _add_pdf_table_block(
                    item=item,
                    block_counter=block_counter,
                    region=region,
                    attach_parent=None,
                    table_objs=table_objs,
                    table_caption=None,
                )
                continue

            blk = make_span_block(item, block_counter, None)
            if blk is None:
                continue
            blk.raw_text = item.get("raw_text", blk.raw_text)
            blk.normalized_text = item.get("text", blk.normalized_text)
            if item.get("bbox") is not None:
                try:
                    blk.bbox = tuple(float(value) for value in item.get("bbox"))
                except Exception:
                    blk.bbox = None
            blk.attach_reason = AttachReason.DIRECT_UNDER_REGION
            region.add_block(blk)
            _add_pdf_formula_meta(root, blk, item, None)
        block_counter += 1

    return root


# -----------------------------
# Main builder
# -----------------------------
def build_document_tree(file_path: str) -> DocumentRoot:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".docx":
        return _build_docx_document_tree(file_path)
    if suffix == ".pdf":
        return _build_pdf_document_tree(file_path)
    raise ValueError(f"Unsupported document type: {file_path}. Expected .docx or .pdf.")


def _build_docx_document_tree(file_path: str) -> DocumentRoot:
    doc = Document(file_path)
    root = DocumentRoot(doc_id=Path(file_path).stem, title="", source_path=file_path, source_type=SourceType.DOCX)

    raw_items: List[dict] = []
    paragraph_id = 0
    block_index = 0
    table_objs: List[TableNode] = []
    image_objs: List[ImageNode] = []

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            raw_text = extract_full_text(block)
            text = normalize_text(raw_text)
            imgs = extract_images(block, doc.part)
            body_text, inline_image_caption = split_inline_image_caption(text, has_images=bool(imgs))
            heading = get_heading_candidate(block) if body_text else None
            raw_items.append({
                "kind": "paragraph",
                "paragraph": block,
                "raw_text": raw_text,
                "text": body_text,
                "images": imgs,
                "inline_image_caption": inline_image_caption,
                "full_text": text,
                "heading_candidate": heading,
                "paragraph_id": paragraph_id,
                "block_index": block_index,
                "is_empty": (not body_text and not imgs and not inline_image_caption),
                "is_title_candidate": is_probable_doc_title(body_text, block),
                "style_name": getattr(getattr(block, "style", None), "name", "") or "",
                "page": None,
            })
            paragraph_id += 1
        else:
            rows = []
            for row in block.rows:
                rows.append([normalize_text(extract_cell_text(cell)) for cell in row.cells])
            text_rows = [" | ".join(r) for r in rows if any(c for c in r)]
            table_text = "\n".join(text_rows)
            raw_items.append({
                "kind": "table",
                "rows": rows,
                "text": table_text,
                "block_index": block_index,
                "paragraph_id": paragraph_id,
                "style_name": "",
                "page": None,
            })
        block_index += 1


    # 预处理：仅当段落紧邻表格时，才尝试从段尾拆出表题，避免把正文中的普通“见表X”引用误识别为表题。
    for i, item in enumerate(raw_items):
        if item.get('kind') != 'paragraph':
            continue
        full_text = normalize_text(item.get('full_text', item.get('text', '')))
        near_table = ((i > 0 and raw_items[i - 1].get('kind') == 'table') or (i + 1 < len(raw_items) and raw_items[i + 1].get('kind') == 'table'))
        body_text, inline_table_caption = split_inline_table_caption(full_text, near_table=near_table)
        item['inline_table_caption'] = inline_table_caption
        # 仅当真的拆出了表题时才覆盖 text，避免影响图片逻辑或普通正文
        if inline_table_caption:
            item['text'] = body_text
            item['is_empty'] = (not body_text and not item.get('images') and not item.get('inline_image_caption'))

    root.global_block_count = len(raw_items)
    title, title_idx = heading_inducer.find_doc_title(raw_items, normalize_text=normalize_text)
    root.title = title or root.doc_id
    if title_idx is not None:
        raw_items[title_idx]["consumed_as_doc_title"] = True
        root.parse_notes.append(f"文档标题来自 block#{title_idx}: {root.title}")
    else:
        root.warnings.append("未可靠识别文档标题，使用文件名作为 title")

    region_map = heading_inducer.assign_regions(
        raw_items,
        normalize_text=normalize_text,
        toc_anchor_re=TOC_ANCHOR_RE,
        toc_entry_re=TOC_ENTRY_RE,
        appendix_re=APPENDIX_RE,
    )
    root.meta["region_map"] = {k: v.value for k, v in region_map.items()}

    region_nodes: Dict[RegionType, RegionNode] = {}
    for rt in [RegionType.COVER, RegionType.PREFACE, RegionType.TOC, RegionType.BODY, RegionType.APPENDIX, RegionType.UNRESOLVED]:
        region_nodes[rt] = RegionNode(
            region_id=f"region_{rt.value}",
            region_type=rt,
            order_start=0,
            order_end=0,
            confidence=1.0,
            title_hint=None,
            trigger_rules=[],
            raw_block_ids=[],
        )
        root.add_region(region_nodes[rt])

    heading_items = []
    for idx, item in enumerate(raw_items):
        if region_map.get(idx) not in (RegionType.BODY, RegionType.APPENDIX):
            continue
        if item["kind"] == "paragraph" and not item.get("consumed_as_doc_title") and item.get("heading_candidate") and item["text"]:
            cand = dict(item["heading_candidate"])
            cand["item_index"] = idx
            heading_items.append(cand)
    heading_inducer.infer_heading_levels(heading_items)
    heading_by_idx = {cand["item_index"]: cand for cand in heading_items}

    stacks: Dict[RegionType, List[SectionNode]] = {RegionType.BODY: [], RegionType.APPENDIX: []}
    sec_counters = {RegionType.BODY: 0, RegionType.APPENDIX: 0}
    block_counter = 0
    section_map: Dict[str, SectionNode] = {}

    for idx, item in enumerate(raw_items):
        region_type = region_map.get(idx, RegionType.UNRESOLVED)
        region = region_nodes[region_type]
        if item.get("consumed_as_doc_title") or item.get("consumed_as_image_caption") or item.get("consumed_as_table_caption"):
            continue

        if item["kind"] == "paragraph":
            text = item.get("text", "")
            imgs = item.get("images", [])
            para_id = item["paragraph_id"]
            bidx = item["block_index"]

            if region_type in (RegionType.BODY, RegionType.APPENDIX):
                cand = heading_by_idx.get(idx)
                final_level = cand.get("final_level") if cand else None

                if final_level is not None and text:
                    section_stack = stacks[region_type]
                    while section_stack and section_stack[-1].level >= final_level:
                        section_stack.pop()
                    parent = section_stack[-1] if section_stack else None
                    sec_id = f"sec_{region_type.value}_{sec_counters[region_type]}"
                    sec = SectionNode(
                        section_id=sec_id,
                        title_text=text,
                        level=final_level,
                        parent_id=parent.section_id if parent else None,
                        order_index=bidx,
                        number_prefix=cand.get("number_prefix"),
                        page_start=item.get("page"),
                        page_end=item.get("page"),
                        block_start=bidx,
                        block_end=bidx,
                        confidence=cand.get("confidence", 0.8),
                        title_style=cand.get("style_name"),
                        title_source=cand.get("title_source", TitleSource.UNKNOWN),
                        title_candidates=[cand],
                        rejected_level_candidates=[],
                        attach_reason=cand.get("reason", "inferred"),
                    )
                    section_map[sec_id] = sec
                    sec.heading_path = heading_inducer.build_heading_path(sec, section_map)
                    if parent is None:
                        region.add_section(sec)
                    else:
                        parent.add_child_section(sec)
                    section_stack.append(sec)
                    sec_counters[region_type] += 1
                    continue

                attach_parent = heading_inducer.choose_attach_section(stacks[region_type])
                nearby_cap = None
                if imgs and not item.get("inline_image_caption"):
                    nearby = find_nearby_image_caption(raw_items, idx)
                    if nearby is not None:
                        nearby_cap = nearby[1]
                        raw_items[nearby[0]]["consumed_as_image_caption"] = True
                image_caption = item.get("inline_image_caption") or nearby_cap
                for img in imgs:
                    block_id = f"blk_{block_counter}"
                    img_id = f"img_{len(image_objs)}"
                    img_node = ImageNode(
                        image_id=img_id,
                        parent_block_id=block_id,
                        parent_section_id=attach_parent.section_id if attach_parent else None,
                        page=item.get("page"),
                        order_index=bidx,
                        image_name=img["image_name"],
                        heading_path=attach_parent.heading_path.copy() if attach_parent else [],
                        confidence=1.0,
                        caption=image_caption,
                        raw_meta={
                            "image_bytes": bytes(img.get("image_bytes", b"")) if img.get("image_bytes") else b"",
                            "byte_size": len(img.get("image_bytes", b"")),
                            "content_md5": (__import__("hashlib").md5(bytes(img.get("image_bytes", b""))).hexdigest() if img.get("image_bytes") else ""),
                        },
                    )
                    if image_caption:
                        img_node.parse_notes.append("caption_attached")
                    image_objs.append(img_node)
                    blk = BlockNode(
                        block_id=block_id,
                        block_type=BlockType.IMAGE,
                        parent_section_id=attach_parent.section_id if attach_parent else None,
                        text=img["image_name"],
                        order_index=bidx,
                        page=item.get("page"),
                        paragraph_id=para_id,
                        block_index=bidx,
                        confidence=1.0,
                        attach_reason=AttachReason.DIRECT_UNDER_SECTION if attach_parent else AttachReason.DIRECT_UNDER_REGION,
                        object_ref_ids=[img_id],
                        raw_text=img["image_name"],
                        normalized_text=img["image_name"],
                    )
                    if attach_parent is None:
                        region.add_block(blk)
                    else:
                        attach_parent.add_block(blk)
                    block_counter += 1

                if not text:
                    continue
                blk = make_span_block(item, block_counter, attach_parent)
                if blk is None:
                    continue
                if attach_parent is None:
                    blk.attach_reason = AttachReason.FALLBACK_TO_REGION
                    region.add_block(blk)
                else:
                    blk.attach_reason = AttachReason.DIRECT_UNDER_SECTION
                    attach_parent.add_block(blk)
                if blk.block_type == BlockType.FORMULA and blk.text.strip():
                    formula_id = f"formula_{len(root.meta.get('formulas', []))}"
                    fn = FormulaNode(
                        formula_id=formula_id,
                        parent_block_id=blk.block_id,
                        parent_section_id=attach_parent.section_id if attach_parent else None,
                        text=blk.text,
                        page=blk.page,
                        order_index=blk.order_index,
                        formula_type=FormulaType.DISPLAY,
                        heading_path=attach_parent.heading_path.copy() if attach_parent else [],
                        confidence=blk.confidence,
                        raw_text=item.get("raw_text", blk.text),
                        normalized_text=blk.normalized_text,
                    )
                    root.meta.setdefault("formulas", []).append(fn)
                    blk.object_ref_ids.append(fn.formula_id)
                block_counter += 1
            else:
                nearby_cap = None
                if imgs and not item.get("inline_image_caption"):
                    nearby = find_nearby_image_caption(raw_items, idx)
                    if nearby is not None:
                        nearby_cap = nearby[1]
                        raw_items[nearby[0]]["consumed_as_image_caption"] = True
                image_caption = item.get("inline_image_caption") or nearby_cap
                for img in imgs:
                    block_id = f"blk_{block_counter}"
                    img_id = f"img_{len(image_objs)}"
                    img_node = ImageNode(
                        image_id=img_id,
                        parent_block_id=block_id,
                        parent_section_id=None,
                        page=item.get("page"),
                        order_index=bidx,
                        image_name=img["image_name"],
                        heading_path=[],
                        confidence=1.0,
                        caption=image_caption,
                        raw_meta={
                            "image_bytes": bytes(img.get("image_bytes", b"")) if img.get("image_bytes") else b"",
                            "byte_size": len(img.get("image_bytes", b"")),
                            "content_md5": (__import__("hashlib").md5(bytes(img.get("image_bytes", b""))).hexdigest() if img.get("image_bytes") else ""),
                        },
                    )
                    if image_caption:
                        img_node.parse_notes.append("caption_attached")
                    image_objs.append(img_node)
                    blk = BlockNode(
                        block_id=block_id,
                        block_type=BlockType.IMAGE,
                        parent_section_id=None,
                        text=img["image_name"],
                        order_index=bidx,
                        page=item.get("page"),
                        paragraph_id=para_id,
                        block_index=bidx,
                        confidence=1.0,
                        attach_reason=AttachReason.DIRECT_UNDER_REGION,
                        object_ref_ids=[img_id],
                        raw_text=img["image_name"],
                        normalized_text=img["image_name"],
                    )
                    region.add_block(blk)
                    block_counter += 1
                if not text:
                    continue
                blk = make_span_block(item, block_counter, None)
                if blk is None:
                    continue
                blk.attach_reason = AttachReason.DIRECT_UNDER_REGION
                region.add_block(blk)
                block_counter += 1
        else:
            attach_parent = heading_inducer.choose_attach_section(stacks.get(region_type, [])) if region_type in (RegionType.BODY, RegionType.APPENDIX) else None
            nearby_table_cap = find_nearby_table_caption(raw_items, idx)
            table_caption = nearby_table_cap[1] if nearby_table_cap is not None else None
            if nearby_table_cap is not None:
                raw_items[nearby_table_cap[0]]["consumed_as_table_caption"] = True
            block_id = f"blk_{block_counter}"
            table_id = f"table_{len(table_objs)}"
            heading_path = attach_parent.heading_path.copy() if attach_parent else []
            tnode = TableNode(
                table_id=table_id,
                parent_block_id=block_id,
                parent_section_id=attach_parent.section_id if attach_parent else None,
                rows=item["rows"],
                page=item.get("page"),
                order_index=item["block_index"],
                caption=table_caption,
                heading_path=heading_path,
                confidence=1.0,
                raw_meta={"row_count": len(item['rows']), "col_count": max((len(r) for r in item['rows']), default=0), "caption": table_caption or ""},
            )
            if table_caption:
                tnode.parse_notes.append("caption_attached")
            table_objs.append(tnode)
            blk = BlockNode(
                block_id=block_id,
                block_type=BlockType.TABLE,
                parent_section_id=attach_parent.section_id if attach_parent else None,
                text=item["text"],
                order_index=item["block_index"],
                page=item.get("page"),
                paragraph_id=item.get("paragraph_id"),
                block_index=item["block_index"],
                confidence=1.0,
                attach_reason=AttachReason.DIRECT_UNDER_SECTION if attach_parent else AttachReason.DIRECT_UNDER_REGION,
                object_ref_ids=[table_id],
                raw_text=item["text"],
                normalized_text=item["text"],
            )
            if attach_parent is None:
                region.add_block(blk)
            else:
                attach_parent.add_block(blk)
            block_counter += 1

    root.meta["tables"] = table_objs
    root.meta["images"] = image_objs
    root.meta.setdefault("formulas", [])
    return root


def _enum_name(x):
    return x.value if hasattr(x, 'value') else str(x)


def _block_preview(text: str, width: int = 88) -> str:
    text = normalize_text(text)
    return text if len(text) <= width else text[:width - 1] + "…"


def _print_block(block: BlockNode, prefix: str, is_last: bool, show_spans: bool = True) -> None:
    branch = "└── " if is_last else "├── "
    obj_hint = f" refs={block.object_ref_ids}" if block.object_ref_ids else ""
    print(f"{prefix}{branch}{_enum_name(block.block_type).title()}Block [id={block.block_id}, idx={block.block_index}, attach={_enum_name(block.attach_reason)}{obj_hint}]: {_block_preview(block.text)}")
    if show_spans and block.spans:
        sp_prefix = prefix + ("    " if is_last else "│   ")
        for i, sp in enumerate(block.spans):
            sb = "└── " if i == len(block.spans) - 1 else "├── "
            risk = " [risk]" if sp.is_semantic_risk_split else ""
            print(f"{sp_prefix}{sb}Span[{_enum_name(sp.span_type)}] #{sp.local_index}{risk}: {_block_preview(sp.text, 96)}")


def _print_section(section: SectionNode, prefix: str, is_last: bool) -> None:
    branch = "└── " if is_last else "├── "
    num = f" ({section.number_prefix})" if section.number_prefix else ""
    src = f" source={_enum_name(section.title_source)}"
    print(f"{prefix}{branch}Section L{section.level}{num}: {section.title_text} [id={section.section_id},{src}, conf={section.confidence:.2f}]")
    new_prefix = prefix + ("    " if is_last else "│   ")
    items = []
    items.extend((b.order_index, "block", b) for b in section.children_blocks)
    items.extend((s.order_index, "section", s) for s in section.children_sections)
    items.sort(key=lambda x: x[0])
    for i, (_, kind, obj) in enumerate(items):
        last_child = i == len(items) - 1
        if kind == "block":
            _print_block(obj, new_prefix, last_child)
        else:
            _print_section(obj, new_prefix, last_child)


def print_document_tree(root: DocumentRoot, show_spans: bool = True) -> None:
    print(f"DocumentRoot: {root.title} [doc_id={root.doc_id}, source={_enum_name(root.source_type)}]")
    regions = [r for r in root.regions if r.children_blocks or r.children_sections]
    for i, region in enumerate(regions):
        rb = "└── " if i == len(regions) - 1 else "├── "
        print(f"{rb}Region[{_enum_name(region.region_type)}] [id={region.region_id}, conf={region.confidence:.2f}]")
        prefix = "    " if i == len(regions) - 1 else "│   "
        items = []
        items.extend((b.order_index, "block", b) for b in region.children_blocks)
        items.extend((s.order_index, "section", s) for s in region.children_sections)
        items.sort(key=lambda x: x[0])
        for j, (_, kind, obj) in enumerate(items):
            last = j == len(items) - 1
            if kind == "block":
                _print_block(obj, prefix, last, show_spans=show_spans)
            else:
                _print_section(obj, prefix, last)


if __name__ == "__main__":
    import sys
    tree = build_document_tree(sys.argv[1])
    print_document_tree(tree)
