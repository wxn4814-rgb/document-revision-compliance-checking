from __future__ import annotations

ALLOWED_ACTIONS = {"补充", "澄清", "修改", "删除", "重组", "修正"}
ALLOWED_TARGETS = {"清晰性", "证据", "论断", "结构", "图表", "语言", "方法", "范围"}
ALLOWED_LOCATIONS = {"显式", "弱定位", "全局"}
ALLOWED_EXPLICITNESS = {"显式", "隐式"}
ALLOWED_ROLES = {"request", "issue", "reason", "background"}

EXPLICIT_PATTERNS = [
    r"第\s*\d+(?:\.\d+)*\s*节",
    r"第\s*\d+(?:\.\d+)*\s*章",
    r"第\s*\d+\s*部分",
    r"图\s*\d+",
    r"表\s*\d+",
    r"第\s*\d+\s*行",
    r"公式\s*\(?\d+\)?",
]

WEAK_ANCHORS = [
    "摘要", "引言", "实验设置", "实验结果", "结论", "图例", "图注",
    "表注", "基线方法", "基线", "结果讨论", "结果", "方程", "变量"
]

SPLIT_CONNECTORS = [r"并且", r"而且", r"同时", r"此外", r"另外", r"以及"]
NON_REQUEST_PHRASES = {"感谢作者", "工作很有价值", "写得很好"}

REQUEST_CUES = [
    "建议", "请", "需要", "应当", "应该", "缺少", "未明确", "未明确定义",
    "不清晰", "不清楚", "需要更详细", "需要更详细的解释", "需要更详细的讨论",
    "作者们需要", "作者需要", "我建议", "存在矛盾", "缺乏深入讨论"
]

REASON_LEADING_CUES = ["因此", "导致", "然而", "但", "后来", "作者将此归因于", "例如"]
EXPLICIT_REQUEST_CUES = ["建议", "请", "需要", "应当", "应该", "作者们需要", "作者需要", "我建议"]

RATIONALE_CUES = [
    "缺少图例", "解释较为困难", "未明确定义", "缺乏深入讨论",
    "表现不一致", "结论存在矛盾", "不清晰", "不清楚"
]
