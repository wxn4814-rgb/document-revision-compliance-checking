from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from .models import CoreRequestUnit, RequestAction, RequestLocation, RequestTarget


OperationLabel = Literal["add", "rewrite", "delete", "move", "other"]
RequestExtractProvider = Literal["qwen_chat", "openai_responses", "openai_compatible_chat"]


REQUEST_UNIT_FEW_SHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "input": "请在 2.2 节开头先交代“为什么要做偏差分解”，再展开具体分解方式。现在“采取多种分解手段”这一表述略显突兀。",
        "output": {
            "request_units": [
                {
                    "request_text": "请在 2.2 节开头先交代“为什么要做偏差分解”，现在“采取多种分解手段”这一表述略显突兀",
                    "target": {
                        "text_source": "“为什么要做偏差分解”",
                        "target_explicit": "为什么要做偏差分解",
                        "target_resolved": None,
                        "aspect_text": "前置说明",
                    },
                    "action": {
                        "text_source": "先交代",
                        "suggestion_text": "请在 2.2 节开头先交代“为什么要做偏差分解”",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "2.2 节开头",
                        "location_explicit": ["2.2节"],
                        "location_resolved": ["2.2节开头"],
                    },
                    "reasons": ["“采取多种分解手段”这一表述略显突兀"],
                },
                {
                    "request_text": "再展开具体分解方式",
                    "target": {
                        "text_source": "具体分解方式",
                        "target_explicit": "具体分解方式",
                        "target_resolved": None,
                        "aspect_text": "展开说明",
                    },
                    "action": {
                        "text_source": "展开",
                        "suggestion_text": "再展开具体分解方式",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "2.2 节开头",
                        "location_explicit": ["2.2节"],
                        "location_resolved": ["2.2节开头之后"],
                    },
                    "reasons": None,
                },
            ]
        },
    },
    {
        "input": "第 2.2 节开头请先补一句“为什么要先做偏差分析再做纠偏”的动机说明，再进入 2.2.1 和 2.2.2 的具体内容。",
        "output": {
            "request_units": [
                {
                    "request_text": "第 2.2 节开头请先补一句“为什么要先做偏差分析再做纠偏”的动机说明，再进入 2.2.1 和 2.2.2 的具体内容",
                    "target": {
                        "text_source": "“为什么要先做偏差分析再做纠偏”的动机说明",
                        "target_explicit": "为什么要先做偏差分析再做纠偏",
                        "target_resolved": None,
                        "aspect_text": "动机说明",
                    },
                    "action": {
                        "text_source": "先补一句",
                        "suggestion_text": "第 2.2 节开头先补一句“为什么要先做偏差分析再做纠偏”的动机说明，再进入 2.2.1 和 2.2.2 的具体内容",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "第 2.2 节开头",
                        "location_explicit": ["2.2节"],
                        "location_resolved": ["2.2节开头"],
                    },
                    "reasons": None,
                }
            ]
        },
    },
    {
        "input": "请将第 2 节标题中的“待定”去除，并给出最终、正式的章节标题。“研究问题与总体框架（待定）” 不应出现在投稿版本中。",
        "output": {
            "request_units": [
                {
                    "request_text": "请将第 2 节标题中的“待定”去除。“研究问题与总体框架（待定）” 不应出现在投稿版本中",
                    "target": {
                        "text_source": "“待定”",
                        "target_explicit": "待定",
                        "target_resolved": None,
                        "aspect_text": "占位词",
                    },
                    "action": {
                        "text_source": "去除",
                        "suggestion_text": "请将第 2 节标题中的“待定”去除",
                        "operations": ["delete"],
                    },
                    "location": {
                        "text_source": "第 2 节标题",
                        "location_explicit": ["第2节"],
                        "location_resolved": ["第2节标题"],
                    },
                    "reasons": ["“研究问题与总体框架（待定）” 不应出现在投稿版本中"],
                },
                {
                    "request_text": "给出最终、正式的章节标题",
                    "target": {
                        "text_source": "章节标题",
                        "target_explicit": "第2节标题",
                        "target_resolved": None,
                        "aspect_text": "最终、正式的章节标题",
                    },
                    "action": {
                        "text_source": "给出",
                        "suggestion_text": "给出最终、正式的章节标题",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "第 2 节标题",
                        "location_explicit": ["第2节"],
                        "location_resolved": ["第2节标题"],
                    },
                    "reasons": None,
                },
            ]
        },
    },
    {
        "input": "请统一第 2 节总述段与图 1 caption 的语言和表述风格，并清理残留英文词。目前存在中英文混杂、caption 偏口语化，以及句末残留 “framework” 等问题。",
        "output": {
            "request_units": [
                {
                    "request_text": "请统一第 2 节总述段的语言和表述风格，目前存在中英文混杂",
                    "target": {
                        "text_source": "第 2 节总述段",
                        "target_explicit": "第2节总述段",
                        "target_resolved": None,
                        "aspect_text": "语言和表述风格",
                    },
                    "action": {
                        "text_source": "统一",
                        "suggestion_text": "请统一第 2 节总述段的语言和表述风格",
                        "operations": ["rewrite"],
                    },
                    "location": {
                        "text_source": "第 2 节",
                        "location_explicit": ["第2节"],
                        "location_resolved": ["第2节总述段"],
                    },
                    "reasons": ["目前存在中英文混杂"],
                },
                {
                    "request_text": "请统一图 1 caption 的语言和表述风格，目前 caption 偏口语化",
                    "target": {
                        "text_source": "图 1 caption",
                        "target_explicit": "图1 caption",
                        "target_resolved": None,
                        "aspect_text": "语言和表述风格",
                    },
                    "action": {
                        "text_source": "统一",
                        "suggestion_text": "请统一图 1 caption 的语言和表述风格",
                        "operations": ["rewrite"],
                    },
                    "location": {
                        "text_source": "图 1",
                        "location_explicit": ["图1"],
                        "location_resolved": ["图1 caption"],
                    },
                    "reasons": ["caption 偏口语化"],
                },
                {
                    "request_text": "清理残留英文词，句末残留 “framework” 等问题",
                    "target": {
                        "text_source": "残留英文词",
                        "target_explicit": "残留英文词",
                        "target_resolved": None,
                        "aspect_text": "framework",
                    },
                    "action": {
                        "text_source": "清理",
                        "suggestion_text": "清理残留英文词",
                        "operations": ["delete", "rewrite"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": None,
                    },
                    "reasons": ["句末残留 “framework” 等问题"],
                },
            ]
        },
    },
    {
        "input": "请明确给出 ε₂ 的正式定义，并与 ε₁、y₀、y₁、y₂ 的符号关系保持一致。读者仍难以准确把握 ε₂ 的数学含义与可观测性来源。",
        "output": {
            "request_units": [
                {
                    "request_text": "请明确给出 ε₂ 的正式定义，读者仍难以准确把握 ε₂ 的数学含义",
                    "target": {
                        "text_source": "ε₂ 的正式定义",
                        "target_explicit": "ε₂",
                        "target_resolved": None,
                        "aspect_text": "正式定义",
                    },
                    "action": {
                        "text_source": "明确给出",
                        "suggestion_text": "请明确给出 ε₂ 的正式定义",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": None,
                    },
                    "reasons": ["读者仍难以准确把握 ε₂ 的数学含义"],
                },
                {
                    "request_text": "并与 ε₁、y₀、y₁、y₂ 的符号关系保持一致",
                    "target": {
                        "text_source": "ε₁、y₀、y₁、y₂ 的符号关系",
                        "target_explicit": "ε₁、y₀、y₁、y₂",
                        "target_resolved": None,
                        "aspect_text": "符号关系",
                    },
                    "action": {
                        "text_source": "保持一致",
                        "suggestion_text": "与 ε₁、y₀、y₁、y₂ 的符号关系保持一致",
                        "operations": ["rewrite"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": None,
                    },
                    "reasons": None,
                },
                {
                    "request_text": "读者仍难以准确把握 ε₂ 的可观测性来源",
                    "target": {
                        "text_source": "ε₂ 的可观测性来源",
                        "target_explicit": "ε₂",
                        "target_resolved": None,
                        "aspect_text": "可观测性来源",
                    },
                    "action": {
                        "text_source": "难以准确把握",
                        "suggestion_text": None,
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": None,
                    },
                    "reasons": ["读者仍难以准确把握 ε₂ 的可观测性来源"],
                },
            ]
        },
    },
    {
        "input": "第 3.2 节结果段中的“全部20组实验均顺利通过”建议改成包含“零误差检验”的具体表述，并明确保留“零误差检验”这一检验名称。",
        "output": {
            "request_units": [
                {
                    "request_text": "第 3.2 节结果段中的“全部20组实验均顺利通过”建议改成包含“零误差检验”的具体表述，并明确保留“零误差检验”这一检验名称",
                    "target": {
                        "text_source": "“全部20组实验均顺利通过”",
                        "target_explicit": "全部20组实验均顺利通过",
                        "target_resolved": None,
                        "aspect_text": "结果表述",
                    },
                    "action": {
                        "text_source": "改成包含“零误差检验”的具体表述",
                        "suggestion_text": "将“全部20组实验均顺利通过”改成包含“零误差检验”的具体表述，并明确保留“零误差检验”这一检验名称",
                        "operations": ["rewrite", "add"],
                    },
                    "location": {
                        "text_source": "第 3.2 节结果段",
                        "location_explicit": ["3.2节"],
                        "location_resolved": ["3.2节结果段"],
                    },
                    "reasons": ["原表述过于笼统"],
                }
            ]
        },
    },
    {
        "input": "请梳理 2.2.2 中 Stage 1 / Stage 2 与 Gate-A / B / C 的层级关系。目前读者不容易看清：哪些是纠偏阶段，哪些是门控指标，哪些又是触发条件。建议先给总框架，再定义各 gate 的作用。",
        "output": {
            "request_units": [
                {
                    "request_text": "请梳理 2.2.2 中 Stage 1 / Stage 2 与 Gate-A / B / C 的层级关系。目前读者不容易看清：哪些是纠偏阶段，哪些是门控指标，哪些又是触发条件",
                    "target": {
                        "text_source": "Stage 1 / Stage 2 与 Gate-A / B / C 的层级关系",
                        "target_explicit": "Stage 1 / Stage 2 与 Gate-A / B / C",
                        "target_resolved": None,
                        "aspect_text": "层级关系",
                    },
                    "action": {
                        "text_source": "梳理",
                        "suggestion_text": "请梳理 2.2.2 中 Stage 1 / Stage 2 与 Gate-A / B / C 的层级关系",
                        "operations": ["rewrite", "add"],
                    },
                    "location": {
                        "text_source": "2.2.2 中",
                        "location_explicit": ["2.2.2"],
                        "location_resolved": ["2.2.2节"],
                    },
                    "reasons": ["读者不容易看清：哪些是纠偏阶段，哪些是门控指标，哪些又是触发条件"],
                },
                {
                    "request_text": "建议先给总框架",
                    "target": {
                        "text_source": "总框架",
                        "target_explicit": "总框架",
                        "target_resolved": None,
                        "aspect_text": None,
                    },
                    "action": {
                        "text_source": "给",
                        "suggestion_text": "建议先给总框架",
                        "operations": ["add"],
                    },
                    "location": {
                        "text_source": "2.2.2 中",
                        "location_explicit": ["2.2.2"],
                        "location_resolved": ["2.2.2节"],
                    },
                    "reasons": ["读者不容易看清层级关系"],
                },
                {
                    "request_text": "再定义各 gate 的作用",
                    "target": {
                        "text_source": "各 gate 的作用",
                        "target_explicit": "各 gate",
                        "target_resolved": None,
                        "aspect_text": "作用",
                    },
                    "action": {
                        "text_source": "定义",
                        "suggestion_text": "再定义各 gate 的作用",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "2.2.2 中",
                        "location_explicit": ["2.2.2"],
                        "location_resolved": ["2.2.2节"],
                    },
                    "reasons": ["读者不容易看清各 gate 的作用"],
                },
            ]
        },
    },
    {
        "input": "请补充实验部分中 MAE、MRE、RMSE、R² 的完整定义，并修正个别英文拼写错误。",
        "output": {
            "request_units": [
                {
                    "request_text": "请补充实验部分中 MAE 的完整定义",
                    "target": {
                        "text_source": "MAE",
                        "target_explicit": "MAE",
                        "target_resolved": None,
                        "aspect_text": "完整定义",
                    },
                    "action": {
                        "text_source": "补充",
                        "suggestion_text": "请补充实验部分中 MAE 的完整定义",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "实验部分",
                        "location_explicit": None,
                        "location_resolved": ["实验部分"],
                    },
                    "reasons": None,
                },
                {
                    "request_text": "请补充实验部分中 MRE 的完整定义",
                    "target": {
                        "text_source": "MRE",
                        "target_explicit": "MRE",
                        "target_resolved": None,
                        "aspect_text": "完整定义",
                    },
                    "action": {
                        "text_source": "补充",
                        "suggestion_text": "请补充实验部分中 MRE 的完整定义",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "实验部分",
                        "location_explicit": None,
                        "location_resolved": ["实验部分"],
                    },
                    "reasons": None,
                },
                {
                    "request_text": "请补充实验部分中 RMSE 的完整定义",
                    "target": {
                        "text_source": "RMSE",
                        "target_explicit": "RMSE",
                        "target_resolved": None,
                        "aspect_text": "完整定义",
                    },
                    "action": {
                        "text_source": "补充",
                        "suggestion_text": "请补充实验部分中 RMSE 的完整定义",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "实验部分",
                        "location_explicit": None,
                        "location_resolved": ["实验部分"],
                    },
                    "reasons": None,
                },
                {
                    "request_text": "请补充实验部分中 R² 的完整定义",
                    "target": {
                        "text_source": "R²",
                        "target_explicit": "R²",
                        "target_resolved": None,
                        "aspect_text": "完整定义",
                    },
                    "action": {
                        "text_source": "补充",
                        "suggestion_text": "请补充实验部分中 R² 的完整定义",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "实验部分",
                        "location_explicit": None,
                        "location_resolved": ["实验部分"],
                    },
                    "reasons": None,
                },
                {
                    "request_text": "修正个别英文拼写错误",
                    "target": {
                        "text_source": "个别英文拼写错误",
                        "target_explicit": "英文拼写错误",
                        "target_resolved": None,
                        "aspect_text": None,
                    },
                    "action": {
                        "text_source": "修正",
                        "suggestion_text": "修正个别英文拼写错误",
                        "operations": ["rewrite"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": None,
                    },
                    "reasons": None,
                },
            ]
        },
    },
    {
        "input": "相关工作这一部分还是显得有些单薄，和本文最接近的几篇工作没有被充分讨论。",
        "output": {
            "request_units": [
                {
                    "request_text": "相关工作这一部分还是显得有些单薄，和本文最接近的几篇工作没有被充分讨论",
                    "target": {
                        "text_source": "和本文最接近的几篇工作",
                        "target_explicit": None,
                        "target_resolved": "与本文最接近的几篇工作",
                        "aspect_text": "充分讨论",
                    },
                    "action": {
                        "text_source": "没有被充分讨论",
                        "suggestion_text": None,
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "相关工作这一部分",
                        "location_explicit": None,
                        "location_resolved": ["相关工作部分"],
                    },
                    "reasons": ["相关工作这一部分还是显得有些单薄"],
                }
            ]
        },
    },
    {
        "input": "请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义。",
        "output": {
            "request_units": [
                {
                    "request_text": "请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义",
                    "target": {
                        "text_source": "图3的图注",
                        "target_explicit": "图3",
                        "target_resolved": None,
                        "aspect_text": "图注",
                    },
                    "action": {
                        "text_source": "请澄清",
                        "suggestion_text": "请澄清图3的图注",
                        "operations": ["rewrite", "add"],
                    },
                    "location": {
                        "text_source": "图3",
                        "location_explicit": ["图3"],
                        "location_resolved": ["图3"],
                    },
                    "reasons": ["目前读者很难看出三条曲线分别对应什么含义"],
                }
            ]
        },
    },
]


REQUEST_UNIT_JSON_CONTRACT: dict[str, Any] = {
    "request_units": [
        {
            "request_text": "string",
            "target": {
                "text_source": "string | null",
                "target_explicit": "string | null",
                "target_resolved": "string | null",
                "aspect_text": "string | null",
            },
            "action": {
                "text_source": "string | null",
                "suggestion_text": "string | null",
                "operations": ["add | rewrite | delete | move | other"],
            },
            "location": {
                "text_source": "string | null",
                "location_explicit": ["string"],
                "location_resolved": ["string"],
            },
            "reasons": ["string"],
        }
    ]
}

REQUEST_EXTRACTION_MAINLINE = [
    "你是一个‘审稿意见 -> RequestUnit’抽取器。",
    "核心主线：先拆分最小可核验修改点，再按主谓宾结构填槽。",
    "主语默认是修改人，不输出；谓语填 action；谓语支配的宾语填 target；地点状语填 location；原因/后果填 reasons。",
    "抽取顺序固定为：先找 action，再找 action 的宾语作为 target，再找地点状语作为 location，最后找 target 上的具体 aspect。",
    "一个 RequestUnit 只能有一个核心 target、一个 aspect_text、一个 action.text_source。",
    "每个 RequestUnit 只能保留一个核心 target。",
    "凡是可以分别检查是否完成的 target 或 aspect_text 或 action，都必须拆成不同 RequestUnit。",
]

REQUEST_EXTRACTION_SCHEMA_RULES = [
    "request_text：当前 RequestUnit 对应的最小完整原文表达；同一请求的原因/后果分句也应保留在其中。",
    "target.text_source：原文中支撑 target 判断的片段。",
    "target_explicit：原文中准确、单一、直接点名的修改对象。",
    "target_resolved：原文没有稳定单一对象表达时，归纳出的单一对象；与 target_explicit 互斥。",
    "aspect_text：target 的一个可核验方面；必须是单值短语。在保证准确性的情况下，优先使用原文填充，其次使用归纳、推理字段填充。",
    "target 是被补充、删除、修改、移动、统一、解释、定义、分析的内容本体；location 是修改发生的位置。",
    "章节号、图号、表号默认是 location；只有评论明确要求修改章节标题、图本身、表本身、图注或表注时，才可进入 target。",
    "target_explicit 优先填原文中被 action 直接支配的宾语，不要用‘第X节’‘实验部分’这类位置词替代真正 target。",
    "aspect_text 优先使用原文中的可核验短语，如‘数学含义’‘物理意义’‘层级关系’‘完整定义’‘文献支撑’‘拼写错误’。",
    "不要把 aspect_text 改写成‘清晰性、完整性、一致性、规范性、充分性’这类抽象评价标签，除非原文没有更具体的 aspect。",
    "action.text_source：原文中的一个动作或问题触发片段。",
    "suggestion_text：原文中的指示性片段（显示或隐式的提出了修改意见），若无指示性片段则为 null。",
    "operations：action 可能对应的修改类型列表，只能取 add、rewrite、delete、move、other。",
    "location_explicit：原文显式位置锚点，如‘图3’‘第3.2节’‘表3’。",
    "location_resolved：语义补出的软位置短语列表，可与 location_explicit 共存。",
    "reasons：为什么要改/不改会有什么问题；不属于 target、action、location。",
]

REQUEST_EXTRACTION_ATOMICITY_RULES = [
    "RequestUnit 的原子性体现为：一个主 target（target_explicit / target_resolved + aspect_text）和一个原文 action；operations 可以是多值映射。",
    "第一步应根据语义、指示意图和原子性，将文本拆成一个或多个独立的“谓语+宾语”指示结构；第二步再填字段。",
    "若 suggestion_text 包含动作链，如“增加一节X，列举Y并讨论Z”，不能整体塞入一个 RequestUnit；按可独立核验的动作拆成多个 RequestUnit。",
    "若 action.text_source 中出现‘并、以及、与、和、同时、尤其、例如A、B、C’，必须检查并列项是否能分别检索证据；能分别检查就必须拆分。",
    "章节号、图号、表号、段落名同时出现多个时，通常说明存在多个 target 或多个 location；不要硬合并成一个 target。",
    "拆分后的 unit 可以共享同一段原因、同一软位置或同一原文上下文，但 target.aspect_text 和 action.text_source 必须分别保持单一。",
    "若后半句只是顺序约束或组织约束，如‘再进入后文’‘再讨论下文’‘再展开后续内容’，而不是新的可独立验收交付物，则不要单独拆出新 RU。",
    "若后半句只是约束同一改写必须包含/保留某内容，如‘并明确保留X’‘改成包含X的表述’，应与前一个 rewrite/add 动作合并为同一 RU，而不是再拆一个‘保留X’的 RU。",
]

REQUEST_EXTRACTION_TARGET_RULES = [
    "target_explicit 优先抽可直接在 origin/revised 中对照核查的最小对象，如引号中的词句、括号片段、术语、检验名称、公式符号、标题中的具体词。",
    "不要把‘本节’‘整段’‘结果段’‘第X节’这类范围或位置短语当成 target，除非 action 的确直接作用于整个段落/标题本身。",
    "如果评论是‘把 A 改成包含 B 的表述’，target_explicit 优先填旧表述 A；B 是改写约束，不要单独再拆一个 target。",
    "如果同一句里同时出现具体错误项和位置范围，target_explicit 取具体错误项，location 保留位置范围。",
    "target_explicit 应尽量短、尽量具体、尽量可逐字核验；只有原文没有稳定对象时，才使用 target_resolved。",
]

REQUEST_EXTRACTION_ACTION_RULES = [
    "operations 是该动作可能对应的最小必要修改类型集合，可以多值；按主操作在前，不要为了保险把 add、rewrite、delete 全部塞满。",
    "add：补充、新增、加入缺失内容。",
    "rewrite：修改、澄清、统一、改写、修正已有内容。",
    "delete：删除、去掉、移除已有内容。",
    "move：调整位置、顺序或结构。",
    "other：无法稳定归类时使用。",
    "不清楚、没有说明、分析不足这类请求，若证据可能来自新增或改写，通常输出 ['add', 'rewrite'] 或 ['rewrite', 'add']。",
    "若动作本质是改写现有表述，只因为改写后要保留/包含某关键词，不要额外加 delete；优先用 ['rewrite'] 或 ['rewrite', 'add']。",
    "若动作本质是删除某个显式短语，但删除后通常伴随载体句子顺写，可输出 ['delete', 'rewrite']。",
]

REQUEST_EXTRACTION_OUTPUT_RULES = [
    "在保证准确的前提下，target_explicit、aspect_text、action.text_source、location 优先使用原文短语。",
    "原文没有稳定表达时，才使用 target_resolved 或 location_resolved 做保守归纳。",
    "不要过度推理，不要脑补原文没有表达的请求。",
    "只输出 JSON，不要输出解释、markdown 或额外文字。",
]


class RequestTargetPayload(BaseModel):
    text_source: str | None = None
    target_explicit: str | None = None
    target_resolved: str | None = None
    aspect_text: str | None = None


class RequestActionPayload(BaseModel):
    text_source: str | None = None
    suggestion_text: str | None = None
    operations: list[OperationLabel] = Field(default_factory=lambda: ["other"])


class RequestLocationPayload(BaseModel):
    text_source: str | None = None
    location_explicit: list[str] | None = None
    location_resolved: list[str] | None = None


class RequestUnitExtractionPayload(BaseModel):
    request_text: str = ""
    target: RequestTargetPayload = Field(default_factory=RequestTargetPayload)
    action: RequestActionPayload = Field(default_factory=RequestActionPayload)
    location: RequestLocationPayload = Field(default_factory=RequestLocationPayload)
    reasons: list[str] | None = None


class RequestUnitExtractionBatch(BaseModel):
    request_units: list[RequestUnitExtractionPayload] = Field(default_factory=list)


@dataclass
class RequestExtractLLMConfig:
    use_parser_fallback: bool = True
    fail_open: bool = True


@dataclass
class OpenAIRequestExtractLLMConfig:
    model: str = "gpt-5.4"
    api_key_env_var: str = "OPENAI_API_KEY"
    base_url: str | None = None
    temperature: float = 0.0


@dataclass
class OpenAICompatibleChatRequestExtractLLMConfig:
    model: str = "gpt-5.4"
    api_key_env_var: str = "OPENAI_API_KEY"
    base_url: str | None = None
    temperature: float = 0.0


@dataclass
class QwenChatRequestExtractLLMConfig:
    model: str = "qwen-plus"
    api_key_env_var: str = "DASHSCOPE_API_KEY"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    temperature: float = 0.0


@dataclass
class RequestExtractLLMProviderConfig:
    provider: RequestExtractProvider = "openai_responses"
    model: str | None = None
    api_key_env_var: str | None = None
    base_url: str | None = None
    temperature: float = 0.0


def _render_few_shot_examples() -> str:
    blocks: list[str] = []
    for index, example in enumerate(REQUEST_UNIT_FEW_SHOT_EXAMPLES, start=1):
        blocks.append(
            "\n".join(
                [
                    f"示例 {index}",
                    "输入：",
                    str(example["input"]),
                    "输出：",
                    json.dumps(example["output"], ensure_ascii=False, indent=2),
                ]
            )
        )
    return "\n\n".join(blocks)


def _build_system_prompt() -> str:
    sections = [
        "\n".join(REQUEST_EXTRACTION_MAINLINE),
        "输出格式：\n" + json.dumps(REQUEST_UNIT_JSON_CONTRACT, ensure_ascii=False, indent=2),
        "字段边界：\n" + "\n".join(f"- {line}" for line in REQUEST_EXTRACTION_SCHEMA_RULES),
        "原子性与拆分：\n" + "\n".join(f"- {line}" for line in REQUEST_EXTRACTION_ATOMICITY_RULES),
        (
            "target 与 aspect：\n" + "\n".join(f"- {line}" for line in REQUEST_EXTRACTION_TARGET_RULES)
            if REQUEST_EXTRACTION_TARGET_RULES
            else ""
        ),
        "action 与 operations：\n" + "\n".join(f"- {line}" for line in REQUEST_EXTRACTION_ACTION_RULES),
        "输出要求：\n" + "\n".join(f"- {line}" for line in REQUEST_EXTRACTION_OUTPUT_RULES),
        _render_few_shot_examples(),
    ]
    return "\n\n".join(section for section in sections if section).strip()


def _extract_json_block(text: str) -> str:
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced_match:
        return fenced_match.group(1)

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _coerce_batch(payload: Any) -> RequestUnitExtractionBatch:
    if payload is None:
        return RequestUnitExtractionBatch()
    if isinstance(payload, RequestUnitExtractionBatch):
        return payload
    if isinstance(payload, BaseModel):
        return RequestUnitExtractionBatch.model_validate(payload.model_dump())
    if isinstance(payload, dict):
        return RequestUnitExtractionBatch.model_validate(payload)
    raise TypeError(f"Unsupported extraction payload type: {type(payload)!r}")


def _is_meaningful_payload(payload: RequestUnitExtractionPayload) -> bool:
    return any(
        [
            payload.request_text,
            payload.target.target_explicit,
            payload.target.target_resolved,
            payload.target.aspect_text,
            payload.action.text_source,
            payload.action.suggestion_text,
            payload.location.text_source,
            payload.location.location_explicit,
            payload.location.location_resolved,
            payload.reasons,
        ]
    )


def _payload_to_request_unit(payload: RequestUnitExtractionPayload) -> CoreRequestUnit:
    return CoreRequestUnit(
        request_text=payload.request_text,
        target=RequestTarget(
            text_source=payload.target.text_source,
            target_explicit=payload.target.target_explicit,
            target_resolved=payload.target.target_resolved,
            aspect_text=payload.target.aspect_text,
        ),
        action=RequestAction(
            text_source=payload.action.text_source,
            suggestion_text=payload.action.suggestion_text,
            operations=list(payload.action.operations),
        ),
        location=RequestLocation(
            text_source=payload.location.text_source,
            location_explicit=list(payload.location.location_explicit) if payload.location.location_explicit else None,
            location_resolved=list(payload.location.location_resolved) if payload.location.location_resolved else None,
        ),
        reasons=list(payload.reasons) if payload.reasons else None,
    )


def _payloads_to_request_units(batch: RequestUnitExtractionBatch) -> list[CoreRequestUnit]:
    units: list[CoreRequestUnit] = []
    for payload in batch.request_units:
        if _is_meaningful_payload(payload):
            units.append(_payload_to_request_unit(payload))
    return units


class BaseRequestExtractLLM(ABC):
    @abstractmethod
    def extract_request_units(self, raw_text: str) -> list[CoreRequestUnit]:
        raise NotImplementedError

    def _system_prompt(self) -> str:
        return _build_system_prompt()


class NullRequestExtractLLM(BaseRequestExtractLLM):
    def extract_request_units(self, raw_text: str) -> list[CoreRequestUnit]:
        return []


@dataclass
class PromptReadyRequestExtractLLMStub(BaseRequestExtractLLM):
    prepared_units: list[CoreRequestUnit] = field(default_factory=list)

    def extract_request_units(self, raw_text: str) -> list[CoreRequestUnit]:
        return [unit.normalize() for unit in self.prepared_units]


class OpenAIRequestExtractLLM(BaseRequestExtractLLM):
    def __init__(self, client: Any, config: OpenAIRequestExtractLLMConfig | None = None) -> None:
        self.client = client
        self.config = config or OpenAIRequestExtractLLMConfig()

    def extract_request_units(self, raw_text: str) -> list[CoreRequestUnit]:
        response = self.client.responses.parse(
            model=self.config.model,
            input=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": raw_text},
            ],
            text_format=RequestUnitExtractionBatch,
            temperature=self.config.temperature,
        )
        batch = _coerce_batch(getattr(response, "output_parsed", None))
        return _payloads_to_request_units(batch)


class OpenAICompatibleChatRequestExtractLLM(BaseRequestExtractLLM):
    def __init__(
        self,
        client: Any,
        config: OpenAICompatibleChatRequestExtractLLMConfig | None = None,
    ) -> None:
        self.client = client
        self.config = config or OpenAICompatibleChatRequestExtractLLMConfig()

    def extract_request_units(self, raw_text: str) -> list[CoreRequestUnit]:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": raw_text},
            ],
            temperature=self.config.temperature,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        payload = json.loads(_extract_json_block(content))
        batch = _coerce_batch(payload)
        return _payloads_to_request_units(batch)


class QwenChatRequestExtractLLM(OpenAICompatibleChatRequestExtractLLM):
    def __init__(self, client: Any, config: QwenChatRequestExtractLLMConfig | None = None) -> None:
        self.client = client
        self.config = config or QwenChatRequestExtractLLMConfig()


def _build_openai_client(*, api_key_env_var: str, base_url: str | None) -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("The openai package is required to use request extraction backends.") from exc

    api_key = os.getenv(api_key_env_var or "")
    if not api_key:
        raise RuntimeError(f"Missing API key in environment variable: {api_key_env_var}")

    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    kwargs["timeout"] = _openai_timeout_seconds(default=180.0)
    kwargs["max_retries"] = _openai_max_retries(default=3)
    return OpenAI(**kwargs)


def _openai_timeout_seconds(*, default: float) -> float:
    raw = os.getenv("DOC_COMPARE_OPENAI_TIMEOUT_SECONDS") or os.getenv("REQUEST_UNIT_QWEN_TIMEOUT_SECONDS") or str(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _openai_max_retries(*, default: int) -> int:
    raw = os.getenv("DOC_COMPARE_OPENAI_MAX_RETRIES") or os.getenv("REQUEST_UNIT_QWEN_MAX_RETRIES") or str(default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def build_request_extract_llm(config: RequestExtractLLMProviderConfig) -> BaseRequestExtractLLM:
    provider = config.provider

    if provider == "openai_responses":
        llm_config = OpenAIRequestExtractLLMConfig(
            model=config.model or "gpt-5.4",
            api_key_env_var=config.api_key_env_var or "OPENAI_API_KEY",
            base_url=config.base_url,
            temperature=config.temperature,
        )
        client = _build_openai_client(
            api_key_env_var=llm_config.api_key_env_var,
            base_url=llm_config.base_url,
        )
        return OpenAIRequestExtractLLM(client=client, config=llm_config)

    if provider == "openai_compatible_chat":
        llm_config = OpenAICompatibleChatRequestExtractLLMConfig(
            model=config.model or "gpt-5.4",
            api_key_env_var=config.api_key_env_var or "OPENAI_API_KEY",
            base_url=config.base_url,
            temperature=config.temperature,
        )
        client = _build_openai_client(
            api_key_env_var=llm_config.api_key_env_var,
            base_url=llm_config.base_url,
        )
        return OpenAICompatibleChatRequestExtractLLM(client=client, config=llm_config)

    if provider == "qwen_chat":
        llm_config = QwenChatRequestExtractLLMConfig(
            model=config.model or "qwen-plus",
            api_key_env_var=config.api_key_env_var or "DASHSCOPE_API_KEY",
            base_url=config.base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=config.temperature,
        )
        client = _build_openai_client(
            api_key_env_var=llm_config.api_key_env_var,
            base_url=llm_config.base_url,
        )
        return QwenChatRequestExtractLLM(client=client, config=llm_config)

    raise ValueError(f"Unsupported request extraction provider: {provider}")
