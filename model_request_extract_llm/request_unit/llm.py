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
    {
        "input": "第3.2节中对变量x的定义不够明确，建议补充其数学含义和物理意义。",
        "output": {
            "request_units": [
                {
                    "request_text": "第3.2节中对变量x的定义不够明确，建议补充其数学含义和物理意义",
                    "target": {
                        "text_source": "对变量x的定义",
                        "target_explicit": "变量x",
                        "target_resolved": None,
                        "aspect_text": "数学含义",
                    },
                    "action": {
                        "text_source": "建议补充",
                        "suggestion_text": "建议补充其数学含义",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "第3.2节",
                        "location_explicit": ["第3.2节"],
                        "location_resolved": ["第3.2节"],
                    },
                    "reasons": ["变量x的定义不够明确"],
                },
                {
                    "request_text": "第3.2节中对变量x的定义不够明确，建议补充其数学含义和物理意义",
                    "target": {
                        "text_source": "对变量x的定义",
                        "target_explicit": "变量x",
                        "target_resolved": None,
                        "aspect_text": "物理意义",
                    },
                    "action": {
                        "text_source": "建议补充",
                        "suggestion_text": "建议补充其物理意义",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "第3.2节",
                        "location_explicit": ["第3.2节"],
                        "location_resolved": ["第3.2节"],
                    },
                    "reasons": ["变量x的定义不够明确"],
                }
            ]
        },
    },
    {
        "input": "当前只报告了整体F1，但意见提取任务常需区分“意见目标-意见词对”的边界准确率与情感极性准确率。建议增加子任务指标（如目标边界F1、极性分类准确率），并分析错误类型。",
        "output": {
            "request_units": [
                {
                    "request_text": "当前只报告了整体F1，但意见提取任务常需区分“意见目标-意见词对”的边界准确率与情感极性准确率。建议增加子任务指标（如目标边界F1、极性分类准确率），并分析错误类型",
                    "target": {
                        "text_source": "子任务指标（如目标边界F1、极性分类准确率）",
                        "target_explicit": "子任务指标",
                        "target_resolved": None,
                        "aspect_text": "目标边界F1",
                    },
                    "action": {
                        "text_source": "建议增加子任务指标（如目标边界F1、极性分类准确率）",
                        "suggestion_text": "建议增加子任务指标（如目标边界F1、极性分类准确率）",
                        "operations": ["add"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": ["评估部分"],
                    },
                    "reasons": ["当前只报告了整体F1", "缺少细粒度分析"],
                },
                {
                    "request_text": "当前只报告了整体F1，但意见提取任务常需区分“意见目标-意见词对”的边界准确率与情感极性准确率。建议增加子任务指标（如目标边界F1、极性分类准确率），并分析错误类型",
                    "target": {
                        "text_source": "子任务指标（如目标边界F1、极性分类准确率）",
                        "target_explicit": "子任务指标",
                        "target_resolved": None,
                        "aspect_text": "极性分类准确率",
                    },
                    "action": {
                        "text_source": "建议增加子任务指标（如目标边界F1、极性分类准确率）",
                        "suggestion_text": "建议增加子任务指标（如目标边界F1、极性分类准确率）",
                        "operations": ["add"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": ["评估部分"],
                    },
                    "reasons": ["当前只报告了整体F1", "缺少细粒度分析"],
                },
                {
                    "request_text": "当前只报告了整体F1，但意见提取任务常需区分“意见目标-意见词对”的边界准确率与情感极性准确率。建议增加子任务指标（如目标边界F1、极性分类准确率），并分析错误类型",
                    "target": {
                        "text_source": "错误类型",
                        "target_explicit": "错误类型",
                        "target_resolved": None,
                        "aspect_text": "错误类型",
                    },
                    "action": {
                        "text_source": "分析错误类型",
                        "suggestion_text": "分析错误类型",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": ["评估部分"],
                    },
                    "reasons": ["当前只报告了整体F1", "缺少细粒度分析"],
                },
            ]
        },
    },
    {
        "input": "图3（意见词分布图）坐标轴未标注单位。横轴写“频次”，但实际是归一化比例；纵轴未注明是词例（token）还是词型（type）。建议重新绘制并添加明确的轴标签和图注。",
        "output": {
            "request_units": [
                {
                    "request_text": "图3（意见词分布图）坐标轴未标注单位。横轴写“频次”，但实际是归一化比例；建议重新绘制并添加明确的轴标签和图注",
                    "target": {
                        "text_source": "横轴",
                        "target_explicit": "图3",
                        "target_resolved": None,
                        "aspect_text": "横轴",
                    },
                    "action": {
                        "text_source": "建议重新绘制",
                        "suggestion_text": "建议重新绘制",
                        "operations": ["rewrite"],
                    },
                    "location": {
                        "text_source": "图3",
                        "location_explicit": ["图3"],
                        "location_resolved": ["图3"],
                    },
                    "reasons": ["横轴写“频次”，但实际是归一化比例"],
                },
                {
                    "request_text": "图3（意见词分布图）坐标轴未标注单位。纵轴未注明是词例（token）还是词型（type）。建议重新绘制并添加明确的轴标签和图注",
                    "target": {
                        "text_source": "纵轴",
                        "target_explicit": "图3",
                        "target_resolved": None,
                        "aspect_text": "纵轴",
                    },
                    "action": {
                        "text_source": "添加明确的轴标签",
                        "suggestion_text": "添加明确的轴标签",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "图3",
                        "location_explicit": ["图3"],
                        "location_resolved": ["图3"],
                    },
                    "reasons": ["纵轴未注明是词例（token）还是词型（type）"],
                },
            ]
        },
    },
    {
        "input": "只报告了性能数字，没有分析典型错误：模型在嵌套意见目标（如“屏幕色彩不错但电池很差”）上是否失效？建议增加一节“错误分析”，列举2-3个案例并讨论原因。",
        "output": {
            "request_units": [
                {
                    "request_text": "只报告了性能数字，没有分析典型错误：模型在嵌套意见目标（如“屏幕色彩不错但电池很差”）上是否失效？建议增加一节“错误分析”",
                    "target": {
                        "text_source": "一节“错误分析”",
                        "target_explicit": "错误分析",
                        "target_resolved": None,
                        "aspect_text": "章节增设",
                    },
                    "action": {
                        "text_source": "建议增加一节“错误分析”",
                        "suggestion_text": "建议增加一节“错误分析”",
                        "operations": ["add"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": ["结果分析部分"],
                    },
                    "reasons": [
                        "只报告了性能数字，没有分析典型错误",
                        "模型在嵌套意见目标（如“屏幕色彩不错但电池很差”）上是否失效未知",
                    ],
                },
                {
                    "request_text": "只报告了性能数字，没有分析典型错误：模型在嵌套意见目标（如“屏幕色彩不错但电池很差”）上是否失效？建议增加一节“错误分析”，列举2-3个案例",
                    "target": {
                        "text_source": "2-3个案例",
                        "target_explicit": None,
                        "target_resolved": "典型错误案例",
                        "aspect_text": "案例列举",
                    },
                    "action": {
                        "text_source": "列举2-3个案例",
                        "suggestion_text": "列举2-3个案例",
                        "operations": ["add"],
                    },
                    "location": {
                        "text_source": "一节“错误分析”",
                        "location_explicit": None,
                        "location_resolved": ["错误分析小节"],
                    },
                    "reasons": [
                        "只报告了性能数字，没有分析典型错误",
                        "模型在嵌套意见目标（如“屏幕色彩不错但电池很差”）上是否失效未知",
                    ],
                },
                {
                    "request_text": "只报告了性能数字，没有分析典型错误：模型在嵌套意见目标（如“屏幕色彩不错但电池很差”）上是否失效？建议增加一节“错误分析”，讨论原因",
                    "target": {
                        "text_source": "原因",
                        "target_explicit": None,
                        "target_resolved": "典型错误原因",
                        "aspect_text": "原因讨论",
                    },
                    "action": {
                        "text_source": "讨论原因",
                        "suggestion_text": "讨论原因",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": "一节“错误分析”",
                        "location_explicit": None,
                        "location_resolved": ["错误分析小节"],
                    },
                    "reasons": [
                        "只报告了性能数字，没有分析典型错误",
                        "模型在嵌套意见目标（如“屏幕色彩不错但电池很差”）上是否失效未知",
                    ],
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
                        "target_resolved": "与本文最接近的相关工作",
                        "aspect_text": "讨论充分性",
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
                },
            ]
        },
    },
    {
        "input": "这里对x和y的区别仍然不够清楚，尤其是在方法假设那一段，读者不容易理解二者各自适用的前提。",
        "output": {
            "request_units": [
                {
                    "request_text": "这里对x和y的区别仍然不够清楚，尤其是在方法假设那一段，读者不容易理解二者各自适用的前提",
                    "target": {
                        "text_source": "对x和y的区别",
                        "target_explicit": None,
                        "target_resolved": "x和y的区别",
                        "aspect_text": "区别",
                    },
                    "action": {
                        "text_source": "仍然不够清楚",
                        "suggestion_text": None,
                        "operations": ["rewrite", "add"],
                    },
                    "location": {
                        "text_source": "在方法假设那一段",
                        "location_explicit": None,
                        "location_resolved": ["方法假设相关段落"],
                    },
                    "reasons": ["读者不容易理解二者各自适用的前提"],
                }
            ]
        },
    },
    {
        "input": "建议将局限性讨论移到结论之前，并单独成段。",
        "output": {
            "request_units": [
                {
                    "request_text": "将局限性讨论移到结论之前",
                    "target": {
                        "text_source": "局限性讨论",
                        "target_explicit": "局限性讨论",
                        "target_resolved": None,
                        "aspect_text": "位置安排",
                    },
                    "action": {
                        "text_source": "移到结论之前",
                        "suggestion_text": "建议将局限性讨论移到结论之前",
                        "operations": ["move"],
                    },
                    "location": {
                        "text_source": "结论之前",
                        "location_explicit": None,
                        "location_resolved": ["结论之前"],
                    },
                    "reasons": None,
                },
                {
                    "request_text": "将局限性讨论单独成段",
                    "target": {
                        "text_source": "局限性讨论",
                        "target_explicit": "局限性讨论",
                        "target_resolved": None,
                        "aspect_text": "段落组织",
                    },
                    "action": {
                        "text_source": "单独成段",
                        "suggestion_text": "建议将局限性讨论单独成段",
                        "operations": ["rewrite"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": None,
                    },
                    "reasons": None,
                }
            ]
        },
    },
    {
        "input": "请补充x的定义，并把图3移到实验部分后面。",
        "output": {
            "request_units": [
                {
                    "request_text": "请补充x的定义",
                    "target": {
                        "text_source": "x的定义",
                        "target_explicit": "x",
                        "target_resolved": None,
                        "aspect_text": "定义",
                    },
                    "action": {
                        "text_source": "补充",
                        "suggestion_text": "请补充x的定义",
                        "operations": ["add", "rewrite"],
                    },
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": None,
                    },
                    "reasons": ["x的定义缺失"],
                },
                {
                    "request_text": "把图3移到实验部分后面",
                    "target": {
                        "text_source": "图3",
                        "target_explicit": "图3",
                        "target_resolved": None,
                        "aspect_text": "位置安排",
                    },
                    "action": {
                        "text_source": "移到",
                        "suggestion_text": "把图3移到实验部分后面",
                        "operations": ["move"],
                    },
                    "location": {
                        "text_source": "实验部分后面",
                        "location_explicit": None,
                        "location_resolved": ["实验部分后面"],
                    },
                    "reasons": None,
                },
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
    "主语默认是修改人，不输出；谓语填 action；宾语填 target；地点状语填 location；原因/后果填 reasons。",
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
    "拆分后的 unit 可以共享同一段原因、同一软位置或同一原文上下文，但 target.aspect_text 和 action.text_source 必须分别保持单一。",
]

REQUEST_EXTRACTION_TARGET_RULES = [
   
]

REQUEST_EXTRACTION_ACTION_RULES = [
    "operations 是该动作可能对应的修改类型集合，可以多值；不要为了唯一答案强行单选。",
    "add：补充、新增、加入缺失内容。",
    "rewrite：修改、澄清、统一、改写、修正已有内容。",
    "delete：删除、去掉、移除已有内容。",
    "move：调整位置、顺序或结构。",
    "other：无法稳定归类时使用。",
    "不清楚、没有说明、分析不足这类请求，若证据可能来自新增或改写，通常输出 ['add', 'rewrite'] 或 ['rewrite', 'add']。",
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
    return OpenAI(**kwargs)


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
