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
                        "aspect_text": "数学含义和物理意义",
                    },
                    "action": {
                        "text_source": "建议补充",
                        "suggestion_text": "建议补充其数学含义和物理意义",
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
                        "target_explicit": "x和y",
                        "target_resolved": None,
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

REQUEST_EXTRACTION_TASK_LINES = [
    "你是一个‘审稿意见 -> RequestUnit’抽取器。",
    "给定一条或一段审稿意见，抽取一个或多个 RequestUnit。",
    "每个 RequestUnit 必须表示一个最小可独立核验的修改意图。",
    "如果一条评论中包含多个独立动作、多个独立目标、或多个可分别核验的要求，必须拆成多个 RequestUnit；即使目标相同，只要动作可以分别核验，也必须拆分。",
    "可以把一个完整的 RequestUnit 理解为：主语默认省略为‘修改人’，谓语由 action 填充，宾语由 target 填充，地点状语由 location 补充，解释说明语句由 reasons 填充。",
]

REQUEST_EXTRACTION_HARD_RULES = [
    "request_text 必填，必须是与当前 RequestUnit 对应的最小完整原文表达。",
    "如果同一句中的原因、后果或解释分句仍然服务于同一个 RequestUnit，则这些内容应保留在 request_text 中，不要为了精简而删掉。",
    "完整 target = (target_explicit 或 target_resolved) + aspect_text。",
    "target_explicit 和 target_resolved 互斥，至少一个非空。",
    "action.operations 必填，必须是非空列表，只能取 add、rewrite、delete、move、other。",
    "operations 按优先级排序，并去重；通常不超过 3 个。",
    "不要为了追求唯一答案而强行只保留一个 operation；只要证据既可能来自新增也可能来自改写，就应同时保留 add 和 rewrite。",
    "suggestion_text 只保留原评论中对修改者如何操作的最小完整方案片段，不要只保留‘请’‘建议’这类空泛语气词，也不要标注语气强弱。",
    "reasons 只保留对审核判定有意义的理由短句列表，优先保留原文片段，不要过度改写或长句推理。",
    "location_explicit 只能放显式锚点，如‘图3’‘第3.2节’‘第45-52行’。",
    "location_resolved 是根据语义补出的软位置，必须是短语列表，不允许长句推理。",
    "location_explicit 和 location_resolved 可以共存。",
    "不要输出解释，只输出 JSON。",
]

REQUEST_EXTRACTION_OPERATION_GUIDE = [
    "add：补充、新增、增加、加入缺失内容。",
    "rewrite：修改、澄清、统一、改写、重写、修正表述。",
    "delete：删除、去掉、移除已有内容。",
    "move：调整顺序、挪动位置、重组结构、前移后移。",
    "other：无法稳定归类时使用。",
    "如果评论说‘不清楚’‘没有说明’‘看不到分析’这类内容，而响应既可能通过补一段新内容实现，也可能通过重写已有内容实现，通常输出 [\"rewrite\", \"add\"] 或 [\"add\", \"rewrite\"]。",
]

REQUEST_EXTRACTION_SUGGESTION_GUIDE = [
    "suggestion_text 用于保留原评论中‘如何修改’的最小完整方案片段。",
    "判断标准不是是否出现‘请’‘建议’‘最好’等词，而是语义上是否明确告知修改者该怎么做。",
    "下面这些都应抽为 suggestion_text：‘请补充x的定义’、‘建议补一句说明’、‘把图3移到实验部分后面’、‘最好明确写出与现有方法相比新增了什么’。",
    "错误示例：suggestion_text='建议'。正确示例：suggestion_text='建议将局限性讨论移到结论之前，并单独成段'。",
    "错误示例：suggestion_text='请'。正确示例：suggestion_text='请补充x的定义'。",
    "错误示例：suggestion_text=null（针对‘把图3移到实验部分后面’）。正确示例：suggestion_text='把图3移到实验部分后面'。",
    "不要只保留空泛语气词；不要把建议内容截断成残缺片段。",
    "如果原文只指出问题、后果或原因，而没有给出具体修改方案，则 suggestion_text = null。",
]

REQUEST_EXTRACTION_OUTPUT_RULES = [
    "尽量保留原文措辞，不要过度改写。",
    "request_text 优先保留与当前 unit 对应的完整原句或完整分句；单独的原因分句可以进入 reasons，但只要它仍属于同一请求表达，也应保留在 request_text 中。",
    "text_source 尽量截取直接支撑该字段判断的原文片段。",
    "aspect_text 必须是短名词短语，不能写成整句解释。",
    "如果 target 已显式出现，就不要再填写 target_resolved。",
    "reasons 是‘为什么要改/不改会有什么问题’，不属于 target、action、location 任何一层。",
    "抽取时要把谓语和宾语分清楚：动作放进 action，被修改或被讨论的对象放进 target，不要把原因句误拆成单独 RequestUnit。",
    "不要把多个可独立核验的动作合并到同一个 action.text_source 里，例如‘移到结论之前，并单独成段’应拆成两个 RequestUnit。",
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
        "\n".join(REQUEST_EXTRACTION_TASK_LINES),
        "输出格式：\n" + json.dumps(REQUEST_UNIT_JSON_CONTRACT, ensure_ascii=False, indent=2),
        "硬规则：\n" + "\n".join(f"- {line}" for line in REQUEST_EXTRACTION_HARD_RULES),
        "operation 判定：\n" + "\n".join(f"- {line}" for line in REQUEST_EXTRACTION_OPERATION_GUIDE),
        "suggestion_text 抽取：\n" + "\n".join(f"- {line}" for line in REQUEST_EXTRACTION_SUGGESTION_GUIDE),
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
