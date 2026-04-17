from __future__ import annotations

import json
import os
import re
from abc import ABC
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from .models import CoreRequestUnit, RequestAction, RequestLocation, RequestTarget


OperationLabel = Literal["add", "rewrite", "delete", "move", "other"]
RequestExtractProvider = Literal["qwen_chat", "openai_responses", "openai_compatible_chat"]

# Few-shot examples are the main place where we teach the model the fact-oriented schema.
REQUEST_UNIT_FEW_SHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "input": "请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义。",
        "output": {
            "request_units": [
                {
                    "request_text": "请澄清图3的图注",
                    "target": {
                        "text_source": "图3的图注",
                        "target_explicit": "图3",
                        "target_resolved": "图3",
                        "aspect_text": "图注",
                    },
                    "action": {"text_source": "请澄清", "operation": "rewrite"},
                    "location": {
                        "text_source": "图3",
                        "location_explicit": ["图3"],
                        "location_resolved": "图3",
                    },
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
                        "target_resolved": "变量x",
                        "aspect_text": "定义",
                    },
                    "action": {"text_source": "建议补充", "operation": "add"},
                    "location": {
                        "text_source": "第3.2节",
                        "location_explicit": ["第3.2节"],
                        "location_resolved": "第3.2节",
                    },
                }
            ]
        },
    },
    {
        "input": "相关工作这一部分还是显得有些单薄，和本文最接近的几篇工作没有被充分讨论。",
        "output": {
            "request_units": [
                {
                    "request_text": "相关工作这一部分还是显得有些单薄",
                    "target": {
                        "text_source": "相关工作这一部分",
                        "target_explicit": "相关工作",
                        "target_resolved": "相关工作部分",
                        "aspect_text": "完整性",
                    },
                    "action": {"text_source": "显得有些单薄", "operation": "add"},
                    "location": {
                        "text_source": "相关工作这一部分",
                        "location_explicit": None,
                        "location_resolved": "相关工作部分",
                    },
                },
                {
                    "request_text": "和本文最接近的几篇工作没有被充分讨论",
                    "target": {
                        "text_source": "和本文最接近的几篇工作",
                        "target_explicit": None,
                        "target_resolved": "与本文最接近的相关工作",
                        "aspect_text": "讨论",
                    },
                    "action": {"text_source": "没有被充分讨论", "operation": "add"},
                    "location": {
                        "text_source": "相关工作这一部分",
                        "location_explicit": None,
                        "location_resolved": "相关工作部分",
                    },
                }
            ]
        },
    },
    {
        "input": "这里对x和y的区别仍然不够清楚，尤其是在方法假设那一段，读者不容易理解二者各自适用的前提。",
        "output": {
            "request_units": [
                {
                    "request_text": "这里对x和y的区别仍然不够清楚",
                    "target": {
                        "text_source": "对x和y的区别",
                        "target_explicit": "x和y",
                        "target_resolved": "x和y",
                        "aspect_text": "区别",
                    },
                    "action": {"text_source": "仍然不够清楚", "operation": "rewrite"},
                    "location": {
                        "text_source": "在方法假设那一段",
                        "location_explicit": None,
                        "location_resolved": "方法假设相关段落",
                    },
                }
            ]
        },
    },
    {
        "input": "建议将局限性讨论移到结论之前，并单独成段。",
        "output": {
            "request_units": [
                {
                    "request_text": "建议将局限性讨论移到结论之前，并单独成段",
                    "target": {
                        "text_source": "局限性讨论",
                        "target_explicit": "局限性讨论",
                        "target_resolved": "局限性讨论",
                        "aspect_text": "位置安排",
                    },
                    "action": {"text_source": "移到结论之前，并单独成段", "operation": "move"},
                    "location": {
                        "text_source": "结论之前",
                        "location_explicit": None,
                        "location_resolved": "结论之前",
                    },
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
                        "target_resolved": "x",
                        "aspect_text": "定义",
                    },
                    "action": {"text_source": "补充", "operation": "add"},
                    "location": {
                        "text_source": None,
                        "location_explicit": None,
                        "location_resolved": None,
                    },
                },
                {
                    "request_text": "把图3移到实验部分后面",
                    "target": {
                        "text_source": "图3",
                        "target_explicit": "图3",
                        "target_resolved": "图3",
                        "aspect_text": "位置安排",
                    },
                    "action": {"text_source": "移到", "operation": "move"},
                    "location": {
                        "text_source": "实验部分后面",
                        "location_explicit": None,
                        "location_resolved": "实验部分后面",
                    },
                }
            ]
        },
    },
]

# Keep the contract as a standalone constant so prompt updates do not affect parsing code.
REQUEST_UNIT_JSON_CONTRACT: dict[str, Any] = {
    "request_units": [
        {
            "request_text": "string",
            "target": {
                "text_source": "string|null",
                "target_explicit": "string|null",
                "target_resolved": "string|null",
                "aspect_text": "string|null",
            },
            "action": {
                "text_source": "string|null",
                "operation": "add|rewrite|delete|move|other",
            },
            "location": {
                "text_source": "string|null",
                "location_explicit": ["string"],
                "location_resolved": "string|null",
            },
        }
    ]
}

REQUEST_EXTRACTION_TASK_LINES = [
    "你是一个“审稿意见 -> RequestUnit”抽取器。",
    "请把审稿意见抽取为一个或多个 RequestUnit，每个 RequestUnit 必须表示一个“最小可独立核验的修改意图”。",
    "如果一条评论中包含多个独立动作、多个独立目标、或多个可分别核验的要求，必须拆成多个 RequestUnit。",
]

REQUEST_EXTRACTION_HARD_RULES = [
    "request_text 必填，不得为空，且必须是原评论中的最小可核验请求片段。",
    "target.target_explicit 和 target.target_resolved 至少一个非空。",
    "action.operation 必填，只能取 add | rewrite | delete | move | other。",
    "target.text_source、action.text_source、location.text_source 用来保留对应字段的原文来源片段。",
    "aspect_text 若存在，必须是短名词短语，不能写成长句解释。",
    "location.location_explicit 只能放显式锚点，如“图3”“第3.2节”“第45-52行”。",
    "target.target_resolved 和 location.location_resolved 只能是短语，不能写成长句推理。",
    "一个 RequestUnit 只能有一个主 operation；否则必须拆分。",
    "target 和 location 允许相同，但 aspect_text 不能和它们混淆。",
]

REQUEST_EXTRACTION_OPERATION_GUIDE = (
    "operation 判定原则：补充/新增/缺失内容 -> add；修改/澄清/统一/改写/修正表述 -> rewrite；"
    "删除/去掉 -> delete；调整顺序/挪动位置/重组结构 -> move；其余不稳定情况 -> other。"
)

REQUEST_EXTRACTION_OUTPUT_RULES = [
    "请尽量保留原文措辞，不要过度改写。",
    "若某字段缺失，请输出 null；若 location_explicit 不存在，请输出 null，不要伪造锚点。",
    "只返回一个 JSON 对象，不要输出 markdown，不要输出解释。",
]

USER_PROMPT_TEMPLATE = "请从下面的审稿意见中抽取 RequestUnit。\n\n{raw_text}"


def _render_few_shot_examples() -> str:
    blocks: list[str] = []
    for idx, example in enumerate(REQUEST_UNIT_FEW_SHOT_EXAMPLES, start=1):
        blocks.append(
            f"示例 {idx}\n输入：\n{example['input']}\n输出：\n"
            f"{json.dumps(example['output'], ensure_ascii=False, indent=2)}"
        )
    return "\n\n".join(blocks)


def _build_system_prompt(max_request_units: int) -> str:
    sections = [
        "\n".join(REQUEST_EXTRACTION_TASK_LINES),
        f"最多返回 {max_request_units} 个 RequestUnit。",
        "\n".join(REQUEST_EXTRACTION_HARD_RULES),
        REQUEST_EXTRACTION_OPERATION_GUIDE,
        "\n".join(REQUEST_EXTRACTION_OUTPUT_RULES),
        f"JSON contract:\n{json.dumps(REQUEST_UNIT_JSON_CONTRACT, ensure_ascii=False, indent=2)}",
        _render_few_shot_examples(),
    ]
    return "\n".join(section for section in sections if section)


@dataclass
class RequestExtractLLMConfig:
    fail_open: bool = True
    use_parser_fallback: bool = True
    normalize_output: bool = True


@dataclass
class OpenAIRequestExtractLLMConfig:
    model: str = "gpt-5.4"
    api_key_env_var: str = "OPENAI_API_KEY"
    base_url: str = ""
    base_url_env_var: str = "OPENAI_BASE_URL"
    timeout: float = 60.0
    temperature: float = 0.0
    max_request_units: int = 32


@dataclass
class OpenAICompatibleChatRequestExtractLLMConfig:
    model: str = "qwen-plus"
    api_key_env_var: str = "LLM_API_KEY"
    base_url: str = ""
    timeout: float = 60.0
    temperature: float = 0.0
    max_request_units: int = 32


@dataclass
class QwenChatRequestExtractLLMConfig(OpenAICompatibleChatRequestExtractLLMConfig):
    model: str = "qwen-plus"
    api_key_env_var: str = "DASHSCOPE_API_KEY"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"


@dataclass
class RequestExtractLLMProviderConfig:
    provider: RequestExtractProvider = "qwen_chat"
    model: str | None = None
    api_key_env_var: str | None = None
    base_url: str | None = None
    timeout: float = 60.0
    temperature: float = 0.0
    max_request_units: int = 32


class RequestTargetPayload(BaseModel):
    text_source: str | None = None
    target_explicit: str | None = None
    target_resolved: str | None = None
    aspect_text: str | None = None


class RequestActionPayload(BaseModel):
    text_source: str | None = None
    operation: OperationLabel = "other"


class RequestLocationPayload(BaseModel):
    text_source: str | None = None
    location_explicit: list[str] | None = None
    location_resolved: str | None = None


class RequestUnitExtractionPayload(BaseModel):
    request_text: str = ""
    target: RequestTargetPayload = Field(default_factory=RequestTargetPayload)
    action: RequestActionPayload = Field(default_factory=RequestActionPayload)
    location: RequestLocationPayload = Field(default_factory=RequestLocationPayload)


class RequestUnitExtractionBatch(BaseModel):
    request_units: list[RequestUnitExtractionPayload] = Field(default_factory=list)


class BaseRequestExtractLLM(ABC):
    def extract_request_units(self, raw_text: str) -> list[CoreRequestUnit]:
        return []


class _RequestExtractionSharedMixin:
    def _system_prompt(self, max_request_units: int) -> str:
        # Prompt assembly is centralized so all providers share the same extraction contract.
        return _build_system_prompt(max_request_units)

    def _user_prompt(self, raw_text: str) -> str:
        return USER_PROMPT_TEMPLATE.format(raw_text=raw_text)

    def _payload_to_request_unit(self, payload: RequestUnitExtractionPayload) -> CoreRequestUnit:
        # Convert raw model output into the normalized internal dataclass used everywhere else.
        return CoreRequestUnit(
            request_text=(payload.request_text or "").strip(),
            target=RequestTarget(
                text_source=payload.target.text_source,
                target_explicit=payload.target.target_explicit,
                target_resolved=payload.target.target_resolved,
                aspect_text=payload.target.aspect_text,
            ),
            action=RequestAction(
                text_source=payload.action.text_source,
                operation=payload.action.operation,
            ),
            location=RequestLocation(
                text_source=payload.location.text_source,
                location_explicit=list(payload.location.location_explicit or []),
                location_resolved=payload.location.location_resolved,
            ),
        ).normalize()

    def _is_meaningful_payload(self, payload: RequestUnitExtractionPayload) -> bool:
        return self._payload_to_request_unit(payload).has_meaningful_content()

    def _parse_batch_from_json_text(self, text: str) -> RequestUnitExtractionBatch:
        raw = self._extract_json_text(text)
        data = json.loads(raw)
        return RequestUnitExtractionBatch.model_validate(data)

    def _extract_json_text(self, text: str) -> str:
        # Providers may wrap JSON in fences or extra prose; this strips down to the JSON body.
        raw = str(text or "").strip()
        if not raw:
            raise RuntimeError("LLM returned empty content.")
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            return fenced.group(1).strip()
        if raw.startswith("{") and raw.endswith("}"):
            return raw
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and start < end:
            return raw[start : end + 1]
        return raw

    def _message_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, str):
                    chunks.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
            return "\n".join(chunk for chunk in chunks if chunk)
        return str(content or "")


class NullRequestExtractLLM(BaseRequestExtractLLM):
    pass


class PromptReadyRequestExtractLLMStub(BaseRequestExtractLLM):
    def __init__(self, model_name: str = "stub-llm") -> None:
        self.model_name = model_name


class OpenAIRequestExtractLLM(BaseRequestExtractLLM, _RequestExtractionSharedMixin):
    def __init__(self, config: OpenAIRequestExtractLLMConfig | None = None, client=None) -> None:
        self.config = config or OpenAIRequestExtractLLMConfig()
        self._client = client

    def extract_request_units(self, raw_text: str) -> list[CoreRequestUnit]:
        if not raw_text.strip():
            return []
        client = self._client or self._build_client()
        # Responses API can validate directly against the Pydantic batch schema.
        response = client.responses.parse(
            model=self.config.model,
            input=[
                {"role": "system", "content": self._system_prompt(self.config.max_request_units)},
                {"role": "user", "content": self._user_prompt(raw_text)},
            ],
            temperature=self.config.temperature,
            text_format=RequestUnitExtractionBatch,
        )
        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            return []
        return [
            self._payload_to_request_unit(item)
            for item in parsed.request_units
            if self._is_meaningful_payload(item)
        ]

    def _build_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("The `openai` package is not installed. Install it first, for example: `pip install openai`.") from exc
        api_key = os.getenv(self.config.api_key_env_var)
        if not api_key:
            raise RuntimeError(f"Environment variable `{self.config.api_key_env_var}` is not set.")
        kwargs = {"api_key": api_key, "timeout": self.config.timeout}
        base_url = self.config.base_url or os.getenv(self.config.base_url_env_var)
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)


class OpenAICompatibleChatRequestExtractLLM(BaseRequestExtractLLM, _RequestExtractionSharedMixin):
    def __init__(self, config: OpenAICompatibleChatRequestExtractLLMConfig | None = None, client=None) -> None:
        self.config = config or OpenAICompatibleChatRequestExtractLLMConfig()
        self._client = client

    def extract_request_units(self, raw_text: str) -> list[CoreRequestUnit]:
        if not raw_text.strip():
            return []
        client = self._client or self._build_client()
        # Chat-compatible backends return plain JSON text, so we parse and validate it ourselves.
        response = client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": self._system_prompt(self.config.max_request_units)},
                {"role": "user", "content": self._user_prompt(raw_text)},
            ],
            temperature=self.config.temperature,
            response_format={"type": "json_object"},
        )
        message = response.choices[0].message if getattr(response, "choices", None) else None
        content = self._message_text(getattr(message, "content", ""))
        batch = self._parse_batch_from_json_text(content)
        return [
            self._payload_to_request_unit(item)
            for item in batch.request_units
            if self._is_meaningful_payload(item)
        ]

    def _build_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("The `openai` package is not installed. Install it first, for example: `pip install openai`.") from exc
        api_key = os.getenv(self.config.api_key_env_var)
        if not api_key:
            raise RuntimeError(f"Environment variable `{self.config.api_key_env_var}` is not set.")
        if not self.config.base_url:
            raise RuntimeError("`base_url` must be set for OpenAI-compatible chat providers.")
        return OpenAI(api_key=api_key, base_url=self.config.base_url, timeout=self.config.timeout)


class QwenChatRequestExtractLLM(OpenAICompatibleChatRequestExtractLLM):
    def __init__(self, config: QwenChatRequestExtractLLMConfig | None = None, client=None) -> None:
        super().__init__(config=config or QwenChatRequestExtractLLMConfig(), client=client)


def build_request_extract_llm(
    config: RequestExtractLLMProviderConfig | None = None,
    *,
    client=None,
) -> BaseRequestExtractLLM:
    # Central factory so demos/tests can switch providers without changing pipeline code.
    provider_config = config or RequestExtractLLMProviderConfig()
    if provider_config.provider == "qwen_chat":
        return QwenChatRequestExtractLLM(
            config=QwenChatRequestExtractLLMConfig(
                model=provider_config.model or QwenChatRequestExtractLLMConfig.model,
                api_key_env_var=provider_config.api_key_env_var or QwenChatRequestExtractLLMConfig.api_key_env_var,
                base_url=provider_config.base_url or QwenChatRequestExtractLLMConfig.base_url,
                timeout=provider_config.timeout,
                temperature=provider_config.temperature,
                max_request_units=provider_config.max_request_units,
            ),
            client=client,
        )
    if provider_config.provider == "openai_responses":
        return OpenAIRequestExtractLLM(
            config=OpenAIRequestExtractLLMConfig(
                model=provider_config.model or OpenAIRequestExtractLLMConfig.model,
                api_key_env_var=provider_config.api_key_env_var or OpenAIRequestExtractLLMConfig.api_key_env_var,
                base_url=provider_config.base_url or "",
                timeout=provider_config.timeout,
                temperature=provider_config.temperature,
                max_request_units=provider_config.max_request_units,
            ),
            client=client,
        )
    if provider_config.provider == "openai_compatible_chat":
        return OpenAICompatibleChatRequestExtractLLM(
            config=OpenAICompatibleChatRequestExtractLLMConfig(
                model=provider_config.model or OpenAICompatibleChatRequestExtractLLMConfig.model,
                api_key_env_var=provider_config.api_key_env_var or OpenAICompatibleChatRequestExtractLLMConfig.api_key_env_var,
                base_url=provider_config.base_url or OpenAICompatibleChatRequestExtractLLMConfig.base_url,
                timeout=provider_config.timeout,
                temperature=provider_config.temperature,
                max_request_units=provider_config.max_request_units,
            ),
            client=client,
        )
    raise ValueError(f"Unsupported request extract provider: {provider_config.provider}")
