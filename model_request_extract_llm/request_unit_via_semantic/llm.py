from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..request_semantic.models import RequestSemanticBlock
from ..request_unit.llm import (
    OpenAICompatibleChatRequestExtractLLMConfig,
    OpenAIRequestExtractLLMConfig,
    QwenChatRequestExtractLLMConfig,
    RequestExtractLLMProviderConfig,
    RequestUnitExtractionBatch,
    _build_openai_client,
    _extract_json_block,
    _payloads_to_request_units,
)
from ..request_unit.models import CoreRequestUnit


REQUEST_UNIT_VIA_SEMANTIC_FEW_SHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "raw_text": "请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义。",
        "requestSsemanticBlock": {
            "semantic_units": [
                {
                    "text_source": "请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义。",
                    "actions": ["澄清图3的图注"],
                    "targets": ["图3的图注"],
                    "locations": ["图3"],
                    "reasons": ["目前读者很难看出三条曲线分别对应什么含义"],
                    "others": None,
                }
            ]
        },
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
                    "text_source": "请澄清图3的图注",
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
        ],
    },
    {
        "raw_text": "建议将局限性讨论移到结论之前，并单独成段。",
        "requestSsemanticBlock": {
            "semantic_units": [
                {
                    "text_source": "建议将局限性讨论移到结论之前，并单独成段。",
                    "actions": ["将局限性讨论移到结论之前", "将局限性讨论单独成段"],
                    "targets": ["局限性讨论"],
                    "locations": ["结论之前"],
                    "reasons": None,
                    "others": None,
                }
            ]
        },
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
                    "text_source": "将局限性讨论移到结论之前",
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
                    "text_source": "将局限性讨论单独成段",
                    "suggestion_text": "建议将局限性讨论单独成段",
                    "operations": ["rewrite"],
                },
                "location": {
                    "text_source": None,
                    "location_explicit": None,
                    "location_resolved": None,
                },
                "reasons": None,
            },
        ],
    },
]


REQUEST_UNIT_VIA_SEMANTIC_JSON_CONTRACT = {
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

REQUEST_UNIT_VIA_SEMANTIC_TASK_LINES = [
    "你是一个‘requestSsemanticBlock + 审稿意见 -> RequestUnit’组装器。",
    "输入会同时提供原始审稿意见和 requestSsemanticBlock。",
    "requestSsemanticBlock 是粗粒度中间层，你需要利用它辅助组装最终的细粒度 RequestUnit。",
    "可以利用 semantic_units 的 text_source、actions、targets、locations、reasons、others 做线索，但最终输出必须回到 RequestUnit schema。",
]

REQUEST_UNIT_VIA_SEMANTIC_HARD_RULES = [
    "每个 RequestUnit 仍然必须表示一个最小可独立核验的修改意图。",
    "如果一个 semantic_unit 内包含多个可独立核验的动作，必须拆成多个 RequestUnit。",
    "request_text 必须是与当前 RequestUnit 对应的最小完整原文表达，优先贴原文。",
    "target_explicit 和 target_resolved 互斥，至少一个非空。",
    "完整 target = (target_explicit 或 target_resolved) + aspect_text。",
    "action.operations 必须是非空列表，只能取 add、rewrite、delete、move、other。",
    "如果响应既可能通过新增内容完成，也可能通过重写已有内容完成，应同时保留 add 和 rewrite。",
    "suggestion_text 保留原评论中‘如何修改’的最小完整方案片段；没有明确方案时返回 null。",
    "reasons 只保留对审核判定有意义的理由短句，不要长句推理。",
    "location_explicit 只能放显式锚点，如‘图3’‘第3.2节’‘表3’。",
    "location_resolved 是语义补出的软位置短语列表，可以和 location_explicit 共存。",
    "requestSsemanticBlock 只是辅助线索，不要机械照抄。若原文和 semantic block 有冲突，以原文语义为准。",
    "不要输出解释，只输出 JSON。",
]


def _render_few_shot_examples() -> str:
    blocks: list[str] = []
    for index, example in enumerate(REQUEST_UNIT_VIA_SEMANTIC_FEW_SHOT_EXAMPLES, start=1):
        blocks.append(
            "\n".join(
                [
                    f"示例 {index}",
                    "输入原文：",
                    example["raw_text"],
                    "输入 requestSsemanticBlock：",
                    json.dumps(example["requestSsemanticBlock"], ensure_ascii=False, indent=2),
                    "输出 RequestUnit：",
                    json.dumps({"request_units": example["request_units"]}, ensure_ascii=False, indent=2),
                ]
            )
        )
    return "\n\n".join(blocks)


def _build_system_prompt() -> str:
    sections = [
        "\n".join(REQUEST_UNIT_VIA_SEMANTIC_TASK_LINES),
        "输出格式：\n" + json.dumps(REQUEST_UNIT_VIA_SEMANTIC_JSON_CONTRACT, ensure_ascii=False, indent=2),
        "硬规则：\n" + "\n".join(f"- {line}" for line in REQUEST_UNIT_VIA_SEMANTIC_HARD_RULES),
        _render_few_shot_examples(),
    ]
    return "\n\n".join(section for section in sections if section).strip()


def _build_user_input(raw_text: str, semantic_block: RequestSemanticBlock) -> str:
    payload = {
        "requestSsemanticBlock": {
            "semantic_units": [
                {
                    "text_source": unit.text_source,
                    "actions": unit.actions,
                    "targets": unit.targets,
                    "locations": unit.locations,
                    "reasons": unit.reasons,
                    "others": unit.others,
                }
                for unit in semantic_block.semantic_units
            ]
        }
    }
    return "\n".join(
        [
            "原始审稿意见：",
            raw_text.strip(),
            "",
            "辅助中间层 requestSsemanticBlock：",
            json.dumps(payload, ensure_ascii=False, indent=2),
        ]
    ).strip()


class BaseRequestUnitViaSemanticLLM(ABC):
    @abstractmethod
    def compose_request_units(self, raw_text: str, semantic_block: RequestSemanticBlock) -> list[CoreRequestUnit]:
        raise NotImplementedError

    def _system_prompt(self) -> str:
        return _build_system_prompt()


class NullRequestUnitViaSemanticLLM(BaseRequestUnitViaSemanticLLM):
    def compose_request_units(self, raw_text: str, semantic_block: RequestSemanticBlock) -> list[CoreRequestUnit]:
        return []


@dataclass
class PromptReadyRequestUnitViaSemanticLLMStub(BaseRequestUnitViaSemanticLLM):
    prepared_units: list[CoreRequestUnit] = field(default_factory=list)

    def compose_request_units(self, raw_text: str, semantic_block: RequestSemanticBlock) -> list[CoreRequestUnit]:
        return [unit.normalize() for unit in self.prepared_units]


class OpenAIRequestUnitViaSemanticLLM(BaseRequestUnitViaSemanticLLM):
    def __init__(self, client: Any, config: OpenAIRequestExtractLLMConfig | None = None) -> None:
        self.client = client
        self.config = config or OpenAIRequestExtractLLMConfig()

    def compose_request_units(self, raw_text: str, semantic_block: RequestSemanticBlock) -> list[CoreRequestUnit]:
        response = self.client.responses.parse(
            model=self.config.model,
            input=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": _build_user_input(raw_text, semantic_block)},
            ],
            text_format=RequestUnitExtractionBatch,
            temperature=self.config.temperature,
        )
        payload = getattr(response, "output_parsed", None) or RequestUnitExtractionBatch()
        if isinstance(payload, BaseModel):
            batch = RequestUnitExtractionBatch.model_validate(payload.model_dump())
        elif isinstance(payload, dict):
            batch = RequestUnitExtractionBatch.model_validate(payload)
        else:
            batch = RequestUnitExtractionBatch()
        return _payloads_to_request_units(batch)


class OpenAICompatibleChatRequestUnitViaSemanticLLM(BaseRequestUnitViaSemanticLLM):
    def __init__(
        self,
        client: Any,
        config: OpenAICompatibleChatRequestExtractLLMConfig | None = None,
    ) -> None:
        self.client = client
        self.config = config or OpenAICompatibleChatRequestExtractLLMConfig()

    def compose_request_units(self, raw_text: str, semantic_block: RequestSemanticBlock) -> list[CoreRequestUnit]:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": _build_user_input(raw_text, semantic_block)},
            ],
            temperature=self.config.temperature,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        payload = json.loads(_extract_json_block(content))
        batch = RequestUnitExtractionBatch.model_validate(payload)
        return _payloads_to_request_units(batch)


class QwenChatRequestUnitViaSemanticLLM(OpenAICompatibleChatRequestUnitViaSemanticLLM):
    def __init__(self, client: Any, config: QwenChatRequestExtractLLMConfig | None = None) -> None:
        self.client = client
        self.config = config or QwenChatRequestExtractLLMConfig()


def build_request_unit_via_semantic_llm(config: RequestExtractLLMProviderConfig) -> BaseRequestUnitViaSemanticLLM:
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
        return OpenAIRequestUnitViaSemanticLLM(client=client, config=llm_config)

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
        return OpenAICompatibleChatRequestUnitViaSemanticLLM(client=client, config=llm_config)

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
        return QwenChatRequestUnitViaSemanticLLM(client=client, config=llm_config)

    raise ValueError(f"Unsupported request-unit-via-semantic provider: {provider}")
