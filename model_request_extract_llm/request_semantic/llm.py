from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from ..request_unit.llm import (
    OpenAICompatibleChatRequestExtractLLMConfig,
    OpenAIRequestExtractLLMConfig,
    QwenChatRequestExtractLLMConfig,
    RequestExtractLLMProviderConfig,
    _build_openai_client,
    _extract_json_block,
)
from .models import RequestSemanticBlock, RequestSemanticUnit


REQUEST_SEMANTIC_BLOCK_FEW_SHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "input": "图2中的颜色编码没有解释清楚，读者很难判断不同实验设置分别对应哪一组结果。",
        "output": {
            "requestSsemanticBlock": {
                "semantic_units": [
                    {
                        "text_source": "图2中的颜色编码没有解释清楚，读者很难判断不同实验设置分别对应哪一组结果。",
                        "actions": ["解释清楚图2中的颜色编码"],
                        "targets": ["图2中的颜色编码"],
                        "locations": ["图2"],
                        "reasons": ["读者很难判断不同实验设置分别对应哪一组结果"],
                        "others": None,
                    }
                ]
            }
        },
    },
    {
        "input": "第4.1节虽然给出了损失函数，但符号 z 的来源没有交代，建议补一句说明。",
        "output": {
            "requestSsemanticBlock": {
                "semantic_units": [
                    {
                        "text_source": "第4.1节虽然给出了损失函数，但符号 z 的来源没有交代，建议补一句说明。",
                        "actions": ["建议补一句说明"],
                        "targets": ["符号 z 的来源"],
                        "locations": ["第4.1节"],
                        "reasons": ["符号 z 的来源没有交代"],
                        "others": ["虽然给出了损失函数"],
                    }
                ]
            }
        },
    },
    {
        "input": "建议将局限性讨论移到结论之前，并单独成段。",
        "output": {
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
            }
        },
    },
    {
        "input": "3.2节提到使用了某电商评论数据，但未说明数据爬取的时间范围、去重方式、过滤规则。建议补充预处理流程表，确保可复现性。",
        "output": {
            "requestSsemanticBlock": {
                "semantic_units": [
                    {
                        "text_source": "3.2节提到使用了某电商评论数据，但未说明数据爬取的时间范围、去重方式、过滤规则。建议补充预处理流程表，确保可复现性。",
                        "actions": ["建议补充预处理流程表"],
                        "targets": ["某电商评论数据", "时间范围、去重方式、过滤规则"],
                        "locations": ["3.2节"],
                        "reasons": ["未说明数据爬取的时间范围、去重方式、过滤规则", "确保可复现性"],
                        "others": ["提到使用了某电商评论数据"],
                    }
                ]
            }
        },
    },
]


REQUEST_SSEMANTIC_BLOCK_JSON_CONTRACT: dict[str, Any] = {
    "requestSsemanticBlock": {
        "semantic_units": [
            {
                "text_source": "string",
                "actions": ["string"],
                "targets": ["string"],
                "locations": ["string"],
                "reasons": ["string"],
                "others": ["string"],
            }
        ]
    }
}

REQUEST_SSEMANTIC_BLOCK_TASK_LINES = [
    "你是一个‘审稿意见 -> requestSsemanticBlock’抽取器。",
    "给定一条或一段审稿意见，先按语义单元切分，再为每个语义单元抽取粗粒度材料。",
    "requestSsemanticBlock 是 RequestUnit 之前的中间层，这一层不做最终 RequestUnit 组装。",
    "requestSsemanticBlock 必须包含 semantic_units 列表；每个语义单元都要有自己的 text_source、actions、targets、locations、reasons、others。",
]

REQUEST_SSEMANTIC_BLOCK_HARD_RULES = [
    "每个 semantic_unit 表示一个语义上自洽的修改点。一个单元可以包含多个动作，但这些动作必须仍然围绕同一个核心修改点。",
    "text_source 必须是该语义单元在原评论中的最小完整原文片段，尽量贴原文，不要改写。",
    "actions 收集该语义单元中表达‘如何修改/该做什么’的片段。优先保留明确建议；若原文只有问题陈述，可改写为最小完整修复动作短语。不要只保留单个动词。",
    "targets 收集该语义单元中被修改、被补充、被讨论的对象。不要把章节名、图表编号这类纯位置表达放进 targets。",
    "locations 收集该语义单元中的位置锚点或明显位置短语，例如‘2.1节’‘表3’‘图3’‘摘要里’‘讨论部分’‘全文’。",
    "reasons 收集该语义单元中说明为什么要改、当前缺什么、会导致什么问题的片段。理由尽量短，能拆开的长句要拆开。",
    "others 只保留属于该语义单元的背景/上下文片段。不要把已经进入 actions、targets、locations、reasons 的内容重复放进 others。",
    "不要把整段输入粗暴塞成一个 semantic_unit。只有在多个句子明显围绕同一个修改点时，才允许合并成一个单元。",
    "语义单元按原文顺序输出。单元内的 actions、targets、locations、reasons、others 也按原文顺序输出，并去掉完全重复项。",
    "如果某个字段在该语义单元中没有内容，返回 null。",
    "只输出 requestSsemanticBlock JSON，不要输出 RequestUnit，不要输出 request_text、target、action、location 等字段。",
]


class RequestSemanticUnitPayload(BaseModel):
    text_source: str | None = None
    actions: list[str] | None = None
    targets: list[str] | None = None
    locations: list[str] | None = None
    reasons: list[str] | None = None
    others: list[str] | None = None


class RequestSemanticBlockPayload(BaseModel):
    semantic_units: list[RequestSemanticUnitPayload] = Field(default_factory=list)


class RequestSemanticBlockEnvelope(BaseModel):
    requestSsemanticBlock: RequestSemanticBlockPayload = Field(default_factory=RequestSemanticBlockPayload)


def _render_semantic_block_few_shot_examples() -> str:
    blocks: list[str] = []
    for index, example in enumerate(REQUEST_SEMANTIC_BLOCK_FEW_SHOT_EXAMPLES, start=1):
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


def _build_request_semantic_block_prompt() -> str:
    sections = [
        "\n".join(REQUEST_SSEMANTIC_BLOCK_TASK_LINES),
        "输出格式：\n" + json.dumps(REQUEST_SSEMANTIC_BLOCK_JSON_CONTRACT, ensure_ascii=False, indent=2),
        "硬规则：\n" + "\n".join(f"- {line}" for line in REQUEST_SSEMANTIC_BLOCK_HARD_RULES),
        _render_semantic_block_few_shot_examples(),
    ]
    return "\n\n".join(section for section in sections if section).strip()


def _payload_to_request_semantic_block(payload: RequestSemanticBlockPayload) -> RequestSemanticBlock:
    units = [
        RequestSemanticUnit(
            text_source=unit.text_source,
            actions=list(unit.actions) if unit.actions else None,
            targets=list(unit.targets) if unit.targets else None,
            locations=list(unit.locations) if unit.locations else None,
            reasons=list(unit.reasons) if unit.reasons else None,
            others=list(unit.others) if unit.others else None,
        )
        for unit in payload.semantic_units
    ]
    return RequestSemanticBlock(semantic_units=units)


class BaseRequestSemanticBlockLLM(ABC):
    @abstractmethod
    def extract_request_semantic_block(self, raw_text: str) -> RequestSemanticBlock:
        raise NotImplementedError

    def _system_prompt(self) -> str:
        return _build_request_semantic_block_prompt()


@dataclass
class PromptReadyRequestSemanticBlockLLMStub(BaseRequestSemanticBlockLLM):
    prepared_block: RequestSemanticBlock = field(default_factory=RequestSemanticBlock)

    def extract_request_semantic_block(self, raw_text: str) -> RequestSemanticBlock:
        return self.prepared_block.normalize()


class NullRequestSemanticBlockLLM(BaseRequestSemanticBlockLLM):
    def extract_request_semantic_block(self, raw_text: str) -> RequestSemanticBlock:
        return RequestSemanticBlock()


class OpenAIRequestSemanticBlockLLM(BaseRequestSemanticBlockLLM):
    def __init__(self, client: Any, config: OpenAIRequestExtractLLMConfig | None = None) -> None:
        self.client = client
        self.config = config or OpenAIRequestExtractLLMConfig()

    def extract_request_semantic_block(self, raw_text: str) -> RequestSemanticBlock:
        response = self.client.responses.parse(
            model=self.config.model,
            input=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": raw_text},
            ],
            text_format=RequestSemanticBlockEnvelope,
            temperature=self.config.temperature,
        )
        payload = getattr(response, "output_parsed", None) or RequestSemanticBlockEnvelope()
        if isinstance(payload, BaseModel):
            envelope = RequestSemanticBlockEnvelope.model_validate(payload.model_dump())
        elif isinstance(payload, dict):
            envelope = RequestSemanticBlockEnvelope.model_validate(payload)
        else:
            envelope = RequestSemanticBlockEnvelope()
        return _payload_to_request_semantic_block(envelope.requestSsemanticBlock).normalize()


class OpenAICompatibleChatRequestSemanticBlockLLM(BaseRequestSemanticBlockLLM):
    def __init__(
        self,
        client: Any,
        config: OpenAICompatibleChatRequestExtractLLMConfig | None = None,
    ) -> None:
        self.client = client
        self.config = config or OpenAICompatibleChatRequestExtractLLMConfig()

    def extract_request_semantic_block(self, raw_text: str) -> RequestSemanticBlock:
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
        envelope = RequestSemanticBlockEnvelope.model_validate(payload)
        return _payload_to_request_semantic_block(envelope.requestSsemanticBlock).normalize()


class QwenChatRequestSemanticBlockLLM(OpenAICompatibleChatRequestSemanticBlockLLM):
    def __init__(self, client: Any, config: QwenChatRequestExtractLLMConfig | None = None) -> None:
        self.client = client
        self.config = config or QwenChatRequestExtractLLMConfig()


def build_request_semantic_block_llm(config: RequestExtractLLMProviderConfig) -> BaseRequestSemanticBlockLLM:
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
        return OpenAIRequestSemanticBlockLLM(client=client, config=llm_config)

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
        return OpenAICompatibleChatRequestSemanticBlockLLM(client=client, config=llm_config)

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
        return QwenChatRequestSemanticBlockLLM(client=client, config=llm_config)

    raise ValueError(f"Unsupported request semantic block provider: {provider}")
