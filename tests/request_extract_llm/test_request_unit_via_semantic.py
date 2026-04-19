from __future__ import annotations

import model_request_extract_llm.request_unit_via_semantic.llm as composer_module
from model_request_extract_llm.request_semantic import PromptReadyRequestSemanticBlockLLMStub
from model_request_extract_llm.request_semantic.models import RequestSemanticBlock, RequestSemanticUnit
from model_request_extract_llm.request_unit import (
    RequestAction,
    RequestExtractLLMProviderConfig,
    RequestLocation,
    RequestTarget,
)
from model_request_extract_llm.request_unit.llm import (
    RequestActionPayload,
    RequestLocationPayload,
    RequestTargetPayload,
    RequestUnitExtractionBatch,
    RequestUnitExtractionPayload,
)
from model_request_extract_llm.request_unit.models import CoreRequestUnit
from model_request_extract_llm.request_unit_via_semantic import (
    BaseRequestUnitViaSemanticLLM,
    OpenAIRequestUnitViaSemanticLLM,
    QwenChatRequestUnitViaSemanticLLM,
    RequestUnitViaSemanticPipeline,
    build_request_unit_via_semantic_llm,
)
from model_request_extract_llm.request_unit_via_semantic.pipeline import RequestUnitViaSemanticPipelineConfig


class StaticSemanticLLM:
    def extract_request_semantic_block(self, raw_text: str) -> RequestSemanticBlock:
        return RequestSemanticBlock(
            semantic_units=[
                RequestSemanticUnit(
                    text_source="请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义。",
                    actions=["澄清图3的图注"],
                    targets=["图3的图注"],
                    locations=["图3"],
                    reasons=["目前读者很难看出三条曲线分别对应什么含义"],
                    others=None,
                )
            ]
        )


class StaticComposerLLM(BaseRequestUnitViaSemanticLLM):
    def compose_request_units(self, raw_text: str, semantic_block: RequestSemanticBlock):
        return [
            CoreRequestUnit(
                request_text="请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义。",
                target=RequestTarget(
                    text_source="图3的图注",
                    target_explicit="图3",
                    target_resolved="图3",
                    aspect_text="图注",
                ),
                action=RequestAction(
                    text_source="请澄清图3的图注",
                    suggestion_text="请澄清图3的图注",
                    operations=["rewrite", "add"],
                ),
                location=RequestLocation(
                    text_source="图3",
                    location_explicit=["图3"],
                    location_resolved=["图3"],
                ),
                reasons=["目前读者很难看出三条曲线分别对应什么含义"],
            )
        ]


class FakeResponsesClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return type("FakeResponse", (), {"output_parsed": self.payload})()


class FakeOpenAIClient:
    def __init__(self, payload):
        self.responses = FakeResponsesClient(payload)


class FakeChatCompletions:
    def __init__(self, content: str):
        self._content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = type("Message", (), {"content": self._content})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice]})()


class FakeChatClient:
    def __init__(self, content: str):
        self.chat_completions = FakeChatCompletions(content)
        self.chat = type("Chat", (), {"completions": self.chat_completions})()


def test_request_unit_via_semantic_pipeline_runs_two_stage_flow():
    pipeline = RequestUnitViaSemanticPipeline(
        semantic_llm=StaticSemanticLLM(),
        request_unit_llm=StaticComposerLLM(),
    )

    result = pipeline.run_with_intermediate("ignored")

    assert len(result.request_semantic_block.semantic_units) == 1
    assert len(result.request_units) == 1
    assert result.request_units[0].target.target_explicit == "图3"
    assert result.request_units[0].target.target_resolved is None
    assert result.request_units[0].action.operations == ["rewrite", "add"]


def test_request_unit_via_semantic_pipeline_returns_empty_units_when_semantic_stage_empty():
    pipeline = RequestUnitViaSemanticPipeline(
        semantic_llm=PromptReadyRequestSemanticBlockLLMStub(),
        request_unit_llm=StaticComposerLLM(),
        config=RequestUnitViaSemanticPipelineConfig(),
    )

    result = pipeline.run_with_intermediate("ignored")

    assert result.request_units == []


def test_openai_request_unit_via_semantic_maps_structured_output():
    batch = RequestUnitExtractionBatch(
        request_units=[
            RequestUnitExtractionPayload(
                request_text="请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义",
                target=RequestTargetPayload(
                    text_source="图3的图注",
                    target_explicit="图3",
                    target_resolved=None,
                    aspect_text="图注",
                ),
                action=RequestActionPayload(
                    text_source="请澄清图3的图注",
                    suggestion_text="请澄清图3的图注",
                    operations=["rewrite", "add"],
                ),
                location=RequestLocationPayload(
                    text_source="图3",
                    location_explicit=["图3"],
                    location_resolved=["图3"],
                ),
                reasons=["目前读者很难看出三条曲线分别对应什么含义"],
            )
        ]
    )
    client = FakeOpenAIClient(batch)
    llm = OpenAIRequestUnitViaSemanticLLM(client=client)
    semantic_block = RequestSemanticBlock(
        semantic_units=[
            RequestSemanticUnit(
                text_source="请澄清图3的图注，目前读者很难看出三条曲线分别对应什么含义。",
                actions=["澄清图3的图注"],
                targets=["图3的图注"],
                locations=["图3"],
                reasons=["目前读者很难看出三条曲线分别对应什么含义"],
                others=None,
            )
        ]
    )

    request_units = llm.compose_request_units("raw", semantic_block)

    assert len(request_units) == 1
    assert request_units[0].action.operations == ["rewrite", "add"]
    assert "requestSsemanticBlock" in client.responses.calls[0]["input"][1]["content"]


def test_qwen_request_unit_via_semantic_parses_json_object_response():
    client = FakeChatClient(
        """
        {
          "request_units": [
            {
              "request_text": "将局限性讨论移到结论之前",
              "target": {
                "text_source": "局限性讨论",
                "target_explicit": "局限性讨论",
                "target_resolved": null,
                "aspect_text": "位置安排"
              },
              "action": {
                "text_source": "将局限性讨论移到结论之前",
                "suggestion_text": "建议将局限性讨论移到结论之前",
                "operations": ["move"]
              },
              "location": {
                "text_source": "结论之前",
                "location_explicit": null,
                "location_resolved": ["结论之前"]
              },
              "reasons": null
            }
          ]
        }
        """
    )
    llm = QwenChatRequestUnitViaSemanticLLM(client=client)
    semantic_block = RequestSemanticBlock(
        semantic_units=[
            RequestSemanticUnit(
                text_source="建议将局限性讨论移到结论之前，并单独成段。",
                actions=["将局限性讨论移到结论之前", "将局限性讨论单独成段"],
                targets=["局限性讨论"],
                locations=["结论之前"],
                reasons=None,
                others=None,
            )
        ]
    )

    request_units = llm.compose_request_units("raw", semantic_block)

    assert len(request_units) == 1
    assert request_units[0].action.operations == ["move"]
    assert client.chat_completions.calls[0]["response_format"] == {"type": "json_object"}


def test_build_request_unit_via_semantic_llm_supports_qwen_and_openai_switching(monkeypatch):
    monkeypatch.setattr(composer_module, "_build_openai_client", lambda **kwargs: object())

    qwen_llm = build_request_unit_via_semantic_llm(RequestExtractLLMProviderConfig(provider="qwen_chat"))
    openai_llm = build_request_unit_via_semantic_llm(RequestExtractLLMProviderConfig(provider="openai_responses"))

    assert isinstance(qwen_llm, QwenChatRequestUnitViaSemanticLLM)
    assert isinstance(openai_llm, OpenAIRequestUnitViaSemanticLLM)
