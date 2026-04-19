from __future__ import annotations

import model_request_extract_llm.request_semantic.llm as semantic_block_module
from model_request_extract_llm.request_semantic import (
    OpenAIRequestSemanticBlockLLM,
    QwenChatRequestSemanticBlockLLM,
    RequestSemanticBlock,
    RequestSemanticUnit,
    build_request_semantic_block_llm,
)
from model_request_extract_llm.request_semantic.llm import (
    PromptReadyRequestSemanticBlockLLMStub,
    RequestSemanticBlockEnvelope,
    RequestSemanticBlockPayload,
    RequestSemanticUnitPayload,
)
from model_request_extract_llm.request_unit import RequestExtractLLMProviderConfig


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


def test_request_semantic_block_stub_normalizes_units():
    llm = PromptReadyRequestSemanticBlockLLMStub(
        prepared_block=RequestSemanticBlock(
            semantic_units=[
                RequestSemanticUnit(
                    text_source="  Add a preprocessing table.  ",
                    actions=[" Add a preprocessing table ", "Add a preprocessing table"],
                    targets=["review dataset metadata"],
                    locations=["Section 3.2", "Section 3.2"],
                    reasons=["ensure reproducibility"],
                    others=["uses an e-commerce review dataset"],
                )
            ]
        )
    )

    block = llm.extract_request_semantic_block("ignored")

    assert len(block.semantic_units) == 1
    unit = block.semantic_units[0]
    assert unit.text_source == "Add a preprocessing table."
    assert unit.actions == ["Add a preprocessing table"]
    assert unit.locations == ["Section 3.2"]


def test_openai_request_semantic_block_maps_structured_output():
    payload = RequestSemanticBlockEnvelope(
        requestSsemanticBlock=RequestSemanticBlockPayload(
            semantic_units=[
                RequestSemanticUnitPayload(
                    text_source="Section 3.2 does not explain the preprocessing choices. Add a preprocessing table.",
                    actions=["Add a preprocessing table"],
                    targets=["preprocessing choices"],
                    locations=["Section 3.2"],
                    reasons=["the current description is incomplete", "reproducibility is unclear"],
                    others=["the paper uses an e-commerce review dataset"],
                )
            ]
        )
    )
    client = FakeOpenAIClient(payload)
    llm = OpenAIRequestSemanticBlockLLM(client=client)

    block = llm.extract_request_semantic_block("ignored")

    assert len(block.semantic_units) == 1
    unit = block.semantic_units[0]
    assert unit.text_source == "Section 3.2 does not explain the preprocessing choices. Add a preprocessing table."
    assert unit.actions == ["Add a preprocessing table"]
    assert unit.targets == ["preprocessing choices"]
    assert unit.locations == ["Section 3.2"]
    assert unit.reasons == ["the current description is incomplete", "reproducibility is unclear"]
    assert unit.others == ["the paper uses an e-commerce review dataset"]
    assert client.responses.calls


def test_qwen_request_semantic_block_parses_json_object_response():
    client = FakeChatClient(
        """
        {
          "requestSsemanticBlock": {
            "semantic_units": [
              {
                "text_source": "The caption of Figure 2 is unclear and readers cannot map colors to settings.",
                "actions": ["Clarify the caption of Figure 2"],
                "targets": ["caption of Figure 2"],
                "locations": ["Figure 2"],
                "reasons": ["readers cannot map colors to settings"],
                "others": null
              }
            ]
          }
        }
        """
    )
    llm = QwenChatRequestSemanticBlockLLM(client=client)

    block = llm.extract_request_semantic_block("ignored")

    assert len(block.semantic_units) == 1
    unit = block.semantic_units[0]
    assert unit.actions == ["Clarify the caption of Figure 2"]
    assert unit.targets == ["caption of Figure 2"]
    assert unit.locations == ["Figure 2"]
    assert unit.reasons == ["readers cannot map colors to settings"]
    assert client.chat_completions.calls[0]["response_format"] == {"type": "json_object"}


def test_build_request_semantic_block_llm_supports_qwen_and_openai_switching(monkeypatch):
    monkeypatch.setattr(semantic_block_module, "_build_openai_client", lambda **kwargs: object())

    qwen_llm = build_request_semantic_block_llm(RequestExtractLLMProviderConfig(provider="qwen_chat"))
    openai_llm = build_request_semantic_block_llm(RequestExtractLLMProviderConfig(provider="openai_responses"))

    assert isinstance(qwen_llm, QwenChatRequestSemanticBlockLLM)
    assert isinstance(openai_llm, OpenAIRequestSemanticBlockLLM)
