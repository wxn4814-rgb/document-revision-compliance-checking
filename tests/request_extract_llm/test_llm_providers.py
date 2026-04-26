from __future__ import annotations

from model_request_extract_llm.request_unit import (
    OpenAICompatibleChatRequestExtractLLM,
    OpenAIRequestExtractLLM,
    QwenChatRequestExtractLLM,
    RequestExtractLLMProviderConfig,
    build_request_extract_llm,
)
import model_request_extract_llm.request_unit.llm as llm_module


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


def test_qwen_request_extract_llm_parses_json_object_response():
    client = FakeChatClient(
        """
        {
          "request_units": [
            {
              "request_text": "Please clarify what Figure 1 means.",
              "target": {
                "text_source": "Figure 1 legend",
                "target_explicit": "Figure 1",
                "target_resolved": null,
                "aspect_text": "legend"
              },
              "action": {
                "text_source": "clarify",
                "suggestion_text": "please clarify",
                "operations": ["rewrite"]
              },
              "location": {
                "text_source": "Figure 1",
                "location_explicit": ["Figure 1"],
                "location_resolved": ["Figure 1"]
              },
              "reasons": ["readers cannot understand the legend"]
            }
          ]
        }
        """
    )
    llm = QwenChatRequestExtractLLM(client=client)

    request_units = llm.extract_request_units("ignored")

    assert len(request_units) == 1
    assert request_units[0].action.operations == ["rewrite"]
    assert request_units[0].action.suggestion_text == "please clarify"
    assert request_units[0].target.target_explicit == "Figure 1"
    assert request_units[0].target.target_resolved is None
    assert request_units[0].location.location_explicit == ["Figure 1"]
    assert request_units[0].location.location_resolved == ["Figure 1"]
    assert request_units[0].reasons == ["readers cannot understand the legend"]
    assert client.chat_completions.calls[0]["response_format"] == {"type": "json_object"}


def test_openai_compatible_chat_request_extract_llm_handles_fenced_json():
    client = FakeChatClient(
        """```json
        {
          "request_units": [
            {
              "request_text": "Add references to support the claim.",
              "target": {
                "text_source": "robustness claim",
                "target_explicit": null,
                "target_resolved": "robustness claim",
                "aspect_text": "evidence support"
              },
              "action": {
                "text_source": "Add references",
                "suggestion_text": null,
                "operations": ["add", "rewrite"]
              },
              "location": {
                "text_source": "discussion section",
                "location_explicit": null,
                "location_resolved": ["discussion section"]
              },
              "reasons": ["the claim currently lacks direct support"]
            }
          ]
        }
        ```"""
    )
    llm = OpenAICompatibleChatRequestExtractLLM(client=client)
    llm.config.base_url = "https://example.com/v1"

    request_units = llm.extract_request_units("ignored")

    assert len(request_units) == 1
    assert request_units[0].action.operations == ["add", "rewrite"]
    assert request_units[0].target.target_resolved == "robustness claim"
    assert request_units[0].location.location_resolved == ["discussion section"]
    assert request_units[0].reasons == ["the claim currently lacks direct support"]


def test_build_request_extract_llm_supports_qwen_and_openai_switching(monkeypatch):
    monkeypatch.setattr(llm_module, "_build_openai_client", lambda **kwargs: object())
    qwen_llm = build_request_extract_llm(RequestExtractLLMProviderConfig(provider="qwen_chat"))
    openai_llm = build_request_extract_llm(RequestExtractLLMProviderConfig(provider="openai_responses"))

    assert isinstance(qwen_llm, QwenChatRequestExtractLLM)
    assert isinstance(openai_llm, OpenAIRequestExtractLLM)


def test_request_unit_system_prompt_contains_target_atomicity_rules():
    prompt = llm_module._build_system_prompt()

    assert "每个 RequestUnit 只能保留一个核心 target" in prompt
    assert "核心主线" in prompt
    assert "字段边界" in prompt
    assert "原子性与拆分" in prompt
    assert "增加一节X，列举Y并讨论Z" in prompt
    assert "action 与 operations" in prompt
    assert "target 与 aspect" in prompt
    assert "target_explicit 优先抽可直接在 origin/revised 中对照核查的最小对象" in prompt
    assert "若后半句只是顺序约束或组织约束" in prompt
    assert "若后半句只是约束同一改写必须包含/保留某内容" in prompt
