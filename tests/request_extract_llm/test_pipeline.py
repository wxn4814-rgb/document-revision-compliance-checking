from __future__ import annotations

from model_request_extract_llm.request_unit import (
    BaseRequestExtractLLM,
    OpenAIRequestExtractLLM,
    RequestAction,
    RequestExtractLLMConfig,
    RequestExtractLLMPipeline,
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


class StaticRequestExtractLLM(BaseRequestExtractLLM):
    def extract_request_units(self, raw_text: str):
        return [
            CoreRequestUnit(
                request_text="Please clarify what Figure 1 means.",
                target=RequestTarget(
                    text_source="Figure 1 legend",
                    target_explicit="Figure 1",
                    target_resolved="Figure 1",
                    aspect_text="legend",
                ),
                action=RequestAction(
                    text_source="clarify",
                    suggestion_text="please clarify",
                    operations=["rewrite"],
                ),
                location=RequestLocation(
                    text_source="Figure 1",
                    location_explicit=["Figure 1"],
                    location_resolved=["Figure 1"],
                ),
                reasons=["readers cannot tell what Figure 1 means"],
            )
        ]


class FakeResponsesClient:
    def __init__(self, batch):
        self.batch = batch
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return type("FakeResponse", (), {"output_parsed": self.batch})()


class FakeOpenAIClient:
    def __init__(self, batch):
        self.responses = FakeResponsesClient(batch)


def test_request_extract_llm_pipeline_without_backend_returns_only_trace_when_no_llm_output():
    spans, request_units = RequestExtractLLMPipeline().run_with_trace("请补充图1的图例说明。")

    assert spans == ["请补充图1的图例说明"]
    assert request_units == []


def test_request_extract_llm_pipeline_can_disable_trace_fallback():
    spans, request_units = RequestExtractLLMPipeline(
        config=RequestExtractLLMConfig(use_parser_fallback=False)
    ).run_with_trace("请补充图1的图例说明。")

    assert spans == []
    assert request_units == []


def test_request_extract_llm_pipeline_normalizes_llm_output():
    spans, request_units = RequestExtractLLMPipeline(llm_client=StaticRequestExtractLLM()).run_with_trace("ignored")

    assert spans == []
    assert len(request_units) == 1

    request_unit = request_units[0]
    assert request_unit.request_text == "Please clarify what Figure 1 means."
    assert request_unit.action.operations == ["rewrite"]
    assert request_unit.action.suggestion_text == "please clarify"
    assert request_unit.target.target_explicit == "Figure 1"
    assert request_unit.target.target_resolved is None
    assert request_unit.target.aspect_text == "legend"
    assert request_unit.location.location_explicit == ["Figure 1"]
    assert request_unit.location.location_resolved == ["Figure 1"]
    assert request_unit.reasons == ["readers cannot tell what Figure 1 means"]


def test_openai_request_extract_llm_maps_structured_output():
    batch = RequestUnitExtractionBatch(
        request_units=[
            RequestUnitExtractionPayload(
                request_text="Please add a legend for Figure 1.",
                target=RequestTargetPayload(
                    text_source="Figure 1 legend",
                    target_explicit="Figure 1",
                    target_resolved=None,
                    aspect_text="legend",
                ),
                action=RequestActionPayload(
                    text_source="Please add",
                    suggestion_text="Please add",
                    operations=["add", "rewrite"],
                ),
                location=RequestLocationPayload(
                    text_source="Figure 1",
                    location_explicit=["Figure 1"],
                    location_resolved=["Figure 1"],
                ),
                reasons=["readers need the missing legend"],
            )
        ]
    )
    client = FakeOpenAIClient(batch)
    llm = OpenAIRequestExtractLLM(client=client)

    request_units = llm.extract_request_units("ignored")

    assert len(request_units) == 1
    request_unit = request_units[0]
    assert request_unit.request_text == "Please add a legend for Figure 1."
    assert request_unit.action.operations == ["add", "rewrite"]
    assert request_unit.action.suggestion_text == "Please add"
    assert request_unit.target.target_explicit == "Figure 1"
    assert request_unit.target.target_resolved is None
    assert request_unit.location.location_explicit == ["Figure 1"]
    assert request_unit.location.location_resolved == ["Figure 1"]
    assert request_unit.reasons == ["readers need the missing legend"]
    assert client.responses.calls


def test_request_extract_llm_pipeline_preserves_llm_action_candidates():
    class RewriteLLM(BaseRequestExtractLLM):
        def extract_request_units(self, raw_text: str):
            return [
                CoreRequestUnit(
                    request_text="Please clarify what Figure 1 means.",
                    target=RequestTarget(
                        text_source="Figure 1 legend",
                        target_explicit="Figure 1",
                        target_resolved="Figure 1",
                        aspect_text="legend",
                    ),
                    action=RequestAction(
                        text_source="clarify",
                        suggestion_text=None,
                        operations=["rewrite", "add"],
                    ),
                location=RequestLocation(
                    text_source="Figure 1",
                    location_explicit=["Figure 1"],
                    location_resolved=["Figure 1"],
                ),
                reasons=["readers still cannot interpret the legend"],
            )
        ]

    spans, request_units = RequestExtractLLMPipeline(llm_client=RewriteLLM()).run_with_trace("ignored")

    assert spans == []
    assert len(request_units) == 1
    assert request_units[0].action.operations == ["rewrite", "add"]
    assert request_units[0].location.location_explicit == ["Figure 1"]
    assert request_units[0].reasons == ["readers still cannot interpret the legend"]


def test_openai_request_extract_llm_filters_empty_payloads_and_sets_temperature():
    batch = RequestUnitExtractionBatch(
        request_units=[
            RequestUnitExtractionPayload(),
            RequestUnitExtractionPayload(
                request_text="Please add a legend for Figure 1.",
                target=RequestTargetPayload(
                    text_source="Figure 1 legend",
                    target_explicit="Figure 1",
                    target_resolved=None,
                    aspect_text="legend",
                ),
                action=RequestActionPayload(
                    text_source="Please add",
                    suggestion_text="Please add",
                    operations=["add"],
                ),
                location=RequestLocationPayload(
                    text_source="Figure 1",
                    location_explicit=["Figure 1"],
                    location_resolved=["Figure 1"],
                ),
                reasons=["the legend is missing"],
            ),
        ]
    )
    client = FakeOpenAIClient(batch)
    llm = OpenAIRequestExtractLLM(client=client)

    request_units = llm.extract_request_units("ignored")

    assert len(request_units) == 1
    assert request_units[0].action.operations == ["add"]
    assert client.responses.calls[0]["temperature"] == 0.0
