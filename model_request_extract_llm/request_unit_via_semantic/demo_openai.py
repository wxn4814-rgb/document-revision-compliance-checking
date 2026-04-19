from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_request_extract_llm.request_semantic import build_request_semantic_block_llm
from model_request_extract_llm.request_unit import RequestExtractLLMProviderConfig
from model_request_extract_llm.request_unit_via_semantic import (
    RequestUnitViaSemanticPipeline,
    build_request_unit_via_semantic_llm,
)


DEFAULT_INPUT = Path(__file__).resolve().with_name("sample_request_comments.txt")


def parse_args(
    *,
    default_provider: str = "openai_responses",
    default_model: str = "gpt-5.4",
    description: str = "Run two-stage request extraction: requestSsemanticBlock -> RequestUnit.",
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--provider",
        default=default_provider,
        choices=["qwen_chat", "openai_responses", "openai_compatible_chat"],
    )
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def _result_to_json_payload(result) -> dict:
    return {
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
                for unit in result.request_semantic_block.semantic_units
            ]
        },
        "request_units": [
            {
                "request_text": request_unit.request_text,
                "target": {
                    "text_source": request_unit.target.text_source,
                    "target_explicit": request_unit.target.target_explicit,
                    "target_resolved": request_unit.target.target_resolved,
                    "aspect_text": request_unit.target.aspect_text,
                },
                "action": {
                    "text_source": request_unit.action.text_source,
                    "suggestion_text": request_unit.action.suggestion_text,
                    "operations": request_unit.action.operations,
                },
                "location": {
                    "text_source": request_unit.location.text_source,
                    "location_explicit": request_unit.location.location_explicit,
                    "location_resolved": request_unit.location.location_resolved,
                },
                "reasons": request_unit.reasons,
            }
            for request_unit in result.request_units
        ],
    }


def main(
    *,
    default_provider: str = "openai_responses",
    default_model: str = "gpt-5.4",
    description: str = "Run two-stage request extraction: requestSsemanticBlock -> RequestUnit.",
) -> None:
    args = parse_args(
        default_provider=default_provider,
        default_model=default_model,
        description=description,
    )
    input_path = args.input.resolve()
    if not input_path.exists():
        raise SystemExit(f"Input file does not exist: {input_path}")

    review_text = input_path.read_text(encoding="utf-8")
    provider_config = RequestExtractLLMProviderConfig(
        provider=args.provider,
        model=args.model or None,
        api_key_env_var=args.api_key_env or None,
        base_url=args.base_url or None,
    )
    semantic_llm = build_request_semantic_block_llm(provider_config)
    request_unit_llm = build_request_unit_via_semantic_llm(provider_config)
    pipeline = RequestUnitViaSemanticPipeline(
        semantic_llm=semantic_llm,
        request_unit_llm=request_unit_llm,
    )
    result = pipeline.run_with_intermediate(review_text)
    payload = _result_to_json_payload(result)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"Input: {input_path}")
    print(f"Provider: {args.provider}")
    print(f"Model: {args.model or '<provider default>'}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
