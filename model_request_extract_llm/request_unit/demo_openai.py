from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_request_extract_llm.request_unit import (
    RequestExtractLLMProviderConfig,
    RequestExtractLLMPipeline,
    build_request_extract_llm,
)


DEFAULT_INPUT = Path(__file__).resolve().with_name("sample_request_comments.txt")


def parse_args(
    *,
    default_provider: str = "openai_responses",
    default_model: str = "gpt-5.4",
    description: str = "Run direct LLM-based RequestUnit extraction with the OpenAI Responses backend.",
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


def main(
    *,
    default_provider: str = "openai_responses",
    default_model: str = "gpt-5.4",
    description: str = "Run direct LLM-based RequestUnit extraction with the OpenAI Responses backend.",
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
    # Provider selection is isolated here so the rest of the demo only sees one extractor interface.
    llm_client = build_request_extract_llm(
        RequestExtractLLMProviderConfig(
            provider=args.provider,
            model=args.model or None,
            api_key_env_var=args.api_key_env or None,
            base_url=args.base_url or None,
        )
    )
    pipeline = RequestExtractLLMPipeline(llm_client=llm_client)
    request_units = pipeline.run(review_text)

    if args.json:
        # The JSON branch mirrors the internal schema so downstream scripts can pipe it directly.
        print(
            json.dumps(
                {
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
                        for request_unit in request_units
                    ]
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    print(f"Input: {input_path}")
    print(f"Provider: {args.provider}")
    print(f"Model: {args.model or '<provider default>'}")
    print(f"RequestUnits: {len(request_units)}")
    for request_unit in request_units:
        print("=" * 100)
        print(f"request_text: {request_unit.request_text}")
        print(
            "action: "
            f"operations={request_unit.action.operations} | "
            f"source={request_unit.action.text_source or '-'} | "
            f"suggestion={request_unit.action.suggestion_text or '-'}"
        )
        print(
            "target: "
            f"source={request_unit.target.text_source or '-'} | "
            f"explicit={request_unit.target.target_explicit or '-'} | "
            f"resolved={request_unit.target.target_resolved or '-'} | "
            f"aspect={request_unit.target.aspect_text or '-'}"
        )
        print(
            "location: "
            f"source={request_unit.location.text_source or '-'} | "
            f"explicit={request_unit.location.location_explicit or '-'} | "
            f"resolved={request_unit.location.location_resolved or '-'}"
        )
        print(f"reasons: {request_unit.reasons or '-'}")


if __name__ == "__main__":
    main()
