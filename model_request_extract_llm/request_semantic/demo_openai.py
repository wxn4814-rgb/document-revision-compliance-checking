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


DEFAULT_INPUT = Path(__file__).resolve().with_name("sample_request_comments.txt")


def parse_args(
    *,
    default_provider: str = "openai_responses",
    default_model: str = "gpt-5.4",
    description: str = "Run coarse requestSsemanticBlock extraction.",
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
    description: str = "Run coarse requestSsemanticBlock extraction.",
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
    llm_client = build_request_semantic_block_llm(
        RequestExtractLLMProviderConfig(
            provider=args.provider,
            model=args.model or None,
            api_key_env_var=args.api_key_env or None,
            base_url=args.base_url or None,
        )
    )
    block = llm_client.extract_request_semantic_block(review_text)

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
                for unit in block.semantic_units
            ]
        }
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"Input: {input_path}")
    print(f"Provider: {args.provider}")
    print(f"Model: {args.model or '<provider default>'}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
