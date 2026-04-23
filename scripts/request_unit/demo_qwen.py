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
from model_request_extract_llm.request_unit.serialization import request_units_to_payload, save_result_payload


DEFAULT_INPUT = ROOT / "data" / "request_unit" / "sample_request_comments.txt"
DEFAULT_RESULT_DIR = ROOT / "report" / "request_unit_extraction"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen-based RequestUnit extraction.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", default="qwen-plus")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help="Directory used to save each extraction result.",
    )
    parser.add_argument(
        "--no-save-result",
        action="store_true",
        help="Do not save the extraction result to disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    if not input_path.exists():
        raise SystemExit(f"Input file does not exist: {input_path}")

    review_text = input_path.read_text(encoding="utf-8")
    llm_client = build_request_extract_llm(
        RequestExtractLLMProviderConfig(
            provider="qwen_chat",
            model=args.model or None,
            api_key_env_var=args.api_key_env or None,
            base_url=args.base_url or None,
        )
    )
    request_units = RequestExtractLLMPipeline(llm_client=llm_client).run(review_text)
    payload = request_units_to_payload(request_units)
    result_path = None
    if not args.no_save_result:
        result_path = save_result_payload(payload, args.result_dir.resolve())

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        if result_path:
            print(f"Saved result: {result_path}", file=sys.stderr)
        return

    print(f"Input: {input_path}")
    print("Provider: qwen_chat")
    print(f"Model: {args.model or '<provider default>'}")
    if result_path:
        print(f"Saved result: {result_path}")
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
