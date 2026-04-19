from __future__ import annotations

"""CLI helper for converting RequestUnit JSON into VerificationPlan JSON."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_compliance_checking.to_retrival.verification_plan import (
    VerificationPlanBuilder,
    core_request_unit_from_payload,
    verification_plans_to_payload,
)


DEFAULT_INPUT = ROOT / "model_request_extract_llm" / "request_unit" / "result.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build VerificationPlans from extracted RequestUnits.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def load_request_units(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [core_request_unit_from_payload(item) for item in payload.get("request_units", [])]


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    if not input_path.exists():
        raise SystemExit(f"Input file does not exist: {input_path}")

    request_units = load_request_units(input_path)
    plans = VerificationPlanBuilder().build_batch(request_units)
    payload = verification_plans_to_payload(plans)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"Input: {input_path}")
    print(f"VerificationPlans: {len(plans)}")
    for plan in plans:
        print("=" * 100)
        print(f"plan_id: {plan.plan_id}")
        print(f"target: {plan.target_label or '-'} | aspect: {plan.aspect_text or '-'}")
        print(f"operations: {plan.operations}")
        print(f"candidate_diff_ops: {plan.evidence_requirement.candidate_edit_ops}")
        print(f"levels: {plan.evidence_requirement.preferred_alignment_levels}")
        print(f"modalities: {plan.evidence_requirement.candidate_modalities}")
        print(f"queries: {[query.query_text for query in plan.retrieval_queries]}")
        print(f"criteria: {[criterion.criterion_id for criterion in plan.verification_criteria]}")


if __name__ == "__main__":
    main()
