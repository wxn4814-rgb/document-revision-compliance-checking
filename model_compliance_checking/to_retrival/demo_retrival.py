from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_compliance_checking.to_retrival.io import load_evidence_index, load_verification_plans, write_json
from model_compliance_checking.to_retrival.retriever import PlanEvidenceRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrieve revision evidences for VerificationPlans.")
    parser.add_argument("--plans", type=Path, required=True, help="JSON file containing verification_plans or request_units.")
    parser.add_argument(
        "--evidence",
        type=Path,
        required=True,
        help="JSON file containing either normalized evidences or raw revision alignment bundles.",
    )
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evidence_index = load_evidence_index(args.evidence.resolve())
    plans = load_verification_plans(args.plans.resolve())
    retriever = PlanEvidenceRetriever()
    results = retriever.retrieve_batch(plans, evidence_index, limit=args.limit)
    payload = {
        "evidence_count": len(evidence_index.evidences),
        "retrieval_results": [result.to_dict() for result in results],
    }

    if args.output:
        write_json(args.output.resolve(), payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"Evidence: {len(evidence_index.evidences)}")
    print(f"Plans: {len(plans)}")
    if args.output:
        print(f"Saved: {args.output.resolve()}")
    for result in results:
        print("=" * 100)
        print(f"plan_id: {result.plan_id}")
        for candidate in result.candidates[:3]:
            ev = candidate.evidence
            print(
                f"- {ev.evidence_id} score={candidate.score:.3f} "
                f"level={ev.alignment_level} modality={ev.modality} op={ev.edit_op}"
            )
            if ev.new_text:
                print(f"  NEW: {ev.new_text[:160]}")


if __name__ == "__main__":
    main()
