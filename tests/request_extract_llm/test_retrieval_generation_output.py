from __future__ import annotations

import json
from pathlib import Path

from model_compliance_checking.to_retrival.index import EvidenceIndex
from model_compliance_checking.to_retrival.rag import HybridEvidenceRagRetriever


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_FILE = ROOT / "report" / "evidence_unit_test" / "evidence_units.json"
REQUEST_UNIT_RESULT_DIR = ROOT / "model_request_extract_llm" / "request_unit" / "result"
OUTPUT_DIR = ROOT / "report" / "rag_retrieval_test"
OUTPUT_FILE = OUTPUT_DIR / "rag_evidence_proof_sets.json"


def _latest_request_unit_result() -> Path:
    candidates = sorted(
        REQUEST_UNIT_RESULT_DIR.glob("result-*.txt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise AssertionError(f"No RequestUnit result files found in {REQUEST_UNIT_RESULT_DIR}")
    return candidates[0]


def test_generate_rag_evidence_proof_sets_from_request_units():
    assert EVIDENCE_FILE.exists(), f"Missing evidence file: {EVIDENCE_FILE}"
    request_unit_file = _latest_request_unit_result()

    evidence_index = EvidenceIndex.from_json_file(EVIDENCE_FILE)
    request_payload = json.loads(request_unit_file.read_text(encoding="utf-8"))
    request_units = list(request_payload.get("request_units", []))
    proof_sets = HybridEvidenceRagRetriever().retrieve_batch(request_units, evidence_index, limit=8)

    payload = {
        "source": {
            "evidence_file": str(EVIDENCE_FILE),
            "request_unit_file": str(request_unit_file),
            "retrieval_mode": "hybrid_request_unit_evidence_unit_rag",
        },
        "counts": {
            "evidence_units": len(evidence_index.evidence_units),
            "request_units": len(request_units),
            "evidence_proof_sets": len(proof_sets),
        },
        "evidence_proof_sets": [proof_set.to_dict() for proof_set in proof_sets],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRAG retrieval output: {OUTPUT_FILE}")

    assert evidence_index.evidence_units
    assert request_units
    assert len(proof_sets) == len(request_units)
    assert all(proof_set.candidates for proof_set in proof_sets)
    assert OUTPUT_FILE.exists()
