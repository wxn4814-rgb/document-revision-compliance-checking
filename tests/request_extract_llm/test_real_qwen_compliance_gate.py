from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

import pytest

from model_compliance_checking.compliance_gate import (
    QwenCommentComplianceGate,
    QwenCommentComplianceGateConfig,
    QwenComplianceGate,
    QwenComplianceGateConfig,
    build_comment_compliance_inputs,
    build_comment_compliance_review_report,
    build_compliance_review_report,
    load_relevant_evidence_sets,
    load_request_unit_records,
    load_request_units_with_ids,
)


ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = ROOT / "report" / "qwen_docx_rag_test"
LOCAL_QWEN_KEYS_FILE = ROOT / "config" / "local_qwen_keys.json"
DEFAULT_RETRIEVED_EVIDENCE_FILE = (
    ROOT
    / "report"
    / "qwen_docx_rag_test"
    / "20260429-123314-7d834969-ru-gold-rag"
    / "retrieved_evidence_units.json"
)

RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"
PROXY_ENV_NAMES = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]
FAST_FAIL_TIMEOUT_SECONDS = "120"
FAST_FAIL_MAX_RETRIES = "2"


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]


def _load_local_qwen_config() -> None:
    if not LOCAL_QWEN_KEYS_FILE.exists():
        return
    payload = json.loads(LOCAL_QWEN_KEYS_FILE.read_text(encoding="utf-8"))
    rag_key = str(payload.get("rag_api_key") or "").strip()
    if rag_key:
        os.environ.setdefault(RAG_API_KEY_ENV, rag_key)


def _configure_real_qwen_env() -> None:
    os.environ.setdefault("RAG_QWEN_TIMEOUT_SECONDS", FAST_FAIL_TIMEOUT_SECONDS)
    os.environ.setdefault("RAG_QWEN_MAX_RETRIES", FAST_FAIL_MAX_RETRIES)
    os.environ.setdefault("DOC_COMPARE_OPENAI_TIMEOUT_SECONDS", FAST_FAIL_TIMEOUT_SECONDS)
    os.environ.setdefault("DOC_COMPARE_OPENAI_MAX_RETRIES", FAST_FAIL_MAX_RETRIES)
    cleared = _clear_broken_local_proxy_env()
    if cleared:
        print(f"Cleared broken proxy envs: {cleared}")


def _clear_broken_local_proxy_env() -> list[str]:
    cleared: list[str] = []
    for name in PROXY_ENV_NAMES:
        value = os.getenv(name, "").strip()
        if value.lower().rstrip("/") in {
            "http://127.0.0.1:9",
            "https://127.0.0.1:9",
            "http://localhost:9",
            "https://localhost:9",
        }:
            os.environ.pop(name, None)
            try:
                os.unsetenv(name)
            except Exception:
                pass
            cleared.append(name)
    return cleared


def _assert_qwen_chat_preflight() -> None:
    try:
        from openai import OpenAI
    except ImportError as exc:
        pytest.fail(f"Qwen compliance preflight failed: openai package missing: {exc}")

    api_key = os.getenv(RAG_API_KEY_ENV, "").strip()
    if not api_key:
        pytest.skip(f"Missing Qwen API key env var: {RAG_API_KEY_ENV}")

    base_url = os.getenv("RAG_QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = os.getenv("RAG_COMPLIANCE_QWEN_MODEL", "qwen-plus")
    timeout_seconds = float(os.getenv("RAG_QWEN_TIMEOUT_SECONDS", FAST_FAIL_TIMEOUT_SECONDS))
    max_retries = int(os.getenv("RAG_QWEN_MAX_RETRIES", FAST_FAIL_MAX_RETRIES))
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_seconds,
        max_retries=max_retries,
    )
    print(
        f"Qwen compliance preflight start: base_url={base_url} model={model} "
        f"timeout={timeout_seconds}s max_retries={max_retries}"
    )
    last_exc: Exception | None = None
    for attempt in range(1, 3):
        try:
            client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Return valid JSON."},
                    {"role": "user", "content": "{\"ping\": true}"},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            print("Qwen compliance preflight ok.")
            return
        except Exception as exc:
            last_exc = exc
            if attempt < 2 and _is_qwen_runtime_network_error(exc):
                print(f"Qwen compliance preflight retry {attempt}/2 due to {type(exc).__name__}: {exc}")
                sleep(2.0)
                continue
            pytest.fail(f"Qwen compliance preflight failed. {type(exc).__name__}: {exc}")
    pytest.fail(f"Qwen compliance preflight failed. {type(last_exc).__name__}: {last_exc}")


def _retrieved_evidence_file() -> Path:
    value = os.getenv("DOC_COMPARE_COMPLIANCE_RETRIEVED_FILE", "").strip().strip('"')
    return Path(value).resolve() if value else DEFAULT_RETRIEVED_EVIDENCE_FILE


def _requested_ids() -> set[str]:
    raw = os.getenv("DOC_COMPARE_COMPLIANCE_REQUEST_IDS", "").strip()
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_qwen_runtime_network_error(exc: Exception) -> bool:
    text = " ".join([type(exc).__name__, str(exc)]).lower()
    return any(
        marker in text
        for marker in [
            "timeout",
            "timed out",
            "connection error",
            "connecterror",
            "connecttimeout",
            "readtimeout",
            "remoteprotocolerror",
            "apitimeouterror",
            "apiconnectionerror",
        ]
    )


class TestRealQwenComplianceGate:
    def test_real_qwen_ru_and_comment_compliance_gate_outputs(self) -> None:
        total_start = perf_counter()
        _load_local_qwen_config()
        _configure_real_qwen_env()
        _assert_qwen_chat_preflight()

        retrieved_file = _retrieved_evidence_file()
        if not retrieved_file.exists():
            pytest.fail(f"Retrieved evidence file does not exist: {retrieved_file}")
        retrieved_payload = json.loads(retrieved_file.read_text(encoding="utf-8"))
        request_units_file = Path(retrieved_payload.get("source", {}).get("request_units_file", "")).resolve()
        if not request_units_file.exists():
            pytest.fail(f"Request units file does not exist: {request_units_file}")

        step_start = perf_counter()
        request_units = dict(load_request_units_with_ids(request_units_file))
        relevant_sets = load_relevant_evidence_sets(retrieved_file)
        records = load_request_unit_records(request_units_file)
        load_inputs_seconds = perf_counter() - step_start

        requested_ids = _requested_ids()
        if requested_ids:
            relevant_sets = [item for item in relevant_sets if item.request_id in requested_ids]
            records = [record for record in records if record.request_id in requested_ids]
        if not relevant_sets:
            pytest.fail("No relevant evidence sets available for compliance-gate evaluation.")

        output_dir = REPORT_ROOT / f"{_run_id()}-real-compliance-gate"
        gate_retry_attempts = int(os.getenv("DOC_COMPARE_COMPLIANCE_GATE_RETRY_ATTEMPTS", "4"))
        gate_retry_sleep_seconds = float(os.getenv("DOC_COMPARE_COMPLIANCE_GATE_RETRY_SLEEP_SECONDS", "5"))
        ru_gate = QwenComplianceGate(
            QwenComplianceGateConfig(
                qwen_retry_attempts=gate_retry_attempts,
                qwen_retry_sleep_seconds=gate_retry_sleep_seconds,
            )
        )
        step_start = perf_counter()
        ru_decisions = []
        for index, relevant_set in enumerate(relevant_sets, start=1):
            request_unit = request_units.get(relevant_set.request_id)
            if request_unit is None:
                pytest.fail(f"Missing RequestUnit for relevant evidence set: {relevant_set.request_id}")
            print(f"Running real RU compliance {index}/{len(relevant_sets)}: request_id={relevant_set.request_id}")
            try:
                ru_decisions.append(ru_gate.evaluate(request_unit, relevant_set, request_id=relevant_set.request_id))
            except Exception as exc:
                if _is_qwen_runtime_network_error(exc):
                    pytest.fail(
                        "Qwen runtime failed during RU compliance evaluation. "
                        f"request_id={relevant_set.request_id} error={type(exc).__name__}: {exc}"
                    )
                raise
        ru_gate_seconds = perf_counter() - step_start

        sleep(float(os.getenv("DOC_COMPARE_COMPLIANCE_STAGE_SLEEP_SECONDS", "2")))
        step_start = perf_counter()
        comment_inputs = build_comment_compliance_inputs(records, ru_decisions)
        comment_gate = QwenCommentComplianceGate(
            QwenCommentComplianceGateConfig(
                qwen_retry_attempts=gate_retry_attempts,
                qwen_retry_sleep_seconds=gate_retry_sleep_seconds,
            )
        )
        comment_decisions = []
        for index, item in enumerate(comment_inputs, start=1):
            print(f"Running real Comment compliance {index}/{len(comment_inputs)}: comment_id={item.comment_id}")
            try:
                comment_decisions.append(comment_gate.evaluate(item))
            except Exception as exc:
                if _is_qwen_runtime_network_error(exc):
                    pytest.fail(
                        "Qwen runtime failed during Comment compliance evaluation. "
                        f"comment_id={item.comment_id} error={type(exc).__name__}: {exc}"
                    )
                raise
        comment_gate_seconds = perf_counter() - step_start

        ru_report = build_compliance_review_report(
            ru_decisions,
            source={
                "retrieved_evidence_file": str(retrieved_file),
                "request_units_file": str(request_units_file),
            },
        )
        comment_report = build_comment_compliance_review_report(
            comment_decisions,
            source={
                "retrieved_evidence_file": str(retrieved_file),
                "request_units_file": str(request_units_file),
            },
        )
        summary = {
            "source": {
                "retrieved_evidence_file": str(retrieved_file),
                "request_units_file": str(request_units_file),
            },
            "counts": {
                "ru_decisions": len(ru_decisions),
                "comment_decisions": len(comment_decisions),
            },
            "ru_summary": ru_report["summary"],
            "comment_summary": comment_report["summary"],
            "timings": {
                "load_inputs_seconds": round(load_inputs_seconds, 6),
                "ru_gate_seconds": round(ru_gate_seconds, 6),
                "comment_gate_seconds": round(comment_gate_seconds, 6),
                "total_test_seconds": round(perf_counter() - total_start, 6),
            },
        }

        _write_json(output_dir / "ru_compliance_reviews.json", ru_report)
        _write_json(output_dir / "comment_compliance_reviews.json", comment_report)
        _write_json(output_dir / "compliance_gate_summary.json", summary)

        print(f"\nReal compliance gate output: {output_dir}")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

        assert len(ru_decisions) == len(relevant_sets)
        assert len(comment_decisions) == len(comment_inputs)
        assert all(decision.verdict in {"complied", "partially_complied", "not_complied"} for decision in ru_decisions)
