from __future__ import annotations

import json
import os
import sys
import importlib
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model_compliance_checking.interactive_audit as interactive_audit_module

interactive_audit_module = importlib.reload(interactive_audit_module)
InteractiveAuditError = interactive_audit_module.InteractiveAuditError
InteractiveAuditConfig = interactive_audit_module.InteractiveAuditConfig
new_upload_session_dir = interactive_audit_module.new_upload_session_dir
run_document_compliance_audit = interactive_audit_module.run_document_compliance_audit

LOCAL_QWEN_KEYS_FILE = ROOT / "config" / "local_qwen_keys.json"
RAG_API_KEY_ENV = "RAG_DASHSCOPE_API_KEY"
REQUEST_EXTRACT_API_KEY_ENV = "DASHSCOPE_API_KEY"


def _load_local_qwen_api_key() -> str:
    if not LOCAL_QWEN_KEYS_FILE.exists():
        return ""
    try:
        payload = json.loads(LOCAL_QWEN_KEYS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    for key_name in ["rag_api_key", "dashscope_api_key", "api_key"]:
        value = str(payload.get(key_name) or "").strip()
        if value:
            return value
    return ""


def _inject_qwen_api_key(api_key: str) -> None:
    clean = api_key.strip()
    if not clean:
        return
    os.environ[RAG_API_KEY_ENV] = clean
    os.environ[REQUEST_EXTRACT_API_KEY_ENV] = clean


def _save_uploads(origin_file, revised_file) -> tuple[Path, Path]:
    session_dir = new_upload_session_dir()
    origin_path = session_dir / f"origin{_upload_suffix(origin_file)}"
    revised_path = session_dir / f"revised{_upload_suffix(revised_file)}"
    origin_path.write_bytes(origin_file.getbuffer())
    revised_path.write_bytes(revised_file.getbuffer())
    return origin_path, revised_path


def _upload_suffix(uploaded_file) -> str:
    suffix = Path(getattr(uploaded_file, "name", "")).suffix.lower()
    return suffix if suffix in {".docx", ".pdf"} else ".docx"


def _load_evidence_path_lookup(result: dict[str, Any]) -> dict[tuple[str, str], str]:
    reports = result.get("reports", {}) if isinstance(result, dict) else {}
    retrieved_file = reports.get("retrieved_evidence_units") if isinstance(reports, dict) else None
    if not retrieved_file:
        return {}

    path = Path(str(retrieved_file))
    if not path.exists():
        return {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    lookup: dict[tuple[str, str], str] = {}
    for request_item in payload.get("request_unit_evidence_units", []) or []:
        if not isinstance(request_item, dict):
            continue
        request_id = str(request_item.get("request_id") or "")
        for evidence in request_item.get("evidence_units", []) or []:
            if not isinstance(evidence, dict):
                continue
            evidence_id = str(evidence.get("evidence_id") or "")
            evidence_path = _format_evidence_path(evidence.get("old_path"), evidence.get("new_path"))
            if not evidence_id or not evidence_path:
                continue
            lookup[(request_id, evidence_id)] = evidence_path
            lookup.setdefault(("", evidence_id), evidence_path)
    return lookup


def _format_evidence_path(old_path: object, new_path: object) -> str:
    old_parts = _path_parts(old_path)
    new_parts = _path_parts(new_path)
    if old_parts and new_parts and old_parts != new_parts:
        return f"old: {' / '.join(old_parts)} | new: {' / '.join(new_parts)}"
    parts = new_parts or old_parts
    return " > ".join(parts)


def _path_parts(value: object) -> list[str]:
    if isinstance(value, list):
        items = value
    elif isinstance(value, tuple):
        items = list(value)
    else:
        items = [value] if value else []
    return [str(item).strip() for item in items if str(item or "").strip()]


def _ru_reviews_with_evidence_paths(
    ru_reviews: list[dict[str, Any]],
    evidence_paths: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    enriched_reviews: list[dict[str, Any]] = []
    for review in ru_reviews:
        if not isinstance(review, dict):
            enriched_reviews.append(review)
            continue

        request_id = str(review.get("request_id") or "")
        enriched_review = dict(review)
        evidence_items: list[Any] = []
        for evidence in review.get("evidence", []) or []:
            if not isinstance(evidence, dict):
                evidence_items.append(evidence)
                continue

            evidence_id = str(evidence.get("evidence_id") or "")
            evidence_path = evidence_paths.get((request_id, evidence_id)) or evidence_paths.get(("", evidence_id))
            enriched_evidence: dict[str, Any] = {}
            for key, value in evidence.items():
                enriched_evidence[key] = value
                if key == "evidence_id" and evidence_path:
                    enriched_evidence["path"] = evidence_path
            evidence_items.append(enriched_evidence)
        enriched_review["evidence"] = evidence_items
        enriched_reviews.append(enriched_review)
    return enriched_reviews


def main() -> None:
    st.set_page_config(page_title="Document Compliance Audit", layout="wide")
    st.title("Document Compliance Audit")
    st.caption("Upload origin/revised documents in DOCX or PDF format and one RequestComment. The pipeline reuses cached artifacts for the same inputs.")

    local_api_key = _load_local_qwen_api_key()
    with st.sidebar:
        st.subheader("Runtime")
        if local_api_key:
            st.success("Qwen API Key loaded from local config.")
            api_key = local_api_key
        else:
            st.warning("No local Qwen API Key found. Enter one for this session.")
            api_key = st.text_input(
                "Qwen API Key",
                type="password",
                help="Only used for the current run. It is injected into process env and is not written to report files.",
            )
        force = st.checkbox("Force rerun", value=False)
        timeout_seconds = st.number_input("Qwen timeout seconds", min_value=15, max_value=300, value=90, step=15)
        retry_attempts = st.number_input("Qwen business retries", min_value=1, max_value=6, value=3, step=1)
        sdk_retries = st.number_input("Qwen SDK retries", min_value=0, max_value=3, value=1, step=1)
        final_evidence_limit = st.number_input("Final evidence limit", min_value=3, max_value=20, value=12, step=1)
        request_comment_line_mode = st.checkbox(
            "Each non-empty line is an independent request",
            value=True,
        )

    origin_file = st.file_uploader("origin document", type=["docx", "pdf"])
    revised_file = st.file_uploader("revised document", type=["docx", "pdf"])
    request_comment = st.text_area("RequestComment", height=180)

    if not st.button("Run Audit", type="primary"):
        return
    if origin_file is None or revised_file is None:
        st.error("Upload both origin and revised documents.")
        return
    if not request_comment.strip():
        st.error("RequestComment must not be empty.")
        return

    origin_path, revised_path = _save_uploads(origin_file, revised_file)
    _inject_qwen_api_key(api_key)
    config = InteractiveAuditConfig(
        force=force,
        qwen_timeout_seconds=float(timeout_seconds),
        qwen_retry_attempts=int(retry_attempts),
        qwen_max_retries=int(sdk_retries),
        final_evidence_limit=int(final_evidence_limit),
        request_comment_line_mode=bool(request_comment_line_mode),
    )
    try:
        with st.spinner("Running audit..."):
            result = run_document_compliance_audit(
                origin_docx=origin_path,
                revised_docx=revised_path,
                request_comment=request_comment,
                config=config,
            )
    except InteractiveAuditError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.exception(exc)
        return

    st.success(f"Audit finished. Output: {result['output_dir']}")
    evidence_paths = _load_evidence_path_lookup(result)
    ru_reviews = result.get("ru_reviews", [])
    display_ru_reviews = _ru_reviews_with_evidence_paths(ru_reviews, evidence_paths) if isinstance(ru_reviews, list) else ru_reviews
    display_result = dict(result)
    display_result["ru_reviews"] = display_ru_reviews

    timings = result.get("summary", {}).get("timings", {}) or {}
    total_seconds = float(timings.get("total_seconds", 0.0) or 0.0)
    st.metric("Total runtime", f"{total_seconds:.2f}s")
    st.subheader("Summary")
    st.json(result["summary"])

    st.subheader("Comment Result")
    st.json(result.get("comment_reviews", []))

    st.subheader("RU Results")
    st.json(display_ru_reviews)

    result_text = json.dumps(display_result, ensure_ascii=False, indent=2)
    st.download_button(
        "Download audit_result.json",
        data=result_text,
        file_name="audit_result.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
