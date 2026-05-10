from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_compliance_checking.interactive_audit import (
    InteractiveAuditConfig,
    InteractiveAuditError,
    run_document_compliance_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the interactive document compliance audit pipeline from the command line."
    )
    parser.add_argument("--origin-docx", required=True, help="Path to the original .docx or .pdf file.")
    parser.add_argument("--revised-docx", required=True, help="Path to the revised .docx or .pdf file.")
    parser.add_argument("--request-comment", help="Raw request/comment text.")
    parser.add_argument("--request-comment-file", help="UTF-8 text file containing the request/comment.")
    parser.add_argument(
        "--request-comment-lines",
        action="store_true",
        help="Treat each non-empty line in request/comment text as an independent first-class comment.",
    )
    parser.add_argument("--output-root", default=None, help="Root directory for audit reports.")
    parser.add_argument("--force", action="store_true", help="Ignore existing cached run artifacts.")
    args = parser.parse_args()

    request_comment = args.request_comment or ""
    if args.request_comment_file:
        request_comment = Path(args.request_comment_file).read_text(encoding="utf-8")
    if not request_comment.strip():
        raise SystemExit("Provide --request-comment or --request-comment-file.")

    config = InteractiveAuditConfig(
        output_root=Path(args.output_root) if args.output_root else InteractiveAuditConfig.output_root,
        force=bool(args.force),
        request_comment_line_mode=bool(args.request_comment_lines),
    )
    try:
        result = run_document_compliance_audit(
            origin_docx=args.origin_docx,
            revised_docx=args.revised_docx,
            request_comment=request_comment,
            config=config,
        )
    except InteractiveAuditError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"output_dir": result["output_dir"], "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
