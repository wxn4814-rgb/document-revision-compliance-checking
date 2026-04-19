from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_request_extract_llm.request_unit_via_semantic.demo_openai import main


if __name__ == "__main__":
    main(
        default_provider="qwen_chat",
        default_model="qwen-plus",
        description="Run two-stage request extraction with the Qwen backend: requestSsemanticBlock -> RequestUnit.",
    )
