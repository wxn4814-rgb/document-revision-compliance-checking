from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXTRA_PATHS = [
    ROOT,
    ROOT / "model_revision_align",
    ROOT / "model_request_unit",
    ROOT / "model_request_unit" / "request_unit_final",
]

for path in EXTRA_PATHS:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
