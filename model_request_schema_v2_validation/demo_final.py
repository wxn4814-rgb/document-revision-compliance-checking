from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from request_unit_final import RequestUnitPipelineFinal


def run_case(title: str, text: str) -> None:
    pipeline = RequestUnitPipelineFinal()
    units, edges, request_units = pipeline.run(text)

    print(f"\n===== {title}: Request Units =====")
    print(json.dumps([asdict(r) for r in request_units], ensure_ascii=False, indent=2))


def main() -> None:
    path = Path(__file__).resolve().parent / 'real_reviews_sample.txt'
    text = path.read_text(encoding='utf-8')
    run_case('REAL_REVIEWS', text)


if __name__ == '__main__':
    main()
