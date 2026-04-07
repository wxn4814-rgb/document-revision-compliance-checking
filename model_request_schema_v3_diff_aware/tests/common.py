from __future__ import annotations

from pathlib import Path

from request_unit_final import RequestUnitPipelineFinal


def run_pipeline_on_real_reviews():
    root = Path(__file__).resolve().parent.parent
    text = (root / 'real_reviews_sample.txt').read_text(encoding='utf-8')
    pipeline = RequestUnitPipelineFinal()
    units, edges, rus = pipeline.run(text)
    return units, edges, rus
