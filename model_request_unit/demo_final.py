from __future__ import annotations

from pathlib import Path
from pprint import pprint

from request_unit_final import RequestUnitPipelineFinal, build_diff_query_plan


def main():
    root = Path(__file__).resolve().parent
    text = (root / 'real_reviews_sample.txt').read_text(encoding='utf-8')
    pipeline = RequestUnitPipelineFinal()
    units, edges, rus = pipeline.run(text)
    print(f"Units={len(units)}, Edges={len(edges)}, RUs={len(rus)}")
    for ru in rus:
        print('='*100)
        print(ru.id, ru.action_demand, ru.target_entity)
        print('source_units:', [(s.unit_id, s.block_index, s.paragraph_index, s.order_index) for s in ru.source_units])
        print('explicit_locators:', [(x.locator_type, x.locator_text, x.block_index) for x in ru.explicit_locators])
        print('preferred_alignment_levels:', ru.preferred_alignment_levels)
        print('candidate_modalities:', ru.candidate_modalities)
        print('candidate_diff_ops:', ru.candidate_diff_ops)
        print('diff_query_plan:')
        pprint(build_diff_query_plan(ru).__dict__)


if __name__ == '__main__':
    main()
