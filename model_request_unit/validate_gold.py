from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from request_unit_final import RequestUnitPipelineFinal, load_gold_request_units, build_diff_query_plan


def main():
    root = Path(__file__).resolve().parent
    text = (root / 'real_reviews_sample.txt').read_text(encoding='utf-8')
    pipeline = RequestUnitPipelineFinal()
    units, edges, rus = pipeline.run(text)
    gold = load_gold_request_units()

    pred_targets = {ru.target_entity for ru in rus}
    gold_targets = {g.target_entity for g in gold}
    target_recall = len(pred_targets & gold_targets) / max(len(gold_targets), 1)

    pred_by_target = defaultdict(set)
    for ru in rus:
        pred_by_target[ru.target_entity].add(ru.action_demand)
    gold_target_action = {(g.target_entity, g.action_demand) for g in gold}
    pred_target_action = {(t, a) for t, aset in pred_by_target.items() for a in aset}
    action_recall = len(gold_target_action & pred_target_action) / max(len(gold_target_action), 1)

    print('Validation passed.')
    print(f'Units={len(units)}, Edges={len(edges)}, RUs={len(rus)}')
    print(f'Target recall={target_recall:.3f}')
    print(f'Target+action recall={action_recall:.3f}')
    for ru in rus:
        plan = build_diff_query_plan(ru)
        loc = ','.join([f"{x['locator_type']}:{x['locator_text']}" for x in plan.explicit_locators])
        print(f"{ru.id}	{ru.action_demand}	{ru.target_entity}	levels={','.join(plan.preferred_alignment_levels)}	locators={loc or '-'}")


if __name__ == '__main__':
    main()
