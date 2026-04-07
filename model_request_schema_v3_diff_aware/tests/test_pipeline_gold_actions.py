from collections import defaultdict

from request_unit_final import load_gold_request_units
from .common import run_pipeline_on_real_reviews


def test_pipeline_action_matches_gold_by_target():
    _, _, rus = run_pipeline_on_real_reviews()
    pred_by_target = defaultdict(set)
    for ru in rus:
        pred_by_target[ru.target_entity].add(ru.action_demand)

    mismatches = []
    for g in load_gold_request_units():
        if g.action_demand not in pred_by_target.get(g.target_entity, set()):
            mismatches.append((g.target_entity, g.action_demand, sorted(pred_by_target.get(g.target_entity, set()))))

    assert not mismatches, f'action mismatches: {mismatches}'
