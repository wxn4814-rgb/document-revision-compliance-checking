from request_unit_final import load_gold_request_units
from .common import run_pipeline_on_real_reviews


def test_pipeline_covers_all_gold_targets():
    _, _, rus = run_pipeline_on_real_reviews()
    pred_targets = {ru.target_entity for ru in rus}
    gold_targets = {g.target_entity for g in load_gold_request_units()}
    missing = gold_targets - pred_targets
    assert not missing, f'missing targets: {sorted(missing)}'
