from model_request_unit.request_unit_final import load_gold_request_units


def test_gold_v2_loads_rich_fields():
    gold = load_gold_request_units()
    assert len(gold) == 20
    assert any(g.explicit_refs for g in gold)
    assert any(g.preferred_alignment_levels for g in gold)
