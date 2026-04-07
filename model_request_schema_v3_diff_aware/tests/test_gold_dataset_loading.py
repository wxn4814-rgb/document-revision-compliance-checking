from request_unit_final import load_gold_request_units


def test_gold_dataset_loads():
    gold = load_gold_request_units()
    assert len(gold) == 20
    assert gold[0].gold_id == 'G-RU-01'
    assert any(item.target_entity == '表2列顺序' for item in gold)
