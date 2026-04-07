from .common import run_pipeline_on_real_reviews


def test_pipeline_regression_counts_are_reasonable():
    units, edges, rus = run_pipeline_on_real_reviews()
    assert len(units) >= 28
    assert len(edges) >= 30
    assert 18 <= len(rus) <= 24


def test_pipeline_no_unresolved_targets():
    _, _, rus = run_pipeline_on_real_reviews()
    bad = {ru.target_entity for ru in rus if ru.target_entity in {'未解析对象', '说明', '方法', '排序', '结果', '结论'}}
    assert not bad, f'unresolved targets remain: {sorted(bad)}'
