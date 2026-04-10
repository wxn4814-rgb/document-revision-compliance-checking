from .common import run_pipeline_on_real_reviews


def test_request_units_keep_source_units_and_spans():
    _, _, rus = run_pipeline_on_real_reviews()
    assert rus
    for ru in rus:
        assert ru.source_units, f"{ru.id} missing source_units"
        assert ru.primary_block_index is not None
        assert ru.block_span is not None
        assert ru.paragraph_span is not None
        assert ru.order_span is not None


def test_explicit_targets_have_locators():
    _, _, rus = run_pipeline_on_real_reviews()
    explicit_rus = [ru for ru in rus if ru.explicit_refs]
    assert explicit_rus
    for ru in explicit_rus:
        assert ru.explicit_locators, f"{ru.id} should keep explicit locators"
