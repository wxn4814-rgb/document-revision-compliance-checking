from .common import run_pipeline_on_real_reviews


def test_request_units_expose_diff_alignment_plan():
    _, _, rus = run_pipeline_on_real_reviews()
    for ru in rus:
        assert ru.preferred_alignment_levels, f"{ru.id} missing preferred levels"
        assert ru.candidate_diff_ops, f"{ru.id} missing diff ops"
        assert ru.evidence_bindings, f"{ru.id} missing evidence bindings"


def test_multimodal_targets_prefer_multimodal_level():
    _, _, rus = run_pipeline_on_real_reviews()
    hits = [ru for ru in rus if ru.target_kind in {"figure", "table", "equation"}]
    assert hits
    for ru in hits:
        assert "multimodal" in ru.preferred_alignment_levels
