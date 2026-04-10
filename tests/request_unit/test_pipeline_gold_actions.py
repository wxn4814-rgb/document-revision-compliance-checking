from .common import run_pipeline_on_real_reviews


def test_pipeline_action_matches_real_review_intent():
    _, _, rus = run_pipeline_on_real_reviews()
    by_text = {ru.request_text: ru.action_demand for ru in rus}

    expectations = {
        "偏差刻画": "修正",
        "零误差检验": "澄清",
        "安慰剂对照": "澄清",
        "田间观测数据成本高昂且周期漫长": "补充",
        "建筑能耗证书": "删除",
        "待定": "删除",
        "Detailed information refers": "修正",
        "framework": "修正",
        "见新表": "修正",
        "our methond": "校对",
    }

    for request_snippet, expected_action in expectations.items():
        matched = [action for request_text, action in by_text.items() if request_snippet in request_text]
        assert matched, f"request not found for snippet: {request_snippet}"
        assert matched[0] == expected_action, f"{request_snippet}: expected {expected_action}, got {matched[0]}"
