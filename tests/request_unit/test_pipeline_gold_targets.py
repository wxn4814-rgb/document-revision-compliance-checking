from .common import run_pipeline_on_real_reviews


def test_pipeline_extracts_specific_targets_for_real_reviews():
    _, _, rus = run_pipeline_on_real_reviews()
    by_text = {ru.request_text: ru.target_entity for ru in rus}

    expectations = {
        "偏差刻画": ["2.2节", "2.2.1节", "偏差刻画"],
        "零误差检验": ["3.2节", "零误差检验", "整体结果"],
        "安慰剂对照": ["3.4节", "安慰剂对照", "设定范围"],
        "田间观测数据成本高昂且周期漫长": ["引言", "文献依据"],
        "建筑能耗证书": ["引言", "英文模板段落"],
        "待定": ["章节标题", "待定"],
        "Detailed information refers": ["全文", "Detailed information refers"],
        "framework": ["图 1", "framework"],
        "见新表": ["3.4节", "见新表"],
        "our methond": ["5.5节", "our methond"],
    }

    for request_snippet, target_parts in expectations.items():
        matched = [target for request_text, target in by_text.items() if request_snippet in request_text]
        assert matched, f"request not found for snippet: {request_snippet}"
        target = matched[0]
        for part in target_parts:
            assert part in target, f"expected {part!r} in target {target!r}"
