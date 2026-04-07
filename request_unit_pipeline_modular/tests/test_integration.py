from __future__ import annotations

import unittest

from request_unit.pipeline import RequestUnitPipeline
from request_unit.rule_layer import RuleLayer
from request_unit.llm_layer import MockSemanticLLMClient


REAL_REQUEST = '''论文中的一些描述并不清晰。例如，图3展示了关键实验结果，缺少图例，导致解释较为困难。
此外，论文未明确定义实验中使用的基线方法。
部分结果也缺乏深入讨论。例如，图3显示UCB-E和UCB-E-LRF在不同数据集中表现不一致。作者将此归因于数据集难度的不同;
然而，在比较（GSM8K模型、PIQA模型）和（GSM8K提示、PIQA提示）等数据集配对时，结论存在矛盾。作者们需要更详细的解释和讨论。'''


class RuleLayerTest(unittest.TestCase):
    def setUp(self):
        self.rule = RuleLayer()

    def test_split_and_anchor_extraction(self):
        spans = self.rule.split(REAL_REQUEST)
        self.assertGreaterEqual(len(spans), 6)
        texts = [s.text for s in spans]
        self.assertTrue(any("未明确定义实验中使用的基线方法" in t for t in texts))
        chart_span = [s for s in spans if "缺少图例" in s.text][0]
        self.assertIn("图3", chart_span.explicit_anchors)


class LLMLayerTest(unittest.TestCase):
    def setUp(self):
        self.rule = RuleLayer()
        self.llm = MockSemanticLLMClient()

    def test_semantic_extraction(self):
        span = [s for s in self.rule.split(REAL_REQUEST) if "缺少图例" in s.text][0]
        result = self.llm.extract_fields(span)
        self.assertEqual(result.target_type, "图表")
        self.assertEqual(result.anchor_text, "图3")
        self.assertIn(result.action_demand, {"补充", "修改"})
        self.assertIn(result.role, {"issue", "request"})


class EndToEndPipelineTest(unittest.TestCase):
    def test_pipeline_outputs(self):
        pipeline = RequestUnitPipeline()
        spans, extractions, units = pipeline.run(REAL_REQUEST)

        self.assertEqual(len(units), 3)

        ru1, ru2, ru3 = units

        self.assertEqual(ru1.anchor_text, "图3")
        self.assertEqual(ru1.target_type, "图表")

        self.assertEqual(ru2.target_type, "方法")
        self.assertIn(ru2.action_demand, {"澄清", "补充"})

        self.assertIn(ru3.action_demand, {"澄清", "修正"})
        self.assertIn("结论存在矛盾", ru3.evidence_hint)
        self.assertGreaterEqual(len(ru3.source_span_ids), 3)


if __name__ == "__main__":
    unittest.main()
