import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_request_schema_v3_diff_aware.request_unit_final.models import (
    DiffEvidenceBinding,
    ExplicitLocator,
    RequestUnit,
)
from model_revision_align.block_aligner import BlockEditType, BlockMatch
from model_revision_align.multimodal_aligner import MultiModalMatch
from model_revision_align.section_aligner import SectionAlignment
from model_revision_align.span_aligner import SpanEditType, SpanMatch
from model_compliance_checking import ComplianceChecker, DiffBundle


class ComplianceCheckingTests(unittest.TestCase):
    def make_figure_request(self):
        return RequestUnit(
            id="RU-1",
            head_unit_id="DU-1",
            request_text="图3缺少图例，需要补充图例并解释颜色含义。",
            issue_texts=["图3缺少图例"],
            reason_texts=["导致结果难以解释"],
            action_demand="补充",
            target_kind="figure",
            target_entity="图3图例",
            explicit_refs=["图3"],
            topic_refs=["图例", "颜色含义"],
            explicit_locators=[ExplicitLocator(locator_type="figure", locator_text="图3")],
            preferred_alignment_levels=["multimodal", "block"],
            candidate_modalities=["image", "text"],
            candidate_diff_ops=["modified", "add", "rewrite"],
            evidence_bindings=[
                DiffEvidenceBinding("multimodal", ["image"], ["modified", "add"], 1),
                DiffEvidenceBinding("block", ["text"], ["rewrite", "add"], 2),
            ],
            expected_revision_type="图表修改",
            expected_evidence_type="图注表注",
            verifiability="high",
            evidence_hint="补充图例并解释颜色含义",
        ).normalize()

    def test_figure_request_fully_satisfied(self):
        ru = self.make_figure_request()
        mm = MultiModalMatch(
            modality="image",
            relation="modified",
            old_id="img_old_3",
            new_id="img_new_3",
            score=0.96,
            details={
                "caption_old": "图3 对比结果",
                "caption_new": "图3 对比结果（新增图例，颜色对应不同方法）",
                "explicit_refs": ["图3"],
                "topic_refs": ["图例", "颜色"],
            },
        )
        blk = BlockMatch(
            match_id="BM-1",
            old_block_ids=["b1"],
            new_block_ids=["b1n"],
            edit_type=BlockEditType.REWRITE,
            section_old_id="sec1",
            section_new_id="sec1",
            score=0.88,
            old_text="如图3所示。",
            new_text="如图3所示，新增图例，颜色对应不同方法。",
            order_span_old=(10, 10),
            order_span_new=(10, 10),
        )
        bundle = DiffBundle(multimodal_matches=[mm], block_matches=[blk])
        result = ComplianceChecker().check_one(ru, bundle)
        self.assertEqual(result.verdict, "fully_satisfied")
        self.assertGreaterEqual(result.score, 0.78)
        self.assertIn("MM-1", result.matched_evidence_ids)

    def test_section_only_evidence_cannot_be_full_for_method(self):
        ru = RequestUnit(
            id="RU-2",
            head_unit_id="DU-2",
            request_text="需要进一步定义基线方法。",
            issue_texts=["未明确定义基线方法"],
            action_demand="澄清",
            target_kind="method",
            target_entity="基线方法定义",
            topic_refs=["基线方法", "定义"],
            preferred_alignment_levels=["block", "span", "section"],
            candidate_modalities=["text"],
            candidate_diff_ops=["rewrite", "add"],
            evidence_bindings=[DiffEvidenceBinding("block", ["text"], ["rewrite", "add"], 1)],
            expected_revision_type="方法补充",
            expected_evidence_type="方法描述",
            verifiability="medium",
        ).normalize()

        sec = SectionAlignment(
            old_section_id="s1",
            new_section_id="s1n",
            status="matched",
            level_old=2,
            level_new=2,
            score=0.93,
            old_title="3 方法",
            new_title="3 方法",
            old_path="1 引言 > 3 方法",
            new_path="1 引言 > 3 方法",
            reason="section retained",
        )
        bundle = DiffBundle(section_alignments=[sec])
        result = ComplianceChecker().check_one(ru, bundle)
        self.assertIn(result.verdict, {"partially_satisfied", "not_satisfied"})
        self.assertNotEqual(result.verdict, "fully_satisfied")

    def test_low_verifiability_claim_becomes_not_checkable(self):
        ru = RequestUnit(
            id="RU-3",
            head_unit_id="DU-3",
            request_text="这一结论的说服力仍然较弱，需要加强论证。",
            issue_texts=["结论说服力较弱"],
            action_demand="论证",
            target_kind="claim",
            target_entity="结论说服力",
            topic_refs=["说服力", "论证"],
            preferred_alignment_levels=["section", "block", "span"],
            candidate_modalities=["text"],
            candidate_diff_ops=["add", "rewrite"],
            evidence_bindings=[DiffEvidenceBinding("block", ["text"], ["add", "rewrite"], 1)],
            expected_revision_type="论证补充",
            expected_evidence_type="讨论分析",
            verifiability="low",
        ).normalize()
        blk = BlockMatch(
            match_id="BM-2",
            old_block_ids=["b2"],
            new_block_ids=["b2n"],
            edit_type=BlockEditType.REWRITE,
            section_old_id="sec2",
            section_new_id="sec2",
            score=0.79,
            old_text="我们认为该方法有效。",
            new_text="我们进一步分析了误差来源，因此该方法在三个数据集上均表现稳定。",
            order_span_old=(20, 20),
            order_span_new=(21, 21),
        )
        result = ComplianceChecker().check_one(ru, DiffBundle(block_matches=[blk]))
        self.assertEqual(result.verdict, "not_checkable")

    def test_method_request_uses_complementary_block_and_span_evidence(self):
        ru = RequestUnit(
            id="RU-4",
            head_unit_id="DU-4",
            request_text="请更详细解释基线方法，并补充其定义。",
            issue_texts=["未明确定义基线方法"],
            reason_texts=["解释不够详细"],
            action_demand="澄清",
            target_kind="method",
            target_entity="基线方法定义",
            topic_refs=["基线方法", "定义", "解释"],
            preferred_alignment_levels=["block", "span"],
            candidate_modalities=["text"],
            candidate_diff_ops=["rewrite", "add"],
            evidence_bindings=[
                DiffEvidenceBinding("block", ["text"], ["rewrite", "add"], 1),
                DiffEvidenceBinding("span", ["text"], ["rewrite", "add"], 2),
            ],
            expected_revision_type="方法补充",
            expected_evidence_type="方法描述",
            verifiability="medium",
            evidence_hint="更详细解释基线方法并补充定义",
        ).normalize()
        blk = BlockMatch(
            match_id="BM-3",
            old_block_ids=["b3"],
            new_block_ids=["b3n"],
            edit_type=BlockEditType.ADD,
            section_old_id="sec3",
            section_new_id="sec3",
            score=0.85,
            old_text="",
            new_text="我们新增了基线方法的正式定义与算法描述。",
            order_span_old=None,
            order_span_new=(30, 30),
        )
        spn = SpanMatch(
            match_id="SM-1",
            old_span_ids=["s3"],
            new_span_ids=["s3n"],
            edit_type=SpanEditType.REWRITE,
            parent_old_block_ids=["b4"],
            parent_new_block_ids=["b4n"],
            score=0.87,
            old_text="基线方法如下。",
            new_text="基线方法指不带检索增强的原始模型，用作对照。",
            local_span_old=(1, 1),
            local_span_new=(1, 1),
        )
        result = ComplianceChecker().check_one(ru, DiffBundle(block_matches=[blk], span_matches=[spn]))
        self.assertEqual(result.verdict, "fully_satisfied")
        self.assertGreaterEqual(len(result.matched_evidence_ids), 1)
        self.assertTrue(any(level in {"block", "span"} for level in result.matched_alignment_levels))

    def test_checker_accepts_request_units_batch(self):
        ru = self.make_figure_request()
        mm = MultiModalMatch(
            modality="image",
            relation="modified",
            old_id="img_old_3",
            new_id="img_new_3",
            score=0.95,
            details={"explicit_refs": ["图3"], "topic_refs": ["图例"]},
        )
        checker = ComplianceChecker()
        results = checker.check_batch([ru], DiffBundle(multimodal_matches=[mm]))
        self.assertEqual(len(results), 1)
        self.assertIn(results[0].verdict, {"fully_satisfied", "partially_satisfied"})


if __name__ == "__main__":
    unittest.main()
