import unittest

from model_compliance_checking import ComplianceChecker, DiffBundle, DiffEvidenceIndex
from model_compliance_checking.obligation_builder import ObligationBuilder
from model_compliance_checking.profiles import ComplianceProfileRegistry
from model_compliance_checking.retriever import EvidenceRetriever
from model_compliance_checking.schemas import EvidenceRecord
from model_request_unit.request_unit_final.models import (
    DiffEvidenceBinding,
    ExplicitLocator,
    RequestUnit,
)
from model_revision_align.block_aligner import BlockEditType, BlockMatch
from model_revision_align.multimodal_aligner import MultiModalMatch
from model_revision_align.section_aligner import SectionAlignment
from model_revision_align.span_aligner import SpanEditType, SpanMatch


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

    def test_phrase_request_requires_local_phrase_change(self):
        ru = RequestUnit(
            id="RU-PHRASE",
            head_unit_id="DU-PHRASE",
            request_text='Please revise "Detailed information refers to Sections 2.1-2.3." into Chinese.',
            action_demand="\u4fee\u6b63",
            target_kind="language",
            target_entity='English sentence "Detailed information refers to Sections 2.1-2.3."',
            explicit_refs=["body"],
            topic_refs=["style", "English sentence"],
            preferred_alignment_levels=["span", "block"],
            candidate_modalities=["text"],
            candidate_diff_ops=["rewrite", "delete"],
            evidence_bindings=[DiffEvidenceBinding("span", ["text"], ["rewrite", "delete"], 1)],
            expected_revision_type="\u6821\u5bf9\u4fee\u6b63",
            expected_evidence_type="\u884c\u6587\u8868\u8ff0",
            verifiability="high",
        ).normalize()
        blk = BlockMatch(
            match_id="BM-PHRASE",
            old_block_ids=["b-old"],
            new_block_ids=["b-new"],
            edit_type=BlockEditType.REWRITE,
            section_old_id="s1",
            section_new_id="s1",
            score=0.91,
            old_text="中文说明。Detailed information refers to Sections 2.1-2.3.",
            new_text="Detailed information refers to Sections 2.1-2.3.",
            order_span_old=(1, 1),
            order_span_new=(1, 1),
        )
        result = ComplianceChecker().check_one(ru, DiffBundle(block_matches=[blk]))
        self.assertEqual(result.verdict, "not_satisfied")

    def test_citation_request_requires_citation_change(self):
        ru = RequestUnit(
            id="RU-CITE",
            head_unit_id="DU-CITE",
            request_text='Please add citation support for "Field observation data are costly and time-consuming."',
            action_demand="\u8865\u5145",
            target_kind="related_work",
            target_entity='Claim "Field observation data are costly and time-consuming."',
            explicit_refs=["Introduction"],
            topic_refs=["citation", "reference"],
            preferred_alignment_levels=["block", "span"],
            candidate_modalities=["text"],
            candidate_diff_ops=["add", "rewrite"],
            evidence_bindings=[DiffEvidenceBinding("block", ["text"], ["add", "rewrite"], 1)],
            expected_revision_type="\u76f8\u5173\u5de5\u4f5c\u8865\u5145",
            expected_evidence_type="\u76f8\u5173\u5de5\u4f5c",
            verifiability="high",
        ).normalize()
        blk = BlockMatch(
            match_id="BM-CITE-NO",
            old_block_ids=["b-old"],
            new_block_ids=["b-new"],
            edit_type=BlockEditType.REWRITE,
            section_old_id="intro",
            section_new_id="intro",
            score=0.89,
            old_text="Field observation data are costly and time-consuming.",
            new_text="Field observation data are costly and time-consuming in practice.",
            order_span_old=(1, 1),
            order_span_new=(1, 1),
        )
        result = ComplianceChecker().check_one(ru, DiffBundle(block_matches=[blk]))
        self.assertEqual(result.verdict, "not_satisfied")

    def test_citation_request_accepts_near_exact_statement_with_added_citation(self):
        ru = RequestUnit(
            id="RU-CITE-YES",
            head_unit_id="DU-CITE-YES",
            request_text='Please add citation support for "Field observation data are costly and time-consuming."',
            action_demand="\u8865\u5145",
            target_kind="related_work",
            target_entity='Claim "Field observation data are costly and time-consuming."',
            explicit_refs=["Introduction"],
            topic_refs=["citation", "reference"],
            preferred_alignment_levels=["block", "span"],
            candidate_modalities=["text"],
            candidate_diff_ops=["add", "rewrite"],
            evidence_bindings=[DiffEvidenceBinding("span", ["text"], ["add", "rewrite"], 1)],
            expected_revision_type="\u76f8\u5173\u5de5\u4f5c\u8865\u5145",
            expected_evidence_type="\u76f8\u5173\u5de5\u4f5c",
            verifiability="high",
        ).normalize()
        spn = SpanMatch(
            match_id="SM-CITE-YES",
            old_span_ids=["s-old"],
            new_span_ids=["s-new"],
            edit_type=SpanEditType.MATCH,
            parent_old_block_ids=["b-old"],
            parent_new_block_ids=["b-new"],
            score=0.93,
            old_text="Field observation data are costly and time-consuming.",
            new_text="Field observation data are costly and time-consuming [4].",
            local_span_old=(1, 1),
            local_span_new=(1, 1),
        )
        result = ComplianceChecker().check_one(ru, DiffBundle(span_matches=[spn]))
        self.assertIn(result.verdict, {"partially_satisfied", "fully_satisfied"})

    def test_equation_request_prefers_local_x_definition_evidence(self):
        ru = RequestUnit(
            id="RU-EQ",
            head_unit_id="DU-EQ",
            request_text="Please clarify the meaning of input variable x in Section 2.1.1.",
            action_demand="\u6f84\u6e05",
            target_kind="equation",
            target_entity="Section 2.1.1 input variable x meaning",
            explicit_refs=["2.1.1"],
            topic_refs=["x", "variable", "meaning"],
            preferred_alignment_levels=["multimodal", "span", "block"],
            candidate_modalities=["formula", "text"],
            candidate_diff_ops=["modified", "rewrite", "add"],
            evidence_bindings=[
                DiffEvidenceBinding("multimodal", ["formula"], ["modified"], 1),
                DiffEvidenceBinding("span", ["text"], ["rewrite", "add"], 2),
            ],
            expected_revision_type="\u65b9\u6cd5\u8865\u5145",
            expected_evidence_type="\u516c\u5f0f\u5b9a\u4e49",
            verifiability="high",
        ).normalize()
        profile = ComplianceProfileRegistry().resolve(ru)
        obligations = ObligationBuilder().build(ru, profile)
        retriever = EvidenceRetriever()
        candidates = retriever.retrieve(
            request_unit=ru,
            profile=profile,
            obligations=obligations,
            evidence_pool=[
                EvidenceRecord(
                    evidence_id="MM-EPS",
                    alignment_level="multimodal",
                    modality="formula",
                    edit_op="modified",
                    score=0.96,
                    strength="strong",
                    old_text="where epsilon1 and epsilon2 denote two error terms",
                    new_text="where epsilon1 and epsilon2 denote two error terms",
                    explicit_refs=["2.1.1"],
                    topic_refs=["epsilon1", "epsilon2", "error terms"],
                    keywords=["formula", "definition"],
                ),
                EvidenceRecord(
                    evidence_id="SPN-X",
                    alignment_level="span",
                    modality="text",
                    edit_op="rewrite",
                    score=0.82,
                    strength="strong",
                    old_text="where x is used in the yield function",
                    new_text="where x denotes the cultivated area input in the yield function",
                    explicit_refs=["2.1.1"],
                    topic_refs=["x", "variable", "meaning"],
                    keywords=["input", "definition"],
                ),
            ],
            limit=2,
        )
        self.assertEqual(candidates[0].evidence.evidence_id, "SPN-X")

    def test_multi_locator_section_request_requires_both_locators(self):
        ru = RequestUnit(
            id="RU-SEC-MULTI",
            head_unit_id="DU-SEC-MULTI",
            request_text='Please rename "Bias characterization" consistently in Sections 2.2 and 2.2.1.',
            action_demand="\u4fee\u6b63",
            target_kind="section",
            target_entity='Sections 2.2 and 2.2.1 title term "Bias characterization"',
            explicit_refs=["2.2", "2.2.1"],
            topic_refs=["title", "term"],
            preferred_alignment_levels=["section"],
            candidate_modalities=["text"],
            candidate_diff_ops=["renamed"],
            evidence_bindings=[DiffEvidenceBinding("section", ["text"], ["renamed"], 1)],
            expected_revision_type="\u6539\u5199\u5185\u5bb9",
            expected_evidence_type="\u6b63\u6587\u6587\u672c",
            verifiability="high",
        ).normalize()
        sec_only_one = SectionAlignment(
            old_section_id="s-2.2.1",
            new_section_id="s-2.2.1n",
            status="renamed",
            level_old=2,
            level_new=2,
            score=0.95,
            old_title="2.2.1 Bias characterization",
            new_title="2.2.1 Bias analysis",
            old_path="2.2 > 2.2.1 Bias characterization",
            new_path="2.2 > 2.2.1 Bias analysis",
            reason="renamed",
        )
        result = ComplianceChecker().check_one(ru, DiffBundle(section_alignments=[sec_only_one]))
        self.assertNotEqual(result.verdict, "fully_satisfied")

    def test_block_and_span_evidence_inherit_section_context(self):
        sec = SectionAlignment(
            old_section_id="s-2.2",
            new_section_id="s-2.2n",
            status="renamed",
            level_old=2,
            level_new=2,
            score=0.95,
            old_title="2.2 Bias characterization",
            new_title="2.2 Bias analysis",
            old_path="2 Method > 2.2 Bias characterization",
            new_path="2 Method > 2.2 Bias analysis",
            reason="renamed",
        )
        blk = BlockMatch(
            match_id="BM-CONTEXT",
            old_block_ids=["b-old"],
            new_block_ids=["b-new"],
            edit_type=BlockEditType.REWRITE,
            section_old_id="s-2.2",
            section_new_id="s-2.2n",
            score=0.87,
            old_text="Bias characterization is discussed below.",
            new_text="Bias analysis is discussed below.",
            order_span_old=(1, 1),
            order_span_new=(1, 1),
        )
        spn = SpanMatch(
            match_id="SM-CONTEXT",
            old_span_ids=["s-old"],
            new_span_ids=["s-new"],
            edit_type=SpanEditType.REWRITE,
            parent_old_block_ids=["b-old"],
            parent_new_block_ids=["b-new"],
            parent_old_section_id="s-2.2",
            parent_new_section_id="s-2.2n",
            score=0.82,
            old_text="Bias characterization",
            new_text="Bias analysis",
            local_span_old=(1, 1),
            local_span_new=(1, 1),
        )
        index = DiffEvidenceIndex.from_diff_bundle(DiffBundle(section_alignments=[sec], block_matches=[blk], span_matches=[spn]))
        blk_ev = next(e for e in index.evidences if e.evidence_id == "BLK-1")
        spn_ev = next(e for e in index.evidences if e.evidence_id == "SPN-1")
        self.assertEqual(blk_ev.section_title_old, "2.2 Bias characterization")
        self.assertIn("2.2", blk_ev.explicit_refs)
        self.assertTrue(any("2.2 Bias characterization" in x for x in blk_ev.heading_path_old))
        self.assertEqual(spn_ev.section_title_new, "2.2 Bias analysis")
        self.assertIn("2.2", spn_ev.explicit_refs)

    def test_section_request_prefers_section_rename_evidence_over_body_match(self):
        ru = RequestUnit(
            id="RU-SEC-PREF",
            head_unit_id="DU-SEC-PREF",
            request_text='Please rename "Bias characterization" consistently in Sections 2.2 and 2.2.1.',
            action_demand="\u4fee\u6b63",
            target_kind="section",
            target_entity='Sections 2.2 and 2.2.1 title term "Bias characterization"',
            explicit_refs=["2.2", "2.2.1"],
            topic_refs=["title", "term"],
            preferred_alignment_levels=["section", "span"],
            candidate_modalities=["text"],
            candidate_diff_ops=["renamed", "rewrite"],
            evidence_bindings=[DiffEvidenceBinding("section", ["text"], ["renamed"], 1)],
            expected_revision_type="\u6539\u5199\u5185\u5bb9",
            expected_evidence_type="\u6b63\u6587\u6587\u672c",
            verifiability="high",
        ).normalize()
        sec_22 = SectionAlignment(
            old_section_id="s-2.2",
            new_section_id="s-2.2n",
            status="renamed",
            level_old=2,
            level_new=2,
            score=0.95,
            old_title="2.2 Bias characterization",
            new_title="2.2 Bias analysis",
            old_path="2 Method > 2.2 Bias characterization",
            new_path="2 Method > 2.2 Bias analysis",
            reason="renamed",
        )
        sec_221 = SectionAlignment(
            old_section_id="s-2.2.1",
            new_section_id="s-2.2.1n",
            status="renamed",
            level_old=3,
            level_new=3,
            score=0.95,
            old_title="2.2.1 Bias characterization",
            new_title="2.2.1 Bias analysis",
            old_path="2 Method > 2.2 Bias characterization > 2.2.1 Bias characterization",
            new_path="2 Method > 2.2 Bias analysis > 2.2.1 Bias analysis",
            reason="renamed",
        )
        spn = SpanMatch(
            match_id="SM-SEC-PREF",
            old_span_ids=["sp-old"],
            new_span_ids=["sp-new"],
            edit_type=SpanEditType.MATCH,
            parent_old_block_ids=["b-old"],
            parent_new_block_ids=["b-new"],
            parent_old_section_id="s-2.2",
            parent_new_section_id="s-2.2n",
            score=0.93,
            old_text="The pipeline is calibration-bias analysis-rectification.",
            new_text="The pipeline is calibration-bias analysis-rectification.",
            local_span_old=(1, 1),
            local_span_new=(1, 1),
        )
        result = ComplianceChecker().check_one(ru, DiffBundle(section_alignments=[sec_22, sec_221], span_matches=[spn]))
        self.assertEqual(result.verdict, "fully_satisfied")
        self.assertEqual(set(result.matched_evidence_ids[:2]), {"SEC-1", "SEC-2"})
        self.assertNotIn("SPN-1", result.matched_evidence_ids)


if __name__ == "__main__":
    unittest.main()
