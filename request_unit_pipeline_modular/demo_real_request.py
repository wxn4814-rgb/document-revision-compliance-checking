from __future__ import annotations

from dataclasses import asdict
import json

from request_unit.pipeline import RequestUnitPipeline


REAL_REQUEST = '''论文中的一些描述并不清晰。例如，图3展示了关键实验结果，缺少图例，导致解释较为困难。
此外，论文未明确定义实验中使用的基线方法。
部分结果也缺乏深入讨论。例如，图3显示UCB-E和UCB-E-LRF在不同数据集中表现不一致。作者将此归因于数据集难度的不同;
然而，在比较（GSM8K模型、PIQA模型）和（GSM8K提示、PIQA提示）等数据集配对时，结论存在矛盾。作者们需要更详细的解释和讨论。'''


if __name__ == "__main__":
    pipeline = RequestUnitPipeline()
    spans, extractions, units = pipeline.run(REAL_REQUEST)

    print("=== Rule Layer ===")
    print(json.dumps([asdict(s) for s in spans], ensure_ascii=False, indent=2))

    print("\n=== LLM Layer ===")
    print(json.dumps([asdict(e) for e in extractions], ensure_ascii=False, indent=2))

    print("\n=== Validation Layer ===")
    print(json.dumps([asdict(u) for u in units], ensure_ascii=False, indent=2))
