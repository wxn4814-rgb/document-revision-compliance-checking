from __future__ import annotations

import json
from dataclasses import asdict

from extractor import RequestUnitExtractorZHLLM


EXAMPLE_COMMENTS = [
    "第4节的实验设置不清楚，建议补充更详细的说明。",
    "图2的图注过于简单，并且表3中的结果似乎有误。",
    "引言部分过长，建议重新组织结构。",
    "建议增加更强的基线模型，并讨论为什么该方法在小数据集上表现较差。",
    "全文存在一些语言表达和语法问题。",
]


def run_demo() -> None:
    extractor = RequestUnitExtractorZHLLM()
    for i, comment in enumerate(EXAMPLE_COMMENTS, start=1):
        print(f"\n{'=' * 24} COMMENT {i} {'=' * 24}")
        print(comment)
        units = extractor.extract(comment)
        print(json.dumps([asdict(u) for u in units], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_demo()
