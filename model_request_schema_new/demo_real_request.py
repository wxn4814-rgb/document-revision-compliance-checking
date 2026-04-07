from __future__ import annotations

from dataclasses import asdict
import json

from request_unit.pipeline import RequestUnitPipeline


REAL_REQUEST = '''在表2中，列出了每个数据集的H1值。但说明中没有解释高低值意味着什么，或者表格引用处附近也没有说明。我不得不参考提到它的推论1，重新阅读以弄清楚高低值的含义，后来在第4.4节找到解释。
在表2中，列的顺序是：“数据集名称”、“大小 m x n”、“方法集”。大小为 m x n，m 代表方法，n 代表数据样本。我会把“数据集名称”和“方法集”列互换，或者把“大小 m x n” 列转换成“大小 x m”，这样列和大小顺序自然。
图3中没有曲线颜色的图例。图4的说明中提到UCB-E和UBC-E-LRF是蓝色和红色（至少图4是这样），但其他曲线并未被提及。
图3将数据集按H值从高到低排序，4.4页（2页前）提到按硬度排序。没有提到它们是按难到易排序的，也没有提到H越高就难，H越低越简单。它可以从整篇文本中推断出来，但并不立刻显而易见。'''


if __name__ == "__main__":
    pipeline = RequestUnitPipeline()
    spans, extractions, units = pipeline.run(REAL_REQUEST)

    print("=== Rule Layer ===")
    print(json.dumps([asdict(s) for s in spans], ensure_ascii=False, indent=2))

    print("\n=== LLM Layer ===")
    print(json.dumps([asdict(e) for e in extractions], ensure_ascii=False, indent=2))

    print("\n=== Validation Layer ===")
    print(json.dumps([asdict(u) for u in units], ensure_ascii=False, indent=2))
