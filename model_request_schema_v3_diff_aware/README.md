# request_unit_diff_aware_final_pkg

这版不是重写整个 requestUnit 提取框架，而是做了 **diff-aware 中层重构**：

- 保留 `DiscourseUnit -> requestGraph -> RequestUnit` 主线
- 将 `RequestUnit` 升级成可与 section / block / span / multimodal diff 对接的检查对象
- 新增 `source_units / explicit_locators / preferred_alignment_levels / candidate_diff_ops / evidence_bindings`
- gold 数据集升级为 `gold_request_units_v2.json`，字段更完整

## 主要新增字段
- `source_units`: request 的源话语单元
- `explicit_locators`: 图3 / 表2 / 第190行 / 第4.4节 等显式定位
- `primary_block_index / block_span / paragraph_span / order_span`: 便于和多层级 document-diff 对接
- `preferred_alignment_levels`: section / block / span / multimodal
- `candidate_diff_ops`: 对应 diff 层可能的编辑操作
- `evidence_bindings`: 面向合规性检查的证据绑定计划

## 快速运行
```bash
python validate_gold.py
pytest -q tests
```
