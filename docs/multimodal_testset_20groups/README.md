# 多层次多模态文档对比测试集（20组）

每组包含：`original.docx`、`revised.docx`、`expected_result.json`、`case_notes.md`。

## 设计原则
- 原版文档目标页数约 45 页（含封面页）
- 每组原版至少 22 张图片、12 张表格
- 修订类型覆盖 section / block / span / image / table 的增删改、拆分、合并、移动等

## 全局覆盖统计

- block_add: 9
- block_delete: 6
- block_merge: 7
- block_modify: 8
- block_split: 8
- image_add: 5
- image_delete: 5
- image_modify: 5
- image_move: 5
- section_add: 7
- section_delete: 7
- section_modify: 8
- span_add: 7
- span_delete: 6
- span_modify: 7
- table_add: 5
- table_delete: 5
- table_modify: 5
- table_move: 5