# 组 14 说明

- 主题：农产品加工
- 原版图片数：33
- 原版表格数：12
- 修订版图片数：35
- 修订版表格数：13

## 修改类型覆盖

- section_add: 1
- block_delete: 1
- block_split: 1
- span_delete: 1
- image_add: 1
- table_add: 1

## 关键修改明细

- `section_add`: {"type": "section_add", "target": "section_add_95", "after": "section_18"}
- `block_delete`: {"type": "block_delete", "target": "section_18", "index": 2, "text": "在风险控制方面，建议把农产品加工任务拆分为准备期、建设期和优化期三个阶段，分别设置质量门槛、验收清单和例外处理机制。这样既能形成较清晰的章节层次，也能在修订版本中自然容纳新增段落、删除段落、句内增补和跨段合并等多种修改类型。"}
- `block_split`: {"type": "block_split", "target": "section_19", "index": 1, "old": "为增强材料真实感，本测试文档将场景设置为政府或公共服务项目的正式报告体例。段落中既包含原则性表述，也包含可核对的指标、工作分工和风险提示，以便对比模块在长文档条件下同时处理 section、block、span、表格和图片对象。", "new_blocks": ["为增强材料真实感，本测试文档将场景设置为政府或公共服务项目的正式报告体例。段落中既包含原则性表述，", "拆分补充：也包含可核对的指标、工作分工和风险提示，以便对比模块在长文档条件下同时处理 section、block、span、表格和图片对象。"]}
- `span_delete`: {"type": "span_delete", "target": "section_20", "index": 0, "old": "从实施效果看，农产品加工相关任务通常呈现“前期准备长、集中建设快、验收优化慢”的节奏特征。若在制度、预算和采购三个环节之间缺乏联动，容易造成表格数据与正文描述不一致，因此本节要求在文本、表格和图片说明中保持同一语义主线。", "new": "从实施效果看，农产品加工相关任务通常呈现“前期准备长、集中建设快、验收优化慢”的节奏特征。若在制度、预算和采购三个环节之间缺乏联动，容易造成表格数据与正文描述不一致，因此本节要求在文本、表格和图片说明中保持同一语义主线。"}
- `image_add`: {"type": "image_add", "target": "section_19", "image": "image_21.png"}
- `table_add`: {"type": "table_add", "target": "section_12", "table_id": "table_12_03"}