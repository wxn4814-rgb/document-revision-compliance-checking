# 组 16 说明

- 主题：智慧水务
- 原版图片数：33
- 原版表格数：12
- 修订版图片数：32
- 修订版表格数：11

## 修改类型覆盖

- section_delete: 1
- block_merge: 1
- block_add: 1
- span_add: 1
- image_move: 1
- table_move: 1

## 关键修改明细

- `section_delete`: {"type": "section_delete", "target": "section_11", "title": "智慧水务专题11：风险控制"}
- `block_merge`: {"type": "block_merge", "target": "section_12", "index": 2, "old_blocks": ["为增强材料真实感，本测试文档将场景设置为政府或公共服务项目的正式报告体例。段落中既包含原则性表述，也包含可核对的指标、工作分工和风险提示，以便对比模块在长文档条件下同时处理 section、block、span、表格和图片对象。", "在风险控制方面，建议把智慧水务任务拆分为准备期、建设期和优化期三个阶段，分别设置质量门槛、验收清单和例外处理机制。这样既能形成较清晰的章节层次，也能在修订版本中自然容纳新增段落、删除段落、句内增补和跨段合并等多种修改类型。"], "new": "为增强材料真实感，本测试文档将场景设置为政府或公共服务项目的正式报告体例。段落中既包含原则性表述，也包含可核对的指标、工作分工和风险提示，以便对比模块在长文档条件下同时处理 section、block、span、表格和图片对象。此外，在风险控制方面，建议把智慧水务任务拆分为准备期、建设期和优化期三个阶段，分别设置质量门槛、验收清单和例外处理机制。这样既能形成较清晰的章节层次，也能在修订版本中自然容纳新增段落、删除段落、句内增补和跨段合并等多种修改类型。"}
- `block_add`: {"type": "block_add", "target": "section_13", "index": 1, "text": "新增段落：补充对里程碑验收、资料归档要求和外部评估频率的说明，以测试 block add 识别能力。"}
- `span_add`: {"type": "span_add", "target": "section_13", "index": 1, "old": "新增段落：补充对里程碑验收、资料归档要求和外部评估频率的说明，以测试 block add 识别能力。", "new": "新增段落：补充对里程碑验收、资料归档要求和外部评估频率的说明，以测试 block add 识别能力。同时补充对阶段验收标准、归档格式和数据复核频率的说明。"}
- `image_move`: {"type": "image_move", "from": "section_12", "to": "section_13", "image": "image_53.png"}
- `table_move`: {"type": "table_move", "from": "section_03", "to": "section_04", "table_id": "table_03_01"}