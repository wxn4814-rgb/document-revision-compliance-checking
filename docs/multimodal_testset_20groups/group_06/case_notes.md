# 组 06 说明

- 主题：海绵城市建设
- 原版图片数：33
- 原版表格数：12
- 修订版图片数：34
- 修订版表格数：13

## 修改类型覆盖

- section_modify: 1
- block_delete: 1
- block_add: 1
- span_delete: 1
- image_add: 1
- table_add: 1

## 关键修改明细

- `section_modify`: {"type": "section_modify", "target": "section_01", "old_title": "海绵城市建设专题01：阶段评估", "new_title": "海绵城市建设专题01：阶段评估（修订）"}
- `block_delete`: {"type": "block_delete", "target": "section_12", "index": 2, "text": "从实施效果看，海绵城市建设相关任务通常呈现“前期准备长、集中建设快、验收优化慢”的节奏特征。若在制度、预算和采购三个环节之间缺乏联动，容易造成表格数据与正文描述不一致，因此本节要求在文本、表格和图片说明中保持同一语义主线。"}
- `block_add`: {"type": "block_add", "target": "section_12", "index": 1, "text": "新增段落：补充对里程碑验收、资料归档要求和外部评估频率的说明，以测试 block add 识别能力。"}
- `span_delete`: {"type": "span_delete", "target": "section_12", "index": 0, "old": "围绕海绵城市建设，本节从目标定位、实施边界、既有基础和阶段性瓶颈四个方面展开说明。海绵城市建设专题12：实施基础部分强调用统一口径梳理项目底数，避免后续指标和口径发生偏移。当前材料显示，项目推进并非单点建设，而是要同步考虑建设计划、资金节奏、人员组织与跨部门协同机制，因此文本中保留了较多执行层面的约束条件。", "new": "围绕海绵城市建设，本节从目标定位、实施边界、既有基础和阶段性瓶颈四个方面展开说明。当前材料显示，项目推进并非单点建设，而是要同步考虑建设计划、资金节奏、人员组织与跨部门协同机制，因此文本中保留了较多执行层面的约束条件。"}
- `image_add`: {"type": "image_add", "target": "section_07", "image": "image_45.png"}
- `table_add`: {"type": "table_add", "target": "section_03", "table_id": "table_03_03"}