# 组 01 说明

- 主题：城市轨道交通
- 原版图片数：33
- 原版表格数：12
- 修订版图片数：33
- 修订版表格数：12

## 修改类型覆盖

- section_modify: 1
- block_add: 1
- block_split: 1
- span_modify: 1
- image_modify: 1
- table_modify: 1

## 关键修改明细

- `section_modify`: {"type": "section_modify", "target": "section_03", "old_title": "城市轨道交通专题03：保障机制", "new_title": "城市轨道交通专题03：保障机制（修订）"}
- `block_add`: {"type": "block_add", "target": "section_04", "index": 1, "text": "新增段落：补充对里程碑验收、资料归档要求和外部评估频率的说明，以测试 block add 识别能力。"}
- `block_split`: {"type": "block_split", "target": "section_05", "index": 1, "old": "从实施效果看，城市轨道交通相关任务通常呈现“前期准备长、集中建设快、验收优化慢”的节奏特征。若在制度、预算和采购三个环节之间缺乏联动，容易造成表格数据与正文描述不一致，因此本节要求在文本、表格和图片说明中保持同一语义主线。", "new_blocks": ["从实施效果看，", "拆分补充：城市轨道交通相关任务通常呈现“前期准备长、集中建设快、验收优化慢”的节奏特征。若在制度、预算和采购三个环节之间缺乏联动，容易造成表格数据与正文描述不一致，因此本节要求在文本、表格和图片说明中保持同一语义主线。"]}
- `span_modify`: {"type": "span_modify", "target": "section_06", "index": 0, "old": "结合前期调研结果，城市轨道交通专题06：保障机制提出应优先解决数据来源分散、过程留痕不足和责任链条不完整的问题。为保证论证具有可操作性，本段特别给出时间节点、责任单位、输出成果和风险缓释路径，便于在版本比对时识别改写、拆分和合并等细粒度变化。", "new": "结合前期调研结果，城市轨道交通专题06：保障机制提出应优先解决数据来源分散、过程留痕不足和责任链条不完整的问题。为保证论证具有可操作性，本段特别给出时间节点、责任单位、输出成果和风险缓释路径，便于在版本比对时识别改写、拆分和合并等细粒度变化。"}
- `image_modify`: {"type": "image_modify", "target": "section_08", "old_image": "image_36.png", "new_image": "image_55.png"}
- `table_modify`: {"type": "table_modify", "target": "section_10", "table_id": "table_10_01"}