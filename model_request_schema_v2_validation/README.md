# RequestUnit Final

这是一版基于“话语单元 -> 对象解析 -> 请求图 -> 规范化 RequestUnit”的最终实现。

## 设计原则

1. 不从单句直接抽 RequestUnit，而是先构建 `DiscourseUnit`
2. 对象解析使用 `carrier + facet + resolved_target`
3. 图构建只用强关系形成 RequestUnit，避免同一图/表不同 facet 误合并
4. 使用同块前文继承解决省略、代词和隐式 complaint

## 运行示例

```bash
python demo_final.py
```

## 输出

- Discourse Units
- Graph Edges
- Request Units


## LLM 可插拔接口

当前版本已经把 LLM 嵌入到主框架中，但默认不调用任何模型。

可用类：
- `BaseRequestUnitLLM`：统一接口
- `NullRequestUnitLLM`：默认空实现
- `PromptReadyLLMStub`：后续替换成真实 LLM 的占位类
- `LLMStageConfig`：按阶段开启/关闭 LLM

可插入阶段：
1. discourse enhancement
2. object refinement
3. edge reranking
4. request normalization

默认配置下行为与当前规则/图版本完全一致。


## Gold 数据集与测试

- `datasets/gold_request_units_v1.json`: 第一版 gold 标注集
- `request_unit_final/gold_dataset.py`: gold 数据加载器
- `validate_gold.py`: 基于 gold 的回归验证脚本
- `tests/`: pytest 测试模块

运行方式：

```bash
python validate_gold.py
pytest -q tests
```
