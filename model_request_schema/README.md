# RequestUnit Extractor (规则 + LLM + 校验)

目录说明：

- `models.py`：数据结构定义
- `config.py`：枚举、正则、锚点、停用短语等配置
- `segmenter.py`：规则切分逻辑
- `llm_client.py`：LLM 接口、mock 实现、可扩展的 API stub
- `validator.py`：规则校验与回退修复
- `extractor.py`：主提取器，串联切分、LLM 抽取、校验
- `demo.py`：演示入口

## 快速运行

```bash
python demo.py
```

## 接入真实 LLM

在 `llm_client.py` 中继承 `BaseLLMClient`，实现 `extract_fields(span: str) -> dict`。
然后在 `demo.py` 或你自己的业务代码中，将该 client 传给 `RequestUnitExtractorZHLLM` 即可。
