# LuBan-Meter

LuBan-Meter 用于评测生成式推理性能与模型服务质量。它保存原始结果，
计算指标并生成终端摘要及离线 HTML 报告。

- 支持 OpenAI 兼容服务的在线单轮、多轮评测，以及离线 vLLM Engine 性能评测。
- 支持 C-Eval、CMMLU、GSM8K、HumanEval、LCSTS、SQuAD 和 WikiText 质量评测。
- 通过统一 JSON 配置编排任务与 Case。

## 环境要求

Python 3.11 或以上。运行实际评测时，按场景准备模型、推理服务、数据集和
相关依赖。HumanEval 候选代码在 Docker 沙箱中运行。

## 快速开始

在仓库根目录、已激活的 Python 环境中执行。

```bash
python -m pip install -e .
luban-meter benchmarks list
luban-meter metrics list
```

运行评测可从[单任务示例](doc/usage.md#单任务)开始。

## 文档

- [使用手册](doc/usage.md)
- [架构与扩展指南](ARCHITECTURE.md)
- [指标说明](METRICS.md)

## 许可证

本项目采用 Apache-2.0 开源许可证。详见 [LICENSE](LICENSE)。
