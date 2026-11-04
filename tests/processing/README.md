# 预处理、统计隔离、目标/观测构造与patch

本目录按能力归属组织验收，独立公式和共用构造在../helpers；不从其他测试模块导入。

运行：`.venv/bin/python -m pytest -q tests/processing`。外部数据条件、容差规则、路径迁移和扩展方式由[测试入口](../README.md)拥有。测试生成数据使用临时目录，不入Git；仅所选外部条件显式启用真实源。
