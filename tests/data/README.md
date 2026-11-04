# 导入、存储、筛选、划分与真实源读取

本目录按能力归属组织验收，独立公式和共用构造在../helpers；不从其他测试模块导入。

运行：`.venv/bin/python -m pytest -q tests/data`。外部数据条件、容差规则、路径迁移和扩展方式由[测试入口](../README.md)拥有。测试生成数据使用临时目录，不入Git；仅所选外部条件显式启用真实源。

C4a的test_receiver_lines.py验证原坐标距离、非零线号优先、无正距离、非连续同炮不合并、旧geometry精确对照、成对导入源索引及整炮field_group划分。共用SEG-Y写入器归helpers/segy.py。
