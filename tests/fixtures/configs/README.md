# 测试专用小配置

这里保存22份回归配置，负责以小尺寸和短预算验证已有组件组合；不提供正式效果实验或新的训练器。来源及逐文件迁移表见配置清理记录（维护资料不随本仓库分发）。配置字节与迁移前相同，实验名、模型、loss、处理和预算均保留。

| 子目录 | 数量 | 消费者 |
| --- | --- | --- |
| random_noise | 7 | C1/C2a六模型L1闭环、合成噪声处理 |
| interpolation | 4 | CAUNet/WRDL/ANet闭环、缺道mask处理 |
| ground_roll | 3 | DFB-CNN/Physics DNN/Enhanced闭环 |
| multiples | 1 | SAGAN共享训练/续训/预测 |
| first_break | 7 | 六个旧头/专用网络闭环及独立推理合同 |

教学同时使用的6份配置在[examples/tutorial](../../../examples/tutorial/README.md)，相关测试直接读取它们，不复制一份。该目录只是YAML文件归属，不新增默认参数或生产注册；全部字段/默认/约束由[src/seismic](../../../src/seismic/README.md)及所属schema拥有。普通命令仍可读取这些文件，但数据来源必须满足各配置角色/形状和划分，小配置不是大数据实验推荐值。

扩展时先查已有组件与测试消费者，再添加必要场景；不能为了让测试变快将正式配方改成小网络，或为迁移改变断言/容差。核验：`.venv/bin/python -m pytest -q tests/processing tests/workflow tests/training`，完整运行方式及外部条件见[测试入口](../../README.md)。
