# 开发扩展

添加网络、损失、处理或评价组件，先看[可运行的扩展示例](extending.md)。下表提供各模块接口与注册规则；配置项查[参数手册](../README.md#参数与组件手册)。

## 已实现模块与扩展入口

| 模块 | 文档 |
| --- | --- |
| 公共调用 | [API](../../src/seismic/README.md)、[CLI](../../scripts/README.md) |
| 数据 | [导入](../../src/seismic/data/importers/README.md)、[存储](../../src/seismic/data/storage/README.md)、[筛选](../../src/seismic/data/selection/README.md)、[划分](../../src/seismic/data/split/README.md)、[批次](../../src/seismic/data/loading/README.md) |
| 实验组件 | [处理](../../src/seismic/processing/README.md)、[网络](../../src/seismic/models/README.md)、[训练](../../src/seismic/training/README.md) |
| 结果 | [推理](../../src/seismic/inference/README.md)、[评价](../../src/seismic/evaluation/README.md)、[输出](../../src/seismic/outputs/README.md)、[验证图集](../../src/seismic/visualization/README.md) |
| 配置与编排 | [配置](../../src/seismic/config/README.md)、[底座](../../src/seismic/core/README.md)、[历史兼容](../../src/seismic/compat/README.md)、[批量与汇总](../../src/seismic/experiments/README.md) |
| 扩展与验证 | [特殊方法](../../src/seismic_special/README.md)、[测试](../../tests/README.md) |

## 维护参数手册

组件的类型、默认值和约束由代码 schema 定义；中文解释由 `docs/parameter_notes.yaml` 和 `docs/component_notes.yaml` 维护。更新组件时同步解释，然后生成并检查：

```bash
python scripts/generate_guide_reference.py
python scripts/generate_guide_reference.py --check
python -m pytest -q tests/test_guides.py tests/test_docs.py
```

`--missing` 列出缺少的中文解释，[coverage.json](../reference/coverage.json)记录参数覆盖。归一化和数据划分参考页的选择说明、例子与公式是手写正文；分别在 `GENERATED NORMALIZATION PARAMETERS`、`GENERATED SPLIT PARAMETERS` 的 BEGIN/END 标记间，由同一生成器维护逐项参数；新增约束若尚无可读的呈现方式会报错，需补充生成逻辑。


教程主线按数据读取、筛选划分、样本构造、预处理、模型训练、推理恢复、评价输出七步组织。各章引用所属schema参数明细，不手写第二套类型/默认规则；六任务实例保留完整操作，小型示例与开发材料列在首页末尾的补充资料。更新正文片段时需核对真实配置并验证所示命令/接口，导航调整同时检查既有锚点消费者。

独立可视化 schema 的两处参数表由 `python scripts/generate_visualization_reference.py` 生成，`--check` 只读校验；中文说明在该生成脚本的 NOTES 中，类型、默认和约束仍唯一来自 `seismic.visualization.schema`。修改图集参数时还需运行 `tests/workflow/test_visualization.py`。
