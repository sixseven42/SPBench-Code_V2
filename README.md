# Seismic Benchmark Next

用于地震数据处理的深度学习框架。通过 YAML 配置组合数据处理、网络、损失和评价，完成训练、独立推理及结果可视化；支持随机噪声压制、插值、混叠压制、面波压制、多次波压制和初至拾取。

**[安装](docs/installation.md) · [第一个实验](docs/examples/random_noise.md) · [使用教程](docs/README.md) · [实验配置](configs/README.md) · [运行配置模板](configs/runtime/README.md)**

## 从数据到结果

```text
NPY / NPZ / SEG-Y → HDF5道集 → 数据划分与预处理 → 训练与验证
                                                     ↓ 权重
测试集或新的HDF5输入 → 推理 → 逆处理与拼接 → 指标、HDF5、图片
```

数据支持不同道数的道集；归一化、噪声或缺道构造、patch切分按配置顺序执行。已有权重可以直接预测新数据；有参考标签时可评价，无标签时只输出预测。

## 选择你的入口

| 想做什么 | 从这里开始 |
| --- | --- |
| 第一次使用，先跑通流程 | [U-Net随机噪声压制](docs/examples/random_noise.md)，含完整命令、配置讲解和实际运行图 |
| 查看完整规模的实验结果 | [SEG C3 U-Net 50轮实验](docs/examples/segc3_random_noise.md)：训练曲线、完整测试及局限 |
| 按正式配置学习其他五类任务 | [插值、面波、多次波、混叠、初至的逐步教程](docs/tasks.md#五类任务的完整配置教程) |
| 用自己的数据做实验 | [数据准备](docs/data.md) → [配置选择](configs/README.md) → [运行命令](docs/running.md) |
| 对照 YAML 理解各步骤和参数 | [按流程查阅手册](docs/README.md#按流程查阅配置与参数)，先看[数据划分](docs/reference/splitting.md)和[归一化](docs/reference/normalization.md) |
| 使用已有历史权重 | [按六任务选择历史推理配置](configs/reproduction/README.md) |
| 添加网络、损失或处理组件 | [扩展教程](docs/development/extending.md)与[模块接口](docs/development/README.md#已实现模块与扩展入口) |

普通网络共享训练入口；Pix2Pix与DDPM使用[特殊方法入口](configs/special/README.md)。批量实验支持顺序执行与[结果汇总](docs/experiments.md)。完整分布式训练尚未提供；各实验的适用条件和历史差异见配置说明（维护资料不随本仓库分发）。

## 文件夹怎么用

| 目录 | 内容 |
| --- | --- |
| [configs/](configs/README.md) | 六任务正式实验、导入和机器资源模板 |
| [examples/tutorial/](examples/tutorial/README.md) | 小数据、注释配置和扩展示例 |
| [docs/](docs/README.md) | 操作教程与详细参数手册 |
| [src/seismic/](src/seismic/README.md) | 公共组件、API和模块文档 |
| [src/seismic_special/](src/seismic_special/README.md) | 特殊方法的训练与采样流程 |
| [tests/](tests/README.md) | 测试与运行说明 |

数据、权重和运行结果保存在自己的目录或被Git忽略的`.local/`中。组件开发见[扩展指南](docs/development/README.md)。
