# Seismic Benchmark Next

用于地震数据处理的深度学习框架。通过 YAML 配置组合数据处理、网络、损失和评价，完成训练、独立推理及结果可视化。支持随机噪声压制、插值、面波压制、多次波压制、混叠压制和初至拾取。

[安装](docs/installation.md) · [完整教程](docs/README.md)

## 框架流程

```mermaid
flowchart LR
  A[读取与组织] --> B[筛选与划分]
  B --> C[输入与目标构造]
  C --> D[预处理与样本组织]
  D --> E[模型与训练]
  E --> F[推理与恢复]
  F --> G[评价与输出]
```

六类任务共用普通训练、测试和预测入口，各步骤由配置明确组合。已有权重可以直接处理新数据；有参考标签时评价，无标签时保存预测。数据、权重和运行结果保存在自己的目录或被 Git 忽略的本机目录中。

## 以六类任务为例

每篇按完整流程介绍实验选择、配置参数、运行命令和每一步的输入输出。

| 任务 | 实验教程 |
| --- | --- |
| 随机噪声压制 | [SEG C3 U-Net](docs/examples/segc3_random_noise.md) |
| 插值 | [SEG C3 U-Net](docs/examples/segc3_interpolation.md) |
| 面波压制 | [SEG C3 DnCNN](docs/examples/segc3_ground_roll.md) |
| 多次波压制 | [total_nodw Attention U-Net](docs/examples/total_nodw_multiples.md) |
| 混叠压制 | [T02_mod ResUNet](docs/examples/t02_mod_blending.md) |
| 初至拾取 | [Halfmile ResUNet](docs/examples/halfmile_first_break.md) |

随机噪声页展示已完成的 50 轮实验；其余五篇讲解选定正式配置的完整操作，尚未展示完整预算训练结果。正式训练需自备示例中列出的数据，历史回放还需对应权重。无需外部数据的示例见[快速开始](docs/quickstart.md)。

## 按步骤说明配置与参数

| 步骤 | 配置内容 |
| --- | --- |
| [1. 数据读取与组织](docs/data.md) | 文件格式、字段含义、道头字节、道集组织、采样信息 |
| [2. 数据筛选与划分](docs/reference/splitting.md) | 筛选条件、道集／炮号组／patch、比例／数量／指定成员 |
| [3. 输入与目标构造](docs/samples.md) | 已有配对、随机噪声、缺道方式与比例、监督目标 |
| [4. 预处理与样本组织](docs/preprocessing.md) | 时间增益、归一化、patch 尺寸与步长、处理顺序 |
| [5. 模型与训练](docs/training.md) | 网络、损失、优化器、调度器、batch、验证与保存 |
| [6. 推理与恢复](docs/running.md) | 原测试集、新数据、权重加载、逆处理、拼接与输出解释 |
| [7. 评价与结果输出](docs/results.md) | 评价参考、指标、结果文件、可视化与汇总 |

各章对照 YAML 解释选项及参数，列出执行命令、输入输出和函数接口。配置文件分工与路径规则见[配置说明](docs/configuration.md)，机器路径与设备填写在[公用 runtime 模板](configs/runtime/README.md)。

## 补充资料

[小型 CPU 示例](docs/examples/random_noise.md) · [配对数据示例](docs/quickstart.md) · [其他实验配置](configs/README.md) · [批量实验](docs/experiments.md) · [历史权重复现](configs/reproduction/README.md) · [特殊流程](configs/special/README.md) · [开发扩展](docs/development/README.md) · [常见问题](docs/troubleshooting.md)
