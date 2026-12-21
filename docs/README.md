# Seismic Benchmark Next 使用教程

本框架通过 YAML 配置组合地震数据处理、网络、损失和评价，完成训练、独立推理与结果输出。六类任务共享普通流程，任务特有的输入、目标和恢复方式由配置声明。

阅读顺序：**框架流程 → 六类任务实例 → 各步骤的配置和参数**。运行前完成[安装](installation.md)。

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

数据先导入为统一 HDF5 道集；训练命令内部按配置完成划分、样本构造、预处理和训练。已有权重可直接测试或预测新数据，随后逆处理、拼接并保存结果。中间的构造和预处理按需在内存中执行，不要求另存整份处理后数据。道集、patch、checkpoint 等术语见[基本概念](overview.md)。

<a id="六个任务实验"></a>

## 以六类任务为例

先用一个完整实验理解这些步骤。每篇均说明本实验的选择及理由，再给出配置、命令和每步产物。

| 任务 | 实验教程 | 对应配置 |
| --- | --- | --- |
| 随机噪声压制 | [SEG C3 U-Net](examples/segc3_random_noise.md) | [50 轮配置](../configs/random_noise/segc3_unet_clean_gather.yaml) |
| 插值 | [SEG C3 U-Net](examples/segc3_interpolation.md) | [segc3_unet.yaml](../configs/interpolation/segc3_unet.yaml) |
| 面波压制 | [SEG C3 DnCNN](examples/segc3_ground_roll.md) | [segc3_dncnn_level1.yaml](../configs/ground_roll/segc3_dncnn_level1.yaml) |
| 多次波压制 | [total_nodw Attention U-Net](examples/total_nodw_multiples.md) | [total_nodw_atten_unet.yaml](../configs/multiples/total_nodw_atten_unet.yaml) |
| 混叠压制 | [T02_mod ResUNet](examples/t02_mod_blending.md) | [t02_mod_res_unet.yaml](../configs/blending/t02_mod_res_unet.yaml) |
| 初至拾取 | [Halfmile ResUNet](examples/halfmile_first_break.md) | [halfmile_res_unet.yaml](../configs/first_break/halfmile_res_unet.yaml) |

随机噪声页展示已完成的 50 轮实验；其余五篇讲解选定正式配置的完整操作，尚未展示完整预算训练结果。正式训练需自备示例中列出的数据，历史回放还需对应权重。无需外部数据的示例见[快速开始](quickstart.md)。

<a id="参数与组件手册"></a>

<a id="按流程查阅配置与参数"></a>

## 按步骤说明配置与参数

每章按“这一步做什么 → 对应配置 → 选项与参数 → 命令及输入输出 → 函数接口”展开。参数类型、默认值和约束链接到代码 schema 生成的明细；示例取值不代表默认值或最优选择。

| 步骤 | 对应配置 | 本章内容 |
| --- | --- | --- |
| [1. 数据读取与组织](data.md) | 导入 YAML 的 `sources`、`organization`、`headers`、`metadata` | 文件格式、字段配对、道头读取、道集组织、采样信息 |
| [2. 数据筛选与划分](reference/splitting.md) | `data.selection`、`data.split` | 按道集、炮号组或 patch 分配；按比例、数量或指定成员划分 |
| [3. 输入与目标构造](samples.md) | `data.roles`、`task`、`data_pipeline` 的构造步骤 | 已有配对、合成噪声、三种缺道方式、信号或噪声监督 |
| [4. 预处理与样本组织](preprocessing.md) | `data_pipeline` 的幅值处理与 `patchify` | 时间增益、归一化范围、裁幅、窗口尺寸、重叠与有效性 |
| [5. 模型与训练](training.md) | `model`、适配器、`loss`、`optimizer`、`scheduler`、`trainer` | 网络超参数、更新规则、验证频率、保存与续训 |
| [6. 推理与恢复](running.md) | `inference` 与 test/predict runtime | 原测试集或新来源、预测含义、逆处理、拼接及初至提取 |
| [7. 评价与结果输出](results.md) | `evaluation`、`outputs` | 原幅值指标、初至指标、分带评价、图像、数值读取与汇总 |

实验配置、导入配置与 runtime 的分工见[配置说明](configuration.md)；公用路径及设备模板在 [configs/runtime](../configs/runtime/README.md)，完整公共字段见[配置与资源明细](reference/configuration.md)。各步骤直接链接自己的参数明细，无需另选一套组件目录。

训练中的完整验证道集与局部放大图见[验证图集](visualization.md)，参数与命令也由训练、结果章节链接。

## 补充资料

- 小型示例：[CPU U-Net 随机噪声](examples/random_noise.md)、[配对数据](quickstart.md)、[六任务小型示例与含义对照](tasks.md)。
- 更多实验：[六任务配置](../configs/README.md)、[组件替换](components.md)、[批量运行与汇总](experiments.md)。
- 历史与特殊方法：[旧权重推理](../configs/reproduction/README.md)、[历史参数](reference/history.md)、[特殊流程](../configs/special/README.md)。
- 开发与帮助：[扩展示例](development/extending.md)、[模块接口](development/README.md)、[教学组件参数](reference/extensions.md)、[常见问题](troubleshooting.md)。

<a id="维护和覆盖检查"></a>

文档维护与参数覆盖检查见[开发说明](development/README.md#维护参数手册)。
