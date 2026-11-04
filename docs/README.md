# Seismic Benchmark Next 使用教程

用深度学习处理地震数据：准备道集，选择网络和处理步骤，训练，再对测试集或新数据预测。支持随机噪声压制、插值、混叠压制、面波压制、多次波压制和初至拾取。

日常使用以 YAML 和命令行为主，不需要编写训练循环。已有权重可以直接预测；有干净参考时评价，没有标签时保存预测结果。

## 从用途到完整流程

先看[框架用途与数据流程](overview.md)：导入并组织道集 → 划分训练/验证/测试集合 → 构造观测与目标、归一化和切 patch → 训练 → 推理、逆处理和拼接 → 评价与保存。六类任务共用这些步骤，具体选择在各实验的配置中说明。

## 先跑一个小例子

先[安装](installation.md)，再运行[用 U-Net 压制随机噪声](examples/random_noise.md)。例子自动生成小数据，给出全部命令、实际结果图，以及从数据到评价的逐步解释。只需要 CPU，不需要历史数据或权重。

已经有含噪/干净配对数据时，可以看[配对数据小例子](quickstart.md)。不熟悉道集、patch 或 checkpoint 时，查[基本概念](overview.md)。

## 六个任务实验

| 你要做的事 | 从这里开始 |
| --- | --- |
| 压制随机噪声 | [SEG C3 U-Net：50轮实验](examples/segc3_random_noise.md)，下载入口暂留占位 |
| 重建缺失道 | [SEG C3 U-Net 插值](examples/segc3_interpolation.md) |
| 压制面波 | [SEG C3 DnCNN 面波](examples/segc3_ground_roll.md) |
| 压制多次波 | [total_nodw Attention U-Net](examples/total_nodw_multiples.md) |
| 压制混叠 | [T02_mod ResUNet](examples/t02_mod_blending.md) |
| 拾取初至 | [Halfmile ResUNet](examples/halfmile_first_break.md) |

五篇任务教程按指定正式配置讲解完整操作；目前未展示其完整预算训练的结果。小数据流程与任务选择见[六任务指南](tasks.md)，其他网络见[正式实验配置](../configs/README.md)。

已有历史权重可看[六任务复现配置](../configs/reproduction/README.md)；独立训练或采样方法见[特殊方法](../configs/special/README.md)。

## 按流程查阅配置与参数

详细手册以 YAML 为主线：先解释有哪些选择及适用情况，再对照配置讲参数、执行命令、函数和输入输出。当前[数据划分](reference/splitting.md)与[归一化](reference/normalization.md)已有这种逐项讲解；其他步骤可结合现有指南和参数表阅读。

| 步骤 | 操作与选择 | 参数对照 |
| --- | --- | --- |
| 读取、组织数据 | [准备自己的数据](data.md) | [来源、道头、组织与筛选](reference/data.md) |
| 划分集合 | [单位、道头、比例与指定成员](reference/splitting.md) | [data.split 逐项参数](reference/splitting.md#6-逐项参数) |
| 构造输入与目标、预处理 | [归一化的选择与逆处理](reference/normalization.md)及六任务实例 | [噪声、缺道、增益、目标、patch](reference/processing.md) |
| 选择网络并训练 | [组件组合](components.md)、[运行训练](running.md) | [模型](reference/models.md)、[损失与训练控制](reference/training.md) |
| 推理、恢复与评价 | [测试和新数据预测](running.md)、[读取结果](results.md) | [推理解释、指标与输出](reference/results.md) |

## 通用使用指南

完成第一个例子后，按需要阅读：

- [准备自己的数据](data.md)：导入 NPY、NPZ 或 SEG-Y，声明字段与采样信息。
- [理解实验配置](configuration.md)：把数据路径、机器资源与科学参数分开。
- [填写运行配置（--runtime）](../configs/runtime/README.md)：下载训练、测试、预测模板，填写数据、结果路径及设备。
- [选择组件](components.md)：更换网络、损失或处理方法。
- [训练、测试与预测](running.md)：原测试集、新外部数据及续训。
- [读取结果](results.md)：预测数组、评价指标和图像。
- [批量运行与汇总](experiments.md)：执行多份配置，整理结果。

## 参数与组件手册

需要查询某个字段时使用以下索引；完整注释配置见 [experiment.yaml](../examples/tutorial/experiment.yaml)。类型、默认值和约束与代码定义同步。

| 手册 | 内容 |
| --- | --- |
| [数据](reference/data.md) | 导入、字段、道头、筛选与划分 |
| [配置与资源](reference/configuration.md) | 实验结构、路径、设备与进程 |
| [数据处理](reference/processing.md) | 归一化、增益、噪声、缺道、目标与 patch |
| [模型](reference/models.md) | 网络及结构参数 |
| [训练](reference/training.md) | 输入输出适配、损失、优化器、调度器与训练控制 |
| [推理与评价](reference/results.md) | 逆处理、参考数据、指标与输出 |
| [批量运行](reference/batch.md) | 编排与结果收集 |
| [教学扩展](reference/extensions.md) | 示例组件的参数 |
| [历史协议](reference/history.md) | 已选历史权重的复现设置 |

## 开发与帮助

添加网络或组件，阅读[扩展示例](development/extending.md)和[模块接口](development/README.md)。运行中遇到问题，查[常见问题](troubleshooting.md)。

<a id="维护和覆盖检查"></a>
参数手册的生成和校验方法移至[开发说明](development/README.md#维护参数手册)。
