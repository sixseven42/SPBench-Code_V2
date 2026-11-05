# Halfmile：用 ResUNet 拾取初至

读取 Halfmile 波形和初至阶跃标签，按炮内接收线段组织数据，训练带分割头的 ResUNet，输出初至概率和每道到时。完整实验配置是 [halfmile_res_unet.yaml](../../configs/first_break/halfmile_res_unet.yaml)，以下节选均来自它，每节先说明本实验的选择，再给输入、命令、配置和输出。

本页提供正式预算的操作方法：**20 轮训练**。目前已通过真实数据短流程验证，尚未完成这份配置的完整 20 轮训练，因此本页不列完整训练指标和曲线。运行后查看自己的产物，旧权重的历史指标不作为本实验结果。

## 准备与完整命令

**数据下载：待补充下载链接。** 先准备下节列出的原文件，放到 `/data/first-break/`。仓库不包含这些数据或权重。先完成[安装](../installation.md)，所有命令在仓库根目录、已激活的环境中执行。

复制现成导入及[运行模板](../../configs/runtime/README.md)，按第 1、2 节填写本机路径：

```bash
cp configs/first_break/import_halfmile.yaml configs/runtime/first_break-import.local.yaml
cp configs/runtime/train-runtime.yaml configs/runtime/first_break-train.local.yaml
cp configs/runtime/test-runtime.yaml configs/runtime/first_break-test.local.yaml
cp configs/runtime/predict-runtime.yaml configs/runtime/first_break-predict.local.yaml
```

`*.local.yaml` 已被 Git 忽略。科学参数仍使用上面链接的正式文件；runtime 只填写机器路径和资源。填好后，完整主线为：

```bash
seismic-import configs/runtime/first_break-import.local.yaml

CUDA_VISIBLE_DEVICES=0 seismic-train configs/first_break/halfmile_res_unet.yaml --runtime configs/runtime/first_break-train.local.yaml

CUDA_VISIBLE_DEVICES=0 seismic-test results/halfmile-res-unet/train/best.pt --manifest results/halfmile-res-unet/train/split_manifest.json --preparation existing --runtime configs/runtime/first_break-test.local.yaml

seismic-collect results/halfmile-res-unet/train results/halfmile-res-unet/test --output-dir results/halfmile-res-unet/report
```

导入文件和各运行目录必须是新路径。再次训练可以复用已准备的 HDF5，但需换一个结果目录名，并同步后续命令中的路径。当前没有独立预处理 CLI：训练和测试按配置执行处理流水线。

## 1. 读取与组织数据

**本实验的选择：** 先识别整炮，再按炮内接收线切段，避免将相距很远的接收点当作相邻道。指定文件有 690 炮、1,093,842 道，每道 751 点、采样 2 ms、起始时间 0 秒。接收线号全为 0，因此沿用相邻接收点原始 X/Y 距离规则：大于 max(1000,5×非零相邻距离中位数) 时切段，得到 5491 段。这个原始坐标阈值不自动解释为米，其他数据需要确认其适用性。

**输入：** `Halfmile_valid.sgy`、`Halfmile_valid_mask.sgy`。把 `configs/runtime/first_break-import.local.yaml` 填为：

```yaml
sources:
  input:
    path: /data/first-break/Halfmile_valid.sgy # 改成本机已有数据的绝对路径
    format: segy                        # 原始文件格式
    meaning: seismic_amplitude          # 该字段的物理含义
  target:
    path: /data/first-break/Halfmile_valid_mask.sgy # 改成本机已有数据的绝对路径
    format: segy                        # 原始文件格式
    meaning: first_break_step_mask      # 该字段的物理含义
    related_to: input                   # 与此输入逐道逐点对齐
primary_source: input                   # 以此来源确定道集组织、道头与采样
organization:
  name: receiver_lines  # 按炮内接收线段组织，规则见正文
  params:
    shot_header:
      name: ffid  # 保存炮号字段
      byte: 9                           # 道头起始字节，从 1 计数
      dtype: int32                      # 道头的整数类型
    line_header:
      name: receiver_line  # 保存接收线编号
      byte: 189                         # 道头起始字节，从 1 计数
      dtype: int32                      # 道头的整数类型
    x_header:
      name: raw_receiver_x  # 用于切段的接收点原始 X 坐标
      byte: 81                          # 道头起始字节，从 1 计数
      dtype: int32                      # 道头的整数类型
    y_header:
      name: raw_receiver_y  # 用于切段的接收点原始 Y 坐标
      byte: 85                          # 道头起始字节，从 1 计数
      dtype: int32                      # 道头的整数类型
    distance_floor: 1000.0              # 接收点距离阈值的下限，使用原始坐标数值
    median_multiplier: 5.0              # 非零相邻距离中位数的倍数
headers:
- name: trace_number  # 保存原道号
  byte: 13                              # 道头起始字节，从 1 计数
  dtype: int32                          # 道头的整数类型
output: /data/first-break/halfmile.h5   # 新字段名或输出文件路径
```

```bash
seismic-import configs/runtime/first_break-import.local.yaml
```

**样本与标签的选择：** target 是与波形对齐的二值 0→1 阶跃标签：初至之前为 0，从初至开始为 1。它不是“只在到时点为 1”的脉冲标签，也不是干净波形。标签不做幅值归一化。

**输出：** `/data/first-break/halfmile.h5`，含 `input` 和 `target`。 文件保留原幅值、采样和道位置，还没有划分、归一化或切 patch。导入 YAML 内的相对路径按配置所在目录解释，所以这里使用绝对数据路径；采样从 SEG-Y 读取，不手工改成其他间隔。

## 2. 设置本机资源

**本实验的选择：** 用单张 GPU，路径和资源与科学参数分开。`CUDA_VISIBLE_DEVICES=0` 选择可见 GPU；runtime 的 `device: cuda` 让程序使用 GPU。若使用 CPU，改为 `cpu` 并去掉命令前的设备选择。

**输入：** 第 1 节的 `halfmile.h5`。填写 `configs/runtime/first_break-train.local.yaml`：

```yaml
sources:
  prepared: /data/first-break/halfmile.h5  # 已准备好的 HDF5，匹配 data.source_alias
output_dir: results/halfmile-res-unet/train  # 本次操作独立的新输出目录
device: cuda  # 使用 GPU；也可按机器改为 cpu
num_workers: 2  # 数据加载子进程数
cache_bytes: 268435456  # 每个 worker 的缓存预算，256 MiB
num_threads: 2  # PyTorch CPU 计算线程数
```

填写 `configs/runtime/first_break-test.local.yaml`：

```yaml
output_dir: results/halfmile-res-unet/test  # 本次操作独立的新输出目录
device: cuda  # 使用 GPU；也可按机器改为 cpu
num_threads: 2  # PyTorch CPU 计算线程数
```

填写 `configs/runtime/first_break-predict.local.yaml`，供最后的新数据预测使用：

```yaml
output_dir: results/halfmile-res-unet/predict  # 本次操作独立的新输出目录
device: cuda  # 使用 GPU；也可按机器改为 cpu
num_threads: 2  # PyTorch CPU 计算线程数
```

**输出：** 三份运行 YAML，本节没有生成波形或权重。runtime 相对路径按命令启动目录解析；test 的数据来源由 `--manifest` 指定，predict 则由命令中的 HDF5 路径指定。

正式 batch 较大，需要相应显存。资源模板不承诺原 batch 在所有 GPU 都能运行；如需减小 batch，应复制实验配置、修改 `experiment.name` 和 `trainer.params.batch_size`，并为新设置保留独立结果。

## 3. 划分与预处理

### 3.1 划分完整数据

**本实验的选择：** 以炮号为单位、seed=42 随机分配 552／69／69 炮，约为 80%／10%／10%。同一炮的全部接收段进入同一集合，切 patch 不跨段。因为每炮段数不同，得到的段数为 4394／548／549。

**输入：** 已准备的 HDF5。**执行命令：** 第 4 节 `seismic-train` 会先按下面配置完成划分，不需另写划分脚本。

```yaml
data:
  source_alias: prepared                # 在 runtime.sources 中查找同名数据路径
  roles:                                # 左边是实验角色，右边是 HDF5 字段名
    input: input
    target: target
  split:
    unit: field_group                   # 按整道集或完整字段组分配
    group_fields: [ffid]                # 按这些道头字段分组
    assignment: random                  # 顺序、随机或明确指定成员
    seed: 42                            # 固定随机过程，具体用途见本节说明
    counts: [552, 69, 69]               # 训练、验证、测试的单位数量
```

| 集合 | 完整道集或接收段数 | patch 数 |
| --- | ---: | ---: |
| 训练 | 4394（552 炮） | 25852 |
| 验证 | 548（69 炮） | 3240 |
| 测试 | 549（69 炮） | 3236 |

**输出：** 训练目录中的 `split_manifest.json`，记录实际成员；表中的 patch 由下一步构建，不是划分算法重新分配的单位。

### 3.2 构建网络样本

**本实验的选择：** 依次执行 **确定标签损失有效性 → 输入对称裁幅 → 输入逐段归一化 → 段内切 patch**。先从完整标签道判断有效性：整道完整全零不参与训练/验证损失；有初至道的初至前全零 patch 仍正常参与。已有无效位置不会被恢复为有效。随后按当前段 input 绝对值的 99.5 百分位裁幅，再用裁幅后的最大绝对值缩放，只处理 input。

```yaml
data_pipeline:
- id: label_validity                    # 当前处理步骤的唯一标识
  name: first_break_label_validity  # 根据完整标签道确定损失有效性
  stages: [train, validation]           # 仅在列出的阶段执行；未填写则四阶段均执行
  params:
    field: target                       # 用于确定损失有效性的标签字段
- id: clip                              # 当前处理步骤的唯一标识
  name: clip_symmetric  # 按输入绝对值阈值对称裁幅
  params:
    state_source: input                 # 只用该输入字段计算统计量
    apply_to: [input]                   # 哪些字段接受这一步处理
    percentile: 99.5                    # 输入绝对值的裁幅百分位
- id: scale                             # 当前处理步骤的唯一标识
  name: normalize  # 对指定字段归一化
  params:
    method: max_abs                     # 归一化公式
    scope: gather                       # 统计范围：训练总体或当前完整道集
    state_source: input                 # 只用该输入字段计算统计量
    apply_to: [input]                   # 哪些字段接受这一步处理
    epsilon: 1.0e-06                    # 分母下限或指标稳定项，具体作用见正文
- id: windows                           # 当前处理步骤的唯一标识
  name: patchify  # 切成固定大小的窗口
  params:
    size: [128, 512]                    # patch 的道数、时间样点数
    stride: [64, 256]                   # 道方向、时间方向的窗口步长
```

上述列表从上到下执行。每个样本是 `[道,时间]`，组成 batch 后为 float32 `[B,1,128,512]`。输入和目标的预处理由 `apply_to` 明确指定，不能把标签自动当作归一化统计来源。

每块 128×512、步长 64×256，短段不足尺寸时由数据层补齐并记录结构有效性，补齐不算真实标签。全零标签的训练规则只对 train/validation 生效；测试到时评价另按完整道真值规则统计。

**输出：** 内存中的处理后样本、状态与 patch，原 HDF5 不变；不额外保存一份完整的“归一化数据集”。全局状态如有拟合，会随 checkpoint 保存。

## 4. 训练与验证

**本实验的选择：** 使用 `first_break_res_unet`，即带初至分割头的 ResUNet，基础通道数 32、四级下采样。输出单通道 logits，不是干净波形；不能直接换成普通波形 `res_unet` 并继续使用相同权重。

实验名称、任务含义和随机种子由这几项声明：

```yaml
format: seismic-next-experiment         # 实验配置格式
schema_version: 1                       # 配置版本
experiment:                             # 本次实验的名称和随机种子
  name: halfmile_res_unet_seed42_v4  # 本实验标识，改变科学设置时另起名称
  seed: 42                              # 固定随机过程，具体用途见本节说明
task:
  name: first_break_picking  # 任务类别：初至拾取
  target_meaning: first_break_step_mask # 训练标签的物理含义
  output_meaning: first_break_probability # 解释及恢复后的最终输出含义
```

网络及字段映射：

```yaml
model:
  name: first_break_res_unet  # 带初至分割头的 ResUNet
  params:
    in_channels: 1                      # 网络输入通道数
    out_channels: 1                     # 网络输出通道数
    base_channels: 32                   # 基础特征通道数
    depth: 4                            # 网络深度，具体含义见本节网络说明
model_input:
  name: field_mapping  # 把数据字段传给模型参数
  params:
    fields:                             # 模型参数到样本字段的映射
      x: input                          # 网络的 x 参数读取 input
model_output:
  name: tensor  # 模型输出为单个主张量
  params: {}
```

`field_mapping` 把样本 input 传给模型参数 x；`tensor` 表示模型直接返回主预测张量，`params: {}` 表示该组件没有额外参数。

**损失与优化的选择：** 使用 0.5×BCE + 0.5×Dice，兼顾逐点分类和阶跃区域重合；Dice 平滑项为 1，不设置额外正类权重。AdamW 学习率 0.0001、权重衰减 0.00001；20 轮余弦下降到 0.000001，训练和推理 batch 为 64。这些参数沿用所选实验，教程不将其描述为所有数据的最优组合。

```yaml
loss:
  name: bce_dice  # 二元交叉熵和 Dice 的加权组合
  params:
    bce_weight: 0.5                     # BCE 损失的权重
    dice_weight: 0.5                    # Dice 损失的权重
    smooth: 1.0                         # Dice 平滑项
    pos_weight: null                    # null 表示不额外给正类加权
optimizer:
  name: adamw  # AdamW 优化器
  params:
    lr: 0.0001                          # 初始学习率
    weight_decay: 1.0e-05               # 权重衰减系数
scheduler:
  name: cosine  # 按余弦曲线调整学习率
  params:
    min_lr: 1.0e-06                     # 余弦调度的最低学习率
    t_max: 20                           # 余弦调度的总轮数
trainer:
  name: supervised  # 公共监督训练器
  params:
    validation_interval: 10             # 每多少个完整 epoch 验证；末轮也验证
    epochs: 20                          # 完整训练轮数
    batch_size: 64                      # 每批 patch 数；训练与推理分别设置
    shuffle: true                       # 训练时打乱 patch 顺序
    grad_clip: 1.0                      # 梯度范数裁剪上限
    max_train_batches: null             # null 表示每轮不截断训练批数
    max_validation_batches: null        # null 表示不截断验证批数
    checkpoint_interval: 1              # 周期权重间隔；末轮也保存
```

**输入：** 当前实验 YAML、train runtime 和划分后的样本。执行一次训练命令即可同时完成第 3 节：

```bash
CUDA_VISIBLE_DEVICES=0 seismic-train configs/first_break/halfmile_res_unet.yaml --runtime configs/runtime/first_break-train.local.yaml
```

`max_train_batches` 与 `max_validation_batches` 为 null，表示遍历完整集合；训练打乱 patch，验证有序。每 10 轮及末轮完整验证，以验证损失选择 best，测试集不参与选择。

**输出：** `results/halfmile-res-unet/train/`。

| 文件 | 用途 |
| --- | --- |
| `best.pt` | 验证损失最低的权重，供 test/predict 使用 |
| `epoch_NNNN.pt` | 每 1 轮及末轮保存；编号从 0 开始 |
| `history.json`、`run.log` | 每轮损失与训练日志 |
| `split_manifest.json` | 实际集合成员与来源 |
| `resolved_config.yaml` | 含默认值的实际配置，便于核对 |

此初至配置没有训练中的波形监控，`history.json` 可查看每轮损失。只在第 10、20 轮验证，因此 best 也只在这两次验证中比较；每轮仍保存训练状态。

保存与显示配置如下；`max_figures` 限制推理图片数，不限制预测或评价数量。

```yaml
outputs:
  name: hdf5  # 用 HDF5 保存数值预测
  params:
    max_figures: 5                      # 最多生成多少张测试或预测道集图
```

### 可选：完整验证道集与局部放大图

**本实验的选择：** 固定 1 个验证道集用于跨轮比较，再随机选 1 个验证道集和其中 4 个局部窗，观察其他位置。图中的一个道集是导入时得到的接收线段，不是重新拼回的整炮；对照青色真值和红色预测检查漏检与到时偏差。

**输入：** 上面的 `results/halfmile-res-unet/train`、其中的权重和划分清单、原 HDF5。只读取 validation，保留原预处理与逆处理，不再划分数据。

本例每 1 轮保存权重，因此可以直接使用默认每 10 轮及末轮的展示设置。

复制公用运行模板：

```bash
cp configs/runtime/visualize-runtime.yaml configs/runtime/halfmile-res-unet-visualize.local.yaml
```

在副本中将以下路径改为本例，其他资源参数及其作用见[可视化手册](../visualization.md#输入训练目录和两份配置)：

```yaml
train_dir: results/halfmile-res-unet/train      # 已有训练目录
output_dir: results/halfmile-res-unet/gallery  # 独立的新图集目录
checkpoint: null                  # 扫描周期权重；单独看 best 时填其路径
sources: null                     # 读取原 HDF5；搬家时填原文件的新路径数组
device: cpu                       # 与训练独立的出图进程
```

补齐现有权重的图像：

```bash
seismic-visualize configs/visualization/validation.yaml --runtime configs/runtime/halfmile-res-unet-visualize.local.yaml
```

训练期间可在另一终端给同一命令加 `--watch`，持续跟随新保存权重。未保存轮次会在状态中列明；不通过重新训练补造。原有监控图和曲线继续保留。

**输出与阅读：** 打开 `results/halfmile-res-unet/gallery/README.md`，每轮通常有两张整集图和四张局部图；`selection.json` 记录成员与裁剪位置，`predictions.h5` 保留完整结果。概率与到时先在完整段上恢复，再裁局部图；无真值或漏检道不补画假到时。这些成员的指标仅用于观察，完整测试仍执行下一节命令。参数、重试和失败处理见[图集手册](../visualization.md)。

## 5. 测试、恢复与评价

**本实验的选择：** 使用验证最优 `best.pt`，对原来留出的 69 炮中的 549 个接收段，共 3236 个 patch 测试。

**输入：** 权重、训练保存的划分清单，以及清单引用的数据文件。

```bash
CUDA_VISIBLE_DEVICES=0 seismic-test results/halfmile-res-unet/train/best.pt --manifest results/halfmile-res-unet/train/split_manifest.json --preparation existing --runtime configs/runtime/first_break-test.local.yaml
```

`--preparation existing` 表示直接使用文件中已有的 input 和评价参考。权重已经绑定模型和处理配置，因此此命令不再传训练 YAML，也不再次训练。

**预测与恢复的选择：** 读取留出炮的所有接收段，按每段输入裁幅和归一化后切片。网络 logits 先经过 sigmoid 转为概率，重叠窗口概率平均拼成完整段，再逐道取 **第一次概率≥0.5** 的样点作为初至。没有达到阈值则记录未检出。概率不做波形反归一化，也不从 input 相减；到时秒值为 `t0 + sample×dt`。

```yaml
inference:
  batch_size: 64                        # 每批 patch 数；训练与推理分别设置
  interpretation:
    name: first_break  # 将 logits 解释为概率及初至到时
    params:
      input_domain: logits              # 模型输出 logits，需先转为概率
      threshold: 0.5                    # 概率首次达到此阈值时判为初至
```

**评价的选择：** 只评价有完整有效初至真值的道。`coverage` 是有真值道中的检出率，`hit_rate` 是误差落在 ±1/3/5/7/9 个采样点内的比例，漏检也计入分母并算失败。2 ms 采样下这些容限对应 ±2/6/10/14/18 ms。

`mae_conditional`、`rmse_conditional` 和有符号 `mbe_conditional` 只统计成功检出道，单位为采样点；MBE 为预测减真值，正值表示偏晚。必须同时查看检出和漏检数量。全零无到时标签、不完整标签会单列并排除到时真值总体。汇总按有效道计数合并，不把各段指标简单等权平均。

```yaml
evaluation:
  name: first_break_picks  # 完整道的初至检出和到时误差评价
  params:
    metrics: [coverage, hit_rate, mae_conditional, rmse_conditional, mbe_conditional] # 要报告的指标
    tolerances: [1, 3, 5, 7, 9]         # 命中误差容限，单位为采样点
```

**输出：** `results/halfmile-res-unet/test/`。

| 文件 | 内容 |
| --- | --- |
| `predictions.h5` | 完整段概率、pick_sample、pick_time_seconds、覆盖与有效性 |
| `metrics.json` | 总体汇总及逐段指标、有效数量 |
| `metrics.csv` | 可用表格软件打开的逐段指标 |
| `gather_00000.png` 等 | 最多五张输入、概率及初至取点图 |

最简单的查看方式是打开 PNG 和 CSV；数值读取示例：

```python
import json
from seismic.outputs import read_predictions

root = "results/halfmile-res-unet/test"
with open(root + "/metrics.json") as handle:
    print(json.load(handle)["summary"])
first = next(iter(read_predictions(root + "/predictions.h5")))
print(first.prediction.shape, first.domain)  # [trace,time], probability
pick = first.additional["pick_sample"]
print(pick.values[pick.prediction_valid])   # 零基采样点
seconds = first.additional["pick_time_seconds"]
print(seconds.values[seconds.prediction_valid])
```

## 6. 汇总并查看本次结果

**本实验的选择：** 将训练记录和测试结果放在一起查看。损失记录看训练过程，到时指标与概率图共同判断检出情况。这些产物需要实际运行产生，本页不放其他配置的结果图充当本次结果。

**输入：** 已完成的 train 和 test 目录。

```bash
seismic-collect results/halfmile-res-unet/train results/halfmile-res-unet/test --output-dir results/halfmile-res-unet/report
```

**输出：** `results/halfmile-res-unet/report/results.csv`、`results.json` 和 `results.md`。汇总只读取已有产物，不重新推理或计算新指标；更多读取方式见[结果说明](../results.md)。

## 7. 可选：预测自己的新数据

**本节的选择：** 复用权重与处理设置，直接预测全部新输入，不重新划分、训练或生成标签。

**输入：** 准备原幅值 `new_input.npy`，形状为 `[道集数,道数,时间样点数]`，或单集二维 `[道数,时间样点数]`。初至数据每个数组应已经是一个接收段；若使用新的整炮 SEG-Y，可复用前面的 receiver_lines 导入配置，仅保留 input 来源并修改输出路径。

将下面保存为 `configs/runtime/first_break-external-import.local.yaml`。本例填写相同的采样信息；自己的数据应改成真实 dt/t0。

```yaml
sources:
  input:
    path: /data/first-break/new_input.npy # 改成本机已有数据的绝对路径
    format: npy                         # 原始文件格式
    meaning: seismic_amplitude          # 该字段的物理含义
primary_source: input                   # 以此来源确定道集组织、道头与采样
organization:
  name: array  # 数组第一轴为道集；二维数组视为一集
  params: {}
metadata:
  dt_seconds: 0.002                     # 实际采样间隔，单位秒
  t0_seconds: 0.0                       # 第一个采样点的实际时间，单位秒
output: /data/first-break/external.h5   # 新字段名或输出文件路径
```

```bash
seismic-import configs/runtime/first_break-external-import.local.yaml

CUDA_VISIBLE_DEVICES=0 seismic-predict results/halfmile-res-unet/train/best.pt /data/first-break/external.h5 --runtime configs/runtime/first_break-predict.local.yaml
```

**输出：** `results/halfmile-res-unet/predict/` 的数值预测和图片。概率和到时沿用原阈值与解释规则。没有评价参考时，指标状态为 `not_applicable`，不生成虚假的零分。新数据的效果需结合相应参考判断。

## 参数与进一步阅读

完整设置始终以 [halfmile_res_unet.yaml](../../configs/first_break/halfmile_res_unet.yaml) 为准。类型、默认值和约束见[导入/划分](../reference/data.md)、[预处理](../reference/processing.md)、[模型](../reference/models.md)、[训练](../reference/training.md)、[推理/评价/输出](../reference/results.md)。想使用旧权重时，另看[本任务历史推理入口](../../configs/reproduction/first_break/README.md)；普通训练配置不负责转换旧 checkpoint。
