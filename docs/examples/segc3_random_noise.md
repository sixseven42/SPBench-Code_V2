# SEG C3：用 U-Net 压制随机噪声

本例沿用[小数据 U-Net 教程](random_noise.md)的流程，换成完整 SEG C3 合成地震数据：从干净道集生成含噪输入，训练 U-Net 直接预测干净信号，再在测试集上恢复原幅值并评价。

使用的是[已完成的 50 轮实验配置](../../configs/random_noise/segc3_unet_clean_gather.yaml)。下面每节先说明本实验的选择及理由，再按“输入 → 命令 → 配置含义 → 输出”介绍操作。照着运行后，你会得到数据集、模型权重、测试指标和波形图。

## 准备数据与配置文件

**数据下载：待补充下载链接。** 目前请自行准备 `SEG_45Shot_shots1-9.sgy`，放到 `/data/segc3/`；如果存放位置不同，修改下文的绝对路径。代码仓库暂不提供数据或权重下载。

先完成[安装](../installation.md)，激活环境，所有命令都在**仓库根目录**运行。本例推荐 GPU；已有运行使用一张 A100，50 轮约 52 分钟。建议预留至少 15 GB 磁盘保存数据、逐轮权重和结果。

实验需要三类配置：

| 配置 | 决定什么 | 本例使用的文件 |
| --- | --- | --- |
| 导入配置 | 读哪个原始文件、每集多少道、保存哪些道头 | [SEG-Y 导入模板](../../configs/reproduction/random_noise/import_seg45.example.yaml) |
| 实验配置 | 数据划分、加噪、归一化、网络、训练和评价参数 | [segc3_unet_clean_gather.yaml](../../configs/random_noise/segc3_unet_clean_gather.yaml) |
| 运行配置（runtime） | 本机数据路径、输出目录、CPU/GPU 和加载资源 | [train/test/predict 模板](../../configs/runtime/README.md) |

先复制模板，随后按第 1、2 节填写路径和资源：

```bash
cp configs/reproduction/random_noise/import_seg45.example.yaml configs/runtime/segc3-import.local.yaml
cp configs/runtime/train-runtime.yaml configs/runtime/segc3-train.local.yaml
cp configs/runtime/test-runtime.yaml configs/runtime/segc3-test.local.yaml
```

公用模板随仓库提供；`configs/runtime/*.local.yaml` 是你填写后的本机副本，Git 会忽略它们。实验配置直接使用原文件，不需要另写生成配置的 Python 程序。

## 完整运行命令

**先完成下面第 1、2 节的 YAML 填写，再依次执行：**

```bash
# 读取 SEG-Y，组织成统一 HDF5 数据集。
seismic-import configs/runtime/segc3-import.local.yaml

# 划分、预处理、训练与验证。
CUDA_VISIBLE_DEVICES=0 seismic-train configs/random_noise/segc3_unet_clean_gather.yaml --runtime configs/runtime/segc3-train.local.yaml

# 在留出的测试集上推理、反归一化、拼接并评价。
CUDA_VISIBLE_DEVICES=0 seismic-test results/segc3-unet-50/train/best.pt --manifest results/segc3-unet-50/train/split_manifest.json --preparation synthetic --runtime configs/runtime/segc3-test.local.yaml

# 根据训练日志和测试预测绘图，不重新训练。
python examples/segc3_random_noise/plot_results.py --source /data/segc3/clean.h5 --train-dir results/segc3-unet-50/train --test-dir results/segc3-unet-50/test --output results/segc3-unet-50/figures

# 汇总已保存的运行结果。
seismic-collect results/segc3-unet-50/train results/segc3-unet-50/test --output-dir results/segc3-unet-50/report
```

每个输出文件或运行目录都应是新路径。重新训练时统一更换 `segc3-unet-50`，已经导入的 `clean.h5` 可以复用，无需重复导入。首次阅读可以按以下各节逐条执行，不必一次运行全部命令。

## 1. 读取并组织数据集

**本实验的选择：每 201 道组成一个道集，同时保留炮号 FFID。** 这样沿用本数据的实验组织方式，每个样本保留一段多道波形；FFID 则供后续按炮分组。这里的“一个道集”不等于“一炮”：本文件同一炮号下有 201 个这样的道集。

**输入：** `/data/segc3/SEG_45Shot_shots1-9.sgy`，其中保存干净波形。

打开 `configs/runtime/segc3-import.local.yaml`，填写为：

```yaml
sources:
  clean:                              # 导入后 HDF5 中的字段名
    path: /data/segc3/SEG_45Shot_shots1-9.sgy
    format: segy                      # 原文件格式
    meaning: clean                    # 该字段是干净信号
primary_source: clean                 # 以此来源确定道集组织和道头
organization:
  name: fixed_traces                  # 保持文件顺序，按固定道数分组
  params:
    traces_per_gather: 201             # 每 201 道组成一个道集
headers:
- name: ffid                          # 保留炮号，后面按它划分数据集
  byte: 9                             # SEG-Y 道头内的起始字节，从 1 计数
  dtype: int32                        # 按 32 位整数读取
output: /data/segc3/clean.h5            # 新建的统一数据文件
```

执行：

```bash
seismic-import configs/runtime/segc3-import.local.yaml
```

**输出：** `/data/segc3/clean.h5`，含 1809 个道集。每集为 `float32[201, 625]`，即 201 道、每道 625 个时间样点；真实采样间隔从 SEG-Y 读取，为 **8 ms**。文件同时保存 `clean` 波形、`ffid` 道头及原道位置。

这一步只读取和组织数据，还没有划分集合、添加噪声、归一化或切 patch。导入模板虽然位于 `reproduction` 目录，但这里调用的是公共 `seismic-import`，不需要旧代码或旧权重。导入配置里的相对路径按配置文件所在目录解释，因此本例用绝对数据路径。

## 2. 指定运行路径与设备

**本实验的选择：科学参数与机器设置分开，用单张 GPU 运行。** 模型和数据处理留在实验 YAML，路径与资源放在 runtime，换机器时便于复用实验设置。下面的加载进程数和缓存是本例使用的资源配置，可按机器调整。

**输入：** 上一步的 `clean.h5` 和训练、测试两份 runtime 模板。本节只填写 YAML，不执行训练。

将 `configs/runtime/segc3-train.local.yaml` 填为：

```yaml
sources:
  prepared: /data/segc3/clean.h5        # prepared 与实验的 source_alias 对应
output_dir: results/segc3-unet-50/train # 保存此次训练的全部产物
device: cuda                         # 使用 GPU；CPU 改为 cpu
num_workers: 2                        # 两个数据加载子进程
cache_bytes: 268435456                 # 每个 worker 最多缓存 256 MiB 道集数组
num_threads: 2                        # PyTorch CPU 计算线程数
```

将 `configs/runtime/segc3-test.local.yaml` 填为：

```yaml
output_dir: results/segc3-unet-50/test  # 测试输出到独立的新目录
device: cuda
num_threads: 2
```

测试文件不用再写 `sources`：测试命令中的 `--manifest` 指向训练保存的测试成员清单，其中记录了来源。`CUDA_VISIBLE_DEVICES=0` 选择第 0 张可见 GPU，`device: cuda` 让程序在 GPU 上运行；使用 CPU 时改为 `cpu` 并去掉命令前的设备选择即可。

**输出：** 两份填写好的 runtime YAML。这里不会生成波形或权重。runtime 的相对路径按**运行命令时的目录**解析；本例始终在仓库根目录执行。`--runtime` 不设置学习率、batch size 或轮数，这些由下一节的实验配置决定。

## 3. 划分与预处理：训练命令自动执行

**本实验的选择：先划分，再按“加噪 → 构造目标 → 归一化 → 切片”的顺序准备样本。** 先确定每个集合的成员，再从完整道集构造观测和窗口，便于保持训练、验证、测试的分工，并在测试时重建相应处理。

**输入：** `clean.h5` 和 [segc3_unet_clean_gather.yaml](../../configs/random_noise/segc3_unet_clean_gather.yaml)。下面是该文件的配置节选，只用于对照阅读，无需另外保存。

**对应命令：** 第 4 节的 `seismic-train` 会执行本节全部步骤。当前没有单独的预处理 CLI，也不需要先生成另一份“归一化数据集”。

### 3.1 先划分完整道集

**本实验的选择：按炮号划分，明确指定 7 个炮号训练、1 个验证、1 个测试。** 同一炮号的全部道集进入同一个集合，再在集合内切 patch，避免同一炮的数据同时用于训练和测试。明确指定成员是为了保持这组已完成实验的划分；框架也支持下面介绍的比例划分。

```yaml
data:
  source_alias: prepared               # 从 runtime.sources.prepared 找到 HDF5
  roles:
    clean: clean                       # 实验 clean 对应文件中的 clean 字段
  split:
    unit: field_group                  # 同组道集分配到同一个集合
    group_fields: [ffid]               # 按炮号分组
    assignment: explicit               # 明确指定各集合有哪些组
    members:
      train: [0, 4, 8, 2, 6, 1, 3]
      validation: [5]
      test: [7]
```

这里的数字是 **FFID 首次出现顺序的零基索引**，不是炮号值。指定文件的 FFID 顺序为 `[1, 34, 10, 35, 2, 36, 13, 37, 3]`，因此索引 5 是 FFID 36，索引 7 是 FFID 37。这份划分适用于本例来源；换数据时需重新设计划分。

| 集合 | FFID | 完整道集数 | 切片后 patch 数 |
| --- | --- | ---: | ---: |
| 训练 | 1、2、3、10、13、34、35 | 1407 | 16884 |
| 验证 | 36 | 201 | 2412 |
| 测试 | 37 | 201 | 2412 |

测试集合在训练期间不参与更新或选择最佳权重。划分产物保存为 `train/split_manifest.json`。

**如果希望按炮号比例划分：** 可以将实验 YAML 中整个 `data.split` 块替换成下面这一块，删除原 `members`，其余配置保持原位。此片段仅展示可选设计，本页实际结果仍来自上面的固定 7／1／1 划分。

```yaml
split:
  unit: field_group                   # 以一个炮号及其全部道集为分配单位
  group_fields: [ffid]                # 同一来源内，相同 FFID 的道集归为一组
  assignment: random                 # 随机分配炮号组
  ratios: [0.7, 0.15, 0.15]           # 训练、验证、测试的炮号数量比例
  seed: 42                           # 固定此次随机划分
```

例如有 100 个炮号，这会选 70 个用于训练、15 个验证、15 个测试；选中炮号下的全部道集一起进入对应集合。**70% 指炮号数量，不保证波形数据量恰好占 70%**，因为不同炮的数据量可能不同。

本例只有 9 个炮号，比例需要取整，实际会分成 **6／2／1 个炮号**，对应 **1206／402／201 个道集**。程序先取各比例对应数量的整数部分，再按小数余量从大到小分配剩余名额；余量相同时按训练、验证、测试顺序分配。三个集合都必须非空。

当前分组限于同一个来源文件，不会自动合并不同文件中同名的炮号。只想按炮号首次出现的顺序分配时，可以改为 `assignment: sequential` 并移除 `seed`，比例写法相同。采用新划分时应重新训练并使用新的输出目录，不能把上面的原实验指标当作新划分的结果。

### 3.2 构造含噪输入和干净目标

**本实验的选择：添加固定的 5 dB 高斯噪声，让网络直接预测干净信号。** 已有 clean 可以同时作为合成观测的基础和监督参考。固定噪声使同一道集在各轮使用相同观测，便于比较训练进展；5 dB 是这组实验选定的噪声条件，并不代表所有噪声强度。

`data_pipeline` 按列表顺序执行。前两步为：

```yaml
- id: noise                           # 该步骤的唯一标识
  name: add_noise                     # 使用加噪组件
  stages: [train, validation, test]    # 只在这些阶段合成噪声
  params:
    source: clean                     # 以完整干净道集生成观测
    output: input                     # 含噪结果命名为 input
    kind: gaussian                    # 高斯随机噪声
    snr_db: 5                         # 按道集方差设定 5 dB 的噪声强度
    seed: 42                          # 与来源身份一起确定随机序列
    refresh: fixed                    # 同一道集各轮使用固定噪声
- id: target
  name: target
  stages: [train, validation, test]
  params:
    source: clean
    output: target                    # 生成用于损失计算的目标
    kind: copy                        # 直接复制干净信号
```

得到一对波形：`input = clean + noise`，`target = clean`。网络学习预测干净信号。本例不做时间增益，也不把噪声本身作为网络输出。

这两个步骤都没有 `predict` 阶段：以后用自己的含噪数据预测时，程序直接读取已有 `input`，不会再添加一次噪声，也不要求有 `clean` 标签。

### 3.3 共享输入尺度，再切 patch

**本实验的选择：按含噪输入的整道集最大绝对值归一化，再切成重叠窗口。** 输入与目标共用尺度，既保持两者的幅值关系，也使无标签推理能从输入得到所需尺度。128×256 的 patch 将整集处理拆成固定大小的网络输入；64×128 的步长让相邻窗口重叠，恢复时对重叠预测取平均。

接下来的两步为：

```yaml
- id: scale
  name: normalize
  params:
    method: max_abs                   # 用最大绝对值缩放
    scope: gather                     # 每个完整道集计算一个尺度
    state_source: input               # 只从含噪输入计算尺度
    apply_to: [input, target]          # 输入和目标使用同一个尺度
- id: windows
  name: patchify
  params:
    size: [128, 256]                  # 每块为 128 道 × 256 时间样点
    stride: [64, 128]                 # 道方向步进 64，时间方向步进 128
```

设 `s = max(max(abs(input)), 1e-6)`，送入网络的是 `input / s`，损失参考为 `target / s`。干净目标不另算自己的尺度；推理时会用保存的当前输入尺度恢复幅值。详见[归一化说明](../reference/normalization.md)。

每个 `[201, 625]` 道集得到 12 个 patch，末端窗口贴合边界。组成 batch 后，网络输入为 `float32[B, 1, 128, 256]`：批大小、通道、道、时间。

**本节输出：** 内存中的含噪输入、目标、归一化状态及 patch；训练目录另保存划分和解析配置。合成噪声与 patch 按需构造，通常不会另存完整的含噪 HDF5 或 patch 文件；原来的 `clean.h5` 保持不变。

## 4. 训练 U-Net 并保存模型

**本实验的选择：使用基础通道数 32、深度 4 的 U-Net，完整训练 50 轮。** U-Net 通过下采样提取较大范围的波形特征，再结合跳跃连接恢复细节。本教程沿用这组已完成实验的网络规模和训练预算，用于展示完整流程及其实际效果；这些数值不是对所有数据的最优参数结论。

**输入：** 上节构建的训练/验证样本，以及实验配置中的网络和训练参数。

执行一次即可，程序会先完成第 3 节，再运行 50 个完整 epoch：

```bash
CUDA_VISIBLE_DEVICES=0 seismic-train configs/random_noise/segc3_unet_clean_gather.yaml --runtime configs/runtime/segc3-train.local.yaml
```

实验身份与目标含义：

```yaml
format: seismic-next-experiment        # 配置格式
schema_version: 1                     # 配置版本
experiment:
  name: segc3_unet_clean_gather_formal_v1
  seed: 42                            # 训练随机种子
task:
  name: random_noise                  # 随机噪声压制任务
  target_meaning: clean               # 标签代表干净信号
  output_meaning: clean               # 网络输出也代表干净信号
```

网络和输入输出适配：

```yaml
model:
  name: unet
  params:
    base_channels: 32                 # 第一层的基础通道数
    depth: 4                          # 四级下采样
model_input:
  name: field_mapping
  params:
    fields: {x: input}                # 模型的 x 参数读取样本 input
model_output:
  name: tensor                        # 模型直接返回一个预测张量
  params: {}
```

输入、输出通道均采用默认值 1，网络共 7,762,465 个可训练参数，预测与输入 patch 同形。`params: {}` 表示该组件不需要额外设置参数。

**损失和优化的选择：归一化域 MSE、AdamW 和固定学习率。** MSE 对较大的预测误差给予更大惩罚；AdamW 学习率取 0.001、权重衰减取 0，不使用学习率调度。这些设置沿用已完成实验，方便将本页曲线和结果对应到同一份配置。

对应参数：

```yaml
loss:
  name: mse                           # 预测与 target 的均方误差
  params: {}
optimizer:
  name: adamw
  params:
    lr: 0.001                         # 固定学习率
    weight_decay: 0.0                 # 不使用权重衰减
scheduler:
  name: none                          # 不调整学习率
  params: {}
trainer:
  name: supervised                    # 使用公共监督训练器
  params:
    epochs: 50                        # 完整遍历训练集合 50 次
    batch_size: 32                    # 每批 32 个 patch
    shuffle: true                     # 训练时打乱样本顺序
    max_train_batches: null           # 不截断每轮训练 batch 数
    max_validation_batches: null      # 不截断验证 batch 数
```

损失在**归一化域**计算。最后不足 32 的 batch 也参与，每轮有 528 个训练 batch、76 个验证 batch。该配置未覆盖验证和保存间隔，沿用默认的每轮完整验证、每轮保存；用最低验证损失更新 `best.pt`。

**输出：** `results/segc3-unet-50/train/`。

| 文件 | 用途 |
| --- | --- |
| `best.pt` | 验证损失最低的模型，后续测试使用它 |
| `epoch_0000.pt` … `epoch_0049.pt` | 50 份逐轮训练状态，可用于续训；文件编号从 0 开始 |
| `history.json` | 每轮训练和验证损失，用于绘制曲线 |
| `split_manifest.json` | 训练、验证、测试的实际成员和数据来源 |
| `resolved_config.yaml` | 本次实际解析后的配置，包括补齐的默认参数 |
| `run.log` | 运行日志 |

### 可选：完整验证道集与局部放大图

**本实验的选择：** 固定 1 个验证道集用于跨轮比较，再随机选 1 个验证道集和其中 4 个局部窗，观察其他位置。比较含噪输入与恢复信号，观察残差中是否仍有连贯的有效信号。

**输入：** 上面的 `results/segc3-unet-50/train`、其中的权重和划分清单、原 HDF5。只读取 validation，保留原预处理与逆处理，不再划分数据。

本例每 1 轮保存权重，因此可以直接使用默认每 10 轮及末轮的展示设置。本页仍是原来的 50 轮实验，展示节点为第 10、20、30、40、50 轮。

复制公用运行模板：

```bash
cp configs/runtime/visualize-runtime.yaml configs/runtime/segc3-unet-50-visualize.local.yaml
```

在副本中将以下路径改为本例，其他资源参数及其作用见[可视化手册](../visualization.md#输入训练目录和两份配置)：

```yaml
train_dir: results/segc3-unet-50/train      # 已有训练目录
output_dir: results/segc3-unet-50/gallery  # 独立的新图集目录
checkpoint: null                  # 扫描周期权重；单独看 best 时填其路径
sources: null                     # 读取原 HDF5；搬家时填原文件的新路径数组
device: cpu                       # 与训练独立的出图进程
```

补齐现有权重的图像：

```bash
seismic-visualize configs/visualization/validation.yaml --runtime configs/runtime/segc3-unet-50-visualize.local.yaml
```

训练期间可在另一终端给同一命令加 `--watch`，持续跟随新保存权重。未保存轮次会在状态中列明；不通过重新训练补造。原有监控图和曲线继续保留。

**输出与阅读：** 打开 `results/segc3-unet-50/gallery/README.md`，每轮通常有两张整集图和四张局部图；`selection.json` 记录成员与裁剪位置，`predictions.h5` 保留完整结果。波形四联图依次为输入、预测、参考、预测−参考，均使用恢复后的原幅值。这些成员的指标仅用于观察，完整测试仍执行下一节命令。参数、重试和失败处理见[图集手册](../visualization.md)。

## 5. 测试、反归一化与评价

**本实验的选择：用验证损失最低的权重，评价留出的整炮测试数据，并在原幅值上计算指标。** 验证集负责选模型，测试集负责评价；恢复原幅值后，误差对应实际波形尺度。MSE 反映平方误差，MAE 反映绝对误差，SNR 反映信号与误差能量的关系，本组实验使用这三项指标。

**输入：** `train/best.pt`、`train/split_manifest.json` 和清单引用的 `clean.h5`。

执行：

```bash
CUDA_VISIBLE_DEVICES=0 seismic-test results/segc3-unet-50/train/best.pt --manifest results/segc3-unet-50/train/split_manifest.json --preparation synthetic --runtime configs/runtime/segc3-test.local.yaml
```

`--manifest` 选择原来留出的 201 个测试道集；`--preparation synthetic` 表示从这些 clean 道集按同一规则构造固定含噪输入。命令读取权重绑定的配置，不需要再传一份实验 YAML。

对应实验配置的最后三块：

```yaml
inference:
  batch_size: 32                      # 推理时每批处理 32 个 patch
  restore_field: target               # 按训练目标的变换链恢复预测
  kind: signal                       # 输出是信号，不做输入减预测噪声
evaluation:
  name: waveform                     # 使用波形评价组件
  params:
    reference_field: clean           # 与独立原幅值 clean 比较
    metrics: [mse, mae, snr]          # 本组 50 轮实验的三项指标
outputs:
  name: hdf5                         # 保存数值预测
  params:
    max_figures: 3                    # 最多自动画三个道集，不限制评价数量
```

这一条命令依次完成：固定加噪 → 按输入尺度归一化 → 切 patch → U-Net 预测 → **逐 patch 反归一化** → 重叠区平均拼接 → 与 clean 评价。最终每个预测恢复为原幅值 `[201, 625]`。无需另外执行反归一化或评价脚本。

MSE、MAE、SNR 先按每个道集计算，再对 201 集等权平均；与训练日志中的归一化 MSE 不同。采样间隔仍为真实 8 ms，用于时间轴；本例三指标不做分频带计算。

**输出：** `results/segc3-unet-50/test/`。

| 文件 | 内容 |
| --- | --- |
| `predictions.h5` | 全部 201 个原幅值预测、有效性、覆盖和原道位置 |
| `metrics.json` | `summary` 汇总指标及 `per_gather` 逐道集指标 |
| `metrics.csv` | 逐道集指标表，可用表格软件查看 |
| `gather_00000.png` 等 | 前三个测试道集的自动对比图 |

最简单的查看方式是打开 `metrics.csv` 和 PNG。要在 Python 中读取数值：

```python
import json
from seismic.outputs import read_predictions

root = "results/segc3-unet-50/test"
with open(root + "/metrics.json") as handle:
    print(json.load(handle)["summary"])
first = next(iter(read_predictions(root + "/predictions.h5")))
print(first.prediction.shape)           # (201, 625)
print(first.domain)                     # original_amplitude
```

## 6. 查看曲线、波形与汇总表

**本实验的选择：同时看损失曲线、整体指标和首/中/末三个测试道集的波形。** 曲线反映训练过程，指标概括测试表现，波形和残差帮助观察有效信号是否受损。按位置选图便于固定查看对象，但三个道集不能代表全部测试数据。

**输入：** `clean.h5`、训练日志和测试预测。使用同一个数据文件才能重建对应的含噪观测。

```bash
python examples/segc3_random_noise/plot_results.py --source /data/segc3/clean.h5 --train-dir results/segc3-unet-50/train --test-dir results/segc3-unet-50/test --output results/segc3-unet-50/figures

seismic-collect results/segc3-unet-50/train results/segc3-unet-50/test --output-dir results/segc3-unet-50/report
```

**输出：** `figures/` 中包含 `loss_curve.png`、首/中/末三个测试道集图和 `comparison.json`；`report/` 中包含 `results.csv`、`results.json`、`results.md`。绘图示例复用公共组件，汇总命令只读已有结果，两者都不重新训练或推理网络。详见[绘图示例说明](../../examples/segc3_random_noise/README.md)。

下面展示此前完成的 50 轮实验结果。最佳验证权重出现在第 49 轮；曲线是归一化域 MSE，末期仍有波动。

![训练和验证损失](../assets/segc3_loss_curve.png)

| 指标，201 道集等权均值 | 含噪输入 | U-Net 预测 |
| --- | ---: | ---: |
| MSE | 21.328246 | 2.902837 |
| MAE | 2.928125 | 0.685259 |
| SNR / dB | 4.999080 | 16.529259 |

输入侧指标由绘图示例另行计算，保存在 `comparison.json`，不是 `metrics.csv` 自动增加的输入列。相同原始数据、道集组织和随机设置下，重新导入虽生成新的数据身份，固定噪声仍保持一致；改变数据、组织或随机设置才可能改变这份观测。表中数值来自已完成的运行，重新训练还受软件、硬件及训练执行差异影响，不保证精确得到相同小数。

下图按测试输出顺序选首、中、末道集，不按指标挑选。四列依次为含噪输入、预测、clean、预测−clean；残差使用独立色阶。

![首个测试道集1407](../assets/segc3_gather_1407.png)

![中间测试道集1507](../assets/segc3_gather_1507.png)

![末个测试道集1607](../assets/segc3_gather_1607.png)

首、末道集主要同相轴较好保留；中间道集 1507 的上部斜向事件有明显削弱，残差仍有连续同相轴。平均指标改善不代表所有有效信号都被完整保留。

## 7. 可选：用训练好的权重预测自己的含噪数据

**本节的选择：直接使用已有含噪输入，复用训练时的网络和处理设置。** 实际使用时可能没有干净参考，所以这一入口对全部输入道集预测，跳过合成噪声和标签构造；是否能得到可靠的降噪效果，仍需结合新数据检查。

前面的测试已经完成模型效果评价。本节用于**全新的、已经含噪的输入**，不需要 clean，也不重新划分或训练。

**输入：** 假设你已准备 `/data/segc3/observed.npy`，为 `float32[道集数, 道数, 时间样点数]`，内容是原幅值含噪波形。若输入是 SEG-Y，导入方式见[数据准备](../data.md)。

复制两个模板：

```bash
cp configs/import_array.yaml configs/runtime/segc3-observed-import.local.yaml
cp configs/runtime/predict-runtime.yaml configs/runtime/segc3-predict.local.yaml
```

将 `segc3-observed-import.local.yaml` 填为：

```yaml
sources:
  input:                             # 网络实际读取的字段名
    path: /data/segc3/observed.npy
    format: npy
    meaning: observed                # 已有含噪观测
primary_source: input
organization:
  name: array                        # 三维数组沿第一轴分成道集
  params: {}
metadata:
  dt_seconds: 0.008                   # 本例按 8 ms；自己的数据填真实间隔
  t0_seconds: 0.0                     # 第一个样点的实际时间，单位秒
output: /data/segc3/observed.h5
```

将 `segc3-predict.local.yaml` 填为：

```yaml
output_dir: results/segc3-unet-50/predict
device: cuda
num_threads: 2
```

执行：

```bash
seismic-import configs/runtime/segc3-observed-import.local.yaml

CUDA_VISIBLE_DEVICES=0 seismic-predict results/segc3-unet-50/train/best.pt /data/segc3/observed.h5 --runtime configs/runtime/segc3-predict.local.yaml
```

**输出：** `observed.h5` 保存原幅值输入；`results/segc3-unet-50/predict/` 保存预测 HDF5 和图像。推理只做输入归一化、切片、网络前向、反归一化和拼接，跳过加噪及目标构造。没有 clean 时，评价状态为 `not_applicable`，不会生成假的评价分数。新数据的效果需要有参考时再评价。

## 参数参考与其他配置

本例的所有科学设置都来自同一份 [50 轮 YAML](../../configs/random_noise/segc3_unet_clean_gather.yaml)。完整类型、默认值和约束见[配置与运行资源](../reference/configuration.md)、[数据导入与划分](../reference/data.md)、[预处理](../reference/processing.md)、[模型](../reference/models.md)、[训练](../reference/training.md)、[推理与输出](../reference/results.md)。

当前另有 [segc3_unet.yaml](../../configs/random_noise/segc3_unet.yaml)，其数据组织、划分、噪声、归一化、patch 和网络结构与本例相同，但训练设置不同：

| 参数 | 本页 50 轮实验 | 200 轮配置 |
| --- | --- | --- |
| epochs / batch size | 50 / 32 | 200 / 192 |
| 学习率 / 权重衰减 | 0.001 / 0 | 0.0001 / 0.00001 |
| 调度 / 梯度裁剪 | 无 / 无 | cosine，最低学习率 0.000001 / 范数 1.0 |
| 验证 / 周期保存 | 每轮 / 每轮 | 每 10 轮 / 每 20 轮，均包含末轮 |
| 测试指标 | MSE、MAE、SNR | 另有 PSNR、能量带和频带指标 |
| 曲线与样例 | 训练结束后绘图 | 还配置了训练中监控 |

本页图片与数值只属于 50 轮实验。要运行 200 轮版本，使用对应实验 YAML 和新的输出目录；不要用本页结果代替它的训练结果。
