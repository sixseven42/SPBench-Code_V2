# total_nodw：用 Attention U-Net 压制多次波

读取含多次波的波形和对应多次波标签，用 Attention U-Net 预测多次波，再相减得到干净信号。完整实验配置是 [total_nodw_atten_unet.yaml](../../configs/multiples/total_nodw_atten_unet.yaml)，以下节选均来自它，每节先说明本实验的选择，再给输入、命令、配置和输出。

本页提供正式预算的操作方法：**200 轮训练**。目前已通过真实数据短流程验证，尚未完成这份配置的完整 200 轮训练，因此本页不列完整训练指标和曲线。运行后查看自己的产物，旧权重的历史指标不作为本实验结果。

## 准备与完整命令

**数据下载：待补充下载链接。** 先准备下节列出的原文件，放到 `/data/multiples/`。仓库不包含这些数据或权重。先完成[安装](../installation.md)，所有命令在仓库根目录、已激活的环境中执行。

复制现成导入及[运行模板](../../configs/runtime/README.md)，按第 1、2 节填写本机路径：

```bash
cp configs/multiples/import_pair.yaml configs/runtime/multiples-import.local.yaml
cp configs/runtime/train-runtime.yaml configs/runtime/multiples-train.local.yaml
cp configs/runtime/test-runtime.yaml configs/runtime/multiples-test.local.yaml
cp configs/runtime/predict-runtime.yaml configs/runtime/multiples-predict.local.yaml
```

`*.local.yaml` 已被 Git 忽略。科学参数仍使用上面链接的正式文件；runtime 只填写机器路径和资源。填好后，完整主线为：

```bash
seismic-import configs/runtime/multiples-import.local.yaml
python examples/paired_noise/prepare_clean.py --source /data/multiples/pair.h5 --output /data/multiples/prepared.h5

CUDA_VISIBLE_DEVICES=0 seismic-train configs/multiples/total_nodw_atten_unet.yaml --runtime configs/runtime/multiples-train.local.yaml

CUDA_VISIBLE_DEVICES=0 seismic-test results/total-nodw-atten-unet/train/best.pt --manifest results/total-nodw-atten-unet/train/split_manifest.json --preparation existing --runtime configs/runtime/multiples-test.local.yaml

seismic-collect results/total-nodw-atten-unet/train results/total-nodw-atten-unet/test --output-dir results/total-nodw-atten-unet/report
```

导入文件和各运行目录必须是新路径。再次训练可以复用已准备的 HDF5，但需换一个结果目录名，并同步后续命令中的路径。当前没有独立预处理 CLI：训练和测试按配置执行处理流水线。

## 1. 读取与组织数据

**本实验的选择：** 每 638 道组成一炮，保留 FFID，共 638 炮；每炮 638×1976，真实采样间隔 4 ms，起始时间 0.1 秒。input 和 target 按同一原始道位置配对。

**输入：** `total_nodw.sgy`、`multiples.sgy`。把 `configs/runtime/multiples-import.local.yaml` 填为：

```yaml
sources:
  input:
    path: /data/multiples/total_nodw.sgy # 改成本机已有数据的绝对路径
    format: segy                        # 原始文件格式
    meaning: observed                   # 该字段的物理含义
  target:
    path: /data/multiples/multiples.sgy # 改成本机已有数据的绝对路径
    format: segy                        # 原始文件格式
    meaning: noise                      # 该字段的物理含义
    related_to: input                   # 与此输入逐道逐点对齐
primary_source: input                   # 以此来源确定道集组织、道头与采样
organization:
  name: fixed_traces  # 按固定道数组织道集
  params:
    traces_per_gather: 638              # 每个道集固定的道数
headers:
- name: ffid  # 保存炮号字段
  byte: 9                               # 道头起始字节，从 1 计数
  dtype: int32                          # 道头的整数类型
output: /data/multiples/pair.h5         # 新字段名或输出文件路径
```

```bash
seismic-import configs/runtime/multiples-import.local.yaml
```

**样本与标签的选择：** input 是 total_nodw 含多次波观测，target 是 multiples 多次波标签。指定数据满足相加关系，另存原幅值 `clean=input−target` 供最终评价。训练目标是多次波，不是 clean。

导入先得到 `/data/multiples/pair.h5`。接着运行共用的[参考准备示例](../../examples/paired_noise/README.md)：

```bash
python examples/paired_noise/prepare_clean.py --source /data/multiples/pair.h5 --output /data/multiples/prepared.h5
```

它逐道集执行 float32 相减，保留原字段、道头和采样，在新文件增加 `clean`；不覆盖 pair.h5，也不归一化或训练。适用于这里已确认的完整加性配对，不能仅凭文件同形就把任意标签相减当真值。

**输出：** `/data/multiples/prepared.h5`，含 `input`、噪声 `target` 和原幅值 `clean`。 文件保留原幅值、采样和道位置，还没有划分、归一化或切 patch。导入 YAML 内的相对路径按配置所在目录解释，所以这里使用绝对数据路径；采样从 SEG-Y 读取，不手工改成其他间隔。

## 2. 设置本机资源

**本实验的选择：** 用单张 GPU，路径和资源与科学参数分开。`CUDA_VISIBLE_DEVICES=0` 选择可见 GPU；runtime 的 `device: cuda` 让程序使用 GPU。若使用 CPU，改为 `cpu` 并去掉命令前的设备选择。

**输入：** 第 1 节的 `prepared.h5`。填写 `configs/runtime/multiples-train.local.yaml`：

```yaml
sources:
  prepared: /data/multiples/prepared.h5  # 已准备好的 HDF5，匹配 data.source_alias
output_dir: results/total-nodw-atten-unet/train  # 本次操作独立的新输出目录
device: cuda  # 使用 GPU；也可按机器改为 cpu
num_workers: 2  # 数据加载子进程数
cache_bytes: 268435456  # 每个 worker 的缓存预算，256 MiB
num_threads: 2  # PyTorch CPU 计算线程数
```

填写 `configs/runtime/multiples-test.local.yaml`：

```yaml
output_dir: results/total-nodw-atten-unet/test  # 本次操作独立的新输出目录
device: cuda  # 使用 GPU；也可按机器改为 cpu
num_threads: 2  # PyTorch CPU 计算线程数
```

填写 `configs/runtime/multiples-predict.local.yaml`，供最后的新数据预测使用：

```yaml
output_dir: results/total-nodw-atten-unet/predict  # 本次操作独立的新输出目录
device: cuda  # 使用 GPU；也可按机器改为 cpu
num_threads: 2  # PyTorch CPU 计算线程数
```

**输出：** 三份运行 YAML，本节没有生成波形或权重。runtime 相对路径按命令启动目录解析；test 的数据来源由 `--manifest` 指定，predict 则由命令中的 HDF5 路径指定。

正式 batch 较大，需要相应显存。资源模板不承诺原 batch 在所有 GPU 都能运行；如需减小 batch，应复制实验配置、修改 `experiment.name` 和 `trainer.params.batch_size`，并为新设置保留独立结果。

## 3. 划分与预处理

### 3.1 划分完整数据

**本实验的选择：** 按 FFID 组出现的顺序分成 510／64／64 炮。训练 FFID 1—510，验证 511—574，测试 575—638；先划分完整炮，再在每炮内切窗口。测试炮不参与全局尺度拟合和 best 选择。

**输入：** 已准备的 HDF5。**执行命令：** 第 4 节 `seismic-train` 会先按下面配置完成划分，不需另写划分脚本。

```yaml
data:
  source_alias: prepared                # 在 runtime.sources 中查找同名数据路径
  roles:                                # 左边是实验角色，右边是 HDF5 字段名
    input: input
    target: target
    clean: clean
  split:
    unit: field_group                   # 按整道集或完整字段组分配
    group_fields: [ffid]                # 按这些道头字段分组
    assignment: sequential              # 顺序、随机或明确指定成员
    counts: [510, 64, 64]               # 训练、验证、测试的单位数量
```

| 集合 | 完整道集或接收段数 | patch 数 |
| --- | ---: | ---: |
| 训练 | 510 | 14280 |
| 验证 | 64 | 1792 |
| 测试 | 64 | 1792 |

**输出：** 训练目录中的 `split_manifest.json`，记录实际成员；表中的 patch 由下一步构建，不是划分算法重新分配的单位。

### 3.2 构建网络样本

**本实验的选择：** 使用 **训练输入的全局 max_abs → 切 patch**。仅用训练的 510 炮 input 拟合尺度，input/target 共享缩放，原幅值 clean 保持不变；测试和外部推理从权重读取冻结尺度。没有随机加噪、缺道 mask 或时间增益。

```yaml
data_pipeline:
- id: scale                             # 当前处理步骤的唯一标识
  name: normalize  # 对指定字段归一化
  params:
    method: max_abs                     # 归一化公式
    scope: global                       # 统计范围：训练总体或当前完整道集
    state_source: input                 # 只用该输入字段计算统计量
    apply_to: [input, target]           # 哪些字段接受这一步处理
    epsilon: 1.0e-06                    # 分母下限或指标稳定项，具体作用见正文
- id: windows                           # 当前处理步骤的唯一标识
  name: patchify  # 切成固定大小的窗口
  params:
    size: [256, 512]                    # patch 的道数、时间样点数
    stride: [128, 256]                  # 道方向、时间方向的窗口步长
```

上述列表从上到下执行。每个样本是 `[道,时间]`，组成 batch 后为 float32 `[B,1,256,512]`。输入和目标的预处理由 `apply_to` 明确指定，不能把标签自动当作归一化统计来源。

每炮比 SEG C3 更大，因此本实验使用 256×512 窗口和 128×256 步长，每炮 28 块。重叠窗口最终融合回原炮，不把 patch 指标平均当作整炮指标。

**输出：** 内存中的处理后样本、状态与 patch，原 HDF5 不变；不额外保存一份完整的“归一化数据集”。全局状态如有拟合，会随 checkpoint 保存。

## 4. 训练与验证

**本实验的选择：** 单通道 Attention U-Net，基础通道数 32、四级下采样，注意力结构用于调节特征融合。沿用这组实验的网络设置，不用普通 U-Net 权重替代。

实验名称、任务含义和随机种子由这几项声明：

```yaml
format: seismic-next-experiment         # 实验配置格式
schema_version: 1                       # 配置版本
experiment:                             # 本次实验的名称和随机种子
  name: total_nodw_atten_unet_seed42_v3  # 本实验标识，改变科学设置时另起名称
  seed: 42                              # 固定随机过程，具体用途见本节说明
task:
  name: multiples  # 任务类别：多次波压制
  target_meaning: noise                 # 训练标签的物理含义
  output_meaning: clean                 # 解释及恢复后的最终输出含义
```

网络及字段映射：

```yaml
model:
  name: atten_unet  # 带注意力的 U-Net 波形模型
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

**损失与优化的选择：** 以 MSE 监督归一化多次波，AdamW 学习率 0.0001、权重衰减 0.00001，200 轮余弦下降到 0.000001。训练 batch 为 48，推理 batch 为 32。这些参数沿用所选实验，教程不将其描述为所有数据的最优组合。

```yaml
loss:
  name: mse  # 归一化预测与目标的均方误差
  params: {}
optimizer:
  name: adamw  # AdamW 优化器
  params:
    lr: 0.0001                          # 初始学习率
    weight_decay: 1.0e-05               # 权重衰减系数
scheduler:
  name: cosine  # 按余弦曲线调整学习率
  params:
    min_lr: 1.0e-06                     # 余弦调度的最低学习率
    t_max: 200                          # 余弦调度的总轮数
trainer:
  name: supervised  # 公共监督训练器
  params:
    validation_interval: 10             # 每多少个完整 epoch 验证；末轮也验证
    epochs: 200                         # 完整训练轮数
    batch_size: 48                      # 每批 patch 数；训练与推理分别设置
    shuffle: true                       # 训练时打乱 patch 顺序
    grad_clip: 1.0                      # 梯度范数裁剪上限
    max_train_batches: null             # null 表示每轮不截断训练批数
    max_validation_batches: null        # null 表示不截断验证批数
    checkpoint_interval: 20             # 周期权重间隔；末轮也保存
```

**输入：** 当前实验 YAML、train runtime 和划分后的样本。执行一次训练命令即可同时完成第 3 节：

```bash
CUDA_VISIBLE_DEVICES=0 seismic-train configs/multiples/total_nodw_atten_unet.yaml --runtime configs/runtime/multiples-train.local.yaml
```

`max_train_batches` 与 `max_validation_batches` 为 null，表示遍历完整集合；训练打乱 patch，验证有序。每 10 轮及末轮完整验证，以验证损失选择 best，测试集不参与选择。

**输出：** `results/total-nodw-atten-unet/train/`。

| 文件 | 用途 |
| --- | --- |
| `best.pt` | 验证损失最低的权重，供 test/predict 使用 |
| `epoch_NNNN.pt` | 每 20 轮及末轮保存；编号从 0 开始 |
| `history.json`、`run.log` | 每轮损失与训练日志 |
| `split_manifest.json` | 实际集合成员与来源 |
| `resolved_config.yaml` | 含默认值的实际配置，便于核对 |
| `loss_curve.png`、`metrics_curve.png` | 损失曲线与整集原幅值指标曲线 |
| `visualizations/epoch_NNNN.png` | 定期抽取的验证 patch 四联图 |

每 5 轮保存一张验证 patch 图并更新曲线，每 10 轮重建训练和验证完整道集计算指标；`max_gathers: null` 表示全部道集，因此监控会增加运行时间。监控不读取测试集。周期保存与 best 分开：best 在验证改善时立即更新。

保存与显示配置如下；`max_figures` 限制推理图片数，不限制预测或评价数量。

```yaml
outputs:
  name: hdf5  # 用 HDF5 保存数值预测
  params:
    max_figures: 5                      # 最多生成多少张测试或预测道集图
    comparison_layout: residual         # residual 显示输入、预测、参考、残差四幅图
    training_monitor:
      sample_interval: 5                # 每多少轮保存一张验证 patch 示例图
      curve_interval: 5                 # 每多少轮更新曲线；结束时也更新
      metric_interval: 10               # 每多少轮重建训练和验证道集计算指标
      seed: 42                          # 固定随机过程，具体用途见本节说明
      max_gathers: null                 # null 表示监控全部训练和验证道集
```

### 可选：完整验证道集与局部放大图

**本实验的选择：** 固定 1 个验证道集用于跨轮比较，再随机选 1 个验证道集和其中 4 个局部窗，观察其他位置。检查多次波残留和一次波损伤；prediction 是减去预测多次波后的信号。

**输入：** 上面的 `results/total-nodw-atten-unet/train`、其中的权重和划分清单、原 HDF5。只读取 validation，保留原预处理与逆处理，不再划分数据。

本配置每 20 轮才保存周期权重，所以本例先复制展示模板，将其中的 `checkpoints.interval` 改为 **20**；其余展示参数保持默认。这只改变读哪些已有权重。若新实验希望每 10 轮出图，须在训练前将实验副本的 `trainer.params.checkpoint_interval` 改为 10，已有结果不补造缺失轮次。

```bash
cp configs/visualization/validation.yaml configs/runtime/total-nodw-atten-unet-visualization.local.yaml
```

复制公用运行模板：

```bash
cp configs/runtime/visualize-runtime.yaml configs/runtime/total-nodw-atten-unet-visualize.local.yaml
```

在副本中将以下路径改为本例，其他资源参数及其作用见[可视化手册](../visualization.md#输入训练目录和两份配置)：

```yaml
train_dir: results/total-nodw-atten-unet/train      # 已有训练目录
output_dir: results/total-nodw-atten-unet/gallery  # 独立的新图集目录
checkpoint: null                  # 扫描周期权重；单独看 best 时填其路径
sources: null                     # 读取原 HDF5；搬家时填原文件的新路径数组
device: cpu                       # 与训练独立的出图进程
```

补齐现有权重的图像：

```bash
seismic-visualize configs/runtime/total-nodw-atten-unet-visualization.local.yaml --runtime configs/runtime/total-nodw-atten-unet-visualize.local.yaml
```

训练期间可在另一终端给同一命令加 `--watch`，持续跟随新保存权重。未保存轮次会在状态中列明；不通过重新训练补造。原有监控图和曲线继续保留。

**输出与阅读：** 打开 `results/total-nodw-atten-unet/gallery/README.md`，每轮通常有两张整集图和四张局部图；`selection.json` 记录成员与裁剪位置，`predictions.h5` 保留完整结果。波形四联图依次为输入、预测、参考、预测−参考，均使用恢复后的原幅值。这些成员的指标仅用于观察，完整测试仍执行下一节命令。参数、重试和失败处理见[图集手册](../visualization.md)。

## 5. 测试、恢复与评价

**本实验的选择：** 使用验证最优 `best.pt`，对原来留出的 64 炮测试数据，共 1792 个 patch 测试。

**输入：** 权重、训练保存的划分清单，以及清单引用的数据文件。

```bash
CUDA_VISIBLE_DEVICES=0 seismic-test results/total-nodw-atten-unet/train/best.pt --manifest results/total-nodw-atten-unet/train/split_manifest.json --preparation existing --runtime configs/runtime/multiples-test.local.yaml
```

`--preparation existing` 表示直接使用文件中已有的 input 和评价参考。权重已经绑定模型和处理配置，因此此命令不再传训练 YAML，也不再次训练。

**预测与恢复的选择：** 直接使用含多次波 input，复用训练尺度，切片后预测多次波。每个预测 patch 先恢复原幅值，再拼接多次波，最后从原 input 中相减。输出是 **638×1976 的原幅值 clean 预测**，时间轴保留 4 ms 和 0.1 秒起点。

```yaml
inference:
  batch_size: 32                        # 每批 patch 数；训练与推理分别设置
  restore_field: target                 # 按该字段的处理链逆变换预测
  kind: direct_noise                    # 目标构造或恢复方式，见本节说明
  subtract_from_input: true             # 恢复后从原幅值 input 减去预测干扰
```

**评价的选择：** 所有指标都在恢复后的**原幅值**上，与 `clean` 比较。先逐道集计算，再对道集等权汇总。采样间隔采用来源真实 **4 ms**。

- MSE、MAE 衡量波形误差，SNR 衡量信号与误差能量关系；PSNR 峰值取有效参考的最大绝对值。
- EB-WSE 在参考非零样点中按平滑后的能量排名分成 5–20、20–40、40–70、70–100 百分位区间，分别报告 SNR 和归一化误差 NE，用于观察弱信号损伤；区间不是幅值百分比，最低 0–5% 不在这四个区间内。
- FB-FRE 从参考频谱确定有效频段，按 20%／30%／30%／20% 带宽分成 low/mid/high/very_high，分别报告 SNR、NE 和参考频带能量占比；能量占比描述参考信号的频谱分布，不是预测与参考的能量比。真实 dt 决定 Hz 坐标。
- 四项整体指标、八项能量带指标、十二项频带指标共 24 项，另有输入侧指标和差值 delta（统一为预测指标减输入指标）。MSE/MAE/NE 的负差值表示下降，SNR/PSNR 的正差值表示提升。`epsilon` 用于分带稳定项；非有限值单独标记，不能当作 0。

完整字段和公式见[评价参数](../reference/results.md#evaluationwaveform_full)。

```yaml
evaluation:
  name: waveform_full  # 原幅值整体及分带波形评价
  params:
    reference_field: clean              # 原幅值评价参考，或指定到时标签
    input_field: input                  # 原幅值观测，用于输入指标及改善量
    metrics: [mse, mae, snr, psnr]      # 要报告的指标
    energy_bins: [[5, 20], [20, 40], [40, 70], [70, 100]] # 按参考能量排名的百分位区间
    energy_smooth_sigma: 1.0            # 参考能量图的平滑尺度，单位为样点
    frequency_bands: true               # 开启频带评价
    frequency_threshold: 0.001          # 有效频带的相对谱功率阈值
    frequency_ratios: [0.2, 0.3, 0.3, 0.2] # 有效频段的四个带宽比例
    frequency_names: [low, mid, high, very_high] # 与比例一一对应的频带名称
    epsilon: 1.0e-08                    # 分母下限或指标稳定项，具体作用见正文
```

**输出：** `results/total-nodw-atten-unet/test/`。

| 文件 | 内容 |
| --- | --- |
| `predictions.h5` | 全部原幅值 clean 预测、来源位置、覆盖与有效性 |
| `metrics.json` | 总体汇总及逐道集指标、有效数量 |
| `metrics.csv` | 可用表格软件打开的逐道集指标 |
| `gather_00000.png` 等 | 最多五张输入、预测、参考和残差图 |

最简单的查看方式是打开 PNG 和 CSV；数值读取示例：

```python
import json
from seismic.outputs import read_predictions

root = "results/total-nodw-atten-unet/test"
with open(root + "/metrics.json") as handle:
    print(json.load(handle)["summary"])
first = next(iter(read_predictions(root + "/predictions.h5")))
print(first.prediction.shape, first.domain)  # [trace,time], original_amplitude
```

## 6. 汇总并查看本次结果

**本实验的选择：** 将训练记录和测试结果放在一起查看。损失曲线看训练过程，原幅值指标看整体误差，波形与残差图检查局部信号是否受损。这些产物需要实际运行产生，本页不放其他配置的结果图充当本次结果。

**输入：** 已完成的 train 和 test 目录。

```bash
seismic-collect results/total-nodw-atten-unet/train results/total-nodw-atten-unet/test --output-dir results/total-nodw-atten-unet/report
```

**输出：** `results/total-nodw-atten-unet/report/results.csv`、`results.json` 和 `results.md`。汇总只读取已有产物，不重新推理或计算新指标；更多读取方式见[结果说明](../results.md)。

## 7. 可选：预测自己的新数据

**本节的选择：** 复用权重与处理设置，直接预测全部新输入，不重新划分、训练或生成标签。

**输入：** 准备原幅值 `new_input.npy`，形状为 `[道集数,道数,时间样点数]`，或单集二维 `[道数,时间样点数]`。它应是与本实验数据组织相符的已有观测，不需要噪声或干净标签。

将下面保存为 `configs/runtime/multiples-external-import.local.yaml`。本例填写相同的采样信息；自己的数据应改成真实 dt/t0。

```yaml
sources:
  input:
    path: /data/multiples/new_input.npy # 改成本机已有数据的绝对路径
    format: npy                         # 原始文件格式
    meaning: observed                   # 该字段的物理含义
primary_source: input                   # 以此来源确定道集组织、道头与采样
organization:
  name: array  # 数组第一轴为道集；二维数组视为一集
  params: {}
metadata:
  dt_seconds: 0.004                     # 实际采样间隔，单位秒
  t0_seconds: 0.1                       # 第一个采样点的实际时间，单位秒
output: /data/multiples/external.h5     # 新字段名或输出文件路径
```

```bash
seismic-import configs/runtime/multiples-external-import.local.yaml

CUDA_VISIBLE_DEVICES=0 seismic-predict results/total-nodw-atten-unet/train/best.pt /data/multiples/external.h5 --runtime configs/runtime/multiples-predict.local.yaml
```

**输出：** `results/total-nodw-atten-unet/predict/` 的数值预测和图片。波形按权重绑定的逆处理恢复到原幅值。没有评价参考时，指标状态为 `not_applicable`，不生成虚假的零分。新数据的效果需结合相应参考判断。

## 参数与进一步阅读

完整设置始终以 [total_nodw_atten_unet.yaml](../../configs/multiples/total_nodw_atten_unet.yaml) 为准。类型、默认值和约束见[导入/划分](../reference/data.md)、[预处理](../reference/processing.md)、[模型](../reference/models.md)、[训练](../reference/training.md)、[推理/评价/输出](../reference/results.md)。想使用旧权重时，另看[本任务历史推理入口](../../configs/reproduction/multiples/README.md)；普通训练配置不负责转换旧 checkpoint。
