# 用 U-Net 压制随机噪声

本例从干净道集出发，添加高斯噪声，训练 U-Net 预测干净信号，然后恢复原幅值并评价。你将得到权重、测试指标、波形图片，并学会用同一权重预测无标签数据。

只需要完成[安装](../installation.md)，无需 GPU、下载数据或准备旧权重。命令在仓库根目录、已激活的环境中执行。本例使用很小的网络，每轮最多训练两个 batch，共两轮，目的是熟悉完整操作。

## 先运行完整例子

```bash
python examples/tutorial/prepare.py --output .local/noise-tutorial

seismic-train examples/tutorial/random_noise.yaml --runtime .local/noise-tutorial/random_noise-train-runtime.yaml

seismic-test .local/noise-tutorial/random_noise/train/best.pt --manifest .local/noise-tutorial/random_noise/train/split_manifest.json --preparation synthetic --runtime .local/noise-tutorial/random_noise-test-runtime.yaml

seismic-predict .local/noise-tutorial/random_noise/train/best.pt .local/noise-tutorial/external.h5 --runtime .local/noise-tutorial/random_noise-predict-runtime.yaml

seismic-collect .local/noise-tutorial/random_noise/train .local/noise-tutorial/random_noise/test .local/noise-tutorial/random_noise/predict --output-dir .local/noise-tutorial/report
```

`.local/noise-tutorial` 必须是新目录。再次运行时，统一换一个目录名即可；准备脚本会生成对应的数据路径和输出路径。

运行后，打开 `.local/noise-tutorial/random_noise/test/gather_00000.png`。下面是按这些命令实际生成的测试图：

![短训练后的含噪输入、U-Net预测和干净参考](../assets/random_noise.png)

**这是未收敛的教学结果。** 中间预测还不能恢复波形，不代表 U-Net 的降噪能力；本例只演示如何生成、读取和评价结果。三幅图使用同一显示色阶，纵轴为秒。图片来源及复现条件见[插图说明](../assets/README.md)。

## 数据是什么样的

准备脚本生成 4 个道集，每集为 `float32[32, 32]`：第一个维度是道，第二个维度是时间样点，采样间隔为 0.002 秒，起始时间为 0 秒。波形是移动的 Ricker 形状脉冲，用来演示接口。

本例用到这些文件，路径均相对于 `.local/noise-tutorial/`：

| 文件 | 用途 |
| --- | --- |
| `source.npz`、`import_clean.yaml` | 生成的原始数组及导入设置，可查看字段和采样间隔 |
| `clean.h5` | 4 个干净道集，保存为 `clean` 字段，供合成噪声实验使用 |
| `external.h5` | 仅有 `input` 字段，演示无标签预测 |
| `random_noise-*-runtime.yaml` | 每次运行的数据路径、输出目录和 CPU 资源 |

脚本通过公共导入接口将数组写成 HDF5。`external.h5` 取自同一组教学数组的首个道集，加的是标准差 0.1 的高斯噪声；它用于演示输入接口，不能作为独立泛化测试。其他生成文件供其余教程使用，见[教学材料](../../examples/tutorial/README.md)。

## 配置如何决定实验

完整实验在 [random_noise.yaml](../../examples/tutorial/random_noise.yaml)。它决定网络和科学处理；runtime 决定这些数据在你的机器上放在哪里。例如训练资源文件会将别名 `prepared` 绑定到 `clean.h5`，将结果写入 `random_noise/train/`，并选择 CPU 和一个计算线程。

自己的运行配置可从 [configs/runtime/](../../configs/runtime/README.md) 的训练、测试、预测公用模板开始；本例准备脚本已经自动填写了相应路径。

以下按执行顺序解释配置中的关键块。片段是完整配置的节选，不需要另外保存。

### 1. 读取和划分

```yaml
data:
  source_alias: prepared       # 对应 runtime 中的数据路径
  roles:
    clean: clean               # 实验中的 clean 读取 HDF5 的 clean 字段
  split:
    assignment: sequential     # 按道集顺序分配
    counts: [2, 1, 1]           # 训练、验证、测试各有多少道集
```

前两个道集训练，第三个验证，第四个测试。先划分完整道集，再切小窗口，因此同一道集不会跨集合使用。实际成员保存在 `split_manifest.json`，测试命令直接读取它。

### 2. 构造含噪输入与干净目标

`data_pipeline` 按列表顺序运行。本例前两步为：

```yaml
- id: noise
  name: add_noise
  stages: [train, validation, test]
  params:
    source: clean              # 用哪个干净字段合成观测
    output: input              # 含噪结果交给网络
    kind: gaussian             # 高斯噪声
    snr_db: 5                  # 按当前道集方差设定的噪声强度，单位 dB
    seed: 42                   # 与来源身份一起决定随机序列
    refresh: fixed             # 同一来源在各训练轮使用固定噪声
- id: target
  name: target
  stages: [train, validation, test]
  params:
    source: clean
    output: target             # 监督目标
    kind: copy                 # 复制干净信号，不预测噪声
```

含噪样本由处理流水线按需构造，准备脚本不会把本实验的 5 dB 噪声另存成一份固定训练文件。相同来源身份、配置和种子用于重建观测；导入成新的数据身份可能改变随机序列。测试使用 `--preparation synthetic`，表示从留出的干净道集构造固定含噪输入。

这两步没有 `predict` 阶段。对 `external.h5` 预测时直接使用它已有的含噪输入，不再加噪或构造标签。已经有含噪/干净配对数据的用法见[配对数据小例子](../quickstart.md)。

### 3. 归一化和切 patch

```yaml
- id: scale
  name: normalize
  params:
    method: max_abs
    scope: gather
    state_source: input
    apply_to: [input, target]
- id: windows
  name: patchify
  params:
    size: [16, 16]             # 道数、时间样点数
    stride: [8, 8]             # 两个方向每次移动的距离
```

每个含噪道集计算一个最大绝对值，输入和干净目标都除以同一个数；目标不单独计算尺度。随后切成 16×16 窗口，每个方向移动 8，本例每集得到 9 个重叠 patch。归一化状态供推理时恢复幅值，详细公式和参数见[归一化参考](../reference/normalization.md)。

### 4. 网络和训练

```yaml
model:
  name: unet
  params:
    base_channels: 2           # 第一层通道数，教学例子刻意取小
    depth: 2                  # 编码/池化深度
loss:
  name: mse                   # 在归一化域比较预测与干净目标
  params: {}
optimizer:
  name: adamw
  params:
    lr: 0.001                 # 学习率
scheduler:
  name: none                  # 本例不调整学习率
  params: {}
trainer:
  name: supervised
  params:
    epochs: 2                 # 总训练轮数
    batch_size: 2             # 每批两个 patch
    max_train_batches: 2      # 每轮只取两批，方便快速运行
    max_validation_batches: 1 # 每轮只验证一批
```

`model_input` 将 `input` 传给网络参数 `x`，组成 `[batch, channel, trace, time]` 的 float32 张量，本例完整批次为 `[2, 1, 16, 16]`。`model_output: tensor` 直接读取网络输出。`task` 中的 `target_meaning: clean` 和 `output_meaning: clean` 声明目标及最终输出均为干净信号。

训练使用实验种子 42，每轮验证并保存记录。本例的 `best.pt` 是已执行验证批次上损失最小的权重，并不代表遍历了整个验证集。`history.json` 保存训练和验证损失，`resolved_config.yaml` 保存包括默认值在内的实际配置。

未显式填写的网络参数、优化器参数分别查 [U-Net](../reference/models.md#modelunet) 和 [AdamW](../reference/training.md#optimizeradamw)。其他训练参数查[训练手册](../reference/training.md#trainersupervised)，不用依赖 PyTorch 自身默认值来猜本框架的设置。

### 5. 推理、反归一化与评价

```yaml
inference:
  batch_size: 2
  restore_field: target        # 按训练目标经历的处理恢复
  kind: signal                # 输出是直接预测的信号
evaluation:
  name: waveform
  params:
    reference_field: clean    # 与原始干净道集比较
    metrics: [mse, mae, snr]
outputs:
  name: hdf5
  params: {}
```

`seismic-test` 从权重读取网络、配置和处理状态，不再训练。预测 patch 恢复原幅值后，重叠位置按覆盖权重平均，得到原来的 32×32 道集。评价使用原幅值 `clean`，没有对参考再归一化。

设预测误差为 `e = prediction - clean`，本例 MSE 为 `mean(e²)`，MAE 为 `mean(abs(e))`，SNR 为 `10 log10(sum(clean²) / sum(e²))`，单位 dB。这里的能量 SNR 与合成噪声时使用的方差定义不同，不必恰好等于配置中的 5 dB。多个道集分别评价后等权汇总；本例只有一个测试道集。

本教学配置沿用三项基础指标；正式随机噪声配置使用 `waveform_full`，另含 PSNR、能量带及频带指标，均在原幅值上计算，频率使用数据记录的真实采样间隔。完整定义见[评价手册](../reference/results.md#evaluationwaveform_full)。

## 查看数值与使用自己的数据

测试目录中的 `metrics.csv` 便于查看分数，`metrics.json` 还记录有效数量与评价状态。`predictions.h5` 保存数值，图片只用于观察。可以用公共 API 读取：

```bash
python - <<'PY'
from seismic.outputs import read_predictions

for result in read_predictions('.local/noise-tutorial/random_noise/test/predictions.h5'):
    print(result.prediction.shape, result.domain)
    print('valid samples:', result.prediction_valid.sum())
PY
```

应看到 `(32, 32) original_amplitude` 和 1024 个有效样点。`report/results.md` 汇总训练、测试和预测三条记录。无标签预测仍有 HDF5 和图片，`metrics_status` 为 `not_applicable`。

换自己的数据时，先按[数据准备](../data.md)导入，再在 runtime 中替换路径。只有干净数据可沿用本例的合成噪声流程；已有含噪输入和参考则按配对数据流程配置，不要再次合成噪声。新输入预测不会重新划分；有参考的新测试集使用 `seismic-test --source`，见[运行指南](../running.md)。

准备正式训练时，从 [SEG C3 U-Net 正式配置](../../configs/random_noise/segc3_unet.yaml)及[配置说明](../../configs/random_noise/README.md)开始：它具有真实数据划分、正式网络尺寸和训练参数。不要把本例的 2/1/1 划分、微型网络及批次上限用于正式效果比较。

完整规模的数据、训练曲线与测试效果见[SEG C3 U-Net 50轮实验](segc3_random_noise.md)。该页复用已完成的独立实验，并列出它与当前200轮配置的差异。
