# SEG C3：完整训练一个随机噪声压制模型

本例使用真实规模的 SEG C3 **合成地震基准数据**，从干净 SEG-Y 构造含噪输入，完整训练 U-Net，再评价留出的测试集。它不是野外实测数据，也不是上一节的 32×32 教学数组。

本页展示的是已完成的 **50 轮实验**。全部 201 个测试道集的平均 SNR 从 4.999 提升至 16.529 dB，但个别道集的有效信号仍有削弱。先看结果，再按下面的步骤运行自己的实验。

![完整训练与验证损失曲线](../assets/segc3_loss_curve.png)

曲线为归一化网络域 MSE，最佳验证权重出现在第 49 轮。50 轮均遍历完整训练和验证集合；末期仍有波动，完成预算不表示已经充分收敛。

## 数据与运行条件

**数据下载：[待补充下载地址]。** 目前需要自行准备 `SEG_45Shot_shots1-9.sgy`；代码仓库不包含数据或权重。数据来源记录为 GeoBrain 的 SEG C3 clean 数据集，正式下载入口后续补充。

本页按实际文件和道头核验，使用以下布局：

| 项目 | 本例取值 |
| --- | --- |
| SEG-Y 总道数 | 363609 |
| 组织方式 | 保持文件顺序，每 201 道组成一个道集，共 1809 个 |
| 单道集数组 | float32，`[201, 625]`，依次为道与时间样点 |
| 时间 | 采样间隔 0.008 秒，起始时间 0 秒 |
| 分组道头 | FFID，SEG-Y 字节位置 9，int32 |

文件名中的“1–9”不能直接解释为只有 9 个二维数组。此文件有 9 个 FFID 组，每组含 201 个上述道集；旧数据说明中的 2 ms 不用于本实验。

先完成[安装](../installation.md)中的 GPU 环境配置，激活环境，在仓库根目录执行命令。已完成的训练使用单张 A100 80GB、Python 3.11.13、PyTorch 2.5.1、CUDA 12.1；训练约 51 分 44 秒，原完整测试约 16 秒。每 15 秒采样到的最大显存占用约 4.29 GiB，这是采样值，不是瞬时峰值或最低硬件要求。

建议留出至少 15 GB 磁盘用于原文件、HDF5、50 份逐轮权重及结果。CPU 也可执行同一流程，但本页没有 CPU 完整训练耗时记录。

## 1. 准备数据和运行路径

先把下方 `/path/to/SEG_45Shot_shots1-9.sgy` 改为自己的真实路径。脚本复用已有导入模板，只填写路径和机器资源；不会修改实验配置。

```bash
python - <<'PY'
from pathlib import Path
import yaml

source = Path('/path/to/SEG_45Shot_shots1-9.sgy').resolve()
if not source.is_file():
    raise FileNotFoundError(source)
root = Path('.local/segc3-example').resolve()
root.mkdir(parents=True, exist_ok=False)

template = Path('configs/reproduction/random_noise/import_seg45.example.yaml')
config = yaml.safe_load(template.read_text())
config['sources']['clean']['path'] = str(source)
config['output'] = str(root / 'clean.h5')
(root / 'import.yaml').write_text(yaml.safe_dump(config, sort_keys=False))

for action in ('train', 'test', 'predict'):
    runtime = {
        'output_dir': str(root / action),
        'device': 'cuda',
        'num_threads': 2,
    }
    if action == 'train':
        runtime.update(
            sources={'prepared': str(root / 'clean.h5')},
            num_workers=2,
            cache_bytes=268435456,
        )
    (root / f'{action}-runtime.yaml').write_text(yaml.safe_dump(runtime, sort_keys=False))
PY

seismic-import .local/segc3-example/import.yaml
```

`clean.h5` 保存原始 clean 幅值与 FFID，没有加噪、归一化或划分。导入从 SEG-Y 读取时间信息；不把采样间隔手动改成 2 ms。运行目录必须是新目录，重复实验请统一更换 `.local/segc3-example`。

这一步自动生成的 train/test/predict runtime，与 [configs/runtime/](../../configs/runtime/README.md) 中的公用模板采用同一格式。想手动填写时可直接使用这些带注释的模板。

资源文件中的 `prepared` 是数据别名；`device` 选择设备，`num_threads` 是 CPU 计算线程数，`num_workers` 是数据加载进程数，`cache_bytes` 是数据缓存预算，单位字节。完整参数见[资源参考](../reference/configuration.md#runtime)。

运行前核对实际布局：

```bash
python - <<'PY'
from collections import Counter
import numpy as np
from seismic.api import open_dataset

groups = []
counts = Counter()
with open_dataset('.local/segc3-example/clean.h5') as store:
    assert len(store.keys) == 1809
    for key in store.keys:
        record = store.read(key)
        assert record.fields['clean'].shape == (201, 625)
        assert record.sampling['dt_seconds'] == 0.008
        assert record.sampling['t0_seconds'] == 0.0
        values = np.unique(record.headers['ffid'])
        assert len(values) == 1
        ffid = int(values[0])
        counts[ffid] += 1
        if ffid not in groups:
            groups.append(ffid)
assert groups == [1, 34, 10, 35, 2, 36, 13, 37, 3]
assert all(count == 201 for count in counts.values())
print('FFID order:', groups)
print('Gathers per FFID:', dict(counts))
PY
```

这些检查针对本例文件。若不通过，应先核对来源和导入组织方式；不要直接套用这份按组索引划分的配置。

## 2. 训练

使用[50轮实验配置](../../configs/random_noise/segc3_unet_clean_gather.yaml)，在选定的 GPU 上运行：

```bash
CUDA_VISIBLE_DEVICES=0 seismic-train configs/random_noise/segc3_unet_clean_gather.yaml --runtime .local/segc3-example/train-runtime.yaml
```

这条命令会完成全部 50 轮，没有 batch 数量截断。下面是它实际执行的流程。

**整组划分。** 先按 FFID 分配完整道集，再在各集合内切 patch。配置中的数字索引对应 FFID 首次出现的顺序，不是 FFID 本身的值。

| 集合 | FFID | 道集数 | patch 数 |
| --- | --- | ---: | ---: |
| 训练 | 1、2、3、10、13、34、35 | 1407 | 16884 |
| 验证 | 36 | 201 | 2412 |
| 测试 | 37 | 201 | 2412 |

**构造样本。** 每个完整 clean 道集按方差 SNR=5 dB 添加高斯噪声，`seed: 42`、`refresh: fixed`，每轮保持固定观测；目标复制 clean，网络直接预测干净信号。噪声由流水线按需重建，不另外保存整份含噪训练文件。

**归一化和切片。** 取当前含噪输入道集的最大绝对值，同时缩放 input 和 target；再切成 128 道×256 样点的 patch，步长为 64 道×128 样点，边界窗口贴合，每集 12 块。标签不单独计算尺度。公式和范围说明见[归一化参考](../reference/normalization.md)。

**网络和优化。** 单通道 U-Net，`base_channels: 32`、`depth: 4`，共 7,762,465 个参数。网络输入为 float32 `[batch, 1, 128, 256]`，输出同形。使用归一化域 MSE、AdamW，学习率 0.001、权重衰减 0，不使用学习率调度。每批 32 个 patch，最后不足一批仍参与；每轮 528 个训练 batch、76 个验证 batch。

**保存权重。** 每轮完整验证，用验证 MSE 最低的权重更新 `train/best.pt`；`epoch_0000.pt` 到 `epoch_0049.pt` 保存各轮状态。`history.json` 记录损失，`split_manifest.json` 保存成员，`resolved_config.yaml` 保存实际使用的全部参数。训练过程不查看测试指标来选权重。

## 3. 测试与反归一化

```bash
CUDA_VISIBLE_DEVICES=0 seismic-test .local/segc3-example/train/best.pt --manifest .local/segc3-example/train/split_manifest.json --preparation synthetic --runtime .local/segc3-example/test-runtime.yaml
```

测试使用训练时留出的全部 201 个道集。`synthetic` 表示从 clean 构造固定含噪观测，再执行权重绑定的归一化和切片；不是再次训练。

预测按 `restore_field: target`、`kind: signal` 恢复原幅值，然后拼接重叠 patch，得到完整 201×625 道集。MSE、MAE、SNR 均与独立原幅值 clean 比较，先逐道集计算，再等权平均。训练 loss 和这里的原幅值 MSE 不在同一数值域。

结果保存到 `.local/segc3-example/test/`：`predictions.h5` 是全部数值预测，`metrics.json` 和 `metrics.csv` 是指标，`gather_00000.png` 等为前三个测试道集的自动图像。只画三张图不限制保存或评价的道集数量。

读取结果：

```bash
python - <<'PY'
import json
from seismic.outputs import read_predictions

root = '.local/segc3-example/test'
with open(root + '/metrics.json') as handle:
    print(json.load(handle)['summary'])
count = 0
for result in read_predictions(root + '/predictions.h5'):
    assert result.prediction.shape == (201, 625)
    assert result.coverage.all() and result.prediction_valid.all()
    assert result.domain == 'original_amplitude'
    count += 1
print('Predicted gathers:', count)
PY
```

应得到 201 个完整预测道集。重新导入会产生新的数据身份，合成噪声也受来源身份影响，因此一次从头运行不保证精确复现下表小数。保留同一 HDF5、划分和权重，才是重放同一实验观测的基础。

## 4. 实际结果与图像

下表来自此前完成的 50 轮训练；本次使用当前代码重推全部测试集，预测数组逐元素一致，603 项原幅值指标独立重算最大差为 0。

| 指标，201 道集等权均值 | 含噪输入 | 预测 |
| --- | ---: | ---: |
| MSE | 21.328246 | 2.902837 |
| MAE | 2.928125 | 0.685259 |
| SNR / dB | 4.999080 | 16.529259 |

输入指标由同一固定噪声观测单独计算，不是该旧配置的 `metrics.csv` 自动包含的列。201/201 道集的 SNR 改善，平均提升 11.530179 dB。

用已有日志和预测生成曲线及首、中、末三个道集的对比图：

```bash
python examples/segc3_random_noise/plot_results.py --source .local/segc3-example/clean.h5 --train-dir .local/segc3-example/train --test-dir .local/segc3-example/test --output .local/segc3-example/figures
```

这是一个[绘图示例](../../examples/segc3_random_noise/README.md)，复用公共绘图、处理和评价组件，不重训或重新执行网络。`figures/comparison.json` 保存上表所需的输入/预测三指标汇总。按输出顺序选图，不根据分数挑选。四列依次为输入、预测、clean 和预测−clean；残差使用独立色阶，阅读时注意色条。

![首个测试道集1407](../assets/segc3_gather_1407.png)

![中间测试道集1507](../assets/segc3_gather_1507.png)

![末个测试道集1607](../assets/segc3_gather_1607.png)

首、末道集的主要同相轴较好保留；中间道集 1507 的上部斜向事件明显削弱，残差中仍有连续同相轴。它的 SNR 约为 10.50 dB，虽然优于含噪输入，但低于总体中位数。**平均指标改善与局部信号损伤可以同时存在。** 本例只展示这组固定训练条件的结果，不将其作为新地质数据的泛化结论。

## 5. 用同一权重预测无标签输入

已经有含噪数据时，先按[数据准备](../data.md)导入为含 `input` 字段、含义为 `observed` 的 HDF5，再运行 `seismic-predict`。它使用全部输入道集，不重新划分、不训练，也不再加噪。

下面从本例首个测试道集重建已有观测，仅去掉标签，演示无标签入口。它仍来自测试集，不是额外的独立泛化数据；自己的数据可直接替换 `observed.h5`。

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import yaml
from seismic.api import import_data, load_manifest, open_dataset
from seismic.processing import Pipeline

root = Path('.local/segc3-example').resolve()
config = yaml.safe_load((root / 'train/resolved_config.yaml').read_text())
manifest = load_manifest(root / 'train/split_manifest.json')
with open_dataset(root / 'clean.h5') as store:
    record = store.read(manifest.members['test'][0].key)
    pipeline = Pipeline(config['data_pipeline'])
    observed = pipeline.prepare_gather(record, stage='test', stop=2).fields['input']
    sampling = record.sampling
np.save(root / 'observed.npy', observed[None, ...])
import_data({
    'sources': {'input': {
        'path': str(root / 'observed.npy'), 'format': 'npy', 'meaning': 'observed',
    }},
    'primary_source': 'input',
    'organization': {'name': 'array', 'params': {}},
    'metadata': {
        'dt_seconds': sampling['dt_seconds'], 't0_seconds': sampling['t0_seconds'],
    },
    'output': str(root / 'observed.h5'),
})
PY

CUDA_VISIBLE_DEVICES=0 seismic-predict .local/segc3-example/train/best.pt .local/segc3-example/observed.h5 --runtime .local/segc3-example/predict-runtime.yaml
```

这里的 `stop=2` 只执行该配置的加噪和目标构造两步，取出**归一化前**的含噪输入。保存的 NPY 是 `[1, 201, 625]`，输入 HDF5 不含 clean。预测输出原幅值波形及图片，评价状态为 `not_applicable`，不是零分。

汇总三次运行：

```bash
seismic-collect .local/segc3-example/train .local/segc3-example/test .local/segc3-example/predict --output-dir .local/segc3-example/report
```

## 本例与当前200轮配置的区别

本页复用的是已经完整运行的独立实验，不能把它的结果归给另一份配置。

| 项目 | 本页50轮配置 | 当前 [segc3_unet.yaml](../../configs/random_noise/segc3_unet.yaml) |
| --- | --- | --- |
| 轮数 / batch size | 50 / 32 | 200 / 192 |
| 学习率 / 权重衰减 | 0.001 / 0 | 0.0001 / 0.00001 |
| 调度器 / 梯度裁剪 | 无 / 无 | cosine，200轮降至0.000001 / 范数1.0 |
| 完整验证频率 | 每轮 | 每10轮及末轮 |
| 周期权重 | 每轮 | 每20轮及末轮；best随验证改善更新 |
| 测试评价 | MSE、MAE、SNR | 另有PSNR、能量带及频带指标 |
| 训练曲线与样例 | 训练后从日志和结果绘制 | 已配置训练中监控 |

两份配置的数据组织、FFID 划分、Gaussian 5 dB、gather/max_abs、patch 尺寸和 U-Net 结构相同。50 轮权重仍使用自身绑定的评价与恢复配置，不在推理时悄悄替换为 200 轮配置。要体验完整评价，请单独运行对应的新实验。

本页数据下载与权重下载尚未提供；已有指定数据的用户可以按上述命令从头训练。小数据入门仍见[快速随机噪声教程](random_noise.md)。
