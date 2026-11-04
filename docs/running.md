# 6. 推理与恢复

这一步读取已有 checkpoint，对原测试集或新数据预测，再恢复输出含义和位置。权重绑定网络、处理流水线及全局拟合状态，普通推理不要求原训练数据在线。

输入是权重、测试成员清单或新 HDF5，以及本次运行的 runtime。输出是恢复后的道集波形，或初至概率/到时；有匹配参考时同时评价。前一步见[模型与训练](training.md)。

## 对应配置：波形输出

[SEG C3 U-Net 50 轮配置](../configs/random_noise/segc3_unet_clean_gather.yaml)使用：

```yaml
inference:
  batch_size: 32               # 一次预测的 patch 数，与训练 batch 分开设置
  restore_field: target       # 撤销模型监督字段对应的处理链
  kind: signal                # 输出是直接预测的干净信号
```

这是波形解释的简写。它对应 `interpretation.name: waveform`；完整形式可以显式填写 `restore_order: patch_then_merge` 和 `subtract_from_input`，但不能与同层简写混用。波形解释参数见[完整明细](reference/results.md#interpretationwaveform)。这些科学选择在训练配置中确定，普通预测从 checkpoint 读取，不在 runtime 中临时改写。

| 模型学到的目标 | `kind` | 恢复方式 |
| --- | --- | --- |
| 直接预测信号 | `signal` | 恢复尺度与偏置，得到信号 |
| 原幅值噪声经同一归一化后作为目标 | `direct_noise` | 恢复噪声的尺度与偏置 |
| 归一化后相减构造的残差 | `residual` | 只恢复尺度，不加仿射偏置 |

后两种最终需要信号时，设置 `subtract_from_input: true`，在恢复后由原幅值 input 减去噪声。目标构造位置见[输入与目标](samples.md)，不能仅凭字段叫 `target` 就推断预测含义。

## 逆处理与拼接

按训练绑定的流水线处理新输入。`global` 归一化复用训练状态；道集、逐道或 patch 的局部状态由当前输入计算。预测后每个 patch 先使用自身状态逆处理，再按原窗口位置融合；重叠区域按覆盖计数平均。

时间增益按原始时间位置逆处理；多个可逆步骤按反向顺序撤销。裁幅等不可逆步骤不能恢复已丢失的幅值。输出保留源道索引、覆盖范围及预测有效性，未覆盖位置不当成有效零。

## 初至概率与到时

[Halfmile ResUNet](../configs/first_break/halfmile_res_unet.yaml)采用独立解释器：

```yaml
inference:
  batch_size: 64
  interpretation:
    name: first_break
    params:
      input_domain: logits     # 先 sigmoid，再拼接概率；probability 不重复 sigmoid
      threshold: 0.5           # 在重建完整段上取首个达到阈值的样点
```

概率不作波形反归一化。未达到阈值记录为无检出；到时样点从 0 计数，已知 dt/t0 时可输出秒值。`accumulation_dtype` 控制概率融合精度，全部参数见[初至解释明细](reference/results.md#interpretationfirst_break)。

## 原测试集、外部测试与预测

| 操作 | 数据从哪里来 | 是否再次划分 | 评价条件 |
| --- | --- | --- | --- |
| `test --manifest` | checkpoint 对应清单中的原 test 成员 | 否 | 必须有可用参考和评价组件 |
| `test --source` | 传入 HDF5 的合适完整道集 | 否 | 必须有可用参考和评价组件 |
| `predict` | 传入的新 HDF5 | 否 | 无标签时只保存预测；有参考时按绑定配置评价 |

这些操作均不训练。`--manifest` 必须匹配 checkpoint 的实际划分，目前要求测试成员为完整道集；局部 patch 测试窗口尚无独立评价协议。外部测试应准备真正独立数据，不能把包含训练成员的整个来源当成泛化测试集。

## 执行命令及输入输出

以下以[随机噪声 50 轮实验](examples/segc3_random_noise.md)的路径为例，要求先有该实验 checkpoint，并填写 [test/predict runtime 模板](../configs/runtime/README.md)。每次运行使用新 `output_dir`。

### 原测试集与外部测试

原来源只有 clean，通过 `synthetic` 重放固定的测试噪声：

```bash
seismic-test results/segc3-unet-50/train/best.pt --manifest results/segc3-unet-50/train/split_manifest.json --preparation synthetic --runtime configs/runtime/segc3-test.local.yaml
```

外部若已准备同位置的含噪 input 与干净 clean，导入为 `/data/segc3/external_pair.h5`，给本次测试另填 `segc3-external-test.local.yaml`，则使用：

```bash
seismic-test results/segc3-unet-50/train/best.pt --source /data/segc3/external_pair.h5 --preparation existing --runtime configs/runtime/segc3-external-test.local.yaml
```

`--preparation` 必填。`existing` 消费已有观测；`synthetic` 从完整参考执行绑定的 test 构造步骤，不表示“有标签/无标签”。已有含噪 input 不应再通过 synthetic 加噪一次。真实采样、字段含义、模型输入和处理依赖须与绑定配置相容。

### 纯输入预测

将新观测导入为包含 `input` 的 `/data/segc3/external_input.h5`，填写 `segc3-predict.local.yaml` 后运行：

```bash
seismic-predict results/segc3-unet-50/train/best.pt /data/segc3/external_input.h5 --runtime configs/runtime/segc3-predict.local.yaml
```

predict 跳过合成退化和目标构造。需要额外 mask 的模型还须提供真实 `observed`；不会通过零值反推 mask。无标签时评价状态为 `not_applicable`。

**保存产物：** `predictions.h5`、`metrics.json`、图像和运行记录；test 还保存 `test_request.json`、`test_observations.json`。具体目录由 runtime 决定，数值字段和图像含义见[评价与结果输出](results.md)。

## 参数明细

| 配置或命令项 | 完整参数 |
| --- | --- |
| `inference.batch_size`、波形简写和解释器结构 | [实验配置](reference/configuration.md#experiment) |
| `interpretation: waveform` | [恢复字段、kind、相减和恢复顺序](reference/results.md#interpretationwaveform) |
| `interpretation: first_break` | [模型输出域、阈值和融合精度](reference/results.md#interpretationfirst_break) |
| test 的 `preparation` | [已有或合成观测](reference/results.md#test) |
| runtime | [路径、设备、资源](reference/configuration.md#runtime) |

## 对应函数接口

`seismic.api.predict(checkpoint, source, *, runtime=None)` 对新来源预测；`evaluate_test(checkpoint, *, preparation, manifest=None, source=None, runtime=None)` 在清单与外部来源中恰选一个。二者返回 `RunResult`，算法与命令相同。完整签名、状态、形状及失败说明见[推理模块](../src/seismic/inference/README.md)。

## 续训

续训属于模型训练，具体操作移至[模型与训练：续训](training.md#续训)。用已有权重推理无需续训。原有命令的模型与处理兼容要求仍由 checkpoint 严格校验。

下一步：[7. 评价与结果输出](results.md)。返回[教程目录](README.md)。
