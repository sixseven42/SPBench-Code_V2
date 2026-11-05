# 训练中与训练后的验证图集

这一步用已经保存的权重，观察模型在完整验证道集和局部区域上的变化。五种波形任务与初至任务使用同一命令 `seismic-visualize`，不需要重训。

## 本例的选择及理由

每 10 轮展示 **1 个固定验证道集、1 个随机验证道集、随机集的 4 个局部窗**。固定集方便比较同一个位置是否改善；随机集让读者看到其他样本；局部窗用于检查细节。每次通常得到 6 张 PNG，窗口太大、可用起点不足时局部图会少于 4 张。

选择只来自训练保存的 validation 清单。同一组验证成员、同一种子和同一轮次，换网络也会选择相同成员；随机集排除固定集，但不同轮次可以再次抽中同一个道集。局部窗从完整恢复结果裁出，不重新推理，不改变训练 patch。

## 输入：训练目录和两份配置

训练目录必须有 `resolved_config.yaml`、`split_manifest.json` 和待查看的权重，原始 HDF5 也要仍可读取。图集直接沿用保存的验证成员、观测生成方法、模型与处理状态，不需要再写模型超参数或 SHA。

复制[公用运行模板](../configs/runtime/visualize-runtime.yaml)，以已有的 SEG C3 50 轮实验为例：

```bash
cp configs/runtime/visualize-runtime.yaml configs/runtime/visualize.local.yaml
```

打开 `configs/runtime/visualize.local.yaml`，填写：

```yaml
train_dir: results/segc3-unet-50/train     # 之前 train 命令的输出目录
output_dir: results/segc3-unet-50/gallery  # 新建的独立图集目录
checkpoint: null                         # 扫描已有周期权重
sources: null                            # 原 HDF5 没搬动时保持 null
device: cpu                              # 独立 CPU 出图；不会自动分配 GPU
num_threads: 2                           # 每个出图进程的 CPU 线程数
workers: 1                               # 一次处理一个权重，限制资源占用
cache_bytes: 67108864                     # 每个进程 64 MiB 道集缓存
poll_seconds: 10                         # 监听新权重的等待间隔（秒）
```

相对路径均按运行命令的工作目录解析，本页命令从仓库根目录运行。机器配置 `*.local.yaml` 不上传 Git。换实验时主要改 train_dir/output_dir；HDF5 搬移时将 sources 填为原文件的新路径数组，例如 `[data/segc3-clean.h5]`，程序自行核对身份。

展示规则在[validation.yaml](../configs/visualization/validation.yaml)：

```yaml
format: seismic-next-visualization
schema_version: 1
checkpoints:
  interval: 10                   # 完成第 10、20……轮；只读取已有权重
  include_final: true             # 也包括最后一轮，即使不是 10 的倍数
sampling:
  name: fixed_random
  params:
    fixed_gathers: 1              # 跨轮不变的验证道集数
    random_gathers: 1             # 每轮随机选择的额外验证道集数
    patches_per_random_gather: 4  # 每个随机集的放大窗数
    patch_size: [128, 256]        # 放大窗 [道数, 时间样点]，超出真实尺寸会缩小
    seed: 42                     # 独立于训练的选样种子
display:
  name: comparison
  params:
    percentile: 99.0             # 波形显示色阶；不修改保存波形和评价指标
```

只有一个验证道集时，将 random_gathers 改为 0；成员不足会明确报错。改变选样或色阶后用新的 output_dir，保留原图以便比较。

## 命令：补历史、跟随训练、只看一个权重

先按[安装说明](installation.md)安装当前代码及 train 依赖；更新已有源码安装后若没有新命令，可重新执行 `python -m pip install -e '.[train]'`。

批量处理已经保存的轮次，完成后退出：

```bash
seismic-visualize configs/visualization/validation.yaml --runtime configs/runtime/visualize.local.yaml
```

训练还在进行时，在另一个终端执行下面的命令。它先补已有权重，再跟随新权重；可在 train 初始化前启动：

```bash
seismic-visualize configs/visualization/validation.yaml --runtime configs/runtime/visualize.local.yaml --watch
```

`--watch` 是持续运行的前台进程；它先等待训练初始化，再创建图集目录，不会提前占用训练目录。训练正常结束或记录失败后，处理完现有节点再退出。Ctrl+C 只停止本工具及其出图进程。若训练被强制终止而未写结束记录，监听仍会等待，应手动停止。

只看 best 或任意已保存权重时，将 runtime 的 checkpoint 改为其路径，例如 `results/segc3-unet-50/train/best.pt`，并使用新的 output_dir，再执行第一条命令。单权重模式不能同时指定 --watch；训练中的 best 会更新，跟随训练请使用周期模式。

**出图间隔与保存权重间隔分开。** 工具无法生成未保存轮次的结果：若训练每 20 轮才保存，默认每 10 轮图集会在 status.json 中列出缺失的 10、30……轮。已有实验可把展示 interval 设为 20；新实验若希望每 10 轮出图，在训练前将实验副本的 trainer.params.checkpoint_interval 设为 10。无需改变 batch、学习率或验证频率，已运行实验的保存配置也不会被工具改动。

## 输出：从索引打开图像

```text
results/segc3-unet-50/gallery/
  README.md                      # 逐轮图集入口
  status.json                    # 完成、失败及缺少权重的轮次
  binding.json                   # 自动记录训练和展示设置，不需要手填
  epoch_0010/                    # 已完成 10 轮，对应 epoch_0009.pt
    README.md                    # 当前轮次图像预览
    fixed_01_gather.png
    random_01_gather.png
    random_01_patch_01.png        # 通常还有 patch_02、03、04
    predictions.h5               # 两个完整道集的数值预测
    selection.json               # 成员与局部窗在原道集中的范围
    metrics.json                 # 仅这些验证成员的诊断指标
    resolved_config.json         # 完整展示设置和运行资源
    receipt.json                 # 当前节点的执行及文件记录
  logs/                          # 每个轮次的运行日志
  requests/                      # 每个轮次的执行输入
```

单权重模式使用 `single_epoch_NNNN/`，NNNN 是权重实际完成轮数。图集目录的轮数从 1 计数，训练权重文件编号从 0 计数。

再次执行相同命令会核验并跳过已完整生成的节点，不覆盖它们。失败默认保留，先查看 logs 和 receipt；解决资源或其他临时问题后，用以下命令将旧失败节点归档到 attempts 再重试：

```bash
seismic-visualize configs/visualization/validation.yaml --runtime configs/runtime/visualize.local.yaml --retry-failed
```

成功产物被手动删改、权重换了或展示配置变了，须用新的输出目录，不能用 --retry-failed 覆盖。命令退出码 0 表示所选计划完成，1 表示失败，2 表示缺少计划权重等不完整状态，130 表示手动停止。训练还没结束时，单次批量补图可能返回 2；查看 missing_epochs，或改用 --watch。

## 如何看图

波形四联图依次为输入、恢复后的预测、参考、**预测−参考**。输入与预测等均在原幅值域，前三幅共享显示范围，残差有自己的色标，比较时要读色标数值。若网络预测噪声，图中 prediction 是按原配置反归一化并相减后的信号。随机窗是完整结果的一部分，不是另外选出来的“效果最好 patch”。

初至图展示原始波形与概率两幅图，青线是真值到时，红线是预测到时。概率色阶固定 [0,1]；无有效到时标签或全零标签的道不绘真值，未检出则不绘预测。局部窗不会把窗首的 1 错当新初至。已知 dt/t0 使用实际秒轴，否则显示采样点；完整原道索引和裁剪区间在 selection.json，波形局部图横轴从该窗 0 开始。

这两集的 metrics 只辅助看图，不替代完整验证/测试指标，也不改变 best 选择。CPU 与 GPU、不同计算库版本可能有小的数值差异；跨网络比较建议保持相同数据清单、种子和设备。

## 完整参数明细

以下表格由本模块 schema 自动生成。它与训练的 `outputs.params.training_monitor` 是两个入口；原有监控图和曲线继续保留。

<!-- BEGIN GENERATED VISUALIZATION PARAMETERS -->
### 配置根字段

| 参数 | 类型 | 必填 | 默认值 | 约束 | 作用 |
| --- | --- | --- | --- | --- | --- |
| `format` | "any" | yes | — | {"const": "seismic-next-visualization"} | 展示配置格式，固定为 seismic-next-visualization。 |
| `schema_version` | "any" | yes | — | {"const": 1} | 展示 schema 版本，固定为 1。 |
| `checkpoints` | "object" | no | {} | {"additionalProperties": false, "required": []} | 选择已保存的周期权重，子参数见下表。 |
| `sampling` | "object" | no | {"name": "fixed_random", "params": {}} | {"additionalProperties": false, "required": ["name", "params"]} | name 固定为 fixed_random；params 见选样表。 |
| `display` | "object" | no | {"name": "comparison", "params": {}} | {"additionalProperties": false, "required": ["name", "params"]} | name 固定为 comparison；params 见显示表。 |

### checkpoints

| 参数 | 类型 | 必填 | 默认值 | 约束 | 作用 |
| --- | --- | --- | --- | --- | --- |
| `interval` | "integer" | no | 10 | {"minimum": 1} | 完成轮数的间隔；只读已有权重，不改变训练保存频率。 |
| `include_final` | "boolean" | no | true | {} | 最后一轮不为间隔倍数时也纳入，需要有对应权重。 |

### sampling.params

| 参数 | 类型 | 必填 | 默认值 | 约束 | 作用 |
| --- | --- | --- | --- | --- | --- |
| `fixed_gathers` | "integer" | no | 1 | {"minimum": 0} | 跨轮固定的验证道集数。 |
| `random_gathers` | "integer" | no | 1 | {"minimum": 0} | 每轮随机选取的额外验证道集数，排除固定成员。 |
| `patches_per_random_gather` | "integer" | no | 4 | {"minimum": 0} | 每个随机集的局部窗数，起点不重复，可用位置不足时减少。 |
| `patch_size` | "array" | no | [128, 256] | {"maxItems": 2, "minItems": 2} | 展示窗 [道数,时间样点]，长度恰为 2、每项正整数，超出实际尺寸时缩小；不改训练 patch。 |
| `seed` | "integer" | no | 42 | {"minimum": 0} | 独立选样种子；同验证总体/种子/轮次跨网络一致。 |

### display.params

| 参数 | 类型 | 必填 | 默认值 | 约束 | 作用 |
| --- | --- | --- | --- | --- | --- |
| `percentile` | "number" | no | 99.0 | {"exclusiveMinimum": 0, "maximum": 100} | 仅控制波形色阶的绝对幅值百分位；概率固定 [0,1]。 |

### runtime

| 参数 | 类型 | 必填 | 默认值 | 约束 | 作用 |
| --- | --- | --- | --- | --- | --- |
| `train_dir` | "string" | yes | — | {"minLength": 1} | 包含保存配置和划分的训练目录，watch 可等待初始化。 |
| `output_dir` | "string" | yes | — | {"minLength": 1} | 独立图集目录；同身份完整节点可复用。不能等于训练目录或其上级。 |
| `checkpoint` | ["string", "null"] | no | null | {"minLength": 1} | null 扫周期权重；填写路径则只画该权重，不能配合 watch。 |
| `sources` | ["array", "null"] | no | null | {"minItems": 1} | 原 HDF5 搬移后填非空路径字符串数组；自动核对保存身份，不重新划分。 |
| `device` | "string" | no | "cpu" | {"pattern": "^(cpu&#124;cuda(:[0-9]+)?)$"} | cpu、cuda 或 cuda:N，使用明确分配的设备，不自动抢占 GPU。 |
| `num_threads` | "integer" | no | 2 | {"minimum": 1} | 每个推理进程的 CPU 线程数。 |
| `workers` | "integer" | no | 1 | {"minimum": 1} | 同时处理的权重数量；GPU 必须为 1。 |
| `cache_bytes` | "integer" | no | 67108864 | {"minimum": 0} | 每个工作进程的道集缓存预算（字节）。 |
| `poll_seconds` | "number" | no | 10 | {"exclusiveMinimum": 0} | 监听新权重的等待间隔（秒），必须大于零。 |
<!-- END GENERATED VISUALIZATION PARAMETERS -->

当前入口适用于普通 supervised 权重、完整验证道集及有匹配参考的波形/初至解释器。无标签新数据仍用 `seismic-predict`，测试集用 `seismic-test`；按 patch 划分的局部验证和特殊训练器不能自动扩展为这类整集图。开发扩展与失败合同见[模块说明](../src/seismic/visualization/README.md)。

返回[训练](training.md)、[评价与输出](results.md)或[教程目录](README.md)。
