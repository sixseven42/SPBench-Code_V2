# 2. 数据筛选与划分

划分决定哪些数据用于训练、哪些用于选择权重、哪些留作最终测试。它不改变波形，也不负责切 patch。普通训练在 `seismic-train` 内自动完成划分；你主要填写实验配置的 `data.split`。

本页先解释选择，再列参数和命令。还没有统一 HDF5 数据时，先看[数据导入](../data.md)；完整实验见 [SEG C3 随机噪声](../examples/segc3_random_noise.md)和[插值](../examples/segc3_interpolation.md)。

## 先筛选，再划分

`data.selection` 是可选块，在分配集合前筛选已有道集。当前通用注册规则 `min_traces` 按道数保留合格道集，下面以保留至少 16 道的道集为例，数值应按你的实验要求选择：

```yaml
selection:
  name: min_traces
  params:
    minimum: 16               # 保留道数至少为 16 的道集
```

这段放在实验的 `data` 内，与 `roles/split` 并列。它不切除道集内的道，也不按波形幅值判断质量。全部通过或部分排除均记录在 `selection.json`；没有合格数据时失败。按炮号组划分时，比例、数量和显式索引都针对筛选后的单位。

类型、默认与约束见[筛选参数](data.md#selectionmin_traces)。API 可用 `select_gathers(sources, config)` 得到 `GatherSelection`，再传给 `split_dataset`；普通训练命令自动编排。更多空间/幅值条件不能靠改规则名自行获得，需新增相应组件。

## 1. 先看配置放在哪里

下面是实验 YAML 中的 `data` 部分，适用于已经存有 `input`、`target` 字段的配对数据。将它放进完整实验配置，其他模型、处理和训练配置仍按所选实验填写。

```yaml
data:
  source_alias: prepared         # 在 runtime.sources.prepared 中填写 HDF5 路径
  roles:
    input: input                # 左侧为运行角色，右侧为 HDF5 字段名
    target: target
  split:
    unit: gather                # 一个道集作为不可拆开的分配单位
    assignment: random          # 先打乱单位顺序，再分配
    ratios: [0.7, 0.15, 0.15]   # 训练、验证、测试的道集数量比例
    seed: 42                    # 只控制这次集合划分的随机性
```

**本例的选择：按道集随机分配。** 适合道集本身就是你希望隔离的单位。如果同一炮被拆成多个道集，且希望整炮只属于一个集合，应改用下文的 `field_group`。

输入为 runtime 绑定的 HDF5 来源；有 `data.selection` 时，先筛选再划分。输出是实际成员清单 `split_manifest.json`。数据预处理和训练接着消费清单，不需要先把原 HDF5 拆成三个文件。

## 2. 哪些数据必须分在一起

`unit` 回答的是“什么东西不能跨集合拆开”，与网络选择无关。

| 你的目的 | `unit` | 一个分配单位 | 需要的额外信息 |
| --- | --- | --- | --- |
| 每个完整道集归属一个集合 | `gather` | 一个已存储道集 | 无需炮号 |
| 同一炮的所有道集归属一个集合 | `field_group` | 同一来源内，指定道头值相同的一组道集 | `group_fields: [ffid]`，且已保存该道头 |
| 按多个道头的组合分组 | `field_group` | 如 `(ffid, receiver_line)` 相同的一组道集 | 两个道头都须已保存且在各道集内恒定 |
| 将窗口分别分配 | `patch` | 一个预先规划的 patch 窗口 | `data_pipeline` 的 `patchify` 参数 |

**“全局划分”不是一个名为 `global` 的选项。** 若指把多个来源合在一起分配，可在 runtime 为同一个来源别名填写有序文件列表，再选择 `gather` 或其他单位。若指全局归一化，则是 `normalize.params.scope: global`，与本页的划分单位不同。

**道集也不一定等于一炮。** SEG C3 例子每 201 道存成一个道集，同一炮号下有多个道集；按 `gather` 随机划分可能把同一炮放入不同集合。选择 `unit: field_group` 并填写 `group_fields: [ffid]` 才会将该炮的道集一起分配。

多个字段表示按值相等分组。例如 `[ffid, receiver_line]` 允许同炮的不同接收线分属不同集合，不能称为整炮隔离；它也不表示按任意空间范围或距离阈值分组。

## 3. 炮号从哪里来：先读道头，再引用字段

“指定字节”是**导入时读取道头的方法**，不是划分算法。分成两步填写，便于更换数据格式。

### 第一步：在导入配置中保存炮号

以下沿用 SEG C3 文件的道头定义。将配置存为 `configs/runtime/segc3-import.local.yaml`，替换数据和输出路径后执行导入。其他 SEG-Y 文件须按其实际定义选择字节和整数类型。

```yaml
sources:
  clean:
    path: /data/segc3/SEG_45Shot_shots1-9.sgy
    format: segy
    meaning: clean
primary_source: clean
organization:
  name: fixed_traces             # 本文件每 201 道保存为一个道集
  params:
    traces_per_gather: 201
headers:
  - name: ffid                  # 导入后使用这个字段名
    byte: 9                     # 道头中从第 9 字节开始；字节从 1 计数
    dtype: int32                # 读取 4 字节整数，即第 9—12 字节
output: /data/segc3/clean.h5     # 新建 HDF5 文件
```

```bash
seismic-import configs/runtime/segc3-import.local.yaml
```

输出 HDF5 保存波形及逐道的 `ffid`。划分时要求一个道集内的 `ffid` 有限且全部相同，否则无法把整个道集归到某一炮，会明确报错。

如果原始道序不适合固定道数组织，可以在导入时选择 `organization.name: header_groups`，通过 `params.keys` 按已声明的道头组成道集。它决定“怎样组成道集”；`data.split` 决定“这些道集属于哪个集合”。完整组织参数见[导入与组织手册](data.md)。

### 第二步：在实验配置中按已保存字段划分

下面只展示可替换的 `data.split` 块；SEG C3 的 `source_alias` 和 `roles` 保留所选实验原值。

```yaml
unit: field_group
group_fields: [ffid]            # 引用 HDF5 中保存的道头名
assignment: random
ratios: [0.7, 0.15, 0.15]       # 按炮号组数量分配
seed: 42
```

**本例的选择：随机约 70% 的炮号用于训练。** 同一来源内选中炮号的全部道集都进入训练集，其余炮号分给验证和测试。因此比例针对炮号数量，不保证恰好有 70% 的道、patch 或波形样点参与训练。

`split` 中没有 `byte`、`dtype` 参数，不能在这里直接重读 SEG-Y。NPY/NPZ 导入也不会从振幅推断炮号；没有保存相应道头时，先准备真实元信息，或使用 `gather`。

**分组限于同一来源文件及其修订。** `a.h5` 和 `b.h5` 都有炮号 1，并不会自动合成同一组。若它们代表同一物理炮而要求共同归属，需在实验准备中明确组织或指定成员；不能只填 `[ffid]` 就假定已经跨文件隔离整炮。

## 4. 按比例、数量还是指定成员分配

先确定单位，再选择 `assignment`。下列片段均放在 `data.split`，不能互相叠加。

| `assignment` | 如何分配 | 配套参数 | 适合什么情况 |
| --- | --- | --- | --- |
| `sequential` | 按确定的单位顺序依次给训练、验证、测试 | `ratios` 或 `counts`，不填 `seed` | 明确需要按顺序留出数据 |
| `random` | 用 `seed` 打乱单位后依次分配 | `ratios` 或 `counts`，必须填 `seed` | 随机抽取道集或炮号组 |
| `explicit` | 直接指定三组单位索引 | `members`，不填比例、数量或 `seed` | 需要固定成员的实验 |

### 按比例：允许取整，不保证每组样点数量相同

`ratios` 按训练、验证、测试顺序填写三个正权重；`[7, 1.5, 1.5]` 与 `[0.7, 0.15, 0.15]` 等价，不要求总和为 1。

例如 9 个炮号组按 `[0.7, 0.15, 0.15]` 分配，理想数量为 `[6.3, 1.35, 1.35]`。先向下取整，再按小数部分大小分配余量；相同时按训练、验证、测试顺序，最终得到 **6／2／1 炮**。三个集合都必须非空，单位过少时要调整比例或增加数据。

### 按数量：明确要几个单位

若恰有 9 个炮号组，希望按单位顺序分成 7／1／1：

```yaml
unit: field_group
group_fields: [ffid]
assignment: sequential
counts: [7, 1, 1]               # 总和必须等于选定单位数 9
```

这不是“7 个 batch”或“前 7 个道集”。如果一个炮号组含 201 个道集，这里的 7 个训练单位会展开为 1407 个道集。要保持数量但随机选炮，改为 `assignment: random` 并补 `seed` 即可。

### 指定成员：填写零基单位索引，不是原始炮号

```yaml
unit: field_group
group_fields: [ffid]
assignment: explicit
members:
  train: [0, 1, 2, 3, 4, 5, 6]
  validation: [7]
  test: [8]
```

**本例的选择：固定 9 个炮号组的归属。** 只有已经确认单位索引 0—8 依次对应炮号 1—9，才可将它解释为“1—7 炮训练、8 炮验证、9 炮测试”。[SEG C3 50 轮实验](../examples/segc3_random_noise.md)同样采用显式分配，但其实际索引和原始炮号映射须查看该实验配置，不能直接套用本段示例。原始炮号若是 101、205、309，也仍填写相应的单位索引，不能把炮号直接填进 `members`。

确定单位顺序时遵循：

1. 按 runtime 中来源文件列表的顺序，再按文件内的 `gather_order` 遍历。
2. `field_group` 按道头组合在上述遍历中**首次出现**的顺序编号；不是划分时再次按炮号排序。导入的 `header_groups` 自身会按组合值升序组织道集，两者职责不同。
3. `patch` 按预规划窗口列表的顺序编号。筛选后再编号，索引针对留下的单位。

三组 `members` 必须把全部选定单位恰好覆盖一次，不能重复、遗漏或留空。只想使用部分数据时，应先配置筛选，而不是在 `members` 中漏掉单位。

## 5. 按 patch 划分时还要改什么

**选择理由：** 只有你明确希望将同一道集的不同窗口分给不同集合时才用 `patch`。若希望测试未见过的整炮，使用前面的炮号分组更直接。

训练命令会根据 `patchify` 参数先规划窗口位置，再按 `data.split` 分配；它不会先把所有窗口波形写到磁盘。以下是已有配对数据实验的两个配置片段：

```yaml
data:
  source_alias: prepared
  roles: {input: input, target: target}
  split:
    unit: patch
    assignment: random
    ratios: [0.7, 0.15, 0.15]
    seed: 42
data_pipeline:
  - id: windows
    name: patchify
    params:
      size: [16, 16]            # [道数, 时间样点数]；按数据和网络选择
      stride: [16, 16]
  - id: scale
    name: normalize
    params:
      method: max_abs
      scope: patch              # 每个窗口只使用自身输入拟合尺度
      state_source: input
      apply_to: [input, target]
```

这些是选择示例值，不是所有数据的推荐尺寸。这里将归一化放在切窗后，避免用同一道集的验证或测试区域计算训练窗口尺度；不能只将原配置的 `unit` 改成 `patch`，却不检查原有归一化、裁幅等统计范围。按训练窗口拟合的 `global` 归一化也有已实现组合，具体见[归一化手册](normalization.md)。

需要同时满足以下条件：

- **跨集合窗口不能覆盖同一原始位置。** 同一集合内可重叠；分到不同集合的窗口若相交，会报错。
- **`stride == size` 不总能避免重叠。** 道集边界会贴合最后一个窗口；尺寸不能整除时，末尾窗口仍可能相交。例如长度 40、窗口和步长均为 16，最后窗口从 24 开始，与从 16 开始的窗口相交。
- **当前独立测试命令要求整道集成员。** 训练支持 patch 分配，但 `seismic-test --manifest` 会拒绝包含局部测试窗口的清单；不能将它扩成整道集后声称只评价了留出窗口。可以用 `--source` 对另备的独立完整道集评价，那是另一套外部测试数据。

普通 `gather` / `field_group` 划分后仍会切 patch 训练。区别在于，同一个分配单位产生的窗口都继承其集合归属。

## 6. 逐项参数

以下小节对应 `data.split` 内部字段。类型、默认值和约束从代码定义生成；“必填”相对于当前父对象，例如仅启用 `members` 时才要求它的三个子字段。所有数量均按 `unit` 计算，没有秒或米等物理单位。

<!-- BEGIN GENERATED SPLIT PARAMETERS -->

### `unit`

字符串；可选，默认 `"gather"`。

可选值：`gather`、`field_group`、`patch`。

集合分配的单位：gather按道集，field_group按同一来源的恒定道头组合，patch按已规划窗口。它决定隔离层级，不能将分段随机划分称为整炮隔离。

### `group_fields`

数组；可选，默认 `[]`。

每项为字符串字段名；各项不能重复。

组成分配单位的已保存道头名称列表；仅field_group需要非空。每个道集内这些字段必须恒定，无法用第一道冒充整集标识。

### `assignment`

字符串；必填，无默认值。

可选值：`sequential`、`random`、`explicit`。

sequential按单位顺序分配；random先按显式seed打乱；explicit使用给定索引。更改算法会更改成员，需新实验身份。

### `ratios`

数组；可选，无默认值；省略行为见下文。

每项为数值，必须大于 0；至少 3 项；至多 3 项。

训练/验证/测试的三个正权重，按此顺序填写。按分配单位而非道数计算，用最大余数法取整；与counts二选一，不保证小数据的每集都非空。

### `counts`

数组；可选，无默认值；省略行为见下文。

每项为整数，必须大于或等于 1；至少 3 项；至多 3 项。

训练/验证/测试的三个精确单位数，总和必须等于全部选定单位数。例如[2,1,1]需要4个单位；不是每批样本数。

### `seed`

整数；可选，无默认值；省略行为见下文。

必须大于或等于 0。

仅random分配时使用的非负随机种子，控制PCG64成员打乱；顺序或显式分配时不要填写。它与训练初始化seed分开。

### `members`

对象；可选，无默认值；省略行为见下文。

提供本对象时须包含：`train`、`validation`、`test`；不接受未声明的字段。

explicit分配的三组零基单位索引；须完整覆盖且无重复，顺序由源/道集或字段组确定。索引不是SEG-Y里显示的炮号。

### `members.train`

数组；必填，无默认值。

每项为整数，必须大于或等于 0；至少 1 项；各项不能重复。

训练单位索引列表，零基且非空；只用此集合更新参数、拟合全局处理状态，不将测试成员放入此处。

### `members.validation`

数组；必填，无默认值。

每项为整数，必须大于或等于 0；至少 1 项；各项不能重复。

验证单位索引列表，零基且非空；用于监控与选择best权重，不参与梯度更新或全局统计拟合。

### `members.test`

数组；必填，无默认值。

每项为整数，必须大于或等于 0；至少 1 项；各项不能重复。

测试单位索引列表，零基且非空；训练结束后独立评价，用保存的manifest重放成员。
<!-- END GENERATED SPLIT PARAMETERS -->

参数之间还须满足：`field_group` 必须填写非空 `group_fields`，其他单位不能填写非空值；`random` 必须有 `seed`，其他方式禁止；`sequential/random` 在 `ratios/counts` 中恰选一个；`explicit` 只用 `members`。这些条件也由配置解析器校验。

## 7. 运行哪些命令，得到哪些文件

普通使用没有单独的 `seismic-split` 命令，也不需要先运行划分脚本。以无需下载数据的[小型配对例子](../quickstart.md)为例，在仓库根目录、已安装的环境中执行：

```bash
python examples/tutorial/prepare.py --output .local/split-demo
seismic-train examples/tutorial/experiment.yaml --runtime .local/split-demo/train-runtime.yaml
seismic-test .local/split-demo/train/best.pt --manifest .local/split-demo/train/split_manifest.json --preparation existing --runtime .local/split-demo/test-runtime.yaml
```

**本次命令采用原教学配置：4 个道集按 `gather/sequential/counts=[2,1,1]` 分配。** 本页前面的比例、炮号和 patch 片段是替代方案；这些命令不会自动应用它们。修改划分时，另存实验配置，换一个新的训练输出目录再运行。

| 阶段 | 读取什么 | 本例产物 |
| --- | --- | --- |
| 准备 | 自动生成的小型配对数组 | `.local/split-demo/paired_clean.h5` 及 runtime 文件 |
| 训练中的划分 | HDF5 元信息、`data.split` | `train/split_manifest.json`，记录实际成员与分配规则 |
| 训练与验证 | 成员清单、处理和模型配置 | `train/resolved_config.yaml`、`best.pt`、`epoch_0000.pt`、`history.json`、`run.log`（本例只跑 1 轮） |
| 独立测试 | checkpoint 和匹配的原清单 | `test/predictions.h5`、`metrics.json` 及图像 |

查看已经保存的清单，不会再次训练：

```python
from seismic.api import load_manifest

manifest = load_manifest(".local/split-demo/train/split_manifest.json")
print(manifest.config["resolved_unit_members"])
for name, refs in manifest.members.items():
    print(name, len(refs), [ref.key.gather_id for ref in refs])
```

该例实际单位索引为 `train: [0, 1]`、`validation: [2]`、`test: [3]`。`resolved_unit_members` 记录分配单位索引；`members` 保存展开后的 `SampleRef`。对 `field_group`，一个单位可展开为多个完整道集；对 `patch`，一个引用代表一个窗口，因此不要混用这两种计数。

每个 `SampleRef` 包含来源/道集键、样本身份、道与时间的起止位置、原始形状和 patch 形状；窗口索引从 0 开始，左闭右开。它记录位置而非波形数组，不改变数据的 dtype。

测试读取 checkpoint 绑定的实际清单，不会凭 `seed` 重新抽一次。修改 `data.split` 也不会更改已有权重的训练成员，需要新训练。划分本身不需要逆处理；归一化状态及预测恢复由处理和推理组件负责。

## 8. 需要单独查看划分时，用 Python API

已经完成上节数据准备后，可以独立预览一种划分，不启动训练：

```python
from seismic.api import split_dataset, load_manifest

manifest = split_dataset(
    ".local/split-demo/paired_clean.h5",
    {"unit": "gather", "assignment": "random", "counts": [2, 1, 1], "seed": 42},
)
manifest.save(".local/split-demo/preview_split.json")
restored = load_manifest(".local/split-demo/preview_split.json")
print(restored.config["resolved_unit_members"])
```

`split_dataset(sources, config, *, samples=None)` 接受 HDF5 路径、`DatasetRef`、有序来源列表或筛选后的 `GatherSelection`，返回 `SplitManifest`。`save` 写新 JSON 文件，拒绝覆盖；`load_manifest` 重新检查来源修订和成员隔离。命令行训练自行生成清单，当前没有 `seismic-train --manifest` 参数来直接消费这份预览文件。

API 按 patch 划分时需要显式传入规划结果。下面使用刚才的 4 个 `[32,32]` 教学道集，恰好规划 16 个不相交的 `[16,16]` 窗口：

```python
from seismic.api import open_dataset, split_dataset
from seismic.processing import plan_patches

source = ".local/split-demo/paired_clean.h5"
samples = []
with open_dataset(source) as store:
    for key in store.keys:
        shape = store.describe(key)["shapes"]["input"]
        samples.extend(plan_patches(key, shape, {"size": [16, 16], "stride": [16, 16]}))

manifest = split_dataset(
    source,
    {"unit": "patch", "assignment": "random", "counts": [12, 2, 2], "seed": 42},
    samples=samples,
)
print({name: len(refs) for name, refs in manifest.members.items()})
```

输出为 `{'train': 12, 'validation': 2, 'test': 2}`。这段代码只规划并分配窗口，没有切出波形或执行测试。普通训练命令会代办窗口规划；API 的其他单位禁止传入 `samples`。

已有互相独立的训练、验证、测试文件时，底层 `split_sources({"train": ..., "validation": ..., "test": ...})` 可以直接建立清单而不再次切分；它仍检查跨集合重复来源位置。普通训练 CLI 尚未直接接收该清单，这是高级 API 能力，不能照搬为一个不存在的命令行选项。

## 9. 常见问题与排查

| 情况 | 原因和处理 |
| --- | --- |
| 找不到 `ffid`，或提示道头不恒定 | 检查导入保存的道头名、字节、dtype 和道集组织；不能取第一道的炮号冒充整集 |
| 按 70% 炮号分配后，训练道数不是 70% | 比例针对炮号组数量；每炮道数不等时，波形量自然不同 |
| `counts` 总和不匹配 | 总和应等于筛选后的单位数；确认数的是道集、炮号组还是窗口 |
| 比例得到空集合 | 三个集合都必须非空；调整比例、数量或增加单位 |
| 相同 `seed` 得到不同成员 | `seed` 固定随机顺序，仍依赖相同来源、顺序、筛选及窗口规划；以保存清单为准 |
| 多次导入同一原文件后提示跨集合重叠 | 更换 HDF5 名字不等于新数据；需选择真正不相交的成员 |
| 原清单加载提示来源修订变化 | 数据元信息已经改变，需要重建划分和对应实验；不要手改清单消除检查 |
| patch 清单不能用于独立测试 | 当前测试要求完整道集；局部窗口测试尚需明确评价协议，不能默默扩大测试范围 |
| 新数据只想预测或测试 | `seismic-predict` 不划分；`seismic-test --source` 也不划分，直接处理传入的合适完整道集 |

隔离检查能识别已记录的原始位置重叠，不能证明地质独立性。新增划分单位或算法时，参照[划分模块](../../src/seismic/data/split/README.md)：参数定义、单位生成、实际成员记录与验证需一起维护，不应按任务复制训练流程。


下一步：[3. 输入与目标构造](../samples.md)。返回[教程目录](../README.md)。
