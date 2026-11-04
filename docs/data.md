# 1. 数据读取与组织

目标是把已经明确含义的原始数组或SEG-Y导入统一HDF5；这一步不训练、不归一化、不切patch、不划分训练集。[导入完整参数](reference/data.md)解释每个源字段和组织参数。

## 对应配置与材料选择

| 材料 | 保存/映射的内容 | 后续做法 |
| --- | --- | --- |
| 已有含噪与干净配对 | input=观测，target=clean | existing测试；模型直接预测信号 |
| 已有观测、噪声、独立干净参考 | input、target=noise、clean | 训练预测噪声，逆处理后相减，评价参考clean |
| 只有完整/干净数据 | reference或clean | 流水线生成缺道或噪声；synthetic测试 |
| 新的无标签观测 | input；模型需要时还有observed | predict全来源，不划分、不训练、不伪造标签 |
| 初至数据 | input和明确0→1阶跃target | 标签不幅值归一化；缺失有效性另行声明 |

数组只接受[trace,time]或[gather,trace,time]；不会根据长短自动猜轴。二维是一整个道集，三维第一轴是道集。NPY按需mmap，NPZ选定成员需解压。导入保留数值dtype，训练batch转换float32[B,C,trace,time]。结构/标签有效性为bool；CFunet的observed网络输入虽为float32也只能是0/1。

## 导入配置中的参数分工

| 配置块 | 负责什么 | 完整参数明细 |
| --- | --- | --- |
| `sources` | 原文件路径、格式、数组 key、字段含义、已有配对及有效性 | [来源字段](reference/data.md#import) |
| `primary_source` | 哪个来源决定道头和组织 | [导入公共字段](reference/data.md#import) |
| `organization` | 数组道集、固定道数、道头分组或接收线段 | [array](reference/data.md#organizationarray)、[fixed_traces](reference/data.md#organizationfixed_traces)、[header_groups](reference/data.md#organizationheader_groups)、[receiver_lines](reference/data.md#organizationreceiver_lines) |
| `headers`、`trace_order`、`geometry` | 读取并保存道头、集内排序及可选几何信息 | [道头字节、整数类型与几何](reference/data.md#import) |
| `metadata`、`endian`、`output` | 显式采样信息、SEG-Y 字节序与新 HDF5 路径 | [导入公共字段](reference/data.md#import) |

明细由代码定义生成，逐项列出类型、必填、默认值和约束。`metadata.dt_seconds` 单位为秒，应采用真实采样间隔；它不是归一化参数，也不会执行重采样。导入 YAML 与训练实验 YAML 分开，文件位置和相对路径规则见[配置说明](configuration.md)。

## 已有NPZ配对的最小例子

假设`pairs.npz`有相同形状的noisy、clean数组，将下面存为与它同目录的import.yaml：

```yaml
sources:
  input: {path: pairs.npz, format: npz, key: noisy, meaning: observed}
  target: {path: pairs.npz, format: npz, key: clean, meaning: clean, related_to: input}
primary_source: input
organization: {name: array, params: {}}
metadata: {dt_seconds: 0.002, t0_seconds: 0.0}
output: paired.h5
```

```bash
seismic-import /path/to/import.yaml
```

路径和采样信息必须换成你的实际值；0.002秒只是例子。成功得到ImportResult和新HDF5；文件已存在会拒绝。配对必须原始位置对齐，不能只因形状相等就认为科学配对正确。多个源的已知时间网格也要一致；跨数组/SEG-Y家族直接配对当前拒绝。

首次教程已经生成7份[可查看的导入配置](../examples/tutorial/README.md)，涵盖上述字段情况。原文件仍保留；HDF5负责统一组织、身份、字段语义、采样与访问，不要求你以摘要命名原始文件。

## SEG-Y与炮集

组织可用fixed_traces（每固定N道一集）、header_groups（按明确道头组合分组）、receiver_lines（初至炮内接收线段）。例如旧SEGC3使用每201道一集，并保留FFID道头；训练1—7炮、验证8炮、测试9炮由后续split规则指定，**不是把前7个201道集当作7炮**。具体成员以所选[SEG C3实验](examples/segc3_random_noise.md)的配置与已核对炮号映射为准。

fixed_traces会丢弃不足N道的尾部并计数，须先确认适用。header_groups可以合并非连续同键道，trace_order决定集内稳定排序。道头byte是240字节道头中的1基位置，dtype需与你的文件一致；不要凭文件名猜格式。

Halfmile首批receiver_lines按整炮分组后，以相邻接收点原始X/Y距离大于max(1000, 5×非零相邻距离中位数)切段。它不是普适坐标单位转换；新数据先确认同一规则适用。[初至配置](../configs/first_break/README.md)和[导入owner](../src/seismic/data/importers/README.md)说明具体道头/排序/限制。

SEG-Y常规rev0/1与指定样本格式有解码支持；变长记录、未知布局会明确报错。geometry显式启用才读标准X/Y和scalar；不自动投影成米。import摘要会记录丢弃道数、时间冲突、原始索引及来源。

## 四种mask不要混用

| 名称 | 1/true的含义 | 作用 |
| --- | --- | --- |
| structural | 原始数据区域 | 排除patch补齐 |
| observed | 实际观测 | 输入缺道及观测统计；0为缺失，不能用幅值0猜 |
| label_validity | 这一点有有效真值 | 控制监督与评价；真实全零标签不自动无效 |
| coverage / prediction_valid | 被输出覆盖 / 实际有效预测 | 区分未覆盖、初至漏检与有效结果 |

标签缺失mask通过导入源validity_of显式关联目标字段，数值只能0/1。离散初至标签不参加幅值normalize；部分缺失或非完整二值阶跃不进入到时评价并单列数量。AFM/SSIM/Fourier等完整patch损失拒绝缺标签或结构补齐，不能把缺失填0后称为完整真值。

## 划分与随机数据是否保存

如何选择按道集、炮号组或 patch 划分，以及按比例、数量或指定成员分配，见[数据划分手册](reference/splitting.md)。道头字节在导入配置中声明，划分配置只引用已保存的字段名。

划分manifest保存实际成员；split负责分配，patchify负责切片。global归一化只拟合训练范围，推理复用冻结状态；按patch划分时也只能使用训练窗口。

add_noise/trace_mask保存可复现身份和seed，训练可选fixed/per_epoch，validation/test固定，predict不再生成退化。默认不额外存整份生成含噪数组；test_observations.json记录观测/mask摘要。若希望人工永久保存一份观测，应自行准备已有配对数据并走existing，不把“有摘要”理解为“已有可直接打开的含噪NPY”。

读回检查：

```python
from seismic.api import open_dataset
with open_dataset('.local/tutorial/paired_clean.h5') as store:
    record = store.read(store.keys[0])
    print(record.fields.keys(), record.fields['input'].shape)
    print(record.specs, record.sampling, record.source_indices)
```

成功导入不保证字段含义正确。正式训练前查看一道集、幅值、采样间隔、配对位置、split成员和标签/mask极性，再进入[六任务](tasks.md)。

## 补充或纠正元信息

已导入数据的采样、道头、几何或标签有效性可通过`api.update_metadata(source, patch, expected_revision=...)`或`seismic-metadata SOURCE PATCH --expected-revision N`更新，不能借此改波形或字段语义。source是现有HDF5，PATCH是恰含非空gathers映射的YAML，键为真实gather_id；N必须等于当前正整数修订号，成功后revision加1。

此操作需要新副本空间，会使旧manifest/缓存引用的修订失效，因此应在建立实验划分前明确完成。具体每类字段、dtype/形状、最小例子和失败原文件不变合同见[存储接口与参数](../src/seismic/data/storage/README.md)；普通读数据不需要执行元信息修改。


## 对应函数与本步产物

`seismic.api.import_data(config)` 接受导入 YAML 路径或字典，返回含新数据引用的 `ImportResult`；`open_dataset(sources)` 打开已有数据并按需读取。输出 HDF5 保存波形、字段含义、道集顺序、采样及声明的道头，原文件保持。已有输出路径、错误格式或不相容配对会报错。

API 完整参数、逐类扩展和验证命令见[导入模块](../src/seismic/data/importers/README.md)与[存储模块](../src/seismic/data/storage/README.md)。

下一步：[2. 数据筛选与划分](reference/splitting.md)。返回[教程目录](README.md)。
