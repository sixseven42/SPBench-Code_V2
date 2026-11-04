# 归一化：normalize

归一化让不同幅值的数据更适合网络训练。`normalize` 从输入计算尺度，再将同一变换用于输入和波形目标；推理时利用保存或重新计算的输入尺度恢复原幅值。

## 常用配置

把下面这一步放在 `data_pipeline` 中、`patchify` 之前，即可按完整道集归一化：

```yaml
- id: scale
  name: normalize
  params:
    method: max_abs
    scope: gather
    state_source: input
    apply_to: [input, target]
```

例如输入为 `[-2, 1, 4]`、对应目标为 `[-1, 1, 2]`，尺度为输入的最大绝对值 4。变换后输入为 `[-0.5, 0.25, 1]`，目标为 `[-0.25, 0.25, 0.5]`。网络输出乘回 4 就恢复原幅值。目标不独立归一化，否则输入与目标会失去共同的幅值关系。

完整可运行例子见 [U-Net 随机噪声压制](../examples/random_noise.md)，真实数据配置见 [SEG C3 U-Net](../../configs/random_noise/segc3_unet.yaml)。

## 如何选择公式和范围

`method` 决定公式，`scope` 决定用哪些输入计算统计量，两者分开选择。记最大绝对值为 `m`、最小/最大值为 `a/b`、均值为 `μ`、总体标准差为 `σ`，`ε` 为 `epsilon`：

| method | 变换 | 适用时需了解的影响 |
| --- | --- | --- |
| `max_abs` | `x / max(m, ε)` | 保留零点和正负号，同一统计范围内的相对幅值不变 |
| `minmax` | `(x - a) / max(b - a, ε)` | 拟合数据通常映到 [0, 1]，零幅值的位置会改变 |
| `mean_std` | `(x - μ) / max(σ, ε)` | 去均值并按标准差缩放，输出不限于固定区间 |
| `pan2020_symmetric` | `(x / max(m, ε) + 1) / 2` | 零幅值映到 0.5，保留旧方法的对称映射 |

这里的区间描述针对拟合统计的输入。共享尺度的目标、使用全局状态的新数据，以及网络预测，都可能超出该区间；组件不会自动裁剪它们。

| scope | 统计来源 | 放置与推理行为 |
| --- | --- | --- |
| `gather` | 当前输入的完整道集 | 放在切 patch 前；新道集计算自己的尺度 |
| `global` | 训练集合经过前置步骤后的输入 | 训练时拟合一次并随权重保存；验证、测试、新数据预测使用这套固定状态 |
| `trace` | 当前输入的每一道 | 放在补齐前，需要完整真实道；每道独立缩放会改变道间相对幅值 |
| `patch` | 当前输入的每个 patch | 放在 `patchify` 后；目前仅支持 `max_abs`，先逆处理每个 patch 再拼接 |

流水线顺序会影响统计。例如“加噪 → 归一化”使用含噪输入的尺度；“切 patch → global”统计训练窗口中出现的有效样点，重叠样点按出现次数计入。`global` 不会用验证或测试数据拟合。

## 参数

以下参数说明由唯一代码定义和中文解释生成，示例值与默认值分别标明。维护方法见[文档生成](../development/README.md#维护参数手册)。

<!-- BEGIN GENERATED NORMALIZATION PARAMETERS -->

### `method`

字符串；必填，无默认值。

可选值：`max_abs`、`minmax`、`mean_std`、`pan2020_symmetric`。

归一化公式，与scope统计范围独立。max_abs除最大绝对值；mean_std减均值除标准差；minmax=(x-min)/max(max-min,epsilon)，拟合总体通常映到[0,1]，共享input尺度的标签或新数据可能超出该区间。 pan2020_symmetric=(x/max(max(abs(x)),epsilon)+1)/2，零幅值映到0.5。

### `scope`

字符串；必填，无默认值。

可选值：`global`、`gather`、`trace`、`patch`。

拟合统计的总体：global只使用训练成员并在推理冻结复用；gather/trace/patch使用当前输入局部统计。patch目前只支持max_abs，不能假设所有方法×范围都可组合。

### `epsilon`

数值；可选，默认 `1e-06`。

必须大于 0。

正的分母保护下限，与统计状态保存。它防止零尺度除法，但不是噪声强度；应与输入数值尺度相容，不宜任意放大。

### `state_source`

字符串；必填，无默认值。

至少 1 个字符。

用于拟合统计的输入字段，通常input；标签不能参与当前输入尺度拟合。target通过apply_to共享相同状态，而非另拟合一套。

### `observed_mask`

字符串；可选，无默认值；省略行为见下文。

字段名须匹配 `^[A-Za-z_][A-Za-z0-9_]*$`。

同形观测mask字段：bool或0/1，1表示已观测。只用观测位置拟合统计，须同时指定missing_fill；不会把缺道标签自动判为无效。

### `missing_fill`

数值；可选，无默认值；省略行为见下文。

未观测input在归一化域中的显式填充值，必须有限；仅与observed_mask成对使用。通常示例取0，但并非自动填默认，不会覆盖target或预测。

### `apply_to`

数组；必填，无默认值。

每项为字符串字段名；至少 1 项；各项不能重复。

共享同一统计状态的字段列表，例如[input,target]。目标应共享输入尺度；观测mask不列入这里，外部预测允许缺监督字段。
<!-- END GENERATED NORMALIZATION PARAMETERS -->

`method`、`scope` 和字段名没有物理单位；`epsilon` 与当前步骤输入的幅值尺度相容。`missing_fill` 使用归一化后的数值域。

## 缺道输入怎么处理

已有独立的 `observed` 字段时，可以只用观测位置估计尺度：

```yaml
- id: scale
  name: normalize
  params:
    method: max_abs
    scope: gather
    state_source: input
    observed_mask: observed
    missing_fill: 0
    apply_to: [input, target]
```

`observed` 与波形同形，bool 或数值 0/1，1 表示观测到。归一化后，缺失输入位置被填为这里明确指定的 0；干净目标和预测不会被填掉。这个 mask 也不会自动决定哪些标签参与损失。

当前 mask 统计支持 `global/gather/patch`。不支持 `trace`，因为全缺失道没有可用尺度。局部统计若没有任何有效观测会报错；应调整窗口或数据，或使用已合法拟合的全局状态。

## 推理和逆处理

组件处理二维实数数组 `[trace, time]`。教学输入为 float32；底层接口也接受实数整数或浮点数组。结构有效性必须是同形 bool，补齐不参与统计，掩码不会隐式广播。无标签预测允许缺少 `apply_to` 中的监督字段，输入及其依赖仍须存在。

CLI 会自动管理归一化状态。`global` 状态绑定训练总体；`gather/trace/patch` 状态由当前输入计算。测试或预测不需要手工填写最大值、均值或摘要值。改变已训练权重绑定的归一化方式，需要另建匹配的实验。

逆变换取决于输出含义：直接预测信号或直接变换后的噪声（`signal` / `direct_noise`）恢复尺度和偏置；在归一化域相减构造的残差（`residual`）只恢复尺度。这在 `mean_std` 等带平移的公式中特别重要，不能只改目标名称而保留错误的恢复方式。

对 `patch` 归一化，每个窗口使用自己的状态先恢复原幅值，然后拼接；对本页的 `gather` 示例，各窗口共享道集状态。截断是独立的不可逆处理，归一化的逆变换不能找回被截掉的幅值。

## 常见问题

- **目标超出 [−1, 1] 是否错误？** 不一定。目标共享输入尺度，本身可能有更大幅值，不会因此自动裁剪。
- **常数或全零输入能否处理？** 有有效观测时可以，`epsilon` 防止除零；没有观测值与“观测值全是零”不同。
- **为什么缺少状态或字段会失败？** 逆处理需要匹配的状态，统计需要有效输入。检查权重绑定配置及输入字段；不要用标签代替缺失输入来计算尺度。

需要从 Python 扩展这个组件时，查看[所属模块](../../src/seismic/processing/README.md)中的 `Normalizer` 接口、状态格式与验证命令。
