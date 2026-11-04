# 3. 输入与目标构造

这一步明确网络看什么、学习预测什么。已有配对数据只需映射字段；只有完整参考时，通过处理步骤生成含噪或缺道输入，再构造监督目标。

输入是导入后的二维 `[trace, time]` 字段，输出是同位置的 `input`、`target` 及需要时的 `observed`。构造发生在训练/测试命令内部，通常不额外保存整份退化数组。前一步见[数据筛选与划分](reference/splitting.md)。

## 对应配置与数据选择

| 手中材料 | `data.roles` 和构造方式 | 训练目标 | 最终输出 |
| --- | --- | --- | --- |
| 已有观测与干净配对 | 映射 `input`、`target`，不再合成 | 干净信号 | 恢复后的信号 |
| 已有观测、噪声与独立干净参考 | 映射 `input`、`target`、`clean` | 噪声 | 原观测减恢复噪声 |
| 只有干净信号 | 映射 `clean`，用 `add_noise` 和 `target` | 可选干净信号或噪声 | 恢复后的信号 |
| 只有完整信号，用于插值 | 映射 `clean`，用 `trace_mask` 和 `target` | 完整信号 | 重建波形 |
| 初至波形与阶跃标签 | 映射 `input`、`target`，声明标签含义 | 二值阶跃标签 | 概率及提取的到时 |

`data.roles` 左边是运行角色，右边是 HDF5 中已保存的字段名。例如 `target: noise` 表示用 HDF5 的 `noise` 字段作监督，不会把数据数值变成噪声。`task.target_meaning` 声明监督含义，`task.output_meaning` 声明最终恢复结果含义；二者可以不同，但必须与实际字段和恢复方式一致。

已有干净配对的映射片段如下，放在 `data` 内，与 `split` 并列：

```yaml
source_alias: prepared           # runtime 中的数据来源别名
roles:
  input: input                  # 已有观测
  target: target                # 已有干净标签
```

## 随机噪声：从干净信号生成观测

以下步骤来自 [SEG C3 U-Net 50 轮配置](../configs/random_noise/segc3_unet_clean_gather.yaml)，放在 `data_pipeline` 开头。本实验采用固定高斯噪声、5 dB 的构造参数，直接预测干净信号。

```yaml
- id: noise
  name: add_noise
  stages: [train, validation, test]  # 新数据 predict 不再加噪
  params:
    source: clean                    # 已映射的干净参考
    output: input                    # 生成的观测字段
    kind: gaussian                   # 高斯噪声；另支持 poisson
    snr_db: 5                        # 噪声构造的方差信噪比，单位 dB
    seed: 42                         # 与来源身份共同决定随机序列
    refresh: fixed                   # 训练各轮使用同一观测
- id: target
  name: target
  stages: [train, validation, test]
  params:
    source: clean
    output: target
    kind: copy                       # 干净参考复制为监督目标
```

`snr_db` 越低通常噪声越强；这里的构造公式与最终评价的能量 SNR 定义不同，不保证测出的输入 SNR 恰好等于 5。`refresh: per_epoch` 可以刷新训练轮次的随机噪声，验证和测试仍固定。划分 seed、退化 seed、训练初始化 seed 分属不同配置块。

目标也可以选噪声，但需连同构造位置、任务含义、恢复方式一起调整：

| 目标构造 | `target` 的内容 | 推理 `kind` | 最终恢复 |
| --- | --- | --- | --- |
| 原幅值下 `copy(clean)`，随后与 input 一起归一化 | 干净信号 | `signal` | 直接恢复信号 |
| 原幅值下 `residual: input-clean`，随后一起归一化 | 直接变换的噪声 | `direct_noise` | 恢复噪声后从原 input 相减 |
| input 与 clean 使用同一归一化状态后再相减 | 归一化域残差 | `residual` | 残差只逆缩放，再从原 input 相减 |

后两种需要 `subtract_from_input: true`，并使用独立原幅值 `clean` 评价。不能只修改网络输出名称或 `task.target_meaning`；带平移的归一化尤其需要区分直接噪声与残差。完整解释见[推理与恢复](running.md)。

## 插值：三种整道缺失

[SEG C3 插值配置](../configs/interpolation/segc3_unet.yaml)在完整道集上隔道保留输入，完整标签保持。以下两步放在增益、归一化和 `patchify` 之前：

```yaml
- id: mask
  name: trace_mask
  stages: [train, validation, test]
  params:
    source: clean
    output: input
    observed_mask: observed     # 输出同形 bool；True 表示已观测
    mode: uniform              # 等间距保留道
    refresh: fixed
    uniform_stride: 2          # 每隔 2 道保留 1 道
- id: target
  name: target
  stages: [train, validation, test]
  params:
    source: clean
    output: target
    kind: copy                 # 缺失输入位置仍有完整监督
```

缺道置零，数组形状保持。`observed` 表示是否观测，不能用 `input == 0` 推断；真实波形也可能为零。

| `mode` | 怎样设置缺失 | 位置参数 | 选择说明 |
| --- | --- | --- | --- |
| `random` | `missing_ratio` 或 `missing_traces` 二选一 | 必须有 `seed` | 随机缺失若干整道 |
| `uniform` | `uniform_stride` | 可选 `offset`，省略为 0 | 等间距保留；不填写比例、缺失数或 seed |
| `continuous` | `missing_ratio` 或 `missing_traces` 二选一 | 固定 `start`，或省略 start 并填 seed | 缺失一段连续道 |

例如随机缺失约一半时，将上面 `mask.params` 替换为：

```yaml
source: clean
output: input
observed_mask: observed
mode: random
missing_ratio: 0.5             # 按道集宽度取整，要求仍有保留道
seed: 42
refresh: fixed
```

因此，更换缺失类型时应一起替换该类型的专用参数。`uniform_stride` 并不等同于所有类型都接受的“缺失比例”；奇数道集隔道保留的实际比例也不恰好是 50%。其他模型、优化器等配置可保持原实验选择，但改变观测条件须使用新的训练结果目录。

## 初至标签和四种有效性

初至 `target` 是已有的二值阶跃标签，不是待归一化波形。`first_break_label_validity` 在切 patch 前识别完整道全零的标签并排除其损失监督；同一有初至道中，初至之前的全零 patch 仍参与损失。该步骤只用于训练和验证，具体例子见[Halfmile ResUNet](examples/halfmile_first_break.md)。

结构补齐、输入观测、标签有效性、预测覆盖是不同概念，见[四种 mask](data.md#四种mask不要混用)。插值缺失输入处的完整标签仍应监督；无标签的新数据仅预测，不自动构造真值。

## 参数明细

下面链接逐项列出类型、必填、默认值、约束和中文解释，参数定义与代码同步。

| 配置块 | 参数明细 |
| --- | --- |
| `task`、`data.roles` | [实验字段](reference/configuration.md#experiment) |
| 步骤的 `id/name/params/stages` | [处理步骤外壳](reference/processing.md#step) |
| `add_noise` | [来源、分布、强度、seed 与 refresh](reference/processing.md#processingadd_noise) |
| `target` | [copy/residual 及输入字段](reference/processing.md#processingtarget) |
| `trace_mask` | [模式、比例、数量、起点、步长和随机性](reference/processing.md#processingtrace_mask) |
| 初至损失有效性 | [first_break_label_validity](reference/processing.md#processingfirst_break_label_validity) |

## 执行命令及输入输出

构造步骤随训练或合成测试执行，无需额外的“预处理程序”。填写好对应 runtime 后，在仓库根目录运行，例如：

```bash
seismic-train configs/random_noise/segc3_unet_clean_gather.yaml --runtime configs/runtime/segc3-train.local.yaml
```

该命令会执行完整 50 轮训练，资源和数据准备见[对应实验](examples/segc3_random_noise.md)。插值则使用其正式实验及 runtime，不能把上面的随机缺道片段混入随机噪声实验后仍当作原结果。

**输入：** HDF5 中已声明的参考或配对字段、角色映射及构造配置。**内存产物：** 同形的观测、监督及可选 mask。**保存产物：** 训练保存完整配置、实际成员和权重；合成 test 另存 `test_observations.json` 记录观测身份，默认不另存整份合成噪声数据集。

## 对应函数接口

公共入口为 `seismic.api.train`、`seismic.api.evaluate_test`；内部 `Pipeline.prepare_gather` 按配置执行道集构造，`prepare_sample` 处理窗口。函数参数、字段合同、失败行为和新增构造组件步骤见[处理模块](../src/seismic/processing/README.md)。修改 YAML 通常不需要直接调用这些底层函数。

下一步：[4. 预处理与样本组织](preprocessing.md)。返回[教程目录](README.md)。
