# 7. 评价与结果输出

本步对恢复后的结果计算指标，并保存数值、图像与实验汇总。输入是[上一步](running.md)得到的预测、匹配参考及有效性，配置位于 `evaluation` 和 `outputs`。无标签输入仍可保存预测，但不生成依赖真值的分数。

运行目录内 artifacts.json 和 resolved_config.yaml 说明执行与配置，metrics.json 说明评价；运行成功、评价存在有效总体与模型效果良好是不同的判断。

## 对照配置：波形评价与图像

[SEG C3 插值 U-Net](../configs/interpolation/segc3_unet.yaml)使用下面的完整波形评价配置。模型预测干净信号；`clean` 保留为独立原幅值参考，`input` 用于报告处理前指标。

```yaml
evaluation:
  name: waveform_full
  params:
    reference_field: clean     # 与最终输出同物理含义的原幅值真值
    input_field: input         # 原幅值观测，用于 input 与改善量指标
    metrics: [mse, mae, snr, psnr]
    energy_bins: [[5, 20], [20, 40], [40, 70], [70, 100]]  # 能量排名百分位区间
    energy_smooth_sigma: 1.0   # 能量排序前的平滑尺度，单位样点
    frequency_bands: true      # 频带依据每集 clean，Hz 使用该集真实 dt
    frequency_threshold: 0.001 # 确定有效频率范围的相对功率阈值
    frequency_ratios: [0.2, 0.3, 0.3, 0.2]  # 有效频率范围的分段比例
    frequency_names: [low, mid, high, very_high]
    epsilon: 1.0e-8            # 分带公式的分母保护项
outputs:
  name: hdf5
  params:
    max_figures: 5             # 最多输出 5 张道集图
    comparison_layout: residual  # input、prediction、clean、prediction-clean
    training_monitor:
      sample_interval: 5      # 验证 patch 图的轮次间隔
      curve_interval: 5       # loss 及已有指标曲线的刷新间隔
      metric_interval: 10     # 额外推理训练/验证道集并计算原幅值指标
      seed: 42                # 监控抽样的独立随机种子
      max_gathers: null       # 不限制每个集合参与监控的道集数
```

所有波形指标在原幅值上计算；PSNR 使用当前道集有效 clean 的最大绝对值作峰值，不固定为 1，也不先把 clean 归一化。每个能量带输出 SNR 与 NE；频带另报告参考能量占比，实际 Hz 范围逐集记录。缺少采样信息时，启用频带评价会报错。

`waveform` 提供基础 MSE/MAE/SNR，已完成的 50 轮随机噪声实验沿用它；`waveform_full` 提供上面的完整评价。不能修改旧权重的绑定配置后把新分数归为原实验结果。各项公式、delta 含义、聚合及非有限处理见[波形评价明细](reference/results.md#evaluationwaveform_full)和[评价模块](../src/seismic/evaluation/README.md)。

`max_figures: 0` 只关闭道集图；`percentile` 控制显示色阶，不改数值和指标。`training_monitor` 省略时不执行额外监控，各 interval 为 0 可分别关闭；监控会增加计算量，但不会代替验证 loss 选择 best 权重。图像和 HDF5 分别保存。

## 完整验证道集和局部窗

需要每轮看更多位置时，使用独立的 `seismic-visualize`：默认每 10 轮选择 1 个固定验证道集、1 个随机验证道集和 4 个局部窗。它从已有权重复用训练绑定的推理与恢复，输出到单独 gallery 目录；初至也能展示概率和真值/预测到时。

展示参数在 [validation.yaml](../configs/visualization/validation.yaml)，路径和设备在 [visualize-runtime.yaml](../configs/runtime/visualize-runtime.yaml)。它不替换 `training_monitor`，也不改变保存权重频率或正式指标；完整命令、参数及输入输出见[验证图集](visualization.md)。

## 初至评价

Halfmile 实验使用到时评价，配置为：

```yaml
evaluation:
  name: first_break_picks
  params:
    metrics: [coverage, hit_rate, mae_conditional, rmse_conditional, mbe_conditional]
    tolerances: [1, 3, 5, 7, 9]  # 命中允许误差，单位采样点，不是毫秒
```

到时先由推理解释器从完整段概率中提取；本节的 `tolerances` 控制命中评价，概率 `threshold` 属于[推理配置](running.md#初至概率与到时)，二者不能互相替代。

## 参数明细

| 配置块 | 完整参数 |
| --- | --- |
| `evaluation: waveform` | [参考字段与基础指标](reference/results.md#evaluationwaveform) |
| `evaluation: waveform_full` | [原幅值指标、能量带、频带及稳定项](reference/results.md#evaluationwaveform_full) |
| `evaluation: first_break_picks` | [检出率、命中率、条件误差与容差](reference/results.md#evaluationfirst_break_picks) |
| `evaluation: none` | [关闭评价的能力边界](reference/results.md#evaluationnone) |
| `outputs: hdf5` | [布局、图像数量、色阶与训练监控](reference/results.md#outputshdf5) |
| `seismic-collect` / 批量清单 | [结果收集与批量参数](reference/batch.md) |

类型、默认值和约束来自代码生成的明细，示例注释仅解释本实验选择。

## 执行命令及输入输出

`seismic-test` / `seismic-predict` 按 checkpoint 绑定配置完成评价与保存，无需再运行独立评分脚本。具体测试命令见[推理与恢复](running.md#执行命令及输入输出)。下面的波形读取和汇总采用随机噪声 50 轮实验的目录；初至读取采用 Halfmile 实验目录，须先完成对应运行。

## 产物位置

| 操作 | 文件 | 用途 |
| --- | --- | --- |
| train | best.pt、epoch_NNNN.pt | 验证最优/各epoch状态；续训保留epoch文件 |
| train | history.json、split_manifest.json | 网络域训练/验证loss；实际划分成员 |
| test/predict | predictions.h5 | 原位置、数值结果、覆盖/有效性、概率或到时 |
| test/predict | metrics.json、可用时CSV、PNG | 指标及数量；图只用于查看 |
| test | test_request.json、test_observations.json | 实际test成员/准备模式与原幅值观测/mask身份 |
| collect | results.csv、results.md、results.json | 逐实验投影，完整证据在JSON |

文件名以实际artifacts中的路径为准。HDF5保存数值，PNG的percentile只改展示范围，不影响数据或分数。

## 波形读取

```python
import numpy as np
from seismic.outputs import read_predictions
for result in read_predictions('results/segc3-unet-50/test/predictions.h5'):
    valid = result.coverage & result.prediction_valid
    print(result.source_key, result.source_indices)
    print(result.prediction.shape, result.prediction.dtype, result.domain)
    print('valid elements:', np.count_nonzero(valid))
    print(result.prediction[valid][:5])
```

普通波形结果是[trace,time]，默认float64累加恢复，domain=original_amplitude；不是网络batch的[B,C,trace,time]。未覆盖值可为NaN，不能当有效0。source_key/原始道索引可把结果关联回原文件；不要按输出文件行号猜原始炮号。

## 初至读取

```python
from seismic.outputs import read_predictions
for result in read_predictions('results/halfmile-res-unet/test/predictions.h5'):
    probability = result.prediction  # float32 [trace, time]
    pick = result.additional['pick_sample']  # float64 [trace], zero-based
    print(result.source_indices[pick.prediction_valid], pick.values[pick.prediction_valid])
    if 'pick_time_seconds' in result.additional:
        seconds = result.additional['pick_time_seconds']
        print(seconds.values[seconds.prediction_valid])
```

概率domain=probability；pick_sample是零基采样点。秒值需要已知dt与t0，t=t0+sample×dt；混合来源缺时间信息时秒字段可能存在但无效。未过阈值是漏检（有coverage、valid=false），与根本未覆盖不同。

## 指标怎么理解

MSE/MAE越小通常越接近参考，SNR看定义及有效数量；跨数据、幅值域、归一化或聚合规则不一定可比。普通波形最终评价参考可以独立clean，不要求等于训练target=noise。聚合/非有限处理按[评价合同](../src/seismic/evaluation/README.md)，不要自己把每个patch分数简单平均冒充完整道集指标。

初至coverage/hit_rate分母包括所有有到时真值道，漏检算失败；条件MAE/RMSE/MBE只看成功检出道，检出少可能使误差看起来很小，必须一起查看有效真值/检出/漏检/无到时/无效标签数量。MBE有符号，不能当绝对误差。tolerances单位为采样点。

无标签是not_applicable，不是0分；有标签但无有效评价总体是unavailable。训练loss在网络域，其分项归约可不同；不要与原幅值test MSE混列后排名。历史初至patch/batch和旧归一化域指标保持原协议，与新指标分开。

## 汇总与可比性

```bash
seismic-collect results/segc3-unet-50/train results/segc3-unet-50/test --output-dir results/segc3-unet-50/report
```

如果训练数据已搬移，使用 `from seismic.api import load_manifest` 后执行 `load_manifest("train/split_manifest.json", sources=["new/data.h5"]).save("moved.json")`。测试时传 `--manifest moved.json`。多文件清单须提供所有原文件，原路径可以失效。重新导入数据会改变身份。

输出已有则换新目录。CSV每实验一行，列很多时用JSON/Markdown看上下文；缺失值空白不表示0。JSON中rows含metrics/counts/training、evaluation_status、comparison_status、comparison_group和evidence。非有限值以null加原分类保存。

comparison_group相同表示已保存的测试成员/观测/参考/评价身份满足当前保守比较规则，不证明统计显著性。unknown表示证据不足；普通predict缺test观测回执也可能有分数但可比性unknown。collect 对已保存评价配置的内置指标按逐道集明细复核汇总，读取预测文件的运行信息，无需加载波形、重新推理或跨种子平均。

历史结果与对应比较方法见[按任务选择旧权重推理](../configs/reproduction/README.md)。未冻结全量预测的历史实验只能核对已记录指标，不能据此宣称逐点波形一致。


## 对应函数接口

`seismic.outputs.read_predictions(path)` 按需读取保存的结果；`seismic.api.evaluate_test` 编排测试、恢复与评价，`collect_results(sources, *, output_dir)` 汇总已有结果。评价组件接收预测、原幅值参考和有效性并返回指标/数量，详细合同及扩展步骤见[评价模块](../src/seismic/evaluation/README.md)与[输出模块](../src/seismic/outputs/README.md)。

至此完成数据到结果的七个步骤。批量执行多个实验可阅读[批量运行](experiments.md)，其余补充资料见[教程目录](README.md)。

### 定位复测差异

先看 artifacts.json 的 execution。训练时用 parent 和 validation_epochs 区分续训与直训、确认实际验证轮次。测试时将 input_fields 与配置的 model_input、data.roles、data_pipeline 对照。test_observations.json 中的 source_fields 和各输入摘要能定位观测差异。将 covered_points 除以 shape 两维乘积可得空间覆盖率，指标还要考虑标签有效性。初至拾取若在阈值附近变化，核对设备、库版本和 TF32 设置。旧回执缺项表示没有记录。

Pix2Pix、DDPM 和面波双变量 DDPM 的结果可使用同一个 `seismic-collect` 命令。Pix2Pix 的生成器和判别器损失见 JSON 的训练明细，CSV 的单一训练损失列留空。DDPM 的验证损失列采用重建损失。历史 T02_comp 的 restored 是归一化 denoised 的别名，收集时不重复列出。
