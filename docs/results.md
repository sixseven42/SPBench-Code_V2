# 如何读结果与指标

先看运行是否成功，再看评价是否有有效总体，最后看模型效果。三者不同。运行目录内artifacts.json和resolved_config.yaml说明执行与配置，metrics.json说明评价，历史comparison.json才说明是否通过冻结基准对照。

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
for result in read_predictions('.local/tutorial/test/predictions.h5'):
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
for result in read_predictions('.local/tutorial/first_break/test/predictions.h5'):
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
seismic-collect .local/tutorial/train .local/tutorial/test .local/tutorial/predict --output-dir .local/tutorial-report
```

输出已有则换新目录。CSV每实验一行，列很多时用JSON/Markdown看上下文；缺失值空白不表示0。JSON中rows含metrics/counts/training、evaluation_status、comparison_status、comparison_group和evidence。非有限值以null加原分类保存。

comparison_group相同表示已保存的测试成员/观测/参考/评价身份满足当前保守比较规则，不证明统计显著性。unknown表示证据不足；普通predict缺test观测回执也可能有分数但可比性unknown。collect不重推理、不重算指标、不做跨seed均值或排名。

历史结果与对应比较方法见[按任务选择旧权重推理](../configs/reproduction/README.md)。未冻结全量预测的历史实验只能核对已记录指标，不能据此宣称逐点波形一致。
