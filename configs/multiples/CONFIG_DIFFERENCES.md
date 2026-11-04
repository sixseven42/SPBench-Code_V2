# 多次波压制正式配置与旧实验差异

本批是功能兼容配置；表中“待审”尚未表示用户接受。未运行完整预算训练，也不承诺重训得到旧指标。旧权重通过专用replay使用；新训练配置本身不会自动转换旧容器。

## 实验与预算

| 正式文件 | 旧权重epoch（零基） | 总轮数 / batch | loss | optimizer | scheduler | 推理batch |
| --- | --- | --- | --- | --- | --- | --- |
| [total_nodw_unet.yaml](total_nodw_unet.yaml) | 177 | 200 / 48 | MSE | AdamW lr=1e-4 / wd=1e-5 | cosine min_lr=1e-6 / t_max=200 | 32 |
| [total_nodw_dncnn.yaml](total_nodw_dncnn.yaml) | 152 | 200 / 20 | MSE | AdamW lr=1e-4 / wd=1e-6 | cosine min_lr=1e-6 / t_max=200 | 32 |
| [total_nodw_res_unet.yaml](total_nodw_res_unet.yaml) | 192 | 200 / 40 | MSE | AdamW lr=1e-4 / wd=1e-5 | cosine min_lr=1e-6 / t_max=200 | 32 |
| [total_nodw_atten_unet.yaml](total_nodw_atten_unet.yaml) | 192 | 200 / 48 | MSE | AdamW lr=1e-4 / wd=1e-5 | cosine min_lr=1e-6 / t_max=200 | 32 |
| [total_nodw_dnndat.yaml](total_nodw_dnndat.yaml) | 25 | 200 / 28 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 32 |
| [total_nodw_sagan.yaml](total_nodw_sagan.yaml) | 16 | 200 / 40 | `mse` {} | `adam` {"lr":0.001,"betas":[0.9,0.999]} | `cosine` {"min_lr":1e-06,"t_max":200} | 32 |

## 数据到评价的变化

旧流程：total_nodw.sgy与multiples.sgy配对 → 638炮按510/64/64划分 → 全来源global归一化 → 256×512、50%重叠patch → noise监督 → 旧归一化域相减 → 旧clean评价。

新流程：相同配对和划分 → 仅510训练炮拟合input global状态 → 同尺寸patch和原网络训练 → noise完整逆变换 → 原input相减 → 原幅值clean评价。每炮638×1976，真实dt=.004、t0=.1秒；标签是多次波噪声，SAGAN这里只使用监督生成器。

| 项目 | 旧行为 | 本批配置 | 影响／审阅状态 |
| --- | --- | --- | --- |
| global拟合 | 全638炮输入 | 仅510训练炮输入 | 拟合规则不同，具体尺度见下表；测试和外部预测复用checkpoint内状态 |
| 四基础及DNNDAT归一化 | max_abs | max_abs | 本批train/full max_abs精确相同 |
| SAGAN归一化/恢复 | mean_std；legacy-v1先归一化域相减，均值抵消，再乘std | mean_std；noise乘std并加mean，再从原input相减 | 同统计量和同预测下数学等价；此前“差一个均值”说法错误，下面明确更正 |
| 网络 | 四基础见下方参数表；DNNDAT固定结构/dropout=.5/nearest/tanh；SAGAN base64/norm=none/identity | 全部相同 | 不使用smoke的小SAGAN宽度 |
| 推理batch | 内嵌配置缺字段；已验固定协议32 | 32 | 来源为历史推理协议，不等于各自训练batch |
| 验证/保存/图 | 每1/20/5轮，曲线5轮 | 验证改为10轮及末轮；保存20轮、图/曲线5轮，整集指标10轮 | 监控代价增加，旧patch日志与新整集指标不能混比 |

旧六网络推理仍走明确legacy-v1协议；不能直接把旧容器塞给正式训练配置，就宣称与旧clean完全相同。

### 统计实测与恢复说明更正

| 状态 | 旧全638炮float32 | 新510训练炮float64 |
| --- | --- | --- |
| max_abs | 0.16961337625980377 | 0.16961337625980377 |
| mean | −2.3481450117657232e-9 | 5.076691294642778e-10 |
| std | 0.0065210903994739056 | 0.006427355741612578 |

前五网络本批尺度相同；SAGAN新std小约**1.4374%**，归一化数值及后续训练可以改变，不能据此估计模型误差也不直接覆盖旧权重状态。全源float64 std=0.006521090530964088，说明统计精度与拟合总体是两个独立差异。普通epsilon=1e-6、旧1e-8，本批尺度都远高于下限，没有触发；其他数据仍可能不同。

**更正此前说明**：设原input为x、输入均值μ、标准差s、网络归一化noise预测p，旧恢复`((x−μ)/s−p)×s`，新恢复`x−(p×s+μ)`，两者数学相同，**不会必然相差一个均值**。已用真实Normalizer与旧恢复函数、正负非零均值和可精确表示数值做回归验证；未改恢复算法。旧float32先融合与新逐patch逆处理/float64融合的舍入顺序仍不同，不宣称逐位等价。

旧评价在归一化clean域：scalar沿全部测试道pooled，分带保留gather轴，旧频带2 ms；SAGAN参考峰值取abs(clean)的.999分位数，其余固定峰值1。新正式原幅值/逐炮等权/clean峰值/真实4 ms及SafeSNR筛选、指标集合规则不同，不能直接横比。历史replay保留旧协议用于对照，新正式实验使用已确认的原幅值评价。

## 共同约定与参数说明

模型拓扑和显式超参数、训练batch、总轮数、loss系数、优化器与scheduler依据**历史权重内嵌配置**，不按目录名或旁YAML猜测；原best的epoch不是完整训练预算。逐项材料依据见历史配置审计（维护资料不随本仓库分发）。MSE旧reduction=mean在新组件中固定为有效元素均值，不传不存在的reduction字段；epoch日志依实际有效元素/样本/批次归约，不承诺旧日志数值。

波形任务统一在反归一化、拼接后的原幅值计算MSE/MAE/SNR/PSNR，以及EB-WSE和FB-FRE共24个数值列，保留input和delta；PSNR峰值由每个clean道集max_abs确定，clean确定能量区间和频带，采样间隔由实际来源读取。逐道集等权汇总；不再输出旧SSIM/RMSE作为正式波形指标。缺完整域不定义masked FFT。旧replay保留冻结旧评价和旧dt（部分为2 ms），不能将新旧指标直接混比。

`epochs`为完整预算；`batch_size`为训练patch数；`max_train_batches/max_validation_batches=null`表示不截断。新正式配置每10轮及末轮验证（validation_interval=10），shuffle按新epoch独立随机状态，不追求旧训练逐步一致。`checkpoint_interval`按完成轮数周期保存并保留末轮；best按验证loss改善立即保存，文件名仍用零基epoch，例如完成第20轮为epoch_0019.pt，最终路径以artifacts.json为准。best选择不使用独立测试集。普通周期旁best快照供resume；特殊方法暂不支持resume。

`inference.batch_size`控制预测patch批次，不改变训练batch；先按每块匹配状态恢复再融合。`max_figures=5`限制推理图数量；波形comparison_layout=residual为四联图，无标签只有可用输入/预测图。已支持的training_monitor用独立seed42，每个间隔做指定图/曲线和原幅值train/validation整集评价；`max_gathers=null`覆盖全部，会增加耗时，不等于旧patch指标。未支持的监控在本页单列，不能靠加YAML字段启用。

字段类型、默认、约束和扩展步骤由[统一配置参数](../../src/seismic/config/README.md)、[处理参数](../../src/seismic/processing/README.md)、[模型参数](../../src/seismic/models/README.md)、[训练参数](../../src/seismic/training/README.md)、[评价](../../src/seismic/evaluation/README.md)及[特殊方法](../../src/seismic_special/README.md)拥有；此页只列本实验选择与差异。数据/权重/本机runtime不入Git，日常使用不填写SHA。

## 各网络显式超参数

以下值与内嵌权重逐项核对；省略值由schema解析。严格加载已验证完整键与shape，不用strict=False。

- **unet/res_unet/atten_unet**：`in_channels=1,out_channels=1,base_channels=32,depth=4`。
- **dncnn**：`in_channels=1,out_channels=1,base_channels=64,depth=17,kernel_size=3`；weight_decay为1e-6，不套其他网络的1e-5。
- **dnndat**：`{"in_channels":1,"out_channels":1,"dropout":0.5,"upsample_mode":"nearest","final_activation":"tanh"}`。
- **sagan**：`{"in_channels":1,"out_channels":1,"base_channels":64,"norm":"none","final_activation":"identity"}`。

## 操作与验收

训练、test、新数据predict见[运行入口](README.md#正式实验入口)。六份新短闭环与本轮实际64炮历史重推理见验收报告（维护资料不随本仓库分发），276字段精确相同；完整200轮和原batch训练显存未验。配置整理已按统一清单（维护资料不随本仓库分发）执行，迁移不改变本页科学差异。

2026-11-04统一说明：正式配置显式`validation_interval: 10`，末轮额外验证；未验证轮不写validation loss、不更新best，scheduler仍每轮推进。支持的整集指标监控为每10轮及末轮，图片、曲线和checkpoint周期独立。首次验证前周期权重的best_epoch=-1，不产生尚不存在的.best.pt伴随文件；普通续训支持这种早期权重。旧小例子不填该字段，继续每轮验证。
