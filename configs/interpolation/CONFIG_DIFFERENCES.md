# 插值正式配置与旧实验差异

本批是功能兼容配置。2026-11-04用户已确认整FFID划分、8 ms时间增益、每10轮验证，以及CFunet使用新固定缺道流程；其余差异仍逐项保留。未运行完整预算训练，也不承诺重训得到旧指标。旧权重通过专用replay使用；新训练配置本身不会自动转换旧容器。

## 实验与预算

| 正式文件 | 旧权重epoch（零基） | 总轮数 / batch | loss | optimizer | scheduler | 推理batch |
| --- | --- | --- | --- | --- | --- | --- |
| [segc3_caunet.yaml](segc3_caunet.yaml) | 45 | 50 / 96 | `ssim_l1` {"lambda_l1":1.0,"ssim_mode":"global_patch","c1":0.0001,"c2":0.0009} | `adam` {"lr":0.001} | `none` {} | 4 |
| [segc3_wrdl.yaml](segc3_wrdl.yaml) | 95 | 100 / 96 | `wrdl_ssim_huber` {"ssim_weight":1.0,"huber_weight":1.0,"huber_delta":1.0,"window_size":11,"window_sigma":1.5,"data_range":2.0} | `adam` {"lr":0.001,"betas":[0.9,0.999],"weight_decay":0.0} | `cosine` {"min_lr":1e-06,"t_max":100} | 64 |
| [segc3_anet.yaml](segc3_anet.yaml) | 48 | 50 / 96 | `anet_ssim_l1` {"lambda_l1":1.0,"ssim_mode":"global_patch","c1":0.0001,"c2":0.0009} | `adam` {"lr":0.001} | `none` {} | 4 |
| [segc3_unet.yaml](segc3_unet.yaml) | 199 | 200 / 192 | MSE | AdamW lr=.001、wd=.0001 | cosine 200、min_lr=1e-6 | 256 |
| [segc3_dncnn.yaml](segc3_dncnn.yaml) | 95 | 100 / 128 | MSE | AdamW lr=.001、wd=.0001 | cosine 100、min_lr=1e-6 | 64 |
| [segc3_res_unet.yaml](segc3_res_unet.yaml) | 97 | 100 / 128 | MSE | AdamW lr=.001、wd=.0001 | cosine 100、min_lr=1e-6 | 64 |
| [segc3_atten_unet.yaml](segc3_atten_unet.yaml) | 99 | 100 / 192 | MSE | AdamW lr=.001、wd=.0001 | cosine 100、min_lr=1e-6 | 64 |
| [segc3_cfunet.yaml](segc3_cfunet.yaml) | 63 | 80 / 128 | cfunet_mse_fourier(alpha=1) | Adam lr=5e-5、wd=0 | none | 64 |

## 数据到评价的变化

旧流程：shots1–9 → 2 ms时间增益 → 归一化/缺道/patch → seed42随机90%/10%划分patch训练/验证；独立shots10–18全部1809集用于历史测试。U-Net、ResUNet、Attention U-Net先对完整clean全源global max_abs归一化再缺道/patch；DnCNN、CAUNet、WRDL、ANet为缺道后patch max_abs；CFunet另有旧逐patch随机缺失规则。

新流程：shots1–9 → 按FFID整组7/1/1划分 → 均匀缺道约50% → 复制完整clean为target → input/target乘8 ms时间增益 → 归一化/patch → 训练 → 逐patch撤销归一化和时间增益后拼接 → 原幅值clean评价。独立clean参考始终不改幅值。global配置在patch前拟合训练input，patch配置在切片后计算input尺度。

| 项目 | 旧行为 | 本批配置 | 影响／审阅状态 |
| --- | --- | --- | --- |
| 划分 | 重叠patch随机90/10；相邻patch可跨train/val | 完整FFID 7/1/1；组下标train=[0,4,8,2,6,1,3]、val=[5]、test=[7] | **用户已接受**；训练/验证总体改变，不引入跨集合重叠 |
| 时间增益 | max(t,dt)^1.2，计算dt=.002、t0=0 | 恢复power=1.2；dt读取真实.008，推理撤销gain | **用户已确认**；计算时间物理正确。t0=0时只改变gain整体倍率，max_abs可抵消该倍率；拟合总体和浮点舍入差异仍保留 |
| patch归一化 | 按缺道输入patch max_abs；不叠加global | DnCNN/CAUNet/WRDL/ANet/CFunet同样使用patch max_abs、eps=1e-6 | 输入拥有尺度；CFunet新增配置也采用这一新合同 |
| global归一化 | U-Net/ResUNet/Attention U-Net在缺道前用完整clean全源拟合，eps=1e-8 | 只用训练input在gain后拟合，eps=1e-8，预测复用冻结状态 | **保留差异供审阅：拟合总体和来源不同**；不读取测试真值拟合新训练状态 |
| 缺道 | 三模型uniform50；CFunet训练另见下文 | 整集uniform_stride=2、offset=0，保留0/2/4…道 | CFunet也按用户确认使用新规则；不声称复刻旧随机比例 |
| 测试集 | shots10–18全部1809集 | 默认shots1–9留出201集 | **用户已接受新划分**；测试总体仍不同，外部source可测试全部shots10–18，无需重新划分 |
| 最终观测道 | 旁配置replace_observed=true；冻结replay实际不回填 | 最终不回填，所有有效位置评价 | 配置字面与实际消费者分开；CFunet内部coarse回填不等于最终回填 |
| 推理batch | CAUNet/ANet内嵌为4；冻结replay统一64 | CAUNet/ANet=4，WRDL=64（来自已验replay） | WRDL缺内嵌推理字段；不冒称来自训练batch |
| 验证频率 | WRDL每2轮；其余每轮 | 均每10轮及末轮 | **用户已确认六类统一**；只有实际验证轮参与best选择，shuffle不追求相同轨迹 |

**CFunet已提供正式新流程配置。** 原训练每patch随机缺道50%–87.5%的算法仍未实现；用户明确不要求强行复刻，采用整集固定uniform_stride=2与新划分。保留内嵌80轮、batch128、base22/4层、128×128/stride64、Fourier zero padding×2、fftshift/backward/scale、原MSE+Fourier损失、Adam lr=5e-5及无scheduler/grad_clip。历史epoch63权重仍通过[专用replay](../reproduction/interpolation/segc3_cfunet.yaml)使用，不能用新训练流程替代旧权重处理。

除CFunet外七份配置patch为128×256/stride64×128。SSIM相关损失按完整标签/结构patch计算，允许input缺道，不定义masked SSIM。CAUNet/ANet为−SSIM+L1（完美预测约−1）；WRDL为1−局部SSIM+Huber。
## 共同约定与参数说明

模型拓扑和显式超参数、训练batch、总轮数、loss系数、优化器与scheduler依据**历史权重内嵌配置**，不按目录名或旁YAML猜测；原best的epoch不是完整训练预算。逐项材料依据见历史配置审计（维护资料不随本仓库分发）。MSE旧reduction=mean在新组件中固定为有效元素均值，不传不存在的reduction字段；epoch日志依实际有效元素/样本/批次归约，不承诺旧日志数值。

波形任务统一在反归一化、拼接后的原幅值计算MSE/MAE/SNR/PSNR，以及EB-WSE和FB-FRE共24个数值列，保留input和delta；PSNR峰值由每个clean道集max_abs确定，clean确定能量区间和频带，采样间隔由实际来源读取。逐道集等权汇总；不再输出旧SSIM/RMSE作为正式波形指标。缺完整域不定义masked FFT。旧replay保留冻结旧评价和旧dt（部分为2 ms），不能将新旧指标直接混比。

`epochs`为完整预算；`batch_size`为训练patch数；`max_train_batches/max_validation_batches=null`表示不截断。新正式配置每10轮及末轮验证（validation_interval=10），shuffle按新epoch独立随机状态，不追求旧训练逐步一致。`checkpoint_interval`按完成轮数周期保存并保留末轮；best按验证loss改善立即保存，文件名仍用零基epoch，例如完成第20轮为epoch_0019.pt，最终路径以artifacts.json为准。best选择不使用独立测试集。普通周期旁best快照供resume；特殊方法暂不支持resume。

`inference.batch_size`控制预测patch批次，不改变训练batch；先按每块匹配状态恢复再融合。`max_figures=5`限制推理图数量；波形comparison_layout=residual为四联图，无标签只有可用输入/预测图。已支持的training_monitor用独立seed42，每个间隔做指定图/曲线和原幅值train/validation整集评价；`max_gathers=null`覆盖全部，会增加耗时，不等于旧patch指标。未支持的监控在本页单列，不能靠加YAML字段启用。

字段类型、默认、约束和扩展步骤由[统一配置参数](../../src/seismic/config/README.md)、[处理参数](../../src/seismic/processing/README.md)、[模型参数](../../src/seismic/models/README.md)、[训练参数](../../src/seismic/training/README.md)、[评价](../../src/seismic/evaluation/README.md)及[特殊方法](../../src/seismic_special/README.md)拥有；此页只列本实验选择与差异。数据/权重/本机runtime不入Git，日常使用不填写SHA。

## 各网络显式超参数

以下值与内嵌权重逐项核对；省略值由schema解析。严格加载已验证完整键与shape，不用strict=False。

- **li2022_caunet**：`{"in_channels":1,"out_channels":1,"base_channels":64,"depth":3,"ca_reduction_ratio":16,"kernel_size":3}`。
- **liu2022_wrdl**：`{"in_channels":1,"out_channels":1,"encoder_channels":[32,64,128,256,512],"bottleneck_channels":512,"bottleneck_blocks":2,"bottleneck_ratio":4,"wavelet":"haar","subband_order":"ll_lh_hl_hh","output_activation":"none"}`。
- **yu2022_anet**：`{"in_channels":1,"out_channels":1,"base_channels":120,"scaling_factor":2,"num_residual_blocks":6,"kernel_size":3,"attention_channels":null,"attention_scaling":"none","upsample_mode":"nearest_conv","activation":"relu","norm":"batch","conv_bias":true,"post_add_activation":true,"attention_query_chunk_size":null,"decoder_channels":null}`。

- **unet/res_unet/atten_unet**：in_channels=out_channels=1、base_channels=32、depth=4。
- **dncnn**：in_channels=out_channels=1、base_channels=32、depth=17、kernel_size=3；与噪声DnCNN的base64不同，不能混用权重。
- **park2022_cfunet**：见上方保留参数及完整YAML。

## 操作与验收

训练、test、新数据predict见[运行入口](README.md#正式实验入口)。新配置短闭环和既有历史推理证据分别见总审计（维护资料不随本仓库分发）。配置整理已按统一清单（维护资料不随本仓库分发）执行，迁移不改变本页科学差异。

2026-11-04统一说明：正式配置显式`validation_interval: 10`，末轮额外验证；未验证轮不写validation loss、不更新best，scheduler仍每轮推进。支持的整集指标监控为每10轮及末轮，图片、曲线和checkpoint周期独立。首次验证前周期权重的best_epoch=-1，不产生尚不存在的.best.pt伴随文件；普通续训支持这种早期权重。旧小例子不填该字段，继续每轮验证。
