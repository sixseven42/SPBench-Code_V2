# 混叠压制正式配置与旧实验差异

本批是功能兼容配置；表中“待审”尚未表示用户接受。未运行完整预算训练，也不承诺重训得到旧指标。旧权重通过专用replay使用；新训练配置本身不会自动转换旧容器。

## 实验与预算

| 正式文件 | 旧权重epoch（零基） | 总轮数 / batch | loss | optimizer | scheduler | 推理batch |
| --- | --- | --- | --- | --- | --- | --- |
| [t02_mod_unet.yaml](t02_mod_unet.yaml) | 195 | 200 / 360 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 360 |
| [t02_mod_dncnn.yaml](t02_mod_dncnn.yaml) | 165 | 200 / 142 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 142 |
| [t02_mod_res_unet.yaml](t02_mod_res_unet.yaml) | 189 | 200 / 320 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 320 |
| [t02_mod_atten_unet.yaml](t02_mod_atten_unet.yaml) | 190 | 200 / 360 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 360 |
| [t02_comp_ddpm.yaml](t02_comp_ddpm.yaml) | 149 | 200 / 100 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 100 |

## 数据到评价的变化

旧流程：共接收点伪分离input与clean target配对 → 按集顺序300/43/43划分 → 每集input max_abs共享target → 128×256/stride64×128 → U-Net直接clean或DDPM条件采样 → 旧指标。

新流程保持上述数据组织、目标和patch，恢复拼接后以原幅值clean评价。每集270×2000，真实dt=.002；386集按共接收点划分，不能用FFID分炮替代。四基础网络对应T02_mod，DDPM对应T02_comp，不能交换两种观测来源。五份均seed42。详细步骤见[完整流程](README.md#从数据到结果)。

| 项目 | 旧行为 | 本批配置 | 影响／审阅状态 |
| --- | --- | --- | --- |
| 模型和训练batch | 五份权重内嵌参数，如上表及下方完整model参数 | 相同 | 历史大batch推理通过；正式大batch训练显存未验收 |
| 扩散 | T=1000，beta=.0001→.02，验证10步，推理100步，DDIM eta0 | 相同，seed42 | 不沿用短验证模板的推理10步 |
| 验证频率 | 四基础每轮，DDPM每5轮 | 均每10轮及末轮 | 用户已确认；best时机和采样耗时改变 |
| 评价域与总体 | 本批普通B1和DDPM冻结基准均为input尺度归一化后的完整道集，SafeSNR排除参考均方幅值低于1e-8的道集；DDPM的per_sample也明确sample_kind=gather | 原幅值完整道集，常规SNR逐集等权，不套SafeSNR过滤；PSNR峰值来自clean | 不能把训练patch日志或其他任务的pooled口径混入这批旧推理基准，也不能拿新指标直接对旧值 |
| 评价指标与dt | 普通旧六标量含SSIM/RMSE和分带诊断；DDPM按自己的冻结报告；两者dt均2 ms | MSE/MAE/SNR/PSNR及EB-WSE/FB-FRE含分带SNR，共24列；真实dt也是2 ms | 已确认原幅值规则；本任务没有8 ms→2 ms修正 |
| 逆处理与累计 | 固定历史配方在归一化域float32重叠拼接，再还原；普通B1的input/reference也经重叠重构 | 逐patch逆尺度后float64拼接，以未经处理的物理target评价 | 数学恢复目的相同，但舍入路径及评价参考不同 |
| 推理组批 | 历史全部2580块连续跨道集组batch | 按道集组批，每集60块 | 普通可能有GPU舍入差异；DDPM随机流分组也变，因此完整旧指标对照仍走固定replay |
| 保存/图/曲线 | 每20/5/5轮 | 同频率，末轮保留，best即时更新；整集指标每10轮及末轮 | 新原幅值全量监控附加成本；DDPM不支持resume；不承诺旧图片逐像素或日志逐字相同 |

U-Net的clean参考字段为target；DDPM将逻辑clean映射到物理target。不额外生成噪声标签，不从input减去直接预测的clean。
## 共同约定与参数说明

模型拓扑和显式超参数、训练batch、总轮数、loss系数、优化器与scheduler依据**历史权重内嵌配置**，不按目录名或旁YAML猜测；原best的epoch不是完整训练预算。逐项材料依据见历史配置审计（维护资料不随本仓库分发）。MSE旧reduction=mean在新组件中固定为有效元素均值，不传不存在的reduction字段；epoch日志依实际有效元素/样本/批次归约，不承诺旧日志数值。

波形任务统一在反归一化、拼接后的原幅值计算MSE/MAE/SNR/PSNR，以及EB-WSE和FB-FRE共24个数值列，保留input和delta；PSNR峰值由每个clean道集max_abs确定，clean确定能量区间和频带，采样间隔由实际来源读取。逐道集等权汇总；不再输出旧SSIM/RMSE作为正式波形指标。缺完整域不定义masked FFT。旧replay保留冻结旧评价和旧dt（部分为2 ms），不能将新旧指标直接混比。

`epochs`为完整预算；`batch_size`为训练patch数；`max_train_batches/max_validation_batches=null`表示不截断。新正式配置每10轮及末轮验证（validation_interval=10），shuffle按新epoch独立随机状态，不追求旧训练逐步一致。`checkpoint_interval`按完成轮数周期保存并保留末轮；best按验证loss改善立即保存，文件名仍用零基epoch，例如完成第20轮为epoch_0019.pt，最终路径以artifacts.json为准。best选择不使用独立测试集。普通周期旁best快照供resume；特殊方法暂不支持resume。

`inference.batch_size`控制预测patch批次，不改变训练batch；先按每块匹配状态恢复再融合。`max_figures=5`限制推理图数量；波形comparison_layout=residual为四联图，无标签只有可用输入/预测图。已支持的training_monitor用独立seed42，每个间隔做指定图/曲线和原幅值train/validation整集评价；`max_gathers=null`覆盖全部，会增加耗时，不等于旧patch指标。未支持的监控在本页单列，不能靠加YAML字段启用。

字段类型、默认、约束和扩展步骤由[统一配置参数](../../src/seismic/config/README.md)、[处理参数](../../src/seismic/processing/README.md)、[模型参数](../../src/seismic/models/README.md)、[训练参数](../../src/seismic/training/README.md)、[评价](../../src/seismic/evaluation/README.md)及[特殊方法](../../src/seismic_special/README.md)拥有；此页只列本实验选择与差异。数据/权重/本机runtime不入Git，日常使用不填写SHA。

## 各网络显式超参数

以下值与内嵌权重逐项核对；省略值由schema解析。严格加载已验证完整键与shape，不用strict=False。

- **unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **dncnn**：`{"in_channels":1,"out_channels":1,"base_channels":64,"depth":17,"kernel_size":3}`；在本实验中直接预测clean。
- **res_unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **atten_unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **ddpm**：`{"in_channels":2,"out_channels":1,"base_channels":64,"channel_mults":[1,2,4,8],"time_emb_dim":256,"num_res_blocks":1,"use_attention":true}`。

## 操作与验收

训练、test、新数据predict见[运行入口](README.md#正式实验入口)。新配置短闭环和既有历史推理证据分别见总审计（维护资料不随本仓库分发）。配置整理已按统一清单（维护资料不随本仓库分发）执行，迁移不改变本页科学差异。

2026-11-04统一说明：正式配置显式`validation_interval: 10`，末轮额外验证；未验证轮不写validation loss、不更新best，scheduler仍每轮推进。支持的整集指标监控为每10轮及末轮，图片、曲线和checkpoint周期独立。首次验证前周期权重的best_epoch=-1，不产生尚不存在的.best.pt伴随文件；普通续训支持这种早期权重。旧小例子不填该字段，继续每轮验证。
