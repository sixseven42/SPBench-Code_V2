# 面波压制正式配置与旧实验差异

本批是功能兼容配置；表中“待审”尚未表示用户接受。未运行完整预算训练，也不承诺重训得到旧指标。旧权重通过专用replay使用；新训练配置本身不会自动转换旧容器。

## 实验与预算

| 正式文件 | 旧权重epoch（零基） | 总轮数 / batch | loss | optimizer | scheduler | 推理batch |
| --- | --- | --- | --- | --- | --- | --- |
| [segc3_unet_level1.yaml](segc3_unet_level1.yaml) | 199 | 200 / 64 | `mse` {} | `adamw` {"lr":0.001,"weight_decay":0.0001} | `cosine` {"min_lr":1e-06,"t_max":200} | 32 |
| [segc3_dncnn_level1.yaml](segc3_dncnn_level1.yaml) | 199 | 200 / 128 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 32 |
| [segc3_res_unet_level1.yaml](segc3_res_unet_level1.yaml) | 115 | 200 / 8 | `mse` {} | `adamw` {"lr":0.001,"weight_decay":0.0001} | `cosine` {"min_lr":1e-06,"t_max":200} | 32 |
| [segc3_atten_unet_level1.yaml](segc3_atten_unet_level1.yaml) | 108 | 200 / 16 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 128 |
| [segc3_sanet_level1.yaml](segc3_sanet_level1.yaml) | 198 | 200 / 64 | `mse` {} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":200} | 32 |
| [segc3_enhanced_atten_unet_level1.yaml](segc3_enhanced_atten_unet_level1.yaml) | 193 | 200 / 80 | `hybrid_mse_afm` {"lambda_afm":0.001} | `adam` {"lr":0.0001} | `cosine` {"min_lr":1e-06,"t_max":200} | 32 |
| [segc3_pix2pix_level1.yaml](segc3_pix2pix_level1.yaml) | 29 | 100 / 256 | `pix2pix_adversarial` {"lambda_l1":100.0} | `adam` {"lr":0.0002,"betas":[0.5,0.999]} | `cosine` {"min_lr":1e-06,"t_max":100} | 32 |
| [segc3_ddpm_level1.yaml](segc3_ddpm_level1.yaml) | 99 | 100 / 110 | `l1` {"reduction":"mean"} | `adam` {"lr":0.0001} | `cosine` {"min_lr":1e-06,"t_max":100} | 32 |

本批新增四基础实验，均有真实level1.0/seed42权重及旧clean域评价依据；epoch不是训练总轮数。Attention U-Net训练batch16、旧评价batch128，其余基础旧评价batch32；新正式推理按这些数值配置但按道集组批。详见本轮报告（维护资料不随本仓库分发）。

## 数据到评价的变化

旧流程：level1.0观测与面波噪声标签 → FFID前7/1/1 → 归一化 → patch → 预测噪声（双变量DDPM采样clean）→ 旧恢复/评价。

新流程：同一配对来源、同一组划分 → 训练输入拥有归一化状态 → 128×256/stride64×128 → 原网络训练 → 恢复/拼接clean → 原幅值独立clean评价。input=含面波观测，target=面波噪声，clean=独立参考；已确认相加数据可由input−target派生clean并保留来源。

| 项目 | 旧行为 | 本批配置 | 影响／审阅状态 |
| --- | --- | --- | --- |
| 划分 | FFID出现顺序前7/1/1 | 相同：1/2/3/6/7/8/11训练，12验证，13测试 | 1407/201/201集；每集201×625，真实dt=.008 |
| global拟合 | 四基础/SANet/Enhanced/Pix2Pix用全部1809输入集 | 仅1407训练输入集拟合max_abs | 拟合范围不同；本批实测两者尺度恰好相同，其他数据未必如此；新checkpoint携带train-only状态 |
| 双变量归一化 | 逐道集max_abs | 相同 | 无global拟合差异 |
| 恢复 | 普通/Pix2Pix预测noise，双变量采样clean；replay有特定patch残差融合顺序 | 普通/Pix恢复noise后input相减；双变量按residual仅逆斜率，不再从input相减 | 新旧浮点拼接顺序不承诺逐点一致 |
| AFM | 完整预测/真值patch的二维频谱；lambda=.001，默认eps=.001 | 同公式，完整标签/结构强制检查 | 缺标签或补齐直接拒绝；epoch日志归约独立于旧日志 |
| 双变量DDPM | 双eps L1之和；clean重建MSE；每20轮验证 | 原损失，每10轮及末轮验证；20步验证 | 验证代价、选best时机改变 |
| 双变量推理参数 | 内嵌无推理配置；已验replay=20步/batch32/seed0 | 采用20/32/0，训练初始化seed42 | 推理来源明确为冻结replay；seed0同时用于新验证采样，不能声称逐步复刻训练随机流 |
| Pix2Pix保存 | 旧ckpt_interval=20 | 当前特殊循环每轮保存 | **功能差距**：不支持周期保存；未添加无消费者参数 |
| 训练图片/曲线 | 原vis_interval=5，plot_interval=5 | 普通六份每5轮出图、每10轮整集指标监控；Pix2Pix、双变量DDPM未接入 | **功能差距**：后两者仅训练日志和测试/预测图；不伪装已实现旧训练图 |

双变量DDPM的网络为3输入/2输出，条件、信号和面波三状态调度；单变量DDPM不能替代它。Pix2Pix双Adam和双cosine、lambda_L1=100完整保留。八种最终波形均可输出原幅值指标和四联图。

普通配置沿用现有新组件归一化epsilon=1e-6；旧面波/多次波配对协议为1e-8。二者都是分母下限，尺度小于1e-6时会产生额外幅值差异；特殊Pix2Pix/双变量面波配置已显式1e-8。本批实际均max_abs，不涉及mean/std拟合；其他方法的一般精度差异不能混写成这八份的实际行为。此项差异继续明确列出供审阅。

## 共同约定与参数说明

模型拓扑和显式超参数、训练batch、总轮数、loss系数、优化器与scheduler依据**历史权重内嵌配置**，不按目录名或旁YAML猜测；原best的epoch不是完整训练预算。逐项材料依据见历史配置审计（维护资料不随本仓库分发）。MSE旧reduction=mean在新组件中固定为有效元素均值，不传不存在的reduction字段；epoch日志依实际有效元素/样本/批次归约，不承诺旧日志数值。

波形任务统一在反归一化、拼接后的原幅值计算MSE/MAE/SNR/PSNR，以及EB-WSE和FB-FRE共24个数值列，保留input和delta；PSNR峰值由每个clean道集max_abs确定，clean确定能量区间和频带，采样间隔由实际来源读取。逐道集等权汇总；不再输出旧SSIM/RMSE作为正式波形指标。缺完整域不定义masked FFT。旧replay保留冻结旧评价和旧dt（部分为2 ms），不能将新旧指标直接混比。

`epochs`为完整预算；`batch_size`为训练patch数；`max_train_batches/max_validation_batches=null`表示不截断。新正式配置每10轮及末轮验证（validation_interval=10），shuffle按新epoch独立随机状态，不追求旧训练逐步一致。`checkpoint_interval`按完成轮数周期保存并保留末轮；best按验证loss改善立即保存，文件名仍用零基epoch，例如完成第20轮为epoch_0019.pt，最终路径以artifacts.json为准。best选择不使用独立测试集。普通周期旁best快照供resume；特殊方法暂不支持resume。

`inference.batch_size`控制预测patch批次，不改变训练batch；先按每块匹配状态恢复再融合。`max_figures=5`限制推理图数量；波形comparison_layout=residual为四联图，无标签只有可用输入/预测图。已支持的training_monitor用独立seed42，每个间隔做指定图/曲线和原幅值train/validation整集评价；`max_gathers=null`覆盖全部，会增加耗时，不等于旧patch指标。未支持的监控在本页单列，不能靠加YAML字段启用。

字段类型、默认、约束和扩展步骤由[统一配置参数](../../src/seismic/config/README.md)、[处理参数](../../src/seismic/processing/README.md)、[模型参数](../../src/seismic/models/README.md)、[训练参数](../../src/seismic/training/README.md)、[评价](../../src/seismic/evaluation/README.md)及[特殊方法](../../src/seismic_special/README.md)拥有；此页只列本实验选择与差异。数据/权重/本机runtime不入Git，日常使用不填写SHA。

## 各网络显式超参数

以下值与内嵌权重逐项核对；省略值由schema解析。严格加载已验证完整键与shape，不用strict=False。

- **unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **dncnn**：`{"in_channels":1,"out_channels":1,"depth":17,"base_channels":32,"kernel_size":3}`。
- **res_unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **atten_unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **sanet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"num_blocks":8,"kernel_sizes":[3,5,7]}`。
- **enhanced_atten_unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **pix2pix_generator**：`{"in_channels":1,"out_channels":1}`。
- **ground_roll_ddpm**：`{"in_channels":3,"out_channels":2,"base_channels":64,"channel_mults":[1,2,4,8,8],"time_emb_dim":256,"num_res_blocks":1}`。

## 操作与验收

训练、test、新数据predict见[运行入口](README.md#正式实验入口)。新配置短闭环和既有历史推理证据分别见总审计（维护资料不随本仓库分发）。配置整理已按统一清单（维护资料不随本仓库分发）执行，迁移不改变本页科学差异。

2026-11-04统一说明：正式配置显式`validation_interval: 10`，末轮额外验证；未验证轮不写validation loss、不更新best，scheduler仍每轮推进。支持的整集指标监控为每10轮及末轮，图片、曲线和checkpoint周期独立。首次验证前周期权重的best_epoch=-1，不产生尚不存在的.best.pt伴随文件；普通续训支持这种早期权重。旧小例子不填该字段，继续每轮验证。

## 本批历史基准与新评价不能混用

四基础和SANet使用旧`records_corrected`，Enhanced使用旧`records_enhanced_clean_domain`；都是选定的正确clean域pooled记录。先归一化input/面波再相减得到参考，预测面波以float32融合后相减，整个201集沿trace拼成pooled数组计算六标量和频带。双变量DDPM保留自己的patch内残差恢复顺序。新正式配置采用逐patch逆处理/float64融合、原幅值逐集等权指标、clean定义PSNR峰值，源8 ms；固定replay仍保留旧2 ms频带计算。不能把新正式指标直接与旧pooled值横比，也不能把不同canonical目录的相减顺序混用。

新四基础正式配置沿既有训练输入统计合同，没有修改公共归一化算法；配置生成与短验收并不表示用户已经接受表中全部待审差异。当时未删除旧YAML；后续已按统一清单完成配置整理。Physics联合策略仍暂缓；DFB-CNN/Physics DNN没有因此获得正式实验配置。

本轮全1809集实测：训练max_abs=1.9999990463256836，验证=1.8622586727142334，测试=1.999997854232788；旧全源max_abs与训练值精确相同。因此本批global训练尺度并未实际改变，普通1e-6与旧1e-8下限也都未触发；这是当前level1.0数据的事实，不是其他来源的等价承诺。完整clean派生关系逐集float32精确核对通过。
