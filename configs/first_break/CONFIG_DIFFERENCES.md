# 初至拾取正式配置与旧实验差异

本批为Halfmile/seed42七网络功能兼容配置。用户已确认整道全零标签不参与损失、初至前全零patch仍参与；当前七份正式配置升级seed42_v4，显式启用训练/验证标签有效性步骤。未运行完整预算训练，也不承诺重训得到旧指标。旧权重通过专用replay使用；新训练配置本身不会自动转换旧容器。

## 实验与预算

| 正式文件 | 旧权重epoch（零基） | 总轮数 / batch | loss | optimizer | scheduler | 推理batch |
| --- | --- | --- | --- | --- | --- | --- |
| [halfmile_unet.yaml](halfmile_unet.yaml) | 12 | 20 / 64 | `bce_dice` {"bce_weight":0.5,"dice_weight":0.5,"smooth":1.0,"pos_weight":null} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":20} | 64 |
| [halfmile_res_unet.yaml](halfmile_res_unet.yaml) | 11 | 20 / 64 | `bce_dice` {"bce_weight":0.5,"dice_weight":0.5,"smooth":1.0,"pos_weight":null} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":20} | 64 |
| [halfmile_atten_unet.yaml](halfmile_atten_unet.yaml) | 12 | 20 / 64 | `bce_dice` {"bce_weight":0.5,"dice_weight":0.5,"smooth":1.0,"pos_weight":null} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":20} | 64 |
| [halfmile_dncnn_seg.yaml](halfmile_dncnn_seg.yaml) | 18 | 20 / 64 | `bce_dice` {"bce_weight":0.5,"dice_weight":0.5,"smooth":1.0,"pos_weight":null} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":20} | 64 |
| [halfmile_dsu_net.yaml](halfmile_dsu_net.yaml) | 11 | 20 / 64 | `bce_dice` {"bce_weight":0.5,"dice_weight":0.5,"smooth":1.0,"pos_weight":null} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":20} | 64 |
| [halfmile_stunet.yaml](halfmile_stunet.yaml) | 19 | 20 / 64 | `bce_dice` {"bce_weight":0.5,"dice_weight":0.5,"smooth":1.0,"pos_weight":null} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":20} | 64 |
| [halfmile_hunet.yaml](halfmile_hunet.yaml) | 12 | 20 / 64 | `first_break_hunet` {"side_weight":0.2,"bce_weight":0.5,"dice_weight":0.5,"smooth":1.0} | `adamw` {"lr":0.0001,"weight_decay":1e-05} | `cosine` {"min_lr":1e-06,"t_max":20} | 64 |

## 数据到评价的变化

旧流程：Halfmile_valid.sgy与阶跃标签 → 按原始接收点X/Y距离切段 → 完整炮分train/val/test → 输入clip99.5及逐段max_abs → patch → 概率网络 → 旧patch级评价。

新流程保持已确认接收线规则、整炮划分和标签，再用全段融合概率取第一处≥0.5，按每条有完整真值的道评价到时。line头全0时切段阈值为max(1000,5×非零相邻XY距离中位数)，不猜接收线。690炮按seed42随机552/69/69，5491段；实际dt=.002秒。input/target均float32[trace,time]，标签二值阶跃；旧−1标签须导入为显式validity，不作为有效数值。

| 项目 | 旧行为 | 本批配置 | 影响／审阅状态 |
| --- | --- | --- | --- |
| patch | 128×512/stride64×256 | 相同 | 仅段内切patch；结构补齐与标签有效性分开 |
| 归一化 | input clip99.5与逐段max_abs，eps=1e-6 | 相同 | target不归一化；预测复用当前input局部状态 |
| 模型名 | unet/res_unet/atten_unet有独立segmentation_head | 新注册名first_break_unet/res_unet/atten_unet | 键/拓扑严格匹配，不用普通波形U-Net冒充 |
| loss | BCE/Dice各.5、smooth1；HUNet side_weight=.2 | 相同；HUNet新名first_break_hunet并显式fused/sides适配 | 相同有效标签下保留主/辅助公式；监督总体差异另列，日志不承诺旧值 |
| 全零标签训练 | 整道无初至转为−1，loss忽略 | v4完整道判定后以显式validity忽略，target仍0/1 | **已确认并修订**；仅完整道全零排除，初至前全零patch仍监督 |
| 到时总体 | patch内计数，重叠道可重复 | 段概率融合后逐道取点 | **已确认的新科学口径**；不是旧指标数值复现 |
| 漏检/无到时 | 旧规则由固定协议保留 | 漏检计检出/命中失败；全零或不完整真值排除并单列；MAE/RMSE/MBE仅成功检出 | 查看误差时必须同时看coverage；命中容差1/3/5/7/9样点 |
| 波形评价 | 初至输出是概率/到时 | 不套MSE/MAE/SNR/PSNR波形评价 | 统一原幅值指标适用于波形任务，不能拿概率当clean波形 |
| 验证 | 每轮 | 每10轮及末轮 | 用户已确认六类统一；20轮模型只在10/20轮选择best |
| 保存 | 六模型每轮，STUNet ckpt_interval=999999 | 保留原间隔，另保证最后一轮；best即时更新 | STUNet新增末轮保存；不承诺旧保存时刻/文件名一致 |
| 训练图/曲线 | 原vis_interval=1、plot_interval=1 | 当前无初至训练监控；有loss日志和测试/预测图 | **功能差距**：不填仅支持波形的training_monitor来冒充 |
| 推理batch | 已验固定Halfmile协议64 | 64 | 非训练batch推导；各模型原训练batch均64 |

七种正式配置仅本次已验Halfmile/seed42代表，不扩到其他数据、条件或暂缓模型。

## 全零标签的训练差异

旧`engine/pipelines/first_break_data.py`从完整标签求初至，`__getitem__`将无初至整道保持−1，BCE/Dice忽略。此前v3按显式validity将原始全零标签作为负类，用户审阅后确认沿旧训练总体排除这些道；**当前v4已修订**。新增可选first_break_label_validity只在train/validation、patchify之前计算，损失使用structural∩label_validity，不改模型/损失公式/原始HDF5。

完整标签有初至时，早于到时的全零patch仍有有效负类监督；不能在切patch之后用“是否全零”判断。已有部分缺失标签保留原validity，不猜整道是否无初至。测试/预测不执行该步骤，原全零/不完整标签评价计数、无标签预测及历史replay不变。

| 集合 | 完整炮 | 接收段 | 总道数 | 全零标签道 | 有初至真值道 | patch |
| --- | --- | --- | --- | --- | --- | --- |
| train | 552 | 4394 | 874991 | 78495 | 796496 | 25852 |
| validation | 69 | 548 | 109372 | 11343 | 98029 | 3240 |
| test | 69 | 549 | 109479 | 11085 | 98394 | 3236 |

全源100,923条全零道、0条不完整标签、0条全一标签。v4训练排除78,495道、验证排除11,343道；测试仍按原协议单列11,085条全零道，不改成不完整标签。表中为原始道数，不是patch重复后的损失权重。

v3受控审计曾发现全零行梯度非零；v4的普通BCE/Dice与HUNet主/侧分支已验证该行梯度为0，同时有初至道的前置全零patch梯度非零，并与旧−1忽略后的loss/梯度在float32精度内一致。全批无有效监督时复用原trainer前向前跳过，整轮无有效监督明确报错。

七份新配置只增加该步骤及v4实验身份，旧模型、batch64、20轮、优化器/调度、划分/patch/输入处理保持。旧v3 checkpoint仍用绑定旧配置推理，不将v4冒充原轨迹续训；旧固定历史协议完全保留。完整验收（维护资料不随本仓库分发）。

## 共同约定与参数说明

七份模型、batch64、20轮、loss、AdamW、cosine、clip1均取自旧权重内嵌配置，strict核对完整键/shape。STUNet/HUNet旁config与内嵌只差data.root和experiment.output_dir机器路径；科学参数一致，内嵌仍为依据。STUNet schema补齐的qkv_bias=true、drop_rate/attn_drop_rate=0与旧构造默认一致，不属于新增超参选择。

新旧输入预处理、整炮划分与段内patch保持。旧训练/验证loss每批后按batch size归约；新按有效元素/样本充分统计量归约，shuffle顺序不承诺逐步一致。每10轮及末轮验证已获确认，20轮正式实验只在10/20轮选best，scheduler每轮推进。六模型checkpoint_interval=1，STUNet=999999且新保证末轮；best只在实际验证改善时保存，普通周期快照保留对应best供resume，首次验证前允许best_epoch=-1。

新first_break_picks按完整段融合后的到时统计，有真值道合并计数，漏检算检出/命中失败，条件误差仅成功检出；全部漏检时条件误差为null。旧legacy_patch_batch_weighted_v1把重叠patch当评价样本，真值落在当前时间窗内才评价到时；漏检−1也进入旧MAE/RMSE/MBE，各批标量按batch大小汇总。旧还输出loss/Dice/IoU/F1，新正式到时指标未包含这些分割指标；历史replay原样保留，不能直接横比两套误差值。

概率逐patch sigmoid后融合，不做幅值反归一化。到时秒值按源dt/t0转换，Halfmile真实2 ms；新旧都是2 ms，不套其他任务8 ms。CSV/JSON的到时误差单位仍为sample，HDF5同时含sample/秒到时。没有真值的新数据只预测，不生成分数。

目前有loss日志和最多5张测试/预测概率/取点图，**缺少旧每轮训练图及曲线监控**；不填波形training_monitor冒充，也不把图片解码通过当作效果验收。本次只新增已确认的标签有效性步骤与v4配置身份，完整20轮、大batch训练显存与效果未验收。

字段类型、默认、约束由[统一配置](../../src/seismic/config/README.md)、[处理](../../src/seismic/processing/README.md)、[初至模型](../../src/seismic/models/first_break/README.md)、[训练](../../src/seismic/training/README.md)、[解释](../../src/seismic/inference/README.md)和[评价](../../src/seismic/evaluation/README.md)的schema拥有；本页只列本批选择与差异。普通使用不填SHA，数据/权重/结果/机器runtime不入Git。

## 各网络显式超参数

以下值与内嵌权重逐项核对；省略值由schema解析。严格加载已验证完整键与shape，不用strict=False。

- **first_break_unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **first_break_res_unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **first_break_atten_unet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}`。
- **dncnn_seg**：`{"in_channels":1,"out_channels":1,"depth":17,"base_channels":64,"kernel_size":3}`。
- **dsu_net**：`{"in_channels":1,"out_channels":1,"channels":[32,64,128,256],"kernel_size":3,"extension_scope":4.0,"pad_multiple":8}`。
- **stunet**：`{"in_channels":1,"out_channels":1,"embed_dim":96,"patch_size":4,"depths":[2,2,6,2],"num_heads":[3,6,12,24],"window_size":7,"mlp_ratio":4.0,"drop_path_rate":0.0,"dilations":[1,2,4,8]}`。
- **hunet**：`{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4,"return_sides":true}`。

## 操作与验收

训练、test、新数据predict见[运行入口](README.md#正式实验入口)。七个原拓扑两轮短闭环、完整段test/input-only与七旧权重完整重推理见本轮报告（维护资料不随本仓库分发）。配置整理已按统一清单（维护资料不随本仓库分发）执行，迁移不改变本页科学差异。

2026-11-04统一说明：正式配置显式`validation_interval: 10`，末轮额外验证；未验证轮不写validation loss、不更新best，scheduler仍每轮推进。初至当前没有训练整集指标/图片/曲线监控，checkpoint周期独立。首次验证前周期权重的best_epoch=-1，不产生尚不存在的.best.pt伴随文件；普通续训支持这种早期权重。旧小例子不填该字段，继续每轮验证。
