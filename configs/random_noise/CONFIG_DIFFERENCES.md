# 正式随机噪声配置：与旧实验有哪些不同

2026-11-03。用户已明确目标是兼容旧实验的主要功能，不要求逐次更新或指标完全一致。本批只整理随机噪声，其他五类随后沿同样格式整理。本轮用户进一步确认原幅值完整指标、真实采样间隔及参照旧保存/可视化频率，已落实到v2配置；以下继续保留具体差异。没有执行200轮训练。

## 这次保留了什么

参数依据是对应正式 `best.pt` 的内嵌配置，DnCNN另核旁配置；不会把旧best所在epoch当成总训练轮数，也不会把smoke的小模型当正式模型。

| 配置 | 网络结构依据 | 高斯SNR / seed | 训练轮数 / batch | 推理batch |
| --- | --- | --- | --- | --- |
| [segc3_unet.yaml](segc3_unet.yaml) | base32 / depth4 | 5 dB / 42 | 200 / 192 | 192 |
| [segc3_res_unet.yaml](segc3_res_unet.yaml) | base32 / depth4 | 5 dB / 42 | 200 / 320 | 320 |
| [segc3_atten_unet.yaml](segc3_atten_unet.yaml) | base32 / depth4 | 5 dB / 42 | 200 / 360 | 360 |
| [segc3_unet_plusplus.yaml](segc3_unet_plusplus.yaml) | base32 / depth4 | 5 dB / 42 | 200 / 192 | 192 |
| [segc3_dncnn.yaml](segc3_dncnn.yaml) | base64 / depth17 / kernel3 | 5 dB / 42 | 200 / 16 | 16 |
| [segc3_scrn.yaml](segc3_scrn.yaml) | dim64 / config=[1,1,1,1,1] / resolution128 | 5 dB / 42 | 200 / 38 | 38 |
| [segc3_fbresnet.yaml](segc3_fbresnet.yaml) | base64 / 8残差块；训练和推理feedback均关闭 | 5 dB / 42 | 200 / 16 | 16 |
| [segc3_ffcnn.yaml](segc3_ffcnn.yaml) | base64 / depth17 / downscale2 / noise_level0.1 | 5 dB / 42 | 200 / 16 | 16 |
| [segc3_ddpm.yaml](segc3_ddpm.yaml) | base64 / channel_mults=[1,2,4,8] / time_emb256 | 0 dB / 42 | 200 / 100 | 100 |

全部保留旧MSE、AdamW（lr=1e-4、weight_decay=1e-5）、余弦调度（200轮、min_lr=1e-6）、梯度裁剪1.0。batch限制均为null，每轮覆盖全部训练patch，验证轮覆盖全部验证patch。普通输出监督为clean；DnCNN内部已经相减，不再额外减一次。DDPM的MSE监督扩散eps，best用采样clean重建MSE。

数据仍是 `SEG_45Shot_shots1-9.sgy`，201道×625样点的道集，按原FFID划分7/1/1，128×256 patch、stride64×128。DDPM保留1000扩散步、beta1e-4→0.02、验证10步/推理100步DDIM、eta0。表中SNR是观测噪声条件；FFCNN的noise_level0.1是模型内部条件图，二者不能混为同一参数。

## 不同之处逐项列出

| 项目 | 旧实验 | 这批新配置 / 新入口 | 影响及确认状态 |
| --- | --- | --- | --- |
| 归一化与加噪 | clean按自身max_abs归一化，再加噪 | 原幅值clean加噪，再按含噪input的max_abs同时缩放input/target | 网络看到的尺度不同；已在上一轮准确解释，用户表示可接受这类流程差异 |
| 观测噪声随机数 | seed42对全来源数组连续抽样，再划分 | 逐道集/阶段/步骤确定随机序列，refresh=fixed跨轮固定 | 同SNR但具体噪声不逐点相同；用户已表示不要求对齐 |
| 训练shuffle | 单进程DataLoader使用全局CPU随机状态；DDP另有sampler | 独立generator，每轮seed+epoch | batch顺序不同；用户已表示不要求对齐 |
| 验证频率 | 普通每轮；DDPM每5轮及末轮 | 六类正式配置统一每10轮及末轮 | 用户已确认；best候选时机、DDPM随机状态消耗与旧流程不同 |
| 指标种类 | SNR、PSNR、SSIM、MAE、MSE、RMSE，另有能量/频带指标 | waveform_full输出MSE、MAE、SNR、PSNR及EB-WSE/FB-FRE，共24个数值列，并保留输入/预测/差值 | **用户确认**。SSIM/RMSE未列入新要求，不添加；频带参考能量占比作为诊断字段保留 |
| 指标域 | 旧随机噪声推理在clean归一化域评价 | 全部在恢复、拼接后原幅值计算；逐道集等权汇总，PSNR峰值取当前clean道集max_abs | **用户确认**。不输出第二套clean归一化指标；MSE/MAE不可直接与旧报告混比 |
| 推理拼接和逆归一化 | 旧重推理使用float32拼接，再恢复原幅值；普通旧指标还对输入/参考作重叠重建 | 日常路径默认先逐patch逆变换，再float64拼接，参考取完整原始clean | 处理/舍入不同；道集max_abs共享尺度时数学可交换，浮点结果未必逐位相同。此差异明确保留供判断 |
| 推理组batch | 选定旧记录按整个测试集的patch连续组batch | 日常test/predict按道集处理patch，最大batch数值保留表中值 | batch边界不同；DDPM还会改变采样随机数分配，100并不表示每批都有100个patch |
| 模型保存 | 每20轮及末轮定期checkpoint，并保存best | 已支持每20完整轮及末轮；best每次验证改善立即保存，周期文件旁保留对应.best.pt | 保存频率已补齐。零基文件名第20轮为epoch_0019.pt；普通支持续训，DDPM仍不支持 |
| 日志与图像 | 旧训练loss记batch均值，定期验证/绘图；普通循环还可计算训练集评价 | 新loss按有效总体汇总；每10轮训练/验证整集原幅值监控，每5轮曲线和随机验证patch四联图；结束刷新曲线，推理最多5集图 | 保存/出图频率按用户要求；loss归约差异保留。监控隔离RNG且额外计算，best仍按原验证loss |
| 采样及GPU执行 | 旧DDPM deterministic=false时显式启用cuDNN benchmark；可视化也有随机调用 | 新入口没有该配置开关，不复刻旧附加随机消耗；单卡执行 | 不保证内核选择、随机轨迹或性能一致；完整DDP不在本批能力内 |
| 频率参数 | 原文件8 ms，旧频带评价使用2 ms；频带按全测试clean统一估计 | 正式评价读取真实dt_seconds（此源8 ms），每个clean道集确定频带，input/pred共用 | 原幅值评价协议另标v1，正式实验名v2；逐集Hz范围保留，低/中/高频汇总表示相对频段。旧replay保留2 ms且不覆盖旧结果 |
| 配置/路径/权重封装 | type/params与旧输出路径、旧checkpoint容器 | name/params；runtime单独绑定路径；新checkpoint保存处理状态 | 使用接口变化，用户不用填SHA。新训练配置不会自动把任意旧best.pt转换成新容器 |

本轮在明确授权下有限扩展共享评价、输出和保存，完整参数由schema维护；9配置的模型、batch、训练预算、loss、optimizer、scheduler、数据处理与DDPM采样参数均逐项保持。旧无新字段配置解析身份不变。DDPM续训仍为未实现项，未伪造配置支持。

## 旧参数还能不能推理

这9份文件主要用于从头训练及之后的新权重test/predict。旧权重另用[现有入口](../reproduction/random_noise/README.md)：8普通＋DDPM已有完整推理证据；本轮新增[DnCNN历史配方](../reproduction/random_noise/segc3_dncnn.yaml)，实际201集/3711项对照通过。

本次按9份新配置构造原尺寸模型，全部旧权重strict加载通过，验证了网络参数没有被smoke缩小。它不代表允许将旧容器直接交给普通 `seismic-predict`，也不代表原归一化状态可用新配置猜测替换。

## 本次验证范围

- 9份配置经各自resolver展开，200轮/原batch/原网络/优化器/调度参数程序化比对通过；9份正式历史权重严格加载通过。
- DnCNN与DDPM分别从公开配置派生本机验证副本，只改为1轮、batch2、2个训练batch/1个验证batch及不绘图；保留原网络、128×256、AdamW/余弦、DDPM验证10步/推理100步。各完成2次更新、一个完整真实201×625道集synthetic测试、一个外部input-only预测；输出有限、覆盖完整，原幅值MSE/MAE独立重算一致，无标签评价not_applicable。
- 公开配置保留200轮与原batch，未执行完整预算或验证每种大batch的训练显存；短验证不构成收敛/效果结论。
- 文档schema/生成参数索引和教程链接9项检查通过（6.15秒），生成器只同步三份Markdown中的实例链接；原314个普通非Markdown冻结文件保持，未删除或修改既有YAML。
- 最终438个变更文档本地链接存在，源HDF5大小/修改时间/inode不变，旧库Git干净，diff检查通过；清理候选的字面及动态引用另存本机yaml_consumers.json。
- 本机证据 `.local/audits/random_noise_configs_20261103/`；短运行 `.local/runs/random_noise_config_checks_20261103/`，不入Git。检查脚本最初把5.0拼进权重目录名、误读DDPM配置位置及误以为特殊artifacts也有metrics_status字段，均在审计脚本修正；DDPM实际train/test/predict已成功，改从metrics.json核验，无修改生产实现或重复重训。

旧材料与此前逐网络结果见任务审计（维护资料不随本仓库分发）。科学差异与目录整理分别审阅；后续配置清理已按统一清单（维护资料不随本仓库分发）执行，未改变本页科学设置。

## v2新增验收

DnCNN和DDPM用原网络真实GPU各完成2轮（每轮1个训练batch、1个验证batch），开启每轮监控、max_gathers=1、周期2及最多1张推理图；各做1个完整201×625真实道集synthetic test及input-only预测。4个原幅值scalar独立重算通过，24指标/8 ms/四联图/曲线/CSV/周期checkpoint均存在，无标签不评分。当时v2正式配置为200轮/原batch/5轮全量监控；当前v3改为10轮验证及全量指标监控，5轮出图；短运行不证明收敛效果或原batch显存通过。详细验证与边界见本轮报告（维护资料不随本仓库分发）。

跨实验汇总补充：普通8模型可用seismic-collect读取新指标及协议身份；DDPM的特殊实验格式尚未进入该收集器，需查看该次运行的metrics.json/metrics.csv，本轮未扩展特殊收集生命周期。

2026-11-04统一说明：正式配置显式`validation_interval: 10`，末轮额外验证；未验证轮不写validation loss、不更新best，scheduler仍每轮推进。支持的整集指标监控为每10轮及末轮，图片、曲线和checkpoint周期独立。首次验证前周期权重的best_epoch=-1，不产生尚不存在的.best.pt伴随文件；普通续训支持这种早期权重。旧小例子不填该字段，继续每轮验证。
