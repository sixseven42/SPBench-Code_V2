# 单变量条件 DDPM

本目录实现独立的时间步采样、扩散加噪、噪声预测训练与反向采样。已覆盖随机噪声首批，并迁移已有T02_comp混叠实验；不是普通监督网络直接预测 clean，也不是双变量面波 DDPM。数据导入、划分、归一化、patch、恢复、评价和 HDF5 继续调用普通库，不修改普通注册表或训练器。

## 文件归属与接口

| 文件 | 职责与公共接口 |
| --- | --- |
| config.py | `resolve_config(config, *, runtime=None)`接受 YAML 路径/dict，返回共享 ResolvedConfig；`build_model(block)`构造独立注册的 ddpm |
| models.py | `ConditionalDDPMUNet(x,t)`预测扩散噪声；`DDPMNoiseScheduler`拥有正向加噪和修复后的 DDPM/DDIM 反向公式；不负责数据恢复 |
| sampling.py | `build_schedule(params,state=None)`严格核对四项状态；`Sampler(model,schedule,params,validation=False)`提供公共前向所需的 `forward(x)` |
| lifecycle.py | `validate_batch(batch)`拒绝不完整结构/标签；`noise_step(...)`执行一次可选更新；`run_epoch(...)`分别执行噪声预测或采样重建，复用公共 LossDefinition/LossAccumulator |
| training.py | `train(config, *, runtime)`返回 RunResult；`load_checkpoint(path)`严格验证独立权重，不能续训 |
| prediction.py | `predict(checkpoint,source, *,runtime)`全外部预测；`evaluate_test(checkpoint, *,preparation,manifest=None,source=None,runtime)`测试入口，source/manifest 恰选一个 |
| protocol.py / blending_protocol.py / replay.py | 固定随机噪声和混叠的修复后历史协议；`load_selected(checkpoint, *,protocol="seg45")`严格加载旧模型和扩散状态，`replay(checkpoint,source,frozen_record, *,runtime,protocol="seg45")`重新推理并比较历史科学字段 |
| blending.py | 混叠历史summary/CSV布局适配与固定材料校验；科学计算复用公共评价组件，接口与失败行为见下方S2b说明 |
| parameters.py / parameters.md | 从可执行 schema 生成/校验完整参数表，不独立维护默认值 |
| 上级 data.py / execution.py / prediction.py | 与 Pix2Pix 实际共用的数据准备、设备检查和预测编排，不拥有 DDPM 数学 |

统一 CLI 只解析/分派；四个动作均显式加 `--method ddpm`，不加时仍为 Pix2Pix。日常调用只填文件路径和参数，不填写 SHA。

## 配置、字段与形状

独立身份为 `seismic-special-ddpm-experiment/schema_version=1`，模型 `ddpm`、训练器 `ddpm`、扩散组件 `linear_ddpm`。完整类型、必填、默认、约束、说明见[参数表](parameters.md)。`loss`作用于预测扩散噪声与新生成的标准高斯噪声；`reconstruction_loss`作用于采样 clean 与 clean 真值，两者不能混淆。首批配方均为 MSE；支持公共 target-only、无辅助输出依赖的 LossDefinition，具体数值域约束仍由原损失验证。优化器与学习率调度器同样复用公共注册。

| 字段/状态 | shape / dtype | 阶段与语义 |
| --- | --- | --- |
| input | 原始 `[trace,time]` float32；batch `[B,1,H,W]` float32 | 条件观测；可含已声明的输入缺道 |
| target | 同 input | train/validation 的完整 clean 真值，不是观测噪声；predict 不要求 |
| structural / label_validity | 与 batch 同形状的 bool | 必须全部有效；结构补齐或缺标签报错，不跳过或自定义 masked diffusion |
| t | `[B]` int64 | 每批先均匀采样时间步，然后采样扩散噪声 |
| x_t / eps | `[B,1,H,W]` float32 | 从归一化 clean 加扩散噪声得到 x_t；模型输入拼接为 `[B,2,H,W]` |
| 模型输出 | `[B,1,H,W]` float32 | 训练时是 eps；反向采样循环结束后得到网络域 clean |
| diffusion_state | 四个长度 T 的 float32 Tensor | betas、alphas、alphas_cumprod、alphas_cumprod_prev；配置从 float64 构造后转 float32，重载要求逐项精确相同 |
| pipeline_states | NormalizationState 字典 | 只在 train 总体拟合；推理加载冻结全局状态，局部状态仍按当前 input 计算 |
| 最终预测 | 原道集 `[trace,time]`，默认公共 float64 拼接 | 先逐 patch 逆归一化，再拼接；保存位置、采样、覆盖与有效性，原幅值独立评价 |

首批模型适配限定单通道条件和 clean，要求 `model_input=field_mapping(x=input)`、`model_output=tensor`、signal 恢复且不相减。宽度必须满足各编码/解码 GroupNorm 和注意力 head 的整除约束；patch 须满足 batch=1 时瓶颈 GroupNorm 的有效值要求。模型保留旧上采样、skip 顺序，不用“更标准”的 U-Net 替代已训练结构。

## 训练与采样规则

训练每批按 `t → eps → x_t → 模型预测 eps → loss → backward/clip/optimizer` 执行。验证完整跑两遍（均受显式 batch 上限约束）：先得到 validation_noise，再从随机 x_T 采样 clean，得到 validation_reconstruction。best 只看后者的公共分项归约值；默认 MSE 等于固定 patch 几何下按样本加权的重建误差。另记 `batch_mean_objective`保留噪声预测的旧批均值口径，不声称新训练随机轨迹与旧训练相同。

`num_timesteps`定义线性 beta 调度。非 null 的 steps 使用旧规则 `stride=max(1,T//steps)`，从 T−1 倒序，因此实际次数不一定等于请求次数，例如 T=8、steps=3 会执行 4 步；steps超过T时仍执行T步。两端beta各自在(0,1)即可，线性递减也不被人为禁止。`use_ddim=false`时两个 steps 必须为 null；null 总是完整 DDPM posterior 链。修复后 DDIM 最后一步使用 `t_prev=-1, alpha_bar=1`。eta=0 仍有随机初始 x_T；推理 seed、设备、成员顺序、batch 大小都影响结果。日常预测在模型 strict 加载后按 diffusion.seed 重置随机流，按道集组 batch；历史使用固定跨道集 batch100，二者是不同协议。

独立权重 `seismic-special-ddpm-checkpoint/version=1`保存 model、diffusion_state、optimizer、scheduler、config/config_id、pipeline_states、split_identity、epoch/best_epoch/best_loss/history、CPU/Python/CUDA RNG。完整键集见 training.CHECKPOINT_KEYS；保存这些状态用于审计，不表示已支持 resume。容器、配置身份、模型键/shape、调度数值或拟合状态缺失/漂移均拒绝；普通/Pix2Pix/任意历史容器不能互换。首批仅单进程，拒绝 resume 与已初始化的多进程 DDP。

## 最小与真实例子

```python
from seismic_special.ddpm.training import train
from seismic_special.ddpm.prediction import evaluate_test, predict
run = train("configs/special/ddpm_random_noise.yaml",
            runtime={"sources": {"prepared": "seg45.h5"}, "output_dir": "new-train"})
tested = evaluate_test(run.artifacts["checkpoint"], preparation="synthetic",
                       manifest=run.artifacts["split_manifest"],
                       runtime={"output_dir": "new-test"})
external = predict(run.artifacts["checkpoint"], "new-input-only.h5",
                   runtime={"output_dir": "new-predict"})
```

真实配方是 SEG45、FFID 7/1/1、固定 SNR0 合成观测，input 拥有 gather/max_abs 尺度，target 共享，clean 作为原幅值独立参考。配方两次更新、一个验证 batch、完整测试201集，推理10步只是连接验证，不是150轮历史训练或效果保证。[用户命令](../../../configs/special/README.md#ddpm随机噪声压制)说明机器路径绑定。

CPU 最小例子可将 split 改为 sequential/counts=[2,1,1]；四个24×24 clean 道集须具有内容身份（推荐通过普通导入入口），patch=16×16/stride8，base_channels=8/channel_mults=[1,2]/time_emb_dim=16，T=8/eval_steps=2/inference_steps=3。可执行完整例子见 tests/special/test_ddpm.py；其中隐藏训练文件后，在新进程对纯 input 文件预测，并核对重复采样完全相同。无标签预测的指标为 not_applicable；测试要求独立 clean。

## 历史范围与来源

模型/调度数学迁入旧库 commit `2a8525bf4de3ade09f79825c08f50877028055ec` 的 `model/common/ddpm.py`，只移除旧 registry 依赖并格式化；训练顺序核对 `engine/special_workflows/ddpm/contract.py`。原源与旧库根没有独立许可证，本批为用户本地迁移，不编造授权或发布。方法背景为 Ho et al., DDPM（https://arxiv.org/abs/2006.11239）及 Song et al., DDIM（https://arxiv.org/abs/2010.02502）。

只纳入正式 `gaussian_snr0_seed42/best.pt`、epoch149。六键旧容器 model 原样 strict，四项调度精确核对；内嵌 config 与相邻文件一致。原始 `SEG_45Shot_shots1-9.sgy` 导入完整1809集后，test为1407…1607/FFID37。参考逐集 max_abs 后 PCG64/seed42 加 SNR0 噪声，128×256/overlap.5、跨道集batch100、100步DDIM/eta0。原文件实际 dt=.008，旧频带评价 dt=.002，分开保存。

与普通 U-Net 的历史评价细节不同：DDPM 只对预测做 float32 overlap 拼接；noisy 和 clean 原归一化数组直接评价。新组件复用公共准备、前向队列、恢复和评价；不导入旧库执行流程。冻结基准来自旧 `results/reproduction/full/runs/random-noise-attenuation/ddpm/gaussian_snr0_seed42/metrics_summary.json`，只有汇总，没有逐集 CSV/波形。先校验原文件身份，再在新目录生成仅去掉 inference_time_seconds 的对照副本；全部科学叶值使用既有容差，不能宣称逐点波形或早期未修复采样器指标复现。

## 扩展与验证

- 新条件网络：在本方法 registry 注册唯一 schema/构造器，验证时间条件签名、输出、GroupNorm/attention 形状、strict 状态；不向普通 registry 注入特殊模型。
- 新损失：优先在公共 owner 复用 target-only LossDefinition，测试有限目标、梯度、分项总体；需要辅助变量或新科学域时先确认合同，不在 runner 猜含义。
- 新扩散调度/采样算法：新增显式配置身份和完整状态校验、单步/全链数学测试；不能静默替换已训练调度或回退未修复末步。
- 新数据/评价：继续组合公共 Pipeline/测试/解释器，不按任务复制循环；缺失真值、masked diffusion、双变量面波或 AVO 不由本批自动支持。

```bash
PYTHONPATH=src SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/special
PYTHONPATH=src .venv/bin/python -m seismic_special.ddpm.parameters --check
PYTHONPATH=src .venv/bin/python -m seismic_special train --help
```

验收证据与失败记录见S2报告（维护资料不随本仓库分发）。流程成功、历史汇总指标通过与模型效果是不同结论。

## S2b：已有混叠DDPM实验

本批迁移旧库已有的`T02_comp_seed42`，不新增科学任务组合。对应正式权重epoch149、旧infer.py运行记录exit_code=0、完整43集汇总和两份逐集CSV均存在。网络、调度、loss训练顺序、训练器与日常预测器复用本目录；新增`blending_protocol.py`固定该材料，`blending.py`仅转换历史指标/CSV布局，科学计算由公共`evaluation.blending_replay`完成。

新增公共选择参数`protocol`由replay.REPLAY_SELECTION_SCHEMA唯一拥有，并进入[生成参数表](parameters.md)：`seg45`为原默认，`t02_comp`为混叠。`load_selected(checkpoint, *,protocol="seg45")`和`replay(checkpoint,source,frozen_record, *,runtime,protocol="seg45")`保留原调用兼容。CLI仅replay接受`--protocol t02_comp`，且须`--method ddpm`；Pix2Pix指定该参数报错。权重不会按文件名自动切换协议。

混叠源为`T02_pseudo_deblended_common_receiver_comp.sgy`与`T02_forwarding_acoustic_common_receiver.sgy`已有配对；完整386集、每集270×2000、float32、dt=.002。一个集为一个共接收点，FFID为1…270；按旧顺序train0…299、validation300…342、test343…385。input=observed，原target=clean；新配置roles.target和roles.clean都映射原target，只有target副本随input缩放，clean保留独立原幅值参考。不额外合成观测噪声；训练内部的扩散加噪仍保留。

公共[混叠连接配置](../../../configs/special/ddpm_blending.yaml)只把预算缩成两次更新、一个验证batch，原拓扑/完整标签保持，使用AdamW lr=.0001/weight_decay=.00001、cosine/t_max200/min_lr=.000001、grad_clip1。验证和新权重测试10步DDIM、日常batch12；仅验证连接，不是新增效果实验或旧训练轨迹复现。原幅值测试43集/2580patch，纯input外部predict仍不依赖训练源；有标签外部test使用existing且不重新划分。

历史replay则固定跨集batch100/100步DDIM/seed42，只拼接prediction，input/reference直接在输入拥有的逐集max_abs域评价，保留SafeSNR阈值1e-8及误差功率下限1e-12。旧summary中的`restored`只是归一化denoised指标的副本，并非原幅值指标；本库如实保留这个旧字段含义，不能拿它与日常原幅值测试混比。

`blending.evaluate(inputs,predictions,references,params)`接受同形float32 `[gather,trace,time]`，返回旧summary和从0编号的共享rows。`validate_frozen(path,params)`要求summary旁存在两份固定CSV且全部hash一致。`compare(summary,rows,path,params,output_dir)`先核对gather_idx=343…385、sample_idx=0…42、sample_kind=gather、sample_id=343…385和完整列/行，再在新输出目录转换为公共比较器布局，原数字文本不改。summary科学字段精确比较，CSV沿公共相对/绝对容差及显示末位半单位；排除纯运行时间，任一身份或数值超差均失败。旧文件不修改，无冻结完整波形不宣称逐点一致。

新实验/data准备与状态/逆处理合同沿前文；新增历史协议仅填明确材料和适配，不能复制训练或采样循环。命令、机器路径绑定与完整例子见[用户说明](../../../configs/special/README.md#ddpm混叠压制已有实验)。验证新增`tests/special/test_ddpm_blending.py`，同时保留S1/S2及普通回归；证据见S2b报告（维护资料不随本仓库分发）。

S3共用编排补充：本方法training.py仍保留train/load_checkpoint/CHECKPOINT_KEYS接口，执行主体提取到上级diffusion_training，由显式函数和原checkpoint_format绑定。原模型、schedule、noise_step/run_epoch、配置、权重格式和预测采样不变；双变量方法有自己的数学与配置，不能用本方法权重替换。共用层说明见[特殊包导航](../README.md#双变量面波与共用编排)。


## 定期保存与原幅值训练监控

可选trainer.params.checkpoint_interval和outputs.params.training_monitor复用[普通共享合同](../../seismic/training/README.md#可选定期保存及原幅值监控)。monitor_predictor由本方法显式绑定Sampler(validation=True)，按eval_sample_steps生成clean预测，再交公共恢复/评价。每次验证改善立即更新best，定期/末轮保存epoch及当时best伴随文件；仍明确拒绝resume。没有training_monitor的旧配方不增加监控或改变解析身份。

正式随机噪声例子[segc3_ddpm.yaml](../../../configs/random_noise/segc3_ddpm.yaml)每5轮全量原幅值监控，训练eps/验证clean网络域loss仍单列。短验证使用max_gathers=1并记录，不代替完整200轮效果验收。新增输出参数表由parameters.py生成。验证tests/workflow/test_training_monitor.py及tests/special/test_ddpm.py。

`trainer.params.validation_interval`可选正整数，省略每轮验证，正式配置为10；每N轮及末轮执行，未验证轮省略日志对应字段、不更新best，scheduler照常推进。DDPM的noise和reconstruction验证同时按此频率执行；Pix2Pix两scheduler均每轮推进。保存和图像周期独立；本方法仍不支持resume。定义由共享TRAINER_SCHEMA拥有，参数表从schema生成。验证见`tests/workflow/test_validation_interval.py`。
