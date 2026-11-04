# 双变量面波 DDPM

本方法迁移旧库 `ground_roll_attenuation` 的 `ddpm_unet`：同时扩散、预测和采样干净信号与面波两个分量。它与单变量条件 DDPM 的网络、三个调度状态及每步方差不同，独立放在本目录。普通数据、划分、归一化、patch、恢复、评价和输出继续共享；本方法不拥有普通训练器，不包含 Physics joint、DCMSA、AVO、续训或完整DDP。

## 文件、公共接口与注册名

| 文件 | 职责与接口 |
| --- | --- |
| config.py | 唯一方法schema与独立registry；`resolve_config(config, *,runtime=None)`返回ResolvedConfig，`build_model(block)`构造双变量网络 |
| models.py | `DDPMUNet(x,t)`预测两路扩散噪声；`DDPMNoiseScheduler`实现双变量加噪、DDPM与DDIM采样和三个状态 |
| sampling.py | `build_schedule(params,state=None)`精确核对状态；`Sampler(model,schedule,params,validation=False)`只返回采样clean，包装公共forward接口 |
| lifecycle.py | `validate_batch`核完整有效patch；`noise_step`执行双分量目标及一次可选更新；`run_epoch`汇总训练/噪声验证/重建验证 |
| training.py | `train(config, *,runtime)`与`load_checkpoint(path)`绑定共用扩散训练编排和本方法严格容器 |
| prediction.py | `predict(checkpoint,source, *,runtime)`；`evaluate_test(checkpoint, *,preparation,manifest=None,source=None,runtime)`，复用上级预测编排 |
| protocol.py / replay.py | 固定已有level1.0_seed42材料；`load_selected(checkpoint)`严格加载；`replay(checkpoint,source,frozen_record, *,runtime)`重推理并比较；`PatchResidual`保留旧patch内相减 |
| parameters.py / parameters.md | 从schema生成/校验全参数表，不能独立修改默认值 |
| 上级共享模块 | data/execution/prediction拥有通用准备/设备/预测；diffusion_training拥有训练和容器编排；paired_replay拥有配对历史输出/比较编排 |

实验格式 `seismic-special-ground-roll-ddpm-experiment/schema_version=1`；方法/模型/训练器名 `ground_roll_ddpm`，扩散组件名 `ground_roll_ddpm_linear`。CLI四个动作显式 `--method ground_roll_ddpm`；默认仍为Pix2Pix，单变量仍用ddpm。参数完整类型、必填、默认、约束和说明见[生成参数表](parameters.md)，公共组件沿原schema，日常用户不填SHA。

## 字段、形状与科学含义

| 字段/状态 | shape / dtype | 阶段与含义 |
| --- | --- | --- |
| input | 来源`[trace,time]` float32；batch `[B,1,H,W]` float32 | 含面波的观测条件；允许已声明观测缺道，但数据值与标签需有效 |
| target | 同input | 完整面波真值，meaning=noise；不是clean或扩散噪声 |
| clean | 来源`[trace,time]` float32 | 独立原幅值评价参考；不参与归一化尺度拟合。已有相加配对可明确构造input−target |
| structural / label_validity | 与batch波形同形 bool | 训练/验证均须完整有效；缺标签或补齐点报错，不跳过或自定义masked diffusion |
| x_0 / z_0 | `[B,1,H,W]` float32 | x_0=input−target；z_0=target，均在声明的网络域 |
| t / eps_signal / eps_ground_roll | t为`[B]` int64，eps同波形 | 每批按t→eps_signal→eps_ground_roll固定顺序抽样 |
| 模型输入/输出 | `[B,3,H,W]`→`[B,2,H,W]` float32 | 输入拼接条件、x_t、z_t；输出两路人工扩散噪声预测 |
| diffusion_state | 三个长度T的float32 Tensor | betas/alphas/alphas_cumprod；不能用单变量的四键调度状态替代 |
| pipeline_states | NormalizationState字典 | global只用train输入拟合，预测冻结重用；gather/patch由当前输入计算 |
| 最终预测 | 原道集`[trace,time]`，公共float64拼接 | 原幅值clean；位置、采样、覆盖与有效性保存到HDF5 |

原目标为 `loss(eps_signal_pred,eps_signal) + loss(eps_ground_roll_pred,eps_ground_roll)`，首批为两路L1之和。loss可组合公共target-only且无辅助输出依赖的LossDefinition；不能把两路拼起来求一个均值，后者会少一倍。日志用signal/ground_roll前缀分别汇总实际元素/样本总体，再相加；另保留batch_mean_objective。验证噪声损失与采样clean重建分别报告，best只看后者，首批为MSE。不会承诺新训练随机轨迹与旧100轮训练相同。

输入与noise须处于可相减的共同域；配方由input拥有gather/max_abs状态，二者共享尺度。clean不缩放。日常采样直接返回clean，使用restore_field=input、kind=residual、subtract_from_input=false：先逐patch逆尺度再拼接，不把已经是clean的预测再从input相减。residual表示平移已被input−noise抵消，不表示输出一定是噪声；无平移的max_abs也允许等价signal恢复。带平移的归一化必须使用residual恢复，不能把input均值加回clean差值。

## 采样、状态和失败行为

保留原双变量网络的bilinear上采样、skip顺序、GroupNorm与瓶颈注意力。通道固定3→2；宽度满足GroupNorm和四head整除，最小patch需使batch1时瓶颈每组有多个值。网络构造参数`attn_resolutions`在旧实现未使用，不作为可配置行为发布。

线性beta由float64构造再保存float32；DDPM每步sigma=sqrt(beta_t)，与单变量posterior方差不同。DDIM最终t_prev=−1、alpha_bar=1；两路初始随机变量顺序和eta>0时两次随机抽样保留。steps非null时stride=max(1,T//steps)，实际步数可能不同；steps>T仍合法。null执行原完整DDPM链，use_ddim=false时两steps都应为null。eta沿旧公式接受非负值（含大于1的值），保留原方向系数clamp，不额外截断eta。eta0仍有随机初始值，种子、设备、batch组成与成员顺序都属于复现条件。

新权重格式 `seismic-special-ground-roll-ddpm-checkpoint/version=1`，保存完整config/config_id、model、三项diffusion_state、optimizer/scheduler、pipeline_states、split_identity、epoch/best/history及CPU/Python/CUDA随机状态；完整键集为training.CHECKPOINT_KEYS。严格检查容器、配置身份、模型键/shape和调度值，缺全局拟合状态报错。历史六键权重只走固定replay，不与新权重/单变量/Pix2Pix容器混用。保存优化器/RNG不意味着支持resume，首批只支持单进程。

## 最小与真实例子

```python
from seismic_special.ground_roll_ddpm.training import train
from seismic_special.ground_roll_ddpm.prediction import evaluate_test, predict
run = train("configs/special/ground_roll_ddpm.yaml",
            runtime={"sources": {"prepared": "prepared_ground_roll.h5"},
                     "output_dir": "dual-train", "device": "cuda"})
test = evaluate_test(run.artifacts["checkpoint"], preparation="existing",
                     manifest=run.artifacts["split_manifest"],
                     runtime={"output_dir": "dual-test", "device": "cuda"})
external = predict(run.artifacts["checkpoint"], "input-only.h5",
                   runtime={"output_dir": "dual-predict", "device": "cuda"})
```

真实配方见[配置与用户命令](../../../configs/special/README.md#双变量面波ddpm)：1809个201×625道集、FFID顺序7/1/1划分，128×256/50% overlap；base64、五级[1,2,4,8,8]、T1000。Adam lr1e−4、cosine t_max100/min_lr1e−6、grad_clip1，两次更新与一个验证batch，验证20步、测试10步/batch12。短训练只验证连接，不是新增科学实验或效果承诺。

CPU最小例子：四个24×32完整input/noise/clean道集，sequential/counts=[2,1,1]，base8/channel_mults=[1,2]/time_emb_dim16，T8、eval2/inference3，patch16×16/stride8。可执行例子见tests/special/test_ground_roll_ddpm.py；包含隐藏训练源后的新进程纯输入预测，以及不划分的全外部成对test。无标签输出metrics=not_applicable。

## 历史依据与兼容

数学来源为旧库commit `2a8525bf4de3ade09f79825c08f50877028055ec` 的 `model/ground_roll_attenuation/ddpm.py`；移除旧registry依赖、无用局部变量并格式化，不改网络/采样数学。训练顺序核对 `engine/special_workflows/ground_roll_attenuation/ddpm/contract.py`。旧文件及根目录没有独立许可证，本批为本地迁移，不编造授权或发布。背景：Ho et al. DDPM（https://arxiv.org/abs/2006.11239），Song et al. DDIM（https://arxiv.org/abs/2010.02502）。

正式level1.0_seed42/best.pt为epoch99、六键容器、168模型状态键、50,611,714参数；内嵌与旁config相同，三个调度状态精确核验。历史基准来自旧results/reinference_20261013/eval/ground_roll/records_corrected/denoise_ddpm_base0_level1.0_seed42.json，records原件相同，旧日志和test_set/权重链接提供来源。旧compat矩阵称“无冻结记录”不覆盖这些实际存在的评价材料；本批以逐项证据为准。

该批评价使用输入拥有的逐集max_abs、测试1608…1808/FFID13、跨集batch32、20步DDIM/eta0、模型加载后seed0，并保留DataLoader的一次CPU随机抽样。它不是训练seed42/batch110，也不是旧独立infer默认10步。每patch先input−sampled_clean转成残差，float32 overlap拼接残差后再由完整input相减；这与直接拼接clean可能有浮点差别，不能替换。输入和参考直接评价，原始dt=.008、旧频带评价dt=.002分开记录。

只用新组件重推理并对照冻结JSON全部科学/身份字段；无冻结全量预测数组，不能称旧新逐点一致。旧库、权重、来源和结果只读。科学修正需要新的显式协议，不放宽容差掩盖差异。

## 扩展与验证

- 新网络：在本方法registry注册唯一schema，明确三输入/两噪声输出及时间条件，核对strict状态、梯度、最小patch和组归一化约束。
- 新目标：复用公共LossDefinition，检查两路各自目标/梯度/总体与权重；新辅助变量或masked diffusion须先明确科学合同。
- 新调度/采样：新显式组件和状态身份，单步与完整双链、随机消耗顺序分别对照；不改变已有算法。
- 新数据/评价：组合公共导入/Pipeline/测试/解释器；外部input-only不依赖训练源，独立参考不得从预测构造。新增历史条件先核真实材料，不按权重目录名猜协议。

```bash
PYTHONPATH=src SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/special
PYTHONPATH=src .venv/bin/python -m seismic_special.ground_roll_ddpm.parameters --check
PYTHONPATH=src .venv/bin/python -m seismic_special train --help
```

实现、测试与历史结果按当前计划（维护资料不随本仓库分发）和S3验收报告（维护资料不随本仓库分发）分别记录；流程成功不能替代效果或历史指标验收。


共享扩散保存支持显式checkpoint_interval（末轮仍保存、best立即更新）；未配置时保持每轮。训练监控training_monitor尚未绑定本方法，schema明确不接受；不因共享schema扩展而默默忽略。普通/特殊预测共享comparison_layout及metrics.csv。

`trainer.params.validation_interval`可选正整数，省略每轮验证，正式配置为10；每N轮及末轮执行，未验证轮省略日志对应字段、不更新best，scheduler照常推进。DDPM的noise和reconstruction验证同时按此频率执行；Pix2Pix两scheduler均每轮推进。保存和图像周期独立；本方法仍不支持resume。定义由共享TRAINER_SCHEMA拥有，参数表从schema生成。验证见`tests/workflow/test_validation_interval.py`。
