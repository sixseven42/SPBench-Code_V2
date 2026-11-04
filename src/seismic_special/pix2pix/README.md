# Pix2Pix 特殊流程

本目录集中拥有Pix2Pix网络、交替训练、推理和历史复现；统一入口与方法导航由上级包拥有。只单向复用`seismic`的组件，不修改普通注册表、入口、训练器或权重。原有普通实验继续用原命令；本包使用`python -m seismic_special`。安装仍由原有setuptools的src包发现完成，无需改打包定义；源码运行可显式`PYTHONPATH=src`。

## 文件与职责

| 文件 | 职责 | 不负责 |
| --- | --- | --- |
| config.py | 独立schema、模型注册、配置组合与能力校验 | 不读数据、不拟合 |
| models.py | 原Pix2Pix G/D数学与state键 | 不训练、不逆处理 |
| alternating.py | 完整标签检查、D/G交替更新、验证与日志归约 | 不导入数据、不保存模型 |
| training.py | 共享数据/Pipeline的双优化器编排、独立权重 | 不修改普通监督循环，不续训 |
| prediction.py | 绑定特殊权重，调用共享前向/重建/测试准备/评价/输出 | 不重拟合，不训练 |
| protocol.py / replay.py | 一份固定历史合同与八键权重适配 | 不猜其他旧格式，不调用旧代码 |
| ../__main__.py | train/predict/test/replay参数与分发 | 不含科学算法 |
| parameters.py | 从可执行schema生成/核对参数表 | 不另定义默认 |

## 配置与注册名

独立格式`seismic-special-experiment/schema_version=1`；`model=pix2pix_generator`、`discriminator=pix2pix_discriminator`注册在本包自己的REGISTRY。`loss=pix2pix_adversarial`与`trainer=pix2pix_alternating`由独立schema限定。优化器、调度器、输入/输出适配器、处理、划分、评价、恢复仍由普通owner解析。

[完整参数表](parameters.md)由schema生成，包括类型、必填、默认、约束和作用。配置字段相对于普通实验新增`discriminator`、`d_optimizer`、`d_scheduler`；`optimizer/scheduler`作用于G，`d_`作用于D。`lambda_l1=100`是原G损失的L1系数；D真实/伪样本各0.5×BCE，G为BCE+lambda×L1。两个scheduler各在一轮结束步进一次，cosine周期由`t_max`显式给出，不自动等于有界测试轮数。

新训练可选择已有共享处理组件与数据划分，不按任务名称白名单判断。首批网络适配为单通道`x=input`→Tensor；完整且有限的input/target用于判别器和监督。观测缺道可为输入的一部分，结构补齐或无效标签不能用零填充冒充完整真值；遇到无效样本明确报错，不跳过或发明masked GAN。七次下采样要求patch每边至少128且为偶数；训练实际batch的`B×floor(H/128)×floor(W/128)`必须大于1，保留BatchNorm原语义。128×256允许batch1；128×128尾批只有1个样本会失败，应调整batch/几何。

新实验只用train总体拟合global；gather/patch按当前input计算。target共享input尺度，推理复用保存状态。target_meaning与direct_noise/signal及相减语义必须匹配；首批面波配方预测noise，先逐patch逆归一化/拼接，再用原input减去noise，在独立原幅值clean上评价。

## 接口、字段与状态

| 接口 | 参数与返回 |
| --- | --- |
| config.resolve_config(config, *, runtime=None) | YAML路径或dict；runtime资源dict必须有output_dir；返回共享ResolvedConfig(scientific,runtime,config_id)，不支持科学隐式覆盖 |
| config.build_model(block, *, family="model") | name/params；family=model或discriminator；返回nn.Module，默认均1通道 |
| alternating.validate_batch(batch, *, training) | 共享BatchRecord；training必填bool；完整性/形状/有限值/BN条件不符抛ValueError |
| alternating.alternating_step(G,D,x,y,g_optimizer,d_optimizer, *,lambda_l1,grad_clip) | 模型应为train模式；有限float32 `[B,1,H,W]`；两个优化器必填，clip为正数或None；返回d_real/d_fake/g_gan/g_l1/g_total标量dict |
| alternating.run_epoch(G,D,loader,cfg,device, *,optimizers=None,limit=None) | None表示验证，否则按(G,D)优化器顺序；limit为正批数或None；返回values/samples/elements/batches/updates/aggregation/domain |
| training.train(config, *, runtime) | 返回共享RunResult，包含best/last权重、history、split_manifest路径 |
| training.load_checkpoint(path) | 独立严格容器；校验config_id、G/D键和shape、必要状态；返回dict，不恢复训练 |
| prediction.predict(checkpoint,source, *,runtime) | 所有符合selection的外部来源；可无标签；返回RunResult |
| prediction.evaluate_test(checkpoint, *,preparation,manifest=None,source=None,runtime) | preparation=existing/synthetic；manifest与source恰选一个；前者验证原split，后者全部外部来源；要求匹配的独立参考与启用指标 |
| replay.load_selected(checkpoint) | 仅所选历史八键容器，G/D均strict；返回eval前的G模型，不转换或写回历史文件 |
| replay.replay(checkpoint,source,frozen_record, *,runtime) | 三路径；固定历史协议、全201测试与冻结对照；返回RunResult；对照超差保存证据并失败 |

数据使用共享HDF5与FieldSpec。原道集float32 `[trace,time]`，batch变为float32 `[B,1,H,W]`；structural与label_validity为bool同形状。G输出同形状noise/clean；D输入condition/target拼接，输出`[B,1,H',W']` logits。日常恢复默认float64拼接、历史固定协议float32拼接；恢复后PredictionRecord保存原幅值`[trace,time]`、coverage/validity、source_key/source_indices及实际sampling。train/validation读取target；无标签predict不要求target/clean，评价为not_applicable。test必须有独立reference_field，不用预测生成参考。

训练日志各分项按实际样本数汇总；固定patch几何下对应各自元素/判别网格均值，保留分母samples/elements，不能把G/D加总当一种loss。验证保留旧`(input-G(input))`对`(input-target)`的网络域MSE选best；clean监督直接比较G输出与target。有限训练预算会明确写进配置，不代表完整轮次或旧收敛轨迹。

独立权重`seismic-special-checkpoint/version=1`拥有：format/version、config/config_id、model/discriminator、optimizer/d_optimizer、scheduler/d_scheduler、pipeline_states、split_identity、epoch/best_epoch/best_loss/history、torch_rng/python_rng/cuda_rng。pipeline_states由共享NormalizationState保存参数、拟合总体和统计。保存双优化器/RNG是审计需要；首批仍明确拒绝resume与多进程DDP，不推断缺失状态。普通权重加载器拒绝此格式，反向也拒绝。predictions.h5/metrics.json、完整解析配置、成功或失败artifacts均使用公共格式/原子输出；test另存成员与观测身份，图像只用于展示。

## 最小与真实运行

最小API调用：

```python
from seismic_special.pix2pix.training import train
from seismic_special.pix2pix.prediction import evaluate_test, predict
run = train("configs/special/pix2pix_ground_roll.yaml",
            runtime={"sources": {"prepared": "paired.h5"}, "output_dir": "new-train"})
test = evaluate_test(run.artifacts["checkpoint"], preparation="existing",
                     manifest=run.artifacts["split_manifest"], runtime={"output_dir": "new-test"})
external = predict(run.artifacts["checkpoint"], "new-input-only.h5",
                   runtime={"output_dir": "new-predict"})
```

该配方要求真实201道数据的FFID 7/1/1组织；四个小道集示例应显式改为sequential/counts=[2,1,1]，尺寸至少128×256。完整实际配置及机器绑定命令见[配置说明](../../../configs/special/README.md)。旧参数只通过replay使用，日常训练/推理只填路径，不填SHA。

## 历史边界与来源

模型迁入旧库commit `2a8525bf4de3ade09f79825c08f50877028055ec` 的 `model/ground_roll_attenuation/pix2pix.py`，只去掉旧注册依赖并格式化。交替step按`engine/special_workflows/ground_roll_attenuation/pix2pix/contract.py`迁入单进程公式；测试抽取原函数独立对照。保留Isola et al., CVPR 2017引用（https://arxiv.org/abs/1611.07004）。原两个文件及旧库根未附独立许可证，未编造许可授权；本批为用户本地库内部迁移，不发布。

所选正式合成面波level1.0_seed42/best.pt为epoch29，历史八键容器中的model→G、discriminator→D，不改state键/参数。不接受任意历史权重。内嵌config与相邻config精确相同；旧实验名base0521与冻结结果base0按真实记录分别保留。loaded_source/max_abs=1.9999990463256836只用于固定历史协议；模型推理batch32，不能误用训练batch256。依据旧docs/reproduction/README.md中2026-10-13 retained lane说明，非Attention面波模型统一32。评价为归一化clean/pooled，与原幅值日常test分开；实际dt=.008、历史频带dt=.002分别记录。冻结材料没有逐点波形，不承诺逐点一致。

## 扩展与验证

- 新网络：先核对消费接口与权重，在本包REGISTRY注册schema/构造器；若共享当前交替状态机则复用runner，新增数学/shape/strict测试。普通模型仍在普通库接入，不能借特殊包重定义普通注册名。
- 新优化/采样生命周期：先说明与当前不同的状态、依赖、顺序、权重和逆处理合同并确认；新增对应strategy/ schema后由统一入口编排，不能修改冻结普通实现或按任务复制整个算法。
- 新处理/指标：优先使用原owner能力；缺口先提出独立扩展方案，不在特殊runner重写归一化/FFT/指标。
- 新历史协议：独立固定材料、状态/批次/评价身份和比较，不改已有PROTOCOL以掩盖差异。

```bash
PYTHONPATH=src SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/special
PYTHONPATH=src .venv/bin/python -m seismic_special.pix2pix.parameters --check
PYTHONPATH=src .venv/bin/python -m seismic_special --help
```

完整普通回归与冻结检查、真实GPU结果及材料证据由S1报告（维护资料不随本仓库分发）记录。验收分清数学等价、流程成功、历史指标对照与效果，不以短训练说明效果改善。

## 目录整理兼容说明

2026-11-03按用户确认将本方法移入pix2pix子包。Python导入改用`seismic_special.pix2pix.<模块>`，参数表命令改用`python -m seismic_special.pix2pix.parameters --check`；原顶层方法模块不保留转发文件。统一的train/test/predict/replay命令、科学配置、state_dict键和权重格式保持。现有自定义Python脚本须同步导入路径；已保存的新/历史权重无需转换。

## S2共享编排补充

加入DDPM后，数据准备、设备策略和预测编排提取到上级data.py、execution.py、prediction.py；本目录training.py仍拥有原双优化器循环，prediction.py绑定原G。网络、交替更新、配置身份、权重与历史协议保持；原Python公开入口保持。共享编排补齐只有clean、synthetic test时才生成input的准备路径，按普通owner逻辑规划patch，不改变既有面波paired路径。

S3共用编排补充：本方法replay.py保留load_selected/replay，数据核验、残差融合与评价输出主体提取到上级paired_replay。Pix2Pix固定协议、G/D strict读取、patch噪声输出、未额外设置seed的行为保持；共用层说明见[特殊包导航](../README.md#双变量面波与共用编排)，真实全201集回归见S3报告（维护资料不随本仓库分发）。


本方法未实现checkpoint_interval及training_monitor，独立schema明确不接受这两项，避免共享参数被静默忽略；原保存行为不变。预测可显式选择公共comparison_layout=residual，逐道集指标另有公共metrics.csv。

`trainer.params.validation_interval`可选正整数，省略每轮验证，正式配置为10；每N轮及末轮执行，未验证轮省略日志对应字段、不更新best，scheduler照常推进。DDPM的noise和reconstruction验证同时按此频率执行；Pix2Pix两scheduler均每轮推进。保存和图像周期独立；本方法仍不支持resume。定义由共享TRAINER_SCHEMA拥有，参数表从schema生成。验证见`tests/workflow/test_validation_interval.py`。
