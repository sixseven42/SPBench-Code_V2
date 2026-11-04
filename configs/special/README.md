# 特殊流程配置：Pix2Pix与DDPM

完整预算配置已按所属任务集中：[面波](../ground_roll/README.md#正式实验入口)、[混叠](../blending/README.md#正式实验入口)、[随机噪声](../random_noise/README.md)。本目录原短配置保留供验证；实现仍在独立方法包，不随配置归类移动。旧新差异见总审计（维护资料不随本仓库分发）。

随机噪声DDPM的正式200轮配置现放在所属任务目录：[segc3_ddpm.yaml](../random_noise/segc3_ddpm.yaml)，操作和旧配置差异见[随机噪声说明](../random_noise/README.md)。本目录保留4份短验证配置和2份导入模板，仍用于测试及数据组织；三类所属任务的正式配置已整理，去向见统一清单（维护资料不随本仓库分发）。

普通流程已经验收。本目录是独立扩展，不改普通训练/推理命令与配置。完整组件、字段、形状、失败行为和参数表见[模块说明](../../src/seismic_special/pix2pix/README.md)与[参数表](../../src/seismic_special/pix2pix/parameters.md)。

`pix2pix_ground_roll.yaml`用于真实成对面波数据的有界连接验证：两个训练batch、一个验证batch、一轮；不用于声称100轮历史重训或效果。新实验使用train-only/global/max_abs。普通源格式不变：input为observed、target为noise、clean为独立干净参考，float32 `[trace,time]`，真实例子201×625、dt=.008。clean应在导入准备时明确构造为float32(input−noise)，不能从网络输出构造。

## 逐块说明

| 配置块 | 怎么填写及实际作用 |
| --- | --- |
| experiment | 名称用于阅读；seed42控制初始化与shuffle，不替代处理步骤自己的随机种子 |
| task | name是标识；target_meaning=noise、output_meaning=clean与恢复后相减相配 |
| data.source_alias/roles | prepared在runtime绑定路径；input/target/clean分别映射来源同名字段 |
| data.split | field_group/ffid按旧有序组7/1/1分配；显式0…8是组序号，不是FFID值；此源实际训练FFID1/2/3/6/7/8/11，验证12，测试13 |
| data_pipeline | 先global/max_abs再patch；统计只拟合训练input，apply_to=input,target共享尺度，clean保持独立原幅值；patch128×256、overlap.5，无训练增强 |
| model/discriminator | 固定7层Pix2Pix生成器、4层PatchGAN判别器；单通道；不修改旧网络宽度或BN |
| model_input/model_output | x映射input；G直接返回Tensor |
| loss | pix2pix_adversarial，lambda_l1=100；D/G损失与执行顺序由已确认原公式拥有 |
| optimizer/d_optimizer | 分别作用G/D，均Adam lr=.0002、betas=[.5,.999]；其余默认从原公共schema展开 |
| scheduler/d_scheduler | 两个独立cosine，t_max=100、min_lr=.000001；不是把2次更新当成100轮 |
| trainer | pix2pix_alternating；epochs=1、batch_size=2、max_train_batches=2、max_validation_batches=1；取消有界限制需要明确写null，完整训练预算另定 |
| inference | batch32；restore_field=target、direct_noise、subtract_from_input=true；默认逐patch逆处理后拼接，再与原input相减 |
| evaluation | waveform，reference_field=clean，MSE/MAE/SNR；原幅值、完整测试集、按共享评价器汇总 |
| outputs | hdf5；默认最多一张图，显示色阶不影响科学数组；禁图设max_figures=0 |

机器runtime示例（保存到自己的本机文件，不将机器路径提交）：

```yaml
sources:
  prepared: /absolute/path/paired-with-clean.h5
output_dir: /absolute/path/new-pix2pix-train
device: cuda
num_workers: 0
num_threads: 2
```

CPU可设device=cpu；CUDA使用已分配的可见卡，例如`CUDA_VISIBLE_DEVICES=0`。输出目录必须不存在。runtime不支持resume。

## 日常命令

```bash
PYTHONPATH=src python -m seismic_special train \
  --config configs/special/pix2pix_ground_roll.yaml --runtime /path/train-runtime.yaml

PYTHONPATH=src python -m seismic_special test \
  --checkpoint /path/new-pix2pix-train/best.pt \
  --manifest /path/new-pix2pix-train/split_manifest.json \
  --preparation existing --runtime /path/test-runtime.yaml

PYTHONPATH=src python -m seismic_special predict \
  --checkpoint /path/new-pix2pix-train/best.pt \
  --source /path/new-input-only.h5 --runtime /path/predict-runtime.yaml
```

test/predict的runtime只需新的output_dir和设备参数，不需要训练来源。外部有干净参考的测试把`--manifest`换为`--source new-paired.h5`，对符合原selection的全部新数据推理评价，不再划分或训练。纯输入用predict，不生成无依据的指标。existing消费已固定观测；synthetic复用权重配置中的test阶段退化，不能凭命令自动增加原配置未定义的噪声。

普通用户不填写SHA。新实验保存的config_id用于内部绑定检查，不影响用文件路径运行。

## 所选旧权重复现

```bash
PYTHONPATH=src python -m seismic_special replay \
  --checkpoint /path/model-checkpoints/ground-roll-attenuation/models/pix2pix/level1.0_seed42/best.pt \
  --source /path/geobrain-noise-pair/gathers.h5 \
  --frozen-record /path/records_corrected/denoise_pix2pix_base0_level1.0_seed42.json \
  --runtime /path/replay-runtime.yaml
```

此命令是严格限定的历史协议，源HDF5须保留原SEG-Y来源身份及1809完整道集，不是任意外部预测入口；原input/noise文件名分别为`SEGC3_shots1_9_noisy_1.0.sgy`、`SEGC3_shots1_9_noise_1.0.sgy`。内部PROTOCOL自动校验选定权重/配置/来源/基准，用户只填路径。历史全源归一化、归一化域指标、batch32及dt=.002只用于此入口，日常训练/测试不继承。

本机可复查产物：`.local/runs/special_s1_pix2pix_train`、`special_s1_pix2pix_test`、`special_s1_pix2pix_replay`；runtime和执行日志在`.local/audits/special_s1_20261103`，不入Git。原始权重与结果均保持只读。

验证命令：`PYTHONPATH=src SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/special`；参数表核对：`PYTHONPATH=src .venv/bin/python -m seismic_special.pix2pix.parameters --check`。验收范围和结果见S1报告（维护资料不随本仓库分发）。


## DDPM随机噪声压制

新增[ddpm_random_noise.yaml](ddpm_random_noise.yaml)及[组件说明](../../src/seismic_special/ddpm/README.md)、[完整参数表](../../src/seismic_special/ddpm/parameters.md)。四个动作显式加`--method ddpm`；不加仍为Pix2Pix。

这个配方将完整clean数据按FFID分成7/1/1；对SEG45实际train为1/2/3/10/13/34/35、validation36、test37。固定SNR0、seed42先构造input，再复制clean为target，按input的gather/max_abs共享缩放，最后128×256/stride64×128切patch。训练只有两次更新，验证噪声预测与采样重建各一个batch，最佳权重按采样重建MSE。独立clean字段不归一化，用于测试原幅值评价。

| DDPM配置块 | 用法 |
| --- | --- |
| model | ddpm，默认base64、四级[1,2,4,8]、time256、每级1残差块、注意力；不是普通UNet的参数块 |
| loss | mse，预测人工扩散eps；与观测随机噪声标签不同 |
| reconstruction_loss | mse，采样clean对clean，决定best |
| diffusion | linear_ddpm，T1000、beta .0001→.02、验证/新测试各10步、DDIM eta0；seed42控制独立预测，不能省略批次身份 |
| optimizer/scheduler | Adam lr=.0001，none；公共组件可独立组合 |
| trainer | ddpm，一轮、batch2、2训练batch、1验证batch；是有界连接验证 |
| inference | batch12、signal、restore_field=target；先逆处理再拼接，不做观测相减 |
| evaluation/outputs | clean参考、MSE/MAE/SNR、HDF5和最多一张图；无标签predict不计算指标 |

runtime仍按本页机器示例，sources.prepared绑定导入后的SEG45 HDF5，output_dir每次新建：

```bash
PYTHONPATH=src python -m seismic_special train --method ddpm \
  --config configs/special/ddpm_random_noise.yaml --runtime /path/train-runtime.yaml
PYTHONPATH=src python -m seismic_special test --method ddpm \
  --checkpoint /path/ddpm-train/best.pt --manifest /path/ddpm-train/split_manifest.json \
  --preparation synthetic --runtime /path/test-runtime.yaml
PYTHONPATH=src python -m seismic_special predict --method ddpm \
  --checkpoint /path/ddpm-train/best.pt --source /path/new-input-only.h5 \
  --runtime /path/predict-runtime.yaml
PYTHONPATH=src python -m seismic_special replay --method ddpm \
  --checkpoint /path/model-checkpoints/random-noise-attenuation/models/ddpm/gaussian_snr0_seed42/best.pt \
  --source /path/seg45/source.h5 \
  --frozen-record /path/reproduction/full/runs/random-noise-attenuation/ddpm/gaussian_snr0_seed42/metrics_summary.json \
  --runtime /path/replay-runtime.yaml
```

新外部成对测试用test/source/existing；纯input用predict，不再划分或训练。历史replay固定batch100/100步和修复后DDIM末步，运行种子在模型初始化前设置；日常新权重按配置在加载后设置，成员、尺度和批次协议不同，不能把两类结果混作一次实验。历史只对照汇总科学字段，不宣称旧逐点数组一致。

## DDPM混叠压制已有实验

这里只迁移旧实验`T02_comp_seed42`。新增[import_ddpm_blending.yaml](import_ddpm_blending.yaml)与[ddpm_blending.yaml](ddpm_blending.yaml)；网络、扩散调度和训练/预测器复用已有DDPM。后者是连接验证预算，不代表新增科学实验或效果训练。

数据准备使用公共API，路径留在本机runtime：

```python
from seismic.api import import_data
source = import_data("configs/special/import_ddpm_blending.yaml", runtime={
    "sources": {
        "input": "/data/T02_pseudo_deblended_common_receiver_comp.sgy",
        "target": "/data/T02_forwarding_acoustic_common_receiver.sgy",
    },
    "output": "/data/t02_comp_pair.h5",
})
```

导入参数的类型/默认/约束由[公共导入schema](../../src/seismic/data/importers/README.md)拥有；两份原始文件须明确逐道配对，270道固定一集，保存FFID及震源/接收点X/Y，禁止把共接收点集改为按FFID分炮。模板中的源名可读，用户不填写SHA。

| 配置块 | 本批含义 |
| --- | --- |
| data.roles | input→input、target→target、clean→target；clean用于独立原幅值参考 |
| data.split | 386集按原顺序300/43/43划分 |
| data_pipeline | 按input的gather/max_abs共享缩放target，然后128×256/stride64×128切patch；已有观测不再加噪 |
| model/loss/reconstruction_loss/diffusion | 原单变量DDPM、eps的MSE、采样clean的MSE；T1000，连接验证采样10步 |
| optimizer/scheduler | 原AdamW lr=.0001、weight_decay=.00001；cosine周期200、最低lr=.000001 |
| trainer | 原ddpm，连接验证一轮/batch2/2训练batch/1验证batch，grad_clip1；best仍按采样重建 |
| inference/evaluation | batch12，signal先逆处理再拼接；原幅值clean参考，MSE/MAE/SNR |
| outputs | HDF5及最多一张图；未收敛短训练不作效果结论 |

所有未逐一列出的参数直接按[DDPM完整参数表](../../src/seismic_special/ddpm/parameters.md)解析，科学参数和本机路径/设备仍分开。train runtime绑定sources.prepared为上述HDF5，其他runtime只需新output_dir和设备：

```bash
PYTHONPATH=src python -m seismic_special train --method ddpm \
  --config configs/special/ddpm_blending.yaml --runtime /path/train-runtime.yaml
PYTHONPATH=src python -m seismic_special test --method ddpm \
  --checkpoint /path/train/best.pt --manifest /path/train/split_manifest.json \
  --preparation existing --runtime /path/test-runtime.yaml
PYTHONPATH=src python -m seismic_special predict --method ddpm \
  --checkpoint /path/train/best.pt --source /path/new-input-only.h5 \
  --runtime /path/predict-runtime.yaml
PYTHONPATH=src python -m seismic_special replay --method ddpm --protocol t02_comp \
  --checkpoint /path/model-checkpoints/blending-noise-suppression/models/ddpm/T02_comp_seed42/best.pt \
  --source /data/t02_comp_pair.h5 \
  --frozen-record /path/reproduction/full/runs/blending-noise-suppression/ddpm/T02_comp_seed42/metrics_summary.json \
  --runtime /path/replay-runtime.yaml
```

历史summary旁必须有原metrics_per_gather.csv和metrics_per_sample.csv。协议显式指定`t02_comp`；省略仍是原随机噪声`seg45`，不会根据文件名猜测。历史固定batch100/100步及归一化域旧评价，日常新权重用自身配置；旧restored字段并不表示原幅值。外部有参考时可用test/source/existing，全体新来源不重新划分；无参考用predict。

验证：`PYTHONPATH=src SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/special tests/workflow/test_blending_replay.py`。本机证据在`.local/audits/special_s2b_blending_20261103`；范围与结果见S2b报告（维护资料不随本仓库分发）。

## 双变量面波DDPM

[ground_roll_ddpm.yaml](ground_roll_ddpm.yaml)对应已有level1.0_seed42方法，使用独立`--method ground_roll_ddpm`；网络、完整参数、字段和科学边界见[方法说明](../../src/seismic_special/ground_roll_ddpm/README.md)及[参数表](../../src/seismic_special/ground_roll_ddpm/parameters.md)。普通流程和单变量DDPM命令保持。

数据准备先复制[导入模板](import_ground_roll_ddpm.yaml)，填写自己的input/noise SEG-Y路径及新output路径，用`seismic-import /path/import.yaml`导入201道连续块；FFID只用于之后7/1/1划分。再按[已有input/noise生成clean参考的例子](../ground_roll/README.md)写入新HDF5，或导入自己准备的独立clean参考。本机验证复用已全量核验的`.local/datasets/c2b_ground_roll_20261102/gathers.h5`，没有重复导入或改写原文件。

| 配置块 | 含义和首批设置 |
| --- | --- |
| task/data | target_meaning=noise、output_meaning=clean；input/target/clean明确映射，prepared在runtime绑定。已有配对，不再合成观测噪声 |
| split | 9个FFID组按出现顺序7/1/1；实际训练1/2/3/6/7/8/11、验证12、测试13，分别1407/201/201道集 |
| data_pipeline | input拥有gather/max_abs，apply_to=input,target，clean独立原幅值；128×256/overlap0.5切patch |
| model | ground_roll_ddpm，3输入/2输出，base64、五级[1,2,4,8,8]、time256；不同于单变量模型 |
| loss | l1(mean)，对信号和面波各自人工扩散噪声计算，再将两项相加；不是直接在noise标签上求L1 |
| reconstruction_loss | mse，采样clean对input−target；仅此项选best |
| diffusion | ground_roll_ddpm_linear；T1000、beta0.0001→0.02、eval20步/inference10步、DDIM/eta0、日常采样seed42 |
| optimizer/scheduler | Adam lr0.0001；cosine t_max100/min_lr0.000001，其他默认由公共schema展开 |
| trainer | ground_roll_ddpm；1轮、batch2、最多2训练batch/1验证batch，grad_clip1；只是连接验证预算 |
| inference | batch12，restore_field=input、kind=residual、subtract_from_input=false；先逐patch逆尺度再拼接clean |
| evaluation/outputs | waveform在独立原幅值clean上计算MSE/MAE/SNR；HDF5及默认最多一张图，位置/采样/覆盖一起保存 |

机器配置与上面的runtime格式一致：训练绑定sources.prepared，测试/外部预测只需新output_dir和设备资源。输出目录必须不存在，device只能cpu/cuda，指定卡用CUDA_VISIBLE_DEVICES。所有日常文件均按路径填写，不填SHA。

```bash
PYTHONPATH=src python -m seismic_special train --method ground_roll_ddpm \
  --config configs/special/ground_roll_ddpm.yaml --runtime /path/train-runtime.yaml
PYTHONPATH=src python -m seismic_special test --method ground_roll_ddpm \
  --checkpoint /path/dual-train/best.pt --manifest /path/dual-train/split_manifest.json \
  --preparation existing --runtime /path/test-runtime.yaml
PYTHONPATH=src python -m seismic_special predict --method ground_roll_ddpm \
  --checkpoint /path/dual-train/best.pt --source /path/new-input-only.h5 \
  --runtime /path/predict-runtime.yaml
PYTHONPATH=src python -m seismic_special replay --method ground_roll_ddpm \
  --checkpoint /path/model-checkpoints/ground-roll-attenuation/models/ddpm/level1.0_seed42/best.pt \
  --source /path/prepared_ground_roll.h5 \
  --frozen-record /path/records_corrected/denoise_ddpm_base0_level1.0_seed42.json \
  --runtime /path/replay-runtime.yaml
```

新外部有参考数据把test的manifest换成source，全部有效成员直接评价，不重新划分；纯输入predict不要求target或训练来源。历史replay只接受选定材料，固定batch32、20步、seed0，保留patch残差相减/拼接顺序和旧归一化域评价，不能拿它与新权重10步/原幅值测试直接混比。详情与真实结果见S3报告（维护资料不随本仓库分发）。
