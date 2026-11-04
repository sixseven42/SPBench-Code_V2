# 随机噪声压制实验配置

正式使用从下面的 `segc3_*.yaml` 选择。每份配置包含原尺寸网络、200轮训练预算、完整训练/验证集及测试/推理设置；机器路径单独填写。目标是用新框架完成旧实验的主要功能，不保证重训得到旧权重或旧指标。

**先看[与旧实验的差异表](CONFIG_DIFFERENCES.md)**，新日常评价已包含原幅值MSE、MAE、SNR、PSNR与能量/频带指标，真实dt来自数据元信息。配置清理已执行，旧→新路径见统一清单（维护资料不随本仓库分发）。六类任务现有正式配置及验收状态见总索引（维护资料不随本仓库分发）。

## 选择实验

| 配置 | 网络 | 训练batch | 观测高斯噪声 | 执行入口 |
| --- | --- | --- | --- | --- |
| [segc3_unet.yaml](segc3_unet.yaml) | U-Net | 192 | 5 dB | seismic-train |
| [segc3_res_unet.yaml](segc3_res_unet.yaml) | ResUNet | 320 | 5 dB | seismic-train |
| [segc3_atten_unet.yaml](segc3_atten_unet.yaml) | Attention U-Net | 360 | 5 dB | seismic-train |
| [segc3_unet_plusplus.yaml](segc3_unet_plusplus.yaml) | UNet++ | 192 | 5 dB | seismic-train |
| [segc3_dncnn.yaml](segc3_dncnn.yaml) | DnCNN | 16 | 5 dB | seismic-train |
| [segc3_scrn.yaml](segc3_scrn.yaml) | SCRN | 38 | 5 dB | seismic-train |
| [segc3_fbresnet.yaml](segc3_fbresnet.yaml) | FBResNet | 16 | 5 dB | seismic-train |
| [segc3_ffcnn.yaml](segc3_ffcnn.yaml) | FFCNN | 16 | 5 dB | seismic-train |
| [segc3_ddpm.yaml](segc3_ddpm.yaml) | 条件DDPM | 100 | 0 dB | python -m seismic_special train --method ddpm |

所有实验seed42、MSE、AdamW lr1e-4/weight_decay1e-5、cosine 200轮/min_lr1e-6、grad_clip1。网络参数、损失、优化器、调度器分别在配置中声明，普通模型使用共享训练器；DDPM的配置也按任务放在这里，实现仍归独立特殊方法。历史batch较大，实际训练需要足够显存；修改batch需在实验配置中显式记录，不由程序暗中缩小。

## 数据与运行步骤

来源为 `SEG_45Shot_shots1-9.sgy`。按[导入示例](../reproduction/random_noise/import_seg45.example.yaml)准备HDF5，保存原始clean字段、ffid与真实8 ms采样间隔。每集201道×625样点，总1809集；train/validation/test为1407/201/201集。配置内的炮组索引绑定该文件首次出现顺序，不能套用到任意新训练数据。

流水线为：完整clean道集 → 固定高斯噪声构造input → 复制clean为监督target → 按input的max_abs同时缩放input/target → 切128×256、stride64×128的patch。clean保留为独立原幅值评价参考；噪声跨训练轮次不变，验证/test按各自阶段固定。推理已有外部input时不重复加噪、不要求clean标签。

安装设备匹配的PyTorch和 `python -m pip install -e '.[train]'`（包含分带评价所需SciPy），SCRN另需 `.[scrn]`。例如将以下机器设置保存到自己的 `train-runtime.yaml`，填写真实路径：

```yaml
sources:
  prepared: /data/seg45.h5
output_dir: /runs/segc3_dncnn
device: cuda
num_workers: 4
num_threads: 2
cache_bytes: 67108864
```

`prepared`对应配置中的source_alias；output_dir必须是新目录。参数类型、默认和约束见[配置参数表](../../src/seismic/config/README.md)，无需填写SHA。测试和预测分别另建runtime，仅需新output_dir、device及资源字段；不要复用训练输出目录。

**普通网络：训练 → 测试 → 外部预测**

```bash
seismic-train configs/random_noise/segc3_dncnn.yaml --runtime train-runtime.yaml
seismic-test /runs/segc3_dncnn/best.pt \
  --manifest /runs/segc3_dncnn/split_manifest.json \
  --preparation synthetic --runtime test-runtime.yaml
seismic-predict /runs/segc3_dncnn/best.pt /data/external_input.h5 \
  --runtime predict-runtime.yaml
```

其他普通网络替换训练配置及对应运行路径即可。test依据训练清单选择全部测试集并生成固定测试噪声；外部predict处理输入中的所有道集，不重新划分。外部HDF5字段为input、含义observed，形状为 `[trace,time]`；没有clean时可以预测，评价状态为not_applicable。新权重保存完整处理配置，不需要另外传一个infer科学YAML。

**DDPM：相同数据入口，独立执行命令**

```bash
python -m seismic_special train --method ddpm \
  --config configs/random_noise/segc3_ddpm.yaml --runtime train-runtime.yaml
python -m seismic_special test --method ddpm \
  --checkpoint /runs/segc3_ddpm/best.pt \
  --manifest /runs/segc3_ddpm/split_manifest.json \
  --preparation synthetic --runtime test-runtime.yaml
python -m seismic_special predict --method ddpm \
  --checkpoint /runs/segc3_ddpm/best.pt --source /data/external_input.h5 \
  --runtime predict-runtime.yaml
```

运行DDPM前将train-runtime.output_dir改成对应新目录。验证采样10步、推理100步DDIM，训练与验证使用完整标签patch；正式v3每10轮及末轮验证，best按采样clean重建MSE，暂不支持续训。损失和采样参数含义见[DDPM说明与参数表](../../src/seismic_special/ddpm/README.md)。

训练目录保存resolved_config、split_manifest、history、epoch权重及best。test/predict输出原幅值predictions.h5、metrics.json与最多5张图；先按patch逆处理再拼接。非法参数、缺来源、旧容器传入日常入口、形状/标签不满足、已有输出目录会报错，不自动猜测修正。

## 使用旧权重与扩展实验

旧权重使用[历史推理入口](../reproduction/random_noise/README.md)，不能直接把旧best.pt当作这些新配置训练出的权重。8普通＋DDPM均已有旧权重完整对照证据；DnCNN入口已于2026-11-04补齐，201测试道集、3711项比较通过。上述9份正式配置均可构造匹配旧参数尺寸的网络，这与旧checkpoint容器能否直接被日常入口读取是两件事。

新增本任务实验时，复制对应正式配置并修改experiment.name及具体条件；模型、损失、处理和训练参数分别按[模型](../../src/seismic/models/README.md)、[处理](../../src/seismic/processing/README.md)、[训练](../../src/seismic/training/README.md)的schema设置。新增组件需先注册及验证，不复制训练脚本；其他任务的处理、目标与划分不能仅改task名称就假定正确。正式配置验证结果和未执行预算见[差异说明](CONFIG_DIFFERENCES.md)。

## v2评价、权重和图像去哪看

训练目录：best.pt随验证改善更新；每20轮及最后一轮写epoch_XXXX.pt及同名.best.pt伴随文件。history.json保留训练网络域loss及每10轮/末轮的原幅值train/validation指标和逐集结果；loss_curve.png、metrics_curve.png每5轮及末轮刷新，visualizations/epoch_XXXX.png为随机验证patch四联图。四图依次为输入、预测、clean、预测−clean残差。正式max_gathers=null监控全部train/validation集，会增加推理时间；短调试可显式限集，不能当完整评价。

测试/预测目录：predictions.h5保存全部原幅值预测；metrics.json含逐道集及等权汇总，metrics.csv含预测、input_和delta_指标列；最多5张gather_XXXXX.png。无clean仍预测并画输入/预测，不生成假指标。分带定义、PSNR峰值、非有限值及缺采样信息规则见[评价模块](../../src/seismic/evaluation/README.md#原幅值完整评价-waveform_full)。旧结果与历史replay协议保留；新指标不直接当作旧数值复现。

## 小数据教学与测试

通用smoke_unet/smoke_dncnn已按清单（维护资料不随本仓库分发）删除。首次运行请使用[教学完整配置](../../examples/tutorial/experiment.yaml)和[快速运行](../../docs/quickstart.md)；它们提供可生成的数据与命令，不要求使用真实SEG45划分。

六份L1组件小配置及synthetic_gather已迁入`tests/fixtures/configs/random_noise/`，供下面的开发回归说明使用。正式实验仍选择本页上方9份segc3配置；不要将测试的两次更新当作训练预算。

## 整道集合成噪声配方

测试目录的synthetic_gather.yaml是训练/外部预测模板，默认评价target；最小clean-only来源没有已保存的原幅值target，不能直接把该权重用于test并期望自动找到clean。完整训练→测试请使用[显式clean参考教学配置](../../examples/tutorial/random_noise.yaml)与[六任务教程](../../docs/tasks.md)。在建立新实验时明确evaluation的params.reference_field；已有checkpoint不支持静默修改科学配置。


synthetic_gather.yaml在读取的clean完整道集上加高斯噪声，copy构造clean监督，再用含噪input的max_abs同时归一化input/target、切patch，公共U-Net训练2轮。只为有界流程示例，SNR5/seed42不是框架默认或历史复现声明。默认refresh=fixed跨轮固定；改kind=poisson选择泊松，显式改refresh=per_epoch才逐轮生成；两种模式验证/测试始终固定，predict不加噪。

准备包含至少4个clean道集的NPY（[gather,trace,time]），最小公开API导入：

```python
from seismic.api import import_data
import_data({
    "sources": {"clean": {"path": "/path/to/clean.npy", "format": "npy", "meaning": "clean"}},
    "primary_source": "clean", "organization": {"name": "array", "params": {}},
    "output": "/path/to/clean.h5",
})
```

将runtime.sources.prepared指向该HDF5，output_dir指向未存在目录：

```bash
seismic-train tests/fixtures/configs/random_noise/synthetic_gather.yaml --runtime /path/to/runtime.yaml
seismic-predict /path/to/run/best.pt /path/to/observed-input.h5 --runtime /path/to/predict-runtime.yaml
```

外部HDF5提供已有input波形，clean可缺失。推理沿用权重绑定的处理配置，不因训练合成就要求新数据有参考标签。若训练预测noise，将target.kind设residual并加input: input，task.target_meaning/output_meaning均设noise，inference.kind设direct_noise（相减在归一化之前）；希望最终输出clean时再显式配置subtract_from_input。

三范围选择：gather按当前加噪input算统计；patch先切片再算每块input统计；global在两种噪声模式下均只拟合训练成员并冻结；per_epoch使用第0轮对应的加噪input，保存fit_epoch=0，之后不随噪声重生成重新拟合。fixed保持原身份；不从clean或验证数据计算归一化统计。完整参数来源及扩展/失败规则见processing/README.md。验证命令`.venv/bin/python -m pytest -q tests/processing/test_synthetic_noise.py tests/test_docs.py`。

## C1：ResUNet、Attention UNet、UNet++与L1

新增smoke_res_unet_l1.yaml、smoke_atten_unet_l1.yaml、smoke_unet_plusplus_l1.yaml。数据合同与smoke_unet一致：四个已有input/target配对道集、2/1/1划分、gather/max_abs、16×16/stride8、base2/depth2；使用L1(mean)/AdamW、1轮最多2训练batch/1验证batch。配置只组合共享组件，不拥有独立训练或推理循环。

```bash
seismic-train tests/fixtures/configs/random_noise/smoke_res_unet_l1.yaml --runtime train-runtime.yaml
seismic-test TRAIN/best.pt --manifest TRAIN/split_manifest.json --preparation existing --runtime test-runtime.yaml
seismic-predict TRAIN/best.pt NEW_INPUT.h5 --runtime predict-runtime.yaml
```

runtime.sources.prepared绑定原配对HDF5；每个运行使用不同新output_dir。另两个网络替换配置文件即可。输入/目标含义仍为observed/clean；无标签外部预测只需input。参数与shape、约束、注册名、逆恢复及扩展说明见[模型](../../src/seismic/models/README.md)与[训练](../../src/seismic/training/README.md)，不在本配置另设默认。未支持的L1归约、非法尺寸或权重不匹配明确失败；首批不翻译旧容器或初至专用head。

验证：`.venv/bin/python -m pytest -q tests/workflow/test_c1_workflow.py tests/test_docs.py`，含原test/无源新进程预测及连续两轮与1+续训精确一致。真实clean合成/noise目标/插值配方另见[validation](../validation/README.md)。短训练仅验流程。

## C2a普通网络小例子

smoke_fbresnet_l1.yaml、smoke_ffcnn_l1.yaml、smoke_scrn_l1.yaml都是已有input/target配对、gather max_abs、L1与共享监督训练器的小配方；train输入仍为四道集标准HDF5。SCRN需安装scrn额外依赖，唯一输入关键字为x0；其他模型为x。使用与上面相同的train/predict/test命令，替换配置即可；无标签predict只需input，训练来源可以离线。构造器参数、反馈/固定噪声级含义见[模型文档](../../src/seismic/models/README.md)，真实源完整测试模板在[validation](../validation/README.md)。

## SEGC3首组正式训练：U-Net直接恢复clean

面向使用者的完整步骤、参数差异和图像见[SEG C3 50轮教程](../../docs/examples/segc3_random_noise.md)。本页保留配置说明；教程不要求读取内部报告。

[segc3_unet_clean_gather.yaml](segc3_unet_clean_gather.yaml)是50个完整轮次的正式实验配置，区别于本目录的短流程例子。输入为已核验SEG45/SEGC3 clean来源：1809个201×625道集；按FFID数值排序，1/2/3/10/13/34/35训练（1407集）、36验证（201集）、37测试（201集）。配置中的组索引绑定该来源的首次出现顺序，不能原样用于任意新文件；组织、来源和索引映射见[真实验证说明](../validation/README.md)。

| 组件/参数 | 本实验取值与含义 |
| --- | --- |
| experiment.seed | 42，控制初始化及各轮确定性shuffle |
| add_noise | 整道集Gaussian 5dB、seed42、refresh=fixed，训练/验证/test固定重建；predict不加噪，不另存整份含噪数组 |
| target / task | copy clean，模型直接输出clean；输入噪声和训练种子各自显式保存 |
| normalize | gather/max_abs，统计由含噪input拥有，input/target共享同一尺度 |
| patchify | trace×time=128×256、stride64×128，边界贴合；每集12块，全训练16884块，验证/test各2412块 |
| unet | 单通道输入/输出，base_channels=32、depth=4，共7762465参数 |
| mse | 网络归一化域MSE；有效总体沿共享训练合同 |
| adamw | lr=0.001、weight_decay=0，其他参数沿schema默认并保存到解析配置 |
| scheduler | none，固定学习率 |
| supervised | epochs=50、batch_size=32、shuffle=true；max_train_batches/max_validation_batches=null，每轮完整528训练batch、76验证batch |
| inference | batch_size=32，restore_field=target、kind=signal；默认逐patch反归一化后拼接 |
| evaluation | 独立原幅值clean参考，MSE/MAE/SNR；逐道集计算并等道集平均 |
| outputs | HDF5完整预测/覆盖/有效性，最多3张标准图；显示缩放不改变数值 |

参数类型、默认、约束由[配置](../../src/seismic/config/README.md)、[处理](../../src/seismic/processing/README.md)、[模型](../../src/seismic/models/README.md)、[训练](../../src/seismic/training/README.md)、[推理](../../src/seismic/inference/README.md)及[评价](../../src/seismic/evaluation/README.md)的schema/生成表定义。此表只说明本配方取值，不新增组件默认。

机器runtime与科学配置分开：train-runtime.yaml绑定sources.prepared为上述clean HDF5，output_dir为新训练目录。单卡CUDA环境可设device=cuda、num_workers=2、cache_bytes=268435456、num_threads=2。test-runtime.yaml使用独立新输出目录及device=cuda。GPU环境须能导入本库；已安装环境可用seismic-*，仅有依赖的源码环境可从库根执行：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/train.py \
  configs/random_noise/segc3_unet_clean_gather.yaml --runtime /path/to/train-runtime.yaml
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/test.py \
  /path/to/train/best.pt --manifest /path/to/train/split_manifest.json \
  --preparation synthetic --runtime /path/to/test-runtime.yaml
```

python必须指向装有CUDA PyTorch的解释器；CPU虚拟环境不因机器有GPU而自动具备CUDA。运行前检查所选GPU可用，资源配置和数据/权重/结果不入Git。共享训练每轮保存epoch_XXXX.pt及history.json，best.pt按完整验证集网络域loss最低选择；末轮权重路径由artifacts.json.last_checkpoint给出。测试只在训练完成并选定最佳权重后运行，不以test选轮次或超参数。

该实验具有新的科学身份，不承诺旧训练轨迹或旧指标复现。50轮是已批准预算；最终报告如实区分训练完成、验证曲线趋势、测试效果和泛化限制。配置/引用检查命令：`.venv/bin/python -m pytest -q tests/test_docs.py tests/test_guides.py::test_component_selection_fragments_resolve`。实际执行结果另存报告，不把短例子验证当正式训练完成。

本配方已完成50完整轮次及201道集test；SNR均值4.99908→16.52926 dB，但1507中间道集存在有效信号削弱。配置可执行与保真效果分开判断；完整结果、权重路径与限制见正式实验报告（维护资料不随本仓库分发）。
