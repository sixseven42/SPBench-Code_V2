# 随机噪声压制：复现旧实验

这里集中放这一个任务的操作步骤和运行清单。执行使用新框架，不调用旧推理脚本；旧库只提供权重对应的历史结果。先看本次逐网络结果与训练差距（维护资料不随本仓库分发）。

## 包含哪些网络

当前已接入范围有9种：U-Net、ResUNet、Attention U-Net、UNet++、DnCNN、SCRN、FBResNet、FFCNN、DDPM。前8种是普通监督网络，DDPM需要扩散采样。

- 7个普通网络已有完整历史推理配置，见下面的批量清单。
- DDPM使用已有独立 `replay --method ddpm --protocol seg45` 入口。
- DnCNN已有正式旧权重，已在新模型中严格加载成功；现已新增[segc3_dncnn.yaml](segc3_dncnn.yaml)，201集/3711项历史对照通过；既有7模型批量清单保持，DnCNN可用下面单次命令。

本目录不提供“完整旧训练已复刻”的配置。目前仍有噪声随机序列、训练打乱顺序和DDPM验证频率差距，不能只把smoke轮数改成200就当复现。

## 旧流程是什么

1. 读取 `SEG_45Shot_shots1-9.sgy`，每201道组成一个道集，共1809个，每个形状为201道×625样点。
2. 每个干净道集除以自身最大绝对值，再用seed42生成高斯噪声。普通网络选5 dB，DDPM选0 dB。
3. 按炮号分成7炮训练、1炮验证、1炮测试，再切128道×256样点、50%重叠的小块。具体炮号与原始存储位置见审计报告。
4. 普通网络学习含噪→干净信号，MSE损失，AdamW，计划200轮，以验证损失选best。DDPM学习扩散噪声，通过反向采样恢复干净信号。
5. 独立旧推理先选测试炮，再重新seed42生成测试噪声；加载best，预测并拼回完整道集，在旧归一化域评价。这个噪声流不同于训练时先对全来源加噪后取测试集。

新历史推理入口保留第5步的处理及评价方式，输出另提供恢复原幅值的HDF5。**旧指标不能直接与日常新训练的原幅值指标混比。**

## 文件怎样组织

| 文件 | 用途 |
| --- | --- |
| [import_seg45.example.yaml](import_seg45.example.yaml) | 原始干净SEG-Y导入，只修改输入和输出路径 |
| [ordinary_predict.yaml](ordinary_predict.yaml) | 顺序运行7个普通网络；引用同目录已验收的科学配置，不复制参数 |
| [ordinary_runtime.example.yaml](ordinary_runtime.example.yaml) | 对应7个权重、HDF5和GPU等机器设置 |
| [ddpm_runtime.example.yaml](ddpm_runtime.example.yaml) | DDPM独立运行的输出路径和设备 |

科学参数继续由同目录 `segc3_*.yaml` 和[DDPM协议](../../../src/seismic_special/ddpm/protocol.py)维护；本目录是任务操作入口。数据、权重、机器私有配置和输出不提交Git，旧路径已按清单（维护资料不随本仓库分发）迁移，原协议和参数保持。

## 怎样运行

以下命令从仓库根目录执行。先安装与设备匹配的PyTorch，再安装项目依赖：`python -m pip install -e '.[replay,scrn]'`。本次通过的环境为Python3.11、PyTorch2.5.1/CUDA12.1、NumPy2.0.1、SciPy1.15.3、A100；跨设备不承诺逐位一致。不能用CPU版PyTorch执行cuda配置。SCRN还使用einops0.8.1、timm1.0.20及匹配的torchvision，详见项目依赖。

**第一步：准备数据。** 复制导入示例到自己的工作目录，修改 `sources.clean.path` 和 `output`，执行：

```bash
seismic-import /work/import_seg45.yaml
```

原始数据已经正确导入时可直接复用HDF5。保留全部1809集、clean字段及ffid，不提前裁成测试集，不改写真实8 ms采样间隔。历史频率指标使用的2 ms另由配方显式记录。导入不保存合成噪声；推理按固定规则生成，并保存准备状态。

**第二步：运行7个普通网络。** 复制runtime示例，填写可读文件路径和新的输出目录：

```bash
seismic-batch configs/reproduction/random_noise/ordinary_predict.yaml \
  --runtime /work/ordinary_runtime.yaml
```

未安装命令时可用 `python scripts/batch.py`。批量入口顺序执行；单张显存充足的GPU即可。本次实际验证使用4张A100分组运行已有单次CLI，并未重复执行整张批量清单；批量配置另经真实路径解析核对。

只跑一个网络也可直接使用已有入口，例如：

```bash
seismic-predict /weights/unet/gaussian_snr5_seed42/best.pt /data/seg45.h5 \
  --compatibility configs/reproduction/random_noise/segc3_unet.yaml \
  --runtime /work/single_runtime.yaml
```

`single_runtime.yaml` 使用DDPM runtime示例相同的四个字段，并填写新的输出目录。各网络必须配对应权重；不要把U-Net配方换成DnCNN权重。这里明确使用U-Net历史batch192版本，不使用旧microbatch4示例。

**第三步：运行DDPM。** 复制DDPM runtime示例并修改输出目录：

```bash
python -m seismic_special replay --method ddpm --protocol seg45 \
  --checkpoint /weights/ddpm/gaussian_snr0_seed42/best.pt \
  --source /data/seg45.h5 \
  --frozen-record /reference/results/reproduction/full/runs/random-noise-attenuation/ddpm/gaussian_snr0_seed42/metrics_summary.json \
  --runtime /work/ddpm_runtime.yaml
```

DDPM固定原batch100、100步DDIM、seed42；它比普通网络慢。上述命令使用旧结果JSON作对照，不执行旧代码。

**第四步：查看结果并对照。** 普通批量结果在 `output_dir/jobs/网络名/attempt-0001/run/`；失败重试会产生新attempt，应从 `state.json` 读取实际成功目录。单次运行直接写到runtime指定目录。

- `predictions.h5`：201个测试道集，原幅值预测；每集二维 `[trace,time]`，float32，附覆盖与有效性。
- `metrics_summary.json`：旧归一化域汇总指标；普通网络另有 `metrics_per_shot.csv`。
- 普通网络的 `gather_01407.png`：首个测试道集对比图。
- 配置、准备状态及回执：记录实际使用的数据、处理和权重。SHA由程序处理，用户只填路径。
- `comparison.json`：DDPM入口自动生成；普通推理需按[已有对照代码](../README.md)调用 `compare_frozen` 生成。本次审计已完成此步骤，批量推理退出成功本身不代表旧指标已对齐。

普通冻结结果位置为旧库 `results/reinference_20261013/runs/random-noise-attenuation/模型名/gaussian_snr5_seed42/`。U-Net、C1三个网络、C2a三个网络的材料清单分别见审计目录的 baseline_manifest（维护资料不随本仓库分发）、c1_baseline_manifest（维护资料不随本仓库分发）、c2a_baseline_manifest（维护资料不随本仓库分发）。对照时可将其中的 `sha256` 或对应模型的 `files` 传给 `compare_frozen(expected_hashes=...)`，本次已这样核对。

文件不匹配、缺依赖、设备不可用、输出目录已存在会明确报错；不用改seed、batch或放宽比较容差来消除差异。完整字段/默认值由[批量组件](../../../src/seismic/experiments/README.md)、[导入组件](../../../src/seismic/data/importers/README.md)、[普通历史推理](../../../src/seismic/compat/README.md)、[DDPM参数](../../../src/seismic_special/ddpm/parameters.md)拥有，本目录不另设参数定义。

后续补DnCNN应复用公共推理与评价，仅补经核对的历史配方和材料绑定。若修补训练差距，需要先列出具体改动及验证办法，不能在这份运行清单里隐藏行为变化。

配置与文档验证：

```bash
PYTHONPATH=src python -m pytest -q tests/test_docs.py tests/workflow/test_batch.py \
  tests/test_guides.py::test_reference_generated_and_nested_coverage \
  tests/test_guides.py::test_guide_local_links
```

## DnCNN补齐入口（2026-11-04）

同一噪声实验流程，只使用DnCNN对应权重与固定配置：

```bash
seismic-predict /weights/random-noise-attenuation/models/dncnn/gaussian_snr5_seed42/best.pt /data/seg45.h5 \
  --compatibility configs/reproduction/random_noise/segc3_dncnn.yaml \
  --runtime /work/single_runtime.yaml
```

保留base64/depth17、batch16、epoch193、旧clean归一化/测试噪声流/2 ms历史评价。完整201集重新推理通过，结果与新正式训练原幅值评价分开；本轮报告（维护资料不随本仓库分发）列证据。上文7模型批量清单未改，单次DnCNN入口与其并列。

## 本目录科学配方

默认历史U-Net入口是segc3_unet.yaml（跨集batch192）；segc3_unet_microbatch4.yaml单独保留原道集内batch4协议与早期对照记录。两者不能合并，跨设备/批次也不保证逐位相同。其他文件名对应configs/random_noise正式任务目录，但恢复与历史评价仍按各自绑定协议。

| 配方 | 用途 |
| --- | --- |
| [segc3_atten_unet.yaml](segc3_atten_unet.yaml) | 对应网络固定历史权重推理 |
| [segc3_dncnn.yaml](segc3_dncnn.yaml) | 对应网络固定历史权重推理 |
| [segc3_fbresnet.yaml](segc3_fbresnet.yaml) | 对应网络固定历史权重推理 |
| [segc3_ffcnn.yaml](segc3_ffcnn.yaml) | 对应网络固定历史权重推理 |
| [segc3_res_unet.yaml](segc3_res_unet.yaml) | 对应网络固定历史权重推理 |
| [segc3_scrn.yaml](segc3_scrn.yaml) | 对应网络固定历史权重推理 |
| [segc3_unet_microbatch4.yaml](segc3_unet_microbatch4.yaml) | 原microbatch4对照 |
| [segc3_unet.yaml](segc3_unet.yaml) | 对应网络固定历史权重推理 |
| [segc3_unet_plusplus.yaml](segc3_unet_plusplus.yaml) | 对应网络固定历史权重推理 |
