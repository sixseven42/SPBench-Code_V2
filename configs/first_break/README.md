# 初至概率与到时首批配方

逐步操作见[本任务完整配置教程](../../docs/examples/halfmile_first_break.md)：每节说明实验选择、执行命令、参数和输出产物。

## 正式实验入口

本轮完整预算配置如下；使用前阅读[旧新差异与待审项](CONFIG_DIFFERENCES.md)。小例子和validation配置继续保留供测试，不作为正式参数依据。

- [halfmile_unet.yaml](halfmile_unet.yaml)
- [halfmile_res_unet.yaml](halfmile_res_unet.yaml)
- [halfmile_atten_unet.yaml](halfmile_atten_unet.yaml)
- [halfmile_dncnn_seg.yaml](halfmile_dncnn_seg.yaml)
- [halfmile_dsu_net.yaml](halfmile_dsu_net.yaml)
- [halfmile_stunet.yaml](halfmile_stunet.yaml)
- [halfmile_hunet.yaml](halfmile_hunet.yaml)

运行环境先按[安装说明](../../docs/quickstart.md)准备。训练runtime绑定prepared来源，测试和预测各用一个尚不存在的新输出目录：

```yaml
# train-runtime.yaml
sources: {prepared: /data/prepared.h5}
output_dir: /runs/experiment/train
device: cuda
num_threads: 2
```

```yaml
# test-runtime.yaml; predict-runtime.yaml uses /runs/experiment/predict
output_dir: /runs/experiment/test
device: cuda
num_threads: 2
```

```bash
seismic-train configs/first_break/halfmile_unet.yaml --runtime train-runtime.yaml
seismic-test /runs/experiment/train/best.pt --preparation existing --manifest /runs/experiment/train/split_manifest.json --runtime test-runtime.yaml
seismic-predict /runs/experiment/train/best.pt /data/new_input.h5 --runtime predict-runtime.yaml
```

同目录其他普通网络只替换训练配置；每个实验使用独立输出目录。外部数据不划分、不训练，predict读取权重绑定的处理；这批初至预测只需input。有标签外部测试可用`seismic-test ... --source /data/new_pair.h5 --preparation existing --runtime test-runtime.yaml`。

旧权重推理使用[固定历史入口](../reproduction/README.md)，不需要重训，也不能仅换正式YAML路径来读取旧容器。数据字段、导入和失败边界继续见下文；总审计（维护资料不随本仓库分发）区分配置/短闭环/历史证据。

## 从数据到结果

1. **读取与组织**：`Halfmile_valid.sgy`为波形input，`Halfmile_valid_mask.sgy`为二值阶跃target，标签第一次从0变1的位置表示初至。原数据690炮、1,093,842道、每道751点，真实2 ms、t0=0。接收线号全0，按每炮内原始X/Y相邻距离切段，阈值`max(1000,5×非零距离中位数)`；得到5491段，保留原炮、道位置，不跨段切patch。
2. **划分**：seed42随机分配完整炮，552/69/69炮用于训练/验证/测试；对应4394/548/549段。同一炮的所有段进入同一集合，测试109,479道。与选定旧实验划分一致。
3. **处理与切块**：每个完整接收段先以input绝对值99.5百分位对称裁幅，再除以该段裁幅后最大绝对值，epsilon=1e-6。只处理input，target保持0/1；不加噪声、缺道、增益或增强。按道×时间128×512、步长64×256切patch；不足尺寸补齐并独立记录结构有效性，边缘锚定，训练/验证/测试25852/3240/3236块。
4. **训练**：七模型共用普通监督训练器，原模型尺寸见下表。均20轮、batch64、AdamW lr1e-4/wd1e-5、cosine T_max20/min_lr1e-6、梯度裁剪1、seed42。前六使用0.5 BCE+0.5 Dice（smooth1）；HUNet在融合主输出损失上加0.2×五个辅助分支损失之和。每10轮及末轮验证，正式20轮仅第10/20轮比较验证loss选择best。
5. **标签训练边界**：正式v4按用户确认，在切patch之前从完整标签生成损失有效性：仅整道完整全零者不参与训练/验证loss；有初至的道，其初至前全零patch正常参与。原输入/标签不改，已有无效位置不恢复。Halfmile训练78,495条、验证11,343条全零道因此排除，HUNet主/辅助分支共用同一掩码。见[处理合同](../../src/seismic/processing/README.md#初至完整道标签的损失有效性)和验收（维护资料不随本仓库分发）。
6. **推理与拼接**：新权重用普通test/predict，batch64；每块logits先变成概率，再融合为完整段概率，逐道取第一处概率≥0.5的位置。概率不做波形反归一化、不从input相减；保留sample到时和`time=t0+sample×dt`。HUNet只使用融合主输出，辅助分支不独立评分。
7. **评价**：对有完整有效初至真值的道统计检出率、±1/3/5/7/9点命中率，漏检算失败；MAE/RMSE/MBE只统计成功检出道。全零与不完整标签分别计数并排除；总体按有真值道合并计数，不对段简单等权。指标单位为采样点；初至不套波形SNR/PSNR等指标。
8. **输出与新数据**：保存概率HDF5、sample/秒到时、覆盖/有效性/源位置、JSON/CSV和最多5张概率/取点图。六模型每轮存checkpoint，STUNet沿原999999间隔并保证末轮保存，best验证改善立即保存；有loss日志，尚无初至训练图/曲线监控。自己的新数据不划分、不训练，只有input也能预测；局部归一化取当前输入段，有标签时按同一协议评价。

| 网络 / 正式配置 | 保留的旧结构 | 输出与损失 |
| --- | --- | --- |
| [U-Net](halfmile_unet.yaml) | base32、depth4、segmentation_head | 单logits，BCE/Dice |
| [ResUNet](halfmile_res_unet.yaml) | base32、depth4、segmentation_head | 单logits，BCE/Dice |
| [Attention U-Net](halfmile_atten_unet.yaml) | base32、depth4、segmentation_head | 单logits，BCE/Dice |
| [DnCNN-Seg](halfmile_dncnn_seg.yaml) | base64、depth17、kernel3 | 直接输出logits，BCE/Dice；不同于波形DnCNN |
| [DSU-Net](halfmile_dsu_net.yaml) | channels32/64/128/256、kernel3、extension_scope4、pad_multiple8 | 单logits，BCE/Dice |
| [STUNet](halfmile_stunet.yaml) | embed96、patch_size4、depths2/2/6/2、heads3/6/12/24、window7、MLP4、dilations1/2/4/8、DropPath0 | 单logits，BCE/Dice |
| [HUNet](halfmile_hunet.yaml) | base32、depth4、return_sides=true | fused＋5 sides，主损失＋0.2×各side损失 |

上述流程和训练超参基本共用；模型、多输出损失与STUNet保存周期不同。STUNet的patch_size4是网络内部投影尺寸，不是数据patch的128×512。默认qkv_bias=true、drop_rate/attn_drop_rate=0经schema核对；完整参数定义见[模型模块](../../src/seismic/models/first_break/README.md)。

导入使用已有[import_halfmile.yaml](import_halfmile.yaml)。复制到本机文件，填写其中 sources.input.path、sources.target.path 和 output：

```bash
cp configs/first_break/import_halfmile.yaml configs/runtime/first_break-import.local.yaml
# Edit the copied YAML paths before importing.
seismic-import configs/runtime/first_break-import.local.yaml
```

`seismic-import` 直接读取导入 YAML，没有 `--runtime` 参数；训练/测试/预测才使用各自 runtime。完整注释例子见上方教程。

将train runtime的prepared指向上述HDF5即可执行本页训练命令。标签-1不是合法有效值，应先明确转成label validity；不能把新外部数据的全零语义自动解释成已知无初至或标注缺失。七份Halfmile seed42旧权重使用[历史入口](../reproduction/README.md)，完整测试69炮/549段/3236patch；新正式评价与旧patch评价分开。首次逐项审计见任务报告（维护资料不随本仓库分发）；用户随后确认的v4标签修订及重验见标签有效性报告（维护资料不随本仓库分发）。均不代表完成20轮重训。

## 既有示例和数据说明

旧头U-Net教学在`examples/tutorial/first_break.yaml`；其他7份小配置在`tests/fixtures/configs/first_break/`，其中通用smoke_unet不是旧初至头变体。 以下保留小数据与组件回归说明，文件短名按上述位置查找；正式实验使用上方完整预算配置。

测试目录的`smoke_unet.yaml`：使用已有共享U-Net、BCE/Dice、输入道集归一化和共享训练/推理流程，验证概率→到时→评价→HDF5。不是旧初至同名网络变体或历史权重复现，也不是效果训练配方。模型/损失参数见所属README；解释/评价参数分别由inference和evaluation schema生成，目录不建立第二套默认。

输入HDF5含input波形与target二值阶跃标签，均为float32[trace,time]；target meaning必须为first_break_step_mask，input与target逐道逐点对齐。已有validity.target可显式标记无效标签；有效值不能用-1表示ignore。标签不进行幅值归一化。外部预测只需要input，采样dt/t0已知时如实保存。

最小可运行数据例子（创建新目录后执行，产物放忽略的.local）：

```bash
mkdir -p .local/runs/first_break_example
.venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np
from seismic.data import FieldSpec, GatherRecord
from seismic.data.storage import write_dataset
root = Path('.local/runs/first_break_example')
records = []
external = []
for n in (9, 19, 12, 21):
    x = np.random.default_rng(n).normal(size=(n, 32)).astype('float32')
    y = (np.arange(32)[None, :] >= (4 + np.arange(n) % 10)[:, None]).astype('float32')
    sampling = {'dt_seconds': 0.004, 't0_seconds': 0.0}
    spec = FieldSpec(('trace', 'time'), 'observed')
    records.append(GatherRecord({'input': x, 'target': y},
        {'input': spec, 'target': FieldSpec(('trace','time'),'first_break_step_mask')},
        np.arange(n), sampling))
    external.append(GatherRecord({'input': x}, {'input': spec}, np.arange(n), sampling))
write_dataset(root / 'paired.h5', records)
write_dataset(root / 'external.h5', external)
PY
```

写runtime YAML（路径改为本机绝对路径，output_dir必须尚不存在）：

```yaml
sources:
  prepared: /absolute/path/.local/runs/first_break_example/paired.h5
output_dir: /absolute/path/.local/runs/first_break_example/train
device: cpu
```

```bash
.venv/bin/python scripts/train.py tests/fixtures/configs/first_break/smoke_unet.yaml --runtime /path/to/train-runtime.yaml
.venv/bin/python scripts/infer.py /path/to/train/best.pt /path/to/paired.h5 --runtime /path/to/eval-runtime.yaml
.venv/bin/python scripts/infer.py /path/to/train/best.pt /path/to/external.h5 --runtime /path/to/predict-runtime.yaml
```

后两个runtime各自只需新的output_dir及device。真实已配对数据沿用相同命令替换HDF5路径；不从波形伪造真实初至标签。上述随机数据只验证流程，没有初至效果含义。smoke配方使用2/1/1道集划分、最多2训练batch/1验证batch；真实任务需显式设置科学划分及训练规模。

输出predictions.h5包含概率、采样点到时、已知采样信息对应的秒到时、独立coverage/valid及原始道位置；metrics.json/CSV保存逐道集及按有监督道汇总的指标；PNG展示概率和取点。阈值0.5明确写入配方且必填；命中容差1/3/5/7/9个采样点也明确写入。全零/不完整标签不进入到时分母，漏检算命中失败，条件误差配合检出率阅读。

扩展：替换模型遵循models注册；辅助输出走已有ForwardResult；改变输出域选择对应解释组件；改变标签或指标科学含义先定义协议；不复制训练器或推理脚本。归一化输入状态可换为已支持的global/patch配方，标签始终排除apply_to。无标签预测不重新拟合global状态、不读取原训练源。

验证：`SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/workflow/test_inference_contract.py tests/test_docs.py`，包含本配方train/infer CLI实际执行、3范围无源独立预测及旧初至纯数值对照。
