# 混叠压制配置

逐步操作见[本任务完整配置教程](../../docs/examples/t02_mod_blending.md)：每节说明实验选择、执行命令、参数和输出产物。

## 正式实验入口

本轮完整预算配置如下；使用前阅读[旧新差异与待审项](CONFIG_DIFFERENCES.md)。小例子和validation配置继续保留供测试，不作为正式参数依据。

- [t02_mod_unet.yaml](t02_mod_unet.yaml)
- [t02_mod_dncnn.yaml](t02_mod_dncnn.yaml)
- [t02_mod_res_unet.yaml](t02_mod_res_unet.yaml)
- [t02_mod_atten_unet.yaml](t02_mod_atten_unet.yaml)
- [t02_comp_ddpm.yaml](t02_comp_ddpm.yaml)

这五份选定实验均为seed42，四种基础网络使用T02_mod，DDPM使用T02_comp。两种观测不同、clean相同，不能把五份当成仅替换网络的公平比较。其他条件、seed和已发现的网络只记录材料，不自动纳入本次复现。

## 从数据到结果

1. **读取与组织**：读取伪分离混叠SEG-Y和对应干净SEG-Y，按明确的原位置关系导入input/target。每270道组成一个共接收点道集，每道2000个采样点，共386集，实际采样间隔2 ms。同一集接收点不变，FFID依次1—270；这不是一个炮集。
2. **构造样本对**：直接使用已有的混叠观测和干净标签。四基础网络直接学习clean，包括DnCNN，不再从input减一次预测。没有随机观测噪声生成、缺道mask或时间增益。DDPM训练内部另有扩散加噪，不能与观测数据的生成混为一谈。
3. **划分**：按完整共接收点道集的原顺序分为300训练、43验证、43测试；测试为零基343—385。先划分再切patch，不把同一集的重叠patch分到不同集合。
4. **归一化与切块**：每集只从input求max_abs尺度，下限1e-6；input和target共用此尺度。无需训练总体拟合。切128×256、步长64×128，每集60块，训练/验证/测试分别18000/2580/2580块。HDF5中的原幅值target仍作为独立评价参考，预处理只改变读出的训练副本。
5. **模型与训练**：下表均核对历史权重内嵌配置。全部200轮，MSE、AdamW（lr=1e-4、weight_decay=1e-5）、cosine（200轮、最低1e-6）、grad_clip=1；每10轮及末轮验证，按验证损失选best。四基础网络共用普通监督训练器；DDPM有独立噪声预测和反向采样循环，best依据采样重建损失。
6. **推理**：测试读取留出的43集；新外部数据可只含input，不划分、不训练。基础网络直接输出归一化clean；DDPM保留1000步扩散定义、验证10步、推理100步DDIM/eta=0，seed42。日常推理batch与训练batch见表，但按道集组批。
7. **反归一化与拼接**：每个预测patch先乘回对应input尺度，再按原位置做重叠平均，恢复270×2000完整原幅值道集。新流程用float64累计，保留来源位置、覆盖与有效性。
8. **评价与输出**：以原幅值干净target计算MSE、MAE、SNR、PSNR及EB-WSE/FB-FRE，含分带SNR，共24列，另保留input/delta；频率用真实2 ms，逐集等权汇总。保存权重、解析配置、划分、预测HDF5、JSON/CSV、曲线及对比图；每20轮及末轮存周期权重，best改善时即时保存；图/曲线每5轮，整集指标监控每10轮及末轮。

| 网络 | 原结构的主要参数 | 训练/日常推理batch | 观测 |
| --- | --- | --- | --- |
| U-Net | base_channels=32，depth=4 | 360 | T02_mod |
| DnCNN | base_channels=64，depth=17，kernel_size=3 | 142 | T02_mod |
| ResUNet | base_channels=32，depth=4 | 320 | T02_mod |
| Attention U-Net | base_channels=32，depth=4 | 360 | T02_mod |
| DDPM | base=64，channel_mults=[1,2,4,8]，time_emb=256，1个残差块/级，attention开启 | 100 | T02_comp |

四种基础网络的数据、划分、归一化、patch和评价相同，主要差别是网络和batch。DDPM还改变观测来源及训练/采样方法。完整参数、旧新差异和验证边界见[差异表](CONFIG_DIFFERENCES.md)与本轮验收（维护资料不随本仓库分发）。

## 运行命令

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
seismic-train configs/blending/t02_mod_unet.yaml --runtime train-runtime.yaml
seismic-test /runs/experiment/train/best.pt --preparation existing --manifest /runs/experiment/train/split_manifest.json --runtime test-runtime.yaml
seismic-predict /runs/experiment/train/best.pt /data/new_input.h5 --runtime predict-runtime.yaml
```

同目录其他普通网络只替换训练配置；每个实验使用独立输出目录。外部数据不划分、不训练，predict读取权重绑定的处理；这批普通预测只需input（CFunet旧验证例子另需observed）。有标签外部测试可用`seismic-test ... --source /data/new_pair.h5 --preparation existing --runtime test-runtime.yaml`。

**ddpm使用独立入口**（路径换成该实验自己的目录）：

```bash
python -m seismic_special train --method ddpm --config configs/blending/t02_comp_ddpm.yaml --runtime train-runtime.yaml
python -m seismic_special test --method ddpm --checkpoint /runs/experiment/train/best.pt --manifest /runs/experiment/train/split_manifest.json --preparation existing --runtime test-runtime.yaml
python -m seismic_special predict --method ddpm --checkpoint /runs/experiment/train/best.pt --source /data/new_input.h5 --runtime predict-runtime.yaml
```

旧权重推理使用[固定历史入口](../reproduction/README.md)或[特殊replay命令](../special/README.md)，不需要重训，也不能仅换正式YAML路径来读取旧容器。数据字段、导入和失败边界继续见下文；总审计（维护资料不随本仓库分发）区分配置/短闭环/历史证据。

## 既有示例和数据说明

小U-Net教学与批量示例共用`examples/tutorial/blending.yaml`；历史配方在`configs/reproduction/blending/`。 以下保留小数据与组件回归说明，文件短名按上述位置查找；正式实验使用上方完整预算配置。

下文介绍已有共接收点输入/干净信号配对的普通监督配方。输入是伪分离后的混叠观测，target 是干净信号，网络直接输出 clean；不构造随机噪声，不把输出当噪声再相减，不负责采集模拟或AVO；本目录另含上文的独立DDPM正式配置。

| 文件 | 职责 |
| --- | --- |
| import_pair.yaml | 两个 SEG-Y 按原位置配对，每270道一集，保存FFID、震源及接收点原始X/Y |
| ../../examples/tutorial/blending.yaml | 小 U-Net 两次更新，供机械闭环检查 |
| ../validation/c5_blending_unet.yaml | T02_mod 全386集按300/43/43顺序划分；小模型短训练，完整43集测试 |
| ../reproduction/blending/t02_mod_unet.yaml | 正式旧 U-Net32/depth4、epoch195、seed42权重的固定历史推理 |

普通配置使用 seismic-next-experiment/version=1，各组件为 name/params。唯一参数表见[配置](../../src/seismic/config/README.md)、[导入](../../src/seismic/data/importers/README.md)、[处理](../../src/seismic/processing/README.md)、[模型](../../src/seismic/models/README.md)及[训练](../../src/seismic/training/README.md)。本目录不维护第二份参数默认值。

数据字段 input/target 为有限 float32 `[trace,time]`；真实源每集 `[270,2000]`、dt=.002秒。input meaning=observed，target meaning=clean；模型输入输出均为 `[B,1,trace,time]`。FFID在一集内依次1—270，接收点坐标保持常量，因此不能按FFID分炮替代共接收点划分。导入器按显式位置配对；本次真实输入与标签的五类道头及全部数据均已核验。新数据需要自行明确配对关系。

普通真实配方按输入计算每集max_abs/epsilon=1e-6，并把同一尺度用于target；无训练全局拟合状态。先切分完整道集，再归一化并切128×256、stride64×128的patch。推理按当前输入计算局部尺度，先恢复patch幅值再拼接；正式配置使用上述waveform_full，旧小例子仍保留MSE/MAE/SNR。历史配方单独保留先拼接、归一化域旧指标与SafeSNR，不能与普通原幅值结果混比。

运行示例（源路径与输出目录均自行替换，不填写SHA）：

```python
from seismic.api import import_data, train, evaluate_test, predict
source = import_data("configs/blending/import_pair.yaml", runtime={
    "sources": {"input": "/data/T02_pseudo_deblended_common_receiver_mod.sgy",
                "target": "/data/T02_forwarding_acoustic_common_receiver.sgy"},
    "output": "/data/t02_mod_pair.h5",
})
run = train("configs/validation/c5_blending_unet.yaml", runtime={
    "sources": {"prepared": source.dataset.path},
    "output_dir": "/runs/t02-train", "device": "cuda",
})
test = evaluate_test(run.artifacts["checkpoint"], preparation="existing",
    manifest=run.artifacts["split_manifest"],
    runtime={"output_dir": "/runs/t02-test", "device": "cuda"})
external = predict(run.artifacts["checkpoint"], "/data/new_input.h5",
    runtime={"output_dir": "/runs/t02-external", "device": "cuda"})
```

新外部输入只保留input字段也可预测，不划分、不训练、不要求原训练数据；有参考的全外部评价使用共享evaluate_test的source参数。入口与参数见[测试配置](../validation/README.md)。示例训练上限是两次更新，只验证流程，不能当效果训练；长期训练应显式调整epochs和max_train_batches/max_validation_batches。

标签缺失时普通predict仅输出预测且metrics=not_applicable；普通train要求合法监督标签。缺输入、未知参数、损失依赖不满足、错误权重结构或已存在的输出目录均明确失败。特殊方法不通过换task名隐式启用。

扩展：新数据只改导入与runtime绑定；新合法归一化/目标组合通过已有组件配置并验证恢复域；新网络依[模型README](../../src/seismic/models/README.md)注册、定义schema和数值测试；新历史权重先固定完整材料与评价规则，再扩展compat，不能修改现有固定协议或复制训练器。

验证：`.venv/bin/python -m pytest -q tests/workflow/test_c5_workflow.py tests/workflow/test_blending_replay.py`。真实与历史结果见C5验收（维护资料不随本仓库分发）。
