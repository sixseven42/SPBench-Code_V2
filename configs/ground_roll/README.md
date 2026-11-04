# 面波普通监督配方

逐步操作见[本任务完整配置教程](../../docs/examples/segc3_ground_roll.md)：每节说明实验选择、执行命令、参数和输出产物。

## 正式实验入口

本轮完整预算配置如下；使用前阅读[旧新差异与待审项](CONFIG_DIFFERENCES.md)。小例子和validation配置继续保留供测试，不作为正式参数依据。

- [segc3_unet_level1.yaml](segc3_unet_level1.yaml)
- [segc3_dncnn_level1.yaml](segc3_dncnn_level1.yaml)
- [segc3_res_unet_level1.yaml](segc3_res_unet_level1.yaml)
- [segc3_atten_unet_level1.yaml](segc3_atten_unet_level1.yaml)
- [segc3_sanet_level1.yaml](segc3_sanet_level1.yaml)
- [segc3_enhanced_atten_unet_level1.yaml](segc3_enhanced_atten_unet_level1.yaml)
- [segc3_pix2pix_level1.yaml](segc3_pix2pix_level1.yaml)
- [segc3_ddpm_level1.yaml](segc3_ddpm_level1.yaml)

本批共8份，均选定SEGC3 level1.0/seed42。四基础与SANet/Enhanced使用普通监督训练器；Pix2Pix和双变量DDPM沿已接入的独立流程。其他强度、seed、field数据和Physics联合方法不因有权重自动纳入本批。

## 从数据到结果

1. **读取与组织**：`SEGC3_shots1_9_noisy_1.0.sgy`为含面波input，`SEGC3_shots1_9_noise_1.0.sgy`为面波target。每201道一集、每道625点，共1809集，真实8 ms；按原顺序保留FFID和道位置。
2. **样本与参考**：直接使用已有input/面波标签，不再随机加噪或构造缺道mask。确认相加关系后，在原幅值生成独立clean=input−target并保存来源；它只供最终评价，不参与归一化拟合。四基础、SANet、Enhanced和Pix2Pix监督面波噪声；双变量DDPM内部同时构造clean与面波两分量，再添加人工扩散噪声。当前配方没有时间增益、裁剪或训练增强。
3. **划分**：按完整FFID组前7/1/1；实际FFID为1/2/3/6/7/8/11训练，12验证，13测试。对应1407/201/201个道集。先分集合再切块，不拆散同一炮的重叠patch。
4. **归一化与patch**：四基础、SANet、Enhanced及Pix2Pix均global max_abs，新框架只用训练input拟合一个尺度，input/面波target共享；推理从checkpoint复用，不能在新测试集重拟合。双变量DDPM用当前input每集max_abs。普通六份分母下限1e-6，两特殊1e-8；独立clean保持原幅值。随后切128×256、stride64×128，每集12块，train/validation/test为16884/2412/2412块。
5. **模型与训练**：下表及差异表逐项来自旧权重内嵌配置，不能把所有非模型参数统一。全部每10轮及末轮验证、按验证损失选best；各自cosine周期等于完整训练预算、最低lr1e-6，clip1。普通六份共享监督训练器。Enhanced保留MSE＋0.001×AFM且要求完整结构/标签；Pix2Pix保留双优化器GAN＋100×L1；双变量DDPM为两路扩散噪声L1之和，按采样clean重建MSE选best，验证/推理20步、采样seed0、初始化seed42。
6. **推理**：留出测试使用FFID13的全部201集；新的纯input文件不划分、不训练。七种噪声预测方法输出归一化面波，双变量DDPM的采样器直接返回归一化clean。日常按道集组patch batch，历史固定入口保留旧跨道集batch和RNG。
7. **反归一化与恢复**：普通/Pix2Pix先逐patch恢复面波幅值，再按位置融合并从原input相减，得到clean；双变量DDPM只逆尺度并拼接clean，不能再减一次。公共拼接用float64，保存原始位置、覆盖和有效性。
8. **评价与保存**：在未被预处理的原幅值clean上计算MSE/MAE/SNR/PSNR及EB-WSE/FB-FRE含分带SNR，共24列，另保留input/delta；真实8 ms、逐道集等权。预测HDF5、指标JSON/CSV和输入/预测/参考/残差图可用；普通六份每20轮/末轮存权重、best即时存、图曲线每5轮、整集指标监控每10轮/末轮。Pix2Pix仍每轮保存；Pix2Pix/双变量DDPM尚无训练监控图，双变量有周期权重和训练日志，测试/预测图均可用。

| 网络 | 主要原模型参数 | 训练轮数/batch | 优化器与学习率 | 日常/历史推理batch |
| --- | --- | --- | --- | --- |
| U-Net | base32、depth4 | 200 / 64 | AdamW，1e-3，wd1e-4 | 32 / 32 |
| DnCNN | base32、depth17、kernel3 | 200 / 128 | AdamW，1e-4，wd1e-5 | 32 / 32 |
| ResUNet | base32、depth4 | 200 / 8 | AdamW，1e-3，wd1e-4 | 32 / 32 |
| Attention U-Net | base32、depth4 | 200 / 16 | AdamW，1e-4，wd1e-5 | 128 / 128 |
| SANet | base32、8块、kernel[3,5,7] | 200 / 64 | AdamW，1e-4，wd1e-5 | 32 / 32 |
| Enhanced Attention U-Net | base32、depth4 | 200 / 80 | Adam，1e-4 | 32 / 32 |
| Pix2Pix | 原1通道生成器及配套判别器 | 100 / 256 | G/D均Adam，2e-4，betas[.5,.999] | 32 / 32 |
| 双变量DDPM | 3输入/2输出、base64、倍率[1,2,4,8,8]、time_emb256 | 100 / 110 | Adam，1e-4 | 32 / 32 |

四基础的数据处理相同，但网络、batch和优化器参数不同；六普通网络之间还存在损失差异。历史推理batch来自实际执行记录，不用训练batch代替。新旧尺度、epsilon、恢复/评价和特殊输出缺口见[差异表](CONFIG_DIFFERENCES.md)，实际覆盖见本轮报告（维护资料不随本仓库分发）。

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
seismic-train configs/ground_roll/segc3_sanet_level1.yaml --runtime train-runtime.yaml
seismic-test /runs/experiment/train/best.pt --preparation existing --manifest /runs/experiment/train/split_manifest.json --runtime test-runtime.yaml
seismic-predict /runs/experiment/train/best.pt /data/new_input.h5 --runtime predict-runtime.yaml
```

同目录其他普通网络只替换训练配置；每个实验使用独立输出目录。外部数据不划分、不训练，predict读取权重绑定的处理；这批普通预测只需input（CFunet旧验证例子另需observed）。有标签外部测试可用`seismic-test ... --source /data/new_pair.h5 --preparation existing --runtime test-runtime.yaml`。

**pix2pix使用独立入口**（路径换成该实验自己的目录）：

```bash
python -m seismic_special train --method pix2pix --config configs/ground_roll/segc3_pix2pix_level1.yaml --runtime train-runtime.yaml
python -m seismic_special test --method pix2pix --checkpoint /runs/experiment/train/best.pt --manifest /runs/experiment/train/split_manifest.json --preparation existing --runtime test-runtime.yaml
python -m seismic_special predict --method pix2pix --checkpoint /runs/experiment/train/best.pt --source /data/new_input.h5 --runtime predict-runtime.yaml
```

**ground_roll_ddpm使用独立入口**（路径换成该实验自己的目录）：

```bash
python -m seismic_special train --method ground_roll_ddpm --config configs/ground_roll/segc3_ddpm_level1.yaml --runtime train-runtime.yaml
python -m seismic_special test --method ground_roll_ddpm --checkpoint /runs/experiment/train/best.pt --manifest /runs/experiment/train/split_manifest.json --preparation existing --runtime test-runtime.yaml
python -m seismic_special predict --method ground_roll_ddpm --checkpoint /runs/experiment/train/best.pt --source /data/new_input.h5 --runtime predict-runtime.yaml
```

旧权重推理使用[固定历史入口](../reproduction/README.md)或[特殊replay命令](../special/README.md)，不需要重训，也不能仅换正式YAML路径来读取旧容器。数据字段、导入和失败边界继续见下文；总审计（维护资料不随本仓库分发）区分配置/短闭环/历史证据。

## 既有示例和数据说明

SANet教学在`examples/tutorial/ground_roll.yaml`；DFB-CNN、Physics DNN、Enhanced回归配置在`tests/fixtures/configs/ground_roll/`。 以下保留小数据与组件回归说明，文件短名按上述位置查找；正式实验使用上方完整预算配置。

四份 smoke_sanet/dfb_cnn/physics_dnn/enhanced_atten_unet.yaml 通过共享监督训练器验证网络；不包含 Physics UNet 联合优化、DDPM 或 GAN。前三者使用MSE，Enhanced使用已确认的Hybrid MSE AFM，均预测噪声。配置字段/完整参数由[模型](../../src/seismic/models/README.md)、[训练](../../src/seismic/training/README.md)及[配置schema](../../src/seismic/config/README.md)拥有，不在此引入第二套默认。

输入为已配对的统一HDF5：input=含面波观测、target=噪声真值、clean=独立干净评价参考，均为float32 `[trace,time]`；target.meaning=noise，clean.meaning=clean。clean只参与最终评价，不用于输入统计；无标签外部预测只需input。用户自己的clean参考可直接导入。已有input+noise且物理关系确认为相加时，可以显式生成clean新副本：

```python
from dataclasses import replace
from seismic.data.storage import GatherStore, write_dataset
from seismic.data.records import FieldSpec

def records():
    with GatherStore("paired_input_noise.h5") as store:
        for key in store.keys:
            r = store.read(key)
            # This example assumes complete aligned float32 fields.
            clean = r.fields["input"] - r.fields["target"]
            yield replace(r,
                fields={**r.fields, "clean": clean},
                specs={**r.specs, "clean": FieldSpec(("trace", "time"), "clean")},
                provenance={**r.provenance, "derived_clean": "float32(input - target)"})
write_dataset("prepared_ground_roll.h5", records())
```

该示例只用于完整、已确认相加关系；缺标签须正确保留交集有效性，不能把缺失补成真值。新副本不会重写导入源。smoke按2/1/1分四道集，gather max_abs、8×8 stride4完整窗口、两次训练更新；最短轴须至少8，AFM不接受补齐点。两个U-Net池化及BN还受模型尺寸约束。

```bash
seismic-train tests/fixtures/configs/ground_roll/smoke_enhanced_atten_unet.yaml --runtime train-runtime.yaml
seismic-test TRAIN/best.pt --preparation existing --manifest TRAIN/split_manifest.json --runtime test-runtime.yaml
seismic-predict TRAIN/best.pt NEW_INPUT.h5 --runtime predict-runtime.yaml
```

runtime.sources.prepared指向HDF5；各runtime.output_dir必须是新目录，设备/线程等走runtime。命令实际checkpoint路径以artifacts.json为准。训练噪声目标和输入共享input尺度；独立推理复用状态，direct_noise逆变换→原幅值input相减→在clean参考上评价。task.output_meaning=clean指最终解释结果，target_meaning=noise指监督目标；不要把两者混写。普通predict可以无标签；evaluate_test必须有正确clean参考。

真实验证配方见 `../validation/c2b_*.yaml`：1809个201道集，FFID出现顺序1/2/3/6/7/8/11/12/13，前7组训练、第8验证、第9测试（全201道集）；global仅用1407训练成员输入拟合，128×256 stride64×128。小网络短训练只验证链路，不能评价方法效果。SANet/Enhanced正式历史权重另走[reproduction](../reproduction/README.md)的明确配方，历史loaded_source归一化不覆盖普通train-only合同。

DFB的两层BN在eval仍依赖同批样本；改变batch组织会改变结果。Physics DNN与Physics UNet是不同模型。AFM在完整patch的预测/目标波形上计算二维频谱；不得把完整patch误解为整炮训练。扩展新配方先核对已有字段含义、实际轴序、监督与恢复，再组合已注册组件；科学变化另确认，不复制训练/推理脚本。

验证：`.venv/bin/python -m pytest -q tests/workflow/test_c2b_workflow.py tests/training/test_c2b_components.py tests/test_docs.py`。真实证据见C2b报告（维护资料不随本仓库分发）。
