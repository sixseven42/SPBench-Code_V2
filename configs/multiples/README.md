# 多次波监督配方

逐步操作见[本任务完整配置教程](../../docs/examples/total_nodw_multiples.md)：每节说明实验选择、执行命令、参数和输出产物。

## 正式实验入口

本轮完整预算配置如下；使用前阅读[旧新差异与待审项](CONFIG_DIFFERENCES.md)。小例子和validation配置继续保留供测试，不作为正式参数依据。

- [total_nodw_unet.yaml](total_nodw_unet.yaml)
- [total_nodw_dncnn.yaml](total_nodw_dncnn.yaml)
- [total_nodw_res_unet.yaml](total_nodw_res_unet.yaml)
- [total_nodw_atten_unet.yaml](total_nodw_atten_unet.yaml)
- [total_nodw_dnndat.yaml](total_nodw_dnndat.yaml)
- [total_nodw_sagan.yaml](total_nodw_sagan.yaml)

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
seismic-train configs/multiples/total_nodw_dnndat.yaml --runtime train-runtime.yaml
seismic-test /runs/experiment/train/best.pt --preparation existing --manifest /runs/experiment/train/split_manifest.json --runtime test-runtime.yaml
seismic-predict /runs/experiment/train/best.pt /data/new_input.h5 --runtime predict-runtime.yaml
```

同目录其他普通网络只替换训练配置；每个实验使用独立输出目录。外部数据不划分、不训练，predict读取权重绑定的处理；这批普通预测只需input（CFunet旧验证例子另需observed）。有标签外部测试可用`seismic-test ... --source /data/new_pair.h5 --preparation existing --runtime test-runtime.yaml`。

旧权重推理使用[固定历史入口](../reproduction/README.md)或[特殊replay命令](../special/README.md)，不需要重训，也不能仅换正式YAML路径来读取旧容器。数据字段、导入和失败边界继续见下文；总审计（维护资料不随本仓库分发）区分配置/短闭环/历史证据。

## 从数据到结果

1. **读取与配对**：`total_nodw.sgy`是含多次波的input，`multiples.sgy`是噪声target；共638炮，每炮638道×1976点，float32，真实采样4 ms、起始时间0.1秒。确认相加关系后派生独立原幅值`clean=input−target`，本批638炮全部精确核对；不新增随机噪声、缺道mask、增益或增强。
2. **先划分完整炮，再切块**：FFID1—510训练、511—574验证、575—638测试，共510/64/64炮。新外部测试/预测直接读取，不重新划分和训练。
3. **归一化**：四基础与DNNDAT使用global max_abs；SAGAN使用global mean_std。只用510训练炮input拟合，target共享状态，clean保持原幅值；状态随权重保存，验证和推理复用，epsilon=1e-6。
4. **构造patch**：按道×时间256×512、步长128×256切块，每炮28块；训练14280、验证1792、测试1792块。训练打乱patch，验证和推理有序。
5. **训练**：六个网络都预测多次波噪声，复用普通监督训练器；SAGAN仅监督生成器，不使用判别器。下表模型参数/batch/优化器取自各自旧权重内嵌配置。共同200轮、MSE、cosine T_max=200/min_lr=1e-6、梯度裁剪1、seed42；每10轮及末轮验证，best由验证loss选择。
6. **推理**：统一batch32，测试集1792块；旧权重走固定历史入口，新权重走普通test/predict。无标签新数据只需input，不伪造clean或计算有真值要求的指标。
7. **恢复**：每块预测noise先反归一化，再按位置重叠融合，最后从原input减去，输出原幅值clean。SAGAN对noise乘std并加mean。保留源炮/道位置、覆盖有效性和4 ms采样信息。
8. **评价与保存**：在完整原幅值clean上逐炮计算MSE、MAE、SNR、PSNR及EB-WSE/FB-FRE和分带SNR，共24数值列，保存input指标与改善量，逐炮等权汇总。PSNR峰值与分带由clean确定，频带使用真实4 ms。保存HDF5、JSON/CSV和最多5张推理图；训练每20轮及末轮存checkpoint，best改善立即保存，每5轮图/曲线、每10轮整集指标监控。

| 网络 / 正式文件 | 原结构 | 训练batch | 原优化器 | 归一化 |
| --- | --- | --- | --- | --- |
| [U-Net](total_nodw_unet.yaml) | base32、depth4 | 48 | AdamW lr=1e-4、wd=1e-5 | global max_abs |
| [DnCNN](total_nodw_dncnn.yaml) | base64、depth17、kernel3 | 20 | AdamW lr=1e-4、wd=1e-6 | global max_abs |
| [ResUNet](total_nodw_res_unet.yaml) | base32、depth4 | 40 | AdamW lr=1e-4、wd=1e-5 | global max_abs |
| [Attention U-Net](total_nodw_atten_unet.yaml) | base32、depth4 | 48 | AdamW lr=1e-4、wd=1e-5 | global max_abs |
| [DNNDAT](total_nodw_dnndat.yaml) | 固定宽度、dropout=.5、nearest、tanh | 28 | AdamW lr=1e-4、wd=1e-5 | global max_abs |
| [SAGAN](total_nodw_sagan.yaml) | base64、norm=none、identity | 40 | Adam lr=.001、betas=.9/.999 | global mean_std |

均为单通道输入/输出。共同流程一致，但并非只改模型名：保留各旧实验的batch、优化器和归一化选择。参数类型/默认/约束由下文模块schema拥有，表格仅列本批选择。

2026-11-04已完成六份原拓扑短训练→完整单炮test→input-only predict，六旧权重各64测试炮新组件重推理，276历史字段精确一致。完整预算训练与原大batch显存未验收。本轮报告（维护资料不随本仓库分发）区分各项证据。

## 既有示例和数据说明

DNNDAT教学在`examples/tutorial/multiples.yaml`；SAGAN回归配置在`tests/fixtures/configs/multiples/smoke_sagan.yaml`。 以下保留小数据与组件回归说明，文件短名按上述位置查找；正式实验使用上方完整预算配置。

本目录提供四基础网络、DNNDAT、SAGAN共六份正式普通共享流程配方。网络预测多次波噪声，推理恢复噪声的原始幅值，再从输入相减得到干净信号。SAGAN这里是监督生成器；不涉及判别器/GAN交替训练。参数唯一来源是[模型schema](../../src/seismic/models/README.md)、[训练schema](../../src/seismic/training/README.md)和[配置schema](../../src/seismic/config/README.md)。

输入HDF5字段为 `input`=观测、`target`=噪声标签、`clean`=独立干净评价参考；均为float32 `[trace,time]`，标签关系与有效性必须明确。clean不参与模型输入或归一化统计；只有input的新数据可直接predict，不划分、不训练。evaluate_test要求有效clean参考。

真实源 `total_nodw.sgy` 与 `multiples.sgy` 均为638炮×638道×1976点，dt=.004秒。`import_pair.yaml` 只导入已有字段、每638道一组并保留FFID。复制模板后修改 sources.input.path、sources.target.path 和 output：

```bash
cp configs/multiples/import_pair.yaml configs/runtime/multiples-import.local.yaml
# Edit the copied YAML paths before importing.
seismic-import configs/runtime/multiples-import.local.yaml
```

`seismic-import` 直接读取导入 YAML，没有 `--runtime` 参数。之后用[共用参考准备示例](../../examples/paired_noise/README.md)生成 clean；完整命令见上方教程。

已确认本数据是相加关系，clean可显式派生到新副本；不重写原始文件：

```python
from dataclasses import replace
from seismic.data.storage import GatherStore, write_dataset
from seismic.data.records import FieldSpec

def records():
    with GatherStore("/work/multiples_pair.h5") as store:
        for key in store.keys:
            r = store.read(key)
            # Complete aligned float32 fields are required for this example.
            yield replace(r,
                fields={**r.fields, "clean": r.fields["input"] - r.fields["target"]},
                specs={**r.specs, "clean": FieldSpec(("trace", "time"), "clean")},
                provenance={**r.provenance, "derived_clean": "float32(input - target)"})
write_dataset("/work/prepared_multiples.h5", records())
```

用户已有独立clean可直接导入；有缺失标签时需保留有效性交集，不能用补零冒充真值。新外部input-only数据使用相同字段/轴/采样合同，不必包含此例固定638炮或固定文件名。

`smoke_dnndat.yaml`、`smoke_sagan.yaml`面向四个小道集，按2/1/1分配，16×16窗口、stride8、两次训练更新。DNNDAT保留完整固定宽度；SAGAN用base_channels=2。DNNDAT用max_abs，SAGAN用mean_std；smoke在当前输入道集拟合，两字段共用状态。真实有界配方 `../validation/c2c_*.yaml` 则按FFID顺序510/64/64划分，global只用训练input拟合，256×512、50%重叠、完整64测试炮；SAGAN验证宽度8，正式旧权重宽度64。短训练只证明链路，不用于方法效果比较。

```yaml
# train-runtime.yaml
sources: {prepared: /work/prepared_multiples.h5}
output_dir: /work/new-train
device: cuda
num_threads: 2
```

```bash
seismic-train configs/validation/c2c_dnndat.yaml --runtime train-runtime.yaml
seismic-test /work/new-train/best.pt --preparation existing --manifest /work/new-train/split_manifest.json --runtime test-runtime.yaml
seismic-predict /work/new-train/best.pt /work/new_input.h5 --runtime predict-runtime.yaml
```

test/predict runtime只需新output_dir和资源参数；不能复用已有输出目录。普通训练/推理无需手填SHA。续训在train runtime设置resume为artifacts.json中的last_checkpoint路径（如epoch_0000.pt），并把实验epochs提高；保存的绑定处理和RNG状态继续使用。

普通mean_std的噪声预测先做完整逆变换（乘std并加mean），再与原始input相减。历史重推理另用[六个明确协议](../reproduction/README.md)：旧legacy-v1是在归一化域先相减，均值抵消，因此该clean只乘std恢复；历史loaded_source统计不覆盖普通训练的train-only规则。在同一统计量和预测下，两条完整恢复公式数学等价；不可给历史差值clean再加一次mean。

失败边界：字段/配对/有效性错误、权重结构不匹配、池化尺寸不足、缺全局拟合状态、外部测试缺clean均明确失败；input-only预测不要求目标。扩展配方先明确输入/目标/参考和逆处理，再组合共享组件，无须复制训练或推理脚本。

验证：`.venv/bin/python -m pytest -q tests/training/test_c2c_components.py tests/workflow/test_c2c_workflow.py tests/workflow/test_multiples_replay.py tests/test_docs.py`；旧新数学比对需设置SEISMIC_REFERENCE_ROOT。真实证据见C2c验收报告（维护资料不随本仓库分发）。
