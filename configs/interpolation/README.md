# 整道集缺失模拟与插值

逐步操作见[本任务完整配置教程](../../docs/examples/segc3_interpolation.md)：每节说明实验选择、执行命令、参数和输出产物。

## 正式实验入口

本轮完整预算配置如下；使用前阅读[旧新差异与待审项](CONFIG_DIFFERENCES.md)。小例子和validation配置继续保留供测试，不作为正式参数依据。

- [segc3_unet.yaml](segc3_unet.yaml)
- [segc3_dncnn.yaml](segc3_dncnn.yaml)
- [segc3_res_unet.yaml](segc3_res_unet.yaml)
- [segc3_atten_unet.yaml](segc3_atten_unet.yaml)
- [segc3_cfunet.yaml](segc3_cfunet.yaml)
- [segc3_caunet.yaml](segc3_caunet.yaml)
- [segc3_wrdl.yaml](segc3_wrdl.yaml)
- [segc3_anet.yaml](segc3_anet.yaml)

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
seismic-train configs/interpolation/segc3_caunet.yaml --runtime train-runtime.yaml
seismic-test /runs/experiment/train/best.pt --preparation synthetic --manifest /runs/experiment/train/split_manifest.json --runtime test-runtime.yaml
seismic-predict /runs/experiment/train/best.pt /data/new_input.h5 --runtime predict-runtime.yaml
```

同目录其他普通网络只替换训练配置；每个实验使用独立输出目录。外部数据不划分、不训练，predict读取权重绑定的处理；七个单输入模型只需input；CFunet还需同形bool或0/1的observed（1表示已观测），不从零幅值猜mask。有标签外部测试可用`seismic-test ... --source /data/new_pair.h5 --preparation existing --runtime test-runtime.yaml`。 clean-only外部合成测试用`--source /data/shots10_18_clean.h5 --preparation synthetic`，全部外部集都参与，不套原split。

旧权重推理使用[固定历史入口](../reproduction/README.md)或[特殊replay命令](../special/README.md)，不需要重训，也不能仅换正式YAML路径来读取旧容器。数据字段、导入和失败边界继续见下文；总审计（维护资料不随本仓库分发）区分配置/短闭环/历史证据。

## 三种缺道怎样切换

复制一份正式配置并修改实验名与输出目录，替换`id: mask`的params，其他训练与恢复设置可保持。以下都是当前组件已有字段：

```yaml
# 均匀：保留0、2、4…道，缺失约50%；201道时缺100道。
source: clean
output: input
observed_mask: observed
mode: uniform
refresh: fixed
uniform_stride: 2
```

随机缺失50%：保留前四个公共字段中的source/output/observed_mask及refresh，将mode改为random，**删除uniform_stride**，新增`missing_ratio: 0.5`和`seed: 42`。连续缺失50%：同样改为`mode: continuous`与`missing_ratio: 0.5`，用`seed: 42`固定随机起点；需要指定位置时用`start: 0`替换seed。随机/连续也可用`missing_traces: 100`替换missing_ratio，数量与比例不能同时填。均匀缺失用stride=2/3/4分别表示约50%/66.7%/75%，不支持任意比例。201道时随机/连续missing_ratio=0.5按四舍五入缺101道，均匀stride2缺100道；若要三者严格同缺道数，随机/连续使用missing_traces=100。

`stages`保持train/validation/test，`refresh: fixed`保证mask可重现；predict不再造缺失。替换mask生成规则需重新训练或明确建立新实验，已有checkpoint不会被另一份训练YAML暗中修改。高比例连续缺失可能造成整个patch为零；默认patch max_abs会落到epsilon尺度，训练数值可能极大。若改用observed_mask参与局部统计，完全无观测的patch会明确失败；这类场景应另选gather/global尺度并重新训练，不能保证所有缺失比例都只改mask便可靠。

正式8配置都在input/target上应用`power=1.2`的时间增益，dt读取SEG45真实8 ms，clean参考不变。预测逐patch撤销尺度和增益再拼接；每10轮及末轮验证。三类缺失×三种归一化范围的恢复检查与8网络真实短闭环见本轮验收（维护资料不随本仓库分发）。

## 既有示例和数据说明

synthetic_gather和CAUNet/WRDL/ANet小配置已迁入`tests/fixtures/configs/interpolation/`；CFunet与observed_l1教学分别在`examples/tutorial/interpolation_cfunet.yaml`和`examples/tutorial/observed_l1.yaml`。 以下保留小数据与组件回归说明，文件短名按上述位置查找；正式实验使用上方完整预算配置。

synthetic_gather.yaml拥有完整普通监督示例：先筛选至少2道的道集，按2/1/1划分，再整道集随机缺失50%、copy完整reference为target、观测input统计共享道集max_abs、16×16切片、U-Net训练2轮。参数由selection/processing/model/training schema拥有；例子的门槛/比例/seed/尺寸不是框架默认或历史协议。此目录不实现算法；外部已有缺失数据的预测不重新遮挡。

synthetic_gather.yaml和observed_l1.yaml默认评价target，属于训练/外部预测模板；最小reference-only来源没有已保存的原幅值target，直接test不会把构造的监督target自动当作原参考。完整训练→测试可用[显式reference教学配置](../../examples/tutorial/interpolation.yaml)。observed_l1若需测试，在建立新实验时显式选择waveform评价及params.reference_field=reference，保留其余科学选择；已有checkpoint不能静默覆盖配置。

至少需要4个达到门槛的道集。参考数据为二维trace/time或三维gather/trace/time NPY；完整指遮挡之前的数据，不宣称无噪声。最小导入：

```python
from seismic.api import import_data
import_data({
    "sources": {"reference": {"path": "/path/to/reference.npy", "format": "npy", "meaning": "complete"}},
    "primary_source": "reference", "organization": {"name": "array", "params": {}},
    "output": "/path/to/reference.h5",
})
```

runtime.yaml：

```yaml
sources: {prepared: /path/to/reference.h5}
output_dir: /path/to/new-training-run
device: cpu
```

执行：

```bash
seismic-train tests/fixtures/configs/interpolation/synthetic_gather.yaml --runtime /path/to/runtime.yaml
seismic-predict /path/to/new-training-run/best.pt /path/to/external.h5 --runtime /path/to/predict-runtime.yaml
```

预测runtime至少包含未存在的output_dir。external.h5必须有input（已有缺失输入）和observed（同形0/1，1已观测）字段，可无reference/target；可将这两字段放NPZ显式导入，observed作为普通fields而非validity_of标签有效性。不根据input==0猜观测状态。预测重用权重门槛和归一化配置，输出included道集原尺寸，selection.json记录排除成员。

三种mask参数替换（保留source/output/observed_mask、stages）：

- random：missing_ratio: 0.5或missing_traces: 20二选一，seed: 42，refresh默认fixed，可选per_epoch。
- uniform：uniform_stride: 3，可选offset: 1（零基，从第二道开始保留）；删除missing_ratio/missing_traces/seed/start，refresh为fixed。
- continuous：missing_ratio或missing_traces二选一，默认seed控制随机起点；指定start: 4表示从第五道起，须删seed且refresh=fixed。

比例half-up后限制1到n-1；精确数量/位置越界报错，1道须由显式门槛提前排除或调整来源。data.selection是通用规则，可设minimum:16等实验门槛，HDF5不变，划分counts必须适合筛选后成员数。

需要mask作为网络第二通道时，设置model.params.in_channels:2及model_input={name:channel_concat,params:{fields:[input,observed]}}；本配方U-Net支持2输入/1输出，不能直接照搬到要求输入输出通道相等的残差DnCNN。普通单通道模型也可只接收input，观测mask仍供归一化使用。

## mask与归一化顺序

本示例先遮挡，再以观测input统计归一化：`trace_mask → target(copy) → normalize(observed_mask=observed, missing_fill=0.0) → patchify`。网络默认只接收遮挡后的波形；observed供统计筛选使用，不自动成为第二通道。

完整参考[2,4,100]、观测mask[1,1,0]时，max_abs尺度为4，而非完整参考的100；归一化输入为[0.5,1,0]，完整target为[0.5,1,25]。target超过1并非错误，不再使用自身统计量缩放。减均值等变换也在应用后将input缺失位置显式置0，避免填零经平移后变为非零。target不被观测mask遮挡。

选择global时仅训练观测输入拟合并冻结，动态mask用epoch0；gather按当前道集观测值，patch按当前patch观测值。关键是统计不包含被隐藏值，不能先从完整参考计算局部参数再遮挡；复用合法训练观测总体拟合的冻结global状态不属于这种隐藏信息依赖。外部预测使用已有input和observed，不重新生成mask。

全缺失patch：默认道集归一化或切片前global可保留这些样本并恢复完整输出；patch局部归一化遇空观测明确失败，改用前两种或调整窗口。标签保持缺失处监督，现有MSE作用于全部结构/标签有效位置，不自动改为只算缺失处，也不自动把预测的已观测处替换回原输入。连续缺失很长时，单个全缺失patch没有局部输入上下文，本验收只证明流程正确，不保证重建效果。

新增配方先使用已有schema组合；新增缺失规则按processing扩展合同接入，不复制trainer。完整参数/失败/状态/扩展步骤见[processing](../../src/seismic/processing/README.md)、[selection](../../src/seismic/data/selection/README.md)。验证：`.venv/bin/python -m pytest -q tests/processing/test_trace_mask.py tests/data/test_selection.py tests/test_docs.py`。


`observed_l1.yaml`为完整的新组合示例，沿用synthetic_gather的来源/runtime及划分、观测归一化与预测；只将训练目标改为normalized_observed_l1，仅在结构/标签有效且observed=1位置计算绝对误差。运行`seismic-train examples/tutorial/observed_l1.yaml --runtime runtime.yaml`，之后`seismic-predict <run>/best.pt <external.h5> --runtime predict-runtime.yaml`，外部文件包含input与observed。它是有界接口配方，不表示BTN自监督协议或效果复现；标签仍由显式target组件产生。eps及其他参数见training schema表。验证test_training_contract/test_docs。

## C2d：CAUNet、WRDL、ANet

新增 `smoke_li2022_caunet.yaml`、`smoke_liu2022_wrdl.yaml`、`smoke_yu2022_anet.yaml`；真实有界配方位于 `../validation/c2d_*.yaml`。Chai U-Net按用户要求排除。三个模型都预测完整clean，CAUNet/ANet使用anet_ssim_l1，WRDL使用wrdl_ssim_huber；对应[模型](../../src/seismic/models/interpolation/README.md)和[loss参数](../../src/seismic/training/README.md)为唯一说明来源。

训练HDF5要求clean字段、meaning=clean、二维trace/time、完整有限标签。顺序为：整道集均匀缺道构造input/observed→复制clean为target→切patch→input拟合逐patch max_abs并共享给target。uniform_stride=2、offset默认0，保留0/2/4…道；固定位置不填写seed或missing_ratio。新配方用全部有效input值拟合max_abs，缺道填零不会改变最大值；没有从clean标签拟合网络输入尺度。每patch按匹配状态反归一化后再融合，最终在原幅值clean上评价全部有效位置。

smoke源为4个道集，2/1/1划分、16×16 stride8、每轴至少16、训练2batch/验证1batch。真实源为SEG_45Shot_shots1-9.sgy的完整1809个201×625道集（含FFID头），沿用已经验收的旧FFID 7/1/1划分、128×256/50% overlap；测试为201道集/2412patch。三份均用小网络短训练验证流程，不当作最终效果或历史训练复现。用户自己的数据可调整划分、尺寸及网络参数，只拒绝实际不能执行的组合。

```yaml
# train-runtime.yaml
sources: {prepared: /work/clean_with_ffid.h5}
output_dir: /work/new-interpolation-train
device: cuda
num_threads: 2
```

```bash
seismic-train configs/validation/c2d_li2022_caunet.yaml --runtime train-runtime.yaml
seismic-test /work/new-interpolation-train/best.pt --preparation synthetic --manifest /work/new-interpolation-train/split_manifest.json --runtime test-runtime.yaml
seismic-predict /work/new-interpolation-train/best.pt /work/new_input.h5 --runtime predict-runtime.yaml
```

test/predict runtime分别提供新output_dir及资源；新input-only文件使用input字段和实际缺道值，不再自动合成mask、不划分或训练。普通predict不需要clean标签；外部clean-only合成测试需显式evaluate_test(preparation=synthetic, source=...)。续训runtime.resume使用artifacts.json中的last_checkpoint路径，提高epochs后接续；不能用猜测的last.pt文件名。日常训练和新checkpoint预测无需SHA。

损失要求完整目标和无数据层补齐，输入缺道允许。缺少真值/非法loss参数/池化尺寸或WRDL反射补齐不足/权重键不匹配明确失败；不把损失统计静默改成缺失道限定。网络和损失各自独立选择，新增配方先声明目标、mask、统计和恢复顺序，不复制任务训练器。

正式旧权重另用[三个reproduction配方](../reproduction/README.md)，源是独立的SEG_45Shot_shots10-18.sgy全部1809道集，并有旧时间增益、评价归一化等限定；不能用普通短训练配方声称历史复现。验证见C2d报告（维护资料不随本仓库分发）及 `tests/workflow/test_c2d_workflow.py`。


## C3a：CFunet粗重建与精修

smoke_park2022_cfunet.yaml提供最小闭环；真实有界配置为../validation/c3a_park2022_cfunet.yaml。均复用上文clean来源，均匀stride2整道集缺失→完整target→patch→input拥有max_abs并共享target。mask字段observed随切片保持0/1，不归一化；model_input显式传给网络。真实配置为128×128/stride64，每个201×625道集27patch，完整test为201道集/5427patch。短训练使用宽2/2层、两次更新，不代表原论文训练或效果。

CFunet返回final主结果及coarse辅助监督，使用cfunet_mse_fourier原求和尺度，标签/数据patch结构必须完整。smoke仍为4道集、2/1/1划分、16×16 patch；训练源每轴至少16，Fourier patch轴必须偶数。字段、接口与参数见[模型](../../src/seismic/models/interpolation/README.md)和[损失](../../src/seismic/training/README.md)。

```bash
seismic-train configs/validation/c3a_park2022_cfunet.yaml --runtime train-runtime.yaml
seismic-test /work/new-interpolation-train/best.pt --preparation synthetic --manifest /work/new-interpolation-train/split_manifest.json --runtime test-runtime.yaml
seismic-predict /work/new-interpolation-train/best.pt /work/new_input_and_mask.h5 --runtime predict-runtime.yaml
```

runtime路径/资源与上文相同，output_dir须新建；续训使用实际last_checkpoint并提高epochs。外部HDF5需要input与observed（trace/time同形、1观测/0缺失），无需clean/target；可从NPZ显式导入两字段，observed是普通数值字段，不是标签validity。即使观测值为0也标1，不用幅值猜缺道；缺字段/非二值mask/非法模型尺寸/缺辅助输出会失败。推理不重新遮挡、不划分或训练；先逐patch逆处理再融合，输出最终原幅值波形，不额外回填最终观测道。

固定旧权重复现采用独立配置与旧mask派生规则，见[reproduction](../reproduction/README.md)。新增其他mask或损失组合先用已有schema明确配置，不复制训练器；动态比例区间和全条件历史Sweep未纳入本批。验证tests/training/test_c3a_cfunet.py、tests/workflow/test_c3a_workflow.py。
