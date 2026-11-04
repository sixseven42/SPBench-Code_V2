# 所选历史实验重推理

## 按任务选择历史权重推理

这里的40份普通兼容配方已按六任务分类，文件名尽量与正式训练配置对应；内部协议名和科学参数保持。日常训练用上一级六任务配置，已有旧权重推理才用本目录，不要求重训或手填SHA。

| 任务 | 操作入口 | 普通历史配方数 |
| --- | --- | --- |
| 随机噪声 | [random_noise](random_noise/README.md) | 9（8网络，U-Net额外保留microbatch4协议） |
| 插值 | [interpolation](interpolation/README.md) | 8 |
| 混叠 | [blending](blending/README.md) | 4 |
| 面波 | [ground_roll](ground_roll/README.md) | 6 |
| 多次波 | [multiples](multiples/README.md) | 6 |
| 初至 | [first_break](first_break/README.md) | 7 |

DDPM、Pix2Pix及双变量DDPM使用既有独立replay命令，各任务页提供导航，不伪装成普通compatibility YAML。10份历史材料清单已移至审计材料目录（维护资料不随本仓库分发），保留原名及内容；其中recipe仍以仓库configs/reproduction/为路径基准。旧→新文件对应见迁移清单（维护资料不随本仓库分发）。下面保留各协议的详细材料与比较方法，命令已更新为新路径。

按任务查看：先从[随机噪声压制](random_noise/README.md)开始，列明9种网络、旧流程、可运行命令，以及旧训练和旧权重推理的不同结论。本次逐网络实际重跑见任务审计（维护资料不随本仓库分发）。

2026-11-03配置审计：本目录用于指定旧权重重新推理，不是完整历史训练配置。已核对23份普通及4份特殊权重的内嵌配置、旁YAML和新协议；训练随机状态、全来源拟合、插值重叠patch划分及验证选优等差距见逐实验对照与缺口（维护资料不随本仓库分发）。尤其CFunet的uniform50评价条件不等于原训练mask。普通smoke与特殊短训练配置不能通过仅增加轮数宣称旧训练复刻。

这里的配置专门重推理指定历史实验。**用户无需填写或计算SHA**：权重、嵌入配置、数据源和冻结基准的校验值由程序内部绑定，当前40份兼容YAML均无需填写这些字段。源数据以原文件名显示，实际权重/HDF5路径仍由命令传入。普通训练及自己的checkpoint预测使用任务实验配置/普通推理入口，不需要这些固定历史约束。

random_noise/segc3_unet_microbatch4.yaml 是选定旧权重的显式兼容配方，参数来源/扩展边界见 [compat](../../src/seismic/compat/README.md)。它只做原协议推理与评价，不训练。小数据教程在examples/tutorial，测试专用配置在tests/fixtures/configs；正式训练配置在六任务目录。

安装 `pip install -e '.[replay,test]'`，包括 SciPy 1.15.3（历史高斯能量平滑，不允许缺 SciPy 时静默换箱式滤波）。下列路径替换为实际本机位置；所有输出必须不存在。

先按原组织导入完整 SEG45，创建 import.yaml：

```yaml
sources:
  clean: {path: /data/SEG_45Shot_shots1-9.sgy, format: segy, meaning: clean}
primary_source: clean
organization: {name: fixed_traces, params: {traces_per_gather: 201}}
headers: [{name: ffid, byte: 9, dtype: int32}]
output: /data/seg45.h5
```

```bash
seismic-import import.yaml
```

runtime.yaml 只放路径与资源：

```yaml
output_dir: /results/seg45-replay-new
device: cpu
num_threads: 2
num_workers: 0
```

```bash
seismic-predict /weights/best.pt /data/seg45.h5 \
  --compatibility configs/reproduction/random_noise/segc3_unet_microbatch4.yaml --runtime runtime.yaml
```

最小 Python 调用与参数表见 compat README；完整真实调用使用同一入口。默认 microbatch=4，原 GPU 冻结运行 batch=192；两者差异随 receipt 保存，判定按既定 CPU/GPU 数值容差，不要求跨设备逐位一致。只接受完整 201 个测试道集，不提供首 N 个替代验收的选项。

输出包括完整解析配方、split_manifest.json、preparation_state.json（201 个原尺度与全部 patch 身份）、原幅值 predictions.h5、归一化域 metrics_summary.json/metrics_per_shot.csv、图像、receipt.json 与 artifacts.json。显示时间轴按真实 8 ms，频率诊断按显式历史 2 ms。临时派生 input/target 只在内存，不写派生数据 HDF5。

比较冻结结果（不是新汇总 CLI）：

```python
import csv, json
from pathlib import Path
from seismic.evaluation.replay import compare_frozen
run = Path("/results/seg45-replay-new")
with (run / "metrics_per_shot.csv").open() as handle:
    rows = [{k: int(v) if k == "shot_idx" else float(v) for k, v in row.items()}
            for row in csv.DictReader(handle)]
report = compare_frozen(json.loads((run / "metrics_summary.json").read_text()), rows,
                        "/reference/frozen/gaussian_snr5_seed42")
(run / "comparison.json").write_text(json.dumps(report, indent=2))
assert report["status"] == "passed", report["failures"]
```

冻结材料摘要见baseline_manifest.json（维护资料不随本仓库分发）；比较所有逐样本/汇总指标，行数/顺序精确；CSV 舍入预算按原 token，不能调整预算使失败消失。冻结全量波形不存在，不能宣称逐点历史波形等价。新增配方需有单独确认的历史证据及严格翻译，不修改此配方冒充其他实验。

验证：`SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/workflow/test_replay.py`；完整历史结果另外记录于 architecture 验收文件。普通无标签预测不需要此兼容配置。

## C1三个历史网络

同一入口已支持以下严格配方，每份绑定唯一权重与完整嵌入配置摘要，不接纳其他seed或噪声条件。冻结结果身份见c1_baseline_manifest.json（维护资料不随本仓库分发），实际结果见C1历史报告（维护资料不随本仓库分发）。

| 网络 | 配方 | 原checkpoint零基epoch | 原推理batch |
| --- | --- | --- | --- |
| ResUNet | random_noise/segc3_res_unet.yaml | 199 | 320 |
| Attention UNet | random_noise/segc3_atten_unet.yaml | 198 | 360 |
| UNet++ | random_noise/segc3_unet_plusplus.yaml | 107 | 192 |

例如使用对应历史ResUNet best.pt和同一clean源：

```bash
seismic-predict /weights/res_unet/gaussian_snr5_seed42/best.pt /data/seg45.h5 \
  --compatibility configs/reproduction/random_noise/segc3_res_unet.yaml --runtime runtime.yaml
```

GPU环境可将runtime.device设为cuda；这三份配方默认按历史320/360/192跨道集组batch；原U-Net仍用道集内microbatch=4。原幅值HDF5、归一化域指标、全部测试成员和逐指标comparison按上面的同一流程生成。无旧全量预测数组，比较范围是201个道集指标与汇总，不宣称波形逐点一致。

## C2a普通去噪网络

SCRN、FBResNet和FFCNN各一份gaussian_snr5_seed42正式权重使用同一共享入口：random_noise/segc3_scrn.yaml、random_noise/segc3_fbresnet.yaml、random_noise/segc3_ffcnn.yaml。各自完整参数、模型输入映射、SHA256与epoch由严格配方绑定；冻结文件摘要见c2a_baseline_manifest.json（维护资料不随本仓库分发）。默认跨道集batch分别38/16/16，与旧作业一致；SCRN需安装scrn额外依赖。普通训练配方与历史配方分别使用新input-only/原clean-reference处理，不混淆指标域。

```bash
seismic-predict /weights/SCRN/gaussian_snr5_seed42/best.pt /data/seg45.h5 \
  --compatibility configs/reproduction/random_noise/segc3_scrn.yaml --runtime runtime.yaml
```

runtime.device设为cuda，output_dir须不存在。完整测试与指标范围同上；本批证据见C2a报告（维护资料不随本仓库分发）。缺依赖明确报错；不得用缩小模型、改noise_level或关闭已配置反馈来勉强加载旧权重。

## C2b成对面波：SANet与Enhanced

ground_roll/segc3_sanet_level1.yaml 和 ground_roll/segc3_enhanced_atten_unet_level1.yaml 分别绑定level1.0_seed42正式best.pt，epoch198/193，完整旧嵌入配置SHA、成对SEG-Y身份及全部科学参数。使用已导入的原始input/noise HDF5，不使用随机合成噪声源，也不需要训练或附加clean字段。

```bash
seismic-predict /weights/sanet/level1.0_seed42/best.pt /data/ground_roll_pairs.h5 \
  --compatibility configs/reproduction/ground_roll/segc3_sanet_level1.yaml --runtime runtime.yaml
```

runtime.device=cuda，num_workers=0，output_dir须不存在；batch固定32，原测试FFID13/1608:1809。两份默认真实128×256 patch、loaded_source input global max_abs；归一化input/noise分别处理后构造clean参考，noise预测拼接后相减，按pooled clean域评价，source dt=.008、指标dt=.002分别记录。完整参数由[compat生成表](../../src/seismic/compat/README.md)拥有。

冻结文件与SHA见c2b_baseline_manifest.json（维护资料不随本仓库分发）。Enhanced明确选用旧records_enhanced_clean_domain；错误信号约定的旧记录不混入该基准。输出metrics_summary.json保留before/after/after_binned及实验元信息；HDF5是原幅值clean。比较命令：

```python
import json
from pathlib import Path
from seismic.compat import resolve_replay
from seismic.evaluation.paired_replay import compare_paired_frozen
recipe = resolve_replay("configs/reproduction/ground_roll/segc3_sanet_level1.yaml")
actual = json.loads(Path("RUN/metrics_summary.json").read_text())
comparison = compare_paired_frozen(actual, "FROZEN/denoise_sanet_base0_level1.0_seed42.json",
                                 recipe["params"]["frozen_record_sha256"])
Path("RUN/comparison.json").write_text(json.dumps(comparison, indent=2))
```

比较全部40个指标标量/向量叶值及6个身份/参数量字段，沿用原预算，不增加容差。此冻结材料没有逐道集指标或完整预测波形，不能宣称3711项逐道集验收或逐点等价。两份真实GPU全测试结果与DFB/Physics DNN正式材料缺口见C2b报告（维护资料不随本仓库分发）。扩展新历史实验须完整核对同样证据，不能改固定常量接收未知权重。

两份面波YAML现在直接显示原始来源文件名：

```yaml
source_files:
  input: SEGC3_shots1_9_noisy_1.0.sgy
  target: SEGC3_shots1_9_noise_1.0.sgy
```

这是params内的来源标识，便于阅读；实际输入仍是命令指定的配对HDF5。程序从已绑定的历史协议补回SHA校验，旧source_hashes格式也继续支持；两种写法展开后的执行配置完全相同，无须重导数据或重训。文件名不能用于把另一份数据冒充原历史实验。完整解析运行配置仍保留hash以便审计，详见[兼容模块](../../src/seismic/compat/README.md)。

## C2c多次波：DNNDAT与SAGAN

两份 `multiples/total_nodw_dnndat.yaml`、`multiples/total_nodw_sagan.yaml` 分别绑定正式seed42的best.pt（epoch25/16）。只需选择对应原权重路径和导入的原始成对HDF5；YAML展示原文件名，内部SHA无需填写。材料清单见c2c_baseline_manifest.json（维护资料不随本仓库分发）。

```bash
seismic-predict /data/model-checkpoints/multiples-attenuation/models/dnndat/seed42/best.pt /work/multiples_pair.h5 --compatibility configs/reproduction/multiples/total_nodw_dnndat.yaml --runtime replay-runtime.yaml
seismic-predict /data/model-checkpoints/multiples-attenuation/models/sagan/seed42/best.pt /work/multiples_pair.h5 --compatibility configs/reproduction/multiples/total_nodw_sagan.yaml --runtime replay-sagan-runtime.yaml
```

runtime分别提供新output_dir、device=cuda、num_threads=2；不使用训练源路径或模型参数猜测。数据按[多次波导入配置](../multiples/README.md)保留原始input/target，无需为历史路径派生clean；全638炮必须保留以核验旧loaded_source状态。新普通训练/推理依然只需常规路径和配置，不受上述正式材料限制。

这里采用旧 `eval/multiples/records/denoise_{dnndat,sagan}_base0_seed42.json` 对应的256×512/50%重叠，与records_patch128x256分开；64测试炮/1792patch，日志56批确定batch32。DNNDAT max_abs、SAGAN mean_std，输入和噪声共享全源输入状态、各自完整仿射变换。scalar为pooled，binned保持gather，SAGAN峰值/SSIM范围从clean参考.999分位数计算。源dt=.004，旧频率诊断dt=.002。mean_std差值clean恢复不加mean。

本批两份46项冻结字段均精确一致；没有旧完整预测波形，不能声称逐点对齐，seed43/44及128×256协议未验收。统计临时磁盘与评价工作内存边界见[inference](../../src/seismic/inference/README.md)，完整记录见C2c报告（维护资料不随本仓库分发）。

## C2d插值：CAUNet、WRDL、ANet

三个interpolation/segc3_{caunet,wrdl,anet}.yaml分别对应正式uniform_miss50/seed42权重（epoch45/95/48）；Chai U-Net不纳入。材料与旧文件路径见c2d_baseline_manifest.json（维护资料不随本仓库分发）。公开YAML只展示文件名，内部摘要无需手填。

源是独立SEG_45Shot_shots10-18.sgy全部1809个201道集；用[import_clean.yaml](../interpolation/import_clean.yaml)导入，保留clean字段和FFID。先从仓库根目录复制导入模板：

```bash
cp configs/interpolation/import_clean.yaml configs/runtime/interpolation-replay-import.local.yaml
```

编辑这份本机配置，将 `sources.clean.path` 改为实际SEG-Y绝对路径，`output` 改为新的 `/work/external_clean.h5`，保留其他组织参数。导入配置的相对路径按配置所在目录解释，因此这里建议填写绝对路径。普通训练使用1—9源时也可复制同一模板并填写相应路径；本段历史复现仍使用10—18源。

`seismic-import` 只接受导入配置，不接收 `--runtime`；本机 `*.local.yaml` 已被Git忽略。完成编辑后执行：

```bash
seismic-import configs/runtime/interpolation-replay-import.local.yaml
seismic-predict /data/model-checkpoints/seismic-interpolation-benchmark/models/li2022_caunet_seg_c3/uniform_miss50/seed42/best.pt /work/external_clean.h5 --compatibility configs/reproduction/interpolation/segc3_caunet.yaml --runtime replay-runtime.yaml
```

另两模型替换对应权重目录及selected_interpolation配方；runtime分别填写新output_dir、device=cuda、num_threads=2。输入源不划分、不训练，全部1809道集/21708patch，batch64与旧_job.log一致。方法参数由对应原权重确定，不替换宽度或注意力分块。

旧流程采用float32 gain（dt=.002/power1.2）→整道集uniform stride2 mask→patch输入max_abs→网络→逐patch逆归一化→拼接。评价用完整gain参考拟合global max_abs，两者共用此评价尺度，全道逐道集scalar及gather binned；replace_observed=true表示全道网络预测，不是回填观测。输出再撤销gain到原幅值，实际source dt=.008保留。普通新训练的处理及原幅值评价是另一个显式实验，不强行兼容旧配置。

三份旧metrics_summary.json和metrics_per_shot.csv各9078项比较通过，总27234项零超差；summary科学字段精确相等，CSV按原显示精度/既有预算比较，不宣称逐点波形相等。其他mask模式/seed尚未纳入该结论。

```python
import csv, json
from pathlib import Path
from seismic.compat import resolve_replay
from seismic.evaluation.replay import compare_frozen
p = resolve_replay("configs/reproduction/interpolation/segc3_caunet.yaml")["params"]
run = Path("/work/replayed-caunet")
summary = json.loads((run / "metrics_summary.json").read_text())
with (run / "metrics_per_shot.csv").open() as handle:
    rows = [{k: int(v) if k == "shot_idx" else float(v) for k, v in row.items()}
            for row in csv.DictReader(handle)]
comparison = compare_frozen(summary, rows, "/reference/results/reinference_20261013/runs/seismic-interpolation-benchmark/li2022_caunet_seg_c3/uniform_miss50_seed42",
    layout="interpolation", expected_hashes={
        "metrics_summary.json": p["frozen_summary_sha256"],
        "metrics_per_shot.csv": p["frozen_rows_sha256"]})
print(comparison["status"])
```

详细证据、资源和未纳入范围见C2d报告（维护资料不随本仓库分发），公式与参数归[compat](../../src/seismic/compat/README.md)。扩展新的材料或mask总体需另核对完整身份，不能把已固定配方的文件名改成任意权重。


## C3a：CFunet

interpolation/segc3_cfunet.yaml绑定正式uniform_miss50/seed42/best.pt及其嵌入配置，epoch63，宽22/4层；旁边config.yaml的epochs=50不覆盖权重状态。使用上文同一独立external_clean.h5，完整1809道集，无需重导或重训。

```bash
seismic-predict /data/model-checkpoints/seismic-interpolation-benchmark/models/park2022_cfunet_seg_c3/uniform_miss50/seed42/best.pt /work/external_clean.h5 --compatibility configs/reproduction/interpolation/segc3_cfunet.yaml --runtime replay-cfunet-runtime.yaml
```

runtime提供新output_dir、device=cuda、num_threads=2；无须手填SHA。其余gain/评价/恢复沿用C2d，patch改为128×128，共48843patch、batch64。旧推理消费者从归一化patch按每道max(abs)>1e-8派生观测mask；本协议显式复刻它，普通训练与自己的权重预测直接提供真实mask。粗结果内部回填观测，最终结果全位置网络预测，全位置评价。

冻结比较调用上文compare_frozen示例，将配方/运行/旧目录名换为park2022_cfunet；同样比较9078项，预算不变。材料清单见c3a_baseline_manifest.json（维护资料不随本仓库分发），结果见C3a报告（维护资料不随本仓库分发）。首批不包含其他seed、缺失比例区间、随机/连续历史组合或论文数据效果复现。

## C4a：Halfmile初至三种网络

选定 `first_break_picking_single_dataset_grouped/by_dataset/halfmile_valid/{unet,res_unet,atten_unet}/seed42/checkpoints/best.pt`，不是同名波形网络。材料见 c4a_baseline_manifest.json（维护资料不随本仓库分发），冻结基准来自旧 results/reproduction/equivalence_first_break/canonical/first-break-picking 对应目录的 metrics_summary.json。

先按 [import_halfmile.yaml](../first_break/import_halfmile.yaml) 导入原始 input+target，从仓库根目录复制模板：

```bash
cp configs/first_break/import_halfmile.yaml configs/runtime/halfmile-replay-import.local.yaml
```

编辑本机配置的 `sources.input.path`、`sources.target.path`，填入实际波形和阶跃标签SEG-Y的绝对路径；将 `output` 改为新的 `/work/halfmile.h5`。保留其他组织参数：此配置按原始X/Y切接收线段，普通训练按FFID分炮，历史推理消费全部导入段。本机配置已被Git忽略，导入命令不接收 `--runtime`。

```bash
seismic-import configs/runtime/halfmile-replay-import.local.yaml
seismic-predict /data/halfmile/unet/seed42/checkpoints/best.pt /work/halfmile.h5 --compatibility configs/reproduction/first_break/halfmile_unet.yaml --runtime replay-runtime.yaml
```

replay-runtime.yaml 只需新 output_dir、device: cuda、num_threads: 2；GPU编号通过 CUDA_VISIBLE_DEVICES 选择。另两模型换对应权重与 first_break/halfmile_<model>.yaml配方。无需填写SHA，也无需重训。输出 predictions.h5 保存完整段概率和 sample/seconds 到时，metrics_summary.json 单列旧 patch/batch 指标；新普通配方仍按完整段统计检出率/命中率/条件误差。

```python
import json
from pathlib import Path
from seismic.compat import resolve_replay
from seismic.evaluation.first_break_legacy import compare_first_break_frozen
p = resolve_replay("configs/reproduction/first_break/halfmile_unet.yaml")["params"]
actual = json.loads(Path("/work/replayed-halfmile/metrics_summary.json").read_text())
comparison = compare_first_break_frozen(actual, "/reference/halfmile-unet/metrics_summary.json", p["frozen_summary_sha256"])
print(comparison["status"])
```

比较全部13项历史指标和3项测试身份，共16项/模型；本次相同PyTorch/CUDA批次实现下精确比较（零容差），不自动放宽来兼容其他数值环境。三模型共48项通过。无冻结完整概率数组，不宣称逐点预测复现。其他seed、其他数据集及plus/联合训练权重尚未纳入；验收报告（维护资料不随本仓库分发）。

## C4b：DnCNN-Seg / DSU-Net / STUNet / HUNet

使用上文已导入的同一个halfmile.h5，依次选择first_break/halfmile_{dncnn_seg,dsu_net,stunet,hunet}.yaml。四份正式材料均在 `first_break_picking_single_dataset_grouped/by_dataset/halfmile_valid/{model}/seed42/checkpoints/best.pt`，epoch18/11/19/12；相对路径和固定摘要（维护资料不随本仓库分发）。

```bash
seismic-predict /data/halfmile/hunet/seed42/checkpoints/best.pt /work/halfmile.h5 --compatibility configs/reproduction/first_break/halfmile_hunet.yaml --runtime replay-hunet-runtime.yaml
```

runtime只填新output_dir、device=cuda、num_threads=2；依旧跨段batch64、3236patch。HUNet新接口返回显式fused/sides，历史loss含0.2×5个side损失，12个预测指标与最终HDF5仅使用fused。普通训练的完整段评价仍为独立科学口径。

指标比较沿用上文compare_first_break_frozen，将model名和对应冻结路径替换。四份各16项精确一致，共64项；与C4a合计七份112项。结果汇总见七种初至网络（维护资料不随本仓库分发），实施证据见C4b报告（维护资料不随本仓库分发）。完整模型训练效果、其他历史实验和冻结逐点概率不在此结论内。

## C5混叠代表与原U-Net匹配批次

`blending/t02_mod_unet.yaml` 对应T02_mod/seed42/epoch195，输入和clean标签每270道一集；来源导入见[混叠配置](../blending/README.md)。`random_noise/segc3_unet.yaml` 对应原gaussian_snr5_seed42，显式跨道集batch192；原CPU4配方仍保留。两者只接受固定材料，普通train/predict不要求这些身份摘要。

```python
import csv, json
from pathlib import Path
from seismic.api import predict
from seismic.compat.selected_blending import PROTOCOL
from seismic.evaluation.blending_replay import compare_blending_frozen
from seismic.evaluation.replay import compare_frozen

run = predict("/weights/blending-noise-suppression/models/unet/T02_mod_seed42/best.pt",
    "/data/t02_mod_pair.h5", compatibility="configs/reproduction/blending/t02_mod_unet.yaml",
    runtime={"output_dir":"/runs/t02-history", "device":"cuda", "num_threads":2})
root = Path(run.output_dir)
summary = json.loads((root / "metrics_summary.json").read_text())
with (root / "metrics_per_shot.csv").open() as stream:
    rows = [{k: int(v) if k == "shot_idx" else float(v) for k, v in row.items()}
            for row in csv.DictReader(stream)]
comparison = compare_blending_frozen(summary, rows,
    "../seismic-benchmark-unified/results/reproduction/equivalence/canonical/blending-noise-suppression/unet/T02_mod_seed42",
    PROTOCOL["frozen_hashes"])
(root / "comparison.json").write_text(json.dumps(comparison, indent=2))

unet = predict("/weights/random-noise-attenuation/models/unet/gaussian_snr5_seed42/best.pt",
    "/data/seg45_clean.h5", compatibility="configs/reproduction/random_noise/segc3_unet.yaml",
    runtime={"output_dir":"/runs/seg45-unet-history", "device":"cuda", "num_threads":2})
# Read this run's summary/CSV in the same way, then use compare_frozen against
# baseline_manifest.json's frozen_relative_directory and sha256 mapping.
```

混叠965项通过（148 summary叶值精确、43行身份精确、774 CSV数值按原舍入预算）；原U-Net3711项全部通过且summary科学字段精确。输出均为原幅值HDF5，历史指标域单独记录；没有旧全量预测数组，不宣称逐点波形一致。C5报告（维护资料不随本仓库分发）、六任务入口表（维护资料不随本仓库分发）。

### 四基础混叠的固定入口（2026-11-04）

新增[DnCNN](blending/t02_mod_dncnn.yaml)、[ResUNet](blending/t02_mod_res_unet.yaml)、[Attention U-Net](blending/t02_mod_atten_unet.yaml)，连同原[U-Net](blending/t02_mod_unet.yaml)，均为T02_mod/seed42。日常完整预算训练配置在[混叠目录](../blending/README.md)，旧权重推理仍使用这里的固定处理与评价。五份选定材料（另含DDPM T02_comp）及结果见本轮验收（维护资料不随本仓库分发）。

单个基础网络可使用统一命令；例如DnCNN（runtime只填新output_dir、device和资源）：

```bash
seismic-predict /weights/blending-noise-suppression/models/dncnn/T02_mod_seed42/best.pt /data/t02_mod_pair.h5 --compatibility configs/reproduction/blending/t02_mod_dncnn.yaml --runtime runtime.yaml
```

其他网络同时替换权重目录和`blending/t02_mod_<name>.yaml`，不要只替换权重而保留U-Net协议。需要核对冻结结果时沿用上例的`compare_blending_frozen`；`frozen_hashes`改为`resolve_replay("configs/reproduction/blending/t02_mod_dncnn.yaml")["params"]["frozen_hashes"]`（从`seismic.compat`导入），冻结目录同样替换模型名。本轮四份均实际重推理43集/2580patch，各965项通过，其中各148个汇总叶值精确相同。DDPM保持[独立replay入口](../special/README.md)，protocol为`t02_comp`。

## 四基础插值与噪声DnCNN（2026-11-04）

新增`interpolation/segc3_{unet,dncnn,res_unet,atten_unet}.yaml`，各用对应旧best权重，输入完整shots10–18的1809集clean HDF5；`random_noise/segc3_dncnn.yaml`输入完整shots1–9 clean HDF5，按旧规则取201测试集。均使用现有`seismic-predict --compatibility`，不执行旧库脚本。

```bash
seismic-predict /weights/seismic-interpolation/models/unet_base/uniform/miss50/seed42/best.pt /data/shots10_18_clean.h5 \
  --compatibility configs/reproduction/interpolation/segc3_unet.yaml \
  --runtime /work/replay-runtime.yaml
```

`replay-runtime.yaml`提供`output_dir`（新目录）、`device: cuda`、`num_threads: 2`；机器路径与科学配置分离。其余插值权重在`seismic-interpolation-benchmark/models/{dncnn,res_unet,atten_unet}_seg_c3/uniform_miss50/seed42/best.pt`，替换对应配方及独立输出目录。U-Net/ResUNet/Attention U-Net保留旧全外部参考global尺度，DnCNN保留patch尺度；计算gain和旧频带仍用2 ms，实际来源元信息是8 ms。新正式训练配置在[插值目录](../interpolation/README.md)，不能混用两套处理。

5项新完整推理共32783个对照字段通过原预算；当前能力、边界和本机产物入口见验收报告（维护资料不随本仓库分发）。


## 面波四基础补齐（2026-11-04）

本批新增[U-Net](ground_roll/segc3_unet_level1.yaml)、[DnCNN](ground_roll/segc3_dncnn_level1.yaml)、[ResUNet](ground_roll/segc3_res_unet_level1.yaml)、[Attention U-Net](ground_roll/segc3_atten_unet_level1.yaml)，均选定SEGC3 level1.0/seed42。配方继续固定旧全源max_abs、noise监督/恢复、201集pooled clean域和旧频带2 ms；源元信息仍8 ms。新训练及原幅值评价使用[任务正式配置](../ground_roll/README.md)，不要仅换checkpoint而绕过固定身份。

```bash
seismic-predict /weights/ground-roll-attenuation/models/unet/level1.0_seed42/best.pt /data/ground_roll_pairs.h5 --compatibility configs/reproduction/ground_roll/segc3_unet_level1.yaml --runtime runtime.yaml
```

另外三种同时替换权重目录和配方名，runtime只填新output_dir、device和资源。比较继续使用本页C2b例子的compare_paired_frozen，读取对应resolve_replay的frozen_record_sha256；冻结文件路径见扩充材料清单（维护资料不随本仓库分发）。Attention U-Net的历史batch128，其余32。历史推理均用原始input/面波配对文件；日常原幅值评价另需明确clean参考。八个选定普通/特殊方法的实际验收与边界见面波报告（维护资料不随本仓库分发），特殊方法沿各自replay入口。

## 多次波四基础补齐（2026-11-04）

新增`multiples/total_nodw_{unet,dncnn,res_unet,atten_unet}.yaml`，对应seed42、best epoch177/152/192/192，合计六协议。四基础复用DNNDAT的全源max_abs、256×512、batch32、scalar pooled和binned gather合同，仅绑定各自材料/模型。SAGAN仍用原mean_std合同，两原协议身份不变。

```bash
seismic-predict /data/model-checkpoints/multiples-attenuation/models/unet/seed42/best.pt /work/multiples_pair.h5 --compatibility configs/reproduction/multiples/total_nodw_unet.yaml --runtime replay-unet-runtime.yaml
seismic-predict /data/model-checkpoints/multiples-attenuation/models/dncnn/seed42/best.pt /work/multiples_pair.h5 --compatibility configs/reproduction/multiples/total_nodw_dncnn.yaml --runtime replay-dncnn-runtime.yaml
seismic-predict /data/model-checkpoints/multiples-attenuation/models/res_unet/seed42/best.pt /work/multiples_pair.h5 --compatibility configs/reproduction/multiples/total_nodw_res_unet.yaml --runtime replay-res-unet-runtime.yaml
seismic-predict /data/model-checkpoints/multiples-attenuation/models/atten_unet/seed42/best.pt /work/multiples_pair.h5 --compatibility configs/reproduction/multiples/total_nodw_atten_unet.yaml --runtime replay-atten-unet-runtime.yaml
```

各runtime提供独立新output_dir、device和资源，仍需完整638炮input/target来源。比较使用C2b示例的compare_paired_frozen，按所属resolve_replay读取frozen_record_sha256；材料路径见c2c清单（维护资料不随本仓库分发）。六份本轮各64测试炮实际重新推理，每份46冻结字段精确一致；旧完整波形不可用，不声称逐点相同。本轮完整报告（维护资料不随本仓库分发）。正式训练的train-only状态与新4 ms原幅值评价另见[任务流程](../multiples/README.md#从数据到结果)。
