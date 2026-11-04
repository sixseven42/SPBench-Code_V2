# 结果评价与总体汇总

metrics.py 拥有 evaluate_prediction 与 aggregate_gathers，只计算声明域的指标/归约，不训练、不读权重、不决定 patch 或恢复。首验支持 mse/mae/snr；参考旧 utils/metrics.py 的误差与能量比公式，新主线明确使用原幅值 float64 有效点，不能当旧归一化域历史指标。

| 参数 | 类型／必需／默认 | 作用与限制 |
| --- | --- | --- |
| evaluate_prediction: prediction,target | 同形数值 ndarray，必填 | 预测与原域参考；eligible 点必须有限 |
| coverage,prediction_valid | 同形 bool ndarray，必填 | 实际覆盖与预测存在分开 |
| label_valid | 同形 bool，可选 None | None 为所有参考有效，不把漏预测当标签无效 |
| metrics | 名称序列，可选 mse/mae/snr 全部 | 只接受这三项已实现公式 |
| aggregate_gathers: rows | 逐道集结果列表，必填 | 道集等权；分别报告有限项参与数量、不可用道集数量 |

有效评价总体为 coverage & label_valid，保存 eligible_elements；其中任何预测缺失即该道集不可用，不通过缩小分母让分数变好。没有 eligible 点也不可用。mse=mean(error²)，mae=mean(abs(error))；snr=10log10(sum(target²)/sum(error²))，保留零噪声/零信号边界为 JSON null 加明确 +inf/-inf/nan 分类。汇总单列 finite_gather_counts，非有限项不悄悄写成有限值；不能将这种新主线汇总拿去替代旧协议归约。

最小：

```python
import numpy as np
from seismic.evaluation import evaluate_prediction, aggregate_gathers
x = np.ones((2,3)); valid = np.ones_like(x,dtype=bool)
row = evaluate_prediction(x*.9,x,coverage=valid,prediction_valid=valid)
summary = aggregate_gathers([row])
```

真实使用由 predict 在 output_meaning 与 target FieldSpec 一致时调用，输出每道集 JSON/CSV 和等权汇总；无标签不造指标，预测可成功。误配意义、形状或未实现指标给具体错误；首批完整道集初至评价见下文；SSIM、AVO等其他域未加入普通评价。

新增 metric 要定义域、适用参考、有效总体、缺失和非有限语义，再扩展参数 schema、实现公式/独立预期测试及相应任务后处理；不把任务名当通用允许列表。更改归约影响科学意义，须显式协议身份。验证：`.venv/bin/python -m pytest -q tests/workflow/test_workflow.py tests/workflow/test_evaluation.py`。

## 保留的历史归一化域评价

replay.py 提供 `evaluate_replay(noisy,prediction,reference, *,metrics,metric_params,binned_params,dt)`，所有参数必填。三数组为同形非空有限 `[gather,trace,time]`，历史 after-overlap 归一化域，不是普通原幅值指标。metrics 顺序、scalar/binned 参数和 dt 来自 compat 的 schema-checked 配方，完整参数表及 const 嵌套值见 compat README。返回 `(summary, rows)`；完整 test 聚合，固定 scalar float32 归约/舍入、能量及频带诊断，dt 只进入频率指标。缺预测/非有限数据拒绝，不能忽略后报历史通过。

`compare_frozen(summary,rows,frozen_directory)` 三参数必填，读取 metrics_summary.json 和 metrics_per_shot.csv；不读模型/训练数据，返回 status、逐 cell 比较、失败列表、预算与范围。汇总采用 abs_limit+1e-4×abs(ref)，snr/psnr 的 abs_limit=1e-3、ssim=1e-4、其余0；CSV 额外加原 token 最后一位的半单位舍入界。行数、序号、列集合精确匹配，全部指标和 noise metadata 比较；耗时不属于科学指标。它不能声称缺失的冻结波形逐点相同。最小/真实命令见 configs/reproduction/README.md。

私有 `_legacy_scalar.py`（NumPy scalar/SSIM）、`_legacy_energy.py`、`_legacy_frequency.py`、`_legacy_metrics.py` 的纯数值实现审查迁自旧提交 2a8525bf4de3ade09f79825c08f50877028055ec，原路径 utils/metrics.py、utils/eb_wse_metrics.py、utils/fb_fre_metrics.py、utils/inference/metrics.py；移除旧注册/无用变量/演示，改成本包导入并格式化。SSIM 引用 Wang et al., IEEE TIP 2004。SciPy 高斯滤波现在是明确 replay 依赖，不保留随安装环境悄悄切换的箱式 fallback；数学对照实际覆盖高斯路径。

扩展指标/参数需先定义自己的域、归约、有效性与 schema，并测试独立预期和历史对照；普通原幅值评价不因这些私有历史实现改变。新增冻结比较不能放宽现有预算，新的协议单列。验证 `SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/workflow/test_replay.py` 精确比对旧 scalar、SSIM、EB、FB；正式运行不导入旧包。

## B阶段：评价组件与完整道集初至

`components.py`提供`resolve_evaluation(block)`，block必填。返回注册Component和完整params，构造器`.implementation(params)`建立评价器；`validate(interpretation,config)`校验域，`evaluate(result,record,config)`接受预测PredictionRecord、原GatherRecord及解析配置，返回逐道集dict或无参考时None，`aggregate(rows)`返回总体dict。以上参数均必填。注册名`waveform`沿用原公式/道集等权；`none`无参数，显式关闭评价；`first_break_picks`以完整道集取点作为评价位置，以采样点索引作为数值域。三者独立于模型、推理和writer。

旧`evaluation: {metrics: [...]}`仍保留原配置身份，新配置使用`{name,params}`，不能混写。评价器声明的domain与结果解释匹配；初至不能调用原幅值MSE。无标签预测仍成功，metrics_status=not_applicable；有标签但无有监督到时则unavailable。

<!-- BEGIN GENERATED PARAMETERS -->
### Waveform evaluation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `reference_field` | "string" | no | — | {"minLength": 1} | Original-amplitude mapped reference; omission retains target without changing legacy identity. |
| `metrics` | "array" | no | ["mse", "mae", "snr"] | {"uniqueItems": true} | Original-amplitude metrics with equal-gather aggregation. |

### First-break evaluation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `metrics` | "array" | yes | — | {"minItems": 1, "uniqueItems": true} | Pick metrics; errors are conditional on a produced supervised pick. |
| `tolerances` | "array" | no | [] | {"uniqueItems": true} | Inclusive hit tolerances in samples; nonempty when hit_rate is selected. |

### Full waveform evaluation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `reference_field` | "string" | no | "clean" | {"minLength": 1} | Independent original-amplitude reference field. |
| `input_field` | "string" | no | "input" | {"minLength": 1} | Original-amplitude observation for before/after diagnostics. |
| `metrics` | "array" | no | ["mse", "mae", "snr", "psnr"] | {"minItems": 1, "uniqueItems": true} | Original-amplitude scalar metrics; PSNR uses the valid reference maximum absolute amplitude. |
| `energy_bins` | "array" | no | [[5, 20], [20, 40], [40, 70], [70, 100]] | {} | Reference energy rank-percentile intervals; empty disables energy diagnostics. |
| `energy_smooth_sigma` | "number" | no | 1.0 | {"minimum": 0} | Gaussian sigma in samples for the reference energy map. |
| `frequency_bands` | "boolean" | no | true | {} | Enable reference-derived frequency diagnostics using source dt_seconds. |
| `frequency_threshold` | "number" | no | 0.001 | {"exclusiveMinimum": 0, "maximum": 1} | Effective-band threshold relative to peak mean reference spectral power. |
| `frequency_ratios` | "array" | no | [0.2, 0.3, 0.3, 0.2] | {"minItems": 1} | Positive frequency band width fractions summing to one. |
| `frequency_names` | "array" | no | ["low", "mid", "high", "very_high"] | {"minItems": 1, "uniqueItems": true} | Unique names aligned with the frequency width fractions. |
| `epsilon` | "number" | no | 1e-08 | {"exclusiveMinimum": 0} | Retained band NE and frequency-energy denominator stabilization; scalar SNR/PSNR keep exact zero-error limits. |
<!-- END GENERATED PARAMETERS -->

初至首批协议身份为`complete_gather_binary_step_pooled_trace_v1`，与旧patch/batch历史评价分别记录，不声称完整历史实验等价：

1. 参考`target`的meaning须为`first_break_step_mask`，float/bool二维[trace,time]。`step_target_picks(target,label_valid=None)`要求有效位置为0/1；完整有效道必须是非递减阶跃。有效标签中的负数、NaN、连续概率或反向跳变报错，不自动解释为ignore。
2. 全零完整标签记`no_arrival_label_traces`，含无效标签位置的道记`incomplete_label_traces`，两类互斥且不进入到时分母；无效位置可为NaN。全一标签是采样点0处的有效初至。二值标签可以在valid位置参与训练，但到时评价只接受完整明确的真值。
3. coverage=成功检出有真值道数/全部有真值道数。命中采用`abs(pred-target)<=tolerance`，分母同上；漏检算失败。MAE/RMSE/MBE仅对成功检出的有真值道计算，MBE为pred-target；全部漏检时这三个值为null，检出率/命中率为0。
4. 汇总先加总有监督/成功检出/漏检/排除计数、绝对/平方/带符号误差和各容差命中数，再算总体。不同道集不能简单等权平均。JSON保留各项充分统计量、逐道集结果、协议和域；新组件配置还记录解释/评价参数、checkpoint哈希及选中/有参考道集数；CSV保留每道集分母、排除数量及指标。无参考的道集不生成假分数。

最小片段：`evaluation: {name: first_break_picks, params: {metrics: [coverage, hit_rate, mae_conditional], tolerances: [1, 3]}}`。真实运行命令和输入标签声明见[初至配置](../../../configs/first_break/README.md)。初至指标单位为sample；物理秒结果可输出，但本协议不改为秒单位误差。

扩展：新增评价器注册evaluation族的唯一schema/构造器，实现上述三个方法及metric_names/count_columns属性；明确可接受domain、参考含义、缺失分母和总体归约，加入手算与闭环证据。新增科学域或历史归约单列协议；原历史归一化评价继续由replay拥有，任意metric_point/lineage图及旧初至patch评价未在本批迁入。阈值属于推理解释，评价不再用另一阈值重新取点。

验证：`.venv/bin/python -m pytest -q tests/workflow/test_inference_contract.py tests/workflow/test_evaluation.py tests/test_docs.py`。初至分母/条件误差公式参考旧`engine/evaluation/first_break.py`的corrected完整段协议（2a8525b），本库新增完整二值标签规则及其显式实验身份；不能套用旧`_compute_pick_metrics`或legacy patch协议的其他分母。

## 独立波形评价参考

`waveform.params.reference_field` 为可选字符串，无注入默认值；省略时读取 target，保持已有配置身份。它指定映射后的原始来源字段及该字段自己的 validity，不指定训练目标。例：`evaluation: {name: waveform, params: {reference_field: clean, metrics: [mse, mae, snr]}}`；训练可预测 noise，解释器逆处理后执行 input−noise，最终与原始 clean 比较。参考需二维 trace/time、实数数组，与预测同形状且 FieldSpec.meaning 等于最终输出 meaning；有效性为同形状 bool。模型输入统计不读取该参考。

`evaluate_test` 要求匹配参考，缺失或语义不符失败；`predict` 保留无匹配参考时 not_applicable。图像也使用同一 reference_field。新增字段先完成导入/角色映射及有效性，再选择配置；不因字段名为 clean 就猜语义。验证：`tests/workflow/test_test_execution.py` 的九种组合以目标 oracle 检查原幅值 clean 恢复与独立参考，外部有/无参考预测精确一致；真实九组为新流程验收，不冒称历史数值复现。

## C2b历史pooled配对评价

paired_replay.py 拥有 `evaluate_paired_replay(noisy,clean,predicted, *,metrics,metric_params,binned_params,dt)` 和 `compare_paired_frozen(actual,frozen_file,expected_sha256)`，只算已声明域的指标或比较，不读权重、不构造标签、不推理。前者要求同形非空有限float数组[gather,trace,time]，把道集/道合成一个样本，保持时间轴；调用已有_legacy_metrics，返回before/after/after_binned。完整指标参数由[compat生成表](../compat/README.md)中的metrics/metric_params/binned_params/legacy_evaluation_dt绑定，不另有默认科学参数。

所有201测试道集共同决定历史标量、EB分位区间和平滑、FB频带；不能用逐道集平均代替。数据已在input global归一化clean域；函数不执行逆处理，输出float标量及向量。纯新实验的原幅值逐道集评价不变。来源为旧tools/evaluation/paired_noise/common.py的pooled调用及既有_legacy_metrics数学，旧代码只作审查/测试参考。

比较先核验冻结JSON SHA，再递归核对全部键、向量形状和元信息；数值预算沿用relative1e-4，snr/psnr额外absolute1e-3、ssim1e-4、其他0。没有额外舍入补偿；num_params_m和文本身份精确比较。返回status/compared_cells/failures/comparisons/limits/scope；缺键或超差失败，不能靠汇总平均掩盖。只有冻结pooled结果，不制造不存在的逐道集基准。

最小用法：`compare_paired_frozen(summary, frozen_path, params["frozen_record_sha256"])`；完整真实调用见[复现命令](../../../configs/reproduction/README.md)。扩展别的评价域先保存明确身份和同域基准，再增加对应总体/字段/比较测试；不要放宽现有预算。验证：`.venv/bin/python -m pytest -q tests/workflow/test_paired_replay.py tests/workflow/test_replay.py`；覆盖pooled数学、真实差值失败、hash和结构拒绝。历史结果的有效范围见C2b报告（维护资料不随本仓库分发）。

## 成对历史评价的总体

paired_replay.py 的 `evaluate_paired_replay(noisy, clean, predicted, *, metrics, metric_params, binned_params, dt, binned_population="pooled", reference_peak_quantile=None)` 要求三份完整有限同形 `[gather,trace,time]` 数组。scalar保持pooled；新增binned_population=gather保留EB/FB的原道集轴，默认pooled保持面波协议不变。reference_peak_quantile默认None使用固定metric_params，指定(0,1]时以abs(clean)的该分位数覆盖PSNR峰值、两倍峰值覆盖SSIM范围；不修改调用者参数，不从预测结果拟合峰值。

旧多次波SAGAN明确使用gather分组和.999参考分位数；DNNDAT使用gather分组、固定峰值1/范围2。指标位于legacy-v1归一化差值clean域，原幅值HDF5另保存；旧dt=.002只用于历史频率诊断，不冒充源dt=.004。`compare_paired_frozen`仍逐叶检查记录，离散身份/参数量精确、数值沿用既有容差，缺键或超差失败。本批两份46字段精确一致，不代表没有存档的逐点波形也已对比。

验证：`tests/workflow/test_multiples_replay.py` 区分gather/pooled分组、检验峰值/范围与参数不变；原面波回归见 `tests/workflow/test_paired_replay.py`。未知总体和非法分位数明确失败；若新增评价总体须单独声明，不能静默覆盖已有协议。

## C2d逐道集插值冻结比较

`replay.compare_frozen(summary, rows, frozen_directory, *, layout="denoising", expected_hashes=None)`新增可选layout=interpolation及expected_hashes文件名→SHA映射；默认原去噪结构与数值预算保持。插值layout比较flat summary的全部科学字段和metrics_per_shot.csv全部有序行；仅inference_time_seconds排除。hash提供时先验证冻结文件，键集/频带向量长度/行数/shot_idx/列不符或非有限CSV值明确失败。

沿用相对1e−4、SNR/PSNR绝对1e−3、SSIM绝对1e−4，CSV再允许每个已显示token末位的半单位舍入误差；不因新模型放宽阈值。三份历史数据每份1809×5行指标+33个summary叶值，共9078比较项；逐道集身份另外精确校验。没有冻结全波形，不宣称逐点预测一致。

旧插值评价的gain后完整参考/预测用同一全源参考max_abs归一化，scalar在每道集所有位置计算再取均值，binned保留gather轴；不把缺失位置mask用于本批replace_observed=true协议。原幅值的新训练指标则仍走普通waveform评价，两域不能混称。扩展别的mask总体或输出保留规则应另建显式身份，不能仅改指标名。

验证：`tests/workflow/test_interpolation_replay.py` 检验舍入、时间排除、错行/错hash拒绝；原去噪比较由 `tests/workflow/test_replay.py` 回归。对应正式协议和执行命令见[复现配置](../../../configs/reproduction/README.md)。

## C4a固定初至patch评价

`first_break_legacy.py` 拥有 `legacy_patch_values(logits,target,target_pick)` 和 `LegacyBatchAccumulator`。只用于 selected_halfmile 三份固定协议；不注册为普通 first_break_picks。参数和材料唯一来源是 [compat schema](../compat/README.md)。输入为有限 float32 B1HW logits/target 及 BH int64 target_pick；target=-1 忽略，target_pick=-1 无本窗口到时真值。来源为旧 utils/metrics.py、utils/losses.py 的初至计算顺序，阈值0.5、像素Dice/IoU eps1e-6，loss为0.5 BCE＋0.5 Dice（smooth1）。

每批返回 loss、dice/iou/f1、HitRate1/3/5/7/9px、MAE/RMSE/MBE、GatherCoverage 共13个标量。旧 MAE/RMSE/MBE 包含漏检值−1与真值的误差；命中仍要求检出。无有效总体返回 NaN，累加器只汇总有限项，按实际 batch_size 加权；不是按有效道数池化，也不是全段条件误差。末尾不足64的批次按实际样本数计权。原始整道首次到时先确定，再判断是否落在 patch 时间窗；截取后全1不能重造0点初至。

输出完整段概率与到时由共享解释器保存，仅旧 patch 指标用于冻结历史对照。普通新评价继续用用户确认的全零/不完整标签排除、漏检计失败、误差仅检出道规则。扩展其他历史协议须独立绑定材料和字段语义，不改变本核或普通新分母。测试：`SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/workflow/test_c4a_legacy.py`；包含旧纯核精确数学及窗口边界。

`compare_first_break_frozen(actual,frozen_file,expected_sha256)` 验证冻结摘要身份后，精确比较13项test字段及best_epoch/n_test_patches/input_source，共16项；缺字段、改值、非有限值或摘要身份不符拒绝/返回失败。当前匹配的GPU/批次记录逐值精确，无误差预算；其他设备不据此自动承诺通过。返回status/compared_cells/failures/comparisons/comparison/scope，调用例见复现配置文档。材料外的墙钟/路径不混入科学比较。

C4b扩展：`legacy_patch_values(logits,target,target_pick, *,sides=None,side_weight=0.0)` 保持原缺省值；仅显式正side_weight要求非空side Tensor序列并把每个旧BCE Dice加到loss。共用 `legacy_bce_dice(logits,target)` 保留逐批Tensor归约及累加顺序，不能把各分支先转Python float再相加。sides必须与target同形有限；除loss外其余12指标始终只看主logits。HUNet固定协议取0.2、5分支，其余六初至协议不启用该字段；schema常量和默认由compat拥有。旧BCE Dice及HUNet loss均与独立旧核精确核验。比较仍为原13指标＋3身份，不改变容差。

## C5固定B1混叠指标

`blending_replay.py` 拥有 `evaluate_blending_replay(inputs,predictions,references,params)` 和 `compare_blending_frozen(summary,rows,frozen_directory,expected_hashes)`；属于固定历史评价，不新增普通指标注册名。三数组须同形有限float32 `[gather,trace,time]`，域为输入归一化后的重建道集。params必填且由[固定协议schema](../compat/README.md)唯一维护：metrics、metric_params、binned_params、legacy_evaluation_dt及snr_min_signal_energy均实际消费。

复用既有六种scalar和EB/FB核；SafeSNR保留旧engine/evaluation/blending.py（参考2a8525b）float32顺序：每集mean(reference²)低于1e-8排除，误差功率以1e-12下限保护；分别统计input/denoised有限有效集数，无有效集报错。delta先逐集相减后nanmean，汇总按旧精度序列化。返回(summary,rows)：summary含三角色metrics/binned、计数、每集元素数、指标位置/域/聚合身份；rows含shot_idx及18个逐集scalar。普通原幅值waveform评价不受影响。

比较先检查两个冻结文件摘要，汇总全部科学字段及身份精确比较（仅忽略runtime）；CSV的shot_idx/顺序/列/数量精确，数值沿既有相对1e-4、SNR/PSNR绝对1e-3、SSIM绝对1e-4以及显示末位半单位预算。历史SafeSNR无效项仅允许双方NaN；其余非有限值失败。结果含status/compared_cells/exact_summary_cells/failures/comparisons/scope。没有冻结全波形，指标通过不等于逐点预测对照。

真实调用见[混叠复现命令](../../../configs/reproduction/README.md)。验证：`SEISMIC_REFERENCE_ROOT=../seismic-benchmark-unified .venv/bin/python -m pytest -q tests/workflow/test_blending_replay.py`，含独立旧评价、零能量、身份/错序/错指标/错摘要。新增历史评价规则另立协议，不修改普通评价或其他固定历史语义。


## 原幅值完整评价 waveform_full

full_waveform.py拥有FullWaveformEvaluation与FULL_WAVEFORM_SCHEMA，components.py只注册`waveform_full`。输入为恢复/拼接后的PredictionRecord、对应原始GatherRecord；二维数值[trace,time]，coverage/prediction_valid/validity为同形bool。只接受original_amplitude；不负责网络归一化、恢复或训练loss，不写死采样间隔。不改变waveform或历史replay。

最小块：`evaluation: {name: waveform_full, params: {reference_field: clean}}`。无已知dt且只需其他指标可显式设frequency_bands=false；energy_bins=[]关闭能量带。真实例子是[segc3_dncnn.yaml](../../../configs/random_noise/segc3_dncnn.yaml)，其余8份同组配方使用相同评价。完整参数唯一来源为本页生成表/schema。

- scalar：MSE=mean((pred−clean)²)，MAE=mean(abs(pred−clean))，SNR=10log10(sum(clean²)/sum(error²))。PSNR=10log10(max(abs(clean))²/MSE)，峰值逐道集取有效clean，input/pred共用；不再归一化。
- EB-WSE：复用_legacy_energy.py；clean非零点按sqrt(Gaussian(clean²,sigma))稳定排序，以排名分位选取各区。每带SNR及NE=RMS(error)/(RMS(clean)+epsilon)，不以预测决定区域。默认排除最弱0–5%及零值；各带样本数保留。
- FB-FRE：复用_legacy_frequency.py；沿时间FFT，道间平均功率达到峰值×threshold的频率定上下限，按ratios连续划分，每带采用宽度10%的余弦过渡。SNR=10log10(Eclean/(Eerror+epsilon))，NE=sqrt(Eerror)/(sqrt(Eclean)+epsilon)，energy_ratio=该带clean能量/(整集clean能量+epsilon)。该占比描述参考，不是预测能量/参考能量。dt_seconds来自每个源道集；本批SEG45为0.008 s。

**新协议`original_amplitude_reference_bands_v1`逐clean道集确定频带**，input与pred共用；旧replay按整个测试clean集合确定频带且沿用2 ms、clean尺度评价。新汇总中同名频带表示相对低/中/高频位置，未必是同一Hz范围；比较绝对频率应读每集frequency_bands_hz，不把新旧数值当同协议。保留旧纯数值核并不表示旧完整报告逐值复现。

输出每行values为预测，input为输入评分，delta=预测−输入（MSE/MAE/NE下降较好，SNR/PSNR上升较好）；metadata含峰值、dt、频带Hz、样本数及nonfinite分类。reference缺失或物理含义不匹配返回None；无标签预测可正常输出。scalar有效域为coverage∩标签有效域，域内缺预测使该行不可评分；input另检查自己的有效性。分带要求整个道集覆盖、标签和预测有效，缺任一则band_status=unavailable_incomplete_gather，不用零填造FFT。标为有效的NaN/Inf报错。

完美非零clean的整体SNR/PSNR为+inf；全零clean且无误差为nan，有误差为−inf。JSON以null加nonfinite保存，汇总只对各指标的有限道集等权平均，同时保存finite_gather_counts、unavailable_gathers。分带沿原epsilon公式，非有限同样记录；不取假有限上限。不足两点的时间轴无法建立频带，应关闭频带项或提供合法时间序列。

扩展指标需在所属schema登记选择、定义域/总体/边界、实现逐集和汇总，再更新注册和生成文档；新增频带科学定义应另标协议，不改旧replay。验证：`python -m pytest -q tests/workflow/test_full_waveform.py tests/workflow/test_training_monitor.py tests/test_docs.py`，独立公式、旧核、8/2 ms、无标签/缺有效域及短训练覆盖。


2026-11-04共享标签解释：`step_target_picks`纯函数迁至processing.first_break_labels供损失有效性构造与评价共同使用，本模块保留原导出；实现AST未变，原公共调用和历史协议不变。可选`first_break_label_validity`只在train/validation派生整道全零ignore，test评价仍读取原标签，`no_arrival_label_traces`不会改记为incomplete。详见[处理合同](../processing/README.md#初至完整道标签的损失有效性)。
