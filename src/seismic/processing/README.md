# 信号与样本构造基础

当前实现归一化、固定网格 patch、拼接、随机身份与有序 Pipeline；数据加载和共享训练由各自模块拥有。`normalization.py` 拥有 Normalizer/NormalizationState/validate_statistical_isolation；`patches.py` 拥有 plan_patches/extract_patch/OverlapAccumulator；`randomness.py` 拥有 source_rng；schema.py 为唯一参数定义。私有 `_kernels.py` 保留旧数值公式，不直接作为公开组件注册完成的证据。

使用入门见[归一化参考](../../../docs/reference/normalization.md)，包含公式、配置例子与逐项中文参数说明；本页保留开发接口与验证约定。

## 归一化范围与状态

Normalizer(params, *, input_field) 的 input_field 是必填 str，必须等于 state_source。当前输入决定统计，标签不能决定输入尺度；apply_to 表示希望变换的字段（实际原语 apply 一次一个数组，完整流水线需消费字段列表）。

<!-- BEGIN GENERATED PARAMETERS -->
### Normalization

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `method` | "any" | yes | — | {"enum": ["max_abs", "minmax", "mean_std", "pan2020_symmetric"]} | Reference normalization formula. |
| `scope` | "any" | yes | — | {"enum": ["global", "gather", "trace", "patch"]} | Statistic population; patch currently supports max_abs only. |
| `epsilon` | "number" | no | 1e-06 | {"exclusiveMinimum": 0} | Positive denominator floor saved with state. |
| `state_source` | "string" | yes | — | {"minLength": 1} | Current input field used to fit statistics; never a current label. |
| `observed_mask` | "string" | no | — | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | Optional aligned input observation field: bool or numeric 0/1, where 1 means observed. Excludes missing points from fit statistics; requires missing_fill. |
| `missing_fill` | "number" | no | — | {} | Explicit finite normalized-domain fill for unobserved input points; required exactly when observed_mask is set. Does not mask targets or predictions. |
| `apply_to` | "array" | yes | — | {"minItems": 1, "uniqueItems": true} | Aligned fields transformed with the same state. |

### Patch

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `size` | "array" | yes | — | {"maxItems": 2, "minItems": 2} | Patch trace/time shape; undersized gathers are right-padded. |
| `stride` | "array" | no | — | {"maxItems": 2, "minItems": 2} | Explicit two-axis stride; mutually exclusive with overlap. |
| `overlap` | "number" | no | — | {"exclusiveMaximum": 1, "minimum": 0} | Stride becomes max(1,round(size*(1-overlap))) per axis. |

### Step

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `id` | "string" | yes | — | {"minLength": 1} | Unique state and step identity. |
| `name` | "string" | yes | — | {"minLength": 1} | Registered processing component. |
| `params` | "object" | yes | — | {} | Component-owned parameter mapping. |
| `resolved_stride` | "array" | no | — | {"maxItems": 2, "minItems": 2} | Recorded computed stride; must agree with builder parameters. |
| `stages` | "array" | no | ["train", "validation", "test", "predict"] | {"minItems": 1, "uniqueItems": true} | Explicit executing stages; scientific transforms used for prediction must include predict. |

### Time gain

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `apply_to` | "array" | yes | — | {"minItems": 1, "uniqueItems": true} | Aligned fields receiving time gain. |
| `power` | "number" | no | 1.0 | {} | Exponent of max(t,dt)**power, inherited from the reference. |
| `t0_seconds` | "number" | no | — | {} | Explicit fallback when source time origin is absent. |

### Clip

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `state_source` | "string" | yes | — | {} | Prediction input used for local percentile fitting. |
| `apply_to` | "array" | yes | — | {"minItems": 1, "uniqueItems": true} | Aligned fields clipped with the input threshold. |
| `threshold` | "number" | no | — | {"minimum": 0} | Fixed absolute threshold; exclusive with percentile. |
| `percentile` | "number" | no | — | {"exclusiveMinimum": 0, "maximum": 100} | Current input absolute percentile; per current gather or real patch. |

### Noise

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `source` | "string" | yes | — | {} | Explicit clean experimental source. |
| `output` | "string" | yes | — | {} | Constructed observed input field. |
| `kind` | "any" | yes | — | {"enum": ["gaussian", "poisson"]} | Reference noise formula. |
| `snr_db` | "number" | yes | — | {} | Per-current-view variance SNR in dB. |
| `refresh` | "any" | no | — | {"enum": ["fixed", "per_epoch"]} | Omitted means fixed (legacy identity unchanged). per_epoch refreshes training noise only; validation/test remain fixed. |
| `seed` | "integer" | yes | — | {"minimum": 0} | Explicit source-identity RNG seed. |

### Trace mask

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `source` | "string" | yes | — | {"minLength": 1} | Stored or mapped complete experimental reference field. |
| `output` | "string" | yes | — | {"minLength": 1} | Constructed incomplete waveform input. |
| `observed_mask` | "string" | yes | — | {"minLength": 1} | Constructed bool trace/time field; True means observed. |
| `mode` | "any" | yes | — | {"enum": ["random", "uniform", "continuous"]} | Whole-gather trace removal rule. |
| `missing_ratio` | "number" | no | — | {"exclusiveMaximum": 1, "exclusiveMinimum": 0} | Random/continuous fraction; half-up rounding then clamp to [1,n-1]; exclusive with missing_traces. |
| `missing_traces` | "integer" | no | — | {"minimum": 1} | Exact random/continuous missing count; must be below each gather size. |
| `uniform_stride` | "integer" | no | — | {"minimum": 2} | Uniform mode keeps every kth trace; required only for uniform. |
| `offset` | "integer" | no | — | {"minimum": 0} | Uniform first retained trace, zero-based; omitted means 0; below stride and gather size. |
| `start` | "integer" | no | — | {"minimum": 0} | Fixed continuous start, zero-based; omit for a seeded random start. |
| `seed` | "integer" | no | — | {"minimum": 0} | Required only for stochastic positions; stable source identity RNG. |
| `refresh` | "any" | no | "fixed" | {"enum": ["fixed", "per_epoch"]} | Default fixed mask; per_epoch refreshes stochastic training positions only; validation/test stay fixed. |

### First-break label validity

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `field` | "string" | yes | — | {"minLength": 1} | Existing first_break_step_mask supervision field; never a model input. |

### Target

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `source` | "string" | yes | — | {} | Explicit reference field. |
| `output` | "string" | yes | — | {} | Target field to construct. |
| `kind` | "any" | yes | — | {"enum": ["copy", "residual"]} | copy(source) or input-source in the current domain. |
| `input` | "string" | no | — | {} | Observed input required for residual construction. |
<!-- END GENERATED PARAMETERS -->

| 接口参数 | 类型／必需／默认 | 精确作用 |
| --- | --- | --- |
| fit_local: array | 2D 实数 ndarray，必填 | 当前道集/道/patch 输入；不用于 global |
| fit_local: valid, identity | 同形 bool 或 None / JSON身份，可选，均默认 None | valid为输入统计选择范围（结构真实范围与可选观测mask的交集）；不以标签有效性计算输入统计；identity保存当前位置 |
| fit_training: manifest, read_training_view | SplitManifest / callable，必填 | 只请求 manifest.members.train；callback(ref) 返回经过前缀处理的 (array, fit_valid或None)，fit_valid含结构与可选观测范围 |
| fit_training: prefix_identity | 非空 str，必填 | 记录前置处理身份；避免不同数据视图的统计互用 |
| apply: array, state | ndarray / NormalizationState，必填 | 使用匹配参数状态，不重拟合；valid 可选同形 bool，默认 None |
| inverse: array, state, kind, valid | ndarray/state 必填；kind str 默认 signal；valid 同上 | signal/direct_noise 使用完整逆变换；residual 只恢复斜率，不加平移 |
| validate_statistical_isolation: manifest, uses_gather_statistics | manifest/bool，必填 | 道集上下文统计跨集合时拒绝并提示按道集划分或移到 patch 后 |
| NormalizationState | params: dict、stats: dict、population: dict、signature: str，均必填 | to_dict/from_dict 可序列化；验证参数身份、统计键/有限值/范围及 global 的 train 声明 |

global 流式统计使用 float64 Chan 合并，按有效点出现次数计数，训练内重叠 patch 计重复出现。保存训练成员/原修订/prefix/counting，验证/推理传入该状态，不允许本模块临时从新输入重拟合全局。gather/patch 使用当前输入本地统计；trace 是已有公式的每道范围。patch 当前仅 max_abs，其他公式明确未实现而非静默替换。非法/非有限有效点报错；invalid padding/label 点在运算前清零，网络域补齐保持 0。

带平移的残差 `T(x)-T(clean)` 直接使用斜率恢复，避免大均值下“两个逆变换再相减”的 float32 消去误差。直接变换的噪声 `T(noise)` 使用完整逆变换。当前原语不决定网络输出含义，调用者必须显式传 kind。复杂残差构造之后又做带平移的变换尚无自动 lineage；当前闭环验证覆盖单尺度 signal/direct_noise/residual，不能声称任意残差链已验收。

## Patch 与随机身份接口

- `Pipeline.plan_patches(key, shape)` 使用该流水线保存的 patchify 参数，输入及返回同下。
- plan_patches(key: GatherKey, shape: 正整数二元组, params: dict)，全部必填，返回 tuple[SampleRef]，不读取波形、不划分集合。网格末尾贴边，短尺寸才补齐；允许 stride 留空隙但不宣称完整覆盖。
- extract_patch(array: 2D ndarray, ref: SampleRef)，均必填，返回 (同 dtype patch, bool 结构有效范围)。按真实位置取值、右端补零。
- OverlapAccumulator(key, shape, *, dtype=np.float64)，key/shape 必填；浮点 dtype 可选。add(prediction, ref, *, prediction_valid=None) 要求同形预测和 ref；可选 bool 表明预测是否存在，与标签无效不同。finish() 返回 (原尺寸数组, bool coverage, int64 count)，未覆盖处 NaN，不伪装零值。重复 sample_id 拒绝。
- source_rng(record, *, input_field, seed, stage, step_id, sample=None, epoch=None)：前五项必填，sample/epoch 默认 None；使用源内容/组织索引/窗口及显式种子、阶段、步骤，PCG64；不使用新 HDF5 UUID/batch/worker。epoch 仅显式加入时改变随机结果，缺来源 hash 拒绝。

## 最小与组合例子

```python
import numpy as np
from seismic.processing import Normalizer
normalizer = Normalizer({"method":"max_abs", "scope":"gather", "state_source":"input", "apply_to":["input","target"]}, input_field="input")
x = np.arange(15, dtype=np.float32).reshape(3,5)
state = normalizer.fit_local(x)
y = normalizer.apply(x, state)
restored = normalizer.inverse(y, state)
```

```python
from seismic.data import GatherKey
from seismic.processing import plan_patches, extract_patch, OverlapAccumulator, Normalizer
key = GatherKey("example", 1, 0)
normalizer = Normalizer({"method":"max_abs", "scope":"patch", "state_source":"input", "apply_to":["input"]}, input_field="input")
refs = plan_patches(key, x.shape, {"size":[4,3], "overlap":0.5})
fusion = OverlapAccumulator(key, x.shape)
for ref in reversed(refs):
    patch, valid = extract_patch(x, ref)
    state = normalizer.fit_local(patch, valid=valid, identity=ref.sample_id)
    scaled = normalizer.apply(patch, state, valid=valid)
    # Replace scaled by the matching model prediction in an inference caller.
    fusion.add(normalizer.inverse(scaled, state, valid=valid), ref)
result, coverage, count = fusion.finish()
```

逆归一化在每块进入拼接前完成；shuffle 不改变状态对应。该例只展示数据往返；实际模型闭环见 tests/workflow/test_workflow.py。

## 复用、扩展与验证

数值内核来自旧库提交 2a8525bf4de3ade09f79825c08f50877028055ec 的 tools/preprocessing.py 和 tools/patching.py，移除注册/导入耦合、保留算法；NumPy 为运行依赖，无旧库 import。全局流式拟合参考 engine/data/sample_windows.py 的 Chan 统计；状态/有效范围/来源适配为新实现。旧 source-global 或 reference 统计不能自动当新训练隔离协议，历史转换另验收。

新增归一化参数：改 NORMALIZE_SCHEMA→消费和绑定 state→正/逆/边界测试→生成参数表。新增方法必须定义同一状态键和正逆/残差斜率，验证常量/零值/dtype/标签独立性。新增 sample builder 返回实际 SampleRef 与结构有效范围，划分模块无需复制；新增融合方式要说明覆盖/缺失和浮点误差预算。新增随机组件必须消费 source_rng 或明确历史 RNG 合同，不读全局随机状态。新增 pipeline 由本模块 owning 代码复用原语，不复制数值实现。

验证：`.venv/bin/python -m pytest -q tests/processing/test_processing.py tests/test_docs.py`。覆盖 float32/64 四种道集公式、constant、训练请求总体、三范围、结构补齐、尾部/部分覆盖、残差消去、同源重新导入 RNG 一致和跨集合统计拒绝。characterization 在显式提供参考根目录时执行 tests/workflow/test_characterization.py，不是生产依赖。


## 有序执行与扩展接口

无标签预测仍会记录本阶段 `apply_to` 中缺席标签的变换步骤，供模型输出逆处理使用，无需构造标签值。恢复只撤销显式作用于该字段的步骤。应有的步骤状态缺失时报告步骤 id 和字段名，未执行的阶段无需提供状态。

pipeline.py 拥有 Pipeline、Transform、ProcessingView 和 processing.REGISTRY。Pipeline(steps, *, input_field="input", input_fields=None) 接必填步骤列表；input_fields 默认为主 input，来自模型 adapter 时可额外包含 mask，不能包含监督 target。每一步有 id/name/params/stages，sample builder 必须恰一个且在所有阶段运行；resolved_stride 随解析配置保存。

prepare_gather(record, *, stage, states=None, stop=None, epoch=None) 执行切块前步骤；prepare_sample(view,ref, *,stage,states=None,stop=None) 提取真实窗口/补齐并执行后续步骤；stop 是内部前缀拟合边界，默认完整该段。fit(manifest,store) 只请求训练视图，并按前缀处理/实际窗口统计；expand_manifest(manifest) 把整道集成员换成样本引用，validate_split(manifest) 校验道集上下文隔离。restore(prediction,view, *,field,kind="signal") 逆序恢复匹配字段链，每块先恢复再交拼接。

ProcessingView(fields,validity,record,structural,states={},ref=None,irreversible=(),domains={},epoch=None) 保存二维数值/标签有效性、原来源、结构范围、对应状态、可选窗口和不可逆步骤；domains 记录已应用的变换身份，阻止不同域直接相减。它不是模型输入 Tensor；loading.collate_samples 在批次边界显式转 float32。

注册组件：REGISTRY.register("processing", name, schema, TransformSubclass)。类提供 validate(pipeline,step)、apply(view, *,pipeline,step,stage,state)、需要时 inverse(array,saved, *,ref,kind)，声明 sample_builder/constructs_supervision 和 uses_gather_context()。目前全局 fit 生命周期只适配 Normalizer；新增其他 fitted component 还需实现 fit/序列化/前缀依赖合同，不能只注册 apply 就声称支持。

现有 normalize、spherical_gain、clip_symmetric、add_noise、trace_mask、target、patchify。gain 从真实 sampling 取 dt/t0（缺 t0 可显式 fallback），切块后不重启 t=0。clip 固定阈值或当前 input 百分位，不可逆；global percentile尚未实现；crop已随E06移出当前需求；整道集观测mask生成见下节trace_mask。add_noise 使用已有 Gaussian/Poisson 内核、target 可 copy 或 input-source；两者必须显式排除 predict。源内容 RNG 按当前道集/patch 的输入字节取 digest，完整文件 hash 只用于来源追踪，避免留出道集/标签变化间接改变训练 RNG。

完整例子见 configs/random_noise；测试 tests/processing/test_pipeline.py 验证全局拟合在 patch 前/后计数、前缀错配、无标签投影、gain 时间位置和合成步骤阶段。普通模型闭环在 tests/workflow/test_workflow.py；本模块不存在特殊 trainer。

## 有序合成数据准备

synthetic.py 的 `normalized_gaussian_sequence(records, *, field, method, epsilon, snr_db, seed)` 所有参数必填：records 为已选择并确定顺序的 GatherRecord iterable；field 指向明确 clean 数值字段，method 使用已有 normalize 公式，epsilon 为正数，snr_db 为目标 dB，seed 为显式非负整数。逐道集先转 float32、按 shot 范围 normalize，再用一个共享 PCG64(seed) 调用既有 Gaussian 内核；yield `(原record, noisy, reference, stats)`，二维 trace/time、float32。返回尺度随原道集关联。

该接口负责合成准备，不是普通 predict pipeline 的统计步骤。它的当前消费者是显式历史协议；不自动为新输入寻找 clean 标签，不另存派生 HDF5。一次整 test volume 调用与按序逐道集调用的结果在 tests/workflow/test_replay.py 精确对照；重新初始化每道集 RNG 会改变协议，不能这样优化。扩展新的准备顺序或随机算法必须分别记录协议/身份和对照，不把它藏在模型 forward。

## 输入统计量共享的真实验收

波形配对使用state_source=input、apply_to=[input,target]，同一步内的所有选定字段共享input统计量。全局只在训练manifest拟合并保存，gather/patch按当前input范围拟合；改变标签不改变input尺度。直接变换noise标签恢复用kind=direct_noise，变换后相减的残差用kind=residual，不混用平移项。无标签数据使用apply_to=[input]，预测不需要标签。

Dongfang与SEGC3有界验收覆盖global/gather四种已支持公式、patch/max_abs、独立公式、标签扰动/留出污染不变性、状态序列化、补齐、逆变换后重叠融合和规则batch，详见 共享统计量验收（维护资料不随本仓库分发）。该报告记录首次完整观测验收；后续已接入下节observed_mask统计选择器。structural仍只表达补齐，不能与观测mask或标签有效性混用。

新增定向命令：`.venv/bin/python -m pytest -q tests/processing/test_input_owned_normalization.py`。默认执行9项可控配对检查；设置SEISMIC_DONGFANG_H5、SEISMIC_GEOBRAIN_PAIR_H5后分别启用各9项真实完整道集检查。SEISMIC_NORMALIZATION_AUDIT_DIR为可选结果目录，只输出JSON证据，不保存预处理派生HDF5。

## 观测 mask 统计接口

`normalize.params.observed_mask`指定一个已有fields字段，二维[trace,time]，bool或数值0/1，**True/1表示已观测**。不接受按道一维广播、不从零值推测缺失、不使用target作为mask。字段由数据提供者或前置样本构造提供；本接口不生成mask。`missing_fill`必须与observed_mask同时显式配置，为有限数值，表示**归一化后网络输入**缺失位置的填充值（例如0）。这两个参数均无隐式默认；不设置时保持旧配置、状态签名和原行为。

统计选择器是`structural & observed_mask`，适用于global/gather/patch（patch仍仅max_abs）。global仅从train成员的选定观测位置拟合；patchify后global按训练patch观测点出现次数计数；mask身份进入参数和保存状态。gather/patch每个局部范围必须有至少一个有限观测值；global拟合的每个被选view也必须有观测值，否则报错并提示提供观测输入或已有global状态。已有global状态应用时允许全缺失input，不从新输入重新拟合。逐道trace统计涉及全缺失道策略，本接口明确不支持trace，不猜尺度。

应用时input只在已观测且自身有效的位置计算，缺失输入值（可为NaN）不参与运算，然后在真实缺失位置写missing_fill；补齐位置始终为0。target使用同一input状态，仍按自己的标签有效性和结构范围处理，**不会套用观测mask排除缺失处监督**。mask原样通过patch切片和batch，不能列在任何波形变换的apply_to中。其他额外波形字段按各自apply_to处理，观测mask只限定state_source的统计和填充。

预测阶段自动保留并要求配置的mask字段，即便普通模型只接收input；若模型也需要mask，仍须显式配置model_input字段。缺少mask、非0/1、形状不一致、非法填充值或空拟合范围明确报错。预测输出逆变换和重建**不使用观测mask遮掉缺失位置**；插值目标是预测这些位置。逆变换不能恢复被遮挡input原本的未知数值。

最小mask归一化步骤（前置record已有input/target/observed）：

```yaml
- id: scale
  name: normalize
  params:
    method: max_abs
    scope: patch
    state_source: input
    apply_to: [input, target]
    observed_mask: observed
    missing_fill: 0.0
```

真实组合例子（paired波形和同形observed字段，可从NPZ显式导入；完整清洁/未遮挡波形是target）：

```yaml
data_pipeline:
  - id: scale
    name: normalize
    params:
      method: mean_std
      scope: global
      state_source: input
      apply_to: [input, target]
      observed_mask: observed
      missing_fill: 0.0
  - id: windows
    name: patchify
    params: {size: [128, 256], stride: [64, 128]}
```

与其他global流程一样，训练fit保存states，验证/预测复用。改为gather不需要持久global状态；patch则把normalize置于patchify后并选择max_abs。低层Normalizer保持`fit_local(valid=...)`和`fit_training`回调接口，Pipeline.NormalizeTransform.fit_validity负责从字段提取/验证统计选择器，不复制数值内核。新增mask参数或策略时同步schema、fit_validity/global回调/input应用/预测依赖、独立公式与train/predict测试；不要修改target的监督有效性来实现输入观测选择。

验证：`pytest -q tests/processing/test_observed_mask_normalization.py`（使用项目.venv）。默认34项包含独立统计公式、随机缺失道、填充值/标签扰动、全局fit人口、空mask/非法mask、旧状态兼容和三范围训练后无标签推理；可选SEISMIC_DONGFANG_H5、SEISMIC_GEOBRAIN_PAIR_H5启用6项有界真实波形检查。随机mask固定seed42/43/44，沿用全道数仅取前80个时间点，原始HDF5不改写。SEISMIC_OBSERVED_MASK_AUDIT_DIR可选保存JSON结果。

## F05：patch总体全局统计的验收例子

把patchify放在normalize之前，并指定scope=global，即仅从训练patch统计一套共享状态；与scope=patch的每patch独立统计不同。重叠有效位置按出现次数计入population.count，不自动按原始位置去重；补齐和observed_mask排除位置不计入。样本构造、统计、恢复接口不变。F05验收报告（维护资料不随本仓库分发）给出完整有/无mask配置、手工重复计数例子、两源16个真实场景、两个训练/独立预测闭环和实际命令。

定向回归：`.venv/bin/python -m pytest -q tests/processing/test_patch_global_normalization.py`。默认3项；SEISMIC_DONGFANG_H5/SEISMIC_GEOBRAIN_PAIR_H5分别启用8项有界真实场景，SEISMIC_F05_AUDIT_DIR可选保存场景JSON（参数/统计状态/人口/计数），不保存派生数据。


## F08：按patch分配后逐patch归一化

先plan_patches生成引用，再split_dataset(unit=patch)分配，最后以patchify→normalize(scope=patch, method=max_abs)按需准备样本。统计仅来自当前patch的input，target共享尺度；局部状态随ProcessingView保存，推理从当前输入计算，逆变换先于位置恢复。observed_mask/missing_fill沿用上表合同。跨集合窗口不得重叠，stride=size也可能因末尾贴边产生相交；相交时需合法显式分配或按道集划分，不会自动改变网格。

配置、真实变道数和配对数据、比例/数量随机清单与独立训练预测见F08验收（维护资料不随本仓库分发）。`.venv/bin/python -m pytest -q tests/processing/test_patch_split_normalization.py`默认8项，两个既有HDF5环境变量启用另外4个真实场景；SEISMIC_F08_AUDIT_DIR可选保存JSON。本例不新增参数、扩展类型或归一化公式，原有扩展步骤和兼容边界不变。


## F09：按patch划分后的训练窗口全局统计

unit=patch的划分清单同时限定global拟合总体：无论normalize(global)放在patchify前还是后，都只统计训练窗口input的有效出现次数，不能扩大到其所属整道集；补齐/observed_mask排除位置不计入。统计一经保存，验证/测试/独立推理共享，input/target使用同一套状态。先应用再切片只是执行粒度不同，当前完整道集I/O合同不变；顺序各自保存前置流程身份。

两种顺序、4公式、有/无mask、同道集留出污染不变及禁止重新拟合的4个训练/预测闭环详见F09验收和配置（维护资料不随本仓库分发）。`.venv/bin/python -m pytest -q tests/processing/test_patch_split_global_normalization.py`默认22项；两既有HDF5环境变量启用32真实场景；SEISMIC_F09_AUDIT_DIR可选输出JSON。不新增参数或扩展类型，原有schema/扩展步骤不变。


## E01：已有波形与离散标签选择性处理

已有clean/noise波形target通过apply_to=[input,target]共享input尺度；0/1阶跃等离散target使用apply_to=[input]，仍同步切片、补齐，但不做幅值变换，restore也不套input尺度。字段类型不由名字或幅值自动推断；普通离散标签没有按FieldSpec自动禁止变换的通用检查，须显式配置处理名单。observed_mask继续沿用其独立禁止波形变换的合同。

标签validity只限定标签处理/监督/评价，不限定input统计；input缺失但标签有效的位置继续监督。具体配置、三范围两精度、真实波形和离散对齐证据见E01报告（维护资料不随本仓库分发）。`.venv/bin/python -m pytest -q tests/processing/test_paired_field_processing.py`默认20项，两既有HDF5变量启用6项真实检查，SEISMIC_E01_AUDIT_DIR可选保存JSON。没有新增参数或扩展类型，不等同于完整初至任务已实现。


## E02：配对相减与匹配恢复

target(kind=residual,input=input,source=reference,output=target)动态构造input-reference，reference可显式声明为clean或noise；算术kind不自动决定输出科学含义。原始相减后normalize(input,target)得到T(差值)，按target链完整逆变换；先normalize(input,reference)再相减得到抵消平移的差值，按input链以kind=residual只恢复尺度。后构造target未列在normalize.apply_to，必须显式选择已共享该尺度的restore_field=input，不自动推导变换链。

两方向、两顺序完整配方和验收（维护资料不随本仓库分发）包含动态target、无标签预测及noise恢复后从input相减输出clean。当前完整输入/单次相减/单层归一化通过；复杂残差后再次变换的自动lineage仍未实现。验证：`.venv/bin/python -m pytest -q tests/processing/test_constructed_targets.py`，默认37项，SEISMIC_GEOBRAIN_PAIR_H5启用12个真实场景，SEISMIC_E02_AUDIT_DIR可选JSON。不新增参数或扩展类型，原扩展步骤保持。


## E05标准道集补偿与截断边界

用户确认的常规配方是完整道集上先对input及对应波形target同步spherical_gain，再归一化/切patch；patch归一化时gain仍在windows前。离散mask不补偿。公式max(t0+j*dt,dt)^power、采样来源和参数不变；已有patch后gain原语保留兼容，标准示例不依赖该顺序。逐patch逆归一化后按原时间撤销gain，再融合。

相同gain保持配对加性关系；clip_symmetric不能保证这种关系，也不可逆。apply_to显式选择截断字段，restore只撤销可逆步骤。clip要求真实input有限，当前没有观测mask百分位选择器或训练全局百分位拟合。强gain/mean_std的float32逆恢复可能放大舍入，E05报告（维护资料不随本仓库分发）记录独立oracle、推导误差界、最小/真实配方和支持边界。

验证：`.venv/bin/python -m pytest -q tests/processing/test_gather_gain_and_clipping.py`默认35项，两既有HDF5变量启用6真实项；SEISMIC_E05_AUDIT_DIR可选JSON。无新参数、扩展类型或精度默认，原有扩展步骤仍适用。


E05截断补充：percentile只对state_source=input的绝对幅值计算一次具体threshold；apply_to中的input/波形target都用同一个[-threshold,threshold]，不各算自己的百分位。用途是限制特别大的振幅，不要求可逆。例：input绝对值[2,4,6,8]的75百分位为6.5，即便target绝对值为[20,40,60,80]，也使用6.5而不是65；百分位值只是例子，不新增科学默认。

```yaml
- id: clip
  name: clip_symmetric
  params: {state_source: input, percentile: 99.0, apply_to: [input, target]}
```

补充检查（含道集/patch两位置、补齐排除、标签放大100倍和无标签预测）：`.venv/bin/python -m pytest -q tests/processing/test_gather_gain_and_clipping.py::test_percentile_threshold_comes_only_from_input tests/processing/test_gather_gain_and_clipping.py::test_clipping_is_explicit_and_irreversible tests/test_docs.py`。既有接口不变。


## E03：整道集合成噪声与轮次

标准顺序为：按道集分集合 → `add_noise`构造input → `target`构造clean或noise监督 → 共享input统计归一化 → patch；patch归一化则把normalize放在patchify后。同一道集同轮只确定一份随机场，重叠窗口来自同一加噪道集。原HDF5不回写，不存派生HDF5。source必须显式指向实验参考波形，不能从文件名猜其为clean。

| 配置/接口 | 类型、必需性、默认 | 已实现行为 |
| --- | --- | --- |
| add_noise.params.refresh | 可选枚举fixed/per_epoch；省略行为为fixed，不向旧解析配置添加默认键 | fixed跨轮相同；per_epoch仅train按轮次变化，validation/test仍固定 |
| prepare_gather: epoch | 可选非负int或None，默认None，bool非法 | per_epoch训练必须提供，首轮为0；透传ProcessingView及prepare_sample；不改变Transform.apply签名 |
| ProcessingView.epoch | int或None，默认None | 当前视图的调用上下文，不是全局拟合状态或额外checkpoint容器键 |
| Pipeline.uses_epoch(stage) / Transform.uses_epoch(stage) | stage必填字符串 | 查询该阶段是否有执行中的轮次依赖；基础Transform返回False；自定义随机组件覆写并消费view.epoch |

固定模式使用既有`source_rng(..., epoch=None)`身份，旧结果不变。每轮模式仅训练加入绝对epoch；来源、seed、stage、step id及窗口仍决定随机身份，worker/batch/遍历顺序和缓存命中不参与。验证与测试各自有stage身份，固定不代表不同集合使用同一噪声数组。原字段/provenance不改变时，重复导入与恢复训练可重建随机结果，不需保存整份噪声。

高斯沿用`variance(source)/10**(snr_db/10)`决定方差（原内核下限1e-8）；泊松沿用每道集减最小值、按均值/目标噪声方差缩放的旧算法，支持有正负振幅的输入。SNR描述期望的方差比，不保证一次有限随机实现测得的SNR恰好等于配置；常量波形的泊松退化也保持旧公式，不新增分布。该公式与当前输入统计归一化分工不同：加噪强度来自声明的参考波形，归一化统计来自构造后的input，target共享input尺度。

最小步骤（接在target和normalize/patchify之前）：

```yaml
- id: noise
  name: add_noise
  stages: [train, validation, test]
  params: {source: clean, output: input, kind: gaussian, snr_db: 5, seed: 42, refresh: fixed}
```

完整可运行配置见[synthetic_gather.yaml](../../../tests/fixtures/configs/random_noise/synthetic_gather.yaml)，默认refresh=fixed；kind可改poisson，需要每轮重生成时显式改refresh=per_epoch。gather和切片后patch/max_abs在两种噪声模式下均可用；固定输入下局部统计数值保持相同，缓存未命中时允许重算。

两种刷新模式都支持global（4种已有公式），归一化位置可在patch前或后。fixed沿用原训练拟合身份；per_epoch只在训练开始前，用第0轮对应的加噪input遍历声明的训练总体拟合一次，之后训练、验证、测试、预测和resume都复用冻结状态。这里的总体是manifest全部训练成员，不受max_train_batches的有界训练步数限制；patch后的global仍按有效窗口出现次数计数，重叠点计重复出现。第0轮的拟合遍历和实际加载使用相同来源/seed/epoch，确定性生成相同加噪输入，无需保存整份噪声。

| 状态字段 | 类型、必需性、默认 | 作用与校验 |
| --- | --- | --- |
| NormalizationState.population.fit_epoch | 当拟合前缀有train轮次依赖时必需，int且只能为0；否则不写入，兼容旧状态 | 记录global训练拟合所使用的轮次；Pipeline在使用时拒绝缺失、其他轮次、bool或浮点0，要求使用绑定的第0轮拟合状态 |

`fit(manifest,store)`签名不变，不提供逐轮重新拟合开关。训练恢复直接加载checkpoint状态，不重新拟合。新增轮次依赖组件仍按uses_epoch声明进入第0轮拟合前缀，若组件需要不同拟合生命周期，应另行明确并实现该合同，不能悄悄改已有global规则。

`add_noise`和`target`必须排除predict；外部预测消费真实input、不要求clean、不自动再次加噪。输入/目标同尺度，输出以匹配restore_field/kind撤销归一化，不能把noise合成视为可逆信号变换。旧patch后加噪原语继续保留，但此次主要验收整道集流程，不声称所有顺序组合成熟。

新增刷新参数须同时修改NOISE_SCHEMA、uses_epoch/apply、身份测试和本schema生成表；新增随机组件覆写uses_epoch并在缺epoch时报可操作错误，验证stage边界和resume；新增噪声分布需另行确认科学公式，本轮只支持上述两种。不能仅修改worker随机种子实现逐轮模式，否则会依赖加载顺序。

验证：`.venv/bin/python -m pytest -q tests/processing/test_synthetic_noise.py tests/processing/test_pipeline.py tests/workflow/test_workflow.py tests/test_docs.py`；实测与真实数据环境变量见E03报告（维护资料不随本仓库分发）。浮点独立归一化/恢复采用float32 rtol1e-5/atol1e-6×幅值尺度、float64 rtol1e-10/atol1e-12×尺度；随机身份、worker、缓存与CPU续训逐位比较。


## E04：整道集缺失生成

processing.REGISTRY的trace_mask由pipeline.TraceMaskTransform拥有；复用_kernels.mask_traces的uniform/random/continuous索引算法，不创建任务trainer。新组件的比例先half-up（floor(n*r+0.5)）再限制到[1,n-1]，作为明确数量交给内核；旧内核未指定新参数时保持旧round/起点/随机调用。随机精确数量、uniform_offset及连续start_trace为内核显式扩展，经新接口消费，不改历史默认协议。

trace_mask必须在patchify前、显式排除predict，source/output/observed_mask三字段不同。source为已有或映射的完整实验参考，二维[trace,time]、真实数值；随机身份需要其原始来源provenance，source不是自动猜测的clean。输出input同shape/dtype，缺失整道置0；observed同形bool且True表示已观测。内核True表示缺失，组件明确取反并按时间展开。原reference不修改，target由独立copy组件构造，标签有效性与观测mask不混用。state记录missing_traces和有效epoch，per-patch视图继承；无逆遮挡，输出恢复仅撤销匹配的波形变换。

条件参数：random/continuous要求missing_ratio与missing_traces二选一；uniform只要求uniform_stride，可选offset（省略0），不接比例/数量/start。continuous省略start时随机起点；明确start则固定位置。所有位置零基，stride>=2、0<=offset<min(stride,n)，连续start+count<=n。随机位置必须seed，固定位置不得设无作用seed；fixed为默认，per_epoch只适用于随机位置且只更新训练；validation/test固定。整数schema接受数值等价的整数表示，解析记录规范为int。

n<2、精确数量>=n、位置越界明确失败并给调整提示，组件不私自丢弃道集。跨集合共享道集时整道集mask会影响其他窗口，现有gather上下文隔离检查拒绝；先按道集/字段组划分，再构造mask。mask不能列入任何波形apply_to，且原样同步切片。归一化的observed_mask是可选参数：填写observed_mask=observed时，必须同时显式填写missing_fill（例如0.0）；只用结构有效且已观测的input估计尺度，缺失输入填为该归一化域值；省略时，用全部结构有效input估计尺度，包含缺道填充值，并对这些位置执行同一归一化公式。标签有效性不因此改变。

最小遮挡步骤：

```yaml
- id: mask
  name: trace_mask
  stages: [train, validation, test]
  params: {source: reference, output: input, observed_mask: observed, mode: random, missing_ratio: 0.5, seed: 42}
```

启用观测统计的完整小例子见[interpolation/synthetic_gather.yaml](../../../tests/fixtures/configs/interpolation/synthetic_gather.yaml)。顺序为selection→split→mask→target(copy)→normalize(input,target,observed_mask)→patch，该例的gather/global统计只用已观测input。[正式SEG C3 U-Net配置](../../../configs/interpolation/segc3_unet.yaml)则省略归一化observed_mask，使用包含零填充的max_abs统计；零填充不改变max_abs尺度，但改用mean_std/minmax时，两种统计范围可能得到不同结果，应显式选择。动态mask+global沿用第0轮训练总体拟合后冻结，fit_epoch=0保存并校验。验证/推理不重新拟合全局状态。

**全缺失patch不自动删除。** 道集或切片前global归一化先获得输入状态，再切patch，因此保留空观测块，target仍完整监督；逆恢复和coverage覆盖缺失处。启用observed_mask时，显式patch局部归一化遇空观测报错，不从标签取尺度、不隐式换范围；patch后global拟合也拒绝空观测视图。省略observed_mask时，零填充是统计输入，不会仅因缺道而触发“空观测”检查。外部predict读取已有input，若后续组件声明依赖observed则同时提供该字段；source/target可缺失，不调用trace_mask，没有根据零值识别缺失的启发式。

扩展：新增参数先改TRACE_MASK_SCHEMA→validate条件/核消费→schema表；新增缺失方式定义索引、数量、位置、RNG和有效范围，再复用或扩展共享内核，维护legacy characterization。新增轮次依赖使用uses_epoch(stage)，不在worker按遍历次数随机；requires_full_gather声明执行输入边界。保持Shape/数量精确检查、缺失处监督和mask极性测试，不能为某任务复制归一化或训练循环。

验证：`.venv/bin/python -m pytest -q tests/processing/test_trace_mask.py tests/data/test_selection.py tests/processing/test_observed_mask_normalization.py tests/workflow/test_characterization.py tests/test_docs.py`。支持范围、可选真实源及实测结果见E04报告（维护资料不随本仓库分发）。mask/身份/续训参数精确相同，普通float32恢复rtol1e-5/atol1e-6×尺度，float64 rtol1e-10/atol1e-12×尺度；不据此放宽历史权重指标。

## 测试观测准备

`Pipeline.prepare_test_gather(record, *, states=None)` 接收映射后的 GatherRecord 和可选 step_id→冻结 NormalizationState，返回 `(ProcessingView, observations)`。它按原始有序 pipeline 执行 test 阶段至 patchify 前，同时捕获幅值处理前的 input 和观测 mask；波形保留源/生成 dtype 和二维 trace/time，mask 保留 bool/0/1。不会变更原 record；用于测试残差相减、观测摘要，独立参考仍来自原 record。

`states` 默认 None，存在 global 步骤则必须传 checkpoint 状态，原 prefix_identity 和 fit_epoch 校验不变。固定噪声/mask 使用 test 身份，不随训练 epoch 刷新；不自动把 validation 与 test 随机样本视为相同。原幅值观测须先于幅值变换、发生在整道集；patch 噪声或已变换源上构造报错。切片后仍用 prepare_sample(stage="test")，局部全缺失观测无法拟合 patch 尺度时明确失败，不丢弃窗口或借 clean 尺度。

新增变换需声明字段、顺序与状态；若改变观测域，应新增明确准备/恢复协议并验证原幅值相减，不能静默套用此入口。配方与命令见 [验证配置](../../../configs/validation/README.md)，验证 `tests/workflow/test_test_execution.py`，原训练/predict 准备行为保持。


## 初至完整道标签的损失有效性

`first_break_labels.py`拥有纯NumPy的`step_target_picks(target,label_valid=None)`、`first_break_loss_validity(target,label_valid=None)`及唯一`FIRST_BREAK_LABEL_VALIDITY_SCHEMA`；`pipeline.py`的`FirstBreakLabelValidityTransform`以`first_break_label_validity`注册。它只构造损失标签有效性，不改输入/标签值、不划分样本、不计算损失或预测、不改变测试评价计数。原evaluation.components.step_target_picks继续作为同一函数的兼容导出，二值阶跃验证/取点数学未变。

| 接口/数据 | 形状与类型 | 阶段/状态及含义 |
| --- | --- | --- |
| `target` | 实数或bool二维[trace,time] | 当前完整道标签；有效位置须为0/1，完整有效道须非递减；完整时间范围不能由某个patch替代 |
| `label_valid` | 可选同形bool，默认None表示全有效 | 保留已有无效位置，不能广播或用−1暗示ignore |
| `first_break_loss_validity`返回 | 新同形bool数组 | 仅完整有效且整道全零的行设False；其他行保留原validity，不修改参数数组 |
| `step_target_picks`返回 | float64[trace]到时、bool[trace]监督标记、排除计数字典 | 全零与不完整道排除到时评价，采样点0的全一标签仍有效；具体合同见evaluation README |
| `view.validity[field]` | 同形bool | train/validation阶段派生，切patch时同步切片、补齐为False；不写回HDF5 |
| 拟合/随机状态 | 无 | 确定性从当前完整标签重建，无额外checkpoint状态；完整配置随权重保存 |

配置参数只有必填非空字符串`field`，无隐式默认，完整类型/约束见本页schema生成表。field须是已存在/已映射的`first_break_step_mask`字段，axes为trace/time，不能是任何模型输入字段；不得从名字猜标签含义。stages显式选择train/validation（可取其子集），包含test/predict会被拒绝；省略stages因默认含全部阶段而报错。最小步骤：

```yaml
- id: label_validity
  name: first_break_label_validity
  stages: [train, validation]
  params: {field: target}
- id: windows
  name: patchify
  params: {size: [128, 512], stride: [64, 256]}
```

真实七份[Halfmile v4配方](../../../configs/first_break/README.md#从数据到结果)在clip/normalize/patchify之前启用。完整标签`[0,0,0,0,0,0,1,1]`的前四点patch仍有有效负类监督；完整`[0,0,0,0,0,0,0,0]`才整道排除。已有部分无效的道即使剩余有效位置全零也不猜测无初至，保留原validity；到时评价继续按其完整性规则排除。

该组件requires_full_gather，放在patchify之后或对已切patch/结构补齐视图调用明确失败。完整标签上下文参与决定监督，uses_gather_context触发已有跨集合道集隔离检查；推荐按完整炮划分后段内切patch。缺字段、错误meaning/axes、有效位置非二值/非有限或完整标签反向跳变均报错，先修正字段映射/显式validity/源标签。

普通BCE/Dice及HUNet主/侧分支复用现有structural∩label_validity，整批无有效标签在前向之前跳过，不更新BN/optimizer；整轮无有效监督沿现有规则报错，不伪造零loss。输入归一化仍只看输入，掩去标签不会删掉输入道或改变input统计。

test/predict不运行此步骤，保持原标签用于全零/不完整分项计数，纯input预测不依赖标签；初至概率不作幅值反归一化，该步骤也不参加恢复链。旧配置不填新组件时身份/行为不变；旧固定历史协议不新增该步骤。新科学规则通过七配置seed42_v4身份显式记录，不能当作原v3训练轨迹续跑；旧权重仍能使用各自绑定配置推理。

扩展新的标签有效性规则应另立明确schema/组件，声明完整上下文、阶段和字段能力；复用共享训练器/label_validity，不在模型或batch损失中以局部全零猜测整道是否有初至。新增参数先改唯一schema并生成参数表、同步中文指南和失败测试；共享二值阶跃解释改动须同时验证评价/旧replay消费者。

验证：`.venv/bin/python -m pytest -q tests/processing/test_first_break_label_validity.py tests/workflow/test_c4a_workflow.py tests/workflow/test_c4b_workflow.py tests/workflow/test_c4a_legacy.py tests/workflow/test_evaluation.py tests/test_docs.py`。实测范围与数值依据见标签有效性验收（维护资料不随本仓库分发）。
