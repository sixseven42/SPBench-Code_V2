# 批量实验与结果收集

本模块负责将显式实验清单依次交给已有train/evaluate_test/predict API，记录依赖、尝试、日志、完成回执及恢复状态。不负责导入/样本/训练数学/逆处理/指标计算，结果收集见下文D2，不做自动调参、并行GPU调度或完整DDP。来源参考旧库2a8525b的scripts/_sweep/workspace.py及artifacts.py的锁/原子状态/完成回执思路；没有迁入旧任务白名单、旧Shell调度或旧推理入口。

## 文件归属与公共接口

| 文件/API | 职责与参数 | 返回 |
| --- | --- | --- |
| schema.py | 批量/机器/任务参数的唯一schema；动作name为train/test/predict，每项params由对应schema校验 | 参数定义，不定义第二套模型或科学默认值 |
| plan.py / resolve_batch(config,runtime) | 两参数必填，各为dict或YAML路径；读取实验配置、解析资源与引用、冻结完整配置及实际使用的外部文件身份；不创建运行目录 | dict：batch_id、plan、output_dir、input_signatures；最后一项仅用于执行中检查 |
| runner.py / run_batch(config, *,runtime,retry_failed=False) | config/runtime同上，runtime必填；retry_failed为bool，默认false，仅重试已失败项 | BatchResult(batch_id,output_dir,status,jobs,artifacts)；status为success/incomplete |
| api.run_batch / seismic-batch | 公共薄入口；与直接导入本模块使用同一实现 | CLI完整成功退出0，有失败/阻塞/未运行项退出1；无效清单直接非零报错 |

清单为seismic-next-batch/schema_version=1，每项id是可读的目录安全名称。job引用只能指向前面的train项，权重选择checkpoint或last_checkpoint，测试划分选择split_manifest；输入来源来自所选runtime profile.sources。外部权重/清单使用runtime.files绑定，不在科学清单填写机器路径或SHA。单次实验仍使用原seismic-next-experiment/version=1。

## 参数表

以下由schema生成并由tests/test_docs.py校验。动作组合约束见下文，不在文档另定参数默认值。

<!-- BEGIN GENERATED PARAMETERS -->
### Result collection

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `sources` | "array" | yes | — | {"minItems": 1} | Explicit batch or single-run directories; relative paths use the current directory. |
| `output_dir` | "string" | yes | — | {"minLength": 1} | New directory outside input trees for results.csv, results.md and results.json. |

### Batch plan

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `format` | "any" | yes | — | {"const": "seismic-next-batch"} | Batch plan schema identity. |
| `schema_version` | "any" | yes | — | {"const": 1} | Batch plan schema version. |
| `on_failure` | "any" | no | "continue" | {"enum": ["continue", "stop"]} | Continue independent jobs or stop after a failed action; interrupted processes always stop. |
| `jobs` | "array" | yes | — | {"minItems": 1} | Ordered explicit jobs; references must name an earlier job. |

### Job

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `id` | "string" | yes | — | {"pattern": "^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"} | Unique readable directory-safe job identity. |
| `name` | "any" | yes | — | {"enum": ["train", "test", "predict"]} | Existing public API action. |
| `params` | "object" | yes | — | {} | Action-owned parameters, validated against the corresponding schema. |
| `profile` | "string" | no | "default" | {"minLength": 1} | Machine profile name in the batch runtime. |

### Train action

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `config` | "string" | yes | — | {"minLength": 1} | Experiment YAML, relative to the batch plan file. |
| `seed` | "integer" | no | — | {"minimum": 0} | Optional experiment.seed only; split and degradation seeds remain explicit in the experiment. |
| `resume` | "any" | no | — | {"oneOf": [{"additionalProperties": false, "properties": {"binding": {"minLength": 1, "type": "string"}}, "required": ["binding"], "type": "object"}, {"additionalProperties": false, "properties": {"artifact": {"minLength": 1, "type": "string"}, "job": {"minLength": 1, "type": "string"}}, "required": ["job", "artifact"], "type": "object"}]} | External runtime.files binding or an earlier successful job artifact. |

### Test action

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `checkpoint` | "any" | yes | — | {"oneOf": [{"additionalProperties": false, "properties": {"binding": {"minLength": 1, "type": "string"}}, "required": ["binding"], "type": "object"}, {"additionalProperties": false, "properties": {"artifact": {"minLength": 1, "type": "string"}, "job": {"minLength": 1, "type": "string"}}, "required": ["job", "artifact"], "type": "object"}]} | External runtime.files binding or an earlier successful job artifact. |
| `manifest` | "any" | no | — | {"oneOf": [{"additionalProperties": false, "properties": {"binding": {"minLength": 1, "type": "string"}}, "required": ["binding"], "type": "object"}, {"additionalProperties": false, "properties": {"artifact": {"minLength": 1, "type": "string"}, "job": {"minLength": 1, "type": "string"}}, "required": ["job", "artifact"], "type": "object"}]} | External runtime.files binding or an earlier successful job artifact. |
| `source_alias` | "string" | no | — | {"minLength": 1} | Selected profile.sources alias for all external test gathers. |
| `preparation` | "any" | yes | — | {"enum": ["existing", "synthetic"]} | Explicit existing observations or fixed test-stage synthesis. |

### Predict action

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `checkpoint` | "any" | yes | — | {"oneOf": [{"additionalProperties": false, "properties": {"binding": {"minLength": 1, "type": "string"}}, "required": ["binding"], "type": "object"}, {"additionalProperties": false, "properties": {"artifact": {"minLength": 1, "type": "string"}, "job": {"minLength": 1, "type": "string"}}, "required": ["job", "artifact"], "type": "object"}]} | External runtime.files binding or an earlier successful job artifact. |
| `source_alias` | "string" | yes | — | {"minLength": 1} | Selected profile.sources alias; all sources are predicted without splitting. |
| `compatibility` | "string" | no | — | {"minLength": 1} | Optional pinned historical recipe YAML, relative to the plan. |

### Batch runtime

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `output_dir` | "string" | yes | — | {"minLength": 1} | Batch workspace; an existing matching workspace resumes without overwriting attempts. |
| `profiles` | "object" | yes | — | {"additionalProperties": {"additionalProperties": false, "properties": {"cache_bytes": {"default": 67108864, "description": "Per-worker prepared-gather ndarray cache budget.", "minimum": 0, "type": "integer"}, "device": {"default": "cpu", "description": "Execution device; CUDA uses the explicitly visible runtime device.", "enum": ["cpu", "cuda"]}, "num_threads": {"default": 1, "description": "PyTorch CPU threads.", "minimum": 1, "type": "integer"}, "num_workers": {"default": 0, "description": "DataLoader subprocess count.", "minimum": 0, "type": "integer"}, "sources": {"additionalProperties": {"items": {"type": "string"}, "type": ["string", "array"]}, "default": {}, "description": "Source alias to paths; excluded from scientific configuration.", "type": "object"}}, "required": [], "type": "object"}, "minProperties": 1} | Named existing single-run resources and dataset path bindings. |
| `files` | "object" | no | {} | {"additionalProperties": {"minLength": 1, "type": "string"}} | Named external checkpoint or split-manifest paths; no user-supplied digests. |

### Machine profile

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `sources` | "object" | no | {} | {"additionalProperties": {"items": {"type": "string"}, "type": ["string", "array"]}} | Source alias to paths; excluded from scientific configuration. |
| `device` | "any" | no | "cpu" | {"enum": ["cpu", "cuda"]} | Execution device; CUDA uses the explicitly visible runtime device. |
| `num_workers` | "integer" | no | 0 | {"minimum": 0} | DataLoader subprocess count. |
| `cache_bytes` | "integer" | no | 67108864 | {"minimum": 0} | Per-worker prepared-gather ndarray cache budget. |
| `num_threads` | "integer" | no | 1 | {"minimum": 1} | PyTorch CPU threads. |
<!-- END GENERATED PARAMETERS -->

## 最小与真实例子

下面的批量 YAML 按保存在 `configs/batch/` 下编写，相对路径指向[小型教学配方](../../../examples/tutorial/blending.yaml)。先用 `python examples/tutorial/prepare.py --output /path/to/tutorial-data` 生成教学数据，再将 runtime 的 `profiles.default.sources.prepared` 绑定到生成的 `paired_clean.h5`。该配方只训练一轮、最多两批，用于检查批量流程，不代表真实混叠压制效果。

```yaml
format: seismic-next-batch
schema_version: 1
jobs:
- id: train42
  name: train
  params: {config: ../../examples/tutorial/blending.yaml, seed: 42}
- id: test42
  name: test
  params:
    checkpoint: {job: train42, artifact: checkpoint}
    manifest: {job: train42, artifact: split_manifest}
    preparation: existing
```

```python
from seismic.api import run_batch
result = run_batch("configs/batch/two_seeds.yaml", runtime={
    "output_dir": "/runs/my_batch",
    "profiles": {"default": {"device": "cuda", "sources": {"prepared": "/data/paired.h5"}}},
})
print(result.jobs)
```

上面的 Python 使用[两seed示例](../../../configs/batch/two_seeds.yaml)，同样引用这份教学配方；`/data/paired.h5` 应替换为生成的 `paired_clean.h5` 路径。它是四项显式train/test，不做隐式笛卡尔积展开。seed只替换实验的experiment.seed；划分、噪声、缺道种子仍由原配置单独声明，避免重复seed实验悄悄改变测试总体。每项完整解析配置被冻结，原实验YAML不改写。

真实例子为[configs/batch/c5_blending.yaml](../../../configs/batch/c5_blending.yaml)：已有T02_mod配对，先小U-Net两次更新，再完整43集测试；runtime绑定prepared到导入后的HDF5。数据含义/形状/恢复与评价继续见[混叠配置](../../../configs/blending/README.md)。两个seed和额外无标签输入的真实批量执行证据见D1报告（维护资料不随本仓库分发）。

仅推理用[predict_only.yaml](../../../configs/batch/predict_only.yaml)，绑定files.model和profiles.default.sources.external；不需要训练来源。测试已有权重可将checkpoint改成 `{binding: model}`，并且manifest或source_alias恰选一个：前者使用原test划分，后者测试所有外部来源；preparation仍必填existing/synthetic。历史推理可显式给predict.params.compatibility相对YAML路径，仅运行既有固定协议，不自动进行旧指标对照。

配置路径相对批量YAML；数据/外部权重/输出路径相对runtime YAML。dict输入中的相对路径按当前工作目录解析。profile可逐项选择不同来源和资源，每次仍只执行一个任务。device只支持既有cpu/cuda，通过启动进程的CUDA_VISIBLE_DEVICES选择可见设备。

## 持久状态、输出及恢复

目录如下，批量目录可以重复打开，单次attempt目录从不覆盖：

```text
my_batch/
  plan.json                 # 完整解析计划、已使用外部文件身份
  state.json                # 每项状态及所有尝试记录，version=1
  batch_result.json         # 最近正常返回的批量结果；执行中以state.json为准
  jobs/train42/attempt-0001/
    request.json            # 这一尝试的真实API参数和资源
    execution.log           # stdout/stderr与失败堆栈
    completed.json          # 成功结果、请求及单次产物身份，version=1
    run/                    # 原train/test/predict产生的文件
```

state.jobs保存每项status、attempts和可选blocked_by；attempt保存started_at/finished_at、output_dir、log、status及失败error。没有波形或模型Tensor存入这些JSON；实际数值/形状/dtype属于单次HDF5/checkpoint合同。顺序状态为pending→running→success/failed/interrupted；依赖未完成记blocked。on_failure=continue允许独立项继续，stop停止后续执行。输入预检/身份核验失败直接报错，不伪造单次成功；批量成功仅表示执行及产物核验成功，不代表效果或历史指标复现。

每次打开先重新解析完整计划并对实际使用的外部文件做一次字节摘要核验（共享路径只读一次），再核验已完成项的请求及全部正式产物。运行中以文件元信息检查输入是否改变；共同修改来源的进程应遵守数据层锁约定。用户不填写摘要。配置、资源或输入内容与原计划不同，或者成功产物缺失/改变时明确拒绝跳过，提示恢复原材料或使用新批量目录；修正实验不能冒用原运行身份。

同一工作目录用Linux/POSIX flock互斥，重复启动明确拒绝；状态使用临时文件、fsync和原子替换，锁文件不会删除。每次先持久登记running尝试，再创建新目录；被中断的尝试保留。进程消失后的running项：有完整completed回执则核验后接纳成功，否则标interrupted并在下次新attempt重新执行。已成功项经核验直接跳过。主动失败项只有 `retry_failed=True` / `--retry-failed` 才重新执行；历史尝试和日志保持。

重试是按原请求重新执行，不自动选择未完成训练留下的checkpoint。需要保留训练进度时，另建清单/工作目录，train.params.resume显式引用runtime.files中的last_checkpoint，训练配置epochs显式提高；该权重所在目录的已有best_epoch文件也记录身份，既有训练器负责严格续训校验。也可在同一新清单用前一成功train的last_checkpoint作为后续train的resume。原划分、优化器和随机状态由训练器验证，不由批量器猜测或变更。

单次预测的归一化、patch恢复顺序、参考域与无标签metrics=not_applicable均原样保留。多模型指标不在D1混算，completed.json只记录运行产物。API为单进程顺序调用，不支持同进程多线程并发调用（日志重定向和训练运行状态是进程级的）；独立进程不得同时占用同一工作目录。断电/文件系统损坏后若计划/状态不能验证，明确拒绝接续而不重造成功记录。

## 扩展、兼容与验证

新增任务只提供已有单次配置/数据绑定，不改batch dispatcher；新增普通模型/损失仍按对应owner README扩展。新增执行动作需先定义schema、引用与产物合同，再实现对公共API的薄调用，补状态/中断/身份/真实验证；不能在runner按科学task复制训练循环。新状态或完成回执格式需显式版本化，未知版本拒绝。旧sweep配置与任意Shell命令不直接兼容，旧库只作参考；结果收集见下文，完整操作见[使用教程](../../../docs/README.md)和[批量运行](../../../docs/experiments.md)。

```bash
python scripts/batch.py configs/batch/two_seeds.yaml --runtime /path/runtime.yaml
python scripts/batch.py configs/batch/two_seeds.yaml --runtime /path/runtime.yaml --retry-failed
.venv/bin/python -m pytest -q tests/workflow/test_batch.py tests/test_docs.py
```

测试覆盖单次/批量权重与预测一致、显式续训、失败阻塞及独立项、输入/输出/请求漂移拒绝、完成回执恢复、登记后创建前中断、真实子进程锁与SIGKILL恢复，以及CLI JSON和无标签推理。

## D2：逐实验结果收集

`api.collect_results(sources, *,output_dir)`、`experiments.collect_results`和`seismic-collect`使用同一实现。sources必填，接受一个路径或非空路径序列：每个路径是D1批量根目录或单次train/test/predict运行目录；不递归猜测任意父目录。output_dir必填，必须是输入树外的新目录。全部相对路径按当前工作目录解析；这是读取已保存结果的资源接口，不添加第二套实验科学配置。参数由collection_schema.py唯一维护，见上方生成表。无需原数据、权重加载、GPU或用户填写SHA；收集本身不导入Torch。

文件归属：collection.py负责只读快照、批量状态/完成回执核对、去重和三种输出；_result_adapters.py按普通与历史指标明确结构适配，不泛化提取所有数字。现有训练/推理/评价源码及子运行文件不改写。旧scripts/_sweep/aggregate_stage.py仅作结构参考，没有复用其忽略非有限数、自动跨seed统计或排序逻辑。

最小例子：

```python
from seismic.api import collect_results
result = collect_results(["/runs/test", "/runs/historical"], output_dir="/reports/collection_01")
print(result["artifacts"])
```

```bash
seismic-collect /runs/my_batch /runs/historical --output-dir /reports/collection_01
python scripts/collect.py /runs/test_a /runs/test_b --output-dir /reports/collection_02
```

真实已有结果例子（本机结果不入Git；复制到另一台机器时替换目录）：

```bash
python scripts/collect.py \
  .local/runs/d1_t02_20261102 \
  .local/runs/c5_blending_historical_20261102 \
  .local/runs/c4b_real_20261102/hunet/test \
  .local/runs/c4b_historical_20261102/hunet \
  --output-dir .local/reports/d2_example
```

返回JSON可序列化dict，format=seismic-next-collection、schema_version=1。三个固定产物：results.csv（UTF-8 BOM，Excel可读；每实验一行）、results.md（运行概览和逐实验指标/数量/路径）、results.json（完整记录和所读证据）。不写跨seed均值/标准差，不排名，不重推理，不改指标公式。JSON最后写入；若写出中断，保留未完成目录，重试选择新目录。CLI成功完成收集退出0；有invalid行时仍写出报告并退出1；源不存在、输出已存在、批量计划/状态冲突或读取中发生变化直接报错。被收集实验本身failed、not_applicable或历史comparison=failed不等于收集程序失败。

### 字段和状态

| 字段 | 类型 / 含义 |
| --- | --- |
| sources / artifacts | 输入目录list[str]；三种汇总文件路径dict；普通使用只传路径 |
| rows | list[dict]；每个单次运行目录一行，独立目录即使run_id相同也保留 |
| directory / run_id / action | 规范绝对路径；原run_id或null；train/test/predict或未知null |
| task / model / seed / target / normalization / loss | 原配置的任务、完整模型块、训练seed、监督目标、归一化步骤、损失块；没有保存的字段为null，不从文件名猜seed或加载权重补全旧训练loss |
| sources（逐行） | 原来源路径/UUID/修订或历史来源字段/摘要；完整信息保存在evidence；无需实际来源仍可访问 |
| status | 原执行状态：success/failed/pending/blocked/running/interrupted；缺终态记录为incomplete，活跃批量子目录无法可靠读取时unknown |
| evaluation_status | available / unavailable（无有效评价总体）/ not_applicable（无标签或禁用评价）/ not_run / invalid；缺值不填0 |
| comparison_status | 原comparison.json状态；没有历史对照文件为not_run；运行成功与对照通过分开 |
| protocol / comparability / comparison_group | 原评价协议；recorded_identity/unknown/not_applicable；充分记录身份时生成可比组ID，否则null |
| metrics / counts | 指标名→数字或null；评价总体/有效数量单独字典。波形保留finite_gather_counts、eligible_elements、missing_predictions；初至保留有真值道、检出/漏检、无到时/标签无效道等数量 |
| training | 训练运行的完整history（epochs列表）或null；CSV另列最后train/validation loss，绝不并入metric列。历史初至test.loss属于旧测试协议，不是训练loss |
| batch | 批量ID、job_id、状态、blocked_by和所有attempt记录；每个计划项只展示最近尝试，旧尝试/错误/日志保留。显式提供旧attempt/run可另列 |
| paths / evidence / issues | 本地配置、日志、产物路径；完整解析配置、指标/回执/对照证据；缺证据或损坏的具体原因 |
| integrity | metadata_snapshot：单次结果的稳定元信息快照；collected_metadata_verified：另外与D1完成回执核对已消费JSON/YAML字节及请求，核对清单中文件存在；deferred：活跃批量只报告状态；invalid：缺失/冲突/损坏，清除可信指标和可比组 |
| metadata_sha256 / nonfinite | 自动生成的已读元信息摘要；非有限值转JSON null后的原分类及位置。原metrics中已保存的null/+inf/-inf/nan分类同时保留在evidence。不是用户配置项 |

收集普通 test 和 predict 时读取预测 HDF5 的运行信息，核对运行编号和各文件已记录的权重摘要。新指标文件同时写入运行编号与权重摘要。旧版本未记录的字段不能补证，已记录的字段冲突则报错。普通 test 的评价明细必须与测试成员逐项对应。对保存了评价配置的 waveform、waveform_full 和 first_break_picks，收集器复用原评价器按明细复核汇总，不重读预测波形。

数值原样读取，不进行新平均或舍入；没有新的Tensor/波形形状或dtype转换。旧频带范围数组、参数量、epoch、耗时不投影为指标，原summary仍在evidence。训练loss是network域；普通波形是原幅值域；新初至是完整段/有真值道总体，误差只针对成功检出；历史初至legacy_patch_batch_weighted_v1单列，其他历史协议沿其归一化/聚合身份。已有旧JSON NaN输出为标准JSON null＋原因，不丢行。CSV空白表示null或字段不存在，需结合状态、数量和JSON证据读取；字符串公式前缀作Excel文本转义，不改变JSON数值。

### 可比性和只读边界

普通test组键包括：已保存测试成员与来源UUID/修订、归一化前观测/观测mask身份、映射的参考字段、输出含义、评价域和参数、有效性规则、参考总体、patch覆盖几何、聚合方式及已保存解释配置。不含模型、训练seed、训练loss或归一化步骤。因此同数据/退化/参考/评价条件下的不同模型或训练归一化可以同组。覆盖几何采用保守匹配，不将不同patch几何自动宣布为相同评价总体。来源身份依赖本库不可原地改写波形的修订合同；本次不重新读取原数据验证其内容。

普通predict没有test_request/test_observations时仍收集指标和HDF5 `/run`来源元信息，但标可比性unknown，不猜观测身份。历史已接入的SEG45噪声、插值、面波/多次波、B1混叠和Halfmile初至按各自summary结构读取；固定recipe与receipt必须一致。历史组键排除模型/权重/冻结基准等材料字段，保留源/成员及科学处理评价参数；历史归一化经常决定指标域，不能像普通输入归一化一样移除。旧初至逐批归约保留batch和深监督test loss定义，所以HUNet含side loss的整组不与普通BCE Dice组自动合并。缺原始训练seed/loss时明确null，不补猜。

重复输入同一规范目录（含软链接别名）去重，批量上下文优先；不同独立运行不合并。批量使用现有锁文件的只读共享锁，锁被执行器持有时仅展示状态并推迟指标；不创建/修改输入锁、不更改运行状态、不恢复任务。成功回执核对仅覆盖本次已读取元信息和产物存在性，**不重新哈希大权重/预测数组，也不宣称再次完成D1全量产物核验或科学复现**。独立运行没有完成回执，只声明稳定元信息快照。新增加的comparison.json单独读取，不冒称它被先前D1回执认证。

### 扩展与验证

增加结果格式：先定义其协议、允许指标字段、数量及状态，补显式适配器和原文件对照；不能用递归数值flatten替代语义。增加可比较条件需同步组键、协议版本及“应同组/不得同组”测试。增加参数只改collection_schema.py并重新生成文档；增加输出列从同一rows投影，不另算指标。旧sweep目录不直接兼容，只有已迁入新库的历史结果格式在本范围内。

```bash
.venv/bin/python -m pytest -q tests/workflow/test_collection.py tests/workflow/test_batch.py tests/test_docs.py
```

覆盖普通波形/初至/五类历史结构、训练loss隔离、失败/阻塞/未运行/无标签/无有效评价总体、非有限值、目录去重、评价身份分组、元信息漂移、活跃批量、产物缺失及CLI；真实集中核对见D2报告（维护资料不随本仓库分发）。D3中文教程、独立CPU环境与扩展示例见[教程入口](../../../docs/README.md)；并行/完整DDP仍暂缓。


## 定期checkpoint的续训依赖

plan.py使用training.checkpoints.best_companion选择与目标checkpoint配套的历史best。启用checkpoint_interval的新权重依赖同名.best.pt（best.pt自身恢复则引用自身）；旧配置仍依赖原best_epoch对应epoch文件。该文件纳入input_signatures/文件指纹，后续变动或缺失不能静默用较新的best替代。用户保留整套训练产物即可，不需手填SHA。验证tests/workflow/test_batch.py及test_training_monitor.py。

waveform_full的收集适配已登记：24项预测指标直接投影到results.csv；input/delta及逐道集结果保留在完整evaluation证据。比较身份另绑定真实dt、clean峰值、频带Hz与能量带样本数，不能与旧waveform或不同采样口径混组。当前跨实验收集器仍只接受普通experiment及历史replay格式，不接受DDPM/Pix2Pix特殊格式；特殊结果使用自己的metrics.json/metrics.csv，本次没有扩展整个特殊收集生命周期。验证tests/workflow/test_collection.py。

### 特殊训练器与历史混叠结果

收集支持 seismic-special-experiment、seismic-special-ddpm-experiment 和 seismic-special-ground-roll-ddpm-experiment 的 v1 结果。Pix2Pix 有多个训练损失，保留在 JSON 的 train.values 中，单值训练损失列留空，验证列取 validation.values.loss。DDPM 的验证列取选模用的 validation_reconstruction.loss，噪声验证单独保留在历史中。旧混叠模型的分角色结构与 T02_comp 扩散的扁平结构分别提取 input、denoised、delta，后者不重复计入 restored。未知格式返回具体名称和版本，指标列留空。
