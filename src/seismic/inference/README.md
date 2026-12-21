# 独立预测与恢复

波形解释的 `restore_field` 可用模型输入、监督角色 `target`、`data.roles` 的角色名或变换的 `apply_to` 字段。拼写错误会在解析时报错。已声明字段在当前阶段没有变换时直接保留幅值。例如原幅值输出可使用未归一化的 `target`，即使无标签推理中不读取该数组。

runner.py 拥有 predict(checkpoint, source, *, runtime=None, overrides=None)。checkpoint（新格式路径）和 source（路径/DatasetRef/有序列表）必填；runtime 默认 None，执行需新 output_dir；overrides 默认 None，科学覆盖暂未实现，不能静默改权重绑定流程。返回 RunResult；模型定义、信号数值、评价、HDF5 写入均归共享模块。

参数细节由 [配置 schema](../config/README.md) 的 inference/runtime、[模型适配](../training/README.md) 和 [outputs](../outputs/README.md) 拥有：batch_size 正整数必填；restore_field 字符串必填，选择匹配的变换链；kind 必填 signal/residual/direct_noise；subtract_from_input 可选 false，用于从同原幅值 input 减去已恢复噪声。没有猜测模型输出含义的默认分支。

每次严格读取 checkpoint 参数/配置/持久状态，不打开原训练来源。预测字段按模型 input adapter 选择，target 不能进入模型或统计；synthetic noise 和 target construction 必须显式排除 predict。局部输入状态重算，全局训练状态只复用，缺失或 prefix 不符报错。

按道集规划/加载固定 patch，以当前样本状态逆处理后再 overlap sum/count 融合；保留实际窗口、原尺寸、源索引和覆盖。主输出形状为 `[B,1,trace,time]`；默认波形恢复，新初至解释见下文。多步非线性或复杂残差域的自动 lineage 尚需进一步合同覆盖，当前文档例子为已测试的单尺度主线。

最小无标签预测：

```python
from seismic.api import predict
result = predict("run/best.pt", "external_input.h5", runtime={"output_dir":"/tmp/new-prediction"})
print(result.artifacts["predictions"])
```

真实多源例子：`seismic-predict run/best.pt external_a.h5 external_b.h5 --runtime predict-runtime.yaml`。runtime 仅含 output_dir/device/num_workers/cache 等资源。若保存的 roles 指向不同 source 字段，新输入需保持其 input 对应字段；无需 target。多个文件的局部 gather_id 均可从 0 开始，source_key 不混淆。

有匹配 output_meaning 的 target 才计算原幅值指标；缺标签 metrics=not_applicable，预测仍成功。plot 使用 input-only 显示尺度，不影响网络输出。失败不发布不完整 predictions.h5，artifacts.json 标 failed；已成功文件若后续图/指标失败不冒称运行成功。

新增后处理/输出轴需声明输出 meaning/domain/覆盖/缺失与对应指标，并扩展 PredictionRecord/writer/loader 测试。新增输入形式从模型 adapter 和处理组件接入，不能在 runner 按任务复制分支。新增参数先改唯一 schema 和 checkpoint 绑定，再加缺状态/误配/当前标签不可用测试。旧容器不在这里猜键转换。

验证：`.venv/bin/python -m pytest -q tests/workflow/test_workflow.py`；训练文件移走、label 删除/增加预测精确相同、strict 权重/缺 global state 失败、U-Net/DnCNN/global/patch/noise/两通道和新进程 CLI 均实际运行。

## 显式历史 replay

公共 `api.predict(..., compatibility=None)` 新增可选 compatibility（完整 name/params dict 或 YAML 路径，默认 None 保持原调用）。显式指定时仅进入已经注册的历史边界；overrides 非空拒绝。replay.py 编排共享 HDF5/split、processing.synthetic、models 注册器、waveform.forward_waveform_batches、patch 融合、evaluation 与 outputs；compat 只解释现存权重，不包含科学算法。普通 runner 同样复用 waveform 前向检查。

`forward_waveform_batches(model,batches,config,device)` 四参数必填，batches 为 BatchRecord iterable；调用共享 input/output adapters，在 no_grad 下逐批返回 float32 CPU `[B,H,W]` 与原 views。要求输出 `[B,1,H,W]` 完全匹配结构形状，不能隐式广播或改变 patch；不拟合状态或恢复幅值。

`replay_selected(checkpoint,source,compatibility, *,runtime=None)` 前三参数必填、runtime 默认 None（实际须 output_dir）。runtime 复用 schema，但有序历史准备仅支持 num_workers=0、不接受 resume。输出目录新建；失败标 failed，不发布不完整 HDF5。仅读取全原数据元信息及选中测试道集波形，指标为了保持历史 full-test 频带估计，最多保留明确 201×201×625 的三份 float32 数组（约303 MB），不是全源读入。CPU microbatch 由配方声明，模型不变。全过程记录源/权重/hash、测试/patch身份、旧尺度、设备、版本、时间和内存。C1的三个固定历史配方复用同一循环，按原测试patch顺序跨道集组batch（默认320/360/192），有界预取并按原顺序释放道集/恢复状态；旧U-Net保留道集内microbatch。legacy_epoch按各自绑定的checkpoint_epoch记录（199/198/107），原U-Net仍为199。

逆处理：该历史道集归一化尺度对所有 patch 相同；float32 先拼接，在该归一化域评价，再调用旧数值内核恢复原幅值写 HDF5。普通 patch 归一化仍逐块逆处理后拼接，未改变。具体实例和所有参数见 [compat](../compat/README.md) 与 [运行模板](../../../configs/reproduction/README.md)。


## E02构造目标的恢复配方

训练中原始input-reference相减后对target归一化，预测使用restore_field=target及kind=signal（clean）/direct_noise（noise）；训练中先共享归一化input/reference再相减，预测使用restore_field=input及kind=residual。后者residual描述平移已抵消，不代表输出必定是noise。目标构造明确排除predict，因此独立输入不要求reference/target。

noise输出要转clean时显式subtract_from_input=true，先逆变换及拼接，再从原幅值input相减；直接预测clean时false。参数误配不具备通用自动纠正/检测，须使用匹配的完整配方。E02报告（维护资料不随本仓库分发）给出四种映射、4个真实优化器更新/实际网络预测及确定网络输出的恢复算术检查。验证：`.venv/bin/python -m pytest -q tests/processing/test_constructed_targets.py tests/processing/test_pipeline.py tests/test_docs.py`。无新API或checkpoint兼容变化。


E05已验证常规整道集gain→归一化→patch（或gain→patch→patch归一化）的逆恢复：逐patch先撤销归一化，再用该窗口原始时间的增益除回去，最后融合；noise恢复后才可从原幅值input相减。已有clip不可逆，不能将撤销gain/归一化后的截断信号称为未截断原波形；强增益的float32舍入边界见E05报告（维护资料不随本仓库分发）。验证命令：`.venv/bin/python -m pytest -q tests/processing/test_gather_gain_and_clipping.py tests/processing/test_pipeline.py tests/test_docs.py`。


E04：trace_mask同synthetic noise一样排除predict；外部提供input及同形observed（1已观测），归一化按声明保留该依赖，不依赖reference/target。全缺失patch在道集/切片前global路径保留并恢复；patch局部无观测仍明确失败。网络输出不自动粘回已观测原值，不隐式变更评价范围。

权重有data.selection时，在当前外部来源上执行同一门槛，记录selection.json并通过artifacts.selection返回；只对included道集预测和评价，原source_key保留。excluded记录为明确未纳入实验的成员，不生成假零预测或算作网络漏覆盖。全排除报错；HDF5不修改。未配置时旧推理行为不变，scientific overrides仍未支持。命令/多通道/NPZ观测字段例子见configs/interpolation/README.md；扩展筛选须保持checkpoint绑定和结果记录，验证test_selection.py/test_trace_mask.py。


共享forward现在返回ForwardResult，waveform消费result.primary；auxiliary只属于当前forward，不进入波形恢复或结果文件，推理不调用loss或要求训练标签。tensor/key既有配置、恢复顺序和checkpoint格式保持。structured输出可用于新模型；验证见test_training_contract.py的辅助波形训练、严格重载及禁止loss执行/训练源不可用的新进程预测。BCE/HUNet的logits不能按波形幅值恢复，概率/到时由下文first_break解释组件接入。

## B阶段：显式结果解释

`interpretation.py`拥有结果解释注册器、`resolve_interpretation(inference)`及`reconstruct(record,batches,pipeline,config,interpretation)`；五个reconstruct参数均必填，batches为共享前向产生的`(arrays,views)`迭代器。它返回PredictionRecord，只保留当前道集的累加器及首个patch状态，不读取标签、不执行loss。`waveform.py`的`forward_patch_batches(model,batches,config,device)`检查主输出`[B,1,trace,time]`；原`forward_waveform_batches`保留为同实现兼容入口。runner仍是一个，负责权重加载、数据访问、调用解释/评价/输出组件及产物状态。

新增配置采用`inference.interpretation: {name,params}`，与原restore_field/kind/subtract_from_input互斥。未指定新块时仍按原波形参数解析；已有配置哈希、checkpoint容器及旧波形结果读法不变。新解释配置属于科学身份，不能运行时偷偷替换。原科学override仍拒绝。

注册名：`waveform`输出原幅值波形；`first_break`输出完整概率图及逐道到时。参数以以下schema表为唯一来源。

<!-- BEGIN GENERATED PARAMETERS -->
### Test execution

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `preparation` | "any" | yes | — | {"enum": ["existing", "synthetic"]} | existing consumes observed inputs; synthetic executes fixed test-stage construction before normalization. |

### Waveform interpretation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `restore_field` | "string" | yes | — | {"minLength": 1} | Field whose saved transform chain is inverted. |
| `kind` | "any" | yes | — | {"enum": ["signal", "residual", "direct_noise"]} | Residual reverses slopes only; signal/direct_noise also restore offsets. |
| `subtract_from_input` | "boolean" | no | false | {} | Subtract restored noise from the original input. |
| `restore_order` | "any" | no | "patch_then_merge" | {"enum": ["patch_then_merge", "merge_then_restore"]} | Merge first only when the inverse state is shared across patches. |

### First-break interpretation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `accumulation_dtype` | "any" | no | "float32" | {"enum": ["float32", "float64"]} | Probability overlap sum precision; float32 matches the retained first-break kernel. |
| `input_domain` | "any" | yes | — | {"enum": ["logits", "probability"]} | Apply sigmoid only to logits, before overlap averaging. |
| `threshold` | "number" | yes | — | {"maximum": 1, "minimum": 0} | First reconstructed probability >= this explicit threshold is the pick. |
<!-- END GENERATED PARAMETERS -->

最小初至片段（完整可运行配方见[初至配置](../../../configs/first_break/README.md)）：

```yaml
inference:
  batch_size: 2
  interpretation:
    name: first_break
    params: {input_domain: logits, threshold: 0.5, accumulation_dtype: float32}
evaluation:
  name: first_break_picks
  params: {metrics: [coverage, hit_rate, mae_conditional], tolerances: [1, 3, 5]}
```

- 初至`task.output_meaning=first_break_probability`。阈值必填，0.5只是明确选用的旧代表配方值。logits在CPU按torch sigmoid逐patch转概率；已声明probability时只检查[0,1]，不重复sigmoid。默认float32重叠sum/count沿用旧初至内核；可明确选择float64，但不据此声明旧数值等价。补齐不参与拼接，非有限真实输出报错，不冒充漏检。
- 概率不做幅值逆变换。全部patch恢复位置后才取每道第一个`p>=threshold`；不是最大概率点，不平滑、不插值。`first_positive_pick(probability,coverage,*,threshold)`三参数均必填，输入同形二维概率与bool coverage，返回float64零基采样点及bool有效性。首批要求完整时间覆盖，缺口明确失败；无过阈值返回NaN/false。概率与到时独立保存，标签不能改变预测。
- 波形默认`patch_then_merge`保持现有行为。新`merge_then_restore`在完整覆盖时用共享状态恢复整道集；允许切片前gather/trace、前/后global归一化及切片前gain，逆变换按原处理链反序。独立patch尺度、patch局部gain或未声明可交换的扩展变换拒绝，提示使用逐patch逆处理。clip仍不可逆。noise相减在完整恢复后执行。
- 首批只消费主输出，训练辅助结果不自动落盘。首批初至配方使用已有共享U-Net，不能当作旧初至segmentation_head变体或HUNet已经迁移。GPU sigmoid/归约及历史权重结果没有由CPU对照代替验收。

扩展解释组件：在本模块REGISTRY注册`interpretation`族、唯一schema和构造器；实现`domain`、`params`、`validate(pipeline,config, *,stage="predict")`、`patch(array,view,pipeline)`、`finish(array,coverage,record,pipeline,first_view)`，最后返回主数组与附加PredictionField字典。校验按输入/状态/域能力，不判断task.name。实际需要其他轴或采样状态机时单独确认，不复制runner；新增图形域需在outputs提供renderer或关闭图像。新增恢复交换顺序先提供状态和数值等价证据。

验收：`SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/workflow/test_inference_contract.py tests/workflow/test_workflow.py`。旧`tools/preprocessing.py:first_pick_from_mask`和`engine/pipelines/first_break_inference.py:_run_inference_on_segment`（2a8525b）仅作为测试参考；新运行不导入旧库。详细范围见B阶段验收（维护资料不随本仓库分发）。

## 原测试集与外部测试数据

`api.evaluate_test(checkpoint, *, preparation, manifest=None, source=None, runtime=None)` 返回与 `predict` 相同的 RunResult。checkpoint 为必填严格权重路径；preparation 必填且由上表 Test execution schema 校验；manifest 为原划分 JSON 路径，source 为路径/DatasetRef/有序列表，两者恰选一个；runtime 可选 dict，实际运行要求新 output_dir，其余资源默认见配置模块。`testing.py` 负责请求、成员和观测摘要，`runner.py` 的同一个执行器负责模型前向、恢复、评价和输出；不调用训练器或 loss，不重新拟合状态。

- `manifest`：验证整个清单身份与 checkpoint 的 split_identity 一致，仅执行 test 成员，不改原清单。当前要求整道集成员；patch 划分明确报错，不能擅自扩大为整个道集评价。
- `source`：对所有满足已有 data.selection 的外部道集执行，不再划分，也不需要训练来源存在。结果保留新来源身份。
- `preparation="existing"`：使用现有 input/观测 mask，执行 predict 阶段处理，跳过合成噪声、缺道和训练目标构造。
- `preparation="synthetic"`：按原 pipeline 的 test 阶段生成固定观测，之后复用归一化、切 patch、共享前向及逆处理。观测退化须位于原始幅值域、整道集层及幅值处理之前；patch 级加噪或先变换参考再生成观测报错，需显式的其他评价协议。测试不设置训练 epoch。

最小例子（权重配置须声明可用的评价参考）：

```python
from seismic.api import evaluate_test
run = evaluate_test("train/best.pt", manifest="train/split_manifest.json",
                    preparation="synthetic", runtime={"output_dir":"test"})
external = evaluate_test("train/best.pt", source="new_paired.h5",
                         preparation="existing", runtime={"output_dir":"external-test"})
```

真实配方及命令见 [九组合验证](../../../configs/validation/README.md)。测试入口要求启用指标且每道集有语义匹配的独立参考；缺参考、含义不符时失败且不发布 predictions.h5。无标签数据继续使用 `predict`，指标为 not_applicable。波形参考由 `evaluation.params.reference_field` 指定，省略保留旧 target；原始 clean 不随模型输入归一化。外部字段名字须符合权重绑定的 data.roles；先显式导入/映射，不猜字段含义。

每次测试额外写 `test_request.json`（format=seismic-next-test/version=1：来源、实际成员、preparation、checkpoint/config/split 身份）及 `test_observations.json`（format=seismic-next-test-observations/version=1：run_id、逐道集 source_key、shape、stage、patches、observation_sha256、mask_sha256）。摘要覆盖数组 dtype、shape 和连续字节，比较要求精确相同；run_id 纳入测试请求身份，路径不进入科学身份。这里固定的是观测生成身份，不默认保存含噪数组；需要检查实际数组时可以明确导出派生数据，原来源保持只读。

新增测试观测明细中的 source_fields 将模型输入字段映射到原文件字段，合成观测或无直接原字段的输入记 null，构造顺序见 data_pipeline。auxiliary_sha256 只摘要主观测和已记录掩码以外的可用道集输入。covered_points 为融合后实际覆盖点数，可与 shape 的维度乘积对照，标签有效性另计。预测及回放的数值环境见 artifacts.json 的 execution，旧文件缺项不回填。

测试一次只保留一个道集的准备视图，PreparedGatherDataset 将它切片，0/2 workers 使用同一已准备观测；不因 cache_bytes 改变或重新生成观测。当前活动道集不属于跨道集 LRU 缓存，内存随最大道集及 worker 副本增长。global 复用 checkpoint 中训练总体状态；gather/patch 用测试观测计算；逐 patch 恢复先于融合。

扩展规则：新增准备模式先扩 TEST_SCHEMA、成员/观测提供器及精确身份测试；新增评价域注册评价组件；前向/恢复/输出继续共享。新增来源字段遵循 data.records/roles，不在 CLI 创建任务分支。验证：`.venv/bin/python -m pytest -q tests/workflow/test_test_execution.py tests/workflow/test_inference_contract.py tests/test_docs.py`。旧 predict 参数、默认配置身份、历史 replay 路径保持。


## 按执行阶段校验恢复顺序

解释器的`validate(pipeline,config, *,stage="predict")`保留原两参数调用，新增可选stage字符串（默认predict）。配置解析按默认predict检查；runner在准备数据/模型前向及创建输出目录前，按实际阶段再次校验：普通predict和existing测试用predict，synthetic测试用test。不执行的test专用变换不会使合法predict失败。

merge_then_restore只允许实际执行的共享状态；test专用逐patch归一化或patch局部gain现在同样报错并提示patch_then_merge。波形解释器还在消费每个patch时检查其实际states，因此直接调用reconstruct也不能绕过局部恢复顺序检查。共享gather归一化/道集gain等合法变换仍可先拼接后恢复，原浮点算法、配置身份、权重格式与九组配方不变。

新增自定义解释器须在validate接收该可选关键字，并按实际执行阶段检查状态依赖；first_break接受同一接口，其二值标签/概率合同保持。stage是执行上下文，不写入科学配置或另设参数默认。最小调用为`interpretation.validate(pipeline, config, stage="test")`；真实入口仍用前述evaluate_test命令。验证：`tests/workflow/test_inference_contract.py`新增test-only局部归一化/gain拒绝、直接重建拒绝、逐patch正确恢复、共享状态合法恢复和真实runner早期拒绝；审计经过见当前计划（维护资料不随本仓库分发）。

C2a的三个历史配方复用上述同一replay执行器：若配方含model_input，直接交给共享field_mapping适配器（SCRN的x0）；既有配方省略时保持x=input。没有按模型名字新增前向分支、二次残差相减或噪声级推断。所有模型仍严格加载且eval/no_grad；模型内部反馈/固定条件通道按自身配置执行。

## C2b成对历史准备

`paired_replay.py`仅编排显式paired_loaded_source协议，入口仍api.predict的compatibility，由replay_selected按准备合同分派。它复用 `_forward_replay_gathers` 的跨道集batch/前向/融合循环，不按模型名复制推理。`replay_paired(checkpoint, source, recipe, *, runtime=None)`接已解析固定配方，权重读取、split、Pipeline、归一化、评价和HDF5均复用owner。

`validate_paired_record(record,params)`核验字段来源/完整float32 trace,time/含义/实际dt/源道序；`paired_sequence(store,selected,params,scale)`产生 `(record, normalized_input, normalized_clean, stats)`，reference按input/噪声分别归一化后相减。全源input最大值流式重算并核验，仅该历史合同使用loaded_source，不改变普通训练拟合；明确记录全部1809成员。标签不进入模型或改变输入尺度。

噪声预测float32拼接→归一化input减噪声→该域pooled评价→统一尺度逆处理保存原幅值clean。输入/标签不重新拼接，与选定的旧批评价器顺序一致。运行只保留201测试道集的输入/参考/预测；source全量逐道集扫描而不整库堆入内存。preparation_state.json、receipt.json、完整resolved_config、split_manifest、metrics_summary与原HDF5输出均保存。错误标记失败，HDF5保持原子写入；输出目录不覆盖。

最小/真实命令及完整参数表分别由[复现配置](../../../configs/reproduction/README.md)、[compat](../compat/README.md)拥有；runtime同既有接口。新增准备协议先确认数据和状态总体，再复用前向/融合与输出，不把不同相减位置混作同一身份。验证：`tests/workflow/test_paired_replay.py`核验固定协议、字段漂移和pooled评价；跨道集有界前向/尾批/恢复状态由已有test_replay.py覆盖。GPU全测试指标与无冻结逐点波形的限制见C2b报告（维护资料不随本仓库分发）。

## C2c成对历史推理扩展

paired_replay继续复用 `_forward_replay_gathers`、共享batch forward、融合和HDF5输出，未新增多次波训练/推理循环。原面波配置身份与默认行为保持。多次波协议显式声明test_ffids（逐道集）、归一化method/expected_stats、clean_inverse、experiment_id/level及评价总体，不根据模型名猜科学语义。

`fit_paired_state(store, params, *, work_dir=None)` 在验证每个来源记录后返回float标量stats；max_abs逐道集归约，mean_std用临时磁盘float32连续volume保留NumPy全数组归约顺序，成功或失败清理临时文件。638×638×1976时临时文件约3.22GB，std归约还需同量级中间内存；前向仍是有界patch队列，不能声称整个评价恒定内存。指标保留3份64×638×1976 float32数组，合计约0.97GB，频谱/SSIM另有工作内存。

`paired_sequence(store, selected, params, scale)` 接受max_abs标量（旧接口）或完整stats字典，逐记录验证FFID，将完整仿射归一化后的input/noise相减，返回record/input/clean/stats；`restore_paired_clean(clean, stats, params)` 按clean_inverse=affine（原默认）或difference恢复。mean_std差值只乘max(std,epsilon)，不加mean；这个限定协议的最终clean恢复在共享尺度拼接之后进行，普通逐patch逆处理不变。输入/预测缺覆盖或不有限即失败。

mean_std的loaded_source统计仅用于显式固定历史协议；普通训练仍只拟合train，独立预测只读取checkpoint状态。两份旧权重的完整64炮测试命令见[reproduction](../../../configs/reproduction/README.md)，新训练/外部输入见[多次波配置](../../../configs/multiples/README.md)。验证：`tests/workflow/test_multiples_replay.py tests/workflow/test_paired_replay.py tests/workflow/test_c2c_workflow.py`。

## C2d外部插值重推理

interpolation_replay.py拥有固定外部源的准备/评价/输出编排，仍调用共享 `_forward_replay_gathers`，没有第二套模型前向循环。该循环新增可选params.patch_restore_field，缺省None保持既有协议；指定input时调用Pipeline.restore逐patch逆处理，再加入共享OverlapAccumulator。测试以不同窗口尺度和跨道集尾批验证顺序，不能将逐patch状态取一份用于整道集恢复。

`external_sequence(store, params)`读取/核验完整外部source，返回record/masked/reference/state；state记录missing_trace_indices。`interpolation_pipeline(params)`构造共享patchify→normalize；`validate_external_record(record, params)`拒绝来源、float64导入dtype、shape、轴、标签有效性、FFID/道序或真实dt漂移。上述params来自固定compat schema；本批只支持uniform、完整clean源，不是泛化的新测试入口。

插值回放在拼接后用 restore_prediction 按原协议先乘全局尺度，再按计算数组的实际 dtype 逆球面增益。测试用独立双精度公式核对前向路径，往返校验调用同一逆处理，避免在逆增益中混用不同精度的时间轴。

`replay_interpolation(checkpoint, source, recipe, *, runtime=None)`支持单一路径/DatasetRef/单元素列表（含CLI传入列表），要求单源完整1809道集、num_workers=0且不resume；返回RunResult。读取原五键权重，strict构造模型，source hash使用实际store.refs路径；model/gain/mask/patch/归一化/评价总体均记录在resolved_config及receipt。predictions.h5为原幅值clean，保留来源键、原道位置、覆盖/有效性和实际采样；test_members.json列全源成员，preparation_state.json保存每道集缺失位置和评价参考尺度。失败标artifacts failed，不冒称验收成功。

source/gain/模型轴实际是trace/time；原source dt=.008和历史gain/指标dt=.002分别记录。网络输入的尺度仅来自masked input patch，评价全局尺度来自完整增益参考，两者不混用。没有冻结逐点波形，输出只能验收其结构/覆盖及对应指标。前向队列有界；评价保留两份1809×201×625 float32数组约1.82GB，SSIM/频谱还有工作内存，不声称整次评价常量内存。

普通新输入仍使用predict或evaluate_test已有接口；不要因为历史协议特殊就复制训练器。来源/完整参数和可运行命令见[compat](../compat/README.md)与[reproduction](../../../configs/reproduction/README.md)。验证：`tests/workflow/test_interpolation_replay.py tests/workflow/test_replay.py tests/workflow/test_c2d_workflow.py`。


## C3a：显式mask与结构化CFunet输出

普通CFunet的field_mapping传input/observed，structured选择final为主结果；现有forward_patch_batches只保存primary，无额外推理循环。外部无标签预测仍需真实observed字段，不能用input==0猜缺道。

固定插值历史编排增加prepare_observation_sample(sample, params)：只在params.observation_mask声明normalized_patch_trace_max_abs时，于归一化之后按二维input每道最大绝对值>threshold产生float32 observed并广播时间轴，不修改原sample；已有同名字段/非有限或非二维input/未知rule拒绝。普通predict不走此规则。_forward_replay_gathers新增可选sample_transform回调，缺省None保持原执行；回调在prepare_sample之后、collate之前应用，patch身份和逆处理状态仍来自原view。

interpolation_replay显式读取协议的model_input/model_output（省略保持C2d旧默认），CFunet使用mask映射和final字典键；准备状态记录observation_mask规则。新固定128×128、50%重叠下每道集27patch、全源48843patch，batch64共764批；总参考/预测存储规模仍由道集数决定，不能按较小patch声称全评价常量内存。边界、完整参数、命令见[compat](../compat/README.md)与[复现配置](../../../configs/reproduction/README.md)。验证tests/workflow/test_c3a_replay.py及已有test_interpolation_replay.py。

## C4a初至历史权重

`first_break_replay.py` 由现有 predict(..., compatibility=...) 入口按显式 preparation 调用，复用 build_model、Pipeline、plan_patches、collate_samples、supervised.forward、reconstruct 和 HDF5 writer；没有独立模型或训练循环。公开参数、材料、运行命令见 [compat](../compat/README.md) 和[复现配置](../../../configs/reproduction/README.md)。

Halfmile 按固定整炮清单取549段/3236patch，输入整段99.5%裁幅→max_abs→128×512/stride64×256，跨段batch64。旧标签转换由 legacy_patch_labels(picks,ref) 拥有：整道二值标签先求原始初至，全零道/结构补齐在旧loss内为−1，时间窗外到时不进旧pick总体。共享普通训练不执行这种历史负值约定。

输出标准 predictions.h5 概率、sample/seconds到时和源索引；metrics_summary.json 明确 legacy_patch_batch_weighted_v1。旧冻结材料只存指标，不能声称逐点波形一致。来源/shape/dtype/意义、完整性、采样、权重配置、test顺序、patch数量不符时拒绝并写失败回执，禁止猜状态或宽松加载。扩展新固定协议先核完整材料与独立评价，新增模型仍通过共享注册器。

C4b沿用同一first_break_replay编排，协议可显式提供model_output与legacy_side_weight；省略仍为原tensor/0.0。HUNet使用structured fused/sides，一次共享forward同时为历史loss提供5个辅助分支，为概率拼接提供fused；不为它复制循环。legacy loss辅助张量只在当前batch使用，HDF5仍保存主概率与到时。DnCNN-Seg、DSU-Net、STUNet沿原tensor默认。四份选定权重共549段/3236patch每份，字段/处理/划分沿C4a；命令与材料见复现README。

## C5直接clean配对历史路径

`paired_replay.py` 在原面波/多次波默认行为上扩展显式 `prediction_kind=direct_clean`、`normalization.scope=gather`、`metric_reconstruct_inputs=true` 和 `metric_protocol=blending_b1`。参数唯一来源是[compat表](../compat/README.md)；省略新字段仍执行原noise相减及原评价。配对角色允许clean，数据保留float32 `[trace,time]`；每集input状态独立计算，目标不参与尺度。全部386集的原索引、字段摘要、FFID序列及接收点坐标核验后，仅测试43集进入前向；已验证的局部尺度列表写入preparation_state.json。

共享跨道集forward与OverlapAccumulator保持旧float32累加。历史输入/参考也经相同patch拼接再用于指标，模型结果直接为clean；恢复后写原幅值HDF5。失败不改权重/来源，artifacts记录失败。生产不导入旧库。扩展其他配对目标/评价应先明确协议并增加显式字段，不按任务复制流程；见`tests/workflow/test_blending_replay.py`的直接零输出、局部状态及身份拒绝检查。

`selected_seg45_unet_historical_batch` 复用原高斯路径，仅显式选择跨道集组批与历史batch192；原 `selected_seg45_unet` 的CPU4/逐集行为及解析身份保留。运行命令和材料见[复现配方](../../../configs/reproduction/README.md)。

历史插值新增四基础配方。`interpolation_replay.external_sequence`可按固定`input_normalization`在gain后、mask前应用全源参考scale；无patch尺度时共享前向直接拼接。保存原幅值前先撤销全源scale再撤销gain。该分支只由compat固定协议消费，不改变日常train-only拟合和逐patch逆处理。`tests/workflow/test_interpolation_replay.py`独立核对输入窗口/拼接/幅值恢复，真实旧权重全量对照见本轮报告（维护资料不随本仓库分发）。
