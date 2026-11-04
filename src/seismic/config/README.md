# 实验配置解析

resolver.py 拥有 ResolvedConfig(scientific: dict, runtime: dict, config_id: str)，三字段必填；resolve_config(config, *, runtime=None, overrides=None) 接 YAML 路径/dict/ResolvedConfig，返回完全展开的当前可执行实验。runtime 默认 None（实际执行必须提供 output_dir）；overrides 默认 None，非空显式覆盖暂未实现，提示提供完整实验配置，不能静默忽略。

当前格式 seismic-next-experiment/schema_version=1，与旧 type/config version 无自动兼容。schema 校验、模型/处理/训练组件解析共用各组件唯一参数来源。resolver 不读数据、不训练、不拟合状态；数据实际形状和 FieldSpec 意义在执行入口校验。所有默认、步骤阶段、实际 patch stride 写入 resolved_config.yaml。

<!-- BEGIN GENERATED PARAMETERS -->
### Experiment

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `format` | "any" | yes | — | {"const": "seismic-next-experiment"} | Independent canonical experiment format. |
| `schema_version` | "any" | yes | — | {"const": 1} | New experiment schema version. |
| `experiment` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "seed"]} | Experiment name and explicit model/shuffle seed. |
| `task` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "target_meaning", "output_meaning"]} | Scientific target and output meaning, independent of model name. |
| `data` | "object" | yes | — | {"additionalProperties": false, "required": ["source_alias", "roles", "split"]} | Source alias, explicit role mapping and unit assignment. |
| `data_pipeline` | "array" | yes | — | {"minItems": 1} | Ordered registered steps including stages and actual patch stride. |
| `model` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered network constructor and parameters. |
| `model_input` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Explicit model argument or channel composition. |
| `model_output` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Explicit primary model output selection. |
| `loss` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered valid-element loss. |
| `optimizer` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered parameter update rule. |
| `scheduler` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered epoch learning rate rule. |
| `trainer` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Shared supervised lifecycle parameters. |
| `inference` | "object" | yes | — | {"additionalProperties": false, "required": ["batch_size"]} | Batching and explicitly matched restoration semantics. |
| `evaluation` | "object" | yes | — | {"additionalProperties": false, "required": []} | Explicit result evaluator or existing original-amplitude metrics selection. |
| `outputs` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | HDF5 result writer and display-only figure parameters. |

### Runtime

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `sources` | "object" | no | {} | {"additionalProperties": {"items": {"type": "string"}, "type": ["string", "array"]}} | Source alias to paths; excluded from scientific configuration. |
| `output_dir` | "string" | yes | — | {"minLength": 1} | New run directory; never overwrite another run. |
| `device` | "any" | no | "cpu" | {"enum": ["cpu", "cuda"]} | Execution device; CUDA uses the explicitly visible runtime device. |
| `num_workers` | "integer" | no | 0 | {"minimum": 0} | DataLoader subprocess count. |
| `cache_bytes` | "integer" | no | 67108864 | {"minimum": 0} | Per-worker prepared-gather ndarray cache budget. |
| `num_threads` | "integer" | no | 1 | {"minimum": 1} | PyTorch CPU threads. |
| `resume` | "string" | no | — | {} | Epoch-boundary checkpoint to resume; output goes to a new directory. |

### experiment

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {"minLength": 1} | Human-readable run name. |
| `seed` | "integer" | yes | — | {"minimum": 0} | Nonnegative model initialization and epoch-shuffle seed; processing steps keep explicit seeds. |

### task

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {"minLength": 1} | Task label; not a per-task component whitelist. |
| `target_meaning` | "string" | yes | — | {"minLength": 1} | Must agree with existing stored target FieldSpec. |
| `output_meaning` | "string" | yes | — | {"minLength": 1} | Meaning of restored output; a matching reference is needed for metrics. |

### data

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `source_alias` | "string" | yes | — | {"minLength": 1} | Runtime source binding key; no machine path in scientific configuration. |
| `roles` | "object" | yes | — | {"additionalProperties": {"type": "string"}, "minProperties": 1} | Runtime role to existing source field mapping; target is supervision-only. |
| `split` | "object" | yes | — | {"additionalProperties": false, "required": ["assignment"]} | Task-independent allocation; patch units are planned before assignment. |
| `selection` | "object" | no | — | {"additionalProperties": false, "required": ["name", "params"]} | Optional registered gather eligibility before allocation; reused at prediction. |

### inference

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `batch_size` | "integer" | yes | — | {"minimum": 1} | Bounded prediction batch size. |
| `restore_field` | "string" | no | — | {"minLength": 1} | Field whose recorded transformations the output reverses. |
| `kind` | "any" | no | — | {"enum": ["signal", "residual", "direct_noise"]} | signal/direct_noise include affine offsets; residual reverses slopes only. |
| `subtract_from_input` | "boolean" | no | — | {} | Subtract restored noise from the original input when explicitly selected. |
| `interpretation` | "object" | no | — | {"additionalProperties": false, "required": ["name", "params"]} | Explicit registered output interpretation; mutually exclusive with legacy restoration keys. |

### evaluation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `metrics` | "array" | no | — | {"uniqueItems": true} | Metrics in the restored original-amplitude domain. |
| `name` | "string" | no | — | {} | Registered evaluator; omit only for the existing waveform metrics form. |
| `params` | "object" | no | — | {} | Parameters of the selected evaluator. |
<!-- END GENERATED PARAMETERS -->

组件块均为 name/params；参数由对应 [processing](../processing/README.md)、[models](../models/README.md)、[training](../training/README.md) schema 拥有。data.source_alias 只绑定机器来源；data.roles 为运行角色→存储字段，可添加 mask 等输入角色；target 是监督专用角色，不能进入预测输入适配器。模型输入依赖必须完整提供，当前样本路径要求对齐二维字段，不隐式补齐形状或猜坐标。

config_id 对展开科学配置取 SHA256，排除 runtime 和 source_alias；实际 run_id 另包含选中数据身份/修订、划分及持久处理状态，不把同配置不同数据误认为同一科学运行。路径可移动；来源 UUID/revision/成员变化仍改变运行身份。当前没有新库发布协议叶标签，所有运行按自定义组合使用，不以任务名称拒绝合法组件。

最小可运行例子参见 [U-Net 配置](../../../examples/tutorial/experiment.yaml)；这是有界测试配置，不是已复现历史实验。运行：

```python
from seismic.api import resolve_config, train
resolved = resolve_config("examples/tutorial/experiment.yaml", runtime={
    "sources": {"prepared": "/data/paired.h5"}, "output_dir": "/tmp/new-run", "device": "cpu",
})
result = train(resolved)
```

真实机器配置可增加 num_workers=2、cache_bytes=67108864；CUDA 仅在已分配且可见设备和 CUDA torch 环境中执行，本机只有 CPU 验收。数据需至少四个道集满足模板 2/1/1，明确映射 input/target，target meaning=clean。输入不符给字段/组件修复提示，旧权重和旧配置不能自动升级。

新增顶层/组件参数：修改 owning schema、resolve/default 消费、科学/资源身份排除规则与失败测试；重新生成文档表并覆盖保存后重新解析。新增模型/损失等从其注册器接入，不复制 resolver 分支。新增带拟合状态的处理需同时实现 fit、序列化、prefix 绑定及无标签预测验证；当前通用扩展合同尚不覆盖所有特殊策略。

验证：`.venv/bin/python -m pytest -q tests/workflow/test_workflow.py tests/test_docs.py`，覆盖机器路径不改 config_id、未知字段、完整配置绑定与独立进程入口。


可选data.selection使用统一{name,params}组件块，现有{name:min_traces,params:{minimum:16}}按原道数筛选实验成员，属于科学配置并绑定checkpoint；阈值由selection唯一schema拥有。省略时不新增默认键/筛选，旧科学身份保持。resolver只校验参数，实际门槛是否留下足够集合在执行时检查。训练与独立预测复用此块，科学覆盖接口仍未开放。完整例子及扩展见data/selection/README.md与tests/fixtures/configs/interpolation/synthetic_gather.yaml，测试test_selection/test_trace_mask/test_docs。


训练合同解析会调用loss组件自身validate，并根据output adapter.auxiliary_names能力声明检查必需辅助结果，不按任务/模型名白名单。零权重侧项不要求sides；未知adapter能力留当前forward检查。来源字段在batch进入forward前验证，解析不读取训练来源，也不会使无标签推理需要target。新structured及三种损失的参数唯一来源和完整示例见training README；既有tensor/key/MSE配置不新增默认键或改变科学身份。验证test_training_contract/test_docs。

B阶段新增`inference.interpretation: {name,params}`与`evaluation: {name,params}`。解释参数由inference/interpretation.py唯一schema拥有，评价参数由evaluation/components.py拥有，完整表分别在所属README。旧波形inference的restore_field/kind/subtract_from_input和旧evaluation.metrics继续解析且保持原科学哈希；新旧形式不能混用，新形式完整参数写入配置并绑定checkpoint。schema_version仍为1，纯加法扩展；旧二进制不承诺能运行新增组件。


## 可选评价与输出扩展

waveform_full由evaluation注册表及唯一schema解析；checkpoint_interval、comparison_layout和training_monitor都是可选且不向旧配置注入默认块。旧checkpoint重新解析身份保持；新正式随机噪声配方用experiment.name的v2区分评价/输出改变，不重写旧checkpoint。training_monitor在解析时检查原幅值解释及观测构造顺序；各特殊schema只暴露自身消费的控制项。参数、示例与验证见[训练](../training/README.md)、[评价](../evaluation/README.md)和[输出](../outputs/README.md)。
