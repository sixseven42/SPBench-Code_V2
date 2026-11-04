# 特殊流程参数表

本文件由 `python -m seismic_special.pix2pix.parameters` 生成；不得独立修改默认值。公共参数直接读取普通库 schema，未另建参数来源。中文使用说明见 [README](README.md)。

## special

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `format` | "any" | yes | — | {"const": "seismic-special-experiment"} | Independent canonical experiment format. |
| `schema_version` | "any" | yes | — | {"const": 1} | New experiment schema version. |
| `experiment` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "seed"]} | Experiment name and explicit model/shuffle seed. |
| `task` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "target_meaning", "output_meaning"]} | Scientific target and output meaning, independent of model name. |
| `data` | "object" | yes | — | {"additionalProperties": false, "required": ["source_alias", "roles", "split"]} | Source alias, explicit role mapping and unit assignment. |
| `data_pipeline` | "array" | yes | — | {"minItems": 1} | Ordered registered steps including stages and actual patch stride. |
| `model` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered network constructor and parameters. |
| `model_input` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Explicit model argument or channel composition. |
| `model_output` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Explicit primary model output selection. |
| `loss` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Retained half-weight discriminator BCE and generator BCE plus weighted L1. |
| `optimizer` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered parameter update rule. |
| `scheduler` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered epoch learning rate rule. |
| `trainer` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Single-process alternating optimization with explicit bounded batch limits. |
| `inference` | "object" | yes | — | {"additionalProperties": false, "required": ["batch_size"]} | Batching and explicitly matched restoration semantics. |
| `evaluation` | "object" | yes | — | {"additionalProperties": false, "required": []} | Explicit result evaluator or existing original-amplitude metrics selection. |
| `outputs` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | HDF5 result writer and display-only figure parameters. |
| `discriminator` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Conditioned adversarial discriminator in the isolated registry. |
| `d_optimizer` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Independent discriminator optimizer, resolved by the shared optimizer schema. |
| `d_scheduler` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Independent discriminator epoch scheduler, resolved by the shared scheduler schema. |

## special.experiment

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {"minLength": 1} | Human-readable run name. |
| `seed` | "integer" | yes | — | {"minimum": 0} | Nonnegative model initialization and epoch-shuffle seed; processing steps keep explicit seeds. |

## special.task

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {"minLength": 1} | Task label; not a per-task component whitelist. |
| `target_meaning` | "string" | yes | — | {"minLength": 1} | Must agree with existing stored target FieldSpec. |
| `output_meaning` | "string" | yes | — | {"minLength": 1} | Meaning of restored output; a matching reference is needed for metrics. |

## special.data

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `source_alias` | "string" | yes | — | {"minLength": 1} | Runtime source binding key; no machine path in scientific configuration. |
| `roles` | "object" | yes | — | {"additionalProperties": {"type": "string"}, "minProperties": 1} | Runtime role to existing source field mapping; target is supervision-only. |
| `split` | "object" | yes | — | {"additionalProperties": false, "required": ["assignment"]} | Task-independent allocation; patch units are planned before assignment. |
| `selection` | "object" | no | — | {"additionalProperties": false, "required": ["name", "params"]} | Optional registered gather eligibility before allocation; reused at prediction. |

## special.data.split

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `unit` | "any" | no | "gather" | {"enum": ["gather", "field_group", "patch"]} | Assign gathers, source-local constant-header groups, or preplanned samples. |
| `group_fields` | "array" | no | [] | {"uniqueItems": true} | Stored header names forming a field_group tuple. |
| `assignment` | "any" | yes | — | {"enum": ["sequential", "random", "explicit"]} | Unit allocation algorithm. |
| `ratios` | "array" | no | — | {"maxItems": 3, "minItems": 3} | Positive weights in train/validation/test order; normalized before largest-remainder allocation. |
| `counts` | "array" | no | — | {"maxItems": 3, "minItems": 3} | Exact unit counts summing to all selected units. |
| `seed` | "integer" | no | — | {"minimum": 0} | Explicit PCG64 seed for random assignment only. |
| `members` | "object" | no | — | {"additionalProperties": false, "required": ["train", "validation", "test"]} | Explicit unit indices in deterministic source/gather order; cover every unit exactly once. |

## special.data.split.members

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `train` | "array" | yes | — | {"minItems": 1, "uniqueItems": true} |  |
| `validation` | "array" | yes | — | {"minItems": 1, "uniqueItems": true} |  |
| `test` | "array" | yes | — | {"minItems": 1, "uniqueItems": true} |  |

## special.data.selection

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.model

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.model_input

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.model_output

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.loss

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "any" | yes | — | {"const": "pix2pix_adversarial"} |  |
| `params` | "object" | yes | — | {"additionalProperties": false, "required": []} |  |

## special.loss.params

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lambda_l1` | "number" | no | 100.0 | {"minimum": 0} | Generator L1 coefficient; adversarial BCE has unit weight. |

## special.optimizer

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.scheduler

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.trainer

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "any" | yes | — | {"const": "pix2pix_alternating"} |  |
| `params` | "object" | yes | — | {"additionalProperties": false, "required": ["epochs", "batch_size"]} |  |

## special.trainer.params

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `validation_interval` | "integer" | no | — | {"minimum": 1} | Validate every N completed epochs and at the final epoch; omission preserves every-epoch validation. Only validated epochs can update best. |
| `epochs` | "integer" | yes | — | {"minimum": 1} | Total completed epoch target. |
| `batch_size` | "integer" | yes | — | {"minimum": 1} | Training and validation batch size. |
| `shuffle` | "boolean" | no | true | {} | Deterministic epoch-seeded training shuffle. |
| `grad_clip` | ["number", "null"] | no | null | {"exclusiveMinimum": 0} | Optional gradient norm clipping. |
| `max_train_batches` | ["integer", "null"] | no | null | {"minimum": 1} | Explicit bounded smoke limit, not a full epoch when set. |
| `max_validation_batches` | ["integer", "null"] | no | null | {"minimum": 1} | Explicit validation limit recorded in the protocol. |

## special.inference

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `batch_size` | "integer" | yes | — | {"minimum": 1} | Bounded prediction batch size. |
| `restore_field` | "string" | no | — | {"minLength": 1} | Field whose recorded transformations the output reverses. |
| `kind` | "any" | no | — | {"enum": ["signal", "residual", "direct_noise"]} | signal/direct_noise include affine offsets; residual reverses slopes only. |
| `subtract_from_input` | "boolean" | no | — | {} | Subtract restored noise from the original input when explicitly selected. |
| `interpretation` | "object" | no | — | {"additionalProperties": false, "required": ["name", "params"]} | Explicit registered output interpretation; mutually exclusive with legacy restoration keys. |

## special.inference.interpretation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.evaluation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `metrics` | "array" | no | — | {"uniqueItems": true} | Metrics in the restored original-amplitude domain. |
| `name` | "string" | no | — | {} | Registered evaluator; omit only for the existing waveform metrics form. |
| `params` | "object" | no | — | {} | Parameters of the selected evaluator. |

## special.outputs

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "any" | yes | — | {"const": "hdf5"} |  |
| `params` | "object" | yes | — | {"additionalProperties": false, "required": []} |  |

## special.outputs.params

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `comparison_layout` | "any" | no | — | {"enum": ["standard", "residual"]} | Optional four-panel waveform comparison including prediction minus reference; unlabeled prediction keeps two panels. |
| `max_figures` | "integer" | no | 1 | {"minimum": 0} | Maximum per-run gather figures; zero disables plotting. |
| `percentile` | "number" | no | 99.0 | {"exclusiveMinimum": 0, "maximum": 100} | Input-only absolute percentile for shared figure display range. |

## special.discriminator

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.d_optimizer

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## special.d_scheduler

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

## runtime

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `sources` | "object" | no | {} | {"additionalProperties": {"items": {"type": "string"}, "type": ["string", "array"]}} | Source alias to paths; excluded from scientific configuration. |
| `output_dir` | "string" | yes | — | {"minLength": 1} | New run directory; never overwrite another run. |
| `device` | "any" | no | "cpu" | {"enum": ["cpu", "cuda"]} | Execution device; CUDA uses the explicitly visible runtime device. |
| `num_workers` | "integer" | no | 0 | {"minimum": 0} | DataLoader subprocess count. |
| `cache_bytes` | "integer" | no | 67108864 | {"minimum": 0} | Per-worker prepared-gather ndarray cache budget. |
| `num_threads` | "integer" | no | 1 | {"minimum": 1} | PyTorch CPU threads. |
| `resume` | "string" | no | — | {} | Epoch-boundary checkpoint to resume; output goes to a new directory. |

## model.pix2pix_generator

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Waveform channels; scalar gather adapters supply one channel. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Waveform channels; scalar gather adapters supply one channel. |

## discriminator.pix2pix_discriminator

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Waveform channels; scalar gather adapters supply one channel. |

## shared.optimizer.adam

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lr` | "number" | no | 0.001 | {"exclusiveMinimum": 0} | Learning rate. |
| `betas` | "array" | no | [0.9, 0.999] | {"maxItems": 2, "minItems": 2} | Adam momentum coefficients. |
| `eps` | "number" | no | 1e-08 | {"exclusiveMinimum": 0} | Denominator epsilon. |
| `weight_decay` | "number" | no | 0.0 | {"minimum": 0} | Weight decay coefficient (Adam: coupled; AdamW: decoupled). |
| `amsgrad` | "boolean" | no | false | {} | Enable AMSGrad variant. |

## shared.optimizer.adamw

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lr` | "number" | no | 0.001 | {"exclusiveMinimum": 0} | Learning rate. |
| `betas` | "array" | no | [0.9, 0.999] | {"maxItems": 2, "minItems": 2} | Adam momentum coefficients. |
| `eps` | "number" | no | 1e-08 | {"exclusiveMinimum": 0} | Denominator epsilon. |
| `weight_decay` | "number" | no | 0.0 | {"minimum": 0} | Weight decay coefficient (Adam: coupled; AdamW: decoupled). |
| `amsgrad` | "boolean" | no | false | {} | Enable AMSGrad variant. |

## shared.scheduler.none

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |

## shared.scheduler.step

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `step_size` | "integer" | yes | — | {"minimum": 1} | Epoch interval. |
| `gamma` | "number" | no | 0.1 | {"exclusiveMinimum": 0} | Multiplicative learning rate factor. |

## shared.scheduler.cosine

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `t_max` | "integer" | yes | — | {"minimum": 1} | Explicit period in epochs. |
| `min_lr` | "number" | no | 0.0 | {"minimum": 0} | Minimum learning rate. |

## shared.model_input.field_mapping

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fields` | "object" | yes | — | {"additionalProperties": {"type": "string"}, "minProperties": 1} | Forward argument to batch field mapping. |

## shared.model_input.channel_concat

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fields` | "array" | yes | — | {"minItems": 1} | Fields concatenated along the channel dimension. |
| `argument` | "string" | no | "x" | {} | Forward keyword argument. |

## shared.model_output.tensor

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |

## shared.model_output.key

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `key` | "string" | yes | — | {} | Mapping output key selecting the primary prediction. |

## shared.model_output.structured

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `primary` | "string" | yes | — | {"minLength": 1} | Mapping key containing the primary prediction. |
| `auxiliary` | "object" | no | {} | {"additionalProperties": {"minLength": 1, "type": "string"}} | Auxiliary role to raw mapping key; only explicitly selected outputs are exposed. |

处理、划分、解释、评价及输出参数分别由 [processing](../../seismic/processing/README.md)、[split](../../seismic/data/split/README.md)、[inference](../../seismic/inference/README.md)、[evaluation](../../seismic/evaluation/README.md)、[outputs](../../seismic/outputs/README.md) 的 schema/参数表拥有。这里引用，不复制默认。runtime.resume 虽属于公共表，S1明确拒绝；不表示支持续训。
