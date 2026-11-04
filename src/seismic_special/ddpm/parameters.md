# 特殊流程参数表

本文件由 `python -m seismic_special.ddpm.parameters` 生成；不得独立修改默认值。公共参数直接读取普通库 schema，未另建参数来源。中文使用说明见 [README](README.md)。

## special

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `format` | "any" | yes | — | {"const": "seismic-special-ddpm-experiment"} | Independent canonical experiment format. |
| `schema_version` | "any" | yes | — | {"const": 1} | New experiment schema version. |
| `experiment` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "seed"]} | Experiment name and explicit model/shuffle seed. |
| `task` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "target_meaning", "output_meaning"]} | Scientific target and output meaning, independent of model name. |
| `data` | "object" | yes | — | {"additionalProperties": false, "required": ["source_alias", "roles", "split"]} | Source alias, explicit role mapping and unit assignment. |
| `data_pipeline` | "array" | yes | — | {"minItems": 1} | Ordered registered steps including stages and actual patch stride. |
| `model` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered network constructor and parameters. |
| `model_input` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Explicit model argument or channel composition. |
| `model_output` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Explicit primary model output selection. |
| `loss` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Objective on predicted versus sampled diffusion noise, distinct from observed degradation. |
| `optimizer` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered parameter update rule. |
| `scheduler` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Registered epoch learning rate rule. |
| `trainer` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} |  |
| `inference` | "object" | yes | — | {"additionalProperties": false, "required": ["batch_size"]} | Batching and explicitly matched restoration semantics. |
| `evaluation` | "object" | yes | — | {"additionalProperties": false, "required": []} | Explicit result evaluator or existing original-amplitude metrics selection. |
| `outputs` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | HDF5 result writer and display-only figure parameters. |
| `diffusion` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Forward schedule and corrected reverse sampling contract. |
| `reconstruction_loss` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} | Independent clean reconstruction objective for best checkpoint selection. |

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
| `name` | "string" | yes | — | {} |  |
| `params` | "object" | yes | — | {} |  |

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
| `name` | "any" | yes | — | {"const": "ddpm"} |  |
| `params` | "object" | yes | — | {"additionalProperties": false, "required": ["epochs", "batch_size"]} |  |

## special.trainer.params

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `validation_interval` | "integer" | no | — | {"minimum": 1} | Validate every N completed epochs and at the final epoch; omission preserves every-epoch validation. Only validated epochs can update best. |
| `checkpoint_interval` | "integer" | no | — | {"minimum": 1} | Save every N completed epochs and the final epoch; omission preserves every-epoch snapshots. Best updates immediately. |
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
| `training_monitor` | "object" | no | — | {"additionalProperties": false, "required": []} |  |
| `max_figures` | "integer" | no | 1 | {"minimum": 0} | Maximum per-run gather figures; zero disables plotting. |
| `percentile` | "number" | no | 99.0 | {"exclusiveMinimum": 0, "maximum": 100} | Input-only absolute percentile for shared figure display range. |

## special.outputs.params.training_monitor

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `sample_interval` | "integer" | no | 5 | {"minimum": 0} | Completed-epoch interval for a validation waveform sample figure; zero disables. |
| `curve_interval` | "integer" | no | 5 | {"minimum": 0} | Refresh training curves every N epochs and at completion; zero disables. |
| `metric_interval` | "integer" | no | 5 | {"minimum": 0} | Reconstruct training and validation gathers for original-amplitude monitoring every N epochs; zero disables. |
| `seed` | "integer" | no | 42 | {"minimum": 0} | Independent monitoring sample and sampling seed; training RNG is restored afterward. |
| `max_gathers` | ["integer", "null"] | no | null | {"minimum": 1} | Optional explicit per-split monitoring gather cap; null covers all split gathers. |

## special.diffusion

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "any" | yes | — | {"const": "linear_ddpm"} |  |
| `params` | "object" | yes | — | {"additionalProperties": false, "required": []} |  |

## special.diffusion.params

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `num_timesteps` | "integer" | no | 1000 | {"minimum": 1} | Forward diffusion schedule length. |
| `beta_start` | "number" | no | 0.0001 | {"exclusiveMaximum": 1, "exclusiveMinimum": 0} | First beta of the linear schedule. |
| `beta_end` | "number" | no | 0.02 | {"exclusiveMaximum": 1, "exclusiveMinimum": 0} | Last beta of the linear schedule; both endpoints must lie in (0,1). |
| `eval_sample_steps` | ["integer", "null"] | no | 10 | {"minimum": 1} | Validation requested DDIM steps; null executes full posterior chain. |
| `inference_steps` | ["integer", "null"] | no | 100 | {"minimum": 1} | Prediction requested DDIM steps; stride=max(1,T//steps), so actual count may differ. |
| `use_ddim` | "boolean" | no | true | {} | Enable strided DDIM; false requires both step fields null. |
| `ddim_eta` | "number" | no | 0.0 | {"maximum": 1, "minimum": 0} | DDIM stochasticity; zero still has random initial x_T. |
| `seed` | "integer" | no | 42 | {"minimum": 0} | Independent prediction sampling seed; batch composition also affects random draws. |

## special.reconstruction_loss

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

## replay

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `protocol` | "any" | no | "seg45" | {"enum": ["seg45", "t02_comp"]} | Explicit pinned historical material selection; never inferred from checkpoint filename. |

## model.ddpm

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 2 | {"minimum": 1} | Concatenated condition and diffusion variable channels; first adapter requires two. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Predicted diffusion noise channels; first adapter requires one. |
| `base_channels` | "integer" | no | 64 | {"minimum": 1} | Initial U-Net width; must satisfy GroupNorm divisibility. |
| `channel_mults` | "array" | no | [1, 2, 4, 8] | {"minItems": 1} | Encoder widths relative to base_channels. |
| `time_emb_dim` | "integer" | no | 256 | {"minimum": 1} | Projected sinusoidal timestep embedding width. |
| `num_res_blocks` | "integer" | no | 1 | {"minimum": 1} | Residual blocks in each encoder/decoder level. |
| `use_attention` | "boolean" | no | true | {} | Four-head bottleneck self-attention. |

## shared.loss.mse

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |

## shared.loss.l1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `reduction` | "any" | no | "mean" | {"enum": ["mean"]} | Mean absolute error over structural and label-valid elements; epoch aggregation uses the same population. No observed-mask filtering. |

## shared.loss.hybrid_mse_afm

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lambda_afm` | "number" | no | 0.1 | {"minimum": 0} | AFM coefficient added to MSE; historical Enhanced recipe uses 0.001. |
| `eps` | "number" | no | 0.001 | {"exclusiveMinimum": 0} | Target spectral magnitude floor in the retained adaptive weights. |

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

## shared.loss.normalized_observed_l1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `eps` | "number" | no | 1e-06 | {"exclusiveMinimum": 0} | Positive lower bound for the observed-count denominator. |

## shared.loss.bce_dice

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `bce_weight` | "number" | no | 0.5 | {"minimum": 0} | BCE valid-element mean coefficient; zero disables this term. |
| `dice_weight` | "number" | no | 0.5 | {"minimum": 0} | Mean per-valid-sample Dice loss coefficient; at least one BCE/Dice coefficient must be positive. |
| `smooth` | "number" | no | 1.0 | {"exclusiveMinimum": 0} | Positive smoothing in each sample Dice numerator and denominator. |
| `pos_weight` | ["number", "null"] | no | null | {"exclusiveMinimum": 0} | Optional positive-class BCE weight; denominator remains the valid-element count. |

## shared.loss.first_break_hunet

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `bce_weight` | "number" | no | 0.5 | {"minimum": 0} | BCE valid-element mean coefficient; zero disables this term. |
| `dice_weight` | "number" | no | 0.5 | {"minimum": 0} | Mean per-valid-sample Dice loss coefficient; at least one BCE/Dice coefficient must be positive. |
| `smooth` | "number" | no | 1.0 | {"exclusiveMinimum": 0} | Positive smoothing in each sample Dice numerator and denominator. |
| `pos_weight` | ["number", "null"] | no | null | {"exclusiveMinimum": 0} | Optional positive-class BCE weight; denominator remains the valid-element count. |
| `side_weight` | "number" | yes | — | {"minimum": 0} | Coefficient for every side BCE/Dice loss; zero removes the side dependency. |

## shared.loss.anet_ssim_l1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lambda_l1` | "number" | no | 1.0 | {"minimum": 0} | Coefficient of L1 added to negative global-patch SSIM. |
| `ssim_mode` | "string" | no | "global_patch" | {"enum": ["global_patch"]} | Per-sample SSIM over all channels and spatial elements. |
| `c1` | "number" | no | 0.0001 | {"exclusiveMinimum": 0} | Constant in the luminance factor. |
| `c2` | "number" | no | 0.0009 | {"exclusiveMinimum": 0} | Constant in the covariance factor. |

## shared.loss.ssim_l1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lambda_l1` | "number" | no | 1.0 | {"minimum": 0} | Coefficient of L1 added to negative global-patch SSIM. |
| `ssim_mode` | "string" | no | "global_patch" | {"enum": ["global_patch"]} | Per-sample SSIM over all channels and spatial elements. |
| `c1` | "number" | no | 0.0001 | {"exclusiveMinimum": 0} | Constant in the luminance factor. |
| `c2` | "number" | no | 0.0009 | {"exclusiveMinimum": 0} | Constant in the covariance factor. |

## shared.loss.wrdl_ssim_huber

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `ssim_weight` | "number" | no | 1.0 | {"minimum": 0} | Coefficient of 1-localSSIM; at least one loss weight must be positive. |
| `huber_weight` | "number" | no | 1.0 | {"minimum": 0} | Coefficient of Huber. |
| `huber_delta` | "number" | no | 1.0 | {"exclusiveMinimum": 0} | Huber quadratic-to-linear transition. |
| `window_size` | "integer" | no | 11 | {"minimum": 3, "not": {"multipleOf": 2}} | Odd Gaussian SSIM window; retained zero padding includes edge centers. |
| `window_sigma` | "number" | no | 1.5 | {"exclusiveMinimum": 0} | Gaussian window standard deviation. |
| `data_range` | "number" | no | 2.0 | {"exclusiveMinimum": 0} | Declared amplitude range for SSIM constants. |
| `c1_factor` | "number" | no | 0.01 | {"exclusiveMinimum": 0} | C1 equals (factor * data_range)**2. |
| `c2_factor` | "number" | no | 0.03 | {"exclusiveMinimum": 0} | C2 equals (factor * data_range)**2. |

## shared.loss.fourier_l1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fft_norm` | "string" | no | "backward" | {"enum": ["backward", "ortho", "forward"]} | FFT normalization; sum complex spectral differences within each sample, then batch mean. |

## shared.loss.cfunet_mse_fourier

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fft_norm` | "string" | no | "backward" | {"enum": ["backward", "ortho", "forward"]} | FFT normalization; sum complex spectral differences within each sample, then batch mean. |
| `alpha` | "number" | no | 1.0 | {"minimum": 0} | Fourier coefficient added to half the coarse/final squared-error sample sums. |

处理、划分、解释、评价及输出参数分别由 [processing](../../seismic/processing/README.md)、[split](../../seismic/data/split/README.md)、[inference](../../seismic/inference/README.md)、[evaluation](../../seismic/evaluation/README.md)、[outputs](../../seismic/outputs/README.md) 的 schema/参数表拥有。这里引用，不复制默认。runtime.resume 虽属于公共表，S2明确拒绝；不表示支持续训。
