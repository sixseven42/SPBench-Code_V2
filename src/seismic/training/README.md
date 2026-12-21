# 共享普通监督训练

components.py 拥有 loss/optimizer/scheduler/input/output 注册器与参数定义；losses.py 拥有损失数学与依赖声明；_contracts.py 拥有前向/损失记录及逐项聚合；supervised.py 拥有 forward/run_epoch；runner.py 拥有 train/RunResult/checkpoint/运行产物。不实现任务来源解码或任务私有模型。参考旧 utils/training/supervised.py 的前向、反传、梯度裁剪、优化与验证主体，适配新的 BatchRecord 和有效元素归约。

<!-- BEGIN GENERATED PARAMETERS -->
### Supervised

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

### L1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `reduction` | "any" | no | "mean" | {"enum": ["mean"]} | Mean absolute error over structural and label-valid elements; epoch aggregation uses the same population. No observed-mask filtering. |

### Hybrid MSE AFM

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lambda_afm` | "number" | no | 0.1 | {"minimum": 0} | AFM coefficient added to MSE; historical Enhanced recipe uses 0.001. |
| `eps` | "number" | no | 0.001 | {"exclusiveMinimum": 0} | Target spectral magnitude floor in the retained adaptive weights. |

### ANet SSIM L1 / ssim_l1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lambda_l1` | "number" | no | 1.0 | {"minimum": 0} | Coefficient of L1 added to negative global-patch SSIM. |
| `ssim_mode` | "string" | no | "global_patch" | {"enum": ["global_patch"]} | Per-sample SSIM over all channels and spatial elements. |
| `c1` | "number" | no | 0.0001 | {"exclusiveMinimum": 0} | Constant in the luminance factor. |
| `c2` | "number" | no | 0.0009 | {"exclusiveMinimum": 0} | Constant in the covariance factor. |

### WRDL SSIM Huber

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

### cfunet_mse_fourier

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fft_norm` | "string" | no | "backward" | {"enum": ["backward", "ortho", "forward"]} | FFT normalization; sum complex spectral differences within each sample, then batch mean. |
| `alpha` | "number" | no | 1.0 | {"minimum": 0} | Fourier coefficient added to half the coarse/final squared-error sample sums. |

### fourier_l1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fft_norm` | "string" | no | "backward" | {"enum": ["backward", "ortho", "forward"]} | FFT normalization; sum complex spectral differences within each sample, then batch mean. |

### Adam and AdamW

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `lr` | "number" | no | 0.001 | {"exclusiveMinimum": 0} | Learning rate. |
| `betas` | "array" | no | [0.9, 0.999] | {"maxItems": 2, "minItems": 2} | Adam momentum coefficients. |
| `eps` | "number" | no | 1e-08 | {"exclusiveMinimum": 0} | Denominator epsilon. |
| `weight_decay` | "number" | no | 0.0 | {"minimum": 0} | Weight decay coefficient (Adam: coupled; AdamW: decoupled). |
| `amsgrad` | "boolean" | no | false | {} | Enable AMSGrad variant. |

### StepLR

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `step_size` | "integer" | yes | — | {"minimum": 1} | Epoch interval. |
| `gamma` | "number" | no | 0.1 | {"exclusiveMinimum": 0} | Multiplicative learning rate factor. |

### CosineLR

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `t_max` | "integer" | yes | — | {"minimum": 1} | Explicit period in epochs. |
| `min_lr` | "number" | no | 0.0 | {"minimum": 0} | Minimum learning rate. |

### Field mapping

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fields` | "object" | yes | — | {"additionalProperties": {"type": "string"}, "minProperties": 1} | Forward argument to batch field mapping. |

### Channel concatenation

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fields` | "array" | yes | — | {"minItems": 1} | Fields concatenated along the channel dimension. |
| `argument` | "string" | no | "x" | {} | Forward keyword argument. |

### Key output

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `key` | "string" | yes | — | {} | Mapping output key selecting the primary prediction. |

### Structured output

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `primary` | "string" | yes | — | {"minLength": 1} | Mapping key containing the primary prediction. |
| `auxiliary` | "object" | no | {} | {"additionalProperties": {"minLength": 1, "type": "string"}} | Auxiliary role to raw mapping key; only explicitly selected outputs are exposed. |

### Observed L1

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `eps` | "number" | no | 1e-06 | {"exclusiveMinimum": 0} | Positive lower bound for the observed-count denominator. |

### BCE Dice

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `bce_weight` | "number" | no | 0.5 | {"minimum": 0} | BCE valid-element mean coefficient; zero disables this term. |
| `dice_weight` | "number" | no | 0.5 | {"minimum": 0} | Mean per-valid-sample Dice loss coefficient; at least one BCE/Dice coefficient must be positive. |
| `smooth` | "number" | no | 1.0 | {"exclusiveMinimum": 0} | Positive smoothing in each sample Dice numerator and denominator. |
| `pos_weight` | ["number", "null"] | no | null | {"exclusiveMinimum": 0} | Optional positive-class BCE weight; denominator remains the valid-element count. |

### HUNet deep supervision

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `bce_weight` | "number" | no | 0.5 | {"minimum": 0} | BCE valid-element mean coefficient; zero disables this term. |
| `dice_weight` | "number" | no | 0.5 | {"minimum": 0} | Mean per-valid-sample Dice loss coefficient; at least one BCE/Dice coefficient must be positive. |
| `smooth` | "number" | no | 1.0 | {"exclusiveMinimum": 0} | Positive smoothing in each sample Dice numerator and denominator. |
| `pos_weight` | ["number", "null"] | no | null | {"exclusiveMinimum": 0} | Optional positive-class BCE weight; denominator remains the valid-element count. |
| `side_weight` | "number" | yes | — | {"minimum": 0} | Coefficient for every side BCE/Dice loss; zero removes the side dependency. |
<!-- END GENERATED PARAMETERS -->

## 生命周期与接口

`train(config, *, runtime=None)`（config 必填 YAML/dict/ResolvedConfig；runtime 默认 None）复用 config resolver，创建新 output_dir，按已有来源划分，拟合训练状态，构造共享 Dataset 和模型。target 显式角色必须存在或由有序 target 步骤构造；训练集和验证集中映射后的已存 target，其 FieldSpec.meaning 都必须匹配 task.target_meaning。不匹配在首轮训练及保存权重前报错，指出集合和道集身份，避免用错误含义的验证标签选择最佳模型。测试集标签不参与训练或选模，其校验由独立测试入口负责。

`run_epoch(model, loader, config, device, *, optimizer=None, limit=None)` 前四参数必填；optimizer=None 为验证，limit=None 不限制 batch。返回 loss、terms、aggregation、valid_elements、skipped_batches、updates 和 network 域。每个损失通过population明确前向前资格，现有监督损失在无有效目标时跳过，避免BatchNorm统计更新；整轮无有效目标明确报错。valid_elements保留为资格位置数诊断，不作为所有子项的统一分母，真实分母在terms中。

`masked_mse(prediction,target,structural,label_validity)` 四项同形 Tensor 必填，两个 mask 必须 bool，返回 (loss或None, 全局有效数, detached损失和)。观测 mask 不替代结构或标签有效性；DDP 归约已通过两进程 CPU Gloo/DDP 梯度和全局有效分母对照（包括一个 rank 无有效元素），但 runner 尚不提供分布式生命周期。普通 runner 遇到已初始化多进程组会拒绝。

`RunResult(run_id,output_dir,status,artifacts,execution=None)` 前四字段必填；记录路径，不返回全量权重到 UI。产物：resolved_config.yaml、split_manifest.json、history.json、epoch_NNNN.pt、best.pt、artifacts.json。失败 receipt 标 failed，临时写入清理；output_dir 已有则拒绝，不覆盖另一个运行。

新运行的 artifacts.json 顶层 execution 记录 Python、NumPy、Torch、设备、线程与 NumPy 指令集禁用项。CUDA 运行另记 GPU、CUDA、cuDNN、矩阵乘法及卷积的 TF32 开关、cuDNN 确定性及自动选核设置。训练的 validation_epochs 按实际历史列出验证过的轮次（从 1 开始，含续训继承部分）。普通训练的 parent 为 null 或父 checkpoint 的 sha256 和已完成轮数。input_fields 为流水线的输入字段，拼接顺序和重复使用以 resolved_config.yaml 的 model_input 为准。旧回执可以缺少 execution。这些记录不改变配置身份、计算策略、历史格式和权重内容。

## 三种网络输入配置

以下为现有接口的配置片段，完整插值实验见`tests/fixtures/configs/interpolation/synthetic_gather.yaml`；它默认使用第一种。每个字段的标准batch形状为`[B,1,trace,time]`，float32；输入字段必须在训练和外部预测时均可获得。

```yaml
# Single waveform: model(x=input)
model_input:
  name: field_mapping
  params:
    fields: {x: input}
```

```yaml
# Two channels in this exact order: waveform, observed mask
model_input:
  name: channel_concat
  params:
    fields: [input, observed]
    argument: x
```

第二种需要模型接收2通道，例如插值示例的U-Net将`model.params.in_channels`设为2，其余配置不变；输出仍为1通道。mask保持1已观测、0缺失，不因拼接改变公共字段；需要反向含义由具体模型内部转换。

```yaml
# Separate fields for a registered model with forward(wave, *, observed)
model_input:
  name: field_mapping
  params:
    fields: {wave: input, observed: observed}
```

第三种仅将字段按关键字传入，参数名需与模型forward一致；不是位置参数列表，也不会生成缺少的坐标或任意token布局。当前内置U-Net/DnCNN不是该双参数网络。自定义网络按[模型接入说明](../models/README.md)注册；每个独立Python进程须先导入其注册代码再调用train/predict，当前未提供自动插件发现或从checkpoint反序列化模型代码。测试中的MaskModel仅用于接口验收，不是公开业务模型。

模型输入配置保存在checkpoint，独立推理读取该配置；本地字段统计/冻结状态按原合同执行，mask不作为标签有效性。E07测试通过真实优化及新进程无标签预测验证独立输入，不修改训练器或归一化；命令`.venv/bin/python -m pytest -q tests/training/test_model_input_contract.py tests/workflow/test_workflow.py tests/processing/test_trace_mask.py tests/test_docs.py`。参数和注册名仍由上方schema表拥有，无新增mask取反参数。

## 权重、状态与恢复

新 checkpoint format=seismic-next-checkpoint/version=1，精确容器键校验，torch.load(weights_only=True)，state_dict strict=True。保存完整配置/config_id、模型/optimizer/scheduler、epoch、CPU/Python/CUDA随机状态、best_loss/best_epoch、history、split_identity、pipeline_states。global 状态含训练成员/修订/有效出现次数/prefix；局部状态由新输入重算。每次保存对应完整 epoch 边界；max_*_batches 是已声明有界协议，不能叫全数据 epoch。

resume 放 runtime，输出必须是新目录；除总 epochs 增加和机器路径/别名外，科学配置及实际划分身份须相同。按 epoch 种子重建 shuffle，恢复 optimizer/scheduler/RNG。保留历史 epoch_NNNN.pt：若续训未改善，复制记录的最佳 epoch 权重，不拿当下目录中可能来自未来的 best.pt。新库未承诺任意 batch 恢复或 CUDA 逐位一致，当前 CPU DnCNN 连续两轮与 1+resume 精确相同。

最小：`seismic-train examples/tutorial/experiment.yaml --runtime runtime.yaml`；runtime 示例见 [配置文档](../config/README.md)。真实组合可以换 DnCNN、改 global/patch 范围、增加 mask 通道，仍走此循环。测试中的两通道+噪声监督完成真实训练/推理；不只通过配置校验。

## 扩展与失败

新增loss按下文LossDefinition声明依赖、资格和具名子项，再注册唯一schema；非逐元素损失必须定义自己的有效范围，不能套MSE宣称正确。直接调用masked_mse的原数值接口仍保留。新增 optimizer/scheduler 定义 schema 后注册 PyTorch 构造器/明确参数映射，保存其状态并测试 resume。新增 input adapter 接 model,batch_fields,params，声明预测依赖；output adapter明确选择Tensor、key或structured，不猜主输出或辅助结果含义。新增参数更新消费/状态/文档表和有效/失败测试。

普通模型无需新 trainer；当前构造器只接受 supervised 名称，其他策略尚未实现，错误说明实现边界。当前没有旧 checkpoint 翻译，历史兼容另验收。CUDA 需要实际驱动和 CUDA torch；早期基线为CPU，C2b另有实际GPU短训练/完整测试证据，见本文件末尾及报告。

验证：`.venv/bin/python -m pytest -q tests/training/test_loading_models.py tests/workflow/test_workflow.py tests/test_docs.py`；覆盖真实更新、严格重载、全无效/NaN掩码、阶段独立、续训和非公开组合。

两进程 loss 检查：`SEISMIC_DDP_SMOKE=1 .venv/bin/python -m pytest -q tests/training/test_ddp_loss.py`；验证只覆盖共享 loss 的分布式数学，不覆盖训练 runner。


E03合成数据：标准runner复用add_noise/target组件，在存在per_epoch训练步骤时每轮创建DataLoader前设置train_data.set_epoch(epoch)，清理上一轮处理缓存；validation固定且不跟随epoch。恢复沿用checkpoint已有的绝对epoch+1，所以无需改变checkpoint容器或保存整份噪声；fixed及旧配置仍沿用原随机身份/缓存。示例默认fixed；可选per_epoch后接global时，训练开始前对全部声明训练成员用第0轮加噪input拟合一次，并保存population.fit_epoch=0。后续训练/验证/预测与resume复用冻结状态，max_train_batches不缩小拟合总体。

最小完整配置与命令见tests/fixtures/configs/random_noise/synthetic_gather.yaml及该目录README。新轮次依赖组件通过Transform.uses_epoch(stage)声明，由相同runner驱动，不复制trainer；须消费ProcessingView.epoch并补跨worker和resume验收。`.venv/bin/python -m pytest -q tests/processing/test_synthetic_noise.py tests/workflow/test_workflow.py`覆盖高斯/泊松、fixed/per_epoch的真实CPU DnCNN更新、连续2轮与1+resume精确对照，以及训练源移走后的input-only预测。验证数据固定不表示验证loss固定，网络仍会更新。


E04沿用普通supervised：可选data.selection先筛选，再规划patch/分集合；selection.json和split_manifest中的报告保存纳入/排除身份，counts/ratios以筛选后单位为准。输入构造由trace_mask、target、normalize组件执行，runner不实现缺失算法。fixed/per_epoch复用已有set_epoch生命周期，global在第0轮训练观测输入拟合后冻结。标签在缺失处仍有效，masked_mse使用全部结构∩标签有效位置，不把observed当监督mask。示例tests/fixtures/configs/interpolation/synthetic_gather.yaml；返回artifacts可含selection路径。新增数据资格参数由selection schema/解析及train/predict两端消费，需清单/续训/无源预测测试，不能只改训练入口。验证test_selection.py/test_trace_mask.py覆盖两通道U-Net真实更新、三种生成器和严格续训。


## 共享前向与损失合同（2026-11-02）

`forward(model,batch,config,device)`四参数必填，返回`(ForwardResult, device_fields)`。输入adapter按配置选择字段，输出adapter得到Tensor时自动包装；`tensor_output`和`key_output`直接调用仍返回Tensor。`structured_output(value, *, primary, auxiliary)`接收原始dict，primary为原始主输出键，auxiliary为“辅助角色→原始键”映射；公开配置的默认值由上方schema展开。只选择明确字段，不detach、不复制跨batch缓存。原tensor/key配置的科学身份及checkpoint容器不变；直接调用forward的扩展须改读result.primary。

记录均定义在所属模块的`_contracts.py`，没有额外公共子包；以下为扩展接口，字段名与dataclass由test_docs核对：

| 记录 | 字段、类型及默认 | 合同 |
| --- | --- | --- |
| ForwardResult | `primary`: Tensor必填；`auxiliary`: dict可选，默认新空字典 | 主输出及具名辅助Tensor/非空Tensor序列；当前forward的计算图保持，辅助shape由损失检查 |
| LossContext | `prediction`: Tensor；`auxiliary`: dict；`fields`: dict；`structural`: bool Tensor；`label_validity`: dict，均必填 | 只包含loss声明字段/辅助项及相应有效性，设备与模型一致；不向loss传整个模型 |
| LossTerm | `numerator`: float；`denominator`: float；`population`: str，必填；`weight`: float=1；`minimum`: float=0 | 记录detached统计；分母、权重、下限非负且所有数值有限；population非空；下限只用于非空总体除法 |
| LossResult | `objective`: 标量Tensor或None；`terms`: dict[str,LossTerm]，均必填 | objective用于backward；None表示无目标；terms用于epoch汇总，不保存计算图 |

`LossDefinition(compute, *, fields, population, auxiliary=lambda params:(), validate=lambda params:None)`：前三项必填。compute(context, **params)返回LossResult；fields为必需batch字段序列；population(fields,structural,label_validity,params)返回bool资格Tensor，用于forward前跳过空目标；auxiliary(params)返回必需辅助角色序列，零权重项应省略；validate(params)检查参数间约束。eligible/context由公共循环调用：先检查batch依赖，再选取当前forward所需辅助结果及字段，最后compute。不满足形状、mask、有效值约束时必须报出原因和修复建议。自定义非监督约束可声明不依赖target的population；当前生产loss均为监督目标，独立约束路径仅有合同测试，未新增无标签训练业务配方。

训练器只依赖该合同，不按任务或模型名分支。output adapter可提供`auxiliary_names(params)`能力声明，在配置解析时检测缺辅助输出；未提供时延后至当前forward检查。来源字段是否真实存在在batch消费前校验，resolver不读取训练数据，也不猜未运行的处理器输出。独立推理不执行loss、不要求训练标签；字段依赖的检查不会成为无标签预测的门槛。

### 已注册损失及归约

| 注册名 | 依赖与数学 | 空总体/兼容行为 |
| --- | --- | --- |
| mse | target；structural∩label_validity上的平方和/有效元素数 | 原masked_mse内核和DDP数学不变；空batch在forward前跳过 |
| l1 | target；structural∩label_validity上的绝对误差和/有效元素数 | 空batch在forward前跳过；全有效时与旧mean一致；首批单进程，不按observed筛选 |
| normalized_observed_l1 | target、observed；structural∩label_validity∩observed上的绝对误差和/max(元素数,eps) | observed同形0/1，1为观测；无观测目标跳过。缺mask明确失败，不复刻旧缺mask退化L1或任意reshape |
| bce_dice | target；bce_weight×有效元素BCE均值 + dice_weight×每个有效样本Dice loss均值 | target有效值在[0,1]，原始logits不先sigmoid；无效样本不进入Dice分母 |
| first_break_hunet | target及side_weight>0时的auxiliary.sides；主输出BCE/Dice + side_weight×各侧BCE/Dice之和 | side_weight必填；侧输出必须同主预测shape/dtype/device，非空列表/tuple；0不要求sides |

BCE/Dice的有效范围仍是structural∩label_validity；BCE的pos_weight不改变有效元素分母。Dice逐样本为`1-(2*sum(sigmoid(logits)*target)+smooth)/(sum(sigmoid(logits))+sum(target)+smooth)`，只对该样本有效位置计算。无效值在sigmoid/乘法/作差前隔离；不以负标签自动判断有效性。历史负数ignore约定只能显式转成label_validity再对照。HUNet损失可用不表示HUNet网络已迁移；初至概率/到时首批合同见[inference](../inference/README.md)。

`LossAccumulator.add(result)`要求有效scalar及固定具名子项、总体、系数；`.summary()`返回每项分子/分母/均值及加权总值，聚合标识为`weighted_sum_of_population_means_v1`。BCE按元素、Dice按有效样本分别累计；空项不伪造观测，整轮无正权重有效目标报错。不能把各batch总loss简单按batch数或像素数平均。新复合目标的epoch语义与旧train按batch均值/validation按样本加权可能不同，不能宣称历史训练轨迹或best选择相同。MSE原有汇总、best按验证loss最小及严格续训保持。

history每完整epoch更新，checkpoint.history同步保存；新增terms/aggregation及epoch.learning_rates（optimizer参数组本轮使用的lr，scheduler.step之前）。旧checkpoint/history缺这些附加日志仍可读取/续训，不补造旧日志；容器仍version=1，权重strict=True。现有valid_elements为资格诊断，辅助约束和Dice等各项人口用terms.population说明。训练loss为network域，原道集物理域评价由evaluation拥有。

### 最小与真实组合

最小mask损失替换（其他字段沿用完整插值示例）：

```yaml
loss:
  name: normalized_observed_l1
  params: {eps: 0.000001}
```

完整可运行模板为`examples/tutorial/observed_l1.yaml`：整道集缺失构造→观测input统计归一化→patch→U-Net→观测L1→独立波形预测。使用`seismic-train examples/tutorial/observed_l1.yaml --runtime runtime.yaml`；数据和runtime约定见该目录README。它只证明观测范围目标可组合，不代表BTN原方法复现，也不将完整标签的缺失位置继续计入该损失。

深监督接入片段（需先注册实际提供这些输出的模型）：

```yaml
model_output:
  name: structured
  params:
    primary: logits
    auxiliary: {sides: side_logits}
loss:
  name: first_break_hunet
  params: {side_weight: 0.2, bce_weight: 0.5, dice_weight: 0.5, smooth: 1.0, pos_weight: null}
```

模型forward返回`{'logits': main_tensor, 'side_logits': [side_tensor, ...]}`，标准波形/阶跃标签布局为float32 `[B,1,trace,time]`。阶跃标签不能应用幅值归一化；仅输入需要归一化。训练后概率/到时结果使用first_break解释组件，不能把logits按波形幅值恢复。当前生产U-Net/DnCNN没有侧输出；上例是扩展片段，真正执行的轻量分支接入及完整配置见test_training_contract.py。

### 扩展、来源与验证

新增loss：明确数学与总体→写compute及依赖/population→用LossDefinition注册loss name/params→覆盖数值/梯度、空总体、NaN和尾batch→更新唯一schema及上方自动表、最小完整配方→真训练/严格重载/适用独立预测。已有loss callable的四Tensor签名迁入compute(context,**params)；公共masked_mse数值函数不用改。新增参数必须由compute/validate/依赖消费，不能只注册不执行。

新增output adapter：明确原始结构和主预测含义，返回ForwardResult并声明auxiliary_names；保持Tensor梯度和参数键；同时测试loss依赖与独立推理primary。需要对旧CFunet/SPNet模型暴露中间值时，只改结果交接，不在训练器读取跨batch私有缓存。不为这些模型复制trainer。优化器/scheduler仍按前文注册和续训测试扩展。

来源：旧utils/model_outputs.py的主预测/损失输入分离；utils/losses.py的NormalizedObservedL1Loss、_bce_dice_loss、FirstBreakHUNetLoss，参考提交2a8525b。数学保留，显式有效性替代隐式负值约定；旧源只在可选characterization测试中加载，运行不依赖旧库。窗口/频谱损失的补齐域、权重含义等在具体组件迁移时定义，不由本合同猜测。

验证：`SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_training_contract.py tests/training/test_loading_models.py tests/workflow/test_workflow.py tests/training/test_model_input_contract.py tests/test_docs.py`；旧公式标量/梯度float32使用rtol=2e-6/atol=2e-7（sum/count与mean重排），离散身份、连续/续训权重与同条件进程预测精确比较。新测试覆盖观察依赖、不同子项总体、主/侧梯度与更新、空监督前向跳过、非波形辅助shape和显式独立约束、缺依赖/形状失败、学习率与history、移走训练源且禁止调用loss的新进程预测。初至训练和独立后处理分别验收，B首批证据见inference所属README；完整DDP runner/GPU仍未验收。

## C1基础L1

`loss: {name: l1, params: {reduction: mean}}`注册基础绝对误差，由losses.py的L1/LossDefinition和l1_objective拥有，参数唯一来源为components.L1_SCHEMA及上方生成表。唯一可选参数reduction默认mean，首批仅支持mean；sum/none尚不支持，schema明确拒绝，不静默换归约。L1只依赖target，无辅助分支或观测mask依赖。

prediction/target为同shape/dtype/device的浮点`[B,1,H,W]`，结构和target.label_validity为同shape bool；有效总体为两者交集。先选有效位置再作差，避免无效NaN污染梯度；目标为有效绝对误差和/有效元素数。所有标签无效时前向前跳过，单独调用空总体返回LossResult(None,{})；有效值非有限、形状不符或误差和溢出明确失败。插值缺失处若标签有效仍参与监督，不能把observed=0当作无效标签。

日志子项为l1，population=valid_elements，epoch累计误差分子和元素数再相除，避免各batch均值等权。全有效输入时标量与梯度精确匹配旧utils.losses.L1Loss(reduction="mean")；补齐/无效标签遵循新库既有合同，不声称旧未掩码训练轨迹等价。此实现通过单进程共享训练器验收，不由既有MSE的两进程数学测试推断L1分布式正确性。

最小替换只需上述loss块，可搭配已有U-Net/DnCNN或C1新模型；完整四道集例子见tests/fixtures/configs/random_noise/smoke_res_unet_l1.yaml等，真实数据例子见[验证配置](../../../configs/validation/README.md)。标准train/test/predict命令、严格权重、epoch续训、逆处理和评价均不改变。L1在network域用于训练，最终clean评价仍由evaluation独立完成。

扩展其他归约或加权L1时先明确objective与epoch总体，新增schema和正确的LossTerm，不把sum套进均值日志。新字段/辅助依赖按共享LossDefinition声明。验证：`SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/training/test_c1_components.py tests/workflow/test_c1_workflow.py tests/test_docs.py`，覆盖旧公式/零差梯度、NaN/补齐/空总体、变batch总体聚合、三个网络实际更新与严格续训。

## C2b：Hybrid MSE + AFM

`hybrid_mse_afm` 由 losses.py 的 HYBRID_MSE_AFM/LossDefinition 和 hybrid_mse_afm_objective 拥有，参数由 components.AFM_SCHEMA 及上方生成表定义。lambda_afm默认0.1、非负；eps默认0.001、正数。历史Enhanced配方显式lambda_afm=0.001；网络与损失可独立组合，不依赖模型名。

只依赖target；prediction/target为同shape/dtype/device的有限BCHW浮点波形，结构与标签有效性为同shape bool，**整个batch的所有patch必须完整有效**。补齐、缺标签、NaN、空张量在前向资格检查或直接调用时明确失败，提示选择完整patch或有定义的masked损失；observed不是标签有效性。输入缺道但标签和结构完整时可以使用此损失。独立预测不执行损失，不要求target。

计算保留旧utils/losses.py（2a8525b）的HybridMSEAFMLoss：MSE(pred,target)，两空间轴rfft2后比较幅值，diff=abs(abs(Fpred)−abs(Ftarget))，safe=clamp(abs(Ftarget),min=eps)，weight=(1/safe)×(1+diff/safe)，除以整个batch/通道/频率总体的weight.mean().detach()+1e-8，AFM=mean(weight×diff)，objective=MSE+lambda_afm×AFM。这里的标签是目标波形；面波配方用噪声标签，不是分类mask。FFT在patch上做，不先拼回整炮。

每批objective和梯度与旧公式精确对照。epoch日志按已确认总体：mse项累计mean×元素数再除总有效元素数；afm项population=complete_patch_batches，每批一个观测，再加lambda_afm。尾批与完整批对AFM等权，其批内权重仍相互影响；该汇总不等同把全数据一次FFT，也不承诺旧train按batch/validation按样本混合平均的best选择或训练轨迹。零系数不改变完整patch合同。本批单进程CPU/GPU通过，不声称AFM全局DDP数学已验。

最小替换 `loss: {name: hybrid_mse_afm, params: {lambda_afm: 0.001, eps: 0.001}}`；完整可用例子和train/test/predict命令见[面波配方](../../../configs/ground_roll/README.md)。真实有界Enhanced使用128×256完整patch，标签随input global尺度变换。扩展masked频谱或整炮目标须先定义频谱窗口、无效点含义与总体，再增加独立明确配置和验证，不能零填后宣称旧公式等价。

验证：`SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c2b_components.py tests/workflow/test_c2b_workflow.py`，覆盖零能量目标、奇偶尺寸、多通道、标量/梯度逐位、无效与NaN拒绝、尾batch日志、真实更新、连续/续训和无标签新进程预测。

## C2d：两种独立SSIM复合损失

用户确认首批完整标签边界后，新增 `anet_ssim_l1`（别名 `ssim_l1`）和 `wrdl_ssim_huber`。components.py拥有唯一schema/注册，losses.py拥有LossDefinition、完整性检查及epoch总体；_ssim_kernels.py仅保留旧公式。共8种独立loss、9个注册名，别名不是第二套数学或参数来源。

两种loss只依赖target与主预测，均为同形/同设备/dtype浮点 `[B,C,H,W]`；structural及target label_validity必须全true且目标有限。输入缺道不等于真值缺失：完整clean标签可监督缺道位置，observed mask不筛掉这些位置。遇到缺标签或数据层patch补齐明确失败，不发明masked SSIM；网络内部原有pad操作仍按原拓扑执行。独立无标签推理不调用loss。

| 注册名 | 每批目标 | 整轮分项总体 |
| --- | --- | --- |
| anet_ssim_l1 / ssim_l1 | −SSIM + lambda_l1×L1；每样本将通道和空间展开，方差unbiased=false，cov=E[xy]−E[x]E[y]。完美重建约为−1，不改成1−SSIM。 | negative_ssim按complete_patch_samples；L1按complete_elements。 |
| wrdl_ssim_huber | ssim_weight×(1−局部SSIM)+huber_weight×Huber；float32高斯窗再转预测dtype，逐通道卷积、零padding、分母+1e−8，保留边缘中心；标准分段Huber。 | SSIM按complete_window_centers（B×C×H×W），Huber按complete_elements。 |

尾batch按上述总体加权；保留每批旧数学和梯度，不承诺旧epoch日志归约、训练轨迹或best轮次一致。权重非负且WRDL至少一项正，窗口正奇数>=3、sigma/data_range/常数与delta正；损失没有持久可训练参数。零目标与多通道/奇偶尺寸均有旧新等价测试。

最小例子：`loss: {name: anet_ssim_l1, params: {}}`；真实WRDL配方 `loss: {name: wrdl_ssim_huber, params: {window_size: 11, data_range: 2.0}}`。完整训练/推理配置见[插值配方](../../../configs/interpolation/README.md)。新增不同SSIM总体或部分有效窗口算法须单独声明科学身份和依赖，再添加数学/梯度/归约测试，不能静默改变本批两个注册名。

验证：`SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c2d_components.py tests/workflow/test_c2d_workflow.py tests/test_docs.py`。来源为旧2a8525b的utils/losses.py中ANetSSIML1Loss、WRDLSSIMHuberLoss及Gaussian window函数；没有引入第三方loss包或额外训练器。


## C3a：CFunet与独立Fourier L1

losses.py新增cfunet_mse_fourier和fourier_l1，components.py拥有唯一schema/注册，参数表由本页生成。独立loss现为10种、11个注册名（ssim_l1为别名）。源数学为旧2a8525b的utils/losses.py中CFunetMSEFourierLoss和FourierL1Loss；复用完整有效性和LossDefinition，不读取model._intermediates或调用attach_model。

cfunet_mse_fourier要求主预测、辅助coarse、target三者同shape/dtype/device，为有限BCHW；结构与目标label_validity全有效。输入缺道允许，标签缺失/数据层补齐拒绝；不定义masked FFT。主/粗平方误差各自每样本求和再批均值，总项为(mse_coarse+mse_final)/2；Fourier项为二维FFT的复数差模长在每样本内求和再批均值，总损失再加alpha×fourier（alpha>=0，默认1）。相位差会贡献损失，不能替换为幅度谱之差。alpha=0仍需粗结果；保留旧计算路径和梯度。

fourier_l1仅依赖主预测和target，调用同一频谱函数，完整性边界相同。首批固定旧默认mean归约（样本内求和、批均值），不提供旧可选sum。fft_norm为backward/ortho/forward，默认backward，与网络上采样的同名参数分属不同组件、独立配置。损失无持久拟合状态。

三分项mse_coarse、mse_final、fourier整轮均按complete_patch_samples加权，系数0.5/0.5/alpha；不同大小patch的元素数量保留在样本求和内，不改为像素均值。尾批按实际样本数汇总。独立fourier_l1同理。缺辅助输出在训练前合同校验失败，非有限输入/标签/输出及聚合溢出明确失败。

```yaml
model_input: {name: field_mapping, params: {fields: {x: input, mask: observed}}}
model_output: {name: structured, params: {primary: final, auxiliary: {coarse: coarse}}}
loss: {name: cfunet_mse_fourier, params: {alpha: 1.0, fft_norm: backward}}
```

真实与最小配置见[插值](../../../configs/interpolation/README.md)。独立预测只消费主结果，不需要target/coarse监督；正常续训复用同一配置及优化器状态。添加新频域损失须声明频谱差形式、轴、归约总体、标签完整性与辅助依赖，再做旧公式/梯度/尾批测试；不要从网络私有状态读取张量。验证tests/training/test_c3a_cfunet.py与tests/workflow/test_c3a_workflow.py。

## C4b：真实HUNet深监督消费者

初至HUNet现已接入已有structured输出合同：primary=fused，auxiliary.sides=sides。return_sides=true返回字典，sides为depth+1个同形float BCHW Tensor；loss.first_break_hunet按主BCE Dice加side_weight×各side BCE Dice求和。side_weight必填，公开配方取原权重的0.2。分支记录primary/与side_i/下的bce、dice，整轮分别以有效元素/样本汇总；推理只使用主结果且不调用loss。

原负值忽略的历史loss由evaluation.first_break_legacy持有，与普通显式structural∩label_validity语义分开。新旧float32归约方式可能带来最后位差异，组件测试按数值精度核对loss/梯度，不把新训练轨迹说成旧训练复现。现有trainer与adapter接口未新增任务分支。验证：tests/training/test_c4b_components.py、tests/workflow/test_c4b_workflow.py。


## 可选定期保存及原幅值监控

checkpoints.py拥有checkpoint_due/best_companion/snapshot_best/best_matches；monitor.py拥有monitor_epoch、validate_monitor和原观测读取。runner.py只调用它们，不新增任务专用训练器。原配置省略新字段时保持配置身份与每轮保存行为。

`trainer.params.checkpoint_interval: 20`在第20、40…个完成轮及末轮写epoch文件（零基文件名如epoch_0019.pt）；best.pt在每次验证loss改善时立即原子替换。周期文件同时保留当时最佳权重的同名`epoch_0019.best.pt`伴随文件，同文件系统用硬链接避免重复字节，不能单独删除它。普通resume读取该伴随文件并校验配置/最佳轮次/最佳loss/划分身份；旧无周期字段的checkpoint仍按原epoch_best路径恢复。最佳模型选择仍用原训练验证loss，不由新原幅值监控改选。DDPM仍不支持resume。

`outputs.params.training_monitor`的完整参数表由[输出模块](../outputs/README.md)拥有。三个间隔可独立设0关闭；默认5轮，curve末轮刷新。metric_interval时用epoch末模型额外推理train/validation，逆处理并拼回各道集，调用配置的evaluator，保存history.monitoring.splits与per_gather；max_gathers=null全split，数值限制是明确的小样本监控。DDPM使用验证采样步数。网络域loss和原幅值指标分图，不拿训练patch loss代替原幅值MSE。

sample_interval时用seed+epoch的局部随机数从验证成员中选道集再选一个patch，保存原幅值输入/该patch预测/clean/残差图；独立Torch RNG上下文覆盖CPU及可见CUDA，恢复model模式。原观测由已有prepare_gather在幅值变换前读取，不通过逆归一化猜回含噪数据，支持fixed/per_epoch观测并沿dataset.epoch。要求观测构造在幅值处理/patchify之前，非原幅值输出拒绝监控；需独立原始参考字段，与既有合成test边界一致。不改变优化更新、loss或shuffle；每5轮全量监控会增加计算时间，正式配方显式启用。

最小：在原配方加入`checkpoint_interval: 20`及`training_monitor: {}`；完整例子[segc3_dncnn.yaml](../../../configs/random_noise/segc3_dncnn.yaml)。普通命令仍为seismic-train；监控是可选输出消费者，新增训练器需显式绑定或在schema排除不支持项，不能静默忽略。验证`python -m pytest -q tests/workflow/test_training_monitor.py tests/workflow/test_batch.py`，含gather/patch/global恢复、连续/续训、开关监控模型/RNG精确一致和DDPM绑定。

## 可选验证间隔

`trainer.params.validation_interval`为正整数；省略时每轮验证，不向旧解析配置注入默认字段，旧配置身份保持。显式N表示每完成N轮及最终轮验证。例如epochs=23、interval=10时在10/20/23轮验证。未验证轮history省略validation字段，不沿用旧值、不更新best；训练和scheduler仍每轮执行，图/指标监控/保存周期独立。普通周期保存早于首次验证时best_epoch=-1且没有.best.pt伴随文件，续训不要求这个不存在的文件；已有best后恢复仍校验对应伴随快照。正常完成的末轮保证执行验证。

验证命令：`.venv/bin/python -m pytest -q tests/workflow/test_validation_interval.py`，覆盖普通/三种特殊生命周期、10轮间隔和普通首次验证前续训的参数/RNG/历史一致性。


2026-11-04初至正式v4在patch前通过可选first_break_label_validity排除完整全零道；普通BCE/Dice和HUNet主/辅助均复用现有label_validity，无新增loss或trainer分支。初至前全零patch仍监督，整批无有效元素在forward前跳过、整轮无有效监督报错。规则及输入统计/阶段边界见[processing](../processing/README.md#初至完整道标签的损失有效性)。

### 快照写入

普通训练、Pix2Pix 和两类扩散训练共用 runner.save_epoch。每轮监控完成后将新增历史行编码一次，完整 JSON 仍逐轮原子替换，续训从权重内的历史开始。缓存只在本次训练中保留，无需附加文件。最优轮与定期快照重合时优先将已保存的 best.pt 硬链接为该轮文件，不支持硬链接时独立写入。下一次刷新 best.pt 使用原子替换，旧轮文件保留原字节。读取或复制权重即可，避免原地写入链接文件。验证命令为 `python -m pytest tests/workflow/test_validation_interval.py tests/workflow/test_training_monitor.py tests/training/test_training_contract.py`。
