# 参数手册：推理解释、评价与输出

本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。

参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。

组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。

## outputs.hdf5

保存原尺寸波形或概率及覆盖/有效性、来源、采样信息；图像只是展示。波形通常float64重建，初至概率按解释配置选择精度；到时为逐道float64。例子见[结果读取](../results.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/outputs/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `comparison_layout` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"enum": ["standard", "residual"]} | 选择residual时显示输入、预测、clean参考及预测减参考残差；无标签仍显示两图。省略保持原standard图式，不影响数值输出。 |
| `training_monitor` | `"object"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"additionalProperties": false} | 可选训练监控块；省略不执行。普通监督和单变量DDPM支持，Pix2Pix及双变量面波DDPM不接受该块。子参数定义如下。 |
| `training_monitor.sample_interval` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {"minimum": 0} | 每完成多少轮输出一张随机验证patch四联图；0关闭。随机选择由独立seed控制。 |
| `training_monitor.curve_interval` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {"minimum": 0} | 每完成多少轮刷新loss及已有指标曲线，末轮也刷新；0关闭。loss在网络域，指标在原幅值域，分图展示。 |
| `training_monitor.metric_interval` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {"minimum": 0} | 每完成多少轮额外推理训练/验证道集，逆处理并拼接后评价；0关闭。使用当前epoch末模型，增加计算量，不影响best选择。 |
| `training_monitor.seed` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 42 | {"minimum": 0} | 独立监控种子，按seed+零基epoch选择样本并控制DDPM采样；结束恢复训练Torch随机状态，不推进训练随机流。 |
| `training_monitor.max_gathers` | `["integer", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"minimum": 1} | 每个split最多监控多少道集，按清单顺序取前N集；null覆盖全部。限制及实际source_key写入history，不能把小样本监控当全量评价。 |
| `max_figures` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 0} | 每次运行最多绘制的道集图数量；0关闭绘图，HDF5和指标仍保存。大量道集建议先看少量图。 |
| `percentile` | `"number"`；单位见中文说明 | 否（可能条件必填） / 99.0 | {"exclusiveMinimum": 0, "maximum": 100} | 用input绝对值的百分位确定共享色阶，单位百分数。提高会容纳更大振幅、降低对比；只影响图像，不能当数据裁剪。 |

## test

共享测试入口的准备模式，消费已有权重、原manifest或全外部来源。既不重新训练也不重新分配外部数据；synthetic只重放固定test退化。完整命令见[训练与推理](../running.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/inference/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `preparation` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["existing", "synthetic"]} | existing使用已有观测输入；synthetic按权重绑定test步骤先固定生成退化。两者都不训练、不重新划分外部来源；clean-only源需要synthetic。 |

## interpretation.waveform

恢复匹配字段的幅值状态并拼接，可选原input减恢复噪声；逐patch局部状态先逆后拼。结果为原幅值二维波形和coverage/validity。 输入/输出合同、公式、读取例子与失败处理见[结果读取](../results.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/inference/README.md)。

完整配置实例（按实际注册名自动定位）：[examples/tutorial/experiment.yaml](../../examples/tutorial/experiment.yaml)；[examples/tutorial/extension.yaml](../../examples/tutorial/extension.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `restore_field` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 选择要撤销的字段处理链，例如target；应与模型预测的网络域相符，不能只根据输出希望是clean就填clean。 |
| `kind` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["signal", "residual", "direct_noise"]} | residual只撤销线性斜率，signal/direct_noise还恢复仿射偏置；取决于目标是在何域构造，不由网络名字决定。 |
| `subtract_from_input` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / false | {} | 将恢复到原幅值的噪声从原始观测input中相减；直接预测clean时关闭。相减前必须已经正确逆处理。 |
| `restore_order` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "patch_then_merge" | {"enum": ["patch_then_merge", "merge_then_restore"]} | patch_then_merge先逐patch逆处理再融合；merge_then_restore只在所有patch共享逆状态时允许。局部patch尺度不同不能先平均再用一个尺度还原。 |

## interpretation.first_break

logits先sigmoid再融合概率，以显式阈值取第一个样点；无检出用NaN/valid=false，不伪装为0样点。dt/t0已知才有秒值。 输入/输出合同、公式、读取例子与失败处理见[结果读取](../results.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/inference/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_atten_unet.yaml](../../configs/first_break/halfmile_atten_unet.yaml)；[configs/validation/c4a_halfmile_atten_unet.yaml](../../configs/validation/c4a_halfmile_atten_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `accumulation_dtype` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "float32" | {"enum": ["float32", "float64"]} | 概率重叠累加使用的浮点精度；float32匹配保留初至核，float64可能有不同舍入。影响累加而不改变概率含义。 |
| `input_domain` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["logits", "probability"]} | 模型输出是logits还是probability；logits先sigmoid再进行重叠平均，probability不重复sigmoid。选错会改变阈值到时。 |
| `threshold` | `"number"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"maximum": 1, "minimum": 0} | 在完整重建概率上寻找第一个大于等于阈值的样点，阈值必须显式声明。未达到时标无检出，不把它写成0号样点。 |

## evaluation.waveform

在原幅值coverage∩label_valid位置计算mse/mae/snr；缺预测使该集不可用，道集等权并保留有限计数。 输入/输出合同、公式、读取例子与失败处理见[结果读取](../results.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/evaluation/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/random_noise/segc3_unet_clean_gather.yaml](../../configs/random_noise/segc3_unet_clean_gather.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `reference_field` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minLength": 1} | 原幅值评价所用的运行角色，例如clean；省略保留target。噪声监督输出clean时要有独立clean参考，不能对noise标签评clean。 |
| `metrics` | `"array"`；单位见中文说明 | 否（可能条件必填） / ["mse", "mae", "snr"] | {"items": {"enum": ["mse", "mae", "snr"]}, "uniqueItems": true} | 选择mse/mae/snr，均在原幅值有效位置计算并按道集等权汇总。非有限边界保留null与分类，并单列各指标有效道集数。 |

## evaluation.waveform_full

原幅值完整波形评价：反归一化、拼接后计算MSE/MAE/SNR/PSNR及clean定义的能量/频率分带指标；输入与预测共用分区，逐道集等权汇总。真实dt来自源元信息；缺标签不评分，缺完整域不定义masked FFT。参数、公式和例子见[评价模块](../../src/seismic/evaluation/README.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/evaluation/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/random_noise/segc3_unet_plusplus.yaml](../../configs/random_noise/segc3_unet_plusplus.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `reference_field` | `"string"`；单位见中文说明 | 否（可能条件必填） / "clean" | {"minLength": 1} | 独立原幅值参考字段，默认clean。须与输出物理意义相同；无匹配真值只预测、不造指标。 |
| `input_field` | `"string"`；单位见中文说明 | 否（可能条件必填） / "input" | {"minLength": 1} | 用于处理前评价的原幅值观测字段，默认input；与预测共用clean分区及PSNR峰值。缺字段时不产生input/delta结果。 |
| `metrics` | `"array"`；单位见中文说明 | 否（可能条件必填） / ["mse", "mae", "snr", "psnr"] | {"items": {"enum": ["mse", "mae", "snr", "psnr"]}, "minItems": 1, "uniqueItems": true} | 选择原幅值MSE、MAE、SNR、PSNR；PSNR峰值为当前道集有效clean的max_abs，非固定1。未再次按clean归一化。 |
| `energy_bins` | `"array"`；单位见中文说明 | 否（可能条件必填） / [[5, 20], [20, 40], [40, 70], [70, 100]] | {"items": {"items": {"maximum": 100, "minimum": 0, "type": "integer"}, "maxItems": 2, "minItems": 2, "type": "array"}} | clean非零点按平滑能量稳定排序后按排名分百分位区间；默认5–20、20–40、40–70、70–100，每区输出SNR和NE。空数组关闭，各区间需唯一且下限小于上限。 |
| `energy_smooth_sigma` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"minimum": 0} | clean平方的高斯平滑标准差，单位样点，随后开方用于排序；0不平滑。需SciPy。 |
| `frequency_bands` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 启用各clean道集确定的频带SNR、NE及参考能量占比；Hz从该集真实dt_seconds计算。缺采样信息报错，可明确关闭该项。 |
| `frequency_threshold` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.001 | {"exclusiveMinimum": 0, "maximum": 1} | 在clean沿时间FFT的道间平均功率谱上，以峰值乘此阈值确定有效频率上下限；不足两个频点时沿用原算法的全频率范围。 |
| `frequency_ratios` | `"array"`；单位见中文说明 | 否（可能条件必填） / [0.2, 0.3, 0.3, 0.2] | {"items": {"exclusiveMinimum": 0, "type": "number"}, "minItems": 1} | 有效频率范围按这些正比例连续切分，总和须为1；与frequency_names长度相同。不同道集可有不同Hz范围，逐集记录。 |
| `frequency_names` | `"array"`；单位见中文说明 | 否（可能条件必填） / ["low", "mid", "high", "very_high"] | {"items": {"pattern": "^[a-z][a-z0-9_]*$", "type": "string"}, "minItems": 1, "uniqueItems": true} | 每个频带的唯一名称，与宽度比例一一对应；用于fb_fre_指标列名。只允许小写字母开头及小写字母、数字、下划线。 |
| `epsilon` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1e-08 | {"exclusiveMinimum": 0} | 分带NE及频带SNR/能量占比分母稳定项，沿用旧公式；原幅值MSE/MAE和整体SNR/PSNR不加该项。非有限结果存null并标明nan/正负无穷。 |

## evaluation.first_break_picks

完整段二值阶跃真值评价，漏检使命中失败；条件MAE/RMSE/MBE只统计成功检出的有真值道。无到时和不完整标签单列。 输入/输出合同、公式、读取例子与失败处理见[结果读取](../results.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/evaluation/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_atten_unet.yaml](../../configs/first_break/halfmile_atten_unet.yaml)；[configs/validation/c4a_halfmile_atten_unet.yaml](../../configs/validation/c4a_halfmile_atten_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `metrics` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"enum": ["coverage", "hit_rate", "mae_conditional", "rmse_conditional", "mbe_conditional"]}, "minItems": 1, "uniqueItems": true} | 选择检出率、命中率和条件误差；误差仅统计成功检出的有真值道，漏检仍使命中失败。不能只看MAE而忽略coverage。 |
| `tolerances` | `"array"`；单位见中文说明 | 否（可能条件必填） / [] | {"items": {"minimum": 0, "type": "integer"}, "uniqueItems": true} | 命中允许的样点误差列表，包含边界；例如1表示绝对误差≤1个样点。选hit_rate时须非空，单位不是毫秒。 |

## evaluation.none

明确不计算指标，预测与输出仍可进行；不要将not_applicable当作模型分数0。 输入/输出合同、公式、读取例子与失败处理见[结果读取](../results.md)。 可替换到基础实验的[最小片段](../components.md#不同组件的最小替换片段)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/evaluation/README.md)。

本组件无可配置参数；组件块填写 `params: {}`。
