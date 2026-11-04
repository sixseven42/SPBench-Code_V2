# 参数手册：实验结构与机器资源

本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。

参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。

组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。

## experiment

单次实验的顶层结构，按组件组合数据、网络、训练、恢复与评价；机器路径另放runtime。完整中文注释可运行例子见[配置讲解](../configuration.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/config/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `format` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"const": "seismic-next-experiment"} | 实验文件的固定格式标识，用来区分导入/批量/历史配置；按示例原样填写，不用实验名称替代。 |
| `schema_version` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"const": 1} | 实验schema版本号，当前允许值由本行const给出。表示配置合同版本，不是模型训练轮数。 |
| `experiment` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 实验的可读名称和训练随机种子块；名称用于辨认实验，seed控制初始化及训练打乱，处理随机过程另配。 |
| `experiment.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 便于人阅读的实验名，建议含任务、模型和关键条件；本字段不自动设置任务、网络或科学参数。 |
| `experiment.seed` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 0} | 控制模型初始化和逐轮训练样本打乱的非负整数。改它进行独立训练；划分seed和噪声/mask seed不会随之改变。 |
| `task` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 声明监督目标与最终输出的科学含义，独立于网络名。噪声监督可输出clean，但需配套逆处理与残差相减。 |
| `task.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 任务标签用于标识实验；合法组合由组件能力和字段检查决定。改标签不会自动建立mask或切换损失。 |
| `task.target_meaning` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 训练目标的物理含义，须与映射/构造的target一致；clean、noise、阶跃标签不能只更名替换。 |
| `task.output_meaning` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 最终恢复结果的物理含义。只有存在同含义参考才有对应指标；例如噪声监督相减后是clean，应选择独立clean参考。 |
| `data` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 绑定已有HDF5来源、角色映射、筛选与划分。机器路径放runtime，数据处理步骤放data_pipeline。 |
| `data.source_alias` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 在runtime.sources中查找的别名，例如prepared。这里填写别名，不是文件路径或摘要；运行时必须提供对应绑定。 |
| `data.roles` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": "键为用户命名；值结构见 schema/下级路径", "minProperties": 1} | 左侧为运行角色、右侧为HDF5字段名，例如target: noise。target只作监督；额外clean可作为独立评价参考，不自动生成。 |
| `data.split` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 统一划分配置，与任务名无关；patch单位需要先规划窗口，并检查跨集合窗口重叠。普通共享test入口目前要求完整道集成员。 |
| `data.split.unit` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "gather" | {"enum": ["gather", "field_group", "patch"]} | 集合分配的单位：gather按道集，field_group按同一来源的恒定道头组合，patch按已规划窗口。它决定隔离层级，不能将分段随机划分称为整炮隔离。 |
| `data.split.group_fields` | `"array"`；单位见中文说明 | 否（可能条件必填） / [] | {"items": {"type": "string"}, "uniqueItems": true} | 组成分配单位的已保存道头名称列表；仅field_group需要非空。每个道集内这些字段必须恒定，无法用第一道冒充整集标识。 |
| `data.split.assignment` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["sequential", "random", "explicit"]} | sequential按单位顺序分配；random先按显式seed打乱；explicit使用给定索引。更改算法会更改成员，需新实验身份。 |
| `data.split.ratios` | `"array"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"items": {"exclusiveMinimum": 0, "type": "number"}, "maxItems": 3, "minItems": 3} | 训练/验证/测试的三个正权重，按此顺序填写。按分配单位而非道数计算，用最大余数法取整；与counts二选一，不保证小数据的每集都非空。 |
| `data.split.counts` | `"array"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"items": {"minimum": 1, "type": "integer"}, "maxItems": 3, "minItems": 3} | 训练/验证/测试的三个精确单位数，总和必须等于全部选定单位数。例如[2,1,1]需要4个单位；不是每批样本数。 |
| `data.split.seed` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 0} | 仅random分配时使用的非负随机种子，控制PCG64成员打乱；顺序或显式分配时不要填写。它与训练初始化seed分开。 |
| `data.split.members` | `"object"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"additionalProperties": false} | explicit分配的三组零基单位索引；须完整覆盖且无重复，顺序由源/道集或字段组确定。索引不是SEG-Y里显示的炮号。 |
| `data.split.members.train` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"minimum": 0, "type": "integer"}, "minItems": 1, "uniqueItems": true} | 训练单位索引列表，零基且非空；只用此集合更新参数、拟合全局处理状态，不将测试成员放入此处。 |
| `data.split.members.validation` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"minimum": 0, "type": "integer"}, "minItems": 1, "uniqueItems": true} | 验证单位索引列表，零基且非空；用于监控与选择best权重，不参与梯度更新或全局统计拟合。 |
| `data.split.members.test` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"minimum": 0, "type": "integer"}, "minItems": 1, "uniqueItems": true} | 测试单位索引列表，零基且非空；训练结束后独立评价，用保存的manifest重放成员。 |
| `data.selection` | `"object"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"additionalProperties": false} | 可选的道集资格筛选，在划分前执行；独立预测复用权重绑定的规则。筛选不会修改原文件或把被排除道集编号重排。 |
| `data.selection.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `data.selection.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `data_pipeline` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"type": "object"}, "minItems": 1} | 按列表顺序执行的处理步骤；每步有id/name/params/stages。先后顺序决定数值与统计范围，不能只改注释声称等价。 |
| `model` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 网络的注册名及构造参数。改变宽度/深度等通常改变权重形状；已有checkpoint推理复用绑定模型，不任意替换配置。 |
| `model.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `model.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `model_input` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 把数据字段送入forward参数，或按顺序拼成通道。配置中的参数名必须对应模型forward；mask需要显式传递。 |
| `model_input.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `model_input.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `model_output` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 选择网络原始返回值中的主预测和辅助输出。主预测用于推理；辅助输出仅在loss显式声明依赖时用于训练。 |
| `model_output.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `model_output.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `loss` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 训练目标函数组件，消费预测、target及其有效性/辅助依赖。它的数值域通常为网络域，与原幅值测试指标不同。 |
| `loss.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `loss.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `optimizer` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 参数更新算法与超参数，例如adamw。只在训练执行；改变算法或参数属于新训练方案，续训需遵守状态绑定。 |
| `optimizer.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `optimizer.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `scheduler` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 逐epoch调整学习率的规则；none表示不调整。配置不按每个batch调度，续训会恢复已有调度状态。 |
| `scheduler.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `scheduler.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `trainer` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 共享监督训练生命周期，包括轮数、batch及调试上限；普通模型共用，不因任务另选私有trainer。 |
| `trainer.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `trainer.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `inference` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 独立推理的批量和结果解释/恢复设置。输入科学处理来自权重，不能在这里悄悄换归一化。 |
| `inference.batch_size` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 1} | 一次forward的patch数量，单位样本个数；增大通常提高显存占用。历史复现可能对数值批次敏感，不能保证任意batch结果逐位相同。 |
| `inference.restore_field` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minLength": 1} | 选择输出应撤销哪一个字段的已保存变换链，例如target。字段须有匹配状态，不能任意填input掩盖目标域不一致。 |
| `inference.kind` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"enum": ["signal", "residual", "direct_noise"]} | signal与direct_noise恢复缩放和偏置；residual只恢复斜率。对归一化后差值应用偏置会错误，须按目标实际构造方式选择。 |
| `inference.subtract_from_input` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 是否用原幅值input减去恢复后的噪声，得到clean。只在噪声语义匹配时开启；不应对已经是clean的预测再次相减。 |
| `inference.interpretation` | `"object"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"additionalProperties": false} | 显式解释组件，例如waveform或first_break；与旧式restore_field/kind等同层恢复字段互斥。新配置建议完整声明一种写法。 |
| `inference.interpretation.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `inference.interpretation.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `evaluation` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 测试结果的评价组件/指标列表，不是训练loss。无参考时不生成假指标，输出not_applicable。 |
| `evaluation.metrics` | `"array"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"items": {"enum": ["mse", "mae", "snr"]}, "uniqueItems": true} | 旧式波形写法的指标名称列表，计算域为逆处理后的原幅值。新配置可用evaluation.name/params等价表达，不能与两种形式混写。 |
| `evaluation.name` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 评价组件的注册名；仅已有波形简写可省略，初至需显式first_break_picks。none明确关闭评价。 |
| `evaluation.params` | `"object"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 所选评价组件参数；例如reference_field或tolerances，按对应组件小节填写，不接受任意旧指标名。 |
| `outputs` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | HDF5输出及展示图设置。图像参数只控制展示，不改变预测数组、训练loss或评价结果。 |
| `outputs.name` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"const": "hdf5"} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `outputs.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `outputs.params.comparison_layout` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"enum": ["standard", "residual"]} | 选择residual时显示输入、预测、clean参考及预测减参考残差；无标签仍显示两图。省略保持原standard图式，不影响数值输出。 |
| `outputs.params.training_monitor` | `"object"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"additionalProperties": false} | 可选训练监控块；省略不执行。普通监督和单变量DDPM支持，Pix2Pix及双变量面波DDPM不接受该块。子参数定义如下。 |
| `outputs.params.training_monitor.sample_interval` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {"minimum": 0} | 每完成多少轮输出一张随机验证patch四联图；0关闭。随机选择由独立seed控制。 |
| `outputs.params.training_monitor.curve_interval` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {"minimum": 0} | 每完成多少轮刷新loss及已有指标曲线，末轮也刷新；0关闭。loss在网络域，指标在原幅值域，分图展示。 |
| `outputs.params.training_monitor.metric_interval` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {"minimum": 0} | 每完成多少轮额外推理训练/验证道集，逆处理并拼接后评价；0关闭。使用当前epoch末模型，增加计算量，不影响best选择。 |
| `outputs.params.training_monitor.seed` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 42 | {"minimum": 0} | 独立监控种子，按seed+零基epoch选择样本并控制DDPM采样；结束恢复训练Torch随机状态，不推进训练随机流。 |
| `outputs.params.training_monitor.max_gathers` | `["integer", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"minimum": 1} | 每个split最多监控多少道集，按清单顺序取前N集；null覆盖全部。限制及实际source_key写入history，不能把小样本监控当全量评价。 |
| `outputs.params.max_figures` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 0} | 每次运行最多绘制的道集图数量；0关闭绘图，HDF5和指标仍保存。大量道集建议先看少量图。 |
| `outputs.params.percentile` | `"number"`；单位见中文说明 | 否（可能条件必填） / 99.0 | {"exclusiveMinimum": 0, "maximum": 100} | 用input绝对值的百分位确定共享色阶，单位百分数。提高会容纳更大振幅、降低对比；只影响图像，不能当数据裁剪。 |

## runtime

单次运行的机器路径与资源。不会更改科学处理；训练需要来源绑定，测试/预测来源通常由命令参数指定。例子见[配置讲解](../configuration.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/config/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `sources` | `"object"`；单位见中文说明 | 否（可能条件必填） / {} | {"additionalProperties": "键为用户命名；值结构见 schema/下级路径"} | 来源别名到一个或多个HDF5路径的映射；训练用data.source_alias选取，预测通常直接由命令传入来源。路径不参与科学配置。 |
| `output_dir` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 新的单次运行输出目录。已有目录会拒绝覆盖；每次训练、测试、预测、续训使用不同目录，便于追溯。 |
| `device` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "cpu" | {"enum": ["cpu", "cuda"]} | cpu或cuda执行设备。CUDA设备由进程可见GPU决定；使用CUDA_VISIBLE_DEVICES选择卡，不在device填写任意编号字符串。 |
| `num_workers` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 0 | {"minimum": 0} | 每个DataLoader的子进程数量；0在主进程加载，适合首次排错。增大会增加并行I/O及内存占用，不等于训练GPU数。 |
| `cache_bytes` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 67108864 | {"minimum": 0} | 每个worker的已准备道集缓存上限，单位字节；不是整个进程总内存上限。多个worker各自持有预算，内存不足可降低。 |
| `num_threads` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | PyTorch CPU线程数；避免与多个worker叠加过度并行。它是执行资源参数，不改变数据划分或训练轮数。 |
| `resume` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 要续训的epoch边界checkpoint路径；使用artifacts中的last_checkpoint，并将总epochs设为更大值。恢复优化器、随机和处理状态，输出到新目录。 |
