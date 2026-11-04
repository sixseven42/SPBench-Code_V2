# 参数手册：有序处理与样本构造

本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。

参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。

组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。

## step

有序处理步骤的外壳；同名组件可出现多次，但id必须唯一，顺序和stages是实验的一部分。字段[trace,time]与有效性同步，状态绑定到step id。例子见[处理顺序](../data.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `id` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 步骤唯一名称，供状态、来源和逆处理关联。重名被拒绝；改变id可能改变处理身份，不是任意装饰性注释。 |
| `name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 处理组件注册名，例如normalize或trace_mask；选择组件才决定实际处理，id只是实例名。 |
| `params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 当前处理组件自己的参数字典；不同组件同名参数可能含义不同，请阅读对应小节。 |
| `resolved_stride` | `"array"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"items": {"minimum": 1, "type": "integer"}, "maxItems": 2, "minItems": 2} | 由patch参数推导后记录的实际步长；正常手写配置可省略。若提供须与size/stride或overlap计算一致，不用它绕过校验。 |
| `stages` | `"array"`；单位见中文说明 | 否（可能条件必填） / ["train", "validation", "test", "predict"] | {"items": {"enum": ["train", "validation", "test", "predict"]}, "minItems": 1, "uniqueItems": true} | 执行阶段列表。训练=train，验证=validation，测试=test，外部预测=predict；加噪/构造target/生成mask须排除predict，科学恢复所需步骤则应覆盖predict。 |

## processing.normalize

输入拥有统计状态的幅值变换；local在当前输入上拟合，global仅拟合训练成员并在推理复用。target共享尺度，mask不缩放。patch局部状态必须先逆处理后融合。 参数如何组合及最小步骤例子见[数据准备](../data.md)，真实配方见[六任务](../tasks.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

例子、公式与逐项讲解见[归一化参考](normalization.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `method` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["max_abs", "minmax", "mean_std", "pan2020_symmetric"]} | 归一化公式，与scope统计范围独立。max_abs除最大绝对值；mean_std减均值除标准差；minmax=(x-min)/max(max-min,epsilon)，拟合总体通常映到[0,1]，共享input尺度的标签或新数据可能超出该区间。 pan2020_symmetric=(x/max(max(abs(x)),epsilon)+1)/2，零幅值映到0.5。 |
| `scope` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["global", "gather", "trace", "patch"]} | 拟合统计的总体：global只使用训练成员并在推理冻结复用；gather/trace/patch使用当前输入局部统计。patch目前只支持max_abs，不能假设所有方法×范围都可组合。 |
| `epsilon` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1e-06 | {"exclusiveMinimum": 0} | 正的分母保护下限，与统计状态保存。它防止零尺度除法，但不是噪声强度；应与输入数值尺度相容，不宜任意放大。 |
| `state_source` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 用于拟合统计的输入字段，通常input；标签不能参与当前输入尺度拟合。target通过apply_to共享相同状态，而非另拟合一套。 |
| `observed_mask` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | 同形观测mask字段：bool或0/1，1表示已观测。只用观测位置拟合统计，须同时指定missing_fill；不会把缺道标签自动判为无效。 |
| `missing_fill` | `"number"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 未观测input在归一化域中的显式填充值，必须有限；仅与observed_mask成对使用。通常示例取0，但并非自动填默认，不会覆盖target或预测。 |
| `apply_to` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"type": "string"}, "minItems": 1, "uniqueItems": true} | 共享同一统计状态的字段列表，例如[input,target]。目标应共享输入尺度；观测mask不列入这里，外部预测允许缺监督字段。 |

## processing.patchify

把道集切成规则[trace,time]窗口并记录原位置；缺尺寸右侧补齐、结构有效性单列。输出batch通常float32[B,C,H,W]。本组件不分配训练集合，也不重采样。 参数如何组合及最小步骤例子见[数据准备](../data.md)，真实配方见[六任务](../tasks.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `size` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"minimum": 1, "type": "integer"}, "maxItems": 2, "minItems": 2} | patch尺寸，顺序为[道数,时间样点数]；短于尺寸的轴在右侧补齐并记录结构有效性。须满足模型最小尺寸，完整patch损失会拒绝数据层补齐。 |
| `stride` | `"array"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"items": {"minimum": 1, "type": "integer"}, "maxItems": 2, "minItems": 2} | patch在道轴/时间轴的步长，与size同单位。与overlap只能选一个；增大通常减少窗口和重叠，边界仍可能贴边形成重叠。 |
| `overlap` | `"number"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"exclusiveMaximum": 1, "minimum": 0} | 两轴共同使用的重叠比例，无量纲；实际步长为max(1,round(size×(1-overlap)))。比例更高产生更多patch；不要同时填写stride。 |

## processing.spherical_gain

按秒时间网格乘max(t,dt)^power，记录可逆状态；要求已知dt和t0或显式补充，输入/目标必须处理一致。不可用于阶跃标签或mask。 参数如何组合及最小步骤例子见[数据准备](../data.md)，真实配方见[六任务](../tasks.md)。 可替换到基础实验的[最小片段](../components.md#不同组件的最小替换片段)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_anet.yaml](../../configs/interpolation/segc3_anet.yaml)；[configs/interpolation/segc3_wrdl.yaml](../../configs/interpolation/segc3_wrdl.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `apply_to` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"type": "string"}, "minItems": 1, "uniqueItems": true} | 施加时间增益的对齐波形字段；输入/目标需要一致域时一起列出。阶跃标签和观测mask不属于幅值信号，不应乘增益。 |
| `power` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {} | 时间增益的幂指数，无量纲；公式max(t,dt)^power。与秒单位时间网格共同决定幅值，改变它会改变实验，不能仅作为显示调节。 |
| `t0_seconds` | `"number"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 来源缺少时间起点时的显式补充值，单位秒。已有t0优先；使用增益前需有可信dt/t0，不用样点编号代替时间。 |

## processing.clip_symmetric

按固定阈值或当前输入绝对值百分位对称截断；不可逆，不声称恢复被截断的波形。仅支持现有局部统计，不默认全局分位数。 参数如何组合及最小步骤例子见[数据准备](../data.md)，真实配方见[六任务](../tasks.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_atten_unet.yaml](../../configs/first_break/halfmile_atten_unet.yaml)；[configs/validation/c4a_halfmile_atten_unet.yaml](../../configs/validation/c4a_halfmile_atten_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `state_source` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 估计局部绝对值百分位的输入字段，不能用标签。当前按道集或真实patch计算，不支持任意全局百分位拟合。 |
| `apply_to` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"type": "string"}, "minItems": 1, "uniqueItems": true} | 与输入共同使用同一个阈值裁剪的字段列表。裁剪不可逆，可能影响监督；它与仅调节PNG色阶不同。 |
| `threshold` | `"number"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 0} | 固定绝对幅值上限，单位为步骤执行时的幅值域；与percentile二选一。超过正/负阈值的数值被截断，不能完全恢复。 |
| `percentile` | `"number"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"exclusiveMinimum": 0, "maximum": 100} | 当前输入绝对值百分位，单位百分数；按该步骤所在的道集或真实patch估计。与threshold互斥，缺失观测的百分位处理须遵守现有支持边界。 |

## processing.add_noise

从明确干净参考生成gaussian/poisson观测，原参考保留；固定身份或只刷新训练轮次。排除predict，普通共享synthetic test要求在原幅值整道集处生成。 参数如何组合及最小步骤例子见[数据准备](../data.md)，真实配方见[六任务](../tasks.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/random_noise/segc3_atten_unet.yaml](../../configs/random_noise/segc3_atten_unet.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `source` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 用于构造噪声实验的明确干净参考字段；不默认寻找clean名称。该步骤不能进入外部predict，真实输入不应再加一次噪声。 |
| `output` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 加噪后产生的观测字段名称，例如input；不覆盖参考。它应与model_input和后续归一化state_source匹配。 |
| `kind` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["gaussian", "poisson"]} | 选择gaussian或poisson已实现噪声公式。分布改变是科学实验条件；poisson沿保留实现计算，不等于随意调用原始泊松计数模拟。 |
| `snr_db` | `"number"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 当前处理视图上按方差定义的信噪比，单位dB；值越低通常噪声越强。不能与最终原幅值SNR评价的能量公式混为同一数值。 |
| `refresh` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"enum": ["fixed", "per_epoch"]} | 省略时保持固定噪声身份；fixed每次相同，per_epoch只刷新训练轮次，验证/测试固定。全局统计仍按确认的第0轮训练输入拟合后冻结。 |
| `seed` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 0} | 与真实来源身份共同派生随机序列的非负种子；不是worker编号。更改它会改变观测退化，跨模型比较时应固定同一测试退化。 |

## processing.target

单独复制参考或构造input-source残差作为监督。输出target同形，必须先有源字段；排除无标签predict。目标形成在哪个域决定逆处理的kind。 参数如何组合及最小步骤例子见[数据准备](../data.md)，真实配方见[六任务](../tasks.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_anet.yaml](../../configs/interpolation/segc3_anet.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `source` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 目标构造的参考字段；copy使用它自身，residual将它从input相减。须先导入或映射，不能自动生成不存在的真值。 |
| `output` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 产生的监督字段名称，通常target；构造与导入原字段分工明确。外部无标签预测不执行该步骤。 |
| `kind` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["copy", "residual"]} | copy复制source；residual计算当前数值域的input-source。归一化前后构造的差值含义不同，须配套signal/direct_noise/residual逆处理。 |
| `input` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | residual构造所需观测input字段；copy时不要填无作用参数。形状需与source一致，不自动对齐或重采样。 |

## processing.trace_mask

在完整道集上生成随机/均匀/连续整道缺失，input缺失置0，observed=True表示观测。先于patchify，排除predict；外部预测需要真实mask，不能用零幅值猜。 参数如何组合及最小步骤例子见[数据准备](../data.md)，真实配方见[六任务](../tasks.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_anet.yaml](../../configs/interpolation/segc3_anet.yaml)；[configs/validation/c1_unet_plusplus_l1.yaml](../../configs/validation/c1_unet_plusplus_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `source` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 整道集完整参考字段，通常clean或reference；用于模拟缺道。真实外部缺道预测不要求此字段，而直接消费已存在input和mask。 |
| `output` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 缺道后生成的波形字段；缺失整道填0，保持原轴顺序和形状。它不是删除道后变窄的数组。 |
| `observed_mask` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 生成的同形bool观测字段名，True/1为观测、False/0为缺失。真实零幅值也可能是观测；不要用input==0反推mask。 |
| `mode` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["random", "uniform", "continuous"]} | 整道集缺道方式：random随机位置、uniform等间距保留、continuous连续缺失。必须在patchify前执行，且排除predict。 |
| `missing_ratio` | `"number"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"exclusiveMaximum": 1, "exclusiveMinimum": 0} | random/continuous的缺失比例；先四舍五入half-up成道数，再限制到[1,n-1]。与missing_traces二选一，不用于uniform。 |
| `missing_traces` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 1} | random/continuous的精确缺失道数，必须小于每个道集道数。若有短道集会报错，不自动丢弃或补为同样宽度。 |
| `uniform_stride` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 2} | uniform每隔k道保留一条，例如2保留隔道采样；不是每隔k道删除一条。仅uniform需要，不与比例/缺失数量一起填。 |
| `offset` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 0} | uniform第一条保留道的零基索引；省略为0，须小于stride和道集道数。改变offset会改变测试观测位置。 |
| `start` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 0} | continuous缺失段的零基起点；指定则固定，省略则按seed随机选。起点加缺失道数不能超过道集宽度。 |
| `seed` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 0} | 只对随机位置必填；固定uniform或显式连续start时禁止填写无作用seed。来源身份保证不依赖worker或遍历顺序。 |
| `refresh` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "fixed" | {"enum": ["fixed", "per_epoch"]} | fixed固定缺道身份；per_epoch仅刷新随机训练位置，验证/测试保持固定。固定位置不接受逐轮随机刷新。 |

## processing.first_break_label_validity

在切patch前依据完整初至阶跃标签排除整道全零的损失监督，只修改标签validity；有初至道的初至前全零patch仍训练。仅用于train/validation，保留已有局部无效位置，测试计数与无标签预测不变。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/processing/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_atten_unet.yaml](../../configs/first_break/halfmile_atten_unet.yaml)；[configs/first_break/halfmile_unet.yaml](../../configs/first_break/halfmile_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `field` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 已有或已映射的初至二值阶跃标签字段，如target。只更新其损失有效性；不能指向模型输入。完整道全零才排除，初至前全零patch仍参与；只能在train/validation且patchify之前使用。 |
