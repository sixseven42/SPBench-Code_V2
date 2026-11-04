# 参数手册：教学扩展组件（非生产默认注册）

本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。

参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。

组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。

## example.model.tutorial_affine

教学单输入标量仿射网络，float32[B,C,trace,time]输入/同形输出；两个可学习参数，不改变布局。不自动生产注册，每进程显式register；完整配置生成及严格重载见[扩展示例](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../examples/tutorial/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `initial_gain` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {} | 可学习标量增益的初始值；示例模型输出gain×x+bias，训练会更新它，单位随输入输出幅值定义。 |
| `initial_bias` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0 | {} | 可学习标量偏置的初始值，单位与模型域幅值一致；不是逆归一化状态，随模型权重严格保存/加载。 |

## example.loss.tutorial_scaled_mse

教学损失，复用MSE的结构∩标签有效总体，objective和日志同步乘系数。不新增科学公式，字段依赖target；例子见[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../examples/tutorial/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `coefficient` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"exclusiveMinimum": 0} | 正的无量纲系数，同时乘反向传播objective和整轮LossTerm权重，避免优化目标和日志不一致。 |

## example.processing.tutorial_scale

教学可逆定倍数缩放，保持形状/dtype，补齐保持0，局部状态按步骤id保存；示例使用patch_then_merge。无训练拟合统计；例子见[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../examples/tutorial/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `factor` | `"number"`；单位见中文说明 | 否（可能条件必填） / 2.0 | {"exclusiveMinimum": 0} | 固定正幅值倍数；作用于结构有效位置，状态按步骤id保存，逆处理除同一倍数。示例不拟合数据统计。 |
| `apply_to` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"enum": ["input", "target"]}, "minItems": 1, "uniqueItems": true} | 需要同步缩放的波形角色，限定input/target；训练/test缺字段报错，predict允许缺target，不对mask/标签离散值缩放。 |

## example.evaluation.tutorial_mse

教学评价适配器，复用waveform原幅值MSE和无标签/有效性规则，不重新定义评价总体；例子见[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../examples/tutorial/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `reference_field` | `"string"`；单位见中文说明 | 否（可能条件必填） / "target" | {"minLength": 1} | 已存在的原幅值参考角色，示例复用waveform的MSE评价与有效性规则；无参考时保留not_applicable，不构造假标签。 |
