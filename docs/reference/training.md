# 参数手册：输入输出适配、损失与训练

本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。

参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。

组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。

## trainer.supervised

普通监督训练器；输入规则batch、ForwardResult及LossDefinition，输出权重/历史/划分。主预测通常float32[B,1,trace,time]，辅助输出按loss合同。训练更新参数，验证只选择best。例子见[训练与推理](../running.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_mod_atten_unet.yaml](../../configs/blending/t02_mod_atten_unet.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `validation_interval` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 1} | 每完成N轮及末轮执行验证，省略时仍每轮验证；只有实际验证的轮次可更新best。 |
| `checkpoint_interval` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 1} | 每完成N轮及末轮保存epoch文件；best每次验证变好立即保存。省略沿用每轮保存；文件epoch索引从0开始。普通续训需保留同名.best.pt伴随文件。 |
| `epochs` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 1} | 训练应达到的总epoch数；续训时不是额外增加的轮数。轮次日志为零基epoch，设置小值只适合流程检查。 |
| `batch_size` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 1} | 训练和验证一次使用的patch样本数，非道集数。增大会增加显存及改变每次更新的统计总体，不自动调大学习率。 |
| `shuffle` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 是否每轮按训练seed确定性打乱训练样本；不重新划分集合。验证/测试仍固定成员和顺序。 |
| `grad_clip` | `["number", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"exclusiveMinimum": 0} | 可选梯度范数上限；null不裁剪，正数在更新前限制过大梯度。它会改变训练，不能作为错误标签或不稳定loss的替代修复。 |
| `max_train_batches` | `["integer", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"minimum": 1} | 每轮最多训练多少batch；null表示完整遍历。非null是显式短跑限制，教程示例保留它，正式实验应审慎移除。 |
| `max_validation_batches` | `["integer", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"minimum": 1} | 每轮最多验证多少batch；null表示完整验证。非null时best权重只根据限定验证总体选择，不能称为完整验证结果。 |

## loss.mse

有效结构∩有效标签元素上的平方误差均值；epoch累计误差和/元素数。输入缺道不意味着对应clean标签失效。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/validation/c2b_dfb_cnn.yaml](../../configs/validation/c2b_dfb_cnn.yaml)。数据/运行要求见该配置目录README。

本组件无可配置参数；组件块填写 `params: {}`。

## loss.l1

有效结构∩有效标签元素上的绝对误差均值；首批仅mean。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/ground_roll/segc3_ddpm_level1.yaml](../../configs/ground_roll/segc3_ddpm_level1.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `reduction` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "mean" | {"enum": ["mean"]} | 仅支持有效元素mean：结构有效且标签有效的位置计算绝对误差，epoch按同一元素总体累计。不会只保留observed=1的点，sum/none不支持。 |

## loss.hybrid_mse_afm

MSE＋lambda_afm×自适应频谱项；要求完整patch结构和完整有限标签，未定义masked FFT。epoch分别报告元素MSE和AFM批均值。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/ground_roll/segc3_enhanced_atten_unet_level1.yaml](../../configs/ground_roll/segc3_enhanced_atten_unet_level1.yaml)；[configs/validation/c2b_enhanced_atten_unet.yaml](../../configs/validation/c2b_enhanced_atten_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `lambda_afm` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.1 | {"minimum": 0} | MSE之外的AFM频谱项系数，无量纲；增大强化频谱项。历史Enhanced配方使用0.001只是该实验选择，非所有数据的推荐最优值。 |
| `eps` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.001 | {"exclusiveMinimum": 0} | 自适应频谱权重中目标幅值的下限；单位为当前频谱幅值尺度。用于数值稳定，不是优化器eps；完整patch/标签边界仍适用。 |

## optimizer.adam

Adam耦合权重衰减； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/ground_roll/segc3_ddpm_level1.yaml](../../configs/ground_roll/segc3_ddpm_level1.yaml)；[configs/validation/c2c_sagan.yaml](../../configs/validation/c2c_sagan.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `lr` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.001 | {"exclusiveMinimum": 0} | 学习率，控制每次优化更新幅度。小值通常更新慢，大值可能不稳定；模型/损失改变时需要实验选择，不存在通用最优值。 |
| `betas` | `"array"`；单位见中文说明 | 否（可能条件必填） / [0.9, 0.999] | {"items": {"exclusiveMaximum": 1, "minimum": 0, "type": "number"}, "maxItems": 2, "minItems": 2} | Adam一阶/二阶矩的两个衰减系数，按顺序填写；均为无量纲。改变影响优化状态与更新，不是训练/验证比例。 |
| `eps` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1e-08 | {"exclusiveMinimum": 0} | 优化器分母中的数值稳定常数；应为正，不能用它替代loss中的稳定项或数据归一化epsilon。 |
| `weight_decay` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0 | {"minimum": 0} | 权重衰减系数；Adam为耦合形式、AdamW为解耦形式，同数值也不代表完全同一算法。0关闭衰减。 |
| `amsgrad` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / false | {} | 是否采用AMSGrad更新变体；影响优化器状态结构与训练轨迹，续训需与保存配置一致。 |

## optimizer.adamw

AdamW解耦权重衰减； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `lr` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.001 | {"exclusiveMinimum": 0} | 学习率，控制每次优化更新幅度。小值通常更新慢，大值可能不稳定；模型/损失改变时需要实验选择，不存在通用最优值。 |
| `betas` | `"array"`；单位见中文说明 | 否（可能条件必填） / [0.9, 0.999] | {"items": {"exclusiveMaximum": 1, "minimum": 0, "type": "number"}, "maxItems": 2, "minItems": 2} | Adam一阶/二阶矩的两个衰减系数，按顺序填写；均为无量纲。改变影响优化状态与更新，不是训练/验证比例。 |
| `eps` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1e-08 | {"exclusiveMinimum": 0} | 优化器分母中的数值稳定常数；应为正，不能用它替代loss中的稳定项或数据归一化epsilon。 |
| `weight_decay` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0 | {"minimum": 0} | 权重衰减系数；Adam为耦合形式、AdamW为解耦形式，同数值也不代表完全同一算法。0关闭衰减。 |
| `amsgrad` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / false | {} | 是否采用AMSGrad更新变体；影响优化器状态结构与训练轨迹，续训需与保存配置一致。 |

## scheduler.none

无学习率调度； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_anet.yaml](../../configs/interpolation/segc3_anet.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

本组件无可配置参数；组件块填写 `params: {}`。

## scheduler.step

按epoch间隔乘gamma； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。 可替换到基础实验的[最小片段](../components.md#不同组件的最小替换片段)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `step_size` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 1} | 每隔多少个epoch调整学习率，单位轮；不是batch数。必须为正整数，调度发生在已有训练生命周期规定的位置。 |
| `gamma` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.1 | {"exclusiveMinimum": 0} | 每次阶梯调整时学习率乘上的因子，无量纲；小于1常用于衰减。允许范围以schema为准，调度参数随checkpoint保存。 |

## scheduler.cosine

按显式周期作余弦学习率调度； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。 可替换到基础实验的[最小片段](../components.md#不同组件的最小替换片段)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/special/pix2pix_ground_roll.yaml](../../configs/special/pix2pix_ground_roll.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `t_max` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 1} | 余弦调度的显式周期，单位epoch；应与训练计划相配。不是自动从epochs推断，续训不能随意重设状态。 |
| `min_lr` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0 | {"minimum": 0} | 余弦调度的最低学习率，与lr同量纲；它限制曲线下界，不是最小loss。 |

## model_input.field_mapping

将batch字段以关键字参数传给forward，不改变轴； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `fields` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": "键为用户命名；值结构见 schema/下级路径", "minProperties": 1} | forward参数名到batch字段名的字典，例如{x: input, mask: observed}。左侧必须是模型接受的参数，右侧必须由数据提供/构造。 |

## model_input.channel_concat

按声明顺序在通道轴拼接同空间字段，再以指定参数名传给forward； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。 可替换到基础实验的[最小片段](../components.md#不同组件的最小替换片段)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `fields` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"type": "string"}, "minItems": 1} | 按列表顺序沿通道轴拼接的字段；空间尺寸必须一致。顺序改变会改变输入含义，模型in_channels须匹配拼接通道总数。 |
| `argument` | `"string"`；单位见中文说明 | 否（可能条件必填） / "x" | {} | 将拼接Tensor传给模型的关键字参数名，例如x；不是数据字段名。须与forward签名一致。 |

## model_output.tensor

要求forward直接返回主Tensor； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_comp_ddpm.yaml](../../configs/blending/t02_comp_ddpm.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

本组件无可配置参数；组件块填写 `params: {}`。

## model_output.key

从返回字典选择一个主Tensor； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/reproduction/interpolation/segc3_cfunet.yaml](../../configs/reproduction/interpolation/segc3_cfunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `key` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 从模型返回字典中选择主预测的键，例如final；原始返回必须含此键且对应Tensor。不会自动把其他键用于loss。 |

## model_output.structured

从返回字典选择primary及命名auxiliary，保持梯度，主预测供推理； 由共享训练/推理消费者组合使用，不复制任务循环。类型、形状和依赖不满足时明确报错，模型相关适配必须与forward返回一致。示例见[组件选择](../components.md)和[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_hunet.yaml](../../configs/first_break/halfmile_hunet.yaml)；[configs/validation/c3a_park2022_cfunet.yaml](../../configs/validation/c3a_park2022_cfunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `primary` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 原始模型返回字典中的主预测键；用于训练主项和独立推理。不能选择一个不适合恢复的辅助尺度输出。 |
| `auxiliary` | `"object"`；单位见中文说明 | 否（可能条件必填） / {} | {"additionalProperties": "键为用户命名；值结构见 schema/下级路径"} | 辅助角色到原始返回键的映射，例如{coarse: coarse}或{sides: sides}；只暴露显式选择的Tensor/序列，loss还需声明对应依赖。 |

## loss.normalized_observed_l1

观测有效总体上的L1：在structural ∩ label_validity(target) ∩ observed上求绝对误差和，除max(有效观测点数,eps)。显式依赖observed，不能把缺道处误当观测监督；空总体遵守共享训练合同。完整例子和参数见[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[examples/tutorial/observed_l1.yaml](../../examples/tutorial/observed_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `eps` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1e-06 | {"exclusiveMinimum": 0} | 观测数量分母的正下限；该损失明确依赖observed字段，0观测/有效标签场景遵循原总体检查。不是输入归一化的epsilon。 |

## loss.bce_dice

logits对二值target的BCE元素均值＋每有效样本Dice均值。全零完整标签可作训练负类，到时评价是否有真值另判。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_atten_unet.yaml](../../configs/first_break/halfmile_atten_unet.yaml)；[configs/validation/c4a_halfmile_atten_unet.yaml](../../configs/validation/c4a_halfmile_atten_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `bce_weight` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.5 | {"minimum": 0} | 有效元素平均BCE项系数，0关闭此项。至少BCE/Dice一项系数为正；目标须满足二值阶跃标签合同。 |
| `dice_weight` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.5 | {"minimum": 0} | 按有效样本计算Dice再取均值的系数；与BCE元素平均不是同一总体。改变权重会改变训练目标，不能将两项日志简单等权平均。 |
| `smooth` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"exclusiveMinimum": 0} | 每样本Dice分子/分母的正平滑常数；用于空/小总体数值稳定，与阈值取点无关。 |
| `pos_weight` | `["number", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"exclusiveMinimum": 0} | 可选正类BCE权重；只调整正样本贡献，分母仍是有效元素数。null为未加正类权重，不能据此改变到时评价分母。 |

## loss.first_break_hunet

主BCE/Dice加每个side输出的加权BCE/Dice；sides由structured适配器提供，只有side_weight=0时可无side依赖。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_hunet.yaml](../../configs/first_break/halfmile_hunet.yaml)；[configs/validation/c4b_halfmile_hunet.yaml](../../configs/validation/c4b_halfmile_hunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `bce_weight` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.5 | {"minimum": 0} | 有效元素平均BCE项系数，0关闭此项。至少BCE/Dice一项系数为正；目标须满足二值阶跃标签合同。 |
| `dice_weight` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.5 | {"minimum": 0} | 按有效样本计算Dice再取均值的系数；与BCE元素平均不是同一总体。改变权重会改变训练目标，不能将两项日志简单等权平均。 |
| `smooth` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"exclusiveMinimum": 0} | 每样本Dice分子/分母的正平滑常数；用于空/小总体数值稳定，与阈值取点无关。 |
| `pos_weight` | `["number", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"exclusiveMinimum": 0} | 可选正类BCE权重；只调整正样本贡献，分母仍是有效元素数。null为未加正类权重，不能据此改变到时评价分母。 |
| `side_weight` | `"number"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 0} | 每个side BCE/Dice项的系数；0取消辅助依赖。正值需要sides输出，增加side个数会增加总辅助项而非自动均分。 |

## loss.anet_ssim_l1

−全patch SSIM＋lambda_l1×L1；完美预测约−1。完整结构/标签必需，输入缺道允许。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_anet.yaml](../../configs/interpolation/segc3_anet.yaml)；[configs/validation/c2d_li2022_caunet.yaml](../../configs/validation/c2d_li2022_caunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `lambda_l1` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"minimum": 0} | 负的全patch SSIM之外L1项的系数；完美预测可接近-1，不是loss必须趋于0。不能换成1-SSIM后仍称原公式。 |
| `ssim_mode` | `"string"`；单位见中文说明 | 否（可能条件必填） / "global_patch" | {"enum": ["global_patch"]} | 按每个样本的所有通道/空间点计算SSIM；本组件仅支持已保留模式，不是局部滑窗SSIM。要求完整结构和标签。 |
| `c1` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0001 | {"exclusiveMinimum": 0} | SSIM亮度因子的稳定常数，与当前网络幅值尺度相关；不同于局部SSIM的c1_factor。修改会改变损失数学。 |
| `c2` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0009 | {"exclusiveMinimum": 0} | SSIM协方差因子的稳定常数，与当前网络域相关；必须与原配方含义一致，不是普通正则系数。 |

## loss.ssim_l1

anet_ssim_l1的同实现、同schema别名，不是另一种局部SSIM公式。完整结构/标签必需。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。 可替换到基础实验的[最小片段](../components.md#不同组件的最小替换片段)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_caunet.yaml](../../configs/interpolation/segc3_caunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `lambda_l1` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"minimum": 0} | 负的全patch SSIM之外L1项的系数；完美预测可接近-1，不是loss必须趋于0。不能换成1-SSIM后仍称原公式。 |
| `ssim_mode` | `"string"`；单位见中文说明 | 否（可能条件必填） / "global_patch" | {"enum": ["global_patch"]} | 按每个样本的所有通道/空间点计算SSIM；本组件仅支持已保留模式，不是局部滑窗SSIM。要求完整结构和标签。 |
| `c1` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0001 | {"exclusiveMinimum": 0} | SSIM亮度因子的稳定常数，与当前网络幅值尺度相关；不同于局部SSIM的c1_factor。修改会改变损失数学。 |
| `c2` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0009 | {"exclusiveMinimum": 0} | SSIM协方差因子的稳定常数，与当前网络域相关；必须与原配方含义一致，不是普通正则系数。 |

## loss.wrdl_ssim_huber

加权(1−局部高斯SSIM)＋Huber；保留边缘窗口中心。完整结构/标签必需，不发明masked SSIM。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_wrdl.yaml](../../configs/interpolation/segc3_wrdl.yaml)；[configs/validation/c2d_liu2022_wrdl.yaml](../../configs/validation/c2d_liu2022_wrdl.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `ssim_weight` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"minimum": 0} | 1-localSSIM项的系数；与Huber至少一项为正。局部窗口跨越patch空间，完整结构/标签要求不会因权重变小而取消。 |
| `huber_weight` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"minimum": 0} | Huber项系数；控制像素误差与局部结构项的相对贡献。与优化器weight_decay无关。 |
| `huber_delta` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"exclusiveMinimum": 0} | Huber从平方误差转线性误差的阈值，单位为当前网络域幅值误差；较小值更早进入线性区。 |
| `window_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 11 | {"minimum": 3, "not": {"multipleOf": 2}} | 局部SSIM高斯窗口的奇数边长，单位网格点；保留零padding并计入边缘中心。不是输入patch大小，不能自行改边缘总体。 |
| `window_sigma` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.5 | {"exclusiveMinimum": 0} | SSIM高斯窗口的标准差，单位窗口网格点；影响局部统计平滑。它不是噪声分布sigma。 |
| `data_range` | `"number"`；单位见中文说明 | 否（可能条件必填） / 2.0 | {"exclusiveMinimum": 0} | 用于SSIM稳定常数的声明幅值范围；须与网络域幅值含义相符，不会自动把数据缩放到此区间。 |
| `c1_factor` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.01 | {"exclusiveMinimum": 0} | C1=(c1_factor×data_range)^2中的无量纲因子；与data_range共同决定亮度稳定常数。 |
| `c2_factor` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.03 | {"exclusiveMinimum": 0} | C2=(c2_factor×data_range)^2中的无量纲因子；与data_range共同决定对比/结构稳定常数。 |

## loss.fourier_l1

每样本复数频谱差模长求和再按样本均值；完整结构/标签必需，首批FFT归一化支持值以schema为准。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。 可替换到基础实验的[最小片段](../components.md#不同组件的最小替换片段)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `fft_norm` | `"string"`；单位见中文说明 | 否（可能条件必填） / "backward" | {"enum": ["backward", "ortho", "forward"]} | 频域loss的FFT归一化约定；逐样本求复数频谱差模长之和，再按batch均值。首批支持值见schema，不是对频点再作像素均值。 |

## loss.cfunet_mse_fourier

粗/最终输出每样本平方和各乘0.5，再加alpha×最终频谱误差；需要coarse辅助和完整结构/标签，不等同于像素MSE。 训练/验证在网络域执行，依赖缺失或有效点非有限会报错；空监督按训练合同跳过。参数组合与例子见[组件选择](../components.md)及[扩展](../development/extending.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/training/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_cfunet.yaml](../../configs/interpolation/segc3_cfunet.yaml)；[configs/validation/c3a_park2022_cfunet.yaml](../../configs/validation/c3a_park2022_cfunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `fft_norm` | `"string"`；单位见中文说明 | 否（可能条件必填） / "backward" | {"enum": ["backward", "ortho", "forward"]} | 频域loss的FFT归一化约定；逐样本求复数频谱差模长之和，再按batch均值。首批支持值见schema，不是对频点再作像素均值。 |
| `alpha` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.0 | {"minimum": 0} | Fourier项相对粗/最终平方误差项的系数；平方误差按每样本求和且两级各乘0.5。改变patch大小也会影响此原求和尺度。 |
