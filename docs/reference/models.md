# 参数手册：全部模型

本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。

参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。

组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。

## model.unet

基础编码器/解码器与skip连接。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_mod_unet.yaml](../../configs/blending/t02_mod_unet.yaml)；[configs/validation/c5_blending_unet.yaml](../../configs/validation/c5_blending_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 主输出通道数，需与监督目标和推理解释匹配。现有标量波形/初至主流程通常为1，不能只增大通道就自动输出多个物理量。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码/池化层级数；更深需要足够大的patch并增加计算。它不是训练epoch，历史权重必须保持原层级和通道。 |

## model.dncnn

波形DnCNN保留残差重建语义，不能当作输出logits的DnCNN-Seg。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_mod_dncnn.yaml](../../configs/blending/t02_mod_dncnn.yaml)；[configs/reproduction/random_noise/segc3_dncnn.yaml](../../configs/reproduction/random_noise/segc3_dncnn.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入通道数；该残差重建网络要求与输出通道相等。通道来自字段组织，不是输入图像的道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出通道数必须等于输入通道以进行残差重建；输出仍须匹配target。不能按分类类别数随意设置。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 17 | {"minimum": 2} | 卷积层数；增加会改变网络容量、参数键和训练成本。已有权重严格加载要求保持相同结构。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | 隐藏特征通道数；控制卷积宽度，增大会增加计算/显存。不是patch宽度，也不改变原始道数。 |
| `kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1, "not": {"multipleOf": 2}} | 保持空间尺寸的奇数卷积核边长，单位网格点；偶数值被拒绝。更大核扩展局部感受范围并增加参数量。 |

## model.res_unet

带残差编码块的U-Net。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_mod_res_unet.yaml](../../configs/blending/t02_mod_res_unet.yaml)；[configs/validation/c1_res_unet_l1.yaml](../../configs/validation/c1_res_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 主输出通道数，需与监督目标和推理解释匹配。现有标量波形/初至主流程通常为1，不能只增大通道就自动输出多个物理量。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码/池化层级数；更深需要足够大的patch并增加计算。它不是训练epoch，历史权重必须保持原层级和通道。 |

## model.atten_unet

在skip处使用注意力门控的U-Net。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/t02_mod_atten_unet.yaml](../../configs/blending/t02_mod_atten_unet.yaml)；[configs/validation/c1_atten_unet_l1.yaml](../../configs/validation/c1_atten_unet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 主输出通道数，需与监督目标和推理解释匹配。现有标量波形/初至主流程通常为1，不能只增大通道就自动输出多个物理量。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码/池化层级数；更深需要足够大的patch并增加计算。它不是训练epoch，历史权重必须保持原层级和通道。 |

## model.unet_plusplus

嵌套skip连接的UNet++，当前接口为单主Tensor。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/random_noise/segc3_unet_plusplus.yaml](../../configs/random_noise/segc3_unet_plusplus.yaml)；[configs/validation/c1_unet_plusplus_l1.yaml](../../configs/validation/c1_unet_plusplus_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 主输出通道数，需与监督目标和推理解释匹配。现有标量波形/初至主流程通常为1，不能只增大通道就自动输出多个物理量。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码/池化层级数；更深需要足够大的patch并增加计算。它不是训练epoch，历史权重必须保持原层级和通道。 |

## model.fbresnet

残差主干与可选反馈迭代；训练反馈开关和eval反馈分别记录。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/random_noise/segc3_fbresnet.yaml](../../configs/random_noise/segc3_fbresnet.yaml)；[configs/validation/c2a_fbresnet_l1.yaml](../../configs/validation/c2a_fbresnet_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入通道数，必须等于输出通道；FBResNet内部反馈需同形信号。不要把多个输入字段无声明地堆成通道。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出通道数，必须与输入一致以维持反馈更新。监督目标与模型输出形状仍需匹配。 |
| `num_residual_blocks` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 8 | {"minimum": 1} | 残差主干块数量；更多块通常计算更重，改变数量不兼容原权重结构。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | 残差主干隐藏特征宽度，单位通道；增大提高容量/成本。它不决定输入的道数或时间长度。 |
| `kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1, "not": {"multipleOf": 2}} | 保持形状的奇数卷积核边长，单位网格点；原权重的核尺寸须保持。 |
| `edge_cnn_layers` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1} | 主干残差块前后的边缘CNN层数；这里edge表示主干两端，不是对输入边缘裁剪。修改改变参数结构。 |
| `feedback_lambda` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.5 | {"maximum": 1, "minimum": 0} | 反馈凸组合中当前输入的权重，无量纲；范围见schema。它改变多次反馈的更新幅度，不是优化器学习率。 |
| `feedback_threshold` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.1 | {"exclusiveMinimum": 0} | 相对于每样本初始残差能量的停止门槛，无量纲。门槛会影响停止时机和计算次数，不是训练loss提前停止条件。 |
| `max_feedback_iters` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 20 | {"minimum": 1} | 开启反馈时核心网络最多执行次数，单位次；增大可能增加推理耗时。不是训练epoch或梯度累积次数。 |
| `use_feedback` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / false | {} | 是否在evaluation模式启用反馈迭代；会改变网络推理行为，应作为实验条件记录。 |
| `training_feedback` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / false | {} | 是否训练时也启用反馈；只有use_feedback开启才有意义。改变它会影响计算图和训练成本。 |

## model.ffcnn

低分辨率卷积、pixel shuffle以及常数噪声条件图；noise_level不是噪声生成器。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/random_noise/segc3_ffcnn.yaml](../../configs/random_noise/segc3_ffcnn.yaml)；[configs/validation/c2a_ffcnn_l1.yaml](../../configs/validation/c2a_ffcnn_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出波形通道数；要匹配监督/恢复合同，不自动对应多个任务。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 17 | {"minimum": 2} | 低分辨率分支卷积深度，单位层；不是输入重采样倍率。改变后旧权重通常不兼容。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | 低分辨率卷积的特征宽度，单位通道；更宽通常更耗显存和计算。 |
| `kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1, "not": {"multipleOf": 2}} | 保持形状的奇数卷积核边长，单位网格点；原权重的核尺寸须保持。 |
| `noise_level` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.1 | {"minimum": 0} | 输入幅值域中的常数噪声条件图数值，不是dB信噪比，也不会生成训练噪声。应与模型训练时的尺度和条件一致。 |
| `downscale` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 2 | {"minimum": 1} | Pixel-unshuffle/shuffle的空间倍率，作用于两轴；不是采样间隔。改变它会影响通道组织及尺寸约束。 |
| `pad_to_even` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 是否在底部/右侧复制边界到downscale整数倍后再裁回；关闭时输入轴必须可整除。它不改变保存的原道集布局。 |

## model.SCRN

空间/通道重建网络；需要scrn可选依赖，输入forward名由配方显式适配。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/random_noise/segc3_scrn.yaml](../../configs/random_noise/segc3_scrn.yaml)；[configs/validation/c2a_scrn_l1.yaml](../../configs/validation/c2a_scrn_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_nc` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | SCRN输入和输出的波形通道数；两者共用同一参数，须匹配字段组织与监督目标。 |
| `config` | `["array", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"items": {"minimum": 0, "type": "integer"}, "maxItems": 5, "minItems": 5} | 五个stage的块数列表；null由构造器采用[1,1,1,1,1]，每项可为0。阶段数和顺序固定，不能误写为batch列表。 |
| `dim` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | 隐藏通道宽度；存在注意力块时须为64的倍数。增大会增加显存和计算；原权重需保持一致。 |
| `drop_path_rate` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0 | {"maximum": 1, "minimum": 0} | 只在训练启用的随机深度最大概率，各层线性分配；范围见schema。推理关闭随机丢弃，不等于普通Dropout2d。 |
| `input_resolution` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 128 | {"minimum": 1} | 用于决定是否启用移位窗口的配置分辨率；不执行图像resize，小于等于8禁用移位。必须按实际模型约定选择，不能用它改HDF5尺寸。 |

## model.sanet

多核分支注意力网络；分支数量与通道宽度须匹配。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/ground_roll/segc3_sanet_level1.yaml](../../configs/ground_roll/segc3_sanet_level1.yaml)；[configs/validation/c2b_sanet.yaml](../../configs/validation/c2b_sanet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出通道数；DFB-CNN与Physics DNN要求等于输入。具体网络的输出含义由实验目标声明，不从网络名字推断。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 隐藏通道宽度；存在多分支块时至少覆盖分支数。更大宽度通常增加参数量，不会自动增大patch。 |
| `num_blocks` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 8 | {"minimum": 0} | 多分支注意力块数量，0表示绕过这些块；会改变结构和能力，不是训练步数。 |
| `kernel_sizes` | `["array", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"items": {"type": "integer"}} | 分支奇数卷积核列表；null采用[3,5,7]，有活跃块时须非空且都是正奇数。分支数与通道宽度约束关联。 |

## model.dfb_cnn

保留频率分解与两CNN分支；RT参数不自动读取物理dt/dx。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/validation/c2b_dfb_cnn.yaml](../../configs/validation/c2b_dfb_cnn.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出通道数；DFB-CNN与Physics DNN要求等于输入。具体网络的输出含义由实验目标声明，不从网络名字推断。 |
| `lowpass_sigma` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1.5 | {"exclusiveMinimum": 0} | 高斯低通滤波sigma，单位离散网格点；越大平滑越强。不是秒或赫兹，不能按物理频率直接填写。 |
| `v_max` | `"number"`；单位见中文说明 | 否（可能条件必填） / 3200.0 | {"exclusiveMinimum": 0} | 保留RT计算网格系数；实现不读取物理dt/dx，不能把它直接解释为已标定的米/秒速度。改变会改变分解行为。 |
| `n_velocities` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 0 | {"not": {"const": 1}} | RT网格bin数；正数至少2且不超过输入宽度，非正数采用min(9999,width)。增大影响计算，不是道集数量。 |
| `cnn1_kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {"minimum": 1, "not": {"multipleOf": 2}} | 低频CNN的奇数卷积核边长，单位网格点；与高频分支分别设置。 |
| `cnn1_depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 9 | {"minimum": 2} | 低频CNN卷积层数；增大改变容量、参数与计算，不改变低通滤波sigma。 |
| `cnn1_base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 100 | {"minimum": 1} | 低频CNN隐藏特征通道数；增大通常更耗显存。不能代替输入通道设置。 |
| `cnn2_kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1, "not": {"multipleOf": 2}} | 高频CNN奇数卷积核边长，单位网格点；保持原权重时须用原值。 |
| `cnn2_depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {"minimum": 2} | 高频CNN卷积层数；独立于低频分支深度。更改后需要匹配的新权重。 |
| `cnn2_base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | 高频CNN隐藏通道数；决定该分支容量/计算，与原始道数无关。 |

## model.physics_dnn

空间、频域及保留Hilbert命名分支的DNN；它不是Physics U-Net，后者仍未纳入。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/validation/c2b_physics_dnn.yaml](../../configs/validation/c2b_physics_dnn.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出通道数；DFB-CNN与Physics DNN要求等于输入。具体网络的输出含义由实验目标声明，不从网络名字推断。 |
| `n_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | Physics DNN内部特征通道数；更大通常增加显存与计算，且改变可训练权重形状。 |
| `n_mpic_blocks` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 6 | {"minimum": 0} | 多模态残差块数量，0绕过这些块；它不是优化器步数。已有参数需按相同块数严格加载。 |
| `spatial_kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 5 | {} | 空间分支激活时使用的正奇数卷积核边长，单位网格点。只对实际启用的空间模块施加约束。 |
| `use_spatial` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 是否启用空间卷积分支；关闭会改变网络结构与表达能力，需要对应训练/权重。 |
| `use_frequency` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 是否启用径向FFT门控及预先分配的频率权重；开启时输入基准尺寸决定参数布局，不是在推理时才临时创建参数。 |
| `use_hilbert` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 保留历史沿dim=-2执行rFFT/缩放/irFFT的分支；名称虽含Hilbert，也不是标准解析信号包络。不要据名称另加包络评价。 |
| `freq_init_center` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.15 | {} | 频域门中心的初始化系数，无量纲；活跃频域块要求0<值≤1。只是初始化，训练后权重来自checkpoint。 |
| `freq_init_sigma` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.05 | {} | 频域门宽度的初始化系数，无量纲；活跃频域块要求0<值≤1。改变初始频率偏好，不代表输入信号的Hz带宽。 |
| `input_size` | `"array"`；单位见中文说明 | 否（可能条件必填） / [256, 128] | {"items": {"minimum": 1, "type": "integer"}, "maxItems": 2, "minItems": 2} | 频率参数的基准[H,W]，对应道/时间离散网格；运行尺寸不同时插值权重，不resize输入。变更会影响参数形状和旧权重兼容。 |

## model.enhanced_atten_unet

增强Attention U-Net组件；可与独立AFM损失组合，不将loss绑死在模型内。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/ground_roll/segc3_enhanced_atten_unet_level1.yaml](../../configs/ground_roll/segc3_enhanced_atten_unet_level1.yaml)；[configs/validation/c2b_enhanced_atten_unet.yaml](../../configs/validation/c2b_enhanced_atten_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 主输出通道数，需与监督目标和推理解释匹配。现有标量波形/初至主流程通常为1，不能只增大通道就自动输出多个物理量。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码/池化层级数；更深需要足够大的patch并增加计算。它不是训练epoch，历史权重必须保持原层级和通道。 |

## model.dnndat

多次波普通监督网络；直接输出由实验声明含义的波形，默认配方监督noise。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/multiples/total_nodw_dnndat.yaml](../../configs/multiples/total_nodw_dnndat.yaml)；[configs/validation/c2c_dnndat.yaml](../../configs/validation/c2c_dnndat.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 直接预测的通道数；clean或noise含义由实验明确声明，模型名本身不决定。形状须匹配target。 |
| `dropout` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.5 | {"exclusiveMaximum": 1, "minimum": 0} | 卷积12和15后的训练期Dropout2d概率；0禁用，推理不随机丢弃。改变会影响训练正则化，不改变测试退化。 |
| `upsample_mode` | `"string"`；单位见中文说明 | 否（可能条件必填） / "nearest" | {"enum": ["nearest", "bilinear"]} | 二倍上采样方式，再校正到skip连接尺寸；可选值见schema。它是模型内部操作，不重采样原始HDF5。 |
| `final_activation` | `"string"`；单位见中文说明 | 否（可能条件必填） / "tanh" | {"enum": ["tanh", "identity"]} | 第28个卷积后的最终激活函数；改变可能限制幅值范围，例如非线性截断不适合所有有符号波形。权重实验需保持原选择。 |

## model.sagan

这里是保留SAGAN生成器的普通监督训练，未接入判别器或GAN交替优化。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/multiples/total_nodw_sagan.yaml](../../configs/multiples/total_nodw_sagan.yaml)；[configs/validation/c2c_sagan.yaml](../../configs/validation/c2c_sagan.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 直接预测的通道数；clean或noise含义由实验明确声明，模型名本身不决定。形状须匹配target。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | 第一编码层宽度，瓶颈通道为其16倍；增大对参数/显存影响较大。小数据演示不能据此声称原模型效果。 |
| `norm` | `"string"`；单位见中文说明 | 否（可能条件必填） / "none" | {"enum": ["none", "batch", "instance"]} | 卷积归一化类型；instance要求瓶颈有多于一个空间元素。与输入数据的max_abs/mean_std归一化不是同一环节。 |
| `final_activation` | `"string"`；单位见中文说明 | 否（可能条件必填） / "identity" | {"enum": ["identity", "tanh"]} | 输出头后的激活函数；identity保留有符号自由幅值，其他选项按schema支持。需与target数值域一致。 |

## model.li2022_caunet

坐标注意力U-Net；CA指坐标注意力，不是SE。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_caunet.yaml](../../configs/interpolation/segc3_caunet.yaml)；[configs/validation/c2d_li2022_caunet.yaml](../../configs/validation/c2d_li2022_caunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 直接预测通道数，须匹配目标；不自动执行输入减输出。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 2} | 池化阶段数，每个空间轴至少为2**depth；不足时调整patch或网络层级。不能通过导入器随意改变数据含义来凑尺寸。 |
| `ca_reduction_ratio` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 16 | {"minimum": 1} | 坐标注意力中的通道压缩比例，压缩后至少1通道；更大比例通常减小中间宽度。CAUNet这里是坐标注意力，不是SE模块。 |
| `kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1, "not": {"multipleOf": 2}} | 正奇数卷积核边长，单位网格点；越大感受范围越广、计算通常越多，旧权重需保持原尺寸。 |

## model.liu2022_wrdl

Haar小波编码/解码与瓶颈残差；固定子带buffer是state的一部分。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_wrdl.yaml](../../configs/interpolation/segc3_wrdl.yaml)；[configs/validation/c2d_liu2022_wrdl.yaml](../../configs/validation/c2d_liu2022_wrdl.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 直接预测通道数，须匹配目标；不自动执行输入减输出。 |
| `encoder_channels` | `"array"`；单位见中文说明 | 否（可能条件必填） / [32, 64, 128, 256, 512] | {"items": {"minimum": 1, "type": "integer"}, "minItems": 2} | 初始层及逐级小波编码器通道列表；列表长度决定层级。改变任一项会影响后续解码通道和权重形状。 |
| `bottleneck_channels` | `["integer", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"minimum": 1} | 瓶颈通道数；null选最后编码器宽度，显式值也必须与其相同以匹配保留的解码器，不能独立任意放大。 |
| `bottleneck_blocks` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 2 | {"minimum": 0} | 瓶颈残差块数，0绕过；改变结构和计算量，与训练轮数无关。 |
| `bottleneck_ratio` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 1} | 残差隐藏通道的压缩比例，结果至少1通道；增大通常减小隐藏宽度，不改变主波形尺寸。 |
| `wavelet` | `"string"`；单位见中文说明 | 否（可能条件必填） / "haar" | {"enum": ["haar"]} | 固定正交Haar小波类型；实现保留固定buffer，不能改成任意小波名称期待自动支持。 |
| `subband_order` | `"string"`；单位见中文说明 | 否（可能条件必填） / "ll_lh_hl_hh" | {"enum": ["ll_lh_hl_hh"]} | 每个通道组中的四个小波子带顺序；必须与保留实现一致，否则权重含义和重建都变化。 |
| `output_activation` | `"string"`；单位见中文说明 | 否（可能条件必填） / "none" | {"enum": ["none", "sigmoid", "tanh"]} | 最终预测激活函数，作用于网络幅值输出；需配合目标范围，默认/可选值由schema给出。 |

## model.yu2022_anet

下采样、残差主体、注意力和解码网络；query分块可降低显存但影响舍入顺序。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_anet.yaml](../../configs/interpolation/segc3_anet.yaml)；[configs/validation/c2d_yu2022_anet.yaml](../../configs/validation/c2d_yu2022_anet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 直接预测通道数，须匹配目标；不自动执行输入减输出。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | 第一个stride=2卷积的输出通道宽度；它不等于整张输入图的通道，也不是空间缩放倍率。 |
| `scaling_factor` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 2 | {"minimum": 1} | 步长2下采样的阶段数量；不是把输入直接缩放多少倍。增加需要更大输入，并与decoder_channels列表长度匹配。 |
| `num_residual_blocks` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 6 | {"minimum": 1} | 残差主体块数；改变主体深度和参数，不能直接复用结构不匹配的旧权重。 |
| `kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1, "not": {"multipleOf": 2}} | 正奇数卷积核边长，单位网格点；越大感受范围越广、计算通常越多，旧权重需保持原尺寸。 |
| `attention_channels` | `["integer", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"minimum": 1} | 注意力query/key投影通道数；null采用主体完整宽度。缩小可降低注意力计算，但改变参数结构。 |
| `attention_scaling` | `"string"`；单位见中文说明 | 否（可能条件必填） / "none" | {"enum": ["none", "sqrt_channel"]} | 注意力logit缩放方式；影响softmax前的数值尺度和注意力分布。按schema选择，历史权重使用原设置。 |
| `upsample_mode` | `"string"`；单位见中文说明 | 否（可能条件必填） / "nearest_conv" | {"enum": ["nearest_conv", "transposed"]} | 解码上采样实现方式；影响模型内部重建与参数，不能看作数据层插值方法的同义词。 |
| `activation` | `"string"`；单位见中文说明 | 否（可能条件必填） / "relu" | {"enum": ["relu", "leaky_relu", "none"]} | 内部卷积激活函数；控制非线性，不是最终输出恢复方式。允许值由schema限定。 |
| `norm` | `"string"`；单位见中文说明 | 否（可能条件必填） / "batch" | {"enum": ["batch", "instance", "none"]} | 内部归一化；instance分支没有affine参数或running状态。此参数与数据流水线的归一化独立。 |
| `conv_bias` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 主体卷积是否含bias；最终卷积和注意力卷积仍保留bias。改变会影响state_dict键，严格加载可能拒绝旧权重。 |
| `post_add_activation` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 残差相加后是否再激活；改变前向数学，不能视为纯性能开关。 |
| `attention_query_chunk_size` | `["integer", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"minimum": 1} | 可选query分块大小，单位query位置数；null不分块。可减小峰值显存且不改参数，但浮点计算顺序可能不同，复现需记录。 |
| `decoder_channels` | `["array", "null"]`；单位见中文说明 | 否（可能条件必填） / null | {"items": {"minimum": 1, "type": "integer"}, "minItems": 1} | 解码各阶段通道数列表；null按主体宽度逐级减半，显式列表长度必须等于scaling_factor。要与skip及输出形状约束一致。 |

## model.park2022_cfunet

粗重建→Fourier/其他上采样→精修；必须同时提供x与观测mask，返回coarse/upsampled/final字典。需key或structured选final，组合loss还依赖coarse。输入通常float32[B,C,trace,time]，输出主波形同空间。只负责forward，统计/恢复/评价由独立组件完成。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/interpolation/segc3_cfunet.yaml](../../configs/interpolation/segc3_cfunet.yaml)；[configs/validation/c3a_park2022_cfunet.yaml](../../configs/validation/c3a_park2022_cfunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输入波形通道数，与model_input产生的通道一致；单个道集仍有独立的道轴和时间轴。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 直接预测通道数，须匹配目标；不自动执行输入减输出。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 22 | {"minimum": 1} | CFunet粗重建与精修两个U-Net的第一层宽度；共享配置不表示共享同一组权重。增大提升计算/显存成本。 |
| `num_levels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 池化层数，每轴至少2**num_levels；同时要满足所选上采样的偶数尺寸约束。它不是训练轮数。 |
| `upsample_mode` | `"string"`；单位见中文说明 | 否（可能条件必填） / "fourier_zero_padding" | {"enum": ["fourier_zero_padding", "bilinear", "nearest"]} | 粗重建到精修之间的上采样方式；Fourier模式需要偶数空间轴。网络内部上采样不改变最终原道集的索引含义。 |
| `upsampler_scale_factor` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 2 | {"minimum": 1} | 两轴放大倍数，同时用于最终卷积stride；Fourier要求至少2。改变会改变中间尺寸、计算和匹配关系。 |
| `use_fftshift` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 是否先将频谱中心移到中间再对称补零；影响Fourier上采样排列，历史实验需保持原设置。 |
| `fft_norm` | `"string"`；单位见中文说明 | 否（可能条件必填） / "backward" | {"enum": ["backward", "ortho", "forward"]} | 上采样器FFT/IFFT归一化约定；会影响幅值，必须与amplitude_correction配套。不是输入数据归一化范围。 |
| `amplitude_correction` | `"string"`；单位见中文说明 | 否（可能条件必填） / "scale" | {"enum": ["scale", "none"]} | 是否/如何应用保留的FFT幅值修正，选项见schema。不能在模型外再凭感觉重复乘倍率。 |

## model.first_break_unet

保留segmentation_head参数键的初至U-Net。输入float32[B,C,trace,time]，输出同空间主logits；target为完整二值阶跃，不做幅值归一化。推理用first_break解释得到概率/到时，训练用BCE/Dice或明确深监督。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_unet.yaml](../../configs/first_break/halfmile_unet.yaml)；[configs/validation/c4a_halfmile_unet.yaml](../../configs/validation/c4a_halfmile_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 主输出通道数，需与监督目标和推理解释匹配。现有标量波形/初至主流程通常为1，不能只增大通道就自动输出多个物理量。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码/池化层级数；更深需要足够大的patch并增加计算。它不是训练epoch，历史权重必须保持原层级和通道。 |

## model.first_break_res_unet

保留初至输出头键的残差U-Net。输入float32[B,C,trace,time]，输出同空间主logits；target为完整二值阶跃，不做幅值归一化。推理用first_break解释得到概率/到时，训练用BCE/Dice或明确深监督。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_res_unet.yaml](../../configs/first_break/halfmile_res_unet.yaml)；[configs/validation/c4a_halfmile_res_unet.yaml](../../configs/validation/c4a_halfmile_res_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 主输出通道数，需与监督目标和推理解释匹配。现有标量波形/初至主流程通常为1，不能只增大通道就自动输出多个物理量。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码/池化层级数；更深需要足够大的patch并增加计算。它不是训练epoch，历史权重必须保持原层级和通道。 |

## model.first_break_atten_unet

保留初至输出头键的Attention U-Net。输入float32[B,C,trace,time]，输出同空间主logits；target为完整二值阶跃，不做幅值归一化。推理用first_break解释得到概率/到时，训练用BCE/Dice或明确深监督。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_atten_unet.yaml](../../configs/first_break/halfmile_atten_unet.yaml)；[configs/validation/c4a_halfmile_atten_unet.yaml](../../configs/validation/c4a_halfmile_atten_unet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 主输出通道数，需与监督目标和推理解释匹配。现有标量波形/初至主流程通常为1，不能只增大通道就自动输出多个物理量。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第一层编码器的特征通道数，越大一般参数量、计算量和显存越大。改变它通常使已有权重形状不匹配；小值适合流程检查。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码/池化层级数；更深需要足够大的patch并增加计算。它不是训练epoch，历史权重必须保持原层级和通道。 |

## model.dncnn_seg

直接输出logits且末层含bias的初至DnCNN，不能套用波形DnCNN残差相减。输入float32[B,C,trace,time]，输出同空间主logits；target为完整二值阶跃，不做幅值归一化。推理用first_break解释得到概率/到时，训练用BCE/Dice或明确深监督。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_dncnn_seg.yaml](../../configs/first_break/halfmile_dncnn_seg.yaml)；[configs/validation/c4b_halfmile_dncnn_seg.yaml](../../configs/validation/c4b_halfmile_dncnn_seg.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出logits通道数，与输入通道独立；用于初至分割时通常单通道，推理需first_break解释而非波形反归一化。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 17 | {"minimum": 2} | 卷积层总数；用于DnCNN-Seg时是logits网络的深度，不套用波形DnCNN输入减残差的含义。改变后需要匹配权重。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 64 | {"minimum": 1} | 隐藏卷积特征通道数；增大容量与计算，不是输入道数。输入/输出通道仍由各自参数控制。 |
| `kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1, "not": {"multipleOf": 2}} | 正奇数卷积核边长，单位网格点；保持空间形状。核尺寸改变会造成旧权重形状不匹配。 |

## model.dsu_net

动态蛇形卷积初至网络；保留可变采样、clamp和模型内部补齐规则。CUDA训练不承诺逐位确定轨迹。输入float32[B,C,trace,time]，输出同空间主logits；target为完整二值阶跃，不做幅值归一化。推理用first_break解释得到概率/到时，训练用BCE/Dice或明确深监督。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_dsu_net.yaml](../../configs/first_break/halfmile_dsu_net.yaml)；[configs/validation/c4b_halfmile_dsu_net.yaml](../../configs/validation/c4b_halfmile_dsu_net.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出logits通道数，与输入通道独立；用于初至分割时通常单通道，推理需first_break解释而非波形反归一化。 |
| `channels` | `"array"`；单位见中文说明 | 否（可能条件必填） / [32, 64, 128, 256] | {"items": {"minimum": 1, "type": "integer"}, "maxItems": 4, "minItems": 4} | 按编码器顺序给出四级通道数；列表顺序和长度必须正确。更宽的深层特征通常显存和计算更多。 |
| `kernel_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 3 | {"minimum": 1, "not": {"multipleOf": 2}} | 正奇数卷积核边长，单位网格点；保持空间形状。核尺寸改变会造成旧权重形状不匹配。 |
| `extension_scope` | `"number"`；单位见中文说明 | 否（可能条件必填） / 4.0 | {"minimum": 0} | 蛇形卷积累计偏移的放大系数，单位作用于原始像素坐标；增大扩大可变采样范围，不等于物理米数。 |
| `pad_multiple` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 8 | {"minimum": 8, "multipleOf": 8} | 模型内部底部/右侧补零到该倍数，输出裁回原尺寸。它与数据patch补齐的结构无效区域不同，不能用来绕过loss完整标签检查。 |

## model.stunet

包含Swin窗口注意力及瓶颈膨胀卷积的初至网络；活跃stage必须满足head整除约束。输入float32[B,C,trace,time]，输出同空间主logits；target为完整二值阶跃，不做幅值归一化。推理用first_break解释得到概率/到时，训练用BCE/Dice或明确深监督。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_stunet.yaml](../../configs/first_break/halfmile_stunet.yaml)；[configs/validation/c4b_halfmile_stunet.yaml](../../configs/validation/c4b_halfmile_stunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出logits通道数，与输入通道独立；用于初至分割时通常单通道，推理需first_break解释而非波形反归一化。 |
| `embed_dim` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 96 | {"minimum": 1} | STUNet第0阶段特征宽度；每个非空stage宽度须能被其head数整除。增大改变权重和注意力成本。 |
| `patch_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 1} | 模型内部不重叠方形patch投影的边长，单位输入网格点；不是数据流水线patchify.size，二者不能混用。 |
| `depths` | `"array"`；单位见中文说明 | 否（可能条件必填） / [2, 2, 6, 2] | {"items": {"minimum": 0, "type": "integer"}, "maxItems": 4, "minItems": 4} | 四个Swin阶段的block数量，0表示空阶段。列表长度固定，修改会改变结构；活跃阶段才需要对应注意力约束。 |
| `num_heads` | `"array"`；单位见中文说明 | 否（可能条件必填） / [3, 6, 12, 24] | {"items": {"minimum": 1, "type": "integer"}, "maxItems": 4, "minItems": 4} | 各阶段注意力头数；非空阶段需要通道能整除头数。更多头并非简单保证更好效果，也不会自动扩大总通道。 |
| `window_size` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 7 | {"minimum": 1} | 注意力窗口边长，单位特征图网格点；交替block使用半窗口移位。不是数据道集切块尺寸。 |
| `mlp_ratio` | `"number"`；单位见中文说明 | 否（可能条件必填） / 4.0 | {"exclusiveMinimum": 0} | MLP中间宽度相对stage宽度的倍率；每个活跃stage须产生正整数宽度。增大主要增加前馈层计算/参数。 |
| `qkv_bias` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | 注意力query/key/value投影是否带bias；改变参数结构，已有权重须匹配。 |
| `drop_rate` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0 | {"maximum": 1, "minimum": 0} | MLP/投影Dropout概率；仅训练随机丢弃，推理关闭。与注意力权重Dropout分别控制。 |
| `attn_drop_rate` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.0 | {"maximum": 1, "minimum": 0} | 注意力权重Dropout概率；仅训练使用。不能当观测缺道比例，它不修改输入mask。 |
| `drop_path_rate` | `"number"`；单位见中文说明 | 否（可能条件必填） / 0.1 | {"exclusiveMaximum": 1, "minimum": 0} | 各层线性递增的随机深度最大概率；训练正则化参数，推理不随机丢弃整条分支。 |
| `dilations` | `"array"`；单位见中文说明 | 否（可能条件必填） / [1, 2, 4, 8] | {"items": {"minimum": 1, "type": "integer"}} | 瓶颈残差卷积的膨胀率序列，单位离散采样间隔倍数；空列表关闭这些块。改变感受范围与结构。 |

## model.hunet

主融合logits及可选side logits；return_sides=true需structured映射fused/sides，配套first_break_hunet深监督loss。输入float32[B,C,trace,time]，输出同空间主logits；target为完整二值阶跃，不做幅值归一化。推理用first_break解释得到概率/到时，训练用BCE/Dice或明确深监督。 更改结构参数须匹配新权重，历史权重strict加载。完整配置与真实使用入口见[六任务](../tasks.md)和[组件选择](../components.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/models/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/halfmile_hunet.yaml](../../configs/first_break/halfmile_hunet.yaml)；[configs/validation/c4b_halfmile_hunet.yaml](../../configs/validation/c4b_halfmile_hunet.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `in_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 网络输入通道个数，对应Tensor第二轴，不是道数。单波形通常1；使用channel_concat后须等于拼接字段的总通道数。 |
| `out_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | 输出logits通道数，与输入通道独立；用于初至分割时通常单通道，推理需first_break解释而非波形反归一化。 |
| `depth` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 4 | {"minimum": 2} | 编码层级数，启用深监督时产生depth+1个side输出。须与主/辅助输出适配器和损失依赖配合。 |
| `base_channels` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 32 | {"minimum": 1} | 第0层卷积特征宽度，单位通道；控制后续层宽度，改变会影响已有权重兼容。 |
| `return_sides` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / true | {} | true返回包含fused和sides的映射，需structured输出适配器；false仅返回主logits Tensor。推理只保存选定主结果。 |
