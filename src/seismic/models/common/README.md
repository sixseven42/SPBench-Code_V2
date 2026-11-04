# 共享网络实现

unet.py 拥有 UNet(in_channels=1,out_channels=1,base_channels=32,depth=4)；dncnn.py 拥有 DnCNN(in_channels=1,out_channels=1,depth=17,base_channels=64,kernel_size=3)。所有参数均为整数且可选，完整约束/效果/生成表见 [上级模型文档](../README.md)，schema 与构造器默认由 tests/test_docs.py 对照。

只拥有可复用 nn.Module，不读数据、不注册任务流程、不选择训练器。输入/输出 BCHW float Tensor；U-Net 按层下采样再上采样，DnCNN 返回残差重建。状态为标准 PyTorch state_dict（含 BatchNorm running buffers）；eval() 冻结 BN 统计，checkpoint 严格加载。

最小 `UNet(base_channels=2,depth=2)`；真实 `DnCNN(in_channels=1,out_channels=1,depth=17,base_channels=64,kernel_size=3)`。均通过模型注册器在实验配置中选择，例子和 train/predict 命令见上级。维数/深度/通道不兼容会明确报错，不能用 strict=False 掩盖。

新增参数同步模型构造、上级 schema/表/签名测试；新增共享网络放本目录、注册后运行真实优化器更新和恢复测试，不加入训练算法。任务特有拓扑不为形式统一塞进 common。来源及引用见上级，旧参数键保留；不承诺所有旧模型已迁入。

验证：`.venv/bin/python -m pytest -q tests/training/test_loading_models.py tests/workflow/test_characterization.py tests/test_docs.py`。

## C1实现与来源

res_unet.py中的UNet导出别名ResUNet；atten_unet.py中的UNet导出别名AttentionUNet；unet_plusplus.py导出UNetPlusPlus。三个构造签名均为`(in_channels=1,out_channels=1,base_channels=32,depth=4)`，参数约束/完整表由[上级schema文档](../README.md)拥有。输入输出BCHW浮点Tensor、含BN状态，纯网络forward；噪声相减和逆处理归推理组件。Attention/UNet++复用unet._DoubleConv，ResUNet的残差块单独保留。

最小`ResUNet(base_channels=2,depth=2)`；真实结构例`UNetPlusPlus(in_channels=1,out_channels=1,base_channels=32,depth=4)`。对应注册名/可运行CLI/来源/失败和扩展步骤见上级C1段落；本机有界真实验证使用base2/depth2，不冒称上述完整宽深训练效果。新组件必须保留有效shape与状态严格加载，不匹配参数/缺键报错。UNet++保留[MIT许可](LICENSE.segmentation_models_pytorch)，由pyproject包数据配置随分发携带。

验证：tests/training/test_c1_components.py覆盖旧新depth2/3/4、单/双通道、规则/奇数空间尺寸的精确数值及梯度/优化更新；tests/workflow/test_c1_workflow.py覆盖真实训练、续训、原test和无源新进程预测。初至segmentation_head同名变体未包含在本目录本批迁移中。

## Enhanced Attention U-Net

`enhanced_unet.py` 拥有 `EnhancedAttentionUNet(in_channels=1,out_channels=1,base_channels=32,depth=4)`，上级注册名 enhanced_atten_unet，共用 UNET_SCHEMA。完整参数表、约束、配置和验证见[上级文档](../README.md)。只拥有网络，AFM 归 training.losses。残差块没有末端ReLU，attention gate也不同于既有Attention UNet，保持独立数学及state_dict键。

输入/输出float BCHW，标准trace/time轴；返回直接预测，不内部相减。BN状态随checkpoint严格保存；正常eval冻结运行统计。最小2宽/2深，真实历史32宽/4深；两轴至少2**depth且训练最深BN需足够元素，通道/空间/缺键错误明确失败。推理反归一化和噪声相减由共享解释器负责。来源为旧2a8525b的common/enhanced_unet.py，旧ground_roll目录同名文件仅转发而不复制。

新增参数同步唯一schema、构造器、上级生成表及旧新数学和共享闭环测试；不得将AFM训练规则塞入forward。验证：`SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c2b_components.py tests/workflow/test_c2b_workflow.py`。

C4a补充：三种 U-Net 的私有 `_head_name` 默认 head；first_break 子类仅覆盖为 segmentation_head。默认初始化/运算/state_dict 不变，历史波形回归与 C4a 独立旧源测试共同覆盖。原 C1 的“未包含”描述是当时范围，初至变体现在由 [first_break](../first_break/README.md) 拥有。
