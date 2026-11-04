# 插值普通网络

本目录拥有li2022_caunet.Li2022CAUNet、liu2022_wrdl.Liu2022WRDL、yu2022_anet.Yu2022ANet及各自数学块；schema.py拥有唯一参数定义，上级registry注册同名小写网络。模型不构造缺道、不归一化、不评价，也不拥有专用训练器。完整参数默认、类型、限制由[上级生成表](../README.md)维护。

统一构造 `build_model({"name": "li2022_caunet", "params": {"base_channels": 4, "depth": 2}})`；另两种用对应注册名。输入x、输出都是浮点 `[B,C,trace,time]`，标准实验float32单通道、预测完整clean。CAUNet/ANet接受的mask参数实际忽略，不需要按模型名称增加mask输入；缺道信息已由input的显式退化表达。

| 网络 | 数学和状态 | 尺寸边界 |
| --- | --- | --- |
| CAUNet | 每个双卷积stage后坐标注意力：分别沿H/W汇聚，BN与H-Swish后产生两轴权重；不是简单SE通道注意力。保留所有BN状态。 | 每轴至少2**depth；奇数尺寸按旧双线性插值匹配skip。训练BN还需每通道多于一个样本值。 |
| WRDL | 固定Haar DWT/IWT buffers、每通道LL/LH/HL/HH、残差瓶颈和展开卷积。共享小波模块的state_dict重复引用键照旧保留。 | reflect补到2**(层数−1)倍数后裁回；补齐大小必须小于原轴长度。显式bottleneck_channels须等于末encoder宽度，否则旧decoder不匹配，提前拒绝。 |
| ANet | stride2卷积、残差体、全位置非局部注意力和上采样。query chunking沿用原实现，不改参数；可能改变浮点计算顺序。 | 零补到2**scaling_factor倍数后裁回；instance norm没有affine/running stats，瓶颈空间元素须多于1。注意力内存随瓶颈位置数平方增长。 |

原默认与正式实验配置不同：正式CAUNet宽64/depth3；WRDL为[32,64,128,256,512]、瓶颈512/2blocks；ANet宽120、下采样2次、6残差块、不分块注意力。实际状态只由schema和权重配置决定，不按论文说明猜参数。默认初始化、参数键和数学保留，严格加载；非法schema、尺寸、瓶颈/decoder长度不匹配明确失败。模型内部pad是原拓扑操作，不等同数据层补齐标签；新SSIM损失的完整标签边界见[training](../../training/README.md)。

最小完整配方为configs/interpolation/smoke_*.yaml，真实有界配方为configs/validation/c2d_*.yaml，命令见[插值配置](../../../../configs/interpolation/README.md)。独立input-only预测复用逐patch归一化状态，先逆处理再融合；模型本身不做逆归一化或保留观测道。原历史全道预测与全道评价另由固定compat协议声明。

来源为旧参考提交2a8525bf4de3ade09f79825c08f50877028055ec的model/interpolation/{li2022_caunet,liu2022_wrdl,yu2022_anet}.py。保留Li/Liu/Yu论文出处及旧实现的假设说明；迁移的是仓库可执行实现，不宣称重新验证了论文所有结构假设。旧源无单列第三方许可头，无新增依赖。Chai U-Net按用户要求排除。

扩展网络：核对消费者及可复用块→实现数学/声明状态和轴→唯一schema/注册→旧新前向、梯度、更新和严格权重→共享训练/续训/新进程预测→有正式材料的旧权重对照。需要新增损失时独立扩展training；不要复制训练循环。

```bash
SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c2d_components.py tests/workflow/test_c2d_workflow.py tests/workflow/test_interpolation_replay.py tests/test_docs.py
```


## C3a：CFunet

park2022_cfunet.py拥有Park2022CFUNet和FourierZeroPaddingUpsample2D；注册名park2022_cfunet，唯一schema与完整生成参数表归[上级](../README.md)。来源为同一旧参考2a8525b的model/interpolation/park2022_cfunet.py，保留论文DOI及原FFT选择；两段U-Net直接复用common.UNet，不复制网络块或训练器，无新增依赖。

模型由粗U-Net→观测位置回填→二维频谱补零上采样→精修U-Net→匹配步长卷积组成。构造默认宽22、4层，详见schema。调用`build_model({"name":"park2022_cfunet","params":{"base_channels":2,"num_levels":2}})(x, mask=observed)`；x为浮点BCHW（trace/time），observed同设备、0/1（1观测），同形或单通道共享。观测零值仍必须标1；不从幅值猜mask。输入输出通道相同或单输入通道可广播，其余粗回填/精修不兼容组合拒绝。

返回字典coarse/final，均为[B,out_channels,H,W]，以及upsampled=[B,out_channels,sH,sW]。所有输出保持梯度，不保留_intermediates模型缓存、不使用attach_model；coarse已经回填观测，final没有再次回填。forward不依赖标签、优化器或阶段状态；两段BN的running buffers和全部参数键保持旧格式，strict加载。普通训练用structured adapter选择final主输出与coarse辅助输出，预测只保存final；完整配置见[插值配方](../../../../configs/interpolation/README.md)。

每轴至少2**num_levels；Fourier模式要求偶数轴、scale>=2，bilinear/nearest允许正整数scale，最终卷积stride匹配scale。原fftshift/补零/ifft取实部及不同norm的幅值系数保持；不开启fftshift的原消融也保留，不改成另一频谱插值算法。训练BN仍需每通道多于一个值。mask缺失、非二值、形状/设备不符及无效尺寸明确拒绝；完整标签边界由loss负责，不用数据补齐静默绕过。

新外部数据提供input与observed，不提供target也能预测；归一化只作用于波形，mask保持0/1。逐patch逆归一化后融合，模型内部不处理原幅值恢复。固定历史协议的旧幅值阈值mask只在compat显式派生，不作为普通模型的缺省规则。数学/初始化/state键兼容，旧可选mask、return_intermediates开关和隐式缓存接口不直接兼容。

新增类似多输出网络：声明输入mask和主/辅助输出→唯一schema/注册→structured adapter→loss明确依赖辅助结果→验证所有梯度及独立主预测；仍复用普通trainer。验证：`SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c3a_cfunet.py tests/workflow/test_c3a_workflow.py tests/workflow/test_c3a_replay.py`。
