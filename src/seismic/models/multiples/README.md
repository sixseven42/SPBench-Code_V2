# 多次波普通网络

本目录拥有 `dnndat.DNNDAT`、`sagan.SAGAN` 及其局部数学块；`schema.py` 是参数唯一来源，上级 registry 注册 `dnndat`、`sagan`。不加载数据、不归一化、不解释噪声、不实现判别器或交替优化。两者通过现有普通监督训练器、模型适配和独立预测执行。

公共构造 `build_model({"name": "dnndat", "params": {}})` 或 `build_model({"name": "sagan", "params": {"base_channels": 8}})`；输入 `x`、输出均为浮点 `[B,C,trace,time]`，标准配方 float32 单通道，空间大小保持。输入输出通道由各自参数指定，输出含义由配方声明。完整参数、默认和约束由[上级生成表](../README.md)校验。

| 实现 | 结构与状态 |
| --- | --- |
| DNNDAT | 固定32→1024宽度、28卷积、4次池化、4次上采样；无base_channels参数。偶数核显式不对称same padding；上采样先放大2倍，再按skip尺寸调整。conv12/15之后Dropout2d仅在train生效，eval关闭；tanh默认输出。 |
| SAGAN | 五层U-Net编码器、四次池化、反卷积解码、瓶颈自注意力。gamma初始0，query/key/value及gamma均为可训练参数。默认norm=none；batch保留BN运行状态；instance有affine但不保存运行统计。仅监督生成器，与GAN训练策略分开。 |

四次池化要求两空间轴至少16；instance要求瓶颈空间元素多于1，batch训练要求每通道有多于1个样本值。奇数形状保留旧插值顺序。SAGAN注意力空间复杂度随瓶颈位置数的平方增长；不是全炮任意大小无成本推理。非法schema/尺寸会报错，state_dict必须strict加载，不能通过缺键或缩小DNNDAT宽度适配正式权重。标准train/eval/state_dict行为沿用PyTorch。

历史真实结构：DNNDAT为单通道、dropout=.5、nearest、tanh；SAGAN为单通道、base_channels=64、norm=none、identity。网络仅给出直接预测；本批配方监督噪声，普通推理先逆变换预测噪声，再从原幅值input相减，最后在独立clean参考上评价。新输入没有target也能预测；归一化状态由处理流水线拥有，模型本身不做逆处理。旧SAGAN完整仿射噪声标签的评价和恢复见[历史协议](../../compat/README.md)。

小数据短流程例子见 [SAGAN 测试夹具](../../../../tests/fixtures/configs/multiples/smoke_sagan.yaml)。真实数据有界流程见 [DNNDAT](../../../../configs/validation/c2c_dnndat.yaml) 和 [SAGAN](../../../../configs/validation/c2c_sagan.yaml)，只运行少量批次，不是完整训练预算。数据、运行命令与扩展配方见[多次波配置](../../../../configs/multiples/README.md)。新增网络先检查已有块/消费者→添加实现及唯一schema/注册→明确输出/状态/尺寸→测试前向、梯度、更新、严格权重→共享训练/续训/无训练来源推理。不能因名字有GAN就添加独立训练循环。

来源：只读旧源提交 `2a8525bf4de3ade09f79825c08f50877028055ec` 中 model/multiples_attenuation/{dnndat,sagan}.py；保留Wang et al. (2022)和Tao et al. (2022)实现的数学与参数键，移除旧注册器，SAGAN不迁入未使用判别器，增加明确空间尺寸错误。旧文件无单列许可头/独立第三方库依赖；未新增第三方代码包。

验证命令：

```bash
SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c2c_components.py tests/workflow/test_c2c_workflow.py tests/workflow/test_multiples_replay.py tests/test_docs.py
```
