# 面波普通网络

本目录只拥有 `sanet.SANet`、`dfb_cnn.DFBCNN`、`physics_dnn.PhysicsConstrainedDNN` 的网络数学；`schema.py` 拥有三个参数 schema，注册在上级 registry.py。没有专用训练器、数据加载或评价实现。Enhanced 的实际共享实现归 common/enhanced_unet.py，不复制旧任务目录的转发包装。

公共注册名为 `sanet`、`dfb_cnn`、`physics_dnn`；构造统一使用 `build_model({"name": ..., "params": ...})`。完整参数、类型、默认、限制及效果由[上级生成参数表](../README.md)维护。三个 forward 都接 `x`，输入与输出是 `[B,C,trace,time]` 浮点 Tensor，标准配置为 float32 单通道。输出是直接网络预测；本批配方监督噪声并由推理解释器恢复噪声后相减，模型不做幅值反归一化。不能仅凭网络名称推断其他实验的监督含义。

| 实现 | 状态与边界 |
| --- | --- |
| SANet | 多核分支→融合→软注意力→残差块。保留 BN 状态及键；有 block 时每分支至少一个通道，核为正奇数；零 block 可绕过分支。 |
| DFB-CNN | 固定 Gaussian kernel buffer、RT grid_sample、双 CNN 及可学习 gain。输入输出通道相同，两空间轴及有效速度格点数至少为2。norm_low/high 的 track_running_stats=false，**eval 也依赖同批样本**；其他 BN 仍有运行统计。批大小及组成改变可以改变预测。 |
| Physics DNN | 坐标网格在模型内部产生；空间、频谱、历史 Hilbert 命名分支可独立关掉。频谱权重在构造时分配 `[1,1,H,W//2+1]`，优化器能看见；输入异形时插值权重，不重建参数。无外部几何/联合优化生命周期。 |

旧消费者实际传入 `[trace,time]`，本次保留原轴序与运算。DFB 的 RT 系数未使用真实 dt/dx，不声称物理坐标标定；Physics 的 Hilbert 命名分支实际为沿 dim=-2 的 rFFT→通道缩放→irFFT，没有实现解析包络。原注释与这些实际行为的区别在此明确，不将“科学修正”混入迁移。Physics DNN 与暂缓的 Physics UNet/physics_joint 是不同实现。

最小例子：

```python
from seismic.models import build_model
model = build_model({"name": "sanet", "params": {"base_channels": 4, "num_blocks": 2}})
```

真实历史 SANet 结构为 in_channels=out_channels=1、base_channels=32、num_blocks=8、kernel_sizes=[3,5,7]。本批小配方 `configs/ground_roll/smoke_*.yaml` 和真实数据有界配方 `configs/validation/c2b_*.yaml` 使用共享 train/test/predict。默认 DFB/Physics 构造参数见生成表，不等同正式历史权重存在。每份配方的来源、命令和输入字段见[面波配置](../../../../configs/ground_roll/README.md)。

无合法通道/核/空间尺寸、非有限输入或权重缺键时失败，不猜参数、不使用 strict=False。标准 train()/eval() 与 state_dict 使用 PyTorch 规则；DFB 的上述两层为显式例外。独立推理无须目标标签；缺标签限制属于训练损失，而不是网络。

扩展网络先检查可复用块与消费者→在此添加任务拓扑→唯一 schema/上级注册→说明输出、状态、轴及批依赖→旧新前向/梯度/更新对照→共享训练续训与无源推理。新增参数同时覆盖默认、合法与拒绝测试并更新生成表。改变 RT/Hilbert 科学含义或参数键需另立身份，不静默覆盖已训练权重。

来源：只读旧源提交 `2a8525bf4de3ade09f79825c08f50877028055ec` 的 model/ground_roll_attenuation/{sanet,dfb_cnn,physics_dnn}.py；保留原论文引用和可执行数学，去旧 registry 装饰器，补明确失败校验。验证：

```bash
SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c2b_components.py tests/workflow/test_c2b_workflow.py tests/test_docs.py
```
