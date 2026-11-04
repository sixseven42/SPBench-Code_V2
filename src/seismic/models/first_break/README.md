# 初至分割网络

本目录的 `__init__.py` 拥有 `FirstBreakUNet`、`FirstBreakResUNet`、`FirstBreakAttentionUNet`；注册名分别为 `first_break_unet`、`first_break_res_unet`、`first_break_atten_unet`。只拥有网络变体，不读取标签、不计算到时、不组织数据或选择训练器。

三个类继承 common 中已经核对的对应数学，仅用 `segmentation_head` 保留旧初至权重的末层键；common 波形网络仍用 `head`。不转换 state_dict，不放宽加载。输入 BCHW 浮点 Tensor，输出同空间尺寸的 BCHW logits；初至配方为单输入/单输出通道。BN 参数与运行统计随 checkpoint 保存，推理使用 eval。输出概率、拼接、取点由共享 first_break 解释器负责，不对 logits/概率作幅值反归一化。

构造参数统一为 `in_channels=1,out_channels=1,base_channels=32,depth=4`；完整类型、默认、约束及参数表由唯一 UNET_SCHEMA 和[上级生成表](../README.md)维护。最小 `FirstBreakUNet(base_channels=2,depth=2)`；对应真实历史三模型均为 base32/depth4。训练空间至少容纳所有池化层，最深 BN 需足够元素；通道/shape 不匹配及严格加载缺键明确失败。

最小可执行配方：[smoke](../../../../examples/tutorial/first_break.yaml)；真实短训练配方：[Halfmile](../../../../configs/validation/c4a_halfmile_unet.yaml)。后者仅两次优化更新，用于流程验证。正式历史权重选择[固定协议](../../../../configs/reproduction/first_break/halfmile_unet.yaml)，普通自有权重不需要填写 SHA。

```bash
.venv/bin/python scripts/train.py examples/tutorial/first_break.yaml --runtime /path/to/runtime.yaml
.venv/bin/python scripts/infer.py /path/to/checkpoint.pt /path/to/external.h5 --runtime /path/to/infer_runtime.yaml
```

新增同数学权重头变体可复用私有 `_head_name`；数学发生变化则单独实现，不能仅凭名字复用。增加构造参数须同步唯一 schema、注册、生成表及签名测试；新增网络补旧源初始化/前向/梯度/更新及共享训练、续训、无标签新进程验证。不要增加初至专用 trainer。

来源为旧参考提交 2a8525b 的 model/first_break_picking/{unet,res_unet,atten_unet}.py，与 common 实现逐项测试等价。仅承诺选定拓扑及正式权重，不承诺所有旧入口/配置兼容。验证：

```bash
SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c4a_components.py tests/workflow/test_c4a_workflow.py
```

## C4b四种初至网络

新增文件及注册：dncnn_seg.py 的 DnCNNSeg → dncnn_seg；dsu_net.py 的 DSUNet → dsu_net；stunet.py 的 STUNet → stunet；hunet.py 的 HUNet → hunet。schema.py 拥有 DNCNN_SEG_SCHEMA、DSU_NET_SCHEMA、STUNET_SCHEMA、HUNET_MODEL_SCHEMA，完整生成参数表见[上级](../README.md)。仍只拥有nn.Module，使用普通supervised，不读取标签/来源或决定loss/评价。

- DnCNN-Seg：Conv/BN/ReLU堆叠，直接返回logits，末层含bias。既有波形DnCNN返回input−network且末层无bias，不能仅换名字复用或加载它的权重；输入输出通道可不同。保留正交初始化及BN eps=.0001/momentum=.95。
- DSU-Net：四级通道，首级两次融合水平/垂直蛇形采样与普通卷积。保持中心固定、向两侧累积offset、像素坐标clamp、grid_sample双线性/align_corners=true；模型内右/下补零到8的倍数，输出裁回输入形状。输入数据结构补齐仍由数据层独立记录。
- STUNet：内部分块投影→四级Swin→膨胀卷积瓶颈→解码，窗口/移位、位置bias及奇数尺寸补齐保留；patch_size为模型内投影尺寸，与数据patchify不同。训练Dropout/DropPath使用PyTorch RNG，eval关闭；只对有block的stage要求通道整除head并有正MLP宽度，支持零block及空dilations。
- HUNet：共享已核验的common._DoubleConv，保留编码/解码、bottleneck及每个decoder side_head、双线性上采样和融合参数。return_sides=true返回 `{fused: Tensor, sides: list[Tensor]}`，为新接口唯一变化；false仍返回fused Tensor。所有side都参与融合，默认depth4产生5个side。字典不改变参数键或数学，不缓存计算图。

四者输入 `[B,C,trace,time]` 浮点Tensor，返回同空间尺寸logits。BN统计、参数及STUNet位置索引buffer随state_dict严格保存。尺寸需满足内部池化/BN实际要求；HUNet至少2**depth，DSU/ST支持内部补齐但单样本最深1×1的BN训练仍不可执行。未知参数、非正宽度、非法kernel/shape、ST活跃stage不能整除、缺权重键均明确报错。

最小可执行配置为 configs/first_break/smoke_{dncnn_seg,dsu_net,stunet,hunet}.yaml；真实短训练为 configs/validation/c4b_halfmile_*.yaml，复用已导入Halfmile原始input/target、整炮552/69/69划分和完整549段测试。smoke用4层4宽DnCNN、[2,4,8,16] DSU、embed4 ST、2层2宽HUNet；正式历史分别17层64宽、[32,64,128,256]、embed96/[2,2,6,2]、4层32宽，不能混用。

HUNet配方声明：

```yaml
model: {name: hunet, params: {base_channels: 32, depth: 4, return_sides: true}}
model_output:
  name: structured
  params: {primary: fused, auxiliary: {sides: sides}}
loss: {name: first_break_hunet, params: {side_weight: 0.2}}
```

主/每个side都使用已有BCE Dice，side_weight逐分支相加；整轮日志仍按元素/样本充分统计量汇总，不承诺旧训练轨迹。正side_weight但不提供sides明确失败。独立推理只拼接和保存主结果，不计算loss或读取训练标签；概率不做幅值逆处理。

```bash
.venv/bin/python scripts/train.py tests/fixtures/configs/first_break/smoke_hunet.yaml --runtime /path/to/runtime.yaml
.venv/bin/python scripts/infer.py /path/to/best.pt /path/to/input-only.h5 --runtime /path/to/infer-runtime.yaml
.venv/bin/python scripts/infer.py /path/to/old-hunet-best.pt /path/to/halfmile.h5 --compatibility configs/reproduction/first_break/halfmile_hunet.yaml --runtime /path/to/replay-runtime.yaml
```

实现来源：旧2a8525b的model/first_break_picking同名文件；保留独立数学，不导入旧库。DSU的蛇形采样原注释引用[DSCNet](https://github.com/YaoleiQi/DSCNet)，按其[MIT许可](LICENSE.DSCNet)保留上游声明；许可证从上游main于本批获取，不猜旧适配代码对应的上游commit。STUNet当前旧实现自包含，不额外依赖timm/外部Swin包。

逐类扩展：新网络先核对实际权重与消费者，新增文件/唯一schema/注册/可运行配置/旧新数学和共享闭环；改多输出先通过structured明确主/辅助键，保留loss独立；变采样或注意力规则另立科学身份，不能借迁移修改已训练参数。验证：`SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/training/test_c4b_components.py tests/workflow/test_c4b_workflow.py tests/workflow/test_c4a_legacy.py`。


## Halfmile正式配方审计（2026-11-04）

七种原尺寸模型正式入口为[configs/first_break](../../../../configs/first_break/README.md#从数据到结果)，均20轮/batch64，现有训练/推理实现不变。对应旧权重strict加载，七个原拓扑短闭环及完整历史重推理证据见逐任务验收（维护资料不随本仓库分发）。此前v3全零标签参与loss、旧无初至道忽略的差异经用户确认后已在正式v4通过patch前显式标签validity解决；初至前全零patch仍参与。该规则由processing拥有，不在网络forward猜测标签或修改损失公式，见修订验收（维护资料不随本仓库分发）。
