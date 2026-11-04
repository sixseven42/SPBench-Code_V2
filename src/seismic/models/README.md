# 普通网络注册与构造

registry.py 拥有 REGISTRY、build_model(block)、resolve_model(block)；block 必填且恰为 name/params。common/ 仅实现网络。模型不读 HDF5、不拟合处理状态、不选设备或训练器。普通端到端网络通过同一监督循环使用。

<!-- BEGIN GENERATED PARAMETERS -->
### U-Net / ResUNet / Attention UNet / UNet++ / Enhanced

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output channels. |
| `base_channels` | "integer" | no | 32 | {"minimum": 1} | First encoder width. |
| `depth` | "integer" | no | 4 | {"minimum": 2} | Encoder/pooling depth. |

### DnCNN

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input channels; equals output for residual reconstruction. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output channels; equals input. |
| `depth` | "integer" | no | 17 | {"minimum": 2} | Convolution depth. |
| `base_channels` | "integer" | no | 64 | {"minimum": 1} | Hidden channel width. |
| `kernel_size` | "integer" | no | 3 | {"minimum": 1, "not": {"multipleOf": 2}} | Odd kernel preserving spatial shape. |

### FBResNet

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input channels; must equal output channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output channels; must equal input channels. |
| `num_residual_blocks` | "integer" | no | 8 | {"minimum": 1} | Number of residual backbone blocks. |
| `base_channels` | "integer" | no | 64 | {"minimum": 1} | Backbone hidden width. |
| `kernel_size` | "integer" | no | 3 | {"minimum": 1, "not": {"multipleOf": 2}} | Odd convolution kernel preserving shape. |
| `edge_cnn_layers` | "integer" | no | 3 | {"minimum": 1} | CNN edge depth around the residual blocks. |
| `feedback_lambda` | "number" | no | 0.5 | {"maximum": 1, "minimum": 0} | Convex update weight on the current input. |
| `feedback_threshold` | "number" | no | 0.1 | {"exclusiveMinimum": 0} | Stopping energy relative to the initial residual energy, per sample. |
| `max_feedback_iters` | "integer" | no | 20 | {"minimum": 1} | Maximum core evaluations when feedback is enabled. |
| `use_feedback` | "boolean" | no | false | {} | Enable feedback during evaluation. |
| `training_feedback` | "boolean" | no | false | {} | Also enable feedback during training; requires use_feedback. |

### FFCNN

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output waveform channels. |
| `depth` | "integer" | no | 17 | {"minimum": 2} | Low-resolution convolution depth. |
| `base_channels` | "integer" | no | 64 | {"minimum": 1} | Low-resolution hidden width. |
| `kernel_size` | "integer" | no | 3 | {"minimum": 1, "not": {"multipleOf": 2}} | Odd convolution kernel preserving shape. |
| `noise_level` | "number" | no | 0.1 | {"minimum": 0} | Constant model-side conditioning map in the input amplitude domain; not SNR in dB. |
| `downscale` | "integer" | no | 2 | {"minimum": 1} | Pixel-unshuffle/shuffle spatial factor. |
| `pad_to_even` | "boolean" | no | true | {} | Replicate bottom/right edges to multiples of downscale, then crop; false requires divisible sizes. |

### SCRN

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_nc` | "integer" | no | 1 | {"minimum": 1} | Input and output waveform channels. |
| `config` | ["array", "null"] | no | null | {"maxItems": 5, "minItems": 5} | Five stage block counts; null means [1,1,1,1,1]. Zero-block stages are supported. |
| `dim` | "integer" | no | 64 | {"minimum": 1} | Hidden width; must be a multiple of 64 when attention blocks are present. |
| `drop_path_rate` | "number" | no | 0.0 | {"maximum": 1, "minimum": 0} | Linearly scheduled training-only stochastic-depth probability. |
| `input_resolution` | "integer" | no | 128 | {"minimum": 1} | Configured resolution deciding shifted-window use; <=8 disables shifts, not a resize operation. |

### SANet

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output channels; DFB and Physics DNN require equality with input. |
| `base_channels` | "integer" | no | 32 | {"minimum": 1} | Hidden width; with blocks, at least the number of branches. |
| `num_blocks` | "integer" | no | 8 | {"minimum": 0} | Multi-branch attention block count; zero bypasses branches. |
| `kernel_sizes` | ["array", "null"] | no | null | {} | Null selects [3,5,7]; active blocks require a nonempty list of positive odd kernels. |

### DFB-CNN

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output channels; DFB and Physics DNN require equality with input. |
| `lowpass_sigma` | "number" | no | 1.5 | {"exclusiveMinimum": 0} | Gaussian filter sigma in pixels. |
| `v_max` | "number" | no | 3200.0 | {"exclusiveMinimum": 0} | Retained RT grid coefficient; does not consume physical dt/dx metadata. |
| `n_velocities` | "integer" | no | 0 | {"not": {"const": 1}} | Positive bin count >=2 capped at input width; <=0 uses min(9999,width). |
| `cnn1_kernel_size` | "integer" | no | 5 | {"minimum": 1, "not": {"multipleOf": 2}} | Low-frequency CNN odd kernel. |
| `cnn1_depth` | "integer" | no | 9 | {"minimum": 2} | Low-frequency CNN convolution depth. |
| `cnn1_base_channels` | "integer" | no | 100 | {"minimum": 1} | Low-frequency CNN hidden width. |
| `cnn2_kernel_size` | "integer" | no | 3 | {"minimum": 1, "not": {"multipleOf": 2}} | High-frequency CNN odd kernel. |
| `cnn2_depth` | "integer" | no | 5 | {"minimum": 2} | High-frequency CNN convolution depth. |
| `cnn2_base_channels` | "integer" | no | 64 | {"minimum": 1} | High-frequency CNN hidden width. |

### Physics DNN

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output channels; DFB and Physics DNN require equality with input. |
| `n_channels` | "integer" | no | 64 | {"minimum": 1} | Internal feature width. |
| `n_mpic_blocks` | "integer" | no | 6 | {"minimum": 0} | Residual modality block count. |
| `spatial_kernel_size` | "integer" | no | 5 | {} | Positive odd kernel when spatial blocks are active. |
| `use_spatial` | "boolean" | no | true | {} | Enable spatial convolutions. |
| `use_frequency` | "boolean" | no | true | {} | Enable radial FFT gate and eagerly allocated per-bin weights. |
| `use_hilbert` | "boolean" | no | true | {} | Retain the historical dim=-2 rFFT/scale/irFFT branch; not an analytic envelope. |
| `freq_init_center` | "number" | no | 0.15 | {} | Gate initialization; active frequency blocks require 0 < value <= 1. |
| `freq_init_sigma` | "number" | no | 0.05 | {} | Gate width initialization; active frequency blocks require 0 < value <= 1. |
| `input_size` | "array" | no | [256, 128] | {"maxItems": 2, "minItems": 2} | Canonical H,W for frequency parameters; runtime sizes interpolate weights, not inputs. |

### DNNDAT

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Direct prediction channels; meaning belongs to the experiment. |
| `dropout` | "number" | no | 0.5 | {"exclusiveMaximum": 1, "minimum": 0} | Training-only Dropout2d after convolutions 12 and 15; zero disables it. |
| `upsample_mode` | "string" | no | "nearest" | {"enum": ["nearest", "bilinear"]} | Factor-two upsampling followed by skip-size correction. |
| `final_activation` | "string" | no | "tanh" | {"enum": ["tanh", "identity"]} | Activation after convolution 28. |

### SAGAN

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Direct prediction channels; meaning belongs to the experiment. |
| `base_channels` | "integer" | no | 64 | {"minimum": 1} | First encoder width; bottleneck width is 16 times this value. |
| `norm` | "string" | no | "none" | {"enum": ["none", "batch", "instance"]} | Convolution normalization; instance requires more than one bottleneck spatial element. |
| `final_activation` | "string" | no | "identity" | {"enum": ["identity", "tanh"]} | Activation after output head. |

### CAUNet

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Direct prediction channels. |
| `base_channels` | "integer" | no | 32 | {"minimum": 1} | First encoder width. |
| `depth` | "integer" | no | 3 | {"minimum": 2} | Number of pooling stages; spatial axes must be >= 2**depth. |
| `ca_reduction_ratio` | "integer" | no | 16 | {"minimum": 1} | Coordinate-attention channel reduction; reduced width is at least one. |
| `kernel_size` | "integer" | no | 3 | {"minimum": 1, "not": {"multipleOf": 2}} | Positive odd convolution kernel. |

### WRDL

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Direct prediction channels. |
| `encoder_channels` | "array" | no | [32, 64, 128, 256, 512] | {"minItems": 2} | Stem and successive wavelet encoder widths. |
| `bottleneck_channels` | ["integer", "null"] | no | null | {"minimum": 1} | Null selects last encoder width; explicit value must equal that width for the retained decoder. |
| `bottleneck_blocks` | "integer" | no | 2 | {"minimum": 0} | Number of bottleneck residual blocks; zero bypasses them. |
| `bottleneck_ratio` | "integer" | no | 4 | {"minimum": 1} | Residual hidden-channel reduction, floored at one channel. |
| `wavelet` | "string" | no | "haar" | {"enum": ["haar"]} | Fixed orthonormal Haar buffers. |
| `subband_order` | "string" | no | "ll_lh_hl_hh" | {"enum": ["ll_lh_hl_hh"]} | Four subbands within each channel group. |
| `output_activation` | "string" | no | "none" | {"enum": ["none", "sigmoid", "tanh"]} | Final prediction activation. |

### ANet

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Direct prediction channels. |
| `base_channels` | "integer" | no | 64 | {"minimum": 1} | First stride-two convolution width. |
| `scaling_factor` | "integer" | no | 2 | {"minimum": 1} | Number of stride-two downsampling stages, not a resize multiplier. |
| `num_residual_blocks` | "integer" | no | 6 | {"minimum": 1} | Residual body block count. |
| `kernel_size` | "integer" | no | 3 | {"minimum": 1, "not": {"multipleOf": 2}} | Positive odd convolution kernel. |
| `attention_channels` | ["integer", "null"] | no | null | {"minimum": 1} | Null uses the full body width for query/key projections. |
| `attention_scaling` | "string" | no | "none" | {"enum": ["none", "sqrt_channel"]} | Attention-logit scaling. |
| `upsample_mode` | "string" | no | "nearest_conv" | {"enum": ["nearest_conv", "transposed"]} | Decoder upsampling implementation. |
| `activation` | "string" | no | "relu" | {"enum": ["relu", "leaky_relu", "none"]} | Internal convolution activation. |
| `norm` | "string" | no | "batch" | {"enum": ["batch", "instance", "none"]} | Internal normalization; instance has no affine or running state. |
| `conv_bias` | "boolean" | no | true | {} | Bias in body convolutions; final and attention convolutions retain biases. |
| `post_add_activation` | "boolean" | no | true | {} | Apply activation after residual addition. |
| `attention_query_chunk_size` | ["integer", "null"] | no | null | {"minimum": 1} | Optional query chunking; does not alter parameters, but floating-point ordering may differ. |
| `decoder_channels` | ["array", "null"] | no | null | {"minItems": 1} | Null halves body width each stage; explicit length must equal scaling_factor. |

### CFunet

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input waveform channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Direct prediction channels. |
| `base_channels` | "integer" | no | 22 | {"minimum": 1} | First encoder width of both U-Nets. |
| `num_levels` | "integer" | no | 4 | {"minimum": 2} | Pooling stages; each axis must be >= 2**num_levels. |
| `upsample_mode` | "string" | no | "fourier_zero_padding" | {"enum": ["fourier_zero_padding", "bilinear", "nearest"]} | Coarse-to-refine upsampling; Fourier requires even spatial axes. |
| `upsampler_scale_factor` | "integer" | no | 2 | {"minimum": 1} | Both-axis enlargement and matching final convolution stride; Fourier requires >= 2. |
| `use_fftshift` | "boolean" | no | true | {} | Center Fourier spectrum before symmetric zero padding. |
| `fft_norm` | "string" | no | "backward" | {"enum": ["backward", "ortho", "forward"]} | FFT/IFFT normalization in the upsampler. |
| `amplitude_correction` | "string" | no | "scale" | {"enum": ["scale", "none"]} | Apply retained FFT-dependent amplitude correction. |

### First-break DnCNN-Seg

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output logit channels; independent of input channels. |
| `depth` | "integer" | no | 17 | {"minimum": 2} | Number of convolution layers. |
| `base_channels` | "integer" | no | 64 | {"minimum": 1} | Hidden convolution width. |
| `kernel_size` | "integer" | no | 3 | {"minimum": 1, "not": {"multipleOf": 2}} | Positive odd convolution kernel size. |

### First-break DSU-Net

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output logit channels; independent of input channels. |
| `channels` | "array" | no | [32, 64, 128, 256] | {"maxItems": 4, "minItems": 4} | Four encoder widths in order. |
| `kernel_size` | "integer" | no | 3 | {"minimum": 1, "not": {"multipleOf": 2}} | Positive odd convolution kernel size. |
| `extension_scope` | "number" | no | 4.0 | {"minimum": 0} | Multiplier of accumulated snake offsets in raw pixel coordinates. |
| `pad_multiple` | "integer" | no | 8 | {"minimum": 8, "multipleOf": 8} | Bottom/right zero-padding multiple; output is cropped to input size. |

### First-break STUNet

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output logit channels; independent of input channels. |
| `embed_dim` | "integer" | no | 96 | {"minimum": 1} | Stage-zero width; nonempty stages must divide evenly into their heads. |
| `patch_size` | "integer" | no | 4 | {"minimum": 1} | Internal nonoverlapping square patch projection size, unrelated to dataset windows. |
| `depths` | "array" | no | [2, 2, 6, 2] | {"maxItems": 4, "minItems": 4} | Swin blocks in four stages; zero blocks are supported. |
| `num_heads` | "array" | no | [3, 6, 12, 24] | {"maxItems": 4, "minItems": 4} | Attention heads for each nonempty stage. |
| `window_size` | "integer" | no | 7 | {"minimum": 1} | Attention window width; alternate blocks use half-window shifts. |
| `mlp_ratio` | "number" | no | 4.0 | {"exclusiveMinimum": 0} | MLP hidden-width multiplier; each active stage must have positive integer width. |
| `qkv_bias` | "boolean" | no | true | {} | Include attention projection bias. |
| `drop_rate` | "number" | no | 0.0 | {"maximum": 1, "minimum": 0} | MLP/projection dropout probability. |
| `attn_drop_rate` | "number" | no | 0.0 | {"maximum": 1, "minimum": 0} | Attention dropout probability. |
| `drop_path_rate` | "number" | no | 0.1 | {"exclusiveMaximum": 1, "minimum": 0} | Maximum linearly spaced stochastic-depth probability. |
| `dilations` | "array" | no | [1, 2, 4, 8] | {} | Bottleneck residual convolution dilation sequence; empty disables these blocks. |

### First-break HUNet

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `in_channels` | "integer" | no | 1 | {"minimum": 1} | Input channels. |
| `out_channels` | "integer" | no | 1 | {"minimum": 1} | Output logit channels; independent of input channels. |
| `depth` | "integer" | no | 4 | {"minimum": 2} | Encoder levels; returns depth+1 side outputs when enabled. |
| `base_channels` | "integer" | no | 32 | {"minimum": 1} | Stage-zero convolution width. |
| `return_sides` | "boolean" | no | true | {} | Return a fused/sides mapping for deep supervision; false returns only fused logits. |
<!-- END GENERATED PARAMETERS -->

U-Net 输入/输出 `[B,C,H,W]`，pooling 深度要求有足够空间，训练 BatchNorm 的最深层还需足够 batch×空间元素；错误不会以隐式广播修复。DnCNN 要求 in_channels=out_channels，forward 已是 x-net(x)，不能再次相减当默认后处理。输出 clean/noise 等科学含义由任务监督及恢复声明，不由网络名猜测。

```python
from seismic.models import build_model
model = build_model({"name":"unet", "params":{"base_channels":2, "depth":2}})
```

真实配方可用 `{"name":"unet","params":{"in_channels":1,"out_channels":1,"base_channels":32,"depth":4}}`；它只描述网络，不等于旧实验已复现。DnCNN 可换成 depth=17/base_channels=64。当前最小train/predict示例在examples/tutorial/experiment.yaml；DnCNN正式实验在configs/random_noise/segc3_dncnn.yaml，小数据换网络示例见中文教程。

新增普通网络：在所属包写 nn.Module/构造器→定义唯一参数 schema→REGISTRY.register("model", name, schema, constructor)→提供声明的 model_input/model_output 适配→配置及参数表→真训练/严格重载/独立推理测试。新增参数必须实际传入构造器并校验文档与签名默认。无需修改训练循环或加任务白名单。多输入字段由 adapter 映射；结构化输出可选key或structured；辅助损失按共享训练合同声明依赖，具体网络仍需逐项迁移验收。

## 网络输入接入约定

当前规则波形批次为`[B,C,trace,time]`。`model_input.field_mapping`将已有字段按关键字传入forward，`channel_concat`按配置顺序拼通道；二者不生成数据或改变mask含义。单输入配置为`{name: field_mapping, params: {fields: {x: input}}}`；对于自行注册且签名为`forward(x, observed)`的模型，配置可用`{name: field_mapping, params: {fields: {x: input, observed: observed}}}`。后一个例子只说明现有映射接口，不表示当前U-Net/DnCNN接收该参数。

observed统一为1已观测、0缺失。需要相反含义的具体模型在自身forward内计算`missing = 1 - observed`（当前标准batch的该字段是float32），不得原地修改传入字段，也不根据`x == 0`猜测缺失。已有channel_concat直接拼接配置字段，没有invert_mask参数；需要反向mask通道时，模型内部完成转换和所需拼接。归一化继续使用原observed。

普通模型的token化、频域运算和内部轴变换由模型实现负责；明确输入尺寸约束，输出恢复为约定的道/时间位置。若模型需要当前batch未提供的坐标等数据，不能靠字段映射凭空生成，须另审数据合同。训练和独立推理使用相同forward路径。旧权重接入还需比较进入原网络的数值、轴序、mask极性和通道顺序，严格加载及闭环对照不能由接口可调用代替。

复用旧库 model/common/unet.py、dncnn.py，固定提交 2a8525bf4de3ade09f79825c08f50877028055ec；仅删除旧注册装饰器/导入，结构、初始化及 state_dict 键不变。来源 U-Net: Ronneberger et al. 2015；DnCNN: Zhang et al. 2017。权重以 strict=True 加载；任意旧容器不自动兼容，已有选定历史五键容器读取见[compat](../compat/README.md)。

验证：`.venv/bin/python -m pytest -q tests/training/test_loading_models.py tests/workflow/test_workflow.py tests/test_docs.py`；显式 SEISMIC_REFERENCE_ROOT 后 tests/workflow/test_characterization.py 精确比较旧新参数键/初始化/forward。没有 GPU 数值等价声明。


独立多输入验收：`tests/training/test_model_input_contract.py`以测试专用MaskModel实现`forward(wave, *, observed)`并在内部取反，在gather/global两范围完成训练、严格重载与新进程无标签预测。此为现有扩展机制的证据，非新增公开网络。自定义注册代码必须在每个执行进程显式导入；checkpoint只保存组件身份、配置和state_dict，不保存可执行模型代码。完整配置片段见[训练模块](../training/README.md#三种网络输入配置)。


共享训练现支持主预测与具名辅助输出：model_output.structured显式映射主预测键及auxiliary角色，详见[训练合同](../training/README.md#共享前向与损失合同2026-11-02)。普通Tensor网络无需改变；模型内部产生的侧输出保留梯度，并显式返回本次forward结果。现有key仍只选择主输出，需要深监督时不能用key丢弃侧分支。HUNet损失接入不表示该网络已迁移；自定义注册在每个进程仍须显式导入。

## C1共享波形网络

新增注册名`res_unet`、`atten_unet`、`unet_plusplus`，分别由common/res_unet.py、atten_unet.py、unet_plusplus.py拥有。三个网络与unet共用上表同一参数schema：in_channels/out_channels/base_channels/depth，默认1/1/32/4；无新增隐藏参数。公共构造别名为`ResUNet`、`AttentionUNet`、`UNetPlusPlus`。输入浮点`[B,C,trace,time]`，输出`[B,out_channels,trace,time]`，无辅助输出、无内部clean/noise后处理；含义由监督和解释组件声明。

ResUNet保留残差卷积块和投影shortcut；Attention UNet保留additive skip gate及旧`max(c//2,8)`中间宽度；UNet++保留nested dense skip的节点及拼接顺序。Attention UNet/UNet++复用unet.py已有的相同_DoubleConv；网络层级、初始化顺序、state_dict键保持旧实现。空间尺寸需经depth次pooling仍非空，奇数尺寸用原bilinear/align_corners=False对齐；训练BatchNorm仍要求batch×最深层空间元素大于1。无自动改变depth或缩小网络的fallback。

最小例子：

```python
from seismic.models import build_model
model = build_model({"name":"res_unet", "params":{"base_channels":2, "depth":2}})
```

完整小配方为tests/fixtures/configs/random_noise/smoke_res_unet_l1.yaml、smoke_atten_unet_l1.yaml、smoke_unet_plusplus_l1.yaml；实际201道集全测试实例见[验证配置](../../../configs/validation/README.md)。每个新模型仅替换model块，L1通过loss块独立选择，MSE等合法组合也可使用。所有训练/测试命令仍复用原入口。

源码依据为旧库固定提交2a8525bf4de3ade09f79825c08f50877028055ec的model/common三个同名文件；仅去旧注册装饰器/导入并复用已有相同卷积块。UNet++原文件注明Zhou等TMI2019及segmentation_models.pytorch的MIT来源；许可全文保存在[common/LICENSE.segmentation_models_pytorch](common/LICENSE.segmentation_models_pytorch)，并随包分发，许可文本取自[上游v0.3.3](https://github.com/qubvel-org/segmentation_models.pytorch/blob/v0.3.3/LICENSE)，不据此推断旧算法对应上游具体版本。其他两个模型沿用用户旧库实现，不宣称论文所有变体均已实现。

兼容边界：匹配结构的旧common模型state_dict可严格加载，测试核对键/初始化/forward/输入与参数梯度/一次Adam更新/BN状态。旧初至同名ResUNet/Attention UNet使用segmentation_head，是后续C4变体；不把其权重当作本批head网络兼容。旧checkpoint容器、任务脚本和全部历史实验协议不在本批翻译范围。

扩展新变体仍遵循“构造器→唯一schema→注册→配置→旧新数值与执行闭环”，不按任务复制网络。新增依赖或多输出要显式配置相应adapter/loss。验证：`SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/training/test_c1_components.py tests/workflow/test_c1_workflow.py tests/test_docs.py`；旧新相同CPU运算序列用逐位比较，不推断GPU等价或历史指标已复现。

## C2a：普通去噪网络

`common/fbresnet.py`拥有FBResNet/FBResNetCore/FBResidualBlock，`common/ffcnn.py`拥有FFCNN，`common/scrn.py`拥有SCRN及内部窗口/卷积块；注册名为`fbresnet`、`ffcnn`、`SCRN`（大小写明确）。参数全部见上述schema表，无任务名称白名单。前两类可从common导入；SCRN通过build_model或common.scrn.SCRN构造。模型只接收浮点`[B,C,trace,time]`，返回同空间尺寸Tensor；没有额外损失、优化状态机、数据统计或外部几何输入。

- FBResNet：in/out通道必须相等；骨干先预测残差，forward内部返回`x-net(x)`，不能默认再减一次。BN保留eps=1e-4/momentum=0.95和旧初始化。use_feedback默认false；开启后eval执行反馈，training_feedback=true才在train也执行，且要求use_feedback=true。更新为`output*(1-lambda)+current*lambda`，每个样本按相对初始残差能量阈值停止，最多max_feedback_iters次core调用；停止判断detach，计算路径保留梯度。阈值须正，lambda在[0,1]，层数正、kernel为正奇数。评估时的逐样本停止不表示训练BatchNorm不依赖同批其他样本。
- FFCNN：pixel_unshuffle→拼接固定noise_level通道→卷积→pixel_shuffle，最后裁回原尺寸；直接输出波形，不额外相减。noise_level是**网络输入幅值域内的固定条件值**，不是dB、自动噪声估计或从add_noise读取的参数。pad_to_even这个旧参数名实际表示按任意downscale正整数补齐，使用右侧/底部replicate；false时尺寸不能整除则报错。输入/输出通道可不同，普通单波形解释仍要求输出1通道。
- SCRN：forward参数名保持`x0`，配置用`model_input: {name: field_mapping, params: {fields: {x0: input}}}`。五个stage的config是5个非负整数，null表示[1,1,1,1,1]；至少一个注意力block时dim须为64的倍数（半宽通道按head_dim=32分头），全部为0的合法纯卷积配置不受该限制。window_size固定8，内部补零到8的倍数并裁回；input_resolution是决定是否使用shift的构造参数（<=8取消shift），不改变输入尺寸，也不是训练统计。drop_path_rate在[0,1]，仅训练时随机，沿用timm实现和原初始化/RNG顺序。注意力索引是随device移动的非持久buffer，不加入state_dict。

SCRN复用einops0.8.1和timm1.0.20，不重写其rearrange、DropPath或初始化。选择SCRN时延迟导入依赖；未安装时明确提示安装`seismic-benchmark-next[scrn]`，不会妨碍其他网络。timm同时需要匹配PyTorch的torchvision；CPU/GPU包按资源环境选择。本库torch仍限定2.5.x，对应torchvision0.20.x。可复用CPU环境：

```bash
.venv/bin/python -m pip install --no-deps 'torchvision==0.20.1+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[train,test,replay,scrn]'
```

SCRN额外依赖由pyproject.toml的scrn分组声明，使用 `python -m pip install -e '.[scrn]'` 安装；普通训练可只安装train分组。其他组件不因SCRN引入顶层timm/torchvision导入，也不下载预训练权重。

最小与真实结构例子：

```python
from seismic.models import build_model
small = build_model({"name":"ffcnn", "params":{"depth":3,"base_channels":4}})
retained = build_model({"name":"SCRN", "params":{
    "in_nc":1, "config":[1,1,1,1,1], "dim":64,
    "drop_path_rate":0.0, "input_resolution":128}})
```

小数据短流程配方位于测试夹具：[FBResNet](../../../tests/fixtures/configs/random_noise/smoke_fbresnet_l1.yaml)、[FFCNN](../../../tests/fixtures/configs/random_noise/smoke_ffcnn_l1.yaml)、[SCRN](../../../tests/fixtures/configs/random_noise/smoke_scrn_l1.yaml)。真实数据有界流程分别见 [FBResNet](../../../configs/validation/c2a_fbresnet_l1.yaml)、[FFCNN](../../../configs/validation/c2a_ffcnn_l1.yaml)、[SCRN](../../../configs/validation/c2a_scrn_l1.yaml)，它们用于少量批次的流程验证，不是完整训练预算。以上配方选择显式clean监督/L1及gather max_abs，仍走train/evaluate_test/predict；历史配方另在configs/reproduction，使用原MSE训练得到的正式权重，不把新的短训练结果当历史效果。输出含义由监督与解释配置声明；这些结构与L1/MSE独立组合。

三份实现直接复用旧库固定提交2a8525bf4de3ade09f79825c08f50877028055ec的model/common同名文件，只去旧注册并格式化；AST除注册和docstring首尾空白外一致。FBResNet/FFCNN保留旧实现注明的反馈残差/FFDNet式结构；SCRN保留旧Swin-convolution实现，不额外声称论文全部细节或未经核定的上游版本。第三方einops（MIT）和timm（Apache-2.0）通过依赖安装并保留各自分发许可，没有复制它们的源码。

扩展：修改对应模型/唯一schema→声明forward参数到已有字段的映射→选择Tensor/structured输出与已有loss→增加配置和旧新对照/闭环；新网络不添加专用训练器。反馈是模型forward内部计算，不需要特殊优化生命周期。权重严格加载；结构一致不等于任意旧容器/历史协议自动兼容，限定复现见[compat](../compat/README.md)。验证：`SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/training/test_c2a_components.py tests/workflow/test_c1_workflow.py tests/workflow/test_replay.py tests/test_docs.py`。

## C2b面波普通网络

新增 sanet、dfb_cnn、physics_dnn、enhanced_atten_unet；前三者归 ground_roll/，Enhanced 归 common/enhanced_unet.py。schema 对照上方生成表；Enhanced 与其他 U-Net 共用四个构造参数，但保留自己的残差块和注意力 gate，不拿不同数学的共享块替换。

四者接 x 并返回同布局 BCHW float Tensor，标准轴为 trace,time。当前配方输出 noise，经 direct_noise 逆处理及 subtract_from_input 得 clean；网络本身不归一化或相减。SANet/DFB/Physics 的特殊状态、参数关联及边界详见[所属模块](ground_roll/README.md)。Enhanced 最小 base_channels=2/depth=2，历史真实结构32/4，池化要求两轴至少2**depth，训练最深BN还需足够 batch×空间元素。与 Attention UNet、ResUNet 的键和结构不互换。

DFB 的两层输入 BN 在 eval 仍使用批统计；Physics 频谱参数提前分配，异形插值，不是 Physics UNet 联合流程。没有新依赖或新训练器。默认与小模型、严格权重、奇数空间尺寸及分支变体均有组件和闭环验证。普通配方见[面波配置](../../../configs/ground_roll/README.md)，真实及历史结论分别记录在C2b报告（维护资料不随本仓库分发）。

来源：旧提交2a8525b的任务前三个实现及common/enhanced_unet.py，原数学/参数键/初始化保留；不承诺旧配置入口直接兼容。新增实现按本模块既有接入步骤与ground_roll README执行。验证命令见所属模块；四网络普通构造不要求旧库存在。

## C2c多次波普通网络

`dnndat`、`sagan` 注册与参数表见上文，数学及状态归 [multiples](multiples/README.md)。两者输出直接Tensor，复用监督训练器。DNNDAT固定宽度不提供base_channels；SAGAN只接入历史监督生成器，不包含判别器。C2c交付时普通模型14个、loss6个；最新计数见下文C2d。

完整配方见[多次波配置](../../../configs/multiples/README.md)，历史权重另走两个selected_multiples协议；C2c报告（维护资料不随本仓库分发）区分组件等价、短训练闭环和正式历史指标对照。

## C2d插值普通网络

新增li2022_caunet、liu2022_wrdl、yu2022_anet，普通模型共17个；数学与状态归[interpolation](interpolation/README.md)，参数表由本页schema生成。CAUNet为坐标注意力，WRDL为固定Haar小波编码/解码，ANet为非局部注意力；复用普通监督训练器。用户排除的Chai U-Net未迁入。

普通与历史配方分别见[插值配置](../../../configs/interpolation/README.md)和[复现配置](../../../configs/reproduction/README.md)，范围与数值证据见C2d报告（维护资料不随本仓库分发）。


## C3a：CFunet普通监督网络

新增park2022_cfunet，生产模型现为18个。模型及FFT块归[interpolation](interpolation/README.md)，复用已有common.UNet；显式mask输入和coarse/final字典输出由现有field_mapping/structured接口承接，不增加专用trainer。完整配置见[插值](../../../configs/interpolation/README.md)，验收见C3a报告（维护资料不随本仓库分发）。

## C4a初至头变体

[first_break](first_break/README.md) 新增 first_break_unet、first_break_res_unet、first_break_atten_unet，均复用本页 UNET_SCHEMA，不定义第二套参数。输入float BCHW，输出同空间 logits，保留旧 segmentation_head 键和 BN 状态；普通波形模型仍为 head。共享监督训练及 first_break 解释/完整段到时评价，历史 patch 评价另列固定协议。最小、真实和历史命令、来源、失败与扩展见所属 README；不接入其余四种初至网络。

C4b：新增dncnn_seg、dsu_net、stunet、hunet，当前25模型；源码/输出合同/配置/来源/失败与扩展由[first_break README](first_break/README.md)拥有。四份独立模型schema定义在first_break/schema.py并由本页生成表校验。HUNet返回显式fused/sides映射，复用已有structured adapter和first_break_hunet loss；没有新训练器。
