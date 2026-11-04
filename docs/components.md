# 组件如何组合

模型、输入输出适配、损失、优化器、调度器、处理和评价相互独立。替换组件前核对字段、形状、状态和物理含义，不根据任务名字判断“允许/禁止”。下面给选择思路，全部参数逐项见[参数手册](README.md#参数与组件手册)。

## 模型及输入输出

[模型手册](reference/models.md)覆盖25个生产注册模型，包括普通波形网络和初至专用头。每项列schema约束、中文参数解释和配置入口。base_channels/宽度影响容量与内存；depth/num_levels影响下采样深度及空间尺寸约束；in/out channels要与适配器一致。更改结构后不能直接加载原权重。

| 需求 | 组件 | 核对重点 |
| --- | --- | --- |
| 单字段网络 | model_input.field_mapping，fields: {x: input} | x必须匹配forward关键字 |
| 多字段拼成通道 | model_input.channel_concat | 字段顺序、形状、总通道数；mask保持0/1 |
| 多独立参数 | field_mapping，如{x: input, mask: observed} | 每个外部输入必须存在，框架不构造缺失mask |
| 输出为Tensor | model_output.tensor | 主输出形状与监督一致 |
| 字典只取一个值 | model_output.key | 显式key，不能猜主结果 |
| 主输出加辅助 | model_output.structured | primary与auxiliary显式映射；loss声明依赖 |

CFunet与HUNet提供实际多输入/辅助输出例子；普通模型仍只调用一个共享训练器。SCRN有torchvision额外依赖；未安装时应按提示安装匹配版本，不能换一个网络后仍称SCRN实验。

## 处理顺序、归一化和恢复

每步声明id/name/params与适用stages，列表顺序就是执行顺序。合成噪声/缺道通常在原幅值整道集构造，接目标、幅值处理、patchify。patch归一化在patchify之后，必须先逆变换每块再拼接。训练增强、裁剪/重采样不属于本批教程新增能力。

| 方法 | 公式与影响 |
| --- | --- |
| max_abs | x / max(max(abs(x)), epsilon)，保持零点及符号 |
| minmax | (x-min) / max(max-min, epsilon)，拟合总体通常映到[0,1]；共享尺度标签/新数据可能超界 |
| mean_std | (x-mean) / max(std, epsilon)，平移与缩放；改变零点 |
| pan2020_symmetric | (x / max(max(abs(x)), epsilon) + 1) / 2；以零幅值映到0.5，区别于按min/max统计的minmax |

scope的global/gather/trace/patch决定统计总体，不是公式本身；patch目前仅max_abs。global只拟合训练成员/窗口并冻结，gather/trace/patch由当前input计算局部状态，target共享尺度。若有observed_mask，只在已观测有效点统计，并按missing_fill保留缺道填充值。逐道归一化改变道间相对幅值，不能未经科学确认用于要求保幅的研究。

signal和direct_noise的逆仿射恢复包括偏置；归一化后相减形成的residual只恢复缩放。原幅值噪声还原后才从原input相减。clip是非可逆截断；time_gain的恢复依赖原始t0与patch位置。不要认为所有预处理都可以自动“反归一化”抵消。

## 损失与评价不能混作一张分数表

| 损失 | 适用和限制 |
| --- | --- |
| mse / l1 | 逐元素波形误差；使用结构∩标签有效总体 |
| normalized_observed_l1 | 在结构∩标签有效∩observed上绝对误差求和，除max(观测有效点数,eps) |
| hybrid_mse_afm | MSE与整patch频谱项；完整真值/结构，不定义masked FFT |
| anet_ssim_l1 / ssim_l1 | 同一−SSIM＋L1公式/别名，完美预测约−1，负loss不是程序错误 |
| wrdl_ssim_huber | 1−局部SSIM＋Huber，完整真值/结构，窗口需适合patch |
| fourier_l1 | Fourier项，完整真值/结构；fft_norm与归约是不同概念 |
| cfunet_mse_fourier | 依赖主final与辅助coarse，不能配丢弃coarse的适配器 |
| bce_dice | 二值阶跃分割，输入域与模型输出匹配 |
| first_break_hunet | 主输出加具名side深监督，权重和依赖显式声明 |

上表是10种独立损失、11个注册名。每批objective供反向传播；整轮日志按LossTerm记录的元素/样本/批次数总体汇总，各项总体可能不同，不是简单平均所有batch loss。AFM/SSIM/Fourier边界不因换网络而改变。

Adam/AdamW、none/step/cosine调度器参数见[训练手册](reference/training.md)。lr、weight_decay、betas等是独立科学选择；不要把某个smoke的学习率或两次更新当论文推荐训练方案。

waveform评价在原幅值结果上、对明确reference_field计算；初至评价在完整段概率提取到时后计算。阈值、tolerances和参考字段属于评价身份，不能在看完结果后静默修改再与原分数混比。

## 改一个组件的顺序

先从[六任务](tasks.md)选可用完整配方，确认输入/标签语义；只改变明确的组件块，查该组件全部参数与shape限制；跑短闭环检查输入、输出、状态与失败信息；再正式训练并保存新实验身份。需要新公式或新字段时，按[扩展指南](development/extending.md)添加schema/实现/验证，普通网络不另写训练脚本。

## 不同组件的最小替换片段

以下是替换[完整基础配置](../examples/tutorial/experiment.yaml)中对应块的片段，逐个试验，不是把多个同名块写入一个YAML。值为教学选择，完整默认/约束仍由参数手册提供。25个模型的手册均自动链接其对应完整配置；其他不常用的组件可从这些小片段开始。

每epoch按间隔缩放学习率，或使用余弦调度，二选一：

```yaml
scheduler: {name: step, params: {step_size: 1, gamma: 0.5}}
```

```yaml
scheduler: {name: cosine, params: {t_max: 2, min_lr: 0.0}}
```

仅input按通道组装依旧是单通道；若追加observed，须提供真实mask并把网络in_channels改成2：

```yaml
model_input: {name: channel_concat, params: {fields: [input], argument: x}}
```

完整patch标签可以选择独立频域损失，或选择SSIM别名；两者不可因“都在插值任务里”而混为同一公式：

```yaml
loss: {name: fourier_l1, params: {fft_norm: backward}}
```

```yaml
loss: {name: ssim_l1, params: {lambda_l1: 1.0, ssim_mode: global_patch, c1: 0.0001, c2: 0.0009}}
```

有意只输出预测而不计算评价可配置none；test入口要求可用的评价参考/组件，关闭评价时使用predict：

```yaml
evaluation: {name: none, params: {}}
```

数据有正确dt/t0时，将下面的步骤插入data_pipeline中normalize之前。整个道集同步乘max(t,dt)^power；恢复按保存的时间状态反向执行。下列data_pipeline是插入片段，不能替换掉原patchify等全部步骤：

```yaml
data_pipeline:
- id: gain
  name: spherical_gain
  params: {apply_to: [input, target], power: 1.0}
```
