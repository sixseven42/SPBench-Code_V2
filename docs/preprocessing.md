# 4. 预处理与样本组织

这一步把构造好的观测与目标变成网络可用的规则样本：按需要施加时间增益、裁幅、归一化，再切 patch。配置位于有序的 `data_pipeline` 列表，处理顺序直接影响数值和统计范围。

输入通常是 `[trace, time]` 道集；输出为固定窗口及其位置、有效性和处理状态，加载器再组成 `float32[B,C,trace,time]` batch。观测和目标的来源见[上一步](samples.md)。

## 对照一个实际配置

下面是 [SEG C3 插值 U-Net](../configs/interpolation/segc3_unet.yaml)在缺道和目标构造之后的步骤。它采用时间增益、训练总体的全局最大绝对值归一化，以及重叠窗口。

```yaml
- id: gain
  name: spherical_gain
  params:
    apply_to: [input, target]   # 波形与监督使用相同增益，clean 保留原幅值
    power: 1.2                 # 乘 max(t, dt)^1.2，t 与 dt 使用秒
- id: scale
  name: normalize
  params:
    method: max_abs            # 除以统计总体的最大绝对值
    scope: global             # 只用训练成员拟合，推理复用
    state_source: input        # 尺度从观测估计
    apply_to: [input, target]   # 标签共享同一尺度
    epsilon: 1.0e-8            # 分母保护下限
- id: windows
  name: patchify
  params:
    size: [128, 256]           # [道数, 时间样点数]
    stride: [64, 128]          # 两轴滑动步长
```

这些是本实验的取值。随机噪声 50 轮例子采用道集归一化，初至标签不参加幅值处理；各任务应按自己的物理含义选择字段。

## 处理步骤的共同字段

每步有唯一 `id`、注册 `name` 和 `params`。`id` 关联处理状态与逆处理，不能重复。`stages` 指定在哪些阶段执行；上述幅值处理步骤省略时使用 train、validation、test、predict 四阶段，合成噪声和目标构造需明确排除 predict。

逐项默认与限制见[步骤外壳](reference/processing.md#step)。处理列表有顺序，不能把多个步骤当成可以任意调换的开关。

## 时间增益与裁幅

`spherical_gain` 使用来源的真实时间网格 `t=t0+sample×dt`；SEG C3 的 dt 为 0.008 秒。`power` 改变增益曲线，`apply_to` 决定哪些波形乘同一增益；来源缺少时间起点时才使用显式 `t0_seconds` 补充。缺少可信采样间隔会报错，不能拿样点序号代替秒。

`clip_symmetric` 可按固定 `threshold` 或当前输入的 `percentile` 对称截断，两者二选一；`state_source` 指定阈值来源，`apply_to` 指定使用同一阈值的字段。裁幅会丢失幅值，不能在推理时逆恢复。它与 `outputs.params.percentile` 的图像色阶设置不同。

初至阶跃标签及观测 mask 不乘增益，也不作波形归一化。需要保留为原幅值评价参考的 `clean` 不列入本例的 `apply_to`。

## 归一化：公式与范围分开选择

| 配置 | 选择及影响 |
| --- | --- |
| `method: max_abs` | 除最大绝对值，保持零点和符号 |
| `method: minmax` | 减最小值后除范围；当前统计总体通常到 [0,1]，共享尺度的标签或新输入可能超界 |
| `method: mean_std` | 减均值、除标准差，包含平移 |
| `method: pan2020_symmetric` | 以最大绝对值缩放后平移，零值映到 0.5 |
| `scope: global` | 只在训练成员或训练窗口拟合并保存，推理复用 |
| `scope: gather` / `trace` | 根据当前输入的道集或每道计算局部统计 |
| `scope: patch` | 在切窗后根据当前窗口计算；目前支持 max_abs |

`state_source` 使用输入，`apply_to` 让目标共享输入尺度。缺道统计可显式填写 `observed_mask` 和 `missing_fill`，二者须配套；不同公式、范围和 mask 的组合有能力边界，完整参数与失败说明见[归一化详细手册](reference/normalization.md)。

按 patch 划分时，统计不能读取同一道集中留给验证或测试的区域；详见[划分的窗口边界](reference/splitting.md#5-按-patch-划分时还要改什么)。不要只改 `scope` 而忽略处理位置与拟合总体。

## 窗口、重叠与补齐

`patchify.size` 和 `stride` 均为 `[道数, 时间样点数]`，不是毫秒。增大窗口会增加显存和上下文范围；缩小步长通常产生更多重叠窗口。

可以用 `overlap` 代替 `stride`，两者恰选一个。道集不足窗口尺寸时在右侧补齐，并用结构有效性标记；末尾贴边可能产生额外重叠，因此 `stride == size` 也不保证所有尺寸都无重叠。`patchify` 不改变训练/验证/测试归属。

batch size 在 `trainer.params.batch_size` 中设置，表示一次使用多少 patch。结构补齐不参与普通逐元素损失，完整 patch 的 AFM/SSIM/Fourier 损失会拒绝结构不完整或标签缺失的窗口。真实全零波形与结构补齐不是同一回事。

## 参数明细

| 配置块 | 完整参数 |
| --- | --- |
| 处理步骤 | [id、name、params、stages](reference/processing.md#step) |
| `spherical_gain` | [作用字段、幂指数与时间起点](reference/processing.md#processingspherical_gain) |
| `clip_symmetric` | [阈值来源、作用字段、阈值或百分位](reference/processing.md#processingclip_symmetric) |
| `normalize` | [公式、范围、epsilon、状态来源、mask 与作用字段](reference/normalization.md#参数) |
| `patchify` | [窗口尺寸、步长或重叠比例](reference/processing.md#processingpatchify) |

所有默认值和约束由链接中的 schema 参数区维护。

## 执行命令及输入输出

预处理随 `seismic-train`、`seismic-test`、`seismic-predict` 执行，没有单独必跑的预处理 CLI。例如填写好插值实验的路径和资源后：

```bash
seismic-train configs/interpolation/segc3_unet.yaml --runtime configs/runtime/interpolation-train.local.yaml
```

这是该配置的完整训练命令，运行前按[插值实验](examples/segc3_interpolation.md)准备 runtime。**输入**是上一步构造的观测/目标、采样信息、实际成员清单；**内存产物**是处理后的 patch、mask、位置和状态；**持久产物**是 checkpoint 中的全局拟合状态及完整配置，不是整份归一化波形副本。

推理时使用相同处理规则。局部状态从当前输入得到，恢复时每个 patch 先逆处理再拼接；多个可逆步骤按反向顺序恢复，裁幅不能撤销。具体输出解释见[推理与恢复](running.md)。

## 对应函数接口

`Pipeline.fit` 管理全局拟合，`prepare_gather` / `prepare_sample` 执行处理；`plan_patches` 只规划窗口，`extract_patch` 才读取数组区域，`OverlapAccumulator` 按位置融合恢复结果。`Normalizer` / `NormalizationState` 提供归一化及状态接口。签名、数组形状和扩展方法见[处理模块](../src/seismic/processing/README.md)，batch 组织见[数据加载模块](../src/seismic/data/loading/README.md)。

下一步：[5. 模型与训练](training.md)。返回[教程目录](README.md)。
