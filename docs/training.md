# 5. 模型与训练

这一步用训练 patch 更新网络参数，用验证集监控损失和选择权重。网络、适配器、损失、优化器与调度器分别配置，普通模型共享 `supervised` 训练器。

输入是已有 HDF5、划分规则、处理流水线和本节的科学配置；机器路径与设备放在 runtime。输出包括 checkpoint、实际成员清单、完整解析配置、训练日志及可选监控图。前一步见[预处理与样本组织](preprocessing.md)。

## 对照一个实际配置

下面完整列出 [SEG C3 插值 U-Net](../configs/interpolation/segc3_unet.yaml)的模型与训练部分。它沿用该实验的网络规模和预算，参数取值不代表所有任务的推荐值。

```yaml
model:
  name: unet
  params:
    in_channels: 1             # 一个波形输入通道
    out_channels: 1            # 预测一个完整信号通道
    base_channels: 32          # 基础特征通道数，影响网络规模
    depth: 4                   # 下采样深度，需与 patch 尺寸相容
model_input:
  name: field_mapping
  params:
    fields: {x: input}         # 将 input 字段传给 model.forward 的 x 参数
model_output:
  name: tensor
  params: {}                  # 网络直接返回主预测 Tensor
loss:
  name: mse
  params: {}                  # 在有效结构与有效标签上计算均方误差
optimizer:
  name: adamw
  params:
    lr: 0.001                 # 学习率
    weight_decay: 0.0001       # AdamW 权重衰减
scheduler:
  name: cosine
  params:
    min_lr: 1.0e-6            # 学习率下限
    t_max: 200                # 本实验调度周期，单位 epoch
trainer:
  name: supervised
  params:
    epochs: 200               # 训练总目标轮数
    batch_size: 192           # 每批 patch 数，不是道集数
    shuffle: true             # 每轮打乱训练 patch，不重新划分集合
    validation_interval: 10   # 每完成 10 轮及末轮验证
    checkpoint_interval: 5    # 每完成 5 轮及末轮保存 epoch 文件
    grad_clip: 1.0            # 梯度范数上限
    max_train_batches: null   # 不限制每轮训练批数
    max_validation_batches: null  # 不限制每次验证批数
```

## 网络与适配器怎么选

更换网络时替换 `model.name/params`，同时检查输入通道、空间尺寸、输出及损失依赖。DnCNN、U-Net、ResUNet、Attention U-Net 等网络的参数并不完全相同，逐项说明见[模型参数明细](reference/models.md)。

| 网络接口 | 对应配置 | 核对内容 |
| --- | --- | --- |
| 单字段或多个独立参数输入 | `model_input: field_mapping` | 字段名与 forward 参数名，如 `x`、`mask` |
| 多字段按通道拼接 | `model_input: channel_concat` | 字段顺序、相同空间尺寸及总通道数 |
| 直接返回 Tensor | `model_output: tensor` | 主预测形状与监督匹配 |
| 返回字典，选一个输出 | `model_output: key` | 明确取哪个键 |
| 主输出及辅助输出 | `model_output: structured` | primary/auxiliary 映射与损失依赖 |

普通波形 batch 通常为 `float32[B,C,trace,time]`，通道数 C 与道集的道数不同。初至网络可能返回 logits，需要与 BCE/Dice 损失及推理的 `input_domain` 对齐。修改网络结构后不能用宽松加载来套原权重。

## 损失、优化器和调度器

`mse/l1` 在结构与标签有效范围计算，不会因为输入缺道就删除对应完整标签的监督。AFM、SSIM、Fourier 等整 patch 损失要求标签及结构完整；初至阶跃监督采用匹配的分类损失。全部公式、参数和依赖见[损失明细](reference/training.md)，组合限制说明见[组件组合](components.md)。

Adam/AdamW 的学习率、betas、eps 和 weight_decay 分别影响参数更新；`none/step/cosine` 调度器决定学习率随 epoch 的变化。调度器与验证频率独立，不应把每 10 轮验证理解为每 10 轮才更新模型。

训练 loss 在网络域计算，测试指标在恢复后的波形或到时域计算；不能把两者的数值当成同一指标直接比较。

## 轮数、验证和权重保存

`epochs` 是总目标轮数，`batch_size` 是每批 patch 数。`shuffle` 只打乱训练样本，成员归属仍由保存清单决定。`max_train_batches/max_validation_batches` 为正数时限制遍历量，适用于有界验证；`null` 表示完整遍历。

本例每 10 轮及末轮验证，只有实际验证后损失改善才更新 `best.pt`；每 5 轮及末轮保存 `epoch_NNNN.pt`。文件中的 epoch 从 0 编号，因此完成第 5 轮保存 `epoch_0004.pt`，完成第 200 轮保存 `epoch_0199.pt`。

保留续训需要的 epoch 文件与同名 `.best.pt` 伴随文件。训练监控图与原幅值指标由 `outputs.params.training_monitor` 控制，属于[结果输出配置](results.md)；额外监控不改变 best 权重的选择规则。

需要固定整集对比和随机局部放大图时，可在另一个进程运行[验证图集](visualization.md)。它读取已有周期权重，默认每 10 轮出图；新实验须让保存间隔覆盖这些轮次，已有训练无需重启。

## 参数明细

| 配置块 | 完整参数 |
| --- | --- |
| `experiment` 与整体字段 | [标识、随机 seed 与配置结构](reference/configuration.md#experiment) |
| `model` | [各网络的结构参数](reference/models.md) |
| `model_input/model_output` | [输入映射](reference/training.md#model_inputfield_mapping)、[输出适配](reference/training.md#model_outputtensor)及同页其他适配器 |
| `loss` | [损失公式、参数及有效性](reference/training.md#lossmse)及同页各损失 |
| `optimizer` | [Adam](reference/training.md#optimizeradam)、[AdamW](reference/training.md#optimizeradamw) |
| `scheduler` | [none](reference/training.md#schedulernone)、[step](reference/training.md#schedulerstep)、[cosine](reference/training.md#schedulercosine) |
| `trainer` | [轮数、batch、验证、保存与梯度控制](reference/training.md#trainersupervised) |
| runtime | [数据路径、设备、加载资源及 resume](reference/configuration.md#runtime) |

链接中的类型、默认值和约束均由代码定义生成；这里的示例参数不另建一套默认规则。

## 执行命令及输入输出

按[插值实验](examples/segc3_interpolation.md)准备 HDF5 并填写 runtime 后，在仓库根目录运行：

```bash
CUDA_VISIBLE_DEVICES=0 seismic-train configs/interpolation/segc3_unet.yaml --runtime configs/runtime/interpolation-train.local.yaml
```

该命令运行 200 轮正式预算，不是快速 CPU 示例。数据路径、`output_dir`、`device`、`num_workers`、`num_threads`、`cache_bytes` 写在[公用 runtime 模板](../configs/runtime/README.md)的本机副本中；更换机器无需修改网络科学参数。新的运行应使用新的输出目录。

| 输入或产物 | 作用 |
| --- | --- |
| 实验 YAML + runtime + HDF5 | 科学设置、机器资源、已导入数据 |
| `resolved_config.yaml` | 包含补齐默认值后的完整运行配置 |
| `split_manifest.json`，筛选时还有 `selection.json` | 实际成员及筛选记录 |
| `best.pt`、`epoch_NNNN.pt` 及需要的伴随文件 | 模型和训练状态、绑定配置、全局处理状态 |
| `history.json`、`run.log` | 网络域损失、验证轮次及运行信息 |
| 配置了监控时的图像和曲线 | 查看训练过程，含义见[输出章节](results.md) |

当前普通运行入口为单进程训练；完整 DDP 不在本章提供的能力内。运行成功后还应检查是否存在有效监督、独立测试表现及覆盖范围。

## 对应函数接口

`seismic.api.train(config, *, runtime=None)` 与命令调用同一实现，返回 `RunResult`，含输出目录和产物路径。`resolve_config` 可单独解析配置。模型由注册器构建，共享 `run_epoch` 完成训练/验证；函数签名、状态及扩展规则见[训练模块](../src/seismic/training/README.md)与[模型模块](../src/seismic/models/README.md)。

## 续训

本节命令单独使用[配对小型示例](quickstart.md)生成的数据和权重，演示从 1 轮继续到 2 轮；不是上面 200 轮实验的续训命令。


续训沿用已有模型、优化器、调度器、随机状态和划分。先保留原训练目录（包括best epoch文件），复制原科学配置，仅把trainer.params.epochs提高到目标总轮数；runtime指定resume和新的output_dir。不是再额外训练epochs轮。

下面生成入门示例的第2轮配置与资源：

```bash
python - <<'PYCODE'
from pathlib import Path
import yaml
root = Path('.local/tutorial').resolve()
config = yaml.safe_load(Path('examples/tutorial/experiment.yaml').read_text())
config['trainer']['params']['epochs'] = 2
(root / 'resume-experiment.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
runtime = yaml.safe_load((root / 'train-runtime.yaml').read_text())
runtime['output_dir'] = str(root / 'resume')
runtime['resume'] = str(root / 'train/epoch_0000.pt')
(root / 'resume-runtime.yaml').write_text(yaml.safe_dump(runtime, sort_keys=False))
PYCODE
seismic-train .local/tutorial/resume-experiment.yaml --runtime .local/tutorial/resume-runtime.yaml
```

程序严格检查权重与科学配置/划分，不自动转换不匹配结构。改变任务、网络或处理方案属于新实验；只想用旧训练参数重新推理则直接predict，不需要续训。续训完整状态边界见[training owner](../src/seismic/training/README.md)。

下一步：[6. 推理与恢复](running.md)。返回[教程目录](README.md)。
