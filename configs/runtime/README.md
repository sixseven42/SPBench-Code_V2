# 运行配置：--runtime

`--runtime` 指定一份运行配置 YAML，告诉程序**数据在哪里、结果存在哪里、用 CPU 还是 GPU**。它不是网络超参数，也不是一个需要安装的程序。

例如，一次训练同时读取两份文件：

```bash
seismic-train configs/random_noise/segc3_unet.yaml --runtime configs/runtime/train-runtime.yaml
```

`segc3_unet.yaml` 决定网络、学习率、batch size、轮数和数据处理；`train-runtime.yaml` 决定数据路径、结果目录及设备。同一套实验换机器时，通常只需改 runtime。

## 选择模板

| 文件 | 用途 | 数据从哪里指定 |
| --- | --- | --- |
| [train-runtime.yaml](train-runtime.yaml) | 训练与训练中的验证 | `sources` 中绑定实验的数据别名 |
| [test-runtime.yaml](test-runtime.yaml) | 用训练好的权重评价测试集 | 命令的 `--manifest` 或 `--source` |
| [predict-runtime.yaml](predict-runtime.yaml) | 用训练好的权重预测新数据 | 命令中权重后面的 HDF5 路径 |
| [visualize-runtime.yaml](visualize-runtime.yaml) | 已保存权重的验证图集、批量补图及监听 | `train_dir` 读取保存的 validation 清单；`sources` 可指定搬移后的原 HDF5 |

这四份带中文注释的文件是公用模板，随代码上传 GitHub。原来的 [runtime_cpu.example.yaml](../runtime_cpu.example.yaml) 继续保留供既有用法使用，新使用者从本目录选择。

## 填写自己的运行配置

可以直接编辑模板中的占位路径。若要保留原模板，复制到**同一个目录**的本机配置即可：

```bash
cp configs/runtime/train-runtime.yaml configs/runtime/train.local.yaml
cp configs/runtime/test-runtime.yaml configs/runtime/test.local.yaml
cp configs/runtime/predict-runtime.yaml configs/runtime/predict.local.yaml
```

`configs/runtime/*.local.yaml` 已被 Git 忽略，填写本机真实路径后不会误上传；公用的 `*-runtime.yaml` 始终保留在仓库中。文件也可以放在其他位置，`--runtime` 传入实际路径即可，不要求放在 `.local/`。

打开 `train.local.yaml`，至少把 `sources.prepared` 改为实际 HDF5 文件。三个文件中的 `output_dir` 分别指向新的 train/test/predict 目录；需要 GPU 时把 `device` 改为 `cuda`。

| 字段 | 作用与填写方式 |
| --- | --- |
| `sources.prepared` | 训练数据路径；`prepared` 对应实验的 `data.source_alias`，别名改变时两边一起改。数据字段仍需满足实验要求 |
| `output_dir` | 本次运行的新结果目录。示例为 `results/experiment_01/train`，下一次训练请换目录名 |
| `device` | `cpu` 或 `cuda`；选择 GPU 不会自动安装 CUDA 版 PyTorch |
| `num_workers` | 训练数据加载进程数，模板取 0；增加时需考虑内存和数据读取开销 |
| `cache_bytes` | 每个加载 worker 的道集缓存预算，单位字节；模板取 67108864，即 64 MiB |
| `num_threads` | PyTorch CPU 计算线程数；与数据加载进程数不是一回事 |
| `resume` | 可选，续训时指定此前完整训练状态的 checkpoint；普通首次训练不填 |

这里解释模板取值，不定义第二套默认值。完整类型、默认值与约束由代码生成的[资源参数手册](../../docs/reference/configuration.md#runtime)维护；续训步骤见[运行指南](../../docs/running.md#续训)。

## 完整命令示例

以下使用随机噪声压制实验，要求 `train.local.yaml` 指向相应的 clean HDF5；各模板已填写实际路径。训练轮数等仍由实验 YAML 决定，不由 runtime 限制。

```bash
seismic-train configs/random_noise/segc3_unet.yaml --runtime configs/runtime/train.local.yaml

seismic-test results/experiment_01/train/best.pt --manifest results/experiment_01/train/split_manifest.json --preparation synthetic --runtime configs/runtime/test.local.yaml

seismic-predict results/experiment_01/train/best.pt /path/to/observed.h5 --runtime configs/runtime/predict.local.yaml
```

测试用 `--manifest` 读取原划分的测试成员；换成 `--source /path/to/test.h5` 则使用该文件的全部道集。`synthetic` 适用于从 clean 构造固定噪声的本例；已存在含噪输入时按实验要求选择 `existing`，它不是“是否有标签”的开关。无标签预测仍保存波形，但不生成依赖缺失真值的指标。

**单次 CLI 的相对路径按启动命令的工作目录解析，不按 runtime 文件所在目录解析。** 上述命令统一从仓库根目录执行；数据路径不确定时使用绝对路径。改动 `output_dir` 后，也要相应修改后续命令中的权重和清单路径。

首次运行可以用[小数据随机噪声教程](../../docs/examples/random_noise.md)，其准备脚本会自动生成等价的 runtime 文件；完整数据用法见[SEG C3 实验](../../docs/examples/segc3_random_noise.md)。这些模板沿用已有公共 CLI，不提供单独的训练或推理实现。缺文件、数据别名不匹配、未知参数、不可用设备或输出目录已存在时，程序会报错并说明问题。


## 验证图集的 runtime

`seismic-visualize` 使用独立的 [visualize-runtime.yaml](visualize-runtime.yaml)，不是将训练 runtime 原样传入：train_dir 指向已有训练目录，output_dir 指向独立图集，checkpoint 可选单权重，sources 是可选 HDF5 路径数组；workers 控制同时处理多少个权重。默认 CPU 单进程，GPU 必须 workers=1。其余全部字段及默认/约束由[图集参数手册](../../docs/visualization.md#完整参数明细)维护。

```bash
cp configs/runtime/visualize-runtime.yaml configs/runtime/visualize.local.yaml
# Edit the copied runtime paths before running.
seismic-visualize configs/visualization/validation.yaml --runtime configs/runtime/visualize.local.yaml
```
