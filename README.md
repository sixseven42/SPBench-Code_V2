<p align="center">
  <a href="https://spbench.geobrain.org.cn/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/spbench/title-dark.png">
      <img src="docs/assets/spbench/title-light.png" width="610" alt="SPBench · Seismic Processing Benchmark">
    </picture>
  </a>
  <br>
  <strong>A Multi-Task Evaluation Benchmark for Exploration Seismic Processing</strong>
</p>

<p align="center">
  <a href="https://spbench.geobrain.org.cn/"><img src="docs/assets/spbench/site.svg" alt="SPBench 项目官网"></a>
  <a href="https://arxiv.org/abs/2609.28925"><img src="docs/assets/spbench/paper.svg" alt="论文 arXiv 2609.28925"></a>
  <a href="https://spbench.geobrain.org.cn/#/leaderboard"><img src="docs/assets/spbench/leaderboard.svg" alt="查看在线排行榜"></a>
</p>

<p align="center">
  <a href="docs/quickstart.md"><strong>快速开始</strong></a> ·
  <a href="docs/README.md">中文教程</a> ·
  <a href="https://spbench.geobrain.org.cn/#/models">模型库</a> ·
  <a href="https://spbench.geobrain.org.cn/#/workspace">工作台</a> ·
  <a href="https://arxiv.org/pdf/2609.28925">论文 PDF</a>
</p>

**SPBench** 是面向勘探地震数据处理的多任务评测基准。官网展示不同数据集和退化条件下的评测结果。本仓库提供 **Seismic Benchmark Next** 框架，支持用 YAML 组合数据处理、网络、损失函数和评价指标。

[![SPBench 总览。六类地震处理任务的输入与目标、合成和实测数据的评测范围，以及初至曲率与信号分量评价。](docs/assets/spbench/overview.jpg)](https://spbench.geobrain.org.cn/images/overview.jpg)

## 快速开始

完成[环境安装](docs/installation.md)后，在仓库根目录运行下面三条命令。示例会生成四个小道集，在 CPU 上训练一个 U-Net 并评测留出的测试道集，无需下载数据或预训练权重。

```bash
python examples/tutorial/prepare.py --output .local/tutorial
seismic-train examples/tutorial/experiment.yaml --runtime .local/tutorial/train-runtime.yaml
seismic-test .local/tutorial/train/best.pt \
  --manifest .local/tutorial/train/split_manifest.json \
  --preparation existing --runtime .local/tutorial/test-runtime.yaml
```

在 `.local/tutorial/test/` 中查看 `metrics.json` 和 `predictions.h5`。继续尝试[无标签预测与结果汇总](docs/quickstart.md)，或修改[带注释的实验配置](examples/tutorial/experiment.yaml)来更换模型和训练参数。

## 六类任务

[官网的 43 项基准设置](https://spbench.geobrain.org.cn/#/benchmarks)覆盖六类任务。点击下表中的数量查看对应的评测数据和协议，或打开教程与 YAML 配置，在本地运行示例。

| 任务 | 官网基准 | 实验教程 | 训练配置 |
| --- | --- | --- | --- |
| 插值 | [16 项 ↗](https://spbench.geobrain.org.cn/#/benchmarks?task=interpolation) | [SEG C3 · U-Net](docs/examples/segc3_interpolation.md) | [YAML](configs/interpolation/segc3_unet.yaml) |
| 随机噪声压制 | [12 项 ↗](https://spbench.geobrain.org.cn/#/benchmarks?task=random_noise_suppression) | [SEG C3 · U-Net](docs/examples/segc3_random_noise.md) | [YAML](configs/random_noise/segc3_unet_clean_gather.yaml) |
| 面波压制 | [6 项 ↗](https://spbench.geobrain.org.cn/#/benchmarks?task=coherent_noise_suppression) | [SEG C3 · DnCNN](docs/examples/segc3_ground_roll.md) | [YAML](configs/ground_roll/segc3_dncnn_level1.yaml) |
| 多次波压制 | [1 项 ↗](https://spbench.geobrain.org.cn/#/benchmarks?task=multiples_attenuation) | [total_nodw · Attention U-Net](docs/examples/total_nodw_multiples.md) | [YAML](configs/multiples/total_nodw_atten_unet.yaml) |
| 混叠压制 | [4 项 ↗](https://spbench.geobrain.org.cn/#/benchmarks?task=deblending) | [T02_mod · ResUNet](docs/examples/t02_mod_blending.md) | [YAML](configs/blending/t02_mod_res_unet.yaml) |
| 初至拾取 | [4 项 ↗](https://spbench.geobrain.org.cn/#/benchmarks?task=first_arrival_picking) | [Halfmile · ResUNet](docs/examples/halfmile_first_break.md) | [YAML](configs/first_break/halfmile_res_unet.yaml) |

正式训练需按教程准备数据。[随机噪声压制教程](docs/examples/segc3_random_noise.md)展示了 50 轮训练的损失曲线与测试波形，其余五篇讲解实验流程和参数。

## 设计自己的实验

用[实验 YAML](docs/configuration.md)指定科学参数，用 [runtime 模板](configs/runtime/README.md)填写本机路径和设备。六类任务共用训练、测试和预测入口。

| 实验步骤 | 需要决定的内容 |
| --- | --- |
| [01　读取与组织](docs/data.md) | 文件格式、字段含义、道头字节、道集组织与采样信息 |
| [02　筛选与划分](docs/reference/splitting.md) | 按道集、炮号组或 patch 划分，选择比例、数量或指定成员 |
| [03　输入与目标](docs/samples.md) | 使用已有配对，或合成随机噪声、缺道和监督目标 |
| [04　预处理与窗口](docs/preprocessing.md) | 时间增益、归一化、窗口尺寸、步长与处理顺序 |
| [05　模型与训练](docs/training.md) | 网络、损失函数、优化器、调度器、验证与保存频率 |
| [06　推理与恢复](docs/running.md) | 测试集或新数据、加载权重、逆处理、拼接与输出解释 |
| [07　评价与输出](docs/results.md) | 参考字段、指标、可视化与多次运行的结果汇总 |

**已有权重**　[历史权重回放](configs/reproduction/README.md)需要对应的原始权重和数据。自己训练的权重可直接用于[独立预测](docs/running.md)。

**更多用法**　[合成噪声示例](docs/examples/random_noise.md) · [实验配置库](configs/README.md) · [批量实验](docs/experiments.md) · [特殊流程](configs/special/README.md) · [开发扩展](docs/development/README.md) · [常见问题](docs/troubleshooting.md)

## 论文与引用

[**SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing**](https://arxiv.org/abs/2609.28925)<br>
Qi Liu, Tianxiang Gao, Zhitong Cheng, Chen Zhang, Peng Hu, Wei Gao, Jianwei Ma<br>
[arXiv](https://arxiv.org/abs/2609.28925) · [PDF](https://arxiv.org/pdf/2609.28925) · [项目官网](https://spbench.geobrain.org.cn/)

<details>
<summary>展开 BibTeX 引用</summary>

```bibtex
@article{liu2026spbench,
  title   = {{SPBench}: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing},
  author  = {Liu, Qi and Gao, Tianxiang and Cheng, Zhitong and Zhang, Chen and
             Hu, Peng and Gao, Wei and Ma, Jianwei},
  journal = {arXiv preprint arXiv:2609.28925},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.28925}
}
```

</details>
