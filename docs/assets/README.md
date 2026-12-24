# 教学插图

`random_noise.png` 是[U-Net 随机噪声教程](../examples/random_noise.md)实际运行产生的 `random_noise/test/gather_00000.png`，由框架现有绘图组件直接输出，没有修饰或替换预测。图中依次为含噪输入、预测和干净参考。

生成条件：Python 3.10.22、PyTorch 2.5.1+cpu、单线程 CPU；数据由[prepare.py](../../examples/tutorial/prepare.py)生成，实验使用[random_noise.yaml](../../examples/tutorial/random_noise.yaml)。训练 2 轮，每轮最多 2 个训练 batch 和 1 个验证 batch。模型尚未收敛，图片用于说明输出布局，不作为模型效果或历史复现证据。

按教程命令可生成同类图像。重新导入会产生新的数据身份，合成噪声也受来源身份影响，因此不要求像素或指标与插图完全相同。图中采样间隔为教学数据的真实 2 ms，不适用于其他数据的时间轴。

这里只保留用于文档展示的插图；训练数据、权重和数值结果保存在运行目录。

## SEG C3 完整训练实验

`segc3_loss_curve.png` 和 `segc3_gather_1407.png`、`segc3_gather_1507.png`、`segc3_gather_1607.png` 对应[50轮实验教程](../examples/segc3_random_noise.md)。训练于2026-11-03完成，本次用当前代码对全部201道集重推理，数组及三指标与原记录一致；图像由[绘图示例](../../examples/segc3_random_noise/README.md)直接生成。

曲线来自50轮完整日志；波形来自最佳第49轮权重。三道集按测试顺序首/中/末选定，四列为input、prediction、clean、prediction−clean；残差独立色阶，真实采样间隔8 ms。1507存在明显信号削弱，原样保留。它们是数据实例图，不代表所有数据上的模型效果；源数据和权重不随图片发布，下载入口暂留占位。

## SPBench 首页

[仓库首页](../../README.md)使用 [SPBench 官网](https://spbench.geobrain.org.cn/)的六任务[总览原图](https://spbench.geobrain.org.cn/images/overview.jpg)和点阵标题，收录于 2026-12-24。论文与作者信息见 [arXiv 2609.28925](https://arxiv.org/abs/2609.28925)。

- `spbench/overview.jpg` 为 2000 × 1000 的原始 JPEG。官网更新后可以重新下载核对，保留原比例。
- `spbench/title-light.png` 和 `spbench/title-dark.png` 为官网标题画布在浅色和深色模式下的静态导出。README 用 picture 按主题选择，默认使用浅色版。
- `spbench/site.svg`、`spbench/paper.svg`、`spbench/leaderboard.svg` 为 [Shields.io](https://shields.io/) 生成的静态入口徽章。所有图片随仓库保存，点击入口时再访问对应网站。
