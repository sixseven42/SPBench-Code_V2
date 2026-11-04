# 已有含噪和干净配对数据的小例子

用CPU和自动生成的小数据完成：导入 → U-Net训练 → 测试 → 无标签预测 → 查看结果。本例只训练两批，用于熟悉操作。

## 1. 安装环境

先完成[安装](installation.md)，并在仓库根目录激活环境。此例读取已有含噪/干净配对数据；若想从干净数据合成噪声并了解配置细节，请读[U-Net 随机噪声压制](examples/random_noise.md)。

## 2. 准备小数据

```bash
python examples/tutorial/prepare.py --output .local/tutorial
```

脚本生成4个32道×32样点的含噪/干净配对道集，并调用公共导入接口写入HDF5。主要文件：

| 文件（相对于.local/tutorial/） | 用途 |
| --- | --- |
| `source.npz`、`import_paired_clean.yaml` | 原始教学数组与可查看的导入设置 |
| `paired_clean.h5` | 训练与测试数据，含input和干净target |
| `external.h5` | 仅含input的预测演示；取自同一教学数组，不是独立效果测试集 |
| `train-runtime.yaml`、`test-runtime.yaml`、`predict-runtime.yaml` | 数据路径、输出目录和CPU资源 |

脚本还生成其他任务的教学材料，见[文件说明](../examples/tutorial/README.md)。`--output`必须是新目录；重复运行请换名，并同步修改后续命令中的路径。

## 3. 训练

```bash
seismic-train examples/tutorial/experiment.yaml --runtime .local/tutorial/train-runtime.yaml
```

[experiment.yaml](../examples/tutorial/experiment.yaml)逐项注释网络、处理和训练设置；runtime只填写机器路径与资源。本例按2/1/1道集划分训练/验证/测试，先按输入道集归一化，再切16×16 patch；小U-Net训练1轮，最多2个训练batch、1个验证batch。

命令成功后，`.local/tutorial/train/`中有`best.pt`权重、`history.json`损失记录和`split_manifest.json`实际划分。正式实验使用[任务配置](../configs/README.md)，不沿用本例的小模型与批数上限。

## 4. 测试

```bash
seismic-test .local/tutorial/train/best.pt --manifest .local/tutorial/train/split_manifest.json --preparation existing --runtime .local/tutorial/test-runtime.yaml
```

`--manifest`选择训练时留出的1个完整测试道集。`existing`表示直接使用已有含噪输入，不再加噪。预测逐patch反归一化后拼接，在原幅值上计算MSE、MAE和SNR；结果写入`.local/tutorial/test/`。

## 5. 预测无标签输入

```bash
seismic-predict .local/tutorial/train/best.pt .local/tutorial/external.h5 --runtime .local/tutorial/predict-runtime.yaml
```

权重提供网络配置和处理状态，输入不重新划分或训练。结果在`.local/tutorial/predict/`；没有标签时`metrics_status`为`not_applicable`，仍保存预测和图片。

## 6. 查看结果

直接打开`.local/tutorial/test/gather_00000.png`查看波形，打开`metrics.csv`查看测试指标。数值预测保存在`predictions.h5`，读取方法见[结果指南](results.md)。

把三次运行汇总到一个新目录：

```bash
seismic-collect .local/tutorial/train .local/tutorial/test .local/tutorial/predict --output-dir .local/tutorial-report
```

打开`.local/tutorial-report/results.md`或`results.csv`，应有训练、测试、预测共3条记录。训练loss与测试指标分列，无标签预测的指标留空。短训练不保证降噪效果，流程成功以命令完成及产物齐全为准。

下一步：照[数据准备](data.md)导入自己的文件，再按[六任务配置](../configs/README.md)选择实验；有标签的新测试数据使用`seismic-test --source`，见[运行指南](running.md)。命令找不到先检查环境是否激活；输出目录已存在请换新目录，其他问题见[排错](troubleshooting.md)。
