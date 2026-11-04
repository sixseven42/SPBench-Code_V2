# 训练、测试、外部预测与续训

以下命令使用[首次运行](quickstart.md)已经生成的.local/tutorial，环境已激活，工作目录为仓库根。每个新的单次运行必须使用新的output_dir；不要覆盖已有证据。

还没有 runtime 文件时，先从 [configs/runtime/](../configs/runtime/README.md) 选择训练、测试或预测模板。`--runtime` 管理机器路径与资源，不设置网络超参数；模板可直接编辑或复制为同目录的本机配置。

## 四种操作的区别

| 操作 | 输入 | 会训练吗 | 会再划分吗 | 能评价吗 |
| --- | --- | --- | --- | --- |
| train | 实验YAML、训练HDF5、runtime | 是，内部含validation | 首次按配置生成划分 | validation loss，属于网络域 |
| test --manifest | checkpoint、原split_manifest、runtime | 否 | 否，读取原test成员 | 有有效参考时计算完整测试指标 |
| test --source | checkpoint、新HDF5、runtime | 否 | 否，使用来源全部成员 | 有有效参考时计算 |
| predict | checkpoint、新HDF5、runtime | 否 | 否，使用来源全部成员 | 无标签标not_applicable，有参考按绑定配置评价 |

“新数据当测试集”与训练共用导入/处理/模型/逆处理，但不训练、不重新划分；checkpoint的global拟合状态保持。新数据必须满足模型输入、字段语义、时间/形状等合同，不能因为是外部数据就自动转换标签或归一化公式。

## 原测试集与外部测试

```bash
seismic-test .local/tutorial/train/best.pt --manifest .local/tutorial/train/split_manifest.json --preparation existing --runtime .local/tutorial/test-runtime.yaml
seismic-test .local/tutorial/train/best.pt --source .local/tutorial/paired_clean.h5 --preparation existing --runtime .local/tutorial/external_test-runtime.yaml
```

第一条与首次教程相同，若已经跑过不要再次使用其输出目录。第一条评价留出的1集；第二条明确评价全部4集，其中包含训练成员，**仅用于演示全外部来源入口，不能当独立泛化成绩**。真正外部测试请替换为独立采集的配对HDF5。

preparation不能省略：existing消费已有观测；synthetic从完整参考按绑定test流水线生成固定退化。它不是“有标签/无标签”开关。对已有含噪数据再次synthetic会改变观测，应先判断你的材料类型。缺少必要原幅值整集构造条件时明确失败，不能默默切换协议。

## 纯输入预测

```bash
seismic-predict .local/tutorial/train/best.pt .local/tutorial/external.h5 --runtime .local/tutorial/predict-runtime.yaml
```

无需训练数据在线；提供新HDF5和权重即可。输入字段必须满足绑定model_input及处理依赖；CFunet还需真实observed。预测阶段跳过训练专用target/add_noise/trace_mask，不用新数据重拟合global状态。局部gather/trace/patch统计根据当前输入计算并用于逆处理。

## 续训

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

## 从调试转向正式实验

先确认字段、尺寸和完整闭环，再调整batch/网络和epochs。删除max_train_batches、max_validation_batches的调试上限以遍历完整集合；不能把只看1个validation batch的best当完整验证集最优。CPU/GPU在runtime.device选择；用CUDA_VISIBLE_DEVICES确定可见卡，当前教程不包含多机或完整DDP训练。

训练成功先看history是否有有效监督，再检查test的评价总体/输出覆盖；效果判断使用独立参考与一致观测条件，不能只看loss下降。[结果读取](results.md)给出读取代码和状态含义。
