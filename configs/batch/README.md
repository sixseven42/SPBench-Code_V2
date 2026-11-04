# 批量实验入口

这组配置只编排已有train/test/predict，不定义新的网络、损失或指标。完整参数表、恢复合同与扩展见[experiments README](../../src/seismic/experiments/README.md)。

| 文件 | 用途 |
| --- | --- |
| two_seeds.yaml | 两个训练seed，各自训练后测试，四项顺序任务；小模型仅验证流程 |
| predict_only.yaml | 给已有权重和新的外部来源，仅预测，不要求原训练数据 |
| c5_blending.yaml | T02_mod真实代表配置，训练后完整43集测试 |
| runtime.example.yaml | 机器路径与资源模板，实际值不提交Git |

```bash
seismic-batch configs/batch/two_seeds.yaml --runtime /path/my_runtime.yaml
# Reopen the same batch; verified successful jobs are skipped.
seismic-batch configs/batch/two_seeds.yaml --runtime /path/my_runtime.yaml
# Retry failed jobs in new attempt directories.
seismic-batch configs/batch/two_seeds.yaml --runtime /path/my_runtime.yaml --retry-failed
```

未安装命令时用 `python scripts/batch.py`，其余参数相同。stdout返回BatchResult JSON；成功退出0，存在失败/未完成项退出1。查看output_dir/state.json及jobs/可读名称/attempt-N/execution.log定位问题。普通使用填路径和实验参数，不填SHA。

只用到runtime中实际被引用的绑定；two_seeds需要prepared，predict_only需要external和files.model。可以为不同数据添加profiles，再在job.profile中选择；每次一个任务，不自动多GPU并发。seed只改experiment.seed，不修改数据划分/噪声种子。改变配置/资源/输入内容应使用新output_dir；失败的原目录和日志保留。

仅推理结果依旧为原HDF5/指标产物，无标签时指标不适用；D1不生成跨实验指标表。具体输入/目标/恢复含义见各单次配置目录。需要训练续训时按模块README显式指定params.resume及新的训练epochs，不自动猜最后权重。

验证：`.venv/bin/python -m pytest -q tests/workflow/test_batch.py`；真实批量记录见D1验收（维护资料不随本仓库分发）。

执行后可直接收集：`seismic-collect /path/my_batch --output-dir /path/new_report`。无需另写科学配置，输出逐实验CSV、Markdown、JSON；训练loss和测试指标分开，失败/无标签状态保留。也可追加多个独立运行目录；可比性及只读核验边界见[模块D2合同](../../src/seismic/experiments/README.md#d2逐实验结果收集)。
