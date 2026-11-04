# 批量实验和历史复现

批量适合重复执行已有配置，历史复现适合核对指定旧实验。两者都复用共享API；它们不代替你定义数据/目标/评价条件。

## 两个seed的顺序批量

首次教程的数据准备生成batch-runtime.yaml，绑定教学配对数据。直接运行已有清单：

```bash
seismic-batch configs/batch/two_seeds.yaml --runtime .local/tutorial/batch-runtime.yaml
seismic-collect .local/tutorial/batch --output-dir .local/tutorial-batch-report
```

四项依次是seed42训练/测试、seed43训练/测试。每项id用于引用前项checkpoint和split_manifest；没有隐式参数笛卡尔积。batch替换experiment.seed，不替换split/noise/mask各自seed，所以改变训练初始化不会自动改变测试观测。

科学清单说明config、seed、preparation与引用；runtime.profiles提供设备/数据路径，files提供外部checkpoint/manifest。参数全表见[批量手册](reference/batch.md)，完整例子见[批量配置目录](../configs/batch/README.md)。只推理已有模型可用predict_only.yaml，不必先加入train任务。

## 输出、重试与恢复

批量根目录保存plan.json、state.json、batch_result.json；每项位于jobs/任务id/attempt-0001，含request.json、execution.log、completed.json及run目录。失败/中断尝试保留。

相同命令再次运行，会核验原计划、输入和成功产物后跳过已完成项。修改输入、资源或科学配置应使用新批量目录；不会借旧身份覆盖结果。失败项主动重试加--retry-failed；成功项不会重新跑。

```bash
seismic-batch configs/batch/two_seeds.yaml --runtime .local/tutorial/batch-runtime.yaml --retry-failed
```

中断重试不是自动续训；需要从某epoch继续，显式在新清单中指定resume权重绑定，并增加总epochs。状态互斥保护同一目录，当前单机顺序执行，不是多GPU并行调度。具体失败阻塞、on_failure与恢复合同见[experiments owner](../src/seismic/experiments/README.md)。

## 复现旧参数需要什么

严格加载对应旧权重是必要步骤，还须匹配原数据组织、输入/标签、归一化、patch/批次、输出恢复、参考和指标域。只加载参数却改了这些条件，得到不同分数不一定是网络移植错误；反之流程成功也不证明旧指标对齐。

本库只对已接入的指定历史协议提供compatibility配方，不兼容任意旧脚本或旧容器。执行仍只用新库组件，不调用旧推理流程。固定协议中的SHA用于自动核对选定材料，不要求用户填写，也不约束普通训练/预测文件名。

完整操作见[历史配方目录](../configs/reproduction/README.md)：先按明确组织导入指定原始材料，然后传权重、HDF5、runtime和recipe。例如命令形态为：

```bash
seismic-predict /weights/model.pt /data/seg45.h5 --runtime /runs/replay-runtime.yaml --compatibility configs/reproduction/random_noise/segc3_unet.yaml
```

上述路径是占位，必须具有该固定配方绑定的真实材料；不能用教学数组替代。GPU批次/设备条件见对应配方与报告。普通新checkpoint预测不传--compatibility。

推理产物summary/receipt记录实际协议；与冻结基准的对照需使用该历史流程说明的比较命令，不能仅凭predict退出0宣称comparison通过。各任务的材料来源与已验证条件由[历史推理入口](../configs/reproduction/README.md)提供。

收集多个历史/普通结果使用seismic-collect显式列目录。不同旧协议的归一化域、batch归约和HUNet side test loss可能不同；比较状态与科学可比性分别保留。没有对应权重或未批准的条件不自动扩成必须复现项目。
