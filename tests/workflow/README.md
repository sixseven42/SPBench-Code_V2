# 独立进程闭环、结果评价与旧实现对照

本目录按能力归属组织验收，独立公式和共用构造在../helpers；不从其他测试模块导入。

`test_supervision_roles.py`通过公开NPZ导入和训练入口验证：训练/验证目标含义不匹配时拒绝保存权重；匹配标签与只在测试集不同的标签不阻止训练；映射clean后不继承旧target的无效mask，损失历史和模型参数与无旧target的对照逐值一致。字段元信息顺序独立及fork/spawn父读锁由`training/test_loading_models.py`覆盖。

运行：`.venv/bin/python -m pytest -q tests/workflow`。外部数据条件、容差规则、路径迁移和扩展方式由[测试入口](../README.md)拥有。测试生成数据使用临时目录，不入Git；仅所选外部条件显式启用真实源。

`test_inference_contract.py`覆盖B阶段解释/评价组件、新旧波形配置身份、先拼接后恢复的共享状态、概率与漏检、HDF5多轴字段、采样信息混合、三个归一化范围的训练及无训练源新进程预测、公开初至CLI，以及旧初至概率拼接/取点/评价公式对照。可选旧源码只在测试加载，不参与正式运行。

`test_c2b_workflow.py`用四份公开面波配置检查实际噪声监督、独立clean评价、连续/续训及移走训练源后的无标签进程预测；`test_paired_replay.py`检查两份固定成对历史协议、来源/轴/有效性/FFID漂移、归一化相减顺序与pooled指标和冻结比较预算。真实GPU完整测试及历史材料证据另见C2b报告，不由夹具测试替代。

C4a：test_c4a_workflow.py 对三份公开初至配置执行训练、续训、原test和隐藏训练源后的新进程无标签推理；test_c4a_legacy.py 对照旧纯指标/loss核、绝对初至窗口、漏检及尾批汇总、固定协议与冻结比较失败。共用数据构造归helpers，不导入其他test模块。真实完整Halfmile和GPU重推理证据归C4a报告。

C4b的test_c4b_workflow.py对四公开smoke执行普通训练/续训/完整test与隐藏训练源的新进程无标签预测；原test_c4a_legacy.py继续承载同一Halfmile历史评价家族，新增HUNet辅助loss精确对照与四份固定协议检查。GPU完整数据和正式权重独立记录，不由机械夹具代替。

C5：`test_c5_workflow.py`覆盖混叠共享训练/续训、完整test、隐藏训练源后的无标签新进程预测及六任务公开配方解析；`test_blending_replay.py`覆盖局部输入统计、直接clean输出、共接收点身份、SafeSNR旧核、冻结比较拒绝及原U-Net批次身份。旧评价仅在显式SEISMIC_REFERENCE_ROOT时进入测试子进程，生产不导入旧库。

D1的`test_batch.py`验证串行API编排：单次/批量数值一致、配置冻结/资源绑定、失败重试与依赖阻塞、显式续训、无标签已有权重推理、完成回执/状态中断窗口、真实子进程互斥与SIGKILL恢复、源/产物漂移拒绝和CLI。它不验证D2指标汇总或多机调度。


test_full_waveform.py验证原幅值四scalar、EB/FB旧数学、真实dt、共同参考分区及无效边界；test_training_monitor.py验证普通/DDPM监控隔离、恢复后整集指标、周期保存与普通续训。
