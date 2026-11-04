# 添加自己的模型、损失、处理或评价

面向能编写Python/PyTorch、了解数组形状和梯度的开发者。普通方法复用共享训练/推理；新网络并不需要复制一套train.py。本章用四个很小的教学组件展示接入，不新增生产注册名或改变现有数学。

## 文件与合同

实现放在[extensions.py](../../examples/tutorial/extensions.py)，完整配置是[extension.yaml](../../examples/tutorial/extension.yaml)，入口是[run_extension.py](../../examples/tutorial/run_extension.py)。四组件全部参数由其schema生成到[扩展参数表](../reference/extensions.md)，含类型、必填、默认和中文影响说明，不在本章另定义一套默认。

| 示例 | 实现与注册位置 | 输入、输出与状态 |
| --- | --- | --- |
| tutorial_affine | nn.Module；models.REGISTRY的model族 | float32[B,C,trace,time]→同形Tensor；gain/bias为可训练标量，严格保存加载 |
| tutorial_scaled_mse | LossDefinition；training.REGISTRY的loss族 | 依赖target、结构/标签有效mask；objective与LossTerm.weight同时乘系数 |
| tutorial_scale | Transform；processing.REGISTRY的processing族 | 对input/target有效位置乘固定factor；补齐保持0；每步保存factor，逆变换相除 |
| tutorial_mse | WaveformEvaluation子类；evaluation.REGISTRY | 复用原幅值MSE/有效性/无标签规则；固定只选mse，reference_field可配 |

模型和loss在网络域执行，评价在逆处理/拼接后的原幅值域执行。tutorial_scale不拟合统计，不缩放mask，不创建标签，示例使用patch_then_merge。所有示例只有显式register()才注册，导入没有全局生产注册副作用。

## 实际运行

从仓库根目录执行；先用quickstart的prepare生成.local/tutorial（更新后的prepare还会生成extension运行资源）。然后：

```bash
python -m examples.tutorial.run_extension train examples/tutorial/extension.yaml --runtime .local/tutorial/extension-train-runtime.yaml
python -m examples.tutorial.run_extension test .local/tutorial/extension/train/best.pt --manifest .local/tutorial/extension/train/split_manifest.json --preparation existing --runtime .local/tutorial/extension-test-runtime.yaml
python -m examples.tutorial.run_extension predict .local/tutorial/extension/train/best.pt .local/tutorial/external.h5 --runtime .local/tutorial/extension-predict-runtime.yaml
```

这个入口只做注册、选择已有CLI，参数原样转交，不实现训练循环。每条都是独立新进程；预测时再次register很关键。checkpoint保存配置和数值状态，不打包任意Python实现；直接用未注册的seismic-predict会明确报unknown component。

应得到可重载的best.pt、只含mse的原幅值测试指标与无标签预测not_applicable。小仿射网络不是有实用效果的去噪网络；本例验证扩展方式、梯度、逆处理与日志一致性。

## 逐类添加步骤

**模型：** 先检查是否已有相同实现或可配置变体；定义forward关键字、通道/轴/尺寸限制和Tensor或结构化输出；写唯一schema并注册构造器；使用field_mapping/channel_concat与tensor/structured适配；补最小完整配置、真实消费者、梯度/形状/严格重载与独立进程预测。不能靠strict=False解决参数不匹配。[模型合同](../../src/seismic/models/README.md)。

**损失：** 先明确所需字段、辅助输出、有效总体和归约；用LossDefinition声明fields/population/auxiliary，返回LossResult及具名LossTerm。反向传播objective和日志统计必须一致；样本数/元素数/批次数不能混用。非逐元素新损失需单独定义mask科学含义，不能把缺标签填0后调用FFT/SSIM。示例只是复用MSE并同步缩放，测试检查无效NaN排除和梯度。[训练合同](../../src/seismic/training/README.md)。

**处理：** 定义属于整道集还是patch、阶段/字段依赖、是否构造监督、是否拟合/依赖epoch，以及状态和逆处理。实现Transform.validate/apply/inverse，必要时声明requires_full_gather、constructs_supervision、uses_gather_context或uses_epoch；注册schema，保留有序步骤id。数据拟合只能使用训练总体，验证/test/predict复用；局部状态按view保存，恢复顺序须验证。示例只演示固定倍数可逆处理，不足以替代复杂统计拟合设计。[处理合同](../../src/seismic/processing/README.md)。

**评价：** 明确结果域、参考字段/语义、有效/覆盖总体、单位、无标签/无有效总体行为和聚合；注册schema与组件；校验与解释器的域匹配。示例继承现有MSE的evaluate/aggregate，避免复制公式。新增指标则需独立数值真值、漏检/非有限/空总体验证，并同步结果收集适配，否则不能声称新指标已可汇总。[评价合同](../../src/seismic/evaluation/README.md)。

优化器/调度器新增时还要验证state_dict与resume；输入/输出适配新增时要声明预测依赖、主结果和辅助映射；数据格式/组织新增时复用统一HDF5，不把划分与归一化塞入导入器；新的结果字段复用PredictionField和事务输出，定义axes、dtype、单位、覆盖/有效性。分别从[模块导航](README.md)找到所属README，不为每任务复制基础模块。

仅当优化/采样生命周期本身不同才使用特殊策略，如GAN交替更新或扩散采样。本章介绍普通组件扩展；已接入的Pix2Pix与DDPM使用独立的[特殊流程入口](../../configs/special/README.md)，其实现和扩展规则见[特殊模块](../../src/seismic_special/README.md)。

## 验证与维护

```bash
python -m pytest -q tests/test_guides.py
python scripts/generate_guide_reference.py --check
```

测试实际运行教学数据、六任务及CFunet、四组件组合训练/测试/新进程预测，检查数值恢复、严格重载、梯度/日志和缺注册失败。生产数学不随教程改变；真实效果或历史对照仍需对应数据/权重/报告。

扩展正式进入库时，更新所属README、schema、中文参数说明、完整配置和测试；运行生成器补齐手册并核对注册覆盖。新增科学行为先说明当前/拟议规则、影响与未决问题，与维护者明确范围后实施并验证。
