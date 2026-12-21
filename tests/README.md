# 测试入口

所有测试面向新库；旧库仅在显式characterization中作为数值参考。整理不改变测试的公式、断言、阈值或外部数据条件。

| 目录 | 覆盖 | 运行 |
| --- | --- | --- |
| data/ | 导入、HDF5、筛选/划分及可选真实SEG-Y | `.venv/bin/python -m pytest -q tests/data` |
| processing/ | 归一化、目标、噪声、mask、gain/clip、patch/集合隔离 | `.venv/bin/python -m pytest -q tests/processing` |
| training/ | 模型、显式输入/辅助输出、损失、更新、续训及CPU loss分布式数学 | `.venv/bin/python -m pytest -q tests/training` |
| workflow/ | 独立进程闭环、评价、历史replay及旧实现对照 | `.venv/bin/python -m pytest -q tests/workflow` |
| special/ | 隔离Pix2Pix/DDPM旧新数学、严格权重、独立生命周期与普通注册表不变 | `PYTHONPATH=src .venv/bin/python -m pytest -q tests/special` |
| test_schema.py、test_docs.py | schema、默认值与参数文档一致性、安装/API依赖 | `.venv/bin/python -m pytest -q tests/test_schema.py tests/test_docs.py` |
| helpers/ | 共用数据构造、独立公式、测试专用网络与fixture | 非业务代码、不单独收集，见[说明](helpers/README.md) |

完整回归：`.venv/bin/python -m pytest -q`。新测试按实际职责放入相应目录；共享函数放helpers，不从另一个test_*.py文件导入。公共fixture在所属conftest显式导入（需要pytest发现而无直接调用时使用同名as别名），不靠测试收集顺序注册。

## 外部条件

| 环境变量 | 类型/默认 | 作用 |
| --- | --- | --- |
| SEISMIC_REFERENCE_ROOT | 路径，可选；缺省skip相关对照 | 旧库纯数学/模型/损失characterization |
| SEISMIC_DDP_SMOKE | 字符串，可选；设置1启用 | 两进程CPU Gloo/DDP loss数学，不代表完整runner |
| SEISMIC_REAL_SEGY | 路径，可选；缺省skip | 真实SEG45 rev1 IBM有界读取 |
| SEISMIC_C3NA_SEGY | 路径，可选；缺省skip | 真实181字节字段变道数读取 |
| SEISMIC_DONGFANG_H5 | 路径，可选；缺省skip | 已导入的receiver_line/receiver_point/source_line三字段道集 |
| SEISMIC_GEOBRAIN_PAIR_H5 | 路径，可选；缺省skip | 已导入的201道/集含噪/噪声配对及FFID |
| 各SEISMIC_*_AUDIT_DIR | 可选输出目录 | 对应测试的JSON证据，默认不写长期文件 |

其他历史材料条件由workflow/test_replay.py明确检查。数据/权重不可用的测试保留skip，不伪造通过。标准已有本机数据路径见.local/README.md；不把机器路径写进科学配置。

## 比较与完成范围

身份、mask、数组顺序与同条件续训/进程预测精确比较。处理float32通常rtol=1e-5、atol=1e-6×幅值尺度，float64通常rtol=1e-10、atol=1e-12×尺度；测试中更严格的独立统计及强gain误差界保持原值。旧BCE/Dice/HUNet损失标量/梯度rtol=2e-6、atol=2e-7，仅解释float32归约重排，不用于放宽历史重推理。

具体范围和公式证据在报告索引（维护资料不随本仓库分发）；整理前测试覆盖记录（维护资料不随本仓库分发）保留原分项说明。代表性测试网络不算生产网络迁移，流程成功不代表模型效果或历史结果复现。

## 路径兼容与扩展

原tests/test_NAME.py按下表新目录运行，函数名和参数化身份保留；无需保留重复测试入口。旧文档命令已同步，memory中的旧命令属于历史记录。`__file__`定位仓库根目录及独立进程导入均已同步；多进程worker使用稳定包路径。

新增辅助函数：先搜索helpers，复用已有数据/公式；确有共用需求再抽取，原测试直接导入，不复制科学实现。新增fixture说明作用域/参数和外部条件。新增模型扩展示例只在测试中注册，每个独立进程显式导入注册函数，不能污染生产注册表。

| 旧文件 | 当前路径 |
| --- | --- |
| test_import.py | [data/test_import.py](data/test_import.py) |
| test_storage.py | [data/test_storage.py](data/test_storage.py) |
| test_split.py | [data/test_split.py](data/test_split.py) |
| test_selection.py | [data/test_selection.py](data/test_selection.py) |
| test_real_data.py | [data/test_real_data.py](data/test_real_data.py) |
| test_loading_models.py | [training/test_loading_models.py](training/test_loading_models.py) |
| test_ddp_loss.py | [training/test_ddp_loss.py](training/test_ddp_loss.py) |
| test_model_input_contract.py | [training/test_model_input_contract.py](training/test_model_input_contract.py) |
| test_training_contract.py | [training/test_training_contract.py](training/test_training_contract.py) |
| test_workflow.py | [workflow/test_workflow.py](workflow/test_workflow.py) |
| test_replay.py | [workflow/test_replay.py](workflow/test_replay.py) |
| test_characterization.py | [workflow/test_characterization.py](workflow/test_characterization.py) |
| test_evaluation.py | [workflow/test_evaluation.py](workflow/test_evaluation.py) |
| test_processing.py | [processing/test_processing.py](processing/test_processing.py) |
| test_pipeline.py | [processing/test_pipeline.py](processing/test_pipeline.py) |
| test_input_owned_normalization.py | [processing/test_input_owned_normalization.py](processing/test_input_owned_normalization.py) |
| test_observed_mask_normalization.py | [processing/test_observed_mask_normalization.py](processing/test_observed_mask_normalization.py) |
| test_patch_global_normalization.py | [processing/test_patch_global_normalization.py](processing/test_patch_global_normalization.py) |
| test_patch_split_normalization.py | [processing/test_patch_split_normalization.py](processing/test_patch_split_normalization.py) |
| test_patch_split_global_normalization.py | [processing/test_patch_split_global_normalization.py](processing/test_patch_split_global_normalization.py) |
| test_paired_field_processing.py | [processing/test_paired_field_processing.py](processing/test_paired_field_processing.py) |
| test_constructed_targets.py | [processing/test_constructed_targets.py](processing/test_constructed_targets.py) |
| test_gather_gain_and_clipping.py | [processing/test_gather_gain_and_clipping.py](processing/test_gather_gain_and_clipping.py) |
| test_synthetic_noise.py | [processing/test_synthetic_noise.py](processing/test_synthetic_noise.py) |
| test_trace_mask.py | [processing/test_trace_mask.py](processing/test_trace_mask.py) |


共享测试执行新增 `workflow/test_test_execution.py`：原test成员/篡改拒绝、九组合原幅值恢复oracle、外部existing/synthetic、无训练源/标签独立性、0/2 workers、CLI、全缺失patch和不支持的patch清单边界。真实九组短训练和全量测试见报告（维护资料不随本仓库分发）。


C1组件验证位于training/test_c1_components.py（旧模型/损失数值与梯度、严格加载和L1有效总体）及workflow/test_c1_workflow.py（公开配置、真实优化、续训、原test、无源新进程预测）。旧源码比较通过SEISMIC_REFERENCE_ROOT启用；真实三组完整测试见C1报告（维护资料不随本仓库分发）。

C2a组件专项在training/test_c2a_components.py，旧源码对照同样需SEISMIC_REFERENCE_ROOT；SCRN实际计算需要scrn extra，未安装时相关旧新/闭环用例条件skip，参数校验和其他网络仍执行。workflow/test_c1_workflow.py复用一个循环覆盖C1/C2a共六个网络；workflow/test_replay.py覆盖各固定历史配方及共享批次。真实GPU短训练/完整测试与三历史实验另见C2a报告（维护资料不随本仓库分发）。

D2的`workflow/test_collection.py`覆盖普通/历史结果显式投影、评价身份分组、训练loss隔离、失败/无标签/无有效总体、只读锁和快照/回执核对、CSV/Markdown/JSON及CLI；真实53条运行读取核对见D2报告（维护资料不随本仓库分发）。汇总无需Torch/Matplotlib导入的条件也用独立进程检查。


教程验证：`python -m pytest -q tests/test_guides.py tests/test_docs.py`。test_guides使用可生成的教学数组，检查schema全参数中文覆盖/链接、准备材料拒绝覆盖、首次CLI闭环、续训/批量、六任务和CFunet，以及四类开发扩展的数值/梯度/严格加载/新进程注册；不需要私人数据或旧库。

当前完整回归证据见T16最终验收（维护资料不随本仓库分发）：2026-11-03启用上表全部来源和可选依赖，931 passed、0 skipped。真实处理用例按已有定义取有界道集，不等于全量效果或历史权重重新推理；CPU两进程loss测试仍不代表完整DDP runner。

特殊流程S2新增28项，含旧DDPM/DDIM采样与RNG逐值对照、完整标签边界、clean-only合成测试、隐藏训练源的独立预测；旧源码比较同样需SEISMIC_REFERENCE_ROOT。完整回归与真实历史证据见S2报告（维护资料不随本仓库分发）。

S2b新增`special/test_ddpm_blending.py`覆盖现有T02_comp协议选择、两个历史CSV身份/显示精度、SafeSNR、配对训练与全外部/无标签预测；数学复用已有组件，原混叠回归保持，详见S2b报告（维护资料不随本仓库分发）。

S3新增`special/test_ground_roll_ddpm.py`验证双变量网络/双L1梯度与更新、三状态调度、两路DDPM/DDIM及RNG、最终步、完整标签、独立容器、带平移归一化差值恢复、无源新进程预测与全外部评价。旧源码数学对照需SEISMIC_REFERENCE_ROOT；生成参数表和导入配置同样校验。共享编排提取的旧新训练与真实Pix2Pix回归证据见S3报告（维护资料不随本仓库分发）。

测试小配置已归入[fixtures/configs](fixtures/configs/README.md)，教学共用配置见[examples/tutorial](../examples/tutorial/README.md)；正式实验和历史推理按六任务查找。迁移不改变测试断言/容差或配置科学内容。

推送和拉取请求的 CPU 检查见 [smoke.yml](../.github/workflows/smoke.yml)。安装 `.[test,dev]` 后用 `python -m pytest -q tests/test_guides.py tests/workflow/test_test_execution.py tests/workflow/test_collection.py tests/workflow/test_validation_interval.py tests/workflow/test_interpolation_replay.py` 复跑。包含自生成数据、命令行训练与续训、独立预测、评价、扩展注册和结果收集。需要本地历史材料的对照可跳过。
