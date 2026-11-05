# 公共命令入口

这里只解析参数并调用所属公共 API，算法归数据模块；已提供train/infer/test及D1单机顺序batch；D2提供只读逐实验结果汇总。

| 命令 | 参数／类型／默认 | 输出与失败 |
| --- | --- | --- |
| `python scripts/import_data.py CONFIG` 或 `seismic-import CONFIG` | CONFIG: YAML 路径，必填，无默认 | stdout ImportResult JSON；写入一个新 HDF5，失败非零退出 |
| `python scripts/update_metadata.py SOURCE PATCH --expected-revision N` 或 `seismic-metadata` | SOURCE: HDF5路径；PATCH: YAML路径；N:正整数；均必填 | stdout 新 DatasetRef JSON；锁/修订/patch 无效不修改原文件 |

参数细节及最小/配对真实例子见 [importers](../src/seismic/data/importers/README.md)；元信息例子见 [storage](../src/seismic/data/storage/README.md)。需先安装包；CLI 不自动寻找旧配置、文件名或字段含义。

新增 CLI 参数先补所属 schema 与 API 消费，再接 argparse，不能在脚本内实现算法。新增独立流程需配套 API/文档/子进程验证。验证：`.venv/bin/python -m pytest -q tests/data/test_import.py tests/test_docs.py`，并运行 `seismic-import --help`、`seismic-metadata --help`。


`python scripts/train.py CONFIG --runtime PROFILE`（或 seismic-train）接受必填实验 YAML 和机器资源 YAML；`python scripts/infer.py CHECKPOINT SOURCE [SOURCE ...] --runtime PROFILE`（或 seismic-predict）接受必填新 checkpoint、有序外部来源和资源 YAML。全部路径参数无默认，stdout 为 RunResult JSON；实际算法调用 api.train/predict。最小与真实配方见 configs/random_noise/README.md；runtime 字段见 config owner，未实现的覆盖不在脚本猜测。

测试 `.venv/bin/python -m pytest -q tests/workflow/test_workflow.py` 验证新进程真实训练和独立无标签预测。失败非零退出；已创建运行目录留下 failed receipt，不覆盖既有目录。新增参数仍遵守所属 schema/API/薄入口同步原则。

历史实例仍用 infer.py/seismic-predict，新增可选 `--compatibility RECIPE`（YAML 路径，默认不指定）；仅解析并传给 api.predict，不在 CLI 导入具体模型或实现算法。普通调用不变；[完整运行示例](../configs/reproduction/README.md)。

`python scripts/test.py CHECKPOINT (--manifest SPLIT | --source SOURCE [SOURCE ...]) --preparation {existing,synthetic} --runtime PROFILE`（安装后 `seismic-test`）调用 api.evaluate_test。CHECKPOINT/SPLIT/SOURCE/PROFILE 均为路径，preparation 必填无默认；manifest 与 source 恰选一个。前者验证原 test 成员，后者不划分；existing 不再次退化观测，synthetic 固定生成 test 观测。stdout 为 RunResult JSON，失败非零且有已创建目录时保留失败记录。参数表、失败与真实命令见 [inference](../src/seismic/inference/README.md) 和 [九组合配置](../configs/validation/README.md)，新进程验证在 tests/workflow/test_test_execution.py。

`python scripts/batch.py CONFIG --runtime PROFILE [--retry-failed]`（安装后`seismic-batch`）调用api.run_batch。CONFIG为批量清单，PROFILE为批量资源/文件绑定，均必填；retry-failed默认false。只编排现有API，stdout为BatchResult JSON，完整成功退出0，未完成退出1。清单/路径/中断恢复及显式续训见[batch配置](../configs/batch/README.md)和[模块合同](../src/seismic/experiments/README.md)。

`python scripts/collect.py SOURCE [SOURCE ...] --output-dir OUTPUT`（安装后`seismic-collect`）调用api.collect_results。SOURCE为批量或单次运行目录，OUTPUT为输入树外的新目录，均必填；相对路径按当前目录。输出CSV/Markdown/JSON，stdout为行数与产物路径。收集成功退出0，invalid证据行写出后退出1；已有实验失败或历史对照失败仍如实收集，不等于汇总工具失败。不推理、不跨seed统计；完整字段/身份/锁/缺证据行为见[结果收集合同](../src/seismic/experiments/README.md#d2逐实验结果收集)。验证：`.venv/bin/python -m pytest -q tests/workflow/test_collection.py`。


文档维护命令：`python scripts/generate_guide_reference.py [--missing | --check]`。不带选项生成中文参数页；--missing列出缺中文说明；--check只读核验页与实际schema一致，过期时非零退出。没有模型训练或数据修改。归一化与数据划分参考采用逐参数小节，参数区仍从各自唯一schema生成；选择说明、例子和公式正文可独立编辑。说明源/覆盖清单见[教程维护](../docs/development/README.md#维护参数手册)。


独立验证图集：`python scripts/visualize.py CONFIG --runtime PROFILE [--watch] [--retry-failed]` 或 `seismic-visualize`，调用 `seismic.visualization.visualize`。读已有权重和 validation 清单，不训练。完整参数、状态和输出见[模块说明](../src/seismic/visualization/README.md)，用户步骤见[图集教程](../docs/visualization.md)。参数表生成/检查：`python scripts/generate_visualization_reference.py [--check]`；新 schema 独立维护，不改实验参数生成器。
