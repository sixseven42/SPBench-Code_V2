# 公共 Python 包

`seismic` 是可独立安装的新包；不在运行时导入参考旧库。当前公开能力包括数据导入、存储、修订、集合划分，以及首批普通模型的配置解析、共享训练和独立预测。算法由子模块拥有，`api.py` 只提供公共入口，`cli.py` 只解析命令。

## 调用面与生命周期

| API | 参数（类型；必填／默认） | 返回与效果 |
| --- | --- | --- |
| `import_data(config, *, runtime=None)` | config: dict 或 YAML 路径，必填；runtime: dict，可选 None，只接受 output 和 sources 路径覆盖 | `ImportResult(dataset: DatasetRef, summary: dict)`；关闭并原子发布后返回；字段参数见 [importers](data/importers/README.md) |
| `open_dataset(sources)` | 路径、DatasetRef 或有序列表，必填 | `GatherStore`，必须 `with`，完整道集读取；见 [storage](data/storage/README.md) |
| `update_metadata(source, patch, *, expected_revision)` | source: 路径或 DatasetRef；patch: 元信息 mapping；expected_revision: 正整数；均必填 | 同路径、新 revision 的 DatasetRef；不改波形 |
| `split_dataset(sources, config, *, samples=None)` | sources 同上；config 必填；samples: SampleRef 序列，默认 None，patch 单位时必填 | `SplitManifest`；不读波形、不切 patch；见 [split](data/split/README.md) |
| `split_sources(sources_by_partition)` | train/validation/test 对应来源列表，必填 | 直接使用独立来源，不再次比例切分 |
| `load_manifest(path)` | 已保存 JSON 路径，必填 | 验证当前来源修订和已知位置隔离后返回 manifest |

字段／dtype／身份见 [records](data/README.md)。数据 API 不进行归一化、训练、恢复或评价，没有隐式模型状态。

## 最小与完整用例

安装后运行：

```python
from seismic.api import open_dataset
with open_dataset("data.h5") as store:
    first = store.read(store.keys[0])
    print(first.fields["input"].shape)
```

真实使用先通过 `seismic-import import.yaml` 导入，再按集合分配：

```python
from seismic.api import import_data, split_dataset
result = import_data("import.yaml", runtime={"output": "/tmp/example-new.h5"})
manifest = split_dataset(result.dataset, {
    "unit": "gather", "assignment": "random", "ratios": [0.8, 0.1, 0.1], "seed": 42,
})
manifest.save("/tmp/example-split.json")
```

该例要求道集数量足以保证三集合非空；重复执行需新输出名。路径覆盖不改变科学参数，YAML 内相对路径按 YAML 所在目录解析。API mapping 内相对路径按当前工作目录解析。

## 扩展与兼容

新增参数应先改 owning schema，再实现消费、加有效／失败测试、生成参数表。新增 API 应调用已有模块、添加薄 CLI（需要时）、返回可序列化引用，并覆盖清理／失败路径。现有 train/predict/resolve_config 由同一模块执行；collect_results结果收集见下文；选定历史 U-Net 翻译见 compat/README.md，不要将所有规划签名当成已实现。旧文件与权重不能直接作为新 HDF5 打开；数据经明确导入，不猜旧配置。

验证：`.venv/bin/python -m pytest -q`；所有纯数据验证使用 CPU。真实数据选项见 [tests](../../tests/README.md)。


## 普通训练与独立预测

`resolve_config(config, *, runtime=None, overrides=None)` 返回 ResolvedConfig；`train(config, *, runtime=None)` 和 `predict(checkpoint, source, *, runtime=None, overrides=None)` 返回 RunResult。前面的 config 可是 YAML/dict/ResolvedConfig；checkpoint 为严格新格式路径，source 为外部来源。runtime 执行时至少提供新 output_dir，训练另需 sources 别名绑定；overrides 非空当前报未实现，必须提供明确完整配置而非静默覆盖权重科学状态。

```python
from seismic.api import train, predict
run = train("examples/tutorial/experiment.yaml", runtime={
    "sources":{"prepared":"/data/paired.h5"}, "output_dir":"/tmp/new-train", "device":"cpu",
})
prediction = predict(run.artifacts["checkpoint"], "/data/external_input.h5", runtime={"output_dir":"/tmp/new-predict"})
```

安装训练依赖：`pip install -e '.[train,test]'`；纯数据 API 仍不导入 torch/matplotlib。详细参数/失败/恢复/扩展见 [config](config/README.md)、[training](training/README.md)、[inference](inference/README.md)、[outputs](outputs/README.md)。波形与初至的六任务代表范围已经验收，全部历史条件和更多后处理不由代表路径代替；当前状态见项目总计划。

`predict` 另有 `compatibility=None` 可选参数（dict/YAML），默认普通无标签路径；指定所选历史配方后严格解释已有权重。完整实例及边界见 [compat](compat/README.md)。


`select_gathers(sources,config)`是纯数据公共入口，返回GatherSelection；两参数必填，sources为路径/DatasetRef/有序列表/已打开GatherStore，config为selection组件块。先筛选再split_dataset(selected,...)，不改原文件。完整字段/参数/扩展/失败见[data/selection](data/selection/README.md)。训练配置data.selection和独立预测复用同一实现；已有API未配置时行为不变。最小用例：`selected=select_gathers("data.h5",{"name":"min_traces","params":{"minimum":2}})`；真实示例tests/fixtures/configs/interpolation/synthetic_gather.yaml。测试test_selection.py、test_trace_mask.py与test_docs.py覆盖本入口、清单和模型闭环。

`evaluate_test(checkpoint, *, preparation, manifest=None, source=None, runtime=None)` 提供共享测试评价，返回 RunResult。preparation 必填 existing/synthetic，manifest 与 source 恰选一个；前者只跑权重绑定划分的 test，后者跑全部合格外部来源、不划分。要求匹配评价参考；无标签继续 predict。完整参数、产物、失败及扩展见 [inference](inference/README.md)，九种组合命令见 [validation](../../configs/validation/README.md)。

## 单机顺序批量实验

`run_batch(config, *,runtime,retry_failed=False)`由api惰性导入experiments；config/runtime支持dict或YAML路径，runtime必填。返回BatchResult，串行调用原train/evaluate_test/predict，已成功项核验后跳过，失败项显式重试写入新attempt。无任务私有训练循环；完整参数/状态/路径/限制见[experiments](experiments/README.md)，最小与真实清单见[batch](../../configs/batch/README.md)。D2提供`collect_results(sources, *,output_dir)`与`seismic-collect`：读取批量或单次结果，输出逐实验CSV/Markdown/JSON；不重推理、不跨seed统计，缺证据不宣称可比。参数/结果字段/失败行为见同一owner文档。
