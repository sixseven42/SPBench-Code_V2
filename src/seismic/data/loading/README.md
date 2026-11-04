# 按需样本加载与规则批次

dataset.py 拥有 GatherDataset、BatchRecord、collate_samples；复用 storage 整道集访问和 processing.Pipeline，不解析原始格式、不实现归一化数值、不分集合。PyTorch 是本模块可选训练依赖，纯导入 API 不要求安装它。

| 参数／接口 | 类型／必需／默认 | 作用与限制 |
| --- | --- | --- |
| GatherDataset: sources, samples, pipeline | 路径/DatasetRef/有序列表；SampleRef序列；Pipeline，均必填 | 既有来源与已分配/规划窗口，不全文件转换 TensorDataset |
| stage | train/validation/test/predict，必填 | 控制有序步骤和无标签预测投影 |
| states | step_id→NormalizationState dict，可选 None | 复用已拟合状态，不在 worker 重新拟合全局 |
| field_mapping | role→stored_field dict，可选 None | 显式别名；已有同名不同值拒绝覆盖；预测可缺 target |
| cache_bytes | 非负 int，可选 67108864 | 每 worker 已准备道集 ndarray 的 LRU 字节预算；超预算单道集不缓存 |
| set_epoch: epoch | 必填非负int，bool非法 | 首轮0；改变时清除已处理道集缓存，同轮重复调用保留缓存；必须在创建该轮worker前调用 |
| collate_samples: views | ProcessingView 非空序列，必填 | 同字段/同 patch shape 堆叠；fields 转 float32 `[B,1,H,W]`；validity 保持 bool |
| BatchRecord | fields: dict、structural: Tensor、label_validity: dict、sample_refs: tuple、views: tuple，均必填 | tensor 与真实窗口/各样本处理状态一起交付；观测 mask 是独立 fields 项 |

首次取样才在当前 worker 打开只读 HDF5；fork 后按 PID 重新开句柄，清理继承句柄不会解除父进程的读锁；spawn 序列化不包含句柄/缓存。父进程若已读取样本，worker 退出后其读锁仍保留，需调用父进程 dataset.close() 才允许更新元信息。close() 释放，析构也清理。cache_peak_bytes/read_count 是当前进程观测值，不冒称 worker 总 RSS；预算不包含 Python 对象和当前活动大数组，最大道集仍需内存。

最小例子：

```python
from torch.utils.data import DataLoader
from seismic.api import open_dataset, load_manifest, resolve_config
from seismic.processing import Pipeline
from seismic.data.loading import GatherDataset, collate_samples
manifest = load_manifest("split.json")
config = resolve_config("examples/tutorial/experiment.yaml", runtime={"output_dir":"/tmp/loader-example"})
pipeline = Pipeline(config.scientific["data_pipeline"])
with open_dataset(manifest.sources) as store:
    fitted_states = pipeline.fit(manifest, store)
dataset = GatherDataset(manifest.sources, pipeline.expand_manifest(manifest).members["train"],
                        pipeline, stage="train", states=fitted_states)
loader = DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=collate_samples)
batch = next(iter(loader))
dataset.close()
```

真实使用由 `seismic.api.train` 建立训练/验证 Dataset；外部预测用同一 Dataset 和 stage=predict，固定 batch 不需要网络接受变长道集。完整可执行例子见 [根 API](../../README.md) 和 configs/random_noise。

新增字段：在记录中声明 axes/meaning、在 role mapping 显式映射、在模型输入 adapter 消费；结构有效性、标签有效性、观测 mask 不得合并。新增缓存参数同时维护键/失效/PID 生命周期、文档和 0/2 worker 对照。新增可变布局须扩展 collate 合同和 shape 校验，不靠广播绕过。

验证：`.venv/bin/python -m pytest -q tests/training/test_loading_models.py tests/workflow/test_workflow.py`。0/2 workers 身份与数值精确相同、有界 ndarray 缓存、关闭句柄以及真实训练覆盖；不声称多 GPU 已验收。


## E01字段映射和mask分工验收

已有字段seismic/supervision可通过field_mapping={input: seismic, target: supervision}映射；对应FieldSpec、validity及字段provenance一起传递，未作为映射目标的原字段仍保留。每个映射都读取原始记录中的源，不依赖映射顺序；同值字段允许映射，源未声明validity时按全有效处理，不能残留旧角色的mask；源无字段provenance时也移除旧角色的来源信息。同名不同值仍拒绝覆盖。同步切片使用同一SampleRef。collate将波形、0/1标签和观测mask字段均转float32，0/1精确保值；structural/label_validity保持bool。观测缺失不等于标签无效，监督范围仍由structural∩label_validity决定；当前并未提供任意int64分类标签布局。

E01报告（维护资料不随本仓库分发）包含最小/真实配置、HDF5角色映射、validity/补齐/观测mask分离和无标签预测证据。验证：`.venv/bin/python -m pytest -q tests/processing/test_paired_field_processing.py tests/training/test_loading_models.py tests/test_docs.py`。本轮未改变接口/参数/缓存或扩展方式。


E03轮次生命周期：GatherDataset初始epoch=None，不自动猜第几轮。标准runner对存在轮次依赖的训练流水线在每轮创建DataLoader之前调用set_epoch，epoch随prepare_gather进入ProcessingView，再传给patch。set_epoch变化时清空已处理缓存；相同epoch保持缓存，close后重读仍按同一身份重建。固定流水线的标准runner不设置epoch，保留跨轮缓存行为；验证不刷新噪声。

手动逐轮最小例子：

```python
for epoch in range(2):
    dataset.set_epoch(epoch)
    for batch in DataLoader(dataset, batch_size=2, num_workers=2,
                            persistent_workers=False, collate_fn=collate_samples):
        pass  # Consume the batch in the shared trainer.
```

完整配方见tests/fixtures/configs/random_noise/synthetic_gather.yaml。当前epoch为进程内上下文；自行使用persistent_workers=True时，父进程set_epoch不会更新已存活的worker副本，因此本接口要求重新创建worker（标准runner已如此执行），不承诺持久worker轮次同步。新缓存/随机组件扩展须测试相同轮次缓存、跨轮失效、0/2worker、重排/无缓存一致和resume；命令`.venv/bin/python -m pytest -q tests/processing/test_synthetic_noise.py tests/training/test_loading_models.py`。

## 已准备测试道集

`dataset.py` 的 `PreparedGatherDataset(view, samples, pipeline, *, stage, states=None)` 用于共享测试执行器。view 是已准备的单道集 ProcessingView，samples 为 SampleRef 序列，pipeline 为原 Pipeline，stage 为 test/predict，均必填；states 默认 None，global 时传冻结状态。`__getitem__` 只调用原 prepare_sample，输出与 GatherDataset 相同；close 无额外句柄要释放。无新注册名，不接受缓存预算：只持有一个活动道集，worker 得到该视图而不重读 HDF5/重新加噪。

最小调用为 `PreparedGatherDataset(view, refs, pipeline, stage="test", states=saved)`，配合原 collate_samples/DataLoader。真实入口是 api.evaluate_test，配方见 [验证配置](../../../../configs/validation/README.md)。字段、shape/dtype、逆状态与失败遵循 Pipeline；仅当 view.key 和 ref.key 一致才能切片。扩展保持相同 BatchRecord/prepare_sample，不复制归一化/模型逻辑。`tests/workflow/test_test_execution.py` 检查 0/2 workers、跨归一化范围观测身份及外部标签独立性；原 GatherDataset 缓存 API 不变。
