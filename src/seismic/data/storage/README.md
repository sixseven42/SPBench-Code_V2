# HDF5 道集存储

`hdf5.py` 是唯一 HDF5 存取实现；不解析 SEG-Y、不切块、不归一化、不编排训练与结果指标。文件采用 execution-1 的 `seismic-next`/schema_version=1 格式，每道集独立 group、显式 gather_order、无压缩；source_indices 存为 int64，波形保留 dtype。kind 为 dataset/result；结果业务合同见 outputs/README.md。kind=result 时可写根 /run 以及逐道集 source_key/source_positions，业务层负责传入明确含义与覆盖字段，底座仍只负责保存与读回。

## 接口和参数

| 接口／参数 | 类型／必需／默认 | 约束及作用 |
| --- | --- | --- |
| write_dataset: destination | path，必填 | 新文件；已有目标拒绝覆盖 |
| write_dataset: records | GatherRecord iterable，必填 | 顺序流式写入；字段定义一致，至少一道集 |
| write_dataset: provenance | dict 或零参数 callable，可选 None | 文件来源 JSON；callable 在记录耗尽后调用，用于最终摘要与源稳定性检查 |
| write_dataset: kind | str，可选 `dataset` | dataset 或 result；返回 DatasetRef |
| GatherStore: sources | 路径／DatasetRef 或有序 iterable，必填 | 多源逻辑连接；重复身份报错，DatasetRef 修订不符报错 |
| GatherStore.read/describe: key | GatherKey，必填 | read 返回完整 GatherRecord；describe 只读 shape/specs/索引/头值/采样/来源，不读取波形 |
| update_metadata: source | path 或 DatasetRef，必填 | 必须为已存在的新格式文件 |
| update_metadata: patch | dict，必填 | 恰含非空 gathers；键是既有 gather_id；每项是非空 sampling/headers/geometry/validity mapping；禁止修改 waveform/specs |
| update_metadata: expected_revision | 正 int，必填 | 排他锁内比较；返回同 file_id、新 revision 引用 |

`GatherStore.keys/refs` 保持源列表和文件内顺序；`len`、read、describe、迭代要求 context 已打开。describe 返回 key、kind、shapes、specs、source_indices、sampling、headers、provenance。只读访问不改变 HDF5 内容。

## 生命周期与失败

新文件写入同目录临时文件，关闭/fsync 后以硬链接原子发布；即使另一个未遵守锁的进程抢先创建目标，也不会覆盖。失败清理本次临时文件。POSIX 本地文件系统需支持 flock、hard link、atomic rename；未声明对所有网络文件系统都提供相同保证。

持久 `.lock` 旁文件用于合作式共享读锁/非阻塞排他写锁，不能删除正在使用的锁文件。首次访问的目录需可创建旁文件；复制到只读介质时需预先提供可打开的旁锁，此版尚无外部锁目录配置。元信息补充/显式纠正采用 copy-on-write，保持路径/file_id、revision+1、追加 history；需要完整文件副本空间。不会在打开的 reader 下修改。失败不发布修改，旧缓存和 manifest 因 revision 不符需显式重建。

锁记录创建进程；fork 子进程关闭继承的句柄时只释放自己的文件描述符，不显式解除父进程的锁。多进程加载通过 GatherDataset 在各 worker 中重新打开来源；父进程已有 reader 在 worker 退出后继续持锁，关闭所有 reader 后才允许更新元信息。此行为不增加文件格式字段或运行参数。

## 最小与真实例子

```python
from seismic.api import open_dataset
with open_dataset("data.h5") as store:
    for key in store.keys:
        print(store.describe(key)["shapes"])
        gather = store.read(key)
```

```python
from seismic.api import update_metadata, open_dataset
new_ref = update_metadata("data.h5", {"gathers": {"0": {
    "sampling": {"dt_seconds": 0.004},
    "geometry": {"source_x": [10.0,10.0], "receiver_x": [20.0,25.0]},
}}}, expected_revision=1)
with open_dataset(new_ref) as store:
    assert store.refs[0].revision == 2
```

例子假设第 0 个道集恰有两道。元信息新增字段先修改 records 校验与本模块 patch 校验，再覆盖保存/读回/修订/失败原文件不变测试；文件布局变更必须版本化，不能静默解释旧版。新增 writer 复用 write_dataset，不另写 HDF5 层。推理也可读取 input-only 记录，存储不执行逆处理。

验证：`.venv/bin/python -m pytest -q tests/data/test_storage.py`；ragged、多源、精度、失败清理、发布竞争、锁、修订和未改波形均有实际 HDF5 测试。
