# 数据记录与模块边界

`records.py` 拥有记录类型和原始字段校验；`importers/` 读取外部格式；`storage/` 持久化与访问；`selection/` 在实验前筛选成员；`split/` 只分配集合；`loading/` 按需加载与组batch。归一化、训练和结果业务由各自模块拥有。HDF5 可以保存变道数道集，不要求整文件组成规则三维张量。

## 记录参数与形状

以下 dataclass 字段由 `tests/test_docs.py` 对照代码检查完整性；类型／默认以 dataclass 声明为准，无第二套科学默认。

| 类型 | 字段（类型；默认） | 约束与作用 |
| --- | --- | --- |
| GatherKey | file_id: str；revision: int；gather_id: int，全部必填 | 存储身份，文件 UUID、正修订、零基道集索引；不能用 gather_id 跨文件寻址 |
| DatasetRef | path: str；file_id: str；revision: int；count: int，全部必填 | 可移动路径与预期身份、道集数量；打开校验身份与修订 |
| FieldSpec | axes: tuple[str,...]；meaning: str，必填；units: str或None=None；related_to: str或None=None | axes 为不重复 trace/time/channel；meaning 非空；关系引用实际存在字段；units 未知省略 |
| GatherRecord | fields: dict；specs: dict；source_indices: ndarray，必填 | 每字段恰有 FieldSpec；数值非空；trace/time 对齐；source_indices 一维非负唯一整数，每个真实道一个 |
| GatherRecord | sampling: dict={}；headers: dict={}；geometry: dict={}；validity: dict={}；provenance: dict={}；key: GatherKey或None=None | 独立实例默认 mapping；sampling 只接受正 dt_seconds 与有限 t0_seconds；headers/geometry 数值 [trace]；validity bool 且与关联字段同形，不广播；provenance 可 JSON 序列化 |
| SampleRef | key: GatherKey；sample_id: str；trace_start: int；trace_stop: int；time_start: int；time_stop: int；original_shape: tuple[int,int]；patch_shape: tuple[int,int]，全部必填 | 左闭右开真实窗口，限于原道集；patch_shape 可大于真实范围表示右侧补齐；不允许空窗口；这里只记录，不执行切块 |

基础数据至少一个 `[trace,time]` 字段，dtype 保留 bool／整数／浮点／复数。低层结果 kind 可以 `[trace]`，但完整 PredictionRecord 与结果来源／覆盖合同尚待 T10，不能把它当成结果业务 API 已完成。非有限波形允许存储，后续数值计算负责明确检查；元信息不能是 JSON NaN。

## 用例

```python
import numpy as np
from seismic.data import FieldSpec, GatherRecord
record = GatherRecord({"input": np.ones((3,8), dtype=np.float32)},
                      {"input": FieldSpec(("trace","time"), "observed")}, np.arange(3))
record.validate()
```

真实配对在同一记录中增加 `fields["target"]` 与 `specs["target"] = FieldSpec(("trace","time"), "clean", related_to="input")`，并提供同形 bool `validity["target"]`（需要时）。不同道集可以分别为 `(201,625)`、`(180,625)`，每条记录内部配对形状仍须一致。没有 target 时不填假值。

扩展：新增记录字段先说明消费者与生命周期，在 records.py 添加类型／默认／校验，同步存取、参数表、往返与无效关系测试。新增物理 meaning 可通过 FieldSpec 表达，不能更名暗改科学含义；消费者后续声明能力。新增模块必须拥有自己的 README，不复制写入器或划分算法。

兼容：记录不是旧 ndarray/TensorDataset 的无条件包装；没有隐式轴转换或旧格式猜测。推理数据仍可使用无标签 GatherRecord，原始存储不自动回写派生标签。验证：`.venv/bin/python -m pytest -q tests/data/test_storage.py tests/data/test_split.py tests/test_docs.py`。
