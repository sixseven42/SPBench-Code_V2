# 实验前道集筛选

core.py拥有GatherSelection、select_gathers、resolve_selection及selection.REGISTRY；本模块只按元信息决定实验成员，不修改HDF5、不重编号、不读取波形、不分集合、不切patch、不拟合统计。__init__.py为公共导出。

<!-- BEGIN GENERATED PARAMETERS -->
### Minimum traces

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `minimum` | "integer" | yes | — | {"minimum": 1} | Minimum original traces per eligible gather, inclusive; before padding or degradation. |
<!-- END GENERATED PARAMETERS -->

`select_gathers(sources,config)`两项必填。sources为路径/DatasetRef/有序列表或已打开的GatherStore；config为注册组件{name,params}。返回GatherSelection(sources: tuple, infos: dict, component: dict, excluded: tuple)，字段均必填；keys是保留的有序GatherKey，to_dict()返回component、included和excluded清单，每成员包含原key和trace_count，排除项另有reason。infos为保留道集的describe元信息，无波形副本。使用已打开store时不关闭调用者句柄，否则函数负责关闭。

min_traces按原始二维trace/time形状的道数判断，minimum为包含边界的正整数。补齐、人工缺失均不改变筛选依据；HDF5无损保留所有成员。空结果报错提示降低门槛或换数据。无data.selection配置时不执行筛选，旧配置/状态身份不新增默认键。

最小例子：

```python
from seismic.api import select_gathers, split_dataset
selected = select_gathers("data.h5", {"name": "min_traces", "params": {"minimum": 2}})
manifest = split_dataset(selected, {"assignment": "sequential", "ratios": [0.8,0.1,0.1]})
```

完整配置片段（至少3个筛选后单位）：

```yaml
data:
  source_alias: prepared
  roles: {reference: reference}
  selection: {name: min_traces, params: {minimum: 16}}
  split: {unit: field_group, group_fields: [ffid], assignment: random, ratios: [0.8,0.1,0.1], seed: 42}
```

筛选发生在FFID分组/patch规划/分配之前；同组中仅达到门槛的道集参与，组数按筛选后非空组计算。显式成员索引指筛选后单位，存储gather_id不改变。完整可运行插值配方见tests/fixtures/configs/interpolation/synthetic_gather.yaml。

训练保存selection.json并嵌入split manifest；独立预测使用checkpoint绑定的同一筛选组件，在当前输入上重新判定并保存selection.json，预测/评价只针对included。excluded有明确记录，不伪装成未覆盖预测；不加载原训练源。当前科学overrides接口仍未实现，不临时修改推理门槛。全排除不写空预测结果；旧来源文件不被修改。

扩展：增加参数时修改MIN_TRACES_SCHEMA、谓词消费、边界/身份测试及schema表。增加筛选器时用REGISTRY.register("selection",name,schema,implementation)，implementation(info,params)返回None表示保留，返回原因字符串表示排除；只使用describe元信息，保持稳定身份和顺序。不得借筛选计算标签统计或重排波形。新增筛选状态须另定义生命周期，当前规则无拟合状态或逆操作。

兼容：这是新实验选择规则，不重写历史划分；已有未配置实验原样执行。验证：`.venv/bin/python -m pytest -q tests/data/test_selection.py tests/data/test_split.py tests/test_docs.py`，覆盖门槛/顺序/ID、全排除、无波形读取、划分计数、清单验证与训练/预测绑定；离散值精确比较。
