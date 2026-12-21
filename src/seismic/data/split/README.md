# 统一集合分配

本模块给已有道集或 SampleRef 分配 train/validation/test；不读取波形、不切 patch、不变换数值、不重组存储道集、不判断地质独立性。assignment.py 拥有 SplitManifest、split_dataset、split_sources、load_manifest，schema.py 拥有参数唯一来源。所有任务可使用同一接口。

面向使用者的选择、配置、命令与参数解释见[数据划分手册](../../../../docs/reference/splitting.md)。普通train入口自动规划patch并分配成员；独立test入口目前只接受整道集测试成员，含局部窗口的patch清单会明确拒绝。`split_sources`及独立预览清单是API能力，普通train CLI没有接收外部manifest的参数。

## 参数与返回

`split_dataset(sources, config, *, samples=None)` 的 sources 是路径/DatasetRef/有序列表或select_gathers返回的GatherSelection，config 必填；samples 只在 unit=patch 时为必填 SampleRef iterable，否则必须 None。返回 SplitManifest(sources: tuple[DatasetRef], members: dict[str,tuple[SampleRef]], config: dict, source_overlap_checked: bool)，这些字段均必填。

<!-- BEGIN GENERATED PARAMETERS -->
### Split

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `unit` | "any" | no | "gather" | {"enum": ["gather", "field_group", "patch"]} | Assign gathers, source-local constant-header groups, or preplanned samples. |
| `group_fields` | "array" | no | [] | {"uniqueItems": true} | Stored header names forming a field_group tuple. |
| `assignment` | "any" | yes | — | {"enum": ["sequential", "random", "explicit"]} | Unit allocation algorithm. |
| `ratios` | "array" | no | — | {"maxItems": 3, "minItems": 3} | Positive weights in train/validation/test order; normalized before largest-remainder allocation. |
| `counts` | "array" | no | — | {"maxItems": 3, "minItems": 3} | Exact unit counts summing to all selected units. |
| `seed` | "integer" | no | — | {"minimum": 0} | Explicit PCG64 seed for random assignment only. |
| `members` | "object" | no | — | {"additionalProperties": false, "required": ["train", "validation", "test"]} | Explicit unit indices in deterministic source/gather order; cover every unit exactly once. |
<!-- END GENERATED PARAMETERS -->

unit 顺序为来源列表顺序、文件内 gather_order；field_group 以首次出现顺序建立单位，同一来源内同 tuple 合并，一个道集内字段必须恒定，不能取第一道冒充。比例按单位数而非道数计算，正权重先归一化再用最大余数法，余量同分按 train/validation/test 顺序。随机使用显式 PCG64 seed，最终单位索引与 sample refs 写入 manifest，不只保存 seed。

显式 members 使用上述单位顺序的零基索引，必须恰好覆盖所有选定单位一次。独立来源用 split_sources({train:...,validation:...,test:...})，不再次切分。任何集合为空报出调整建议。

## 来源隔离与状态

按源 SHA256、NPZ key、原 gather/道/时间窗口检查已知跨集合重叠，重复导入获得新 UUID 也不能逃过检查。窗口左闭右开，同集合重叠允许，跨集合重叠拒绝。存储同一位置无来源信息时仍检测；低层手写 HDF5 未提供外部来源则 source_overlap_checked=false，不能宣称已排除跨文件源重叠。校验不证明地质独立。

划分记录 `statistic_population=training_members_only`，本模块不拟合统计；后续 pipeline 必须真正消费这个边界，不能仅有该字符串就宣称归一化无泄漏。patch 规划由后续样本构造器负责，此处可接显式 SampleRef。

`manifest.save(path)` 原子 no-clobber 写 JSON；`load_manifest(path, *, sources=None)` 校验格式、源 revision、形状和隔离，文件修改需重新规划。没有隐式训练/推理副作用或逆变换。新输入预测应独立于训练 split。

## 最小与完整例子

```python
from seismic.api import split_dataset
manifest = split_dataset("data.h5", {"assignment": "sequential", "counts": [8,2,2]})
manifest.save("split.json")
```

```python
from seismic.api import split_dataset, split_sources
by_ffid = split_dataset(["a.h5", "b.h5"], {
    "unit": "field_group", "group_fields": ["ffid"],
    "assignment": "random", "ratios": [0.8,0.1,0.1], "seed": 42,
})
independent = split_sources({"train": ["train.h5"], "validation": ["val.h5"], "test": ["external.h5"]})
```

所有例子需已有非空足量数据。按字段分组需导入时保留该字段。来源相同而窗口相交会明确失败；不能只换 HDF5 文件名。

扩展参数先修改 SPLIT_SCHEMA 和 resolve_split，随后修改实际分配、manifest 和文档生成测试。新增单位只生成 SampleRef 分组，复用分配与隔离；新增分配算法需保存实际成员并测试离散身份精确一致。新增来源关系需扩展 provenance 与隔离测试，不能删除跨集合检查。旧比例取整默认不直接继承，旧来源无元信息不猜科学身份。

验证：`.venv/bin/python -m pytest -q tests/data/test_split.py tests/test_docs.py`；覆盖三种单位、余量/数量/显式/随机、多源独立集合、修订失效及同源窗口相交。

真实GeoBrain配对数据已验证保留201道/集、保存9—12字节ffid、按field_group/ffid整体划分：9个FFID各含201个道集，验证配置counts=[3,3,3]、seed=42得到各603个道集且FFID互不交叉；保存/重载清单一致。该配置仅用于技术核验，不是正式实验比例。配置及证据见 真实配对与FFID划分验收（维护资料不随本仓库分发）。


## F08组合验收

已有patch单位与processing局部max_abs归一化已通过专项验证；报告和公开API例子（维护资料不随本仓库分发）说明先规划引用、按比例/数量随机分配、清单重放、逐patch归一化及逆恢复。相同seed精确复现实际身份；同一道集允许不相交窗口分属不同集合。stride=size仍可能因末尾贴边造成跨集合相交，现有行为是报错，不是告警或自动重新分组。当前split和load_manifest扫描来源文件全部道集元信息；选取少数patch不意味着索引扫描也局限于这些道集。

定向命令：`.venv/bin/python -m pytest -q tests/processing/test_patch_split_normalization.py tests/data/test_split.py tests/test_docs.py`。新增组合测试不改变参数schema、分配算法或隔离政策。


F09按patch分配后训练窗口全局归一化亦已通过专项验收，见总体与执行顺序（维护资料不随本仓库分发）。同一道集跨集合时，global拟合仍只能消费train的具体窗口；读取整道集不代表允许统计全部点。训练内部重叠计出现次数，跨集合重叠拒绝。命令：`.venv/bin/python -m pytest -q tests/processing/test_patch_split_global_normalization.py tests/data/test_split.py tests/test_docs.py`。


## 筛选后的成员分配

先调用select_gathers，再把GatherSelection传给split_dataset；本模块仍只分配成员，筛选规则由data.selection拥有。field_group只将保留道集归组，空组消失，比例/数量按筛选后单位；显式索引指筛选后顺序，原gather_id不重编号。patch单位须先仅对selected.keys规划SampleRef；传入被排除/未知道集的引用会失败，需按筛选结果重建样本。

`split_sources(sources_by_partition, *, selection=None)`的selection为可选{name,params}筛选规则，默认None保持旧行为；每个独立集合分别筛选且必须非空，再沿用原source列表顺序组合。筛选报告以config.selection存入manifest，load_manifest按源元信息重算并核对报告/成员，不接受被篡改的排除清单或违反门槛的成员。源修改仍需新的revision/清单。

```python
from seismic.api import select_gathers, split_dataset
selected = select_gathers("data.h5", {"name":"min_traces","params":{"minimum":16}})
manifest = split_dataset(selected, {"assignment":"random","ratios":[0.8,0.1,0.1],"seed":42})
```

多源真实组合及参数表见[selection](../selection/README.md)和configs/interpolation。扩展筛选只注册selection组件，不修改分配算法；改变报告字段同时更新load_manifest核验。验证：`.venv/bin/python -m pytest -q tests/data/test_selection.py tests/data/test_split.py tests/test_docs.py`。

迁移 HDF5 后可用 `load_manifest("split_manifest.json", sources=["new/a.h5", "new/b.h5"]).save("moved.json")`。sources 为可选的完整源列表，默认读取原路径。提供替代路径时只打开新文件，按 file_id、revision 和道集数匹配并恢复原顺序，再检查筛选及成员。重导入的文件不能替换原身份。
