# 外部数据导入

L01 负责 NPY/NPZ/SEG-Y 解码、索引组织、已有字段配对和来源；通过 L02 保存 HDF5。不进行归一化、切块、构造标签或数据集划分。文件归属：schema.py 参数定义；arrays.py 数组读取；segy.py 字节解码；importer.py 索引/配对/摘要；公开 import_data 与 ImportResult 由 __init__.py 导出。

## 行为和支持范围

NPY/NPZ 为二维 `[trace,time]` 或三维 `[gather,trace,time]`，固定轴顺序，保留 dtype，拒绝 object/pickle。二维产生一个道集，三维按第一轴顺序产生。NPY 使用 mmap；NPZ 每个选定 member 解压一次留在内存，不能宣称整个 NPZ 逐道零拷贝。

SEG-Y 支持 rev0/rev1 常规 3200+400 字节文件头、240 字节道头、文件内等采样点数、已知非负扩展文本头计数。每个源独立识别 endian；不唯一则要求手动指定，不能静默回退。样本编码 1 IBM→float64 精确解码，2/3/8→int32/int16/int8，5→float32；其他编码、rev2+、未知扩展文本头计数、变长道记录明确失败。

header_groups 按用户指定多个整数头字段的 tuple 升序；非连续同键道合并。fixed_traces 每 N 道一组、丢弃不足尾部并计数。道内默认源顺序，可按多个字段稳定升序。source_indices 为零基原始道索引。字段定义 name 相同而 byte/dtype 不同会报错，越过 240 字节边界也报错。

primary_source 提供唯一组织/头信息；所有配对源共享索引，目标自己的分组头不改变配对。数组/数组、SEG-Y/SEG-Y 可配对，混合家族拒绝；数量、形状和已知时间网格需一致。用户保证原始位置关系，导入器不凭 FFID 猜配对。

目标 meaning 显式声明；阶跃 mask 可作为普通数值目标保留。validity_of 显式关联已有字段，源只允许 0/1，保存为同形 bool。真实全零标签不是无效标签。字段缺失不自动生成。含目标与 input-only 分文件。

SEG-Y dt 从微秒转秒，delay 从毫秒转秒；有效源值优先、手动参数仅补缺失，冲突写摘要。geometry=true 显式读取标准 73/77/81/85 字节 X/Y、71 字节 scalar、89 字节 units；positive乘、negative除、0按1；不处理 Z，不自动投影或转米。未选择几何时省略，不能从全零数值猜“坐标不存在”。其他字段可通过 headers 任意选择；不凭名字应用 scalar。

所有源记录 SHA256、NPZ key、原 gather 和源道索引；新的 HDF5 UUID 不改变物理来源记录。摘要记录丢弃道数、各源 endian 和元信息冲突。源大小/mtime/inode 在导入结束检查稳定；调用者不得并发原地改写源。

## 参数表

以下区块由 schema 生成，tests/test_docs.py 精确比对。跨字段约束以 resolve_import 的检查和本节行为为准，不另造科学默认。

<!-- BEGIN GENERATED PARAMETERS -->
### Import

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `sources` | "object" | yes | — | {"additionalProperties": {"additionalProperties": false, "properties": {"endian": {"description": "Per-source SEG-Y endian override.", "enum": ["auto", "big", "little"]}, "format": {"description": "Source decoder; sgy files use segy.", "enum": ["npy", "npz", "segy"]}, "key": {"description": "Required NPZ member, forbidden for other formats.", "minLength": 1, "type": "string"}, "meaning": {"description": "Explicit physical meaning, never inferred from filenames.", "minLength": 1, "type": "string"}, "path": {"description": "Explicit source path, relative to the config file if supplied.", "minLength": 1, "type": "string"}, "related_to": {"description": "Optional existing field relation.", "type": "string"}, "units": {"description": "Optional physical units.", "type": "string"}, "validity_of": {"description": "Store this source as boolean validity of the named field instead of a waveform.", "type": "string"}}, "required": ["path", "format", "meaning"], "type": "object"}, "minProperties": 1, "propertyNames": {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"}} | Field name to explicit source description. |
| `primary_source` | "string" | yes | — | {} | Field whose source establishes organization and source metadata. |
| `organization` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "params"]} |  |
| `trace_order` | "array" | no | [] | {} | Stable ascending within-gather sort; empty preserves source order. |
| `headers` | "array" | no | [] | {} | Additional numeric trace headers to retain. |
| `endian` | "any" | no | "auto" | {"enum": ["auto", "big", "little"]} | Default SEG-Y byte order; auto must yield a unique supported layout. |
| `geometry` | "boolean" | no | false | {} | Read standard SEG-Y source/receiver X/Y, scalar and coordinate units; never Z. |
| `metadata` | "object" | no | {} | {"additionalProperties": false, "required": []} |  |
| `output` | "string" | yes | — | {"minLength": 1} | New HDF5 destination; existing files are never overwritten. |

### Source

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `path` | "string" | yes | — | {"minLength": 1} | Explicit source path, relative to the config file if supplied. |
| `format` | "any" | yes | — | {"enum": ["npy", "npz", "segy"]} | Source decoder; sgy files use segy. |
| `key` | "string" | no | — | {"minLength": 1} | Required NPZ member, forbidden for other formats. |
| `meaning` | "string" | yes | — | {"minLength": 1} | Explicit physical meaning, never inferred from filenames. |
| `units` | "string" | no | — | {} | Optional physical units. |
| `related_to` | "string" | no | — | {} | Optional existing field relation. |
| `validity_of` | "string" | no | — | {} | Store this source as boolean validity of the named field instead of a waveform. |
| `endian` | "any" | no | — | {"enum": ["auto", "big", "little"]} | Per-source SEG-Y endian override. |

### Header

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `name` | "string" | yes | — | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | Stored header name. |
| `byte` | "integer" | yes | — | {"maximum": 239, "minimum": 1} | One-based offset in the 240-byte trace header. |
| `dtype` | "any" | yes | — | {"enum": ["int16", "int32", "uint16", "uint32"]} | Header integer encoding. |

### Metadata

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `dt_seconds` | "number" | no | — | {"exclusiveMinimum": 0} | Fallback sampling interval in seconds. |
| `t0_seconds` | "number" | no | — | {} | Fallback time origin in seconds. |

### Organization: array

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |

### Organization: receiver_lines

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `shot_header` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "byte", "dtype"]} | Contiguous shot identity; retained for whole-shot splitting. |
| `line_header` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "byte", "dtype"]} | Receiver line identity; nonzero values take precedence. |
| `x_header` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "byte", "dtype"]} | Raw receiver X header; coordinate scalar is not applied. |
| `y_header` | "object" | yes | — | {"additionalProperties": false, "required": ["name", "byte", "dtype"]} | Raw receiver Y header; coordinate scalar is not applied. |
| `distance_floor` | "number" | no | 1000.0 | {"minimum": 0} | Minimum raw-coordinate neighbor jump threshold. |
| `median_multiplier` | "number" | no | 5.0 | {"exclusiveMinimum": 0} | Multiplier of the median positive neighbor distance. |

### Organization: header_groups

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `keys` | "array" | yes | — | {"minItems": 1} | Ascending tuple of header grouping keys. |

### Organization: fixed_traces

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `traces_per_gather` | "integer" | yes | — | {"minimum": 1} | Group size; incomplete tail is discarded. |
<!-- END GENERATED PARAMETERS -->

## 最小与真实例子

```yaml
sources:
  input: {path: input.npy, format: npy, meaning: observed}
primary_source: input
organization: {name: array, params: {}}
output: input.h5
```

```yaml
sources:
  input: {path: shots.sgy, format: segy, meaning: observed}
  target: {path: clean.sgy, format: segy, meaning: clean, related_to: input}
primary_source: input
organization:
  name: header_groups
  params:
    keys:
      - {name: line, byte: 13, dtype: int32}
      - {name: ffid, byte: 9, dtype: int32}
trace_order: [{name: sequence, byte: 1, dtype: int32}]
geometry: true
endian: auto
output: paired.h5
```

字节位置只是具体例子，必须按实际文件说明设置。`seismic-import config.yaml` 或 `python scripts/import_data.py config.yaml` 调用相同 API。YAML 路径相对其目录，runtime 只覆盖文件路径。输出存在拒绝，空结果/格式/配对失败无半成品，修复错误后选新输出名重试。

## 扩展、兼容、测试

新增参数：修改 schema 定义→在 importer/decoder 消费→覆盖默认/约束/实际效果→重新生成表。新增格式：扩展 SOURCE.format 与解析器，提供 read/close/shape 或明确索引接口，接共享组织/配对/存储，增加独立原始字节和实际 HDF5 往返测试。新增组织器：在 ORGANIZATIONS 加 schema、实现纯索引分组、验证排序与所有字段同索引；不要重新实现写入器。不把预处理放进导入器。

参考旧库固定提交 2a8525bf4de3ade09f79825c08f50877028055ec 的 tools/array_io.py、tools/segy_read.py、engine/data/denoising.py 和初至配对路径；旧强制 float32、整文件 reshape 和 FFID 限制未迁入。字节定义依据 SEG-Y rev1 常规头规范；本实现不依赖 segyio 的未知格式回退。新库运行不导入旧库。存储只用于原始已存在字段；没有预处理派生 HDF5。

验证：`.venv/bin/python -m pytest -q tests/data/test_import.py tests/data/test_storage.py tests/test_docs.py`。真实数据另设 `SEISMIC_REAL_SEGY=/path/SEG_45Shot_shots1-9.sgy .venv/bin/python -m pytest -q tests/data/test_real_data.py`，读取前 603 原道、9 道逐点独立标量 IBM 解码精确对照；不算完整历史推理复现。

2026-10-30 已用真实 SEG_C3NA 按181–184字节 int32 完整导入104个变道数道集，并独立解码核对全部采样值；示例与边界见 真实变道数验收（维护资料不随本仓库分发）。可重复有界回归：`SEISMIC_C3NA_SEGY=/path/to/SEG_C3NA_ffid_2-1200.sgy .venv/bin/python -m pytest -q tests/data/test_real_data.py -k c3na`。分组字段使用中性名称 group_181，不因文件名将它解释为 FFID。

2026-10-30 已按 receiver_line/receiver_point 双字段分组、四字段稳定升序配置完整导入 Dongfang 292个变道数道集；全部波形与保存道头独立核验通过。配置、HDF5结构及坐标缩放待明确边界见 接收点道集实测（维护资料不随本仓库分发）。

2026-10-30 已通过GeoBrain真实含噪输入/噪声监督目标固定201道配对导入：1809组、每字段(201,625)，两源全部IEEE位模式精确核验及道数/采样点数/dt/t0不匹配拒绝通过。配置与CLI见 真实配对验收（维护资料不随本仓库分发）。

## 初至接收线组织

`receiver_lines.py` 拥有 `receiver_line_groups(headers, params)`；仅组织原始道索引，不切 patch、不分配训练集合。`organization.name=receiver_lines` 在每个连续 shot_header 块内：line_header 存在非零值时按相邻线号变化切段；否则用原始 x_header/y_header 的相邻欧氏距离，超过 `max(distance_floor, median_multiplier × 非零有限距离中位数)` 时切段。没有正距离时不切。先转 float64 再差分避免 int32 溢出，不应用 SEG-Y scalar，不跨炮合并，不把非连续同 FFID 块合并。所有索引为原文件 int64，道头原整数保留。

四个道头定义必填；首批阈值 1000/5 已确认。独立 geometry=true 仍可另外保存 scalar 后坐标，两者含义不混用。trace_order 若显式指定只在已确定的段内排序；Halfmile 配方为空，保留源顺序。配对沿用原位置合同，用户仍需核对目标道头身份；本批真实输入/标签全量身份已单独审计。

真实配置：[import_halfmile.yaml](../../../../configs/first_break/import_halfmile.yaml)，含 FFID9、INLINE189、原 X81/Y85、trace_number13。通过 import_data 的 runtime.sources/output 提供本机路径。后续 split 使用 `unit=field_group,group_fields=[ffid]` 保证同炮各段同集合，patchify 仅在段内切块；不能改用逐段随机划分并声称整炮隔离。

新增组织规则应在 ORGANIZATIONS 注册唯一 schema，由 importer 调用，保留 source_indices 与头字段；补边界、配对、真实导入和 split 消费者验证，不把组织规则写进训练器。验证：`SEISMIC_REFERENCE_ROOT=/path/to/reference .venv/bin/python -m pytest -q tests/data/test_receiver_lines.py tests/data/test_import.py`。
