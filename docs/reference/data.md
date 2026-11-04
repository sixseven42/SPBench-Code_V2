# 参数手册：数据导入、组织与划分

本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。

参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。

组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。

## import

导入已有原始字段并保存统一HDF5；输入为NPY/NPZ/SEG-Y，输出逐道集[trace,time]及来源/头信息。仅数据准备阶段执行，不划分、不归一化。最小与配对例子见[数据准备](../data.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/data/importers/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `sources` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": "键为用户命名；值结构见 schema/下级路径", "minProperties": 1, "propertyNames": {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"}} | 导入后字段名到源文件说明的映射。例如 input 与 target 可来自同一NPZ的不同数组；字段名供后续roles引用，不凭文件名判断干净/噪声。 |
| `sources.<名称>.path` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 原始文件路径。使用导入YAML时相对该文件目录解析；Python dict中的相对路径按当前目录。换路径前核对字段配对，不改变源文件。 |
| `sources.<名称>.format` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["npy", "npz", "segy"]} | 原文件解码方式；扩展名.sgy也写segy。选错会导致解码失败；数组需按道、时间轴准备，不自动转置。 |
| `sources.<名称>.key` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minLength": 1} | NPZ压缩包内数组键，例如input；只有NPZ必须填写，NPY和SEG-Y禁止填写。键不是HDF5字段名，后者由sources的名称决定。 |
| `sources.<名称>.meaning` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 声明物理含义，例如observed、clean、noise或first_break_step_mask。它参与监督/评价匹配，改名称不能把噪声数组变成干净数组。 |
| `sources.<名称>.units` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 可选物理单位字符串，例如波形的已知单位；未知时省略。只记录元信息，不自动换算幅值。 |
| `sources.<名称>.related_to` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 声明与哪个已有字段关联，例如target关联input；记录关系不进行时间对齐或道重排，原始配对须由使用者确认。 |
| `sources.<名称>.validity_of` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 将这个0/1数组保存为指定字段的有效性。1表示该标签/数值存在；不是插值的观测mask，也不能把真实零幅值当无效。 |
| `sources.<名称>.endian` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"enum": ["auto", "big", "little"]} | 单个SEG-Y源的字节序，优先于顶层endian；auto识别不唯一时按文件说明指定big或little。数组源不得填写。 |
| `primary_source` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 指定用哪个波形源决定道集组织、原始索引及道头。配对源共享同一索引；不能选validity字段作为主源。 |
| `organization` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 源道如何组织为道集，选择array/header_groups/fixed_traces/receiver_lines及对应params；导入组织不负责划分训练集合或切patch。 |
| `organization.name` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["array", "receiver_lines", "header_groups", "fixed_traces"]} | 注册组件名称，区分大小写，例如SCRN；对应params由该组件定义。历史固定块可能限制为唯一名称，以本行约束为准。 |
| `organization.params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 所选组件的参数字典，详见同名组件小节。无参数时写空字典{}，不要把网络参数写进损失或处理块。 |
| `trace_order` | `"array"`；单位见中文说明 | 否（可能条件必填） / [] | {"items": "各元素字段见下级路径"} | 道集内部按列出的道头做稳定升序排序；多个字段依次比较。空列表保持原始顺序，改变顺序也会改变后续空间邻接含义。 |
| `trace_order[].name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | 保存到HDF5中的道头名称，可用作划分group_fields或排序。名称须与实际byte/dtype对应，不能仅凭名称推断FFID。 |
| `trace_order[].byte` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"maximum": 239, "minimum": 1} | 240字节道头中的一基起始字节，不是零基数组索引。示例9指第9字节；需连同整数宽度检查没有越过道头。 |
| `trace_order[].dtype` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["int16", "int32", "uint16", "uint32"]} | 道头整数类型及宽度；int有符号、uint无符号，16/32代表位数。选择错误可能改变分组，须依据文件头定义。 |
| `headers` | `"array"`；单位见中文说明 | 否（可能条件必填） / [] | {"items": "各元素字段见下级路径"} | 额外保留的数值道头定义列表。需要后续整炮划分时，应在这里保留相应FFID；不是只导入波形后再猜。 |
| `headers[].name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | 保存到HDF5中的道头名称，可用作划分group_fields或排序。名称须与实际byte/dtype对应，不能仅凭名称推断FFID。 |
| `headers[].byte` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"maximum": 239, "minimum": 1} | 240字节道头中的一基起始字节，不是零基数组索引。示例9指第9字节；需连同整数宽度检查没有越过道头。 |
| `headers[].dtype` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["int16", "int32", "uint16", "uint32"]} | 道头整数类型及宽度；int有符号、uint无符号，16/32代表位数。选择错误可能改变分组，须依据文件头定义。 |
| `endian` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "auto" | {"enum": ["auto", "big", "little"]} | SEG-Y默认字节序；auto必须找到唯一支持的布局。不能把自动识别失败理解为默认big，需核查文件格式。 |
| `geometry` | `"boolean"`；单位见中文说明 | 否（可能条件必填） / false | {} | 是否按标准字节读取源/接收点X/Y及坐标scalar、单位。仅X/Y；会应用scalar，但不自动坐标投影或转米。 |
| `metadata` | `"object"`；单位见中文说明 | 否（可能条件必填） / {} | {"additionalProperties": false} | 时间采样等补充元信息块。只补缺失信息，已知源信息优先；不执行重采样或改变波形长度。 |
| `metadata.dt_seconds` | `"number"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"exclusiveMinimum": 0} | 采样间隔，单位秒且须大于0。仅作缺失时补充值，例如0.002为2毫秒；会影响增益和秒单位到时。 |
| `metadata.t0_seconds` | `"number"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {} | 第一个采样点的时间，单位秒。仅作缺失时补充值；不要把样点编号直接填写为秒，未知时应保留未知。 |
| `output` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 新HDF5输出文件路径。目标已存在会报错；替换数据应选择新文件，不覆盖已有实验来源。 |

## split

把已有道集/恒定道头组/预规划窗口分配到train/validation/test；只决定成员，不变换幅值。manifest记录实际成员，后续训练和测试使用同一身份。单位、道头、比例与指定成员见[数据划分手册](splitting.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/data/split/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `unit` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "gather" | {"enum": ["gather", "field_group", "patch"]} | 集合分配的单位：gather按道集，field_group按同一来源的恒定道头组合，patch按已规划窗口。它决定隔离层级，不能将分段随机划分称为整炮隔离。 |
| `group_fields` | `"array"`；单位见中文说明 | 否（可能条件必填） / [] | {"items": {"type": "string"}, "uniqueItems": true} | 组成分配单位的已保存道头名称列表；仅field_group需要非空。每个道集内这些字段必须恒定，无法用第一道冒充整集标识。 |
| `assignment` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["sequential", "random", "explicit"]} | sequential按单位顺序分配；random先按显式seed打乱；explicit使用给定索引。更改算法会更改成员，需新实验身份。 |
| `ratios` | `"array"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"items": {"exclusiveMinimum": 0, "type": "number"}, "maxItems": 3, "minItems": 3} | 训练/验证/测试的三个正权重，按此顺序填写。按分配单位而非道数计算，用最大余数法取整；与counts二选一，不保证小数据的每集都非空。 |
| `counts` | `"array"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"items": {"minimum": 1, "type": "integer"}, "maxItems": 3, "minItems": 3} | 训练/验证/测试的三个精确单位数，总和必须等于全部选定单位数。例如[2,1,1]需要4个单位；不是每批样本数。 |
| `seed` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 0} | 仅random分配时使用的非负随机种子，控制PCG64成员打乱；顺序或显式分配时不要填写。它与训练初始化seed分开。 |
| `members` | `"object"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"additionalProperties": false} | explicit分配的三组零基单位索引；须完整覆盖且无重复，顺序由源/道集或字段组确定。索引不是SEG-Y里显示的炮号。 |
| `members.train` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"minimum": 0, "type": "integer"}, "minItems": 1, "uniqueItems": true} | 训练单位索引列表，零基且非空；只用此集合更新参数、拟合全局处理状态，不将测试成员放入此处。 |
| `members.validation` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"minimum": 0, "type": "integer"}, "minItems": 1, "uniqueItems": true} | 验证单位索引列表，零基且非空；用于监控与选择best权重，不参与梯度更新或全局统计拟合。 |
| `members.test` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"minimum": 0, "type": "integer"}, "minItems": 1, "uniqueItems": true} | 测试单位索引列表，零基且非空；训练结束后独立评价，用保存的manifest重放成员。 |

## organization.array

二维数组作为一个道集，三维按[gather,trace,time]拆成道集；保持dtype和轴顺序。用于NPY/NPZ，不接受SEG-Y。最小导入见[数据准备](../data.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/data/importers/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/import_array.yaml](../../configs/import_array.yaml)。数据/运行要求见该配置目录README。

本组件无可配置参数；组件块填写 `params: {}`。

## organization.receiver_lines

同一连续炮块内按非零线号变化或原始X/Y跳变分段，输出变长接收线段。后续按FFID整炮划分、段内切patch；不能把同炮各段随机拆开。真实Halfmile例子见[六任务](../tasks.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/data/importers/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/first_break/import_halfmile.yaml](../../configs/first_break/import_halfmile.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `shot_header` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 连续炮块标识道头；供先按炮分段并保留整炮划分身份。非连续同值块不会在此组织器中自动合并。 |
| `shot_header.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | 保存到HDF5中的道头名称，可用作划分group_fields或排序。名称须与实际byte/dtype对应，不能仅凭名称推断FFID。 |
| `shot_header.byte` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"maximum": 239, "minimum": 1} | 240字节道头中的一基起始字节，不是零基数组索引。示例9指第9字节；需连同整数宽度检查没有越过道头。 |
| `shot_header.dtype` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["int16", "int32", "uint16", "uint32"]} | 道头整数类型及宽度；int有符号、uint无符号，16/32代表位数。选择错误可能改变分组，须依据文件头定义。 |
| `line_header` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 接收线标识道头；同一炮中存在非零线号时优先按相邻变化分段。全零情况才采用原始坐标距离规则。 |
| `line_header.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | 保存到HDF5中的道头名称，可用作划分group_fields或排序。名称须与实际byte/dtype对应，不能仅凭名称推断FFID。 |
| `line_header.byte` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"maximum": 239, "minimum": 1} | 240字节道头中的一基起始字节，不是零基数组索引。示例9指第9字节；需连同整数宽度检查没有越过道头。 |
| `line_header.dtype` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["int16", "int32", "uint16", "uint32"]} | 道头整数类型及宽度；int有符号、uint无符号，16/32代表位数。选择错误可能改变分组，须依据文件头定义。 |
| `x_header` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 接收点原始X坐标的道头定义；本组织规则不应用坐标scalar，以保持已确认的切段阈值含义。 |
| `x_header.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | 保存到HDF5中的道头名称，可用作划分group_fields或排序。名称须与实际byte/dtype对应，不能仅凭名称推断FFID。 |
| `x_header.byte` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"maximum": 239, "minimum": 1} | 240字节道头中的一基起始字节，不是零基数组索引。示例9指第9字节；需连同整数宽度检查没有越过道头。 |
| `x_header.dtype` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["int16", "int32", "uint16", "uint32"]} | 道头整数类型及宽度；int有符号、uint无符号，16/32代表位数。选择错误可能改变分组，须依据文件头定义。 |
| `y_header` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": false} | 接收点原始Y坐标的道头定义；和X共同计算相邻距离。不得用已经投影或缩放的坐标替换而仍声称旧规则相同。 |
| `y_header.name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | 保存到HDF5中的道头名称，可用作划分group_fields或排序。名称须与实际byte/dtype对应，不能仅凭名称推断FFID。 |
| `y_header.byte` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"maximum": 239, "minimum": 1} | 240字节道头中的一基起始字节，不是零基数组索引。示例9指第9字节；需连同整数宽度检查没有越过道头。 |
| `y_header.dtype` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["int16", "int32", "uint16", "uint32"]} | 道头整数类型及宽度；int有符号、uint无符号，16/32代表位数。选择错误可能改变分组，须依据文件头定义。 |
| `distance_floor` | `"number"`；单位见中文说明 | 否（可能条件必填） / 1000.0 | {"minimum": 0} | 相邻接收点跳变阈值的下限，单位为原始坐标数值单位。真实阈值取它与倍数×正距离中位数的较大者；修改会改变分段。 |
| `median_multiplier` | `"number"`；单位见中文说明 | 否（可能条件必填） / 5.0 | {"exclusiveMinimum": 0} | 正的非零相邻距离中位数乘数，无量纲；和distance_floor共同控制接收线切段。不是插值窗口大小。 |

## organization.header_groups

按显式道头tuple升序分组，可合并非连续同键道；所有配对字段共享索引。一个组才是存储道集，不等同于后续field_group划分。例子见[数据准备](../data.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/data/importers/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/import_segy.yaml](../../configs/import_segy.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `keys` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": "各元素字段见下级路径", "minItems": 1} | 一个或多个分组道头定义，按tuple升序组织；相同键的非连续道可合并。每个键均需明确name/byte/dtype。 |
| `keys[].name` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"} | 保存到HDF5中的道头名称，可用作划分group_fields或排序。名称须与实际byte/dtype对应，不能仅凭名称推断FFID。 |
| `keys[].byte` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"maximum": 239, "minimum": 1} | 240字节道头中的一基起始字节，不是零基数组索引。示例9指第9字节；需连同整数宽度检查没有越过道头。 |
| `keys[].dtype` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["int16", "int32", "uint16", "uint32"]} | 道头整数类型及宽度；int有符号、uint无符号，16/32代表位数。选择错误可能改变分组，须依据文件头定义。 |

## organization.fixed_traces

每N道组成一集，保持原顺序，尾部不足丢弃并计数；仅确知SEG-Y布局时使用。训练划分另做。真实201道布局与风险见[数据准备](../data.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/data/importers/README.md)。

完整配置实例（按实际注册名自动定位）：[configs/blending/import_pair.yaml](../../configs/blending/import_pair.yaml)；[configs/special/import_ground_roll_ddpm.yaml](../../configs/special/import_ground_roll_ddpm.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `traces_per_gather` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 1} | 每道集固定道数，单位道；末尾不足会被丢弃并记录。只有确知原文件布局时使用，不应任意设201来适配所有数据。 |

## selection.min_traces

按元信息的原始道数筛选，不读取幅值、不更改源文件。训练划分前执行，预测使用同一门槛；全排除会报错。例子见[数据准备](../data.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/data/selection/README.md)。

完整配置实例（按实际注册名自动定位）：[examples/tutorial/interpolation.yaml](../../examples/tutorial/interpolation.yaml)；[examples/tutorial/observed_l1.yaml](../../examples/tutorial/observed_l1.yaml)。数据/运行要求见该配置目录README。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `minimum` | `"integer"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minimum": 1} | 原始道集的最小道数，包含边界，在补齐/退化前筛选。低于门槛的道集不进入实验，不修改源文件；全被排除会报错。 |
