# 参数手册：批量与结果收集

本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。

参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。

组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。

## batch

显式顺序train/test/predict清单；任务params按动作schema解析，成功回执与失败attempt持久保存。不是自动参数搜索，不并行调度。例子见[批量与复现](../experiments.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/experiments/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `format` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"const": "seismic-next-batch"} | 批量清单固定格式标识，区分单次实验配置；按表中常量填写。 |
| `schema_version` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"const": 1} | 批量清单合同版本；与单次模型或数据schema版本分开，不随job数量修改。 |
| `on_failure` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "continue" | {"enum": ["continue", "stop"]} | 任务失败后continue继续独立任务，stop停止后续任务；依赖失败的任务仍blocked。进程中断总是停止，重开由恢复合同处理。 |
| `jobs` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": "各元素字段见下级路径", "minItems": 1} | 按顺序排列的显式任务列表；job引用只能指向前面的训练任务。不会自动展开模型与seed的笛卡尔积。 |
| `jobs[].id` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"pattern": "^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"} | 批量任务的可读目录安全名称，用于引用和jobs子目录；唯一且不能含路径分隔符。不是模型注册名。 |
| `jobs[].name` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["train", "test", "predict"]} | 选择train/test/predict公共动作；params必须按此动作schema填写。它不执行任意Shell命令。 |
| `jobs[].params` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {} | 当前批量动作的参数；train配置、test成员和predict来源不同，见batch_action对应小节。 |
| `jobs[].profile` | `"string"`；单位见中文说明 | 否（可能条件必填） / "default" | {"minLength": 1} | 从批量runtime.profiles选择机器配置的名称；多个任务可选择不同来源/设备，首批仍顺序执行。 |

## batch_runtime

批量工作目录、资源profiles和外部files别名；路径相对该runtime文件。任务资源与科学清单分开，已冻结目录只能恢复同一计划。例子见[批量与复现](../experiments.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/experiments/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `output_dir` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 批量工作目录；同一已冻结计划可重新打开恢复，不能换配置后复用原身份。每次尝试另建attempt，不覆盖失败记录。 |
| `profiles` | `"object"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"additionalProperties": "键为用户命名；值结构见 schema/下级路径", "minProperties": 1} | 名称到单次运行资源配置的映射；每个profile可含sources/device等，输出由批量器分配。不是模型超参数列表。 |
| `profiles.<名称>.sources` | `"object"`；单位见中文说明 | 否（可能条件必填） / {} | {"additionalProperties": "键为用户命名；值结构见 schema/下级路径"} | 来源别名到一个或多个HDF5路径的映射；训练用data.source_alias选取，预测通常直接由命令传入来源。路径不参与科学配置。 |
| `profiles.<名称>.device` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / "cpu" | {"enum": ["cpu", "cuda"]} | cpu或cuda执行设备。CUDA设备由进程可见GPU决定；使用CUDA_VISIBLE_DEVICES选择卡，不在device填写任意编号字符串。 |
| `profiles.<名称>.num_workers` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 0 | {"minimum": 0} | 每个DataLoader的子进程数量；0在主进程加载，适合首次排错。增大会增加并行I/O及内存占用，不等于训练GPU数。 |
| `profiles.<名称>.cache_bytes` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 67108864 | {"minimum": 0} | 每个worker的已准备道集缓存上限，单位字节；不是整个进程总内存上限。多个worker各自持有预算，内存不足可降低。 |
| `profiles.<名称>.num_threads` | `"integer"`；单位见中文说明 | 否（可能条件必填） / 1 | {"minimum": 1} | PyTorch CPU线程数；避免与多个worker叠加过度并行。它是执行资源参数，不改变数据划分或训练轮数。 |
| `files` | `"object"`；单位见中文说明 | 否（可能条件必填） / {} | {"additionalProperties": "键为用户命名；值结构见 schema/下级路径"} | 外部权重或划分清单的可读文件别名到路径映射；任务使用binding引用，无需用户填写SHA。 |

## collection

只读收集批量/单次结果，输出逐实验CSV/Markdown/JSON。训练loss、评价、数量与历史对照状态分开；无标签/失败不填零，不跨seed排名。命令见[结果读取](../results.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/experiments/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `sources` | `"array"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"items": {"minLength": 1, "type": "string"}, "minItems": 1} | 一个或多个批量/单次运行目录；相对当前工作目录解析，重复同一规范目录去重。不要传原始数据文件或任意父目录期待递归猜测。 |
| `output_dir` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 新的汇总目录，必须位于输入运行树之外；输出results.csv/md/json。重复汇总使用新目录，不覆盖子运行产物。 |

## batch_action.train

顺序批量中的train动作，调用同名公共API。引用只能指向此前成功训练job或显式外部binding，参数不在批量器重新解释科学含义。完整例子见[批量与复现](../experiments.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/experiments/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `config` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 单次训练实验YAML的路径，相对批量清单所在目录；选择完整配置，不在批量器重新定义模型参数。 |
| `seed` | `"integer"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minimum": 0} | 可选覆盖experiment.seed，仅影响训练初始化/打乱；不改变split或退化种子。用于多seed训练而保持测试条件一致。 |
| `resume` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | 固定/嵌套定义较长，见下级字段及所属 schema（自动校验，不手填材料摘要） | 选择runtime.files中的外部binding，或此前成功训练job的指定artifact；两个分支恰选一个，不同时填写。 |
| `resume.oneOf[0].binding` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 外部文件别名，必须在批量runtime.files中存在；填写可读名称而非SHA或未经声明的路径。 |
| `resume.oneOf[1].job` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 此前训练任务的id，必须已在清单中出现；不允许向后引用，也不自动寻找最近一次训练目录。 |
| `resume.oneOf[1].artifact` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 引用训练产物名称；权重使用checkpoint/last_checkpoint，测试清单使用split_manifest。不能用history或图片冒充权重。 |

## batch_action.test

顺序批量中的test动作，调用同名公共API。引用只能指向此前成功训练job或显式外部binding，参数不在批量器重新解释科学含义。完整例子见[批量与复现](../experiments.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/experiments/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `checkpoint` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | 固定/嵌套定义较长，见下级字段及所属 schema（自动校验，不手填材料摘要） | 选择runtime.files中的外部binding，或此前成功训练job的指定artifact；两个分支恰选一个，不同时填写。 |
| `checkpoint.oneOf[0].binding` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 外部文件别名，必须在批量runtime.files中存在；填写可读名称而非SHA或未经声明的路径。 |
| `checkpoint.oneOf[1].job` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 此前训练任务的id，必须已在清单中出现；不允许向后引用，也不自动寻找最近一次训练目录。 |
| `checkpoint.oneOf[1].artifact` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 引用训练产物名称；权重使用checkpoint/last_checkpoint，测试清单使用split_manifest。不能用history或图片冒充权重。 |
| `manifest` | `"由枚举/固定值约束"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | 固定/嵌套定义较长，见下级字段及所属 schema（自动校验，不手填材料摘要） | 选择runtime.files中的外部binding，或此前成功训练job的指定artifact；两个分支恰选一个，不同时填写。 |
| `manifest.oneOf[0].binding` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 外部文件别名，必须在批量runtime.files中存在；填写可读名称而非SHA或未经声明的路径。 |
| `manifest.oneOf[1].job` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 此前训练任务的id，必须已在清单中出现；不允许向后引用，也不自动寻找最近一次训练目录。 |
| `manifest.oneOf[1].artifact` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 引用训练产物名称；权重使用checkpoint/last_checkpoint，测试清单使用split_manifest。不能用history或图片冒充权重。 |
| `source_alias` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minLength": 1} | 从所选profile.sources绑定选出外部测试来源别名；评价全部合格道集，不再次划分。与manifest恰选一个。 |
| `preparation` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"enum": ["existing", "synthetic"]} | 明确existing或synthetic测试准备方式；是否生成退化由此控制，不按文件名或任务名猜测。 |

## batch_action.predict

顺序批量中的predict动作，调用同名公共API。引用只能指向此前成功训练job或显式外部binding，参数不在批量器重新解释科学含义。完整例子见[批量与复现](../experiments.md)。

接口、失败行为与扩展合同：[所属模块](../../src/seismic/experiments/README.md)。

| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |
| --- | --- | --- | --- | --- |
| `checkpoint` | `"由枚举/固定值约束"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | 固定/嵌套定义较长，见下级字段及所属 schema（自动校验，不手填材料摘要） | 选择runtime.files中的外部binding，或此前成功训练job的指定artifact；两个分支恰选一个，不同时填写。 |
| `checkpoint.oneOf[0].binding` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 外部文件别名，必须在批量runtime.files中存在；填写可读名称而非SHA或未经声明的路径。 |
| `checkpoint.oneOf[1].job` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 此前训练任务的id，必须已在清单中出现；不允许向后引用，也不自动寻找最近一次训练目录。 |
| `checkpoint.oneOf[1].artifact` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 引用训练产物名称；权重使用checkpoint/last_checkpoint，测试清单使用split_manifest。不能用history或图片冒充权重。 |
| `source_alias` | `"string"`；单位见中文说明 | 是（相对当前父对象/分支） / 必须提供 | {"minLength": 1} | 外部预测来源的profile.sources别名；不再划分、不训练。无标签可运行，有模型mask依赖时仍须提供真实mask。 |
| `compatibility` | `"string"`；单位见中文说明 | 否（可能条件必填） / schema未填默认；条件/省略行为见说明 | {"minLength": 1} | 可选固定历史复现YAML，相对批量清单目录；不指定则普通自有checkpoint推理。它限定材料/协议，不能用来任意改旧实验。 |
