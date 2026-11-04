# 为已有噪声标签准备干净评价参考

`prepare_clean.py` 供[面波教程](../../docs/examples/segc3_ground_roll.md)和[多次波教程](../../docs/examples/total_nodw_multiples.md)共用，沿用已有配对数据示例的 `clean = input - target`。这两份指定数据的相加关系已确认；用于自己的数据时，必须先确定 target 确实是 input 中的加性干扰。

本例只准备新的评价参考文件，不合成观测、不归一化、不划分数据、不训练。源码只编排公共 `open_dataset`、`FieldSpec` 和 `write_dataset`，逐道集读取，避免一次装入全部数据。训练、测试和预测继续使用公共 CLI。

## 输入与输出

输入为已导入的 HDF5。每集 `input` 的 meaning 为 `observed`，`target` 为 `noise`，均须是完整、有限、同形、同幅值单位的 float32 `[trace,time]`。不能已有 `clean` 字段；已有干净参考时直接使用它。

输出是新的 HDF5，保留原字段、道头、几何、采样、道位置和有效性，增加 float32 `clean`，并记录相减操作和原来源身份。数据导入的配对关系不靠该脚本推断；数值相减并不能证明标签就是正确的干扰。原输入不修改。

| 参数 | 类型 | 必填 | 默认 | 作用 |
| --- | --- | --- | --- | --- |
| `--source` | 路径 | 是 | 无 | 已有 input/target 配对 HDF5 |
| `--output` | 路径 | 是 | 无 | 尚不存在的输出 HDF5 |

对应 Python 接口为 `prepare_clean(source: Path, output: Path)`，返回公共 `DatasetRef`。没有额外注册名、配置 schema、拟合状态或逆处理。

```bash
python examples/paired_noise/prepare_clean.py --source /data/ground-roll/pair.h5 --output /data/ground-roll/prepared.h5
```

多次波使用相同命令，改为它自己的 pair 和 prepared 路径。之后把 train runtime 的 `sources.prepared` 指向新文件；`clean` 只供最终信号评价，不作为噪声训练目标或归一化统计来源。

缺字段、已有clean、非float32、非有限值、缺失标签、语义/单位不匹配均明确失败；不自行定义缺失位置的相减。输出已存在拒绝覆盖，公共写入器在失败时不发布半成品。若要支持其他目标关系或不完整配对，应先明确科学规则，再在所属公共模块扩展，不能改此示例偷偷猜测。

本脚本不读取旧权重，不依赖旧库。原有字段和相减精度保持上述已有示例语义。

验证：`python examples/paired_noise/prepare_clean.py --help` 查看接口；按两篇教程运行后，使用 `seismic.api.open_dataset` 读取，确认 clean 等于 input−target、元信息保留。文档检查命令为 `python -m pytest -q tests/test_docs.py tests/test_guides.py::test_guide_local_links`。
