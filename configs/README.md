# 可执行配置导航

训练需要两份配置：**任务实验 YAML** 决定网络、学习率、batch size、训练轮数和处理流程；**[runtime YAML](runtime/README.md)** 决定数据路径、结果目录及 CPU/GPU，由命令的 `--runtime` 指定。公用训练、测试、预测模板统一放在 [runtime/](runtime/README.md)，每个字段均有注释。

配置整理已按用户确认执行，旧→新路径见删除、迁移与保留清单（维护资料不随本仓库分发）：reproduction已按六任务分类，smoke按教学/测试用途迁出；运行YAML只删除两份通用小示例；另已删除六份重复的旧清理文档，统一使用总清单，科学参数保持。

正式实验按六任务组织；先看总审计与差异入口（维护资料不随本仓库分发）。当前43份完整预算配置：随机噪声9、插值8、混叠5、面波8、多次波6、初至7；六类正式配置均每10轮及末轮验证。CFunet按用户确认提供新固定缺道训练，旧随机比例只在历史差异中记录。六类当前选定代表实验的逐项审计已完成；初至全零标签差异已按用户确认在正式v4修订，各项剩余差异和监控缺口见总审计。训练参数有历史依据，不等于完成长训练或复现旧效果。

| 位置 | 用途 |
| --- | --- |
| import_array.yaml、import_segy.yaml | 源数据导入模板；不包含训练算法 |
| [runtime/](runtime/README.md) | train-runtime.yaml、test-runtime.yaml、predict-runtime.yaml：公用运行模板与使用说明 |
| runtime_cpu.example.yaml | 保留的早期 CPU 训练模板，新使用者优先使用 runtime/ |
| [random_noise/](random_noise/README.md) | 首批9份SEGC3正式实验配置（8普通＋DDPM）、旧配置差异表及清理记录 |
| [interpolation/](interpolation/README.md) | 8份正式SEGC3配置，含四基础网络及CFunet；8 ms增益与三类缺道说明 |
| [ground_roll/](ground_roll/README.md) | 8份正式配置：四基础、SANet、Enhanced、Pix2Pix、双变量DDPM |
| [blending/](blending/README.md) | T02_mod四基础网络、T02_comp DDPM共五份正式配置 |
| [multiples/](multiples/README.md) | 四基础、DNNDAT、SAGAN六份正式配置及恢复/统计差异 |
| [first_break/](first_break/README.md) | Halfmile七种网络正式配置、概率与到时评价 |
| validation/ | SEGC3旧划分、三目标路径×三归一化范围的九组流程验收 |
| batch/ | 单机顺序train/test/predict清单、状态与恢复 |
| reproduction/ | 限定历史权重重推理及冻结比较材料 |
| [reproduction/random_noise/](reproduction/random_noise/README.md) | 随机噪声任务逐网络旧流程、批量推理清单和训练差距 |

43份正式配置原路径和字节保持；实验按任务选取，不把六任务复制成六套训练器。参数唯一来源是所属schema/README。未来任务有实际配方时再建目录；不预建空模板。


此目录包含六任务正式实验、数据导入模板和runtime/公用运行模板；不把未实现架构示例当可运行配置。import_array.yaml 是最小二维/三维 NPY；import_segy.yaml 是按自定义组合头字段的配对 SEG-Y。

配置字段/类型/必填/默认/限制由 [导入 schema 参数表](../src/seismic/data/importers/README.md) 维护，不在模板引入科学默认。模板中的路径是占位，替换成实际文件，或在 Python import_data(config, runtime={"sources": {...}, "output": ...}) 覆盖路径。相对路径按配置文件目录解析。

运行 `seismic-import configs/import_array.yaml`。真实配对运行 `seismic-import configs/import_segy.yaml`，先确认道头 byte/dtype 与文件契合；字段 meaning 和位置配对不得猜测。输出无压缩 HDF5，未知字段、错误形状、已有输出等明确失败。

新增模板只用已实现参数，新增参数应修改所属 schema、消费、参数表和测试，不在 YAML 注释中定义另一套默认值。验证：`.venv/bin/python -m pytest -q tests/test_docs.py tests/data/test_import.py`。旧type配置和训练入口不直接兼容；已实现特殊方法使用独立入口，见下文。

[reproduction/](reproduction/README.md) 提供所选 SEG45 历史 U-Net/ResUNet/Attention UNet/UNet++/SCRN/FBResNet/FFCNN 及面波、多次波、插值所选正式权重的显式兼容配方与冻结材料摘要；使用普通 infer 入口的 compatibility 参数，不是新的训练模板或默认协议。

初至正式配置在first_break/，旧头U-Net教学在[examples/tutorial/first_break.yaml](../examples/tutorial/first_break.yaml)，其余小配置见[测试fixture](../tests/fixtures/configs/README.md)。真实短验证保留validation/c4a/c4b配置，旧权重入口在[reproduction/first_break](reproduction/first_break/README.md)。HUNet仍显式配置主/辅助输出；七种初至历史结果（维护资料不随本仓库分发）保留。

C5六任务配置与证据统一见六任务验收矩阵（维护资料不随本仓库分发）。公开普通配方共享train/test/predict；混叠首批和原U-Net历史批次复核见C5报告（维护资料不随本仓库分发）。

D1新增[batch配置](batch/README.md)，单次实验配置保持不变；资源与来源仍由runtime绑定。

## 独立特殊流程

[特殊配置目录](special/README.md)首批提供Pix2Pix双优化器有界训练。使用python -m seismic_special独立入口；普通配置与命令保持原样。
