# SEG C3 随机噪声实验示例

完整的数据准备、训练、测试与外部预测命令见[真实规模教程](../../docs/examples/segc3_random_noise.md)。教程按读取组织 → 划分与预处理 → 训练 → 推理恢复评价 → 绘图汇总讲解，每一步先说明本实验的选择及理由，再对照配置并列出输入输出；划分章节另提供按炮号比例分配的可选写法，主实验仍为固定7／1／1划分。导入与 runtime 直接复用现成 YAML 模板，本目录不重复保存一套实验参数。科学配置复用[既有50轮配置](../../configs/random_noise/segc3_unet_clean_gather.yaml)，此目录不提供新的训练或推理实现。

`plot_results.py` 读取已有训练日志及测试结果，调用公共 `plot_curves`、`plot_sample` 绘图。它按测试输出顺序选首、中、末三个道集，选择不依赖分数。通过原处理流水线重建固定测试噪声，既有预测与数据不修改。仅适用于该教程的 add_noise → target → normalize → patchify 流水线。

| 命令参数 | 类型 / 必填 / 默认 | 含义 |
| --- | --- | --- |
| `--source` | 路径 / 必填 / 无 | 测试所用的原始 clean HDF5 |
| `--train-dir` | 路径 / 必填 / 无 | 含 resolved_config.yaml 和 history.json 的训练目录 |
| `--test-dir` | 路径 / 必填 / 无 | 含 predictions.h5 和 metrics.json 的 synthetic test 目录 |
| `--output` | 路径 / 必填 / 无 | 尚不存在的图片输出目录 |

```bash
python examples/segc3_random_noise/plot_results.py --source /data/segc3/clean.h5 --train-dir results/segc3-unet-50/train --test-dir results/segc3-unet-50/test --output results/segc3-unet-50/figures
```

输入预测与参考均为完整道集 `[trace,time]`，参考为 float32，恢复后的预测为 float64。原幅值输入由固定 test 流水线构造，非从 PNG 反推。输出为 `loss_curve.png` 与三张 `gather_编号.png`，波形图依次为输入、预测、clean、预测−clean；展示色阶由公共绘图函数控制，不改变指标。

`comparison.json` 另存输入与预测的三指标等道集汇总：输入侧由公共 `evaluate_prediction` / `aggregate_gathers` 计算，预测侧读取原 metrics.json。不重训、不推理网络、不修改权重，也不引入新指标定义。字段、来源身份、流程不匹配或输出目录已存在时失败。扩展图式应修改公共输出组件并验证；这里仅负责组合已有接口。没有旧库入口或旧权重转换。

验证：按教程完成 test 后运行上述命令，核对首/中/末编号和四张图片；`python examples/segc3_random_noise/plot_results.py --help` 查看参数。
