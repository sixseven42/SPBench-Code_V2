# 验证图集配置

[validation.yaml](validation.yaml)控制读取哪些已保存轮次、固定/随机验证道集数量、局部窗尺寸和显示色阶。默认每 10 轮及末轮选择 1 个固定集、1 个随机集和随机集的 4 个局部窗；少于两个验证成员时需要减少数量。

训练路径、输出路径、单个权重、CPU/GPU 与并发数在 [visualize-runtime.yaml](../runtime/visualize-runtime.yaml)。两者分开，科学实验 YAML 继续从已有权重读取，不复制网络与处理参数。

```bash
cp configs/runtime/visualize-runtime.yaml configs/runtime/visualize.local.yaml
# Edit train_dir and output_dir in the copied runtime file first.
seismic-visualize configs/visualization/validation.yaml --runtime configs/runtime/visualize.local.yaml
```

批量补图、单权重、监听模式及完整参数说明见[图集教程](../../docs/visualization.md)。字段和默认值由 [schema](../../src/seismic/visualization/schema.py) 唯一定义，使用 `python scripts/generate_visualization_reference.py --check` 核验生成参数表。
