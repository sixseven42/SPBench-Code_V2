# 可运行的教学材料

这组例子服务[中文教程](../../docs/README.md)，使用可生成的小数组，不依赖私人数据或历史权重。prepare.py只生成数据并调用已有import_data，实验仍由公共train/test/predict/batch/collect入口执行；没有教学专用训练器。

`experiment.yaml`是逐项中文注释的完整单次配置；值用于短跑，类型/默认值/条件限制由源码schema和[参数手册](../../docs/README.md#参数与组件手册)维护。

第一次使用见[安装](../../docs/installation.md)和[U-Net随机噪声压制](../../docs/examples/random_noise.md)，从干净数据合成噪声，逐步讲解配置及结果。已有含噪/干净配对数据的小例子见[快速开始](../../docs/quickstart.md)。

prepare的唯一参数`--output`为必填的新目录路径，相对当前目录；已有目录明确失败。生成float32的4×32×32输入、clean、noise、观测mask和二值阶跃示例；这些是接口夹具，不是可信地震面波/多次波模拟。mask为0/1、1观测；时间元信息dt=.002秒、t0=0。源NPZ和每份实际导入YAML保存在输出目录，可逐项打开检查。

数据文件：paired_clean.h5用于clean监督，paired_noise.h5含input/noise监督target及独立clean参考，clean.h5与complete.h5供两种字段命名的合成退化配置，first_break.h5为阶跃监督，masked.h5为无标签input+observed，external.h5为新input-only预测。资源YAML中全部路径为绝对路径，便于从其他工作目录执行；六任务资源以任务前缀区分，具体命令见[任务指南](../../docs/tasks.md)。

运行后train包含best.pt、epoch文件、完整配置、manifest和history；test包含原幅值预测/指标，predict无标签指标应not_applicable。失败时阅读异常并使用新输出目录，不删除旧记录来伪装重试。新数据需重新核对配对/轴/语义；不要把本例的2/1/1或16×16当作真实实验默认。

扩展示例见`extensions.py`与[扩展指南](../../docs/development/extending.md)，仅通过已有注册器接入，并在每个使用它的进程显式注册。

## 文件归属与开发使用

prepare.py负责教学数组/导入调用/绝对路径runtime生成；experiment.yaml是基础注释配置；random_noise.yaml/interpolation.yaml是显式独立参考的合成测试配置；extension.yaml是四组件组合的完整配置；extensions.py拥有示例唯一schema与实现；run_extension.py只在每个进程注册后转交共享CLI。示例不作为安装包的生产模块发布，从仓库根以python -m examples.tutorial.run_extension调用。

注册名tutorial_affine、tutorial_scaled_mse、tutorial_scale、tutorial_mse及每个参数的类型/默认/约束/中文说明见[生成参数表](../../docs/reference/extensions.md)。形状/阶段/状态、逆处理、失败、逐类扩展和运行命令见[开发指南](../../docs/development/extending.md)。无自动旧权重兼容或插件发现；改变结构要重新定义实验。扩展参数只改示例schema，再更新中文说明并重新生成手册。

验证：`python -m pytest -q tests/test_guides.py`；覆盖首次闭环、六任务/CFunet、续训/批量、梯度/日志、原幅值逆处理、严格状态加载及独立进程注册。教学数据/训练结果保存在.local或测试临时目录，不入Git。

## 从任务目录迁入的小配置

blending.yaml、ground_roll.yaml、multiples.yaml、first_break.yaml和interpolation_cfunet.yaml是原六任务教程实际使用的五份小配方；当前教程命令和回归测试共用它们。observed_l1.yaml演示观测位置损失，仍需按[插值说明](../../configs/interpolation/README.md)准备reference字段；不能当作已经声明独立评价参考的完整test例子。六份迁移保持原YAML字节、实验身份和参数，不将初至正式v4规则自动注入旧教学配方。逐文件来源见迁移清单（维护资料不随本仓库分发）。
