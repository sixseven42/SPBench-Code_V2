# 配置文件怎么分工

先打开[完整中文注释实验](../examples/tutorial/experiment.yaml)，再按下面的主线改自己的实验。参数的类型、必填、默认和范围见[完整配置手册](reference/configuration.md)；下文说明各块为什么存在。

## --runtime 是什么，文件在哪里

`--runtime` 后面是运行配置文件的路径，用来指定数据、结果目录和执行设备。学习率、batch size、网络结构等仍写在实验 YAML。公用模板在 [configs/runtime/](../configs/runtime/README.md)：`train-runtime.yaml`、`test-runtime.yaml`、`predict-runtime.yaml`。它们随仓库提供，每个字段都有注释。

例如：`seismic-train configs/random_noise/segc3_unet.yaml --runtime configs/runtime/train-runtime.yaml`。先把模板中的占位路径改成实际路径；也可复制成同目录下的 `train.local.yaml` 保留原模板，`*.local.yaml` 本机副本已被 Git 忽略。详见[完整填写和运行步骤](../configs/runtime/README.md)。

## 四种文件

| 文件 | 你填写什么 | 谁执行 |
| --- | --- | --- |
| 导入YAML | 原始文件、数组key/道头、组织方式、字段含义、HDF5输出路径 | seismic-import / api.import_data |
| 实验YAML | 划分、处理顺序、网络、损失、训练与推理/评价规则 | seismic-train / api.train |
| runtime YAML | 本机数据路径、输出目录、CPU/GPU、worker、缓存、续训权重 | 对应train/test/predict命令的--runtime |
| 批量YAML及批量runtime | 多项执行顺序、实验文件、seed、前项产物引用；机器profiles/文件绑定 | seismic-batch / api.run_batch |

日常用户不填写SHA。文件名可以直观命名；系统自动保存摘要用于核对材料身份。HDF5中的UUID/修订、checkpoint中的摘要也不是让你代替文件路径输入的值。固定历史协议另见[历史复现](experiments.md)。

## 从上到下读实验

| 块 | 通俗含义 | 改动时一起核对 |
| --- | --- | --- |
| format / schema_version | 选择当前配置合同seismic-next-experiment/version=1 | 不随意改成软件版本号 |
| experiment | 本次科学名称、模型初始化/训练随机seed | split、noise、mask有各自seed，不会被它全部替换 |
| task | 任务标识、监督目标与最后输出的物理含义 | noise标签与clean输出可以不同，解释器负责相减 |
| data.source_alias / roles | runtime中的数据别名；流水线角色→HDF5字段 | 左边是程序角色，右边是已保存字段，不是文件路径 |
| data.selection / split | 哪些道集合格、合格成员如何分train/validation/test | 先按炮划分可避免同炮泄漏；按patch划分需满足不重叠边界 |
| data_pipeline | 按顺序执行的处理步骤 | 含stages、作用字段和状态；不是无序开关集合 |
| model | 注册网络及结构参数 | 通道、空间尺寸、输出形状、已训练权重结构 |
| model_input / model_output | 角色怎么传入forward、结果如何命名 | 多输入、coarse/final、side输出都显式声明 |
| loss | 用什么监督、在哪个总体求误差 | 所需字段/辅助输出、完整标签边界；不由任务名猜 |
| optimizer / scheduler | 参数如何更新、学习率怎样变 | 学习率单位是每次更新的步长；调度频率按已有训练合同 |
| trainer | epoch、batch和调试上限 | epochs是总目标轮数；max_*限制仅供短流程检查 |
| inference | batch、输出解释与恢复 | patch_then_merge、signal/direct_noise/residual必须匹配训练目标 |
| evaluation | 参考角色、指标与阈值 | 网络loss域与原幅值指标域不同 |
| outputs | 数值文件及展示设置 | percentile只改PNG色标，不改预测/指标 |

组件一般写`name: 注册名`和`params: 参数对象`，无参数写`params: {}`。处理步骤额外有唯一id、stages；同一归一化组件可重复使用，但id必须不同，恢复依赖它关联状态。

```yaml
# 实验data段：HDF5里的target字段作为监督角色target。
data:
  source_alias: prepared
  roles: {input: input, target: target}
  split: {assignment: sequential, counts: [2, 1, 1]}
```

```yaml
# 单次runtime示例：请换成实际绝对路径；此文件不属于科学配方。
sources: {prepared: /data/paired.h5}
output_dir: /runs/experiment_01
device: cpu
```

prepare.py生成可直接运行的资源文件。资源参数num_workers控制读取子进程，num_threads控制Torch CPU线程，cache_bytes是每worker的道集缓存预算（字节），都不应被当成模型参数。输出目录必须新建。

## 路径规则

导入YAML的源/输出相对路径按导入文件目录解析；dict输入按当前目录。单次train/test/predict CLI当前先把runtime YAML读成dict，**其中相对路径按启动命令的当前目录解析**，所以教程统一生成绝对路径。不要误以为单次runtime总按文件位置解析。

批量清单中的config/compatibility相对批量YAML；批量runtime内数据、权重、输出路径相对runtime YAML。collect的路径相对当前目录。换机器时修改runtime，不修改科学配方里的网络/损失来解决路径问题。

## 默认值与完整配置

你可以省略有默认值的参数；运行的resolved_config.yaml保存补全后的科学配置及相关运行信息，checkpoint也绑定配置/拟合状态。遇到未知参数，程序会拒绝并指出字段，不会悄悄忽略。

普通预测直接读取checkpoint携带的科学配置，当前不支持任意科学overrides。更换网络深度或归一化后再加载旧权重，会改变实验含义或导致严格加载失败；应建立新实验，不能宽松加载。

参数量大时按[划分手册](reference/splitting.md)、[处理手册](reference/processing.md)、[模型手册](reference/models.md)、[训练手册](reference/training.md)、[推理手册](reference/results.md)查当前组件，不必先读全部历史固定字段。
