# 特殊流程导航

本包提供独立特殊方法入口；普通库`seismic`继续拥有公共数据、划分、处理、恢复、评价和输出。特殊方法单向调用这些能力，不修改普通注册表或普通训练/推理流程。

## 文件归属

| 路径 | 职责 |
| --- | --- |
| __init__.py | 包标识，不注册方法或修改普通库 |
| __main__.py | 统一解析train/test/predict/replay命令并分发 |
| ground_roll_ddpm/ | 双变量面波扩散、双噪声目标与level1.0_seed42历史复现 |
| ddpm/ | 单变量条件扩散、采样重建验证、独立权重与随机噪声/T02_comp混叠历史复现 |
| data.py / execution.py / prediction.py | 各方法共享的数据准备、单进程设备策略和预测编排 |
| pix2pix/ | 已实现的Pix2Pix网络、双优化器状态机、配置、权重、预测、历史复现及参数文档 |

目前接入Pix2Pix、单变量DDPM与双变量面波DDPM；不为尚未接入的方法创建空目录。新增方法自己的实现放入自己的子包，出现实际共享消费者后再提取共用能力，避免按方法复制数据处理和推理算法。

## 使用入口

统一命令保持：

```bash
PYTHONPATH=src python -m seismic_special train --config configs/special/pix2pix_ground_roll.yaml --runtime /path/train-runtime.yaml
PYTHONPATH=src python -m seismic_special --help
```

四个动作的参数、最小/真实例子及资源绑定见[配置说明](../../configs/special/README.md)。[Pix2Pix模块说明](pix2pix/README.md)拥有模型、科学配置、API、字段与shape/dtype、阶段与状态、严格加载/逆处理及失败行为、兼容和扩展步骤；[参数表](pix2pix/parameters.md)从可执行schema生成，顶层不另定义参数或默认。

Python接口现在按方法导入，例如`from seismic_special.pix2pix.training import train`。原顶层方法模块迁入子包，已有自定义Python脚本须更新导入；命令、科学配置、权重格式和历史结果保持。

## 验证与扩展

```bash
PYTHONPATH=src SEISMIC_REFERENCE_ROOT=/path/to/old .venv/bin/python -m pytest -q tests/special
PYTHONPATH=src .venv/bin/python -m seismic_special.pix2pix.parameters --check
```

新增方法先确认独有优化/采样状态机、配置与权重合同，再新增真实实现、所属README/schema和验收；入口只分发，不承担数学。公共能力的缺口先说明最小改动和影响，不借目录整理修改普通代码。已完成范围及历史失败记录见S1报告（维护资料不随本仓库分发）。

## 共享编排接口

`execution.execution_device(runtime)`验证单进程、设备与无resume边界。`data.prepare_split(cfg,source)`返回Pipeline、selection、manifest、expanded；`prepare_datasets(cfg,rt,pipeline,manifest,expanded,datasets)`返回只在train拟合的状态，并向调用方拥有的datasets列表添加mapper/train/validation，调用方在finally关闭所有句柄。公共处理算法仍在seismic。

`prediction.execute_prediction(checkpoint,source, *,runtime,load_checkpoint,resolve_config,build_predictor,test=None)`由方法注入三个绑定函数；`build_predictor(bound,cfg,device)`返回eval模式、接受x的nn.Module。test为(preparation,manifest)或None；完整解析字段/恢复/参考/结果格式仍复用普通schema。它不拥有训练或采样数学，不拟合全局状态；失败保存artifacts，输出目录必须新建。DDPM的配置、参数、shape/dtype、状态和完整示例见[DDPM说明](ddpm/README.md)。

新增特殊方法优先复用这三个实际共享模块；各方法仅绑定自己的严格容器、配置和预测器。参数表由方法schema生成，无第二套共用默认值。预测采用公共PredictionRecord/HDF5、原幅值恢复及评价；训练集来源不是独立predict的运行依赖。验证两方法应运行tests/special全部回归。

## 双变量面波与共用编排

新增[ground_roll_ddpm/](ground_roll_ddpm/README.md)，统一命令选择`--method ground_roll_ddpm`。本方法拥有独立三通道/两分量网络、双噪声目标、三状态调度器与权重身份；普通库和已有方法的数学不改。

`diffusion_training.train_diffusion`和`load_diffusion_checkpoint`由两种扩散方法显式注入resolve_config/build_model/build_schedule/run_epoch及checkpoint_format，拥有相同的训练准备、验证、选best、保存和严格重载编排。生命周期计算仍由方法run_epoch承担；单变量原函数路径作为薄绑定保留，容器/随机顺序/默认参数保持。方法新增时必须提供匹配的配置、完整状态与日志总体，不通过改全局函数切换算法。

`paired_replay.execute_paired_replay`由Pix2Pix和双变量DDPM提供protocol/load_selected/recipe_name/progress_name，以及可选seed。只负责共享数据核验、跨集队列、残差拼接后相减、恢复、评价和输出；方法包装器决定patch返回量。Pix2Pix保持原噪声输出且不设置新seed；双变量方法显式在patch内把采样clean转成残差，并保留seed0和一次旧DataLoader抽样。公共数据模型/参数schema不变，失败写artifacts；详细配置、状态及真实命令由各方法README拥有。

验证新增方法时运行全部tests/special及普通回归，检查314普通冻结文件、原方法配置/权重身份与代表输出保持。S3范围、实测和历史比较见S3报告（维护资料不随本仓库分发）。


## 随机噪声输出能力补齐

本次用户批准有限扩展普通共享评价/输出/保存：diffusion_training.py消费共享checkpoint_interval；ddpm/training.py绑定验证Sampler到共享原幅值monitor。普通生产文件不再适用此前本批外的“314文件全部冻结”声明，具体改动由本轮报告/Git记录；历史replay不变。Pix2Pix未实现周期保存/训练监控，在方法schema排除两项；双变量面波DDPM共享周期保存，但未绑定训练监控，schema排除该块。共享prediction.py支持显式四联图和逐集CSV，不复制公式。

## 收集单次结果

完成运行后使用 `seismic-collect train-dir test-dir predict-dir --output-dir report` 或 `seismic.api.collect_results`。Pix2Pix、单变量和双变量 DDPM 复用普通测试的观测回执与评价写入路径。训练、测试、无标签预测可以单独收集，无需重新加载模型。测试字段、覆盖和数值环境见[结果说明](../../docs/results.md)。历史 T02_comp 的 restored 是 denoised 的归一化别名，汇总只列一次。

扩展训练器时在 collection.py 声明已支持的配置格式，并为不同结构的历史指标在 _result_adapters.py 说明角色及计数。沿用公共 save_evaluation 的方法无需再写一套评价文件。用 `python -m pytest tests/special tests/workflow/test_collection.py` 检查历史结构及实际训练、测试和预测目录。
