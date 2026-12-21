# 独立验证图集

## 职责与文件归属

本模块读取普通监督训练目录中保存的划分和权重，复用公共数据处理、严格加载、推理、逆处理、拼接、评价与 HDF5 输出，追加完整验证道集及局部放大图。不训练、不重划分、不修改 best、不创建缺失轮次权重，也不替代完整测试评价。

| 文件 | 职责 |
| --- | --- |
| `schema.py` | 独立展示配置与 runtime 的唯一参数定义、校验和路径解析 |
| `sampling.py` | 固定/随机验证成员及局部窗，独立确定性 RNG |
| `runner.py`、`io.py` | 发现周期权重、输出绑定、互斥、独立进程调度、状态及完整性核验 |
| `rendering.py` | 组合已有数据/模型/推理/评价/输出组件，无第二套算法 |
| `figures.py` | 初至完整道真值/预测到时叠加，随后裁显示窗 |
| `worker.py` | 单权重独立进程入口，隔离调用者随机状态 |
| `cli.py`、`__init__.py` | 薄 CLI 与惰性公共 API |

## 公共接口与配置

`from seismic.visualization import visualize`，签名为 `visualize(config, *, runtime, watch=False, retry_failed=False)`。config/runtime 接受 YAML 路径或 dict；两个布尔参数默认 false。返回可序列化 dict，含 status、training_status、nodes、missing_epochs、output_dir、watch；失败节点有 error，主管配置/绑定错误抛异常。CLI 为 `seismic-visualize CONFIG --runtime PROFILE [--watch] [--retry-failed]`，或 `python scripts/visualize.py`。单权重与 watch 互斥。

展示 schema 为 `seismic-next-visualization/version=1`，不改变实验 schema。组件名 `sampling: fixed_random`、`display: comparison` 为本模块拥有，未知名字拒绝；训练组件仍从权重读取。配置路径均按 cwd 解析。模板在 [configs/visualization](../../../configs/visualization/README.md) 和 [visualize-runtime.yaml](../../../configs/runtime/visualize-runtime.yaml)。

<!-- BEGIN GENERATED VISUALIZATION PARAMETERS -->
### 配置根字段

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `format` | "any" | yes | — | {"const": "seismic-next-visualization"} |  |
| `schema_version` | "any" | yes | — | {"const": 1} |  |
| `checkpoints` | "object" | no | {} | {"additionalProperties": false, "required": []} |  |
| `sampling` | "object" | no | {"name": "fixed_random", "params": {}} | {"additionalProperties": false, "required": ["name", "params"]} |  |
| `display` | "object" | no | {"name": "comparison", "params": {}} | {"additionalProperties": false, "required": ["name", "params"]} |  |

### checkpoints

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `interval` | "integer" | no | 10 | {"minimum": 1} | Select existing checkpoints at completed-epoch multiples; does not save weights. |
| `include_final` | "boolean" | no | true | {} | Also select the configured final epoch when its periodic checkpoint exists. |

### sampling.params

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `fixed_gathers` | "integer" | no | 1 | {"minimum": 0} | Validation gathers held fixed across epochs. |
| `random_gathers` | "integer" | no | 1 | {"minimum": 0} | Epoch-seeded validation gathers excluding fixed members. |
| `patches_per_random_gather` | "integer" | no | 4 | {"minimum": 0} | Unique display crops per random gather; capped by available positions. |
| `patch_size` | "array" | no | [128, 256] | {"maxItems": 2, "minItems": 2} | Display window [trace,time]; clipped to real shape, not a training patch override. |
| `seed` | "integer" | no | 42 | {"minimum": 0} | Independent sampling seed; neither model name nor training RNG is used. |

### display.params

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `percentile` | "number" | no | 99.0 | {"exclusiveMinimum": 0, "maximum": 100} | Display-only amplitude percentile; probability uses [0,1]. |

### runtime

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `train_dir` | "string" | yes | — | {"minLength": 1} | Training directory containing resolved_config.yaml and split_manifest.json. |
| `output_dir` | "string" | yes | — | {"minLength": 1} | Separate gallery directory; matching completed outputs may be reused. |
| `checkpoint` | ["string", "null"] | no | null | {"minLength": 1} | One checkpoint, including best.pt; null scans periodic epoch files. |
| `sources` | ["array", "null"] | no | null | {"minItems": 1} | Optional relocated original HDF5 files; stored identities must match the saved split. |
| `device` | "string" | no | "cpu" | {"pattern": "^(cpu&#124;cuda(:[0-9]+)?)$"} | Explicit inference device; no GPU discovery or allocation. |
| `num_threads` | "integer" | no | 2 | {"minimum": 1} | CPU threads per isolated inference worker. |
| `workers` | "integer" | no | 1 | {"minimum": 1} | Concurrent checkpoint processes; GPU execution requires one worker. |
| `cache_bytes` | "integer" | no | 67108864 | {"minimum": 0} | Prepared-gather cache per inference worker, in bytes. |
| `poll_seconds` | "number" | no | 10 | {"exclusiveMinimum": 0} | Polling delay while following atomically saved checkpoints. |
<!-- END GENERATED VISUALIZATION PARAMETERS -->

## 字段、阶段与状态

源是原始 HDF5 的已存 validation 整道集成员；支持 gather/field_group 分配，拒绝 patch 分配或 validation 与 train/test 同集交叠。源文件搬移可用 runtime.sources 指定原 HDF5 文件数组，原路径可失效。加载时检查 file_id/revision/count，保持保存清单的源顺序。复制文件保留身份；重新导入是新身份，不能用于旧权重图集。

窗口由训练、预测共用的 Pipeline.plan_patches 生成，stride 和 overlap 二选一。

固定成员由 seed 和排序后的完整 validation key 总体确定；随机成员另加入完成轮数，排除固定成员。同总体/种子/轮次跨网络一致，不以效果选样。成员不足时报错并要求减少数量；不从 train/test 补足。局部窗 `[trace_start,trace_stop,time_start,time_stop]` 为零基半开区间，尺寸不超过实际道集，起点不放回抽样但窗可重叠；可用位置不足时减少数量。

模型 float32 `[B,C,trace,time]` 按原 inference.batch_size 运行。处理严格使用 `validation` 阶段及 checkpoint 冻结 states；归一化逆变换、预测噪声相减和重叠恢复遵循 checkpoint 配置。波形默认 float64 `[trace,time]`、domain=original_amplitude；初至概率 float32 同形，pick_sample 是 float64 `[trace]`，零基；coverage/prediction_valid 为同形 bool。拒绝不完整覆盖或非有限主预测。初至先在完整标签上解释有效到时，再隐藏窗外到时；全零/无效道不绘真值，漏检不绘预测。

波形图复用 outputs.training.plot_sample：input、prediction、reference、prediction−reference；前三幅共享色阶，残差独立色阶。局部波形横轴从该窗 0 开始，原道范围在标题和 selection.json；已知 dt/t0 时用真实秒轴，否则为样点。初至横轴为完整段内道索引，输入灰度与概率 [0,1]，叠加青色真值和红色预测。色阶只影响展示。

每个节点输出 predictions.h5（完整选中道集）、selection.json、metrics.json、resolved_config.json、PNG、README.md、receipt.json。metrics 明确为 selected_validation_gathers_for_display_only，不用于选 best；参考缺失或语义不符拒绝。根 binding.json 绑定训练/划分/源身份、展示规则和数值资源；status.json 和 README.md 是图集索引，requests/ 与 logs/ 保存节点请求和日志。SHA 由程序内部生成，使用者只填路径。

## 执行与失败行为

扫描 `epoch_*.pt` 排除 `.best.pt` 伴随文件；文件号零基，图集目录用完成轮数，如 epoch_0009.pt → epoch_0010/。只选择 interval 倍数及可选末轮。单权重模式通过严格 checkpoint 容器读取真实轮数，输出 single_epoch_NNNN/。best.pt 训练中会替换，建议单权重模式用于训练结束后的 best；跟随训练使用周期权重。

watch 可先于训练目录初始化启动；初始化前不创建输出目录，避免嵌套 gallery 抢先创建 train_dir 导致训练拒绝已有目录。初始化后只读取已原子发布权重，训练 artifacts.json 标 success/failed 后处理完现有节点再退出。训练异常退出且没写 artifacts 时无法判定已结束，应 Ctrl+C 停止监听；只终止自己的工作进程，训练不受影响。运行不自动后台化，长期运行放在用户自己的 tmux 等会话中。

输出目录加 flock 排除并行写入。重复运行核对绑定、权重身份和全部产物内容后跳过；成功产物缺失/改变或绑定冲突时保留现场并要求新目录。失败/中断默认保留，`--retry-failed` 将旧节点移至 attempts/ 再跑；不自动重试或删除。源/配置/权重运行中变化拒绝。状态 completed 表示所选计划节点完整；incomplete 包含缺失计划轮次，不能推断是推理错误。CLI 退出码 0=completed，1=failed/异常，2=incomplete，130=Ctrl+C。

## 最小与真实例子

已有一个验证道集时可只设置 fixed_gathers=1、random_gathers=0，以一份已完成权重运行：

```python
from seismic.visualization import visualize
result = visualize(
    {"format": "seismic-next-visualization", "schema_version": 1,
     "sampling": {"name": "fixed_random", "params": {"random_gathers": 0}}},
    runtime={"train_dir": "results/example/train", "output_dir": "results/example/gallery",
             "checkpoint": "results/example/train/best.pt"},
)
print(result["status"])
```

六任务的完整命令、输入输出及图像解读见[使用教程](../../../docs/visualization.md)。默认双成员配置适用于有至少两个验证道集的正式配置；不会擅自修改现有科学 YAML 或训练保存频率。

## 扩展、兼容与验证

新增选样方式：先在 schema 声明 name/params 及约束，再实现纯选样函数，验证集合隔离、跨网络一致、种子不污染全局；同步模板、生成表和文档。新增图式：声明输出域/字段/形状/有效性，新增 renderer 并测试裁剪/坐标；不得用展示统计改数值。新增普通模型无需修改此模块；新解释域或特殊训练器必须先明确其 checkpoint 与状态合同，不能猜测普通模型加载方式。新增 CLI 仅编排公开 API。

已有 training_monitor 与本机历史补图目录保留；本模块不承诺二者选样完全相同。特殊流程（GAN/DDPM 等）、旧原生权重、无标签新数据及 patch 划分整集图不在本入口，分别使用所属推理接口。跨设备/库版本不承诺逐位相同；同设备公共推理等价性独立验证。

```bash
python scripts/generate_visualization_reference.py --check
python -m pytest -q tests/workflow/test_visualization.py tests/test_docs.py
```

测试覆盖选样/边界、CPU 公共推理一致、随机状态隔离、单权重/批量/监听、失败保留/重试、权重严格加载、搬移来源、输出冲突与互斥。真实六任务数值检查由维护方单独执行，不在普通单元测试中要求下载数据。
