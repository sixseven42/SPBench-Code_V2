# 标准预测结果与图像

hdf5.py 拥有 PredictionRecord、write_predictions、read_predictions，复用 data.storage 的唯一事务实现；figures.py 拥有展示用 plot_gather。没有第二套导入器、训练器或指标算法。

| 接口／字段 | 类型／必需／默认 | 约束与作用 |
| --- | --- | --- |
| PredictionRecord.source_key / source_indices | GatherKey / int ndarray，必填 | 原输入文件/修订/道集和逐道原位置 |
| prediction / meaning / domain | 数值二维 ndarray / str / str，必填 | 目前波形 `[trace,time]`，声明物理意义和幅值域 |
| coverage / prediction_valid | 同形 bool ndarray，必填 | coverage 是实际样本覆盖；valid 是实际预测存在；后者不能超出前者 |
| sampling / provenance | dict / dict，必填 | 原秒单位时间、来源与运行引用；不伪造未知信息 |
| write_predictions: destination, records, run | path / iterable / dict，均必填 | 新 HDF5 kind=result，无压缩；来源/run 信息共享存储布局 |
| read_predictions: source | path/DatasetRef，必填 | 生成器逐道集返回 PredictionRecord；只接受结果种类/必要字段 |
| plot_gather: path,input_array,prediction | path、同形二维数值，必填 | input/prediction 图，共享 input-only 显示范围；不改变结果数值 |
| plot_gather: sampling,target,percentile | sampling dict必填；target可选None；percentile默认99. | 时间完整才显示秒，否则 sample index；标签可选第三图 |

<!-- BEGIN GENERATED PARAMETERS -->
### Writer display

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `comparison_layout` | "any" | no | — | {"enum": ["standard", "residual"]} | Optional four-panel waveform comparison including prediction minus reference; unlabeled prediction keeps two panels. |
| `training_monitor` | "object" | no | — | {"additionalProperties": false, "required": []} |  |
| `max_figures` | "integer" | no | 1 | {"minimum": 0} | Maximum per-run gather figures; zero disables plotting. |
| `percentile` | "number" | no | 99.0 | {"exclusiveMinimum": 0, "maximum": 100} | Input-only absolute percentile for shared figure display range. |

### Training monitor

| Parameter | Type | Required | Default | Constraints | Effect |
| --- | --- | --- | --- | --- | --- |
| `sample_interval` | "integer" | no | 5 | {"minimum": 0} | Completed-epoch interval for a validation waveform sample figure; zero disables. |
| `curve_interval` | "integer" | no | 5 | {"minimum": 0} | Refresh training curves every N epochs and at completion; zero disables. |
| `metric_interval` | "integer" | no | 5 | {"minimum": 0} | Reconstruct training and validation gathers for original-amplitude monitoring every N epochs; zero disables. |
| `seed` | "integer" | no | 42 | {"minimum": 0} | Independent monitoring sample and sampling seed; training RNG is restored afterward. |
| `max_gathers` | ["integer", "null"] | no | null | {"minimum": 1} | Optional explicit per-split monitoring gather cap; null covers all split gathers. |
<!-- END GENERATED PARAMETERS -->

HDF5 根含 /run，逐道集含 source_key/source_positions（原 trace 索引）、fields/prediction、fields/coverage、fields/prediction_valid 和字段语义；原基础文件 schema/UUID/revision/事务逻辑继续复用。未覆盖数值为 NaN，不能当有效零值。主结果支持波形或初至概率；逐道到时作为下文附加字段保存，任意训练辅助结果不自动写入。

最小读取：

```python
from seismic.outputs import read_predictions
for record in read_predictions("prediction/predictions.h5"):
    print(record.source_key, record.prediction.shape, record.coverage.sum())
```

真实产物由 `seismic-predict` 同时写 predictions.h5、metrics.json（有标签另有 CSV）、最多 max_figures 张 PNG 和 artifacts.json。无标签仍生成 input/prediction 图，指标标不适用。结果文件是独立数据身份，不自动当训练输入；要用于下一任务必须显式选择字段。

扩展参数在 config.OUTPUT_SCHEMA 定义并在 inference/plot 消费；再同步参数生成表与 CLI 闭环测试。新增结果字段/axes/后处理必须更新 PredictionRecord 校验、共同存取和读回/覆盖测试，不复制 HDF5 写入代码。新增图像展示只依赖结果/明确输入和可选参考，不能倒过来参与预处理统计。旧 NPY 输出与旧去噪 context 不作为通用新格式猜测输入。

验证：`.venv/bin/python -m pytest -q tests/workflow/test_workflow.py tests/data/test_storage.py tests/test_docs.py`；包含原尺寸、变道数、多文件身份、无标签图、结果读取、写失败以及图像文件存在。Matplotlib 为可选训练/预测依赖。

## B阶段：概率与到时的联合结果

`PredictionRecord`新增可选`additional: dict[str,PredictionField]`（默认独立空字典），其余十个必填字段和旧调用保持。主prediction仍是二维[trace,time]；波形domain为original_amplitude，初至domain为probability、meaning为first_break_probability。概率默认float32，waveform默认float64累加结果。

`PredictionField`字段均必填，只有units可选None：

| 字段 | 类型与作用 |
| --- | --- |
| values | 实数数值ndarray，维数与axes一致，有效值必须有限 |
| meaning / domain | 非空str，分别声明物理含义与数值域 |
| axes | 显式轴tuple；本批实际使用(trace,)到时和(trace,time)主结果 |
| coverage / prediction_valid | 同形bool ndarray，预测有效性不能超出覆盖 |
| units | str或None，采样点为sample、物理时间为s |

初至附加输出为`pick_sample`：float64[trace]零基采样点（整数值），domain=sample_index。只有来源同时有dt_seconds和t0_seconds时生成`pick_time_seconds=t0+pick_sample*dt`，float64[trace]、domain=physical_time；没有采样信息不猜0起点或默认间隔；秒字段保留NaN/valid=false，以支持同一次运行混合已知和未知采样来源，coverage仍记录原道覆盖。无过阈值的道使用NaN/valid=false，而coverage=true，区别于未覆盖。来源source_key、source_indices及采样元信息保留。

有附加输出时业务provenance记录`result_contract_version=2`和`additional_outputs`域/掩码映射；仍使用原HDF5 schema_version=1、kind=result和同一事务底座。fields下附加`pick_sample`及其`pick_sample_coverage`/`pick_sample_valid`，秒值同理；FieldSpec保存axes/meaning/units/related_to。没有附加输出时保留原布局。read_predictions接受原波形结果和新结果，校验附加字段引用/轴/有效性，未知结果合同版本失败。

```python
from seismic.outputs import read_predictions
for result in read_predictions("prediction/predictions.h5"):
    probability = result.prediction
    pick = result.additional["pick_sample"]
    print(result.source_indices[pick.prediction_valid], pick.values[pick.prediction_valid])
```

`plot_prediction(path,input_array,result,*,target=None,percentile=99.0)`前三参数必填；原幅值委托plot_gather，初至显示输入及固定[0,1]色标概率图，叠加有效到时，时间轴明确采用sample index。图像不会改变概率或用标签决定显示范围。未知domain须新增renderer或设max_figures=0。

扩展附加结果须定义PredictionField语义/轴/dtype、有效性、units及对应处理组件，禁止覆盖prediction/coverage/prediction_valid或与其他掩码重名；写读测试验证来源和缺失表示。不得另写事务存储或将辅助训练Tensor无声明落盘。示例与完整CLI见[初至配置](../../../configs/first_break/README.md)，验证`tests/workflow/test_inference_contract.py`和既有storage/workflow测试。


## 四联图、训练曲线与完整指标CSV

training.py拥有plot_sample(path,observation,prediction,target,*,sampling,title,percentile=99)及plot_curves(root,history)，只绘图。输入三个同形二维原幅值数值数组，残差为prediction−target；前三图共享三者绝对幅值百分位的最大值，残差独立色标，NaN遮蔽。已知dt与t0才画秒轴；不伪造未知时间起点。plot_prediction新增可选comparison_layout="standard"；显式residual且有参考时委托四联图，无标签仍画input/prediction两图。旧省略参数保持原图式；色标范围只用于显示。

监控参数由上方schema生成表拥有；train/validation指标在history.json逐道集保留，loss_curve.png单独标网络域objective，metrics_curve.png标原幅值有限道集均值，visualizations/epoch_XXXX.png是随机验证patch。训练监控不支持的特殊生命周期在各自schema明确拒绝。plot_curves不重新计算指标；0关闭相应输出，max_figures只控制独立推理图。

metrics.py的write_metrics_csv(path,rows,evaluator)供普通/特殊预测共用：有评价行才生成metrics.csv；预测列保留原名，附input_和delta_前缀列。JSON是完整结果，另含真实dt、频带范围、非有限原因及有效数量；CSV空值必须结合JSON判断，不能当零。无标签没有伪指标或残差图。正式9配置最多5张推理道集图，写入HDF5的全部预测不受图数限制。

扩展图式只添加renderer和opt-in schema，不能改评价域/随机训练轨迹。最小/真实配置见[随机噪声](../../../configs/random_noise/README.md)；验证`python -m pytest -q tests/workflow/test_training_monitor.py tests/workflow/test_workflow.py tests/test_docs.py`。


普通训练的独立完整验证道集图集由 [visualization](../visualization/README.md) 拥有，复用本模块 HDF5 和四联图；固定/随机选样、监听和失败保留不属于 outputs。原 training_monitor 参数及消费者保持。
