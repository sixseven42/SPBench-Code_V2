# 共用测试工具

只供tests使用，不属于生产API，不包含待收集的测试用例；helpers依赖生产组件及其他helpers，不能反向导入test_*.py。

| 文件 | 归属/接口 |
| --- | --- |
| data.py | record/config/dataset/data/ragged/rule：可控HDF5/数组来源与筛选配方 |
| experiments.py | experiment、mask_step、configuration、external_masked、check_special_results：实验与无标签外部输入构造 |
| normalization.py | MemoryReader、whole、expected_stats、formula、close：读取记录及独立统计/恢复公式 |
| patch_splits.py | METHODS/spec/add_mask、steps/samples_for/assert_allocation、real_split：patch组合和外部真实源fixture |
| mask_model.py | MaskModel、MODEL_NAME、register_test_model：E07独立输入模型，仅显式注册 |
| branch_model.py | BranchModel、auxiliary_mse、register_extensions：辅助分支/损失测试，仅显式注册 |

调用签名和返回值原样抽取，数学与容差不变；数据构造一般接pytest临时目录，返回DatasetRef或配置dict；normalization提供NumPy预期值；real_split是module作用域、两来源参数化fixture，缺外部环境变量时skip。模型使用float32波形batch、保留真实参数梯度，不写入生产模型注册源码。

最小用法：`from tests.helpers.experiments import experiment`后调用`experiment('dncnn')`。真实fixture在processing/conftest.py通过`from tests.helpers.patch_splits import real_split as real_split`显式注册，测试函数通过real_split参数消费结果。独立进程先显式调用register_test_model/register_extensions，再调用公共train/predict；仅导入模块不注册。

新增工具先检查本目录；保留独立oracle与生产实现的边界，不把待验证实现再次包装成预期结果。新增参数同步全部调用和文档，不维护另一套业务配置默认。验证`.venv/bin/python -m pytest -q`，测试收集和原测试消费者共同检查；不需要单独训练或保存长期产物。

C4a新增实际复用工具：segy.py 的 make_segy 原样抽取自导入测试，first_break.py 的 make_record 原样抽取自初至合同测试；函数AST不变，旧测试与新增 receiver_lines/C4a workflow 共用，不反向导入测试模块。
