# SEGC3/SEG45 九组合流程验证

本目录是可执行的新框架流程验收配置，不是历史训练效果配方。已有 clean HDF5 按201道/集组织，1809道集，每道625采样点；FFID数值排序后的前7组训练、第8组验证、第9组测试。由于原来源组首次出现顺序为 `[1,34,10,35,2,36,13,37,3]`，配置显式训练组 `[0,4,8,2,6,1,3]`、验证 `[5]`、测试 `[7]`，对应1407/201/201道集，测试FFID=37、原gather_id=1407…1607。不要将这个配置套在不同组顺序的外部数据上。

| 配方前缀 | 训练目标 | 最终结果/参考 | 观测 |
| --- | --- | --- | --- |
| noise_clean | clean | clean / 原clean | Gaussian 5dB、seed42、fixed |
| noise_noise | input−clean | input−恢复后的noise / 原clean | 与上行完全相同 |
| interpolation | 完整clean | 完整clean / 原clean | random缺道0.5、seed42、fixed、1=已观测 |

每行有 global/gather/patch 三个 YAML，共9组；均用 max_abs 公式，区别是统计范围。global 在全部1407个训练道集拟合并冻结；gather/patch 从当前观测输入拟合，插值排除缺失位置。噪声/mask 在归一化前整道集生成，因此不同范围和噪声目标不改变测试观测。patch128×256、stride64×128，边界贴合覆盖整个201×625道集，每道集12块；输出逐patch逆处理再融合。

U-Net base_channels=2/depth=2，真实训练1epoch/最多2训练batch及1验证batch（batch4），用于检查执行与状态，不证明收敛、模型优劣或论文指标。测试不限制batch数，对全部201道集/2412patch执行。训练上限不缩小global拟合总体。外部已有观测选 existing，无标签使用 infer；完全新 clean 数据要模拟退化才选 synthetic。

先安装 `pip install -e '.[train,test]'`，建立机器资源文件 train-runtime.yaml（sources.prepared 指向上述真实clean HDF5，output_dir 为新训练目录）；test-runtime.yaml 只需新 output_dir，device/num_threads 见 runtime_cpu.example.yaml。运行一组：

```bash
python scripts/train.py configs/validation/noise_noise_global.yaml --runtime train-runtime.yaml
python scripts/test.py TRAIN/best.pt --manifest TRAIN/split_manifest.json --preparation synthetic --runtime test-runtime.yaml
python scripts/test.py TRAIN/best.pt --source NEW_PAIRED.h5 --preparation existing --runtime external-runtime.yaml
python scripts/infer.py TRAIN/best.pt NEW_INPUT_ONLY.h5 --runtime predict-runtime.yaml
```

TRAIN/best.pt 以训练输出 artifacts.json 的 checkpoint 路径为准。后三者使用不同新输出目录。九组使用相同数据来源，但各自训练/测试目录；更改公式、划分或随机生成步骤需要新的实验身份。测试请求及观测摘要与结果一起保存，原split/数据不改，不默认另存含噪数组。

职责与参数唯一来源见 [处理](../../src/seismic/processing/README.md)、[推理](../../src/seismic/inference/README.md)、[评价](../../src/seismic/evaluation/README.md)。新增组合通过这些schema配置，不能复制训练/推理器；完整参数在所属模块生成表。验证：`.venv/bin/python -m pytest -q tests/workflow/test_test_execution.py tests/test_docs.py`。真实验收记录在 测试矩阵报告（维护资料不随本仓库分发）。

## C1新增组件的真实验证

新增三个独立实验配置，保留上文数据来源组织、FFID划分、完整测试成员、128×256 patch和短训练预算。每个模型只选一条代表路径，不把三条视为所有模型×处理排列都已验收：

| 配置 | 网络 | 训练目标/最终结果 | 统计范围 |
| --- | --- | --- | --- |
| c1_res_unet_l1.yaml | res_unet | clean / clean | global |
| c1_atten_unet_l1.yaml | atten_unet | noise / input−恢复noise | gather |
| c1_unet_plusplus_l1.yaml | unet_plusplus | 完整clean / 完整clean（随机缺道0.5） | patch |

均使用L1(mean)、base2/depth2，独立clean评价参考。global仍拟合全部1407训练成员；测试不截断，三组各201道集/2412patch。运行命令与上文相同，训练时选择此处配置，测试用preparation=synthetic；已有观测外部输入使用existing，无标签用predict。

参数唯一来源、字段/状态/失败和扩展方式沿用[模型](../../src/seismic/models/README.md)、[训练](../../src/seismic/training/README.md)、处理和推理模块；此处只增加具体配置。实际验收及与旧实现的区别见C1报告（维护资料不随本仓库分发）。验证：`.venv/bin/python -m pytest -q tests/training/test_c1_components.py tests/workflow/test_c1_workflow.py tests/test_docs.py`；旧源码等价测试另需SEISMIC_REFERENCE_ROOT。

## C2a普通去噪网络

c2a_fbresnet_l1.yaml、c2a_ffcnn_l1.yaml、c2a_scrn_l1.yaml沿用相同clean源/旧FFID 7/1/1划分，固定高斯5dB→clean监督→input统计的gather max_abs→128×256 patch。每份小模型两次训练更新，原test完整201道集/2412patch；独立clean参考评价。SCRN需要scrn额外依赖且输入映射为x0=input，FBResNet内部已做残差相减，FFCNN采用显式默认固定条件通道。该批L1是独立可组合示例，历史原MSE权重复现另用reproduction配方。

```bash
seismic-train configs/validation/c2a_scrn_l1.yaml --runtime train-runtime.yaml
seismic-test /results/train/best.pt --preparation synthetic \
  --manifest /results/train/split_manifest.json --runtime test-runtime.yaml
```

runtime.sources.prepared映射完整原clean HDF5，输出目录须不存在；可设device=cuda或cpu。短训练只验证流程，不能作为模型效果比较；C2a证据（维护资料不随本仓库分发）记录真实运行和历史实验的不同结论。

## C2b面波四网络

c2b_sanet/dfb_cnn/physics_dnn/enhanced_atten_unet.yaml使用完整面波input/noise/clean配对HDF5，真实FFID顺序1/2/3/6/7/8/11/12/13，前7组训练、第8验证、第9测试；单位索引0—6/7/8，不复用随机噪声文件的FFID映射。global只用1407训练成员的input拟合，128×256 stride64×128；小网络两次更新、全201测试道集/2412patch，前三MSE、Enhanced MSE+0.001AFM。AFM需要完整patch，所有模型经共享解释输出原幅值clean再与独立clean字段评价。

runtime.sources.prepared映射已准备数据；`seismic-train configs/validation/c2b_sanet.yaml --runtime train-runtime.yaml`，随后按[面波命令](../ground_roll/README.md)运行existing原test。数据准备、字段、失败条件和无标签外部预测同该文档。短训练不代表效果；正式旧权重和不同loaded_source历史协议单独见C2b报告（维护资料不随本仓库分发）。

## C2c多次波两网络

`c2c_dnndat.yaml`、`c2c_sagan.yaml`需要完整638个638×1976炮集，input=observed、target=noise、clean为独立干净参考，按FFID前510/64/64分配。256×512窗口、50%重叠、两次训练更新/一次验证batch、完整64测试炮/1792patch。DNNDAT用完整固定宽度/max_abs，SAGAN用宽度8/mean_std；两者global只拟合train输入，使用direct_noise完整逆处理后从原始input相减。

导入/派生参考/训练/续训/测试/新输入命令见[多次波配置](../multiples/README.md)。短训练是流程验收，不是最终效果；SAGAN正式旧权重宽度64，其loaded_source归一化和历史评价另走[reproduction](../reproduction/README.md)。结果见C2c报告（维护资料不随本仓库分发）。

## C2d插值三网络

c2d_li2022_caunet/liu2022_wrdl/yu2022_anet.yaml使用已导入clean/FFID的SEGC3 1—9源，旧7/1/1分组、uniform_stride=2、128×256/50% overlap及input-owned patch max_abs；监督完整clean，CAUNet/ANet用−SSIM+L1，WRDL用1−局部SSIM+Huber。各小模型训练2batch/验证1batch，完整201测试道集/2412patch，评价原幅值clean。逐patch恢复先于拼接。

字段/数据准备/训练/续训/测试/新输入命令见[插值配置](../interpolation/README.md)。这组短训练证明流程，正式历史权重在另一个完整10—18源上验证，不能混为同一个实验。证据见C2d报告（维护资料不随本仓库分发）。


## C3a：CFunet

c3a_park2022_cfunet.yaml在同一SEG45 1—9 clean/FFID源、7/1/1划分上验证普通监督路径。宽2/2层小网络、128×128/stride64、uniform stride2、patch input max_abs；两次训练更新和一次验证batch，完整201测试道集/5427patch。显式observed输入、coarse辅助监督、原cfunet_mse_fourier公式，无专用trainer；训练/续训/外部预测命令见[插值](../interpolation/README.md)。新配方不加旧gain；正式旧权重另用reproduction，短训练不当作效果验收。

C5新增 `c5_blending_unet.yaml`：T02_mod已有输入/clean配对，270道一集、300/43/43顺序划分，每集input max_abs，直接clean监督；两次更新后完整43测试集/2580patch。运行与新外部数据例子见[混叠配置](../blending/README.md)，流程证据见C5报告（维护资料不随本仓库分发）。
