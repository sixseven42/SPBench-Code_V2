# 六类任务怎么选配置

六类任务共用train/test/predict入口。先明确输入、监督目标、最终输出和评价参考，再选网络；任务名本身不会替你生成标签、mask或专用训练器。下表的短例子可直接配合[教学数据](../examples/tutorial/README.md)运行。

## 五类任务的完整配置教程

每篇先说明本实验的选择及理由，再按输入、命令、配置和产物展开。正式预算为波形任务200轮、初至20轮；教程不把已有短流程验证当作完整训练结果。

| 任务 | 教程 | 选定配置 |
| --- | --- | --- |
| 插值 | [SEG C3 U-Net](examples/segc3_interpolation.md) | [segc3_unet.yaml](../configs/interpolation/segc3_unet.yaml) |
| 面波 | [SEG C3 DnCNN](examples/segc3_ground_roll.md) | [segc3_dncnn_level1.yaml](../configs/ground_roll/segc3_dncnn_level1.yaml) |
| 多次波 | [total_nodw Attention U-Net](examples/total_nodw_multiples.md) | [total_nodw_atten_unet.yaml](../configs/multiples/total_nodw_atten_unet.yaml) |
| 混叠 | [T02_mod ResUNet](examples/t02_mod_blending.md) | [t02_mod_res_unet.yaml](../configs/blending/t02_mod_res_unet.yaml) |
| 初至 | [Halfmile ResUNet](examples/halfmile_first_break.md) | [halfmile_res_unet.yaml](../configs/first_break/halfmile_res_unet.yaml) |

随机噪声另有[SEG C3 U-Net 50轮实验及结果](examples/segc3_random_noise.md)。

## 可运行的小例子

| 场景 | 科学配置 | 教学数据 / runtime前缀 | test preparation |
| --- | --- | --- | --- |
| 随机噪声压制 | [random_noise](../examples/tutorial/random_noise.yaml) | clean.h5 / random_noise | synthetic |
| 插值 | [interpolation](../examples/tutorial/interpolation.yaml) | complete.h5 / interpolation | synthetic |
| 混叠压制 | [blending.yaml](../examples/tutorial/blending.yaml) | paired_clean.h5 / blending | existing |
| 面波压制 | [ground_roll.yaml](../examples/tutorial/ground_roll.yaml) | paired_noise.h5 / ground_roll | existing |
| 多次波压制 | [multiples.yaml](../examples/tutorial/multiples.yaml) | paired_noise.h5 / multiples | existing |
| 初至拾取 | [first_break.yaml](../examples/tutorial/first_break.yaml) | first_break.h5 / first_break | existing |
| 插值的多输入/辅助输出例子 | [interpolation_cfunet.yaml](../examples/tutorial/interpolation_cfunet.yaml) | clean.h5 / cfunet | synthetic |

命令格式如下，先完整执行首次教程的数据准备：

```bash
seismic-train examples/tutorial/random_noise.yaml --runtime .local/tutorial/random_noise-train-runtime.yaml
seismic-test .local/tutorial/random_noise/train/best.pt --manifest .local/tutorial/random_noise/train/split_manifest.json --preparation synthetic --runtime .local/tutorial/random_noise-test-runtime.yaml
seismic-predict .local/tutorial/random_noise/train/best.pt .local/tutorial/external.h5 --runtime .local/tutorial/random_noise-predict-runtime.yaml
```

这两份合成教学配置复用现有处理配方，但显式把评价参考分别设为clean/reference；原synthetic_gather训练示例没有声明这个独立参考，不能直接当完整test教程使用。其他行替换配置、runtime前缀和preparation。插值（含CFunet）predict输入用masked.h5，携带input和observed；其他任务用external.h5。初至也可对无标签input预测概率/到时，但没有真值误差。每个任务输出到自己的train/test/predict目录。

这些波形仅是确定性教学数组；paired_noise不是可信面波/多次波模拟，paired_clean不是可信混叠模拟。短例子验证字段、优化、恢复和评价连接，不证明地球物理效果。真实数据要求与正式实验见[六任务配置](../configs/README.md)。

## 随机噪声：目标选择与归一化范围

clean经add_noise得到input，再经target构造标签。预测干净信号用copy(clean)，kind=signal；预测原始噪声用原域input-clean并共享input归一化，kind=direct_noise；预测归一化域相减残差则kind=residual。后两种最终需要subtract_from_input=true，参考用独立clean。不能只把task.target_meaning改成noise就认为完成目标切换。

normalize.method与scope独立：常用max_abs、minmax、mean_std；global只拟合训练总体并冻结，gather按当前整个道集，patch按当前块且目前只支持max_abs。含平移的归一化中，直接噪声与残差的逆处理不同，见[组件选择](components.md)。

真实SEGC3 201道/集、FFID 1—7训练、8验证、9测试的噪声clean监督、噪声noise监督、插值完整信号监督三条路径×三范围九组合已提供[完整配置及验收](../configs/validation/README.md)。那九组是max_abs范围比较，不能把它解释为所有公式×范围×目标都逐一真实验收。

## 插值：缺失输入，完整监督

trace_mask在完整道集上生成input及observed，再切patch；random/uniform/continuous规则见[处理手册](reference/processing.md)。observed=1表示已观测、0表示缺失。完整target在缺道处仍有真值，MSE仍应监督这些位置，不把observed代替label_validity。

CFunet的forward需要x与mask，输出final为主结果、coarse为训练辅助，损失cfunet_mse_fourier使用两者；这仍是普通共享监督训练。已有缺道外部数据必须带真实mask；新框架不从幅值阈值猜测它。仅固定历史复现保留旧阈值规则。

## 混叠、面波、多次波：先明确配对

混叠例子直接学习clean；面波/多次波例子学习noise并在原幅值恢复后从input相减，用独立clean评价。你的真实数据若直接提供clean，也可选择已有共享网络与信号监督，但要完整声明目标/恢复/参考，不能照抄噪声例子的kind。

面波AFM、插值SSIM/Fourier等计算整patch结构。输入缺道可用，真值缺失或结构补齐会拒绝；不要通过关闭校验隐藏科学含义不明的问题。sagan在本库是普通监督生成器，不代表GAN交替训练。physics_dnn也不等于Physics UNet/physics_joint；后者仍暂缓。

## 初至：概率与到时

模型输出logits，解释器按input_domain=logits转换概率、拼接，再按显式threshold取首次过阈值位置。教程阈值0.5是例子，非无需确认的隐含科学默认。标签为完整二值0→1阶跃；标签不参与幅值归一化。

本页小教程保留原显式有效性，完整全零标签可作训练负类；正式Halfmile v4则在切patch前通过first_break_label_validity排除整道全零，有初至道的全零patch仍参与。两者配置身份不同，迁移没有改变任何配方。到时评价中，全零或缺完整有效标签的道都不计入真值并单列。coverage/命中率分母包含所有有到时真值道，漏检算失败；MAE/RMSE/MBE只在成功检出道上计算，因此必须与检出数量一起看。采样点误差不是毫秒，有dt/t0时才有可靠秒值。

HUNet须设置return_sides与structured的fused/sides映射，配first_break_hunet损失；仅想做主预测也沿用权重绑定结构。[初至目录](../configs/first_break/README.md)列出七个已接入模型及真实例子。旧patch/batch初至评价另属历史协议，不与新完整段指标混比。
