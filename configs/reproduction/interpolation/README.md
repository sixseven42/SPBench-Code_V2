# 插值：历史权重推理

本目录只处理已选定旧权重，不训练、不改参数、不调用旧流程。正式训练配置在[任务目录](../../interpolation/README.md)；同名文件便于对应网络，历史处理和新正式评价仍有区别。

## 配方与材料

| 配方 | 对应正式入口 |
| --- | --- |
| [segc3_atten_unet.yaml](segc3_atten_unet.yaml) | [../../interpolation/segc3_atten_unet.yaml](../../interpolation/segc3_atten_unet.yaml) |
| [segc3_dncnn.yaml](segc3_dncnn.yaml) | [../../interpolation/segc3_dncnn.yaml](../../interpolation/segc3_dncnn.yaml) |
| [segc3_caunet.yaml](segc3_caunet.yaml) | [../../interpolation/segc3_caunet.yaml](../../interpolation/segc3_caunet.yaml) |
| [segc3_wrdl.yaml](segc3_wrdl.yaml) | [../../interpolation/segc3_wrdl.yaml](../../interpolation/segc3_wrdl.yaml) |
| [segc3_cfunet.yaml](segc3_cfunet.yaml) | [../../interpolation/segc3_cfunet.yaml](../../interpolation/segc3_cfunet.yaml) |
| [segc3_res_unet.yaml](segc3_res_unet.yaml) | [../../interpolation/segc3_res_unet.yaml](../../interpolation/segc3_res_unet.yaml) |
| [segc3_unet.yaml](segc3_unet.yaml) | [../../interpolation/segc3_unet.yaml](../../interpolation/segc3_unet.yaml) |
| [segc3_anet.yaml](segc3_anet.yaml) | [../../interpolation/segc3_anet.yaml](../../interpolation/segc3_anet.yaml) |

材料位置与冻结摘要：c2d_baseline_manifest.json（维护资料不随本仓库分发）、c3a_baseline_manifest.json（维护资料不随本仓库分发）；新增基础模型的具体权重/基准以对应协议解析结果及验收报告为准。清单中的recipe仍相对于仓库configs/reproduction/，与材料归档目录无关；它是文件路径，内部注册名不随文件改名。

## 数据与执行

完整shots10–18的1809个clean道集；以clean字段导入，不预先人为缺道。协议按原规则构造uniform50观测，含旧增益/归一化。来源真实8 ms，旧gain/频带计算2 ms保留。 数据导入和字段说明见[正式任务的数据入口](../../interpolation/README.md)。来源关系、道序和权重必须匹配固定协议；错误材料明确拒绝，不放宽加载。

先安装与设备匹配的PyTorch及本项目replay依赖。在仓库根执行以下示例，把checkpoint/source替换成对应原权重与已导入HDF5；这里的权重名是路径占位，不提供下载或分发权重：

```bash
seismic-predict /weights/selected-unet-best.pt /data/shots10_18_clean.h5 \
  --compatibility configs/reproduction/interpolation/segc3_unet.yaml \
  --runtime replay-runtime.yaml
```

`replay-runtime.yaml`示例：

```yaml
output_dir: /runs/interpolation-unet-replay
device: cuda
num_threads: 2
```

输出目录应为新目录。换模型时同时换checkpoint、对应配方和输出目录，不只换文件名而保留其他模型权重。普通参数与运行资源约束见[compat合同](../../../src/seismic/compat/README.md)；用户无需手填SHA，固定身份由协议校验。

所选8网络均是普通监督；CFunet通过多输入/辅助输出适配，仍使用同一预测入口。

## 输出、对照与边界

`predictions.h5`保留完整预测和原道位置；`metrics_summary.json`保存绑定的历史评价结果，完整指标比较方法见[复现公共说明](../README.md)。波形输出与历史指标域分别记录，初至保存概率/到时；无冻结全量数组时不宣称逐点预测复现。

已完成的真实推理及限制见验收报告（维护资料不随本仓库分发）。本次文件迁移只保持该证据和协议，不代表重新训练或本次重跑所有GPU历史实验。自己的新数据/新训练权重应使用普通test/predict，而非绕过此处的固定材料约束。
