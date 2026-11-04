# 面波压制：历史权重推理

本目录只处理已选定旧权重，不训练、不改参数、不调用旧流程。正式训练配置在[任务目录](../../ground_roll/README.md)；同名文件便于对应网络，历史处理和新正式评价仍有区别。

## 配方与材料

| 配方 | 对应正式入口 |
| --- | --- |
| [segc3_atten_unet_level1.yaml](segc3_atten_unet_level1.yaml) | [../../ground_roll/segc3_atten_unet_level1.yaml](../../ground_roll/segc3_atten_unet_level1.yaml) |
| [segc3_dncnn_level1.yaml](segc3_dncnn_level1.yaml) | [../../ground_roll/segc3_dncnn_level1.yaml](../../ground_roll/segc3_dncnn_level1.yaml) |
| [segc3_enhanced_atten_unet_level1.yaml](segc3_enhanced_atten_unet_level1.yaml) | [../../ground_roll/segc3_enhanced_atten_unet_level1.yaml](../../ground_roll/segc3_enhanced_atten_unet_level1.yaml) |
| [segc3_res_unet_level1.yaml](segc3_res_unet_level1.yaml) | [../../ground_roll/segc3_res_unet_level1.yaml](../../ground_roll/segc3_res_unet_level1.yaml) |
| [segc3_sanet_level1.yaml](segc3_sanet_level1.yaml) | [../../ground_roll/segc3_sanet_level1.yaml](../../ground_roll/segc3_sanet_level1.yaml) |
| [segc3_unet_level1.yaml](segc3_unet_level1.yaml) | [../../ground_roll/segc3_unet_level1.yaml](../../ground_roll/segc3_unet_level1.yaml) |

材料位置与冻结摘要：c2b_baseline_manifest.json（维护资料不随本仓库分发）；新增基础模型的具体权重/基准以对应协议解析结果及验收报告为准。清单中的recipe仍相对于仓库configs/reproduction/，与材料归档目录无关；它是文件路径，内部注册名不随文件改名。

## 数据与执行

SEGC3 level1.0已有input/noise配对，字段input/target，完整1809集；固定协议选201测试集，恢复clean并使用旧评价。来源真实8 ms，旧频带2 ms保留。 数据导入和字段说明见[正式任务的数据入口](../../ground_roll/README.md)。来源关系、道序和权重必须匹配固定协议；错误材料明确拒绝，不放宽加载。

先安装与设备匹配的PyTorch及本项目replay依赖。在仓库根执行以下示例，把checkpoint/source替换成对应原权重与已导入HDF5；这里的权重名是路径占位，不提供下载或分发权重：

```bash
seismic-predict /weights/selected-unet-best.pt /data/ground_roll_pairs.h5 \
  --compatibility configs/reproduction/ground_roll/segc3_unet_level1.yaml \
  --runtime replay-runtime.yaml
```

`replay-runtime.yaml`示例：

```yaml
output_dir: /runs/ground_roll-unet-replay
device: cuda
num_threads: 2
```

输出目录应为新目录。换模型时同时换checkpoint、对应配方和输出目录，不只换文件名而保留其他模型权重。普通参数与运行资源约束见[compat合同](../../../src/seismic/compat/README.md)；用户无需手填SHA，固定身份由协议校验。

Pix2Pix与双变量DDPM分别使用独立replay方法，见[特殊入口](../../special/README.md)。本目录6份YAML只属于普通兼容协议，不新增特殊方法配置格式。

## 输出、对照与边界

`predictions.h5`保留完整预测和原道位置；`metrics_summary.json`保存绑定的历史评价结果，完整指标比较方法见[复现公共说明](../README.md)。波形输出与历史指标域分别记录，初至保存概率/到时；无冻结全量数组时不宣称逐点预测复现。

已完成的真实推理及限制见验收报告（维护资料不随本仓库分发）。本次文件迁移只保持该证据和协议，不代表重新训练或本次重跑所有GPU历史实验。自己的新数据/新训练权重应使用普通test/predict，而非绕过此处的固定材料约束。
