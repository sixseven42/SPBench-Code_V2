# 常见错误与检查顺序

先读命令输出最后一条异常，再看运行目录的run.log/artifacts.json；批量看attempt的execution.log与state.json。不要用改标签含义、宽松权重加载或关闭校验掩盖问题。

| 现象 | 常见原因 | 检查与修复 |
| --- | --- | --- |
| 安装失败、Python语法不支持 | 系统python3低于3.10 | 按[安装说明](installation.md)用python3.10创建环境，升级pip并安装相应Torch及项目train依赖；无需额外锁文件 |
| Torch索引找不到flit_core或包名冲突 | 旧pip解析第三方索引元信息失败 | 按quickstart升级pip；查看真实安装日志，不把失败环境当完成 |
| seismic-train找不到 | 环境未激活或未安装包 | 激活环境、pip install -e .；也可用该环境python scripts/train.py |
| source路径不存在 | 相对路径基准理解错误 | 单次CLI runtime按cwd，优先绝对路径；批量按其YAML规则 |
| 输出目录已存在 | 单次运行不覆盖旧证据 | 改成新目录；批量同身份恢复才可复用批量根 |
| NPZ没有key / 形状不符 | 指定错成员、轴顺序或配对 | 明确[gather,trace,time]与key；按真实位置对齐，不自动转置 |
| 字段target/clean/observed缺失 | data.roles或构造步骤不匹配 | 核对HDF5字段、阶段与loss/model_input/reference_field依赖 |
| 无标签预测报需要mask | 网络/normalize使用observed | 导入真实0/1 mask；不靠幅值零推断 |
| split数量与来源不符 | 用道数当道集数、筛选后数量改变 | 看导入/selection摘要及manifest；FFID炮划分不等于前几个patch |
| normalize没有有效观测 | 某统计范围内全部缺失 | 核对mask/范围/缺道规则；不能偷偷用标签计算input尺度 |
| patch范围不支持公式 | patch目前仅max_abs | 采用已支持范围/公式；新公式需明确科学合同后扩展 |
| restore顺序被拒绝 | patch有各自尺度却先拼接 | 配patch_then_merge；各块先逆变换才可合并 |
| SSIM/AFM/Fourier拒绝标签 | 缺标签或结构补齐 | 使用完整有效patch；输入缺道和缺真值不是同一问题 |
| SSIM loss为负 | 使用−SSIM＋L1公式 | 完美预测约−1属既有定义，核对分项而非随意加常数 |
| 模型尺寸/通道错误 | 下采样层级、拼接通道与patch不符 | 查模型参数/forward合同，使用其smoke配置尺寸 |
| SCRN依赖错误 | 缺torchvision或版本不匹配 | 安装scrn可选依赖并核对Torch对应版本 |
| strict checkpoint失败 | 网络/容器/schema/科学配置不匹配 | 使用原结构；指定历史协议才走已确认兼容，不用strict=False |
| 续训缺旧best epoch | 只保留了best.pt或最后文件 | 保留原epoch文件；resume指定epoch状态及新目录 |
| 自定义注册名未知 | 新进程未先register | 先导入扩展示例并register，再调用train/predict |
| 没有指标或null | 无标签、无有效总体或非有限值 | 查看evaluation_status、counts、evidence，不能填0或删行 |
| 初至误差小但效果差 | 条件误差只在检出道统计 | 同看coverage/hit_rate、漏检和真值数量 |
| 历史分数没对齐 | 数据、batch、归一化域或协议不同 | 查看recipe/receipt/comparison；用报告限定容差和材料 |
| 批量拒绝续跑 | 计划/来源/成功产物改变，或目录正被占用 | 保留旧证据，恢复原材料或换新目录；不删除锁骗过校验 |

最短自查顺序：原文件和导入字段→split成员→处理阶段/顺序与mask→模型输入输出→loss依赖→恢复和参考→评价状态与数量。确定是实现问题时记录完整配置、命令、异常、软件版本和最小材料；不要提交私人权重/数据/凭据。

多机/完整DDP、Physics联合流程和AVO尚未提供。已接入的Pix2Pix与DDPM使用[特殊方法命令](../configs/special/README.md)，不使用普通训练命令。
