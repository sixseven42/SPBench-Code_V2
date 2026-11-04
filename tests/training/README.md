# 模型/损失合同、训练/续训与CPU分布式loss数学

本目录按能力归属组织验收，独立公式和共用构造在../helpers；不从其他测试模块导入。

运行：`.venv/bin/python -m pytest -q tests/training`。外部数据条件、容差规则、路径迁移和扩展方式由[测试入口](../README.md)拥有。测试生成数据使用临时目录，不入Git；仅所选外部条件显式启用真实源。

`test_c2b_components.py`覆盖面波四网络旧新初始化/forward/梯度/更新/eval、严格权重与参数边界，以及AFM完整patch旧公式/梯度、无效标签拒绝与尾批总体。旧源码仅按SEISMIC_REFERENCE_ROOT在测试中加载；生产路径不依赖它。

C4a的test_c4a_components.py覆盖三种初至头变体，在depth2/3/4、单/双输入和奇数尺寸下与旧初至类逐项对照初始化、forward、输入/参数梯度、Adam更新、eval，以及strict缺键拒绝。需SEISMIC_REFERENCE_ROOT启用旧源对照。

C4b的test_c4b_components.py检查四种真实初至网络的初始化、forward、输入/参数梯度、Adam更新及eval；STUNet同步RNG核对DropPath，DSU保留采样梯度，HUNet检查主/全部side的梯度、return_sides=false及已有深监督loss。数学与参数精确；新训练loss/梯度按float32归约预算另验。非法参数、合法空stage、输出通道与schema/构造默认同步均覆盖。
