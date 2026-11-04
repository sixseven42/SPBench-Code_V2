# 安装

Seismic Benchmark Next 使用 Python 和 PyTorch。第一次使用可以只装 CPU 环境，随后用自动生成的小数据完成[随机噪声压制教程](examples/random_noise.md)。

## CPU 环境

先下载本仓库源码，进入包含 `pyproject.toml` 的目录。以下命令适用于 Linux/bash，使用经过验证的 Python 3.10、PyTorch 2.5.1 CPU 依赖组合。

确认 `python3.10 --version` 可用，然后创建并激活独立环境：

```bash
python3.10 -m venv .local/venvs/tutorial
source .local/venvs/tutorial/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.5.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train]'
python -m pip check
seismic-train --help
```

`pip check` 应显示依赖无冲突；最后一条命令应显示训练帮助。`-e .` 将当前源码安装到环境中，修改源码后无需重新安装。依赖由 `pyproject.toml` 统一声明，不需要额外的 requirements 锁文件。运行测试时另执行 `python -m pip install -e '.[test]'`。

新开终端时，在仓库根目录重新执行：

```bash
source .local/venvs/tutorial/bin/activate
```

如果机器上的 Python 3.10 使用其他命令或路径，只需替换创建环境时的 `python3.10`。项目声明 Python ≥3.10；本教程的 CPU 安装流程按 Python 3.10 验证。

## GPU 环境

在另一个虚拟环境中，按 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/#v251)安装与驱动匹配的 PyTorch 2.5.x CUDA 包，再安装训练依赖：

```bash
python -m pip install -e '.[train]'
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

最后一行应输出 `True`。使用 GPU 时，在运行配置中填写 `device: cuda`；GPU 环境不执行上面的 CPU PyTorch 安装命令。SCRN 的额外依赖见[组件选择](components.md)。

## 进入教程

打开[六类任务实例](README.md#以六类任务为例)，查看完整实验；各步骤的详细设置见[配置与参数](README.md#按步骤说明配置与参数)。若出现命令找不到或依赖问题，先确认环境已激活，再查[常见问题](troubleshooting.md)。
