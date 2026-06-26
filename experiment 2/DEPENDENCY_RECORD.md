# 已移除的 TenSEAL 工程依赖记录

本仓库已整理为仅保留 CIFAR-10 实验材料的目录形态。为压缩提交内容并突出实验主线，TenSEAL 源码、构建文件、测试文件和第三方依赖已从工作区删除。

## 已删除内容

### TenSEAL 源码

- `tenseal/`
- `src/`

### 第三方依赖

- `third_party/`

### 构建与工程配置

- `cmake/`
- `BUILD.bazel`
- `CMakeLists.txt`
- `WORKSPACE`
- `setup.py`
- `setup.cfg`
- `pyproject.toml`
- `pytest.ini`
- `requirements_dev.txt`
- `requirements_dev.lock`

### 测试与项目辅助文件

- `tests/`
- `.github/`
- `.clang-format`
- `.dockerignore`
- `.flake8`
- root `README.md`
- `CONTRIBUTING.md`
- `LICENSE`

## 影响

当前目录只保留实验数据、明文训练脚本、密文推理脚本和实验结果。由于本地 TenSEAL 源码与第三方依赖已删除，若要重新运行 CKKS 密文推理，需要在 Python 环境中提前安装可用的 TenSEAL 包，或在外部重新准备 TenSEAL 源码环境。

## 复现建议

1. 准备 Python、PyTorch、torchvision、numpy、matplotlib 等实验脚本依赖。
2. 安装 TenSEAL，例如使用已构建好的 wheel 或独立源码环境。
3. 从 `experiment/plaintext_training/` 复现实验明文训练。
4. 从 `experiment/encrypted_inference/script/` 运行 CKKS 密文推理。

本记录仅说明被删除的工程依赖，不再保存其源码内容。
