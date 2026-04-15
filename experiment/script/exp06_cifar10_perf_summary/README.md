# exp06_cifar10_perf_summary

本目录用于继续开展 CIFAR-100 实验的脚本工作区。

当前状态：

1. CIFAR-100 数据集已解压至 `experiment/cifar/cifar100/cifar-100-python/`
2. 结果目录已建立：`experiment/result/exp06_cifar10_perf_summary/`

说明：

1. 目录名按当前任务要求保留为 `exp06_cifar10_perf_summary`
2. 实际实验数据集为 CIFAR-100
3. 后续可在本目录继续补充：
   - `train.py`
   - `eval.py`
   - `plot.py`
   - `config.json`

建议下一步：

1. 选定 CIFAR-10 迁移到 CIFAR-100 的基线结构
2. 先完成明文训练与评估
3. 再决定是否补充 CKKS/密文评估
