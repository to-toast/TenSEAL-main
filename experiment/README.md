# experiment 目录说明

本目录是当前论文实验的唯一工作区。后续所有新实验均在本目录下开展，不再向旧的 `experiments/`、`results/`、`scripts/` 目录追加新的实验内容。

目录结构如下：

```text
experiment/
├─ 实验手册.md
├─ cifar/
│  ├─ cifar10/
│  └─ cifar100/
├─ result/
└─ script/
```

使用规则：

1. `cifar/` 仅用于存放 CIFAR-10 与 CIFAR-100 数据集及其预处理产物。
2. `script/` 下每次实验必须建立独立子目录，存放该次实验的训练、评估、可视化与配置脚本。
3. `result/` 下每次实验必须建立与脚本目录同名的独立子目录，存放模型、日志、图表、表格与统计结果。
4. 建议脚本目录与结果目录一一对应，例如 `script/exp01_cifar10_square_x1/` 对应 `result/exp01_cifar10_square_x1/`。
5. 实验设计、指标口径和归档规范以 [实验手册.md](/f:/crypto/TenSEAL-main/experiment/实验手册.md) 为准。
