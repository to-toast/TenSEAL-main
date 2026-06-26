# exp03 beta 实验

本目录用于 `exp03_cifar10_cheb_square_x2` 的 beta 参数敏感性实验。

测试 beta 值：

- `0.10`
- `0.15`
- `0.20`
- `0.25`
- `0.30`
- `0.35`
- `0.40`
- `0.45`
- `0.50`
- `0.52`
- `0.55`
- `0.60`
- `0.65`
- `0.70`
- `0.75`

目录说明：

- `prepare_beta_layout.py`：生成每个 beta 的独立脚本目录与结果目录
- `run_beta_sweep.py`：依次运行所有 beta 的训练、评估与单次绘图
- `summarize_beta_sweep.py`：汇总全部 beta 结果并输出对比表和总图
- `beta_0pXX/`：对应 beta 的独立配置目录
