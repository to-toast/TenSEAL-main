# CIFAR-10 CKKS 误差指标汇总

数据来源：`experiment/encrypted_inference/result/*_ckks_details.json`

统计对象：CIFAR-10 固定分层测试子集，`num_samples = 1000`，`seed = 42`，每类 100 个样本。

统计口径：

- `MatchRate`：密文推理预测类别与明文推理预测类别一致的样本比例。
- `TolRate@t`：样本级容差比例，判定条件为该样本所有输出 logits 的 `MaxAE <= t`。
- `MAE`：所有有效样本的逐样本 `mean_abs_diff` 平均值。
- `MaxAE`：所有有效样本中的最大绝对误差。
- `RMSE`：按所有有效样本的逐样本 RMSE 平方均值开根号计算。

| Model | Experiment | Samples | MatchRate (%) | TolRate@1e-2 (%) | TolRate@5e-2 (%) | TolRate@1e-1 (%) | MAE | MaxAE | RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Square x1 | `exp01_cifar10_square_x1` | 1000 | 100.00 | 34.30 | 99.90 | 99.90 | 0.005563 | 0.103624 | 0.007772 |
| Square x2 | `exp02_cifar10_square_x2` | 1000 | 99.80 | 13.20 | 96.40 | 99.60 | 0.009071 | 0.409133 | 0.015376 |
| Cheb+Square x2 | `exp03_cifar10_cheb_square_x2` | 1000 | 99.90 | 46.50 | 99.90 | 100.00 | 0.004724 | 0.062401 | 0.006312 |

## LaTeX 表格

```tex
Square x1 & 1000 & 100.00 & 34.30 & 99.90 & 99.90 & 0.005563 & 0.103624 & 0.007772 \\
Square x2 & 1000 & 99.80 & 13.20 & 96.40 & 99.60 & 0.009071 & 0.409133 & 0.015376 \\
Cheb+Square x2 & 1000 & 99.90 & 46.50 & 99.90 & 100.00 & 0.004724 & 0.062401 & 0.006312 \\
```
