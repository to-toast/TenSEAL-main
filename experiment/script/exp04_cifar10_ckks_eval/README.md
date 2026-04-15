# exp04_cifar10_ckks_eval

本实验用于补充 `exp01_cifar10_square_x1`、`exp02_cifar10_square_x2`、`exp03_cifar10_cheb_square_x2` 的密文推理评估。

评估口径：

1. 输入使用 CKKS 加密。
2. 首层卷积在密文上执行。
3. 首层卷积输出解密后，后续卷积和全连接层继续以明文完成。
4. 统计预测一致率、容差内比例、RMSE 与单样本平均推理时间。

默认输出目录：

- `experiment/result/exp04_cifar10_ckks_eval/`

默认产物：

- `*_ckks_results.json`
- `*_ckks_details.json`
- `summary.csv`
- `summary.json`
- `summary_table.tex`

运行方式：

```bash
python eval.py
python eval.py --num_test_samples 50
python eval.py --models exp03_cifar10_cheb_square_x2
```
