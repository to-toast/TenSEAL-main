# CIFAR-10 端到端 CKKS CNN 原型实验

本实验位于 `experiment 2/end_to_end_encrypted_inference/`，目标是验证三组多项式 CNN 是否可以做到中间层不解密，仅在最终 logits 解密。

## 结果汇总

| Model | CKKS profile | Samples | Success | Enc Acc | MatchRate | TolRate | Avg RMSE | MaxAE(avg) | Time/sample(s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Square x1 | 8192 / [31, 26x6, 31] | 10 | 10 | 0.300 | 0.800 | 0.000 | 0.605186 | 1.081276 | 5.187 |
| Square x2 | 16384 / [40, 26x8, 40] | 10 | 10 | 0.200 | 0.300 | 0.000 | 4.660753 | 9.916849 | 22.234 |
| Cheb+Square x2 | 16384 / [40, 26x8, 40] | 10 | 10 | 0.500 | 0.400 | 0.000 | 1.990746 | 3.483837 | 18.402 |

## 结论

1. `Square x1` 可以在 8192 参数下完成端到端 CKKS 原型推理，但 10 样本中仍有少量明密预测漂移。
2. `Square x2` 和 `Cheb+Square x2` 需要 16384 与更长模数链才能避免 `scale out of bounds`，说明双卷积端到端乘法深度明显更紧。
3. 双卷积模型虽然可执行，但当前 TenSEAL `CKKSVector.matmul` 展开的 Conv2 精度不足，导致 logits RMSE 较高，暂不适合作为可靠 1000 样本端到端评估。
4. 现阶段最合理的论文表述是：已完成端到端全密文 CNN 原型验证；`Square x1` 可作为可运行基线，双卷积路线可行但需要进一步优化 packing、参数链或降低网络深度/数值范围。

补充可靠化尝试与根因分析见 `double_conv_reliability_attempts.md`。

## 运行记录

- `Square x1`: `python eval_e2e.py --config config_square_x1_8192.json`
- `Square x2` / `Cheb+Square x2`: `python eval_e2e.py --config config.json` 或 `python eval_e2e.py --config config_e2e_10.json`
