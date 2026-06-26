# 双卷积端到端可靠化尝试记录

目标：尝试将 `Square x2` 与 `Cheb+Square x2` 从“端到端可执行”推进到“明密预测可靠一致”。

## 当前状态

端到端脚本已经做到中间层不解密，仅最终 logits 解密：

```text
Encrypt input
-> encrypted Conv1
-> encrypted polynomial activation
-> encrypted Conv2
-> encrypted Square
-> encrypted FC1
-> encrypted Square
-> encrypted FC2
-> decrypt logits
```

现有 10 样本结果见 `e2e_summary.csv`：

| Model | CKKS profile | MatchRate | Avg RMSE | Time/sample(s) |
| --- | --- | ---: | ---: | ---: |
| Square x1 | 8192 / [31, 26x6, 31] | 0.800 | 0.605186 | 5.187 |
| Square x2 | 16384 / [40, 26x8, 40] | 0.300 | 4.660753 | 22.234 |
| Cheb+Square x2 | 16384 / [40, 26x8, 40] | 0.400 | 1.990746 | 18.402 |

因此，双卷积端到端当前是 proof-of-concept，而不是可靠推理结果。

## 已尝试方案

### 1. 增大 CKKS 参数链

尝试过：

- `poly_modulus_degree = 16384`, `scale = 2^26`
- `poly_modulus_degree = 16384`, `scale = 2^35`
- `poly_modulus_degree = 16384`, `scale = 2^38`
- `poly_modulus_degree = 16384`, `scale = 2^40`
- `poly_modulus_degree = 32768`, `scale = 2^40`
- 更长的 40-bit modulus chain

观察：

- 默认 8192 参数会在双卷积端到端中触发 `scale out of bounds`。
- 16384 与更长模数链可以让双卷积跑完。
- 但 `Square x2` 单样本 logits RMSE 仍约为 `4.55` 到 `4.77`，没有随 scale 或 modulus chain 明显下降。

结论：主要问题不是单纯 scale 精度不足，也不是模数链长度不足。

### 2. 验证 Conv2 明文矩阵展开

将 `Conv2(8x16x16 -> 16x7x7)` 展开为明文矩阵后，在纯 NumPy 中对照 PyTorch：

```text
Conv2 matrix RMSE ~= 1.6e-7
MaxAE ~= 7.3e-7
```

结论：Conv2 的矩阵展开和张量顺序是正确的。

### 3. 使用精确 Act1 重新加密再执行 Conv2

将明文模型中的精确 `Act1` 作为新鲜 CKKS ciphertext 输入 Conv2：

```text
scale = 2^26: Conv2 RMSE ~= 2.9e-4
scale = 2^40: Conv2 RMSE ~= 4.2e-7
```

将精确 `Conv1 pre-activation` 新鲜加密后，在密文中执行 Square，再进入 Conv2：

```text
Act1 after encrypted square RMSE ~= 3.3e-7
Conv2 RMSE ~= 1.3e-6
```

结论：`Square -> Conv2 matmul` 本身可以可靠；如果 Conv1 后存在类似 bootstrapping / refresh / re-encryption 的效果，双卷积后半段是可以稳定的。

### 4. 替换 Conv1 实现

尝试将 Conv1 也展开为明文矩阵，避免 `conv2d_im2col`：

```text
Conv1 matrix output RMSE ~= 3.6e-7
Act1 RMSE ~= 1.1e-6
Conv2 RMSE ~= 0.1403
Final logits RMSE ~= 1.575
```

这比原始 `conv2d_im2col` 路径有所改善，但仍不能达到可靠明密一致。

结论：即使 Conv1 解密值非常准确，Conv1 线性层产生的 ciphertext 继续接 `Square -> large matmul` 时仍会产生结构性误差。

### 5. 按输出通道拆分 Conv2

尝试将 `2048 x 784` 的 Conv2 矩阵拆成 16 个 `2048 x 49` 小矩阵，以减少单次 `matmul` 输出维度。

观察：

- 单样本微基准超过 10 分钟仍未完成，实际成本过高。

结论：该方案可能有诊断价值，但不适合作为当前实验的可运行路线。

## 根因判断

当前证据表明，双卷积不可靠的核心瓶颈不是：

- Conv2 权重展开错误；
- CKKS scale 太低；
- modulus chain 太短；
- Square 激活本身不可执行。

更可能是：

1. TenSEAL `CKKSVector.matmul` 或 `conv2d_im2col` 产生的中间 ciphertext 虽然解密值准确，但其 scale/level/noise 状态在后续 `Square -> large matmul` 中不够稳定。
2. 双卷积模型的 Conv2 和后续 FC1 对 Act1 误差非常敏感，少量中间密文状态误差会被平方和全连接层放大到 logits 级别。
3. 当前 TenSEAL 0.3.16 没有可直接使用的 CKKS bootstrapping/refresh，因此无法在保持真正端到端全密文的同时重置中间 ciphertext 状态。

## 可靠化方向

优先级从高到低：

1. 重新设计 HE 专用双卷积网络，降低乘法深度和中间激活范围。
2. 训练时加入 CKKS/Conv2 误差模拟或 margin regularization，提高 logits margin。
3. 换用支持 bootstrapping 或更细粒度 rescale/level 管理的 HE 框架。
4. 手写 rotation-based Conv2 packing，替代 TenSEAL `CKKSVector.matmul` 的大矩阵路径。
5. 若论文允许，可报告“端到端可执行 + refresh 诊断可可靠”，但不能把 refresh 诊断称为真正端到端。

## 当前可报告结论

双卷积端到端路线在本环境下可执行，但尚未达到可靠推理。`Cheb+Square x2` 比 `Square x2` 的端到端误差更低，但仍不足以支撑 1000 样本可靠评估。

严格表述建议：

> We implemented an end-to-end CKKS prototype for the two-convolution polynomial CNNs. The models can be evaluated without intermediate decryption under an enlarged CKKS parameter set. However, the current TenSEAL vector-matrix pipeline accumulates substantial error after the first encrypted activation and the second convolution. A refresh diagnostic indicates that the remaining network is numerically stable if the first encrypted activation is refreshed, suggesting that reliable end-to-end evaluation would require bootstrapping, a custom packing/rotation implementation, or retraining with CKKS-aware robustness constraints.
