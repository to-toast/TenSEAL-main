# OpenFHE 端到端全密文 CNN 实验总结

## 实验定位

本实验评估 OpenFHE CKKS 下的端到端全密文 CNN 推理。实验目标不是重新训练高精度分类器，而是验证：

1. 全流程密文推理能否稳定完成。
2. 密文推理 logits 是否与明文参考 logits 保持一致。
3. 平方激活与 Chebyshev 多项式激活在全密文路径中的数值稳定性。
4. packed Conv2 和 packed FC1 优化后的主要性能瓶颈。

最终采用 `Square x1` 作为轻量单卷积 baseline，采用 `Square x2` 和 `Cheb+Square x2` 作为双卷积主实验模型。

## 实验设置

| 项目 | 设置 |
| --- | --- |
| 数据集 | CIFAR-10 test split |
| 主实验子集 | 固定严格分层 100 样本 |
| 分层方式 | 每类 10 个样本，共 100 个样本 |
| 随机种子 | `seed = 42` |
| 同态库 | OpenFHE C++ |
| 密文方案 | CKKS |
| Ring dimension | `32768` |
| Batch size | `16384` |
| 执行环境 | Windows + MSYS2/MinGW64 |
| 主结果文件 | `batch_runs/openfhe_stratified_100_seed42.csv` |

## 三个实验的整体流程

本项目共组织三个 OpenFHE 端到端密文推理实验：`Square x1`、`Square x2` 和 `Cheb+Square x2`。三者共享相同的总体流程，即先在明文环境中完成模型训练和参考值导出，再在 OpenFHE C++ 中执行端到端密文推理，最后只解密最终 logits 用于误差与预测一致性分析。

### 实验一：Square x1 baseline

`Square x1` 是轻量单卷积 baseline，用于验证基础密文推理链路。

明文阶段完成的工作：

1. 使用 CIFAR-10 训练单卷积 CNN。
2. 将非多项式激活替换为平方激活，使网络结构适合 CKKS 同态计算。
3. 保存训练后的 `best.pt` checkpoint。
4. 在 CIFAR-10 test 样本上执行明文前向推理，导出输入、模型权重、明文 logits、明文预测类别和中间层参考值。

密文阶段完成的工作：

1. OpenFHE C++ 读取明文阶段导出的权重和样本。
2. 将输入图像经 im2col 后编码并加密为 CKKS ciphertext。
3. 在密文上依次执行 `Conv1 -> Square -> FC1 -> Square -> FC2`。
4. 中间层始终保持密文状态，只在最终 logits 处解密。
5. 将解密 logits 与明文 logits 比较，计算 RMSE，并检查密文预测是否等于明文预测。

### 实验二：Square x2 双卷积模型

`Square x2` 是双卷积平方激活模型，用于验证更深 CNN 结构在 OpenFHE 下的端到端可行性。

明文阶段完成的工作：

1. 使用 CIFAR-10 训练双卷积 CNN。
2. 将两个激活层均替换为平方激活，形成适合 CKKS 的多项式网络。
3. 保存训练后的 `best.pt` checkpoint。
4. 对固定样本集合执行明文前向推理，导出 Conv/FC 权重、明文 logits、明文预测和样本标签。
5. 对严格分层 100 样本实验，固定 `seed = 42`，从 CIFAR-10 test split 中每类抽取 10 个样本。

密文阶段完成的工作：

1. OpenFHE C++ 读取导出的模型权重和严格分层样本。
2. 将每个样本编码为 CKKS ciphertext。
3. 在密文上执行 `Conv1 -> Square -> Conv2 -> Square -> FC1 -> Square -> FC2`。
4. `Conv2` 使用输出通道分组 packing，减少逐通道重复计算。
5. `FC1` 使用 packed block / diagonal-BSGS 风格聚合，降低全连接层的同态求和成本。
6. 最终只解密 logits，统计 Enc-Plain Match、RMSE、分类准确率和逐层耗时。

### 实验三：Cheb+Square x2 双卷积模型

`Cheb+Square x2` 是双卷积模型的多项式激活变体，用于比较 Chebyshev 多项式激活与纯平方激活在密文推理中的数值稳定性。

明文阶段完成的工作：

1. 使用 CIFAR-10 训练双卷积 CNN。
2. 第一处激活采用 Chebyshev T3 形式的多项式近似，后续激活保留平方替换。
3. 保存训练后的 `best.pt` checkpoint，并记录 Chebyshev 激活参数。
4. 对相同的固定样本集合执行明文前向推理，导出权重、明文 logits、明文预测和中间层参考值。
5. 严格分层 100 样本实验与 `Square x2` 使用完全相同的样本索引，以保证两组结果可比较。

密文阶段完成的工作：

1. OpenFHE C++ 读取 Cheb+Square 模型权重、Chebyshev 参数和样本数据。
2. 将输入编码并加密为 CKKS ciphertext。
3. 在密文上执行 `Conv1 -> Chebyshev T3 activation -> Conv2 -> Square -> FC1 -> Square -> FC2`。
4. 与 `Square x2` 相同，`Conv2` 使用输出通道分组 packing，`FC1` 使用 packed block 聚合。
5. 最终只解密 logits，计算密文 logits 与明文 logits 的误差，并检查密文预测是否保持一致。

三组实验的关系如下：`Square x1` 验证基础密文链路和轻量 baseline，`Square x2` 验证双卷积平方激活端到端可行性，`Cheb+Square x2` 进一步验证 Chebyshev 多项式激活在双卷积密文网络中的可用性和数值稳定性。

评价指标分为两类：

| 指标 | 含义 |
| --- | --- |
| Enc-Plain Match | 密文预测类别是否等于明文参考预测类别 |
| Label Accuracy | 密文预测类别是否等于 CIFAR-10 真实标签 |
| RMSE | 密文 logits 与明文参考 logits 的均方根误差 |
| Max Abs Logit Error | 所有 logits 维度上的最大绝对误差 |
| Avg Time | 单样本端到端密文推理平均耗时 |

## 单样本 baseline 与架构可行性验证

`Square x1` 是轻量单卷积 baseline，用于验证基础端到端密文推理链路和运行时量级。`Square x2` 与 `Cheb+Square x2` 是双卷积模型，用于验证更深结构下的可行性。

| Model | Samples | Enc-Plain Match | RMSE | Total Time (s) | Plain Pred | OpenFHE Pred |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Square x1 | 1 | 1 | `3.736e-07` | `15.964` | 1 | 1 |
| Square x2 | 1 | 1 | `1.489e-06` | `134.891` | 1 | 1 |
| Cheb+Square x2 | 1 | 1 | `5.043e-07` | `132.848` | 1 | 1 |

该 baseline 表明：单卷积结构的全密文推理可以在较短时间内完成；双卷积结构在数值上同样可行，但运行成本显著增加。

## 严格分层 100 样本主实验

严格分层 100 样本实验是论文主结果。每个 CIFAR-10 类别选取 10 个 test 样本，两个双卷积模型均在相同样本集合上完成端到端全密文推理。

| Model | Samples | Class Balance | Enc-Plain Match | Label Accuracy | Failed | Avg RMSE | Max RMSE | Max Abs Logit Error | Avg Time (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Square x2 | 100 | 10/class | 1.0000 | 0.6600 | 0 | `1.336e-06` | `2.797e-06` | `5.243e-06` | `188.700` |
| Cheb+Square x2 | 100 | 10/class | 1.0000 | 0.7100 | 0 | `9.740e-07` | `2.111e-06` | `5.182e-06` | `185.891` |

结论：

- 两个模型的 `Enc-Plain Match` 均为 `100%`，说明密文推理没有改变明文参考模型的最终预测类别。
- 两个模型的平均 RMSE 均处于 `1e-6` 量级，最大 RMSE 也保持在较小范围。
- `Cheb+Square x2` 在该严格分层子集上的 label accuracy 为 `71%`，高于 `Square x2` 的 `66%`。
- 两个模型的平均单样本端到端耗时约 `186-189s`。

## 100 样本分布统计

为避免只报告平均值带来的偶然性，进一步统计严格分层 100 样本上的 RMSE 与总耗时分布。标准差采用样本标准差，P95 表示第 95 百分位。

| Model | RMSE Mean | RMSE Std | RMSE Median | RMSE P95 | Max RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Square x2 | `1.336e-06` | `5.015e-07` | `1.240e-06` | `2.259e-06` | `2.797e-06` |
| Cheb+Square x2 | `9.740e-07` | `4.126e-07` | `8.795e-07` | `1.763e-06` | `2.111e-06` |

| Model | Time Mean | Time Std | Time Median | Time P95 | Total Runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| Square x2 | `188.700s` | `17.798s` | `180.120s` | `227.359s` | `18870.024s` |
| Cheb+Square x2 | `185.891s` | `1.218s` | `185.787s` | `188.554s` | `18589.128s` |

## 每类结果

| Class | Square x2 Accuracy | Square x2 Avg RMSE | Cheb+Square x2 Accuracy | Cheb+Square x2 Avg RMSE |
| --- | ---: | ---: | ---: | ---: |
| airplane | 1.00 | `1.314e-06` | 1.00 | `1.285e-06` |
| automobile | 0.80 | `1.400e-06` | 0.80 | `1.138e-06` |
| bird | 0.30 | `1.150e-06` | 0.40 | `9.478e-07` |
| cat | 0.60 | `1.254e-06` | 0.80 | `8.949e-07` |
| deer | 0.40 | `1.304e-06` | 0.50 | `8.740e-07` |
| dog | 0.80 | `1.288e-06` | 0.70 | `8.328e-07` |
| frog | 0.60 | `1.271e-06` | 0.70 | `1.054e-06` |
| horse | 0.40 | `1.352e-06` | 0.60 | `9.199e-07` |
| ship | 0.90 | `1.433e-06` | 0.90 | `8.378e-07` |
| truck | 0.80 | `1.596e-06` | 0.70 | `9.553e-07` |

每类统计表明，密文与明文参考预测的一致性在所有类别上均为 `100%`；分类准确率差异主要来自模型本身在不同类别上的识别能力，而不是密文计算误差。

## 分阶段耗时与瓶颈

| Model | Encrypt | Conv1 | Conv2 | FC1 | FC2 | Decrypt | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Square x2 | `0.091s` | `53.127s` | `111.200s` | `15.431s` | `8.809s` | `0.041s` | `188.700s` |
| Cheb+Square x2 | `0.092s` | `58.327s` | `104.728s` | `14.449s` | `8.256s` | `0.040s` | `185.891s` |

主要瓶颈为 `Conv2`：

- `Square x2` 中 Conv2 平均占总耗时约 `58.9%`。
- `Cheb+Square x2` 中 Conv2 平均占总耗时约 `56.3%`。
- packed FC1 优化后，FC1 平均耗时约 `14-15s/sample`，已经不再是最大瓶颈。

因此，后续性能优化应优先关注 Conv2 的 packing、rotation reuse 和样本级调度。

## 多 seed 明文子集检查

为排除严格分层子集偶然性，对 `seed = 1, 42, 123` 的 100 样本严格分层子集进行了明文模型准确率检查。

| Seed | Square x2 Accuracy | Cheb+Square x2 Accuracy |
| ---: | ---: | ---: |
| 1 | 0.6900 | 0.8200 |
| 42 | 0.6600 | 0.7100 |
| 123 | 0.6200 | 0.6300 |

该结果说明不同随机分层子集上的明文分类准确率存在波动。OpenFHE 主实验的核心指标应解释为密文计算一致性，而不是完整数据集分类泛化能力。

## 图表与辅助文件

严格分层 100 样本实验已生成以下论文辅助材料：

- `openfhe_stratified_100_seed42_analysis/openfhe_stratified_100_seed42_enhanced_summary.md`
- `openfhe_stratified_100_seed42_analysis/openfhe_stratified_100_seed42_per_class_metrics.csv`
- `openfhe_stratified_100_seed42_analysis/openfhe_stratified_100_seed42_rmse_histogram.png`
- `openfhe_stratified_100_seed42_analysis/openfhe_stratified_100_seed42_rmse_by_sample.png`
- `openfhe_stratified_100_seed42_analysis/openfhe_stratified_100_seed42_runtime_breakdown.png`
- `openfhe_stratified_100_seed42_analysis/openfhe_stratified_100_seed42_square_x2_logits_scatter.png`
- `openfhe_stratified_100_seed42_analysis/openfhe_stratified_100_seed42_cheb_square_x2_logits_scatter.png`

建议论文正文使用：

1. 主结果表：严格分层 100 样本总体结果。
2. RMSE 分布图：展示数值误差稳定性。
3. logits scatter 图：展示密文 logits 与明文参考 logits 的线性一致性。
4. runtime breakdown 图：展示 Conv2 是主要性能瓶颈。
5. 每类结果表：证明样本严格均衡，且各类别均完成一致性验证。

## 可写入论文的结论

本实验在固定严格分层的 CIFAR-10 test 100 样本子集上验证了 OpenFHE CKKS 端到端全密文 CNN 推理。两个双卷积模型均实现了 `100%` 的密文-明文预测一致性，平均 logits RMSE 保持在 `1e-6` 量级，说明 CKKS 近似误差没有破坏最终预测结果。Cheb+Square x2 在该子集上的分类准确率为 `71%`，略高于 Square x2 的 `66%`。性能分析显示，Conv2 是主要耗时瓶颈，平均占总推理时间的一半以上；packed FC1 优化已显著降低全连接层耗时。

因此，当前结果可以支撑论文中关于 OpenFHE 端到端全密文 CNN 可行性、数值一致性和性能瓶颈的实验结论。

## 表述边界

论文中应避免将该实验描述为完整 CIFAR-10 test set 的大规模评测。更准确的表述是：

> We evaluate the full OpenFHE end-to-end encrypted inference pipeline on a fixed stratified 100-sample CIFAR-10 test subset with 10 samples per class. The goal is to verify encrypted/plain numerical consistency and characterize runtime bottlenecks.
