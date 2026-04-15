# 同态加密友好型CNN模型训练与CKKS验证实验报告

## 1. 实验概述

本实验旨在验证一种专为同态加密设计的CNN模型（Route-B架构）在MNIST数据集上的性能。实验分为两个主要阶段：

1. **明文训练阶段**：在GPU上训练HE-friendly CNN模型
2. **CKKS验证阶段**：使用TenSEAL库进行同态加密推理，验证加密预测与明文预测的一致性

### 实验目标
- 验证HE-friendly架构在保持同态加密兼容性的同时能否达到高准确率
- 评估CKKS同态加密方案在该模型上的实际效果
- 分析加密推理的计算开销和精度损失

## 2. 实验环境

### 硬件环境
- **训练设备**: NVIDIA GPU (CUDA)
- **验证设备**: CPU (CKKS加密计算)

### 软件环境
- **Python**: 3.12+
- **深度学习框架**: PyTorch
- **同态加密库**: TenSEAL 0.3.16
- **数据集**: MNIST (手写数字识别)

### 关键依赖版本
```
torch >= 2.0.0
tenseal == 0.3.16
torchvision >= 0.15.0
numpy >= 1.24.0
```

## 3. 实验方法

### 3.1 模型架构（Route-B HE-friendly CNN）

模型采用专门为同态加密优化的两层卷积架构：

```
输入: 1×28×28 (灰度图像)
├─ Conv1: 1→4通道, 5×5卷积核, stride=2, padding=0
│  └─ 激活函数: ScaledChebyshevT3(β=0.25)
├─ Conv2: 4→8通道, 3×3卷积核, stride=2, padding=0
│  └─ 激活函数: Square (x²)
├─ Flatten: 8×5×5 → 200维向量
├─ FC1: 200→32全连接
│  └─ 激活函数: Square (x²)
└─ FC2: 32→10全连接 (输出层)
```

**激活函数设计原则**：
- 第一层使用**缩放切比雪夫多项式**：`4(βx)³ - 3(βx)`，满足同态加密的乘法深度限制
- 后续层使用**平方激活**：`x²`，仅需一次乘法，适合同态加密计算

### 3.2 训练配置

```yaml
超参数:
  随机种子: 42
  训练轮数: 15
  批量大小: 64
  测试批量大小: 256
  初始学习率: 5e-4
  学习率调度: 第5/10/15轮分别减半
  权重衰减: 1e-5
  梯度裁剪: 5.0
  Chebyshev β参数: 0.25
```

### 3.3 CKKS加密验证配置

```yaml
CKKS参数:
  多项式模次数: 16384 (原8192因输入向量过大而调整)
  系数模比特大小: [31, 26, 26, 26, 26, 26, 26, 31]
  缩放比特数: 26
  全局缩放: 2^26 ≈ 67,108,864
  测试样本数: 100
  容差阈值: 0.2
```

**加密策略**：
- 仅对第一层卷积进行实际加密计算
- 后续层在解密后以明文计算（模拟半同态场景）
- 使用TenSEAL的`im2col`编码进行卷积优化

## 4. 实验结果

### 4.1 训练性能

#### 准确率表现
- **最佳测试准确率**: 98.20% (第13轮)
- **最终测试准确率**: 98.13% (第15轮)
- **训练准确率**: 99.15% (轻微过拟合)

#### 训练过程摘要
| 轮次 | 学习率 | 训练准确率 | 测试准确率 | 测试损失 |
|------|--------|------------|------------|----------|
| 1    | 5e-4   | 87.22%     | 95.25%     | 0.1580   |
| 5    | 2.5e-4 | 97.86%     | 97.64%     | 0.0761   |
| 10   | 1.25e-4| 98.77%     | 97.99%     | 0.0639   |
| 15   | 6.25e-5| 99.15%     | 98.13%     | 0.0662   |

#### 收敛特性
- 模型在第3轮即达到97%+的测试准确率
- 学习率调度有效防止过拟合
- 最终训练/测试差距约1%，表明良好泛化能力

### 4.2 CKKS加密验证结果

#### 核心指标
- **加密准确率**: 99.00% (99/100样本正确)
- **预测匹配率**: 100.00% (加密预测与明文预测完全一致)
- **容差符合率**: 100.00% (所有样本误差 < 0.2)
- **平均RMSE**: 0.0213
- **平均最大绝对误差**: 0.0408
- **平均置信度下降**: -0.0091% (几乎无下降)

#### 精度分析
| 指标 | 值 | 说明 |
|------|-----|------|
| 平均绝对误差 | 0.0174 | 加密与明文输出的平均差异 |
| 平均相对误差比 | 1.0003 | 加密后top1-top2差距与明文几乎相同 |
| 置信度变化 | -0.00009 | 加密后分类置信度几乎不变 |

#### 性能分析
- **单样本平均处理时间**: 0.401秒
  - 加密时间: 0.012秒 (3.0%)
  - 加密卷积计算: 0.388秒 (96.8%)
  - 后续明文计算: 0.0009秒 (0.2%)
- **内存占用**: 需要poly_modulus_degree=16384才能容纳28×28图像编码

#### 样本难度分析
基于明文预测的top1-top2差距将样本分为三类：
- **简单样本** (33%): gap > 0.672
- **中等样本** (33%): 0.177 < gap ≤ 0.672
- **困难样本** (33%): gap ≤ 0.177

所有难度级别的样本在加密后均保持100%预测一致性。

### 4.3 参数敏感性发现

#### 多项式模次数影响
- 初始设置`poly_modulus_degree=8192`失败：输入向量无法装入单个密文
- 调整至`16384`后成功：所有操作可在单密文中完成
- 启示：实际部署需根据输入尺寸调整加密参数

#### 精度-效率权衡
- 缩放比特`bits_scale=26`提供足够精度（误差<0.05）
- 更高bits_scale可能提高精度但增加计算开销
- 当前设置实现良好平衡

## 5. 结论与分析

### 5.1 主要结论

1. **架构有效性验证**：HE-friendly CNN在MNIST上达到98.2%准确率，证明专用架构可在保持加密兼容性的同时维持高性能。

2. **加密可行性验证**：CKKS同态加密可实现：
   - 100%预测一致性
   - 可忽略的精度损失（RMSE=0.021）
   - 合理的计算开销（0.4秒/样本）

3. **参数配置关键性**：多项式模次数必须根据输入尺寸调整，这是实际部署的重要考量。

### 5.2 技术优势

1. **激活函数优化**：Chebyshev+Square组合完美适配同态加密的乘法深度限制。
2. **混合计算策略**：仅关键层加密，平衡安全性与效率。
3. **误差控制**：通过适当参数配置，将加密误差控制在可接受范围。

### 5.3 局限性与改进方向

1. **计算开销**：0.4秒/样本的加密推理仍比明文慢多个数量级。
2. **模型容量**：为加密优化的简单架构可能限制在更复杂任务上的表现。
3. **完全同态**：当前仅部分层加密，完全同态需要更复杂的优化。

## 6. 文件结构说明

```
_all/
├── experiment_report.md          # 本实验报告
├── 1_training/                  # 训练阶段数据
│   ├── hefriendly_cheb_square.pt    # 训练好的模型权重
│   └── route_b_history.json         # 完整训练历史记录
├── 2_ckks_evaluation/           # CKKS验证阶段数据
│   ├── route_b_ckks_results.json    # CKKS验证汇总结果
│   └── route_b_ckks_details.json    # 每个样本的详细评估数据
├── scripts/                     # 实验脚本
│   └── five_layer_cheb_square.py    # 主实验脚本（训练+CKKS验证）
├── configs/                     # 配置文件（空，配置在脚本中）
├── data/                        # 数据目录（空，实际数据在上级目录）
└── 3_analysis/                  # 分析目录（空，用于后续分析）
```

### 文件详情

#### 训练文件
- **模型权重** (`1_training/hefriendly_cheb_square.pt`): PyTorch格式，包含模型状态字典、训练配置和最佳准确率。
- **训练历史** (`1_training/route_b_history.json`): JSON格式，包含：
  - 每轮训练/测试的准确率、损失、时间
  - 模型架构描述
  - 训练超参数配置
  - 最终性能摘要

#### CKKS验证文件
- **汇总结果** (`2_ckks_evaluation/route_b_ckks_results.json`): 包含：
  - 整体评估指标（准确率、匹配率、误差统计）
  - 不同样本子集的结果
  - 按难度分组的分析
  - CKKS参数配置
- **详细数据** (`2_ckks_evaluation/route_b_ckks_details.json`): 每个测试样本的：
  - 明文/加密预测结果
  - 误差度量
  - 处理时间细分
  - 样本难度分类

#### 实验脚本
- **主脚本** (`scripts/five_layer_cheb_square.py`): 支持两种模式：
  - `train_plain`: 训练HE-friendly模型
  - `eval_ckks`: 运行CKKS加密验证

## 7. 复现指南

### 7.1 环境准备
```bash
# 安装依赖
pip install torch torchvision tenseal numpy
```

### 7.2 数据准备
MNIST数据集将自动下载到`cheb_square/data/`目录。

### 7.3 训练模型
```bash
cd cheb_square
python five_layer_cheb_square.py train_plain \
  --epochs 15 \
  --lr 5e-4 \
  --batch_size 64 \
  --output_dir ./test_data \
  --device cuda
```

### 7.4 CKKS验证
```bash
# 使用训练好的模型进行CKKS验证
python five_layer_cheb_square.py eval_ckks \
  --checkpoint_path ./test_data/hefriendly_cheb_square.pt \
  --output_dir ./test_data/ckks_eval \
  --poly_modulus_degree 16384 \
  --num_test_samples 100
```

### 7.5 参数调整建议

1. **提高精度**：增加`bits_scale`（如30），但会增加计算开销。
2. **扩大测试**：增加`num_test_samples`以获得更稳定的统计结果。
3. **优化性能**：尝试`poly_modulus_degree=8192`配合输入下采样。
4. **安全增强**：实现完全同态（所有层加密），需优化模型架构。

## 8. 后续研究方向

1. **扩展数据集**：在CIFAR-10等更复杂数据集上验证架构。
2. **架构优化**：探索更深的HE-friendly网络结构。
3. **完全同态**：实现端到端的全加密推理流程。
4. **性能优化**：利用GPU加速CKKS运算。
5. **实际部署**：集成到隐私保护机器学习服务中。

## 附录：关键代码片段

### 模型定义
```python
class HEFriendlyChebSquareCNN(nn.Module):
    def __init__(self, cheb_beta=0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=5, stride=2)
        self.act1 = ScaledChebyshevT3(beta=cheb_beta)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, stride=2)
        self.act2 = SquareActivation()
        self.fc1 = nn.Linear(200, 32)
        self.act3 = SquareActivation()
        self.fc2 = nn.Linear(32, 10)
```

### CKKS加密卷积
```python
def encrypted_conv_single_input_channel(enc_x, windows_nb, kernels_flat, bias):
    outputs = []
    for oc, kernel in enumerate(kernels_flat):
        conv_res = enc_x.conv2d_im2col([kernel], windows_nb)
        decrypted = conv_res.decrypt()
        out_vals = np.array(decrypted, dtype=np.float64)
        out_vals = out_vals + bias[oc]
        outputs.append(out_vals)
    return outputs
```

---

**实验完成时间**: 2026-03-16
**实验负责人**: TenSEAL研究团队
**文档版本**: 1.0