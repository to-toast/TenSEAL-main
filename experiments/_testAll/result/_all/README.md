# HE-friendly CNN实验数据归档

本目录包含HE-friendly CNN模型训练与CKKS同态加密验证的完整实验数据。

## 📁 目录结构

```
_all/
├── README.md                    # 本文件
├── experiment_report.md         # 完整实验报告
├── 1_training/                  # 训练阶段数据
│   ├── hefriendly_cheb_square.pt    # 训练好的模型权重
│   └── route_b_history.json         # 完整训练历史记录
├── 2_ckks_evaluation/           # CKKS验证阶段数据
│   ├── route_b_ckks_results.json    # CKKS验证汇总结果
│   └── route_b_ckks_details.json    # 每个样本的详细评估数据
├── scripts/                     # 实验脚本
│   └── five_layer_cheb_square.py    # 主实验脚本
├── configs/                     # 配置文件（预留）
├── data/                        # 数据目录（预留）
└── 3_analysis/                  # 分析目录（预留）
```

## 📊 实验结果摘要

### 训练性能
- **最佳测试准确率**: 98.20%
- **最终测试准确率**: 98.13%
- **训练轮数**: 15 epochs
- **训练设备**: CUDA (GPU)

### CKKS加密验证
- **加密准确率**: 99.00% (99/100)
- **预测匹配率**: 100.00%
- **平均处理时间**: 0.401秒/样本
- **平均RMSE**: 0.0213

## 📄 详细文档

### [完整实验报告](experiment_report.md)
包含：
- 实验概述与方法
- 详细结果与分析
- 结论与改进方向
- 复现指南

### 数据文件说明

#### 训练数据 (`1_training/`)
- `hefriendly_cheb_square.pt`: PyTorch模型权重文件
- `route_b_history.json`: JSON格式的训练历史，包含每轮的准确率、损失、时间等指标

#### CKKS验证数据 (`2_ckks_evaluation/`)
- `route_b_ckks_results.json`: 加密验证的汇总结果和统计指标
- `route_b_ckks_details.json`: 每个测试样本的详细评估数据

#### 实验脚本 (`scripts/`)
- `five_layer_cheb_square.py`: 主实验脚本，支持训练和CKKS验证两种模式

## 📈 实验结果图表

基于CKKS验证结果生成了7个分析图表：

| 图表 | 文件名 | 说明 |
|------|--------|------|
| 图1 | [accuracy_vs_samples.png](figures/accuracy_vs_samples.png) | 加密准确率随样本数量变化 |
| 图2 | [difficulty_groups_accuracy.png](figures/difficulty_groups_accuracy.png) | 不同难度组的加密准确率 |
| 图3 | [error_metrics.png](figures/error_metrics.png) | 加密推理误差指标 |
| 图4 | [time_breakdown.png](figures/time_breakdown.png) | 加密推理时间性能分析 |
| 图5 | [confidence_gap.png](figures/confidence_gap.png) | 置信度变化与Gap Ratio |
| 图6 | [sample_error_distribution.png](figures/sample_error_distribution.png) | 样本误差分布 |
| 图7 | [prediction_match_rate.png](figures/prediction_match_rate.png) | 加密与明文预测匹配率 |

**图表特点**：
- 所有图表使用中文标签
- 每个图表独立保存，不合并
- 高分辨率(300 DPI) PNG格式
- 可在 [charts_preview.html](charts_preview.html) 中预览所有图表

**生成脚本**: [generate_charts.py](generate_charts.py)

## 🔍 快速查看结果

### 训练历史
```bash
# 查看训练摘要
cat 1_training/route_b_history.json | jq '.summary'
```

### CKKS验证结果
```bash
# 查看核心指标
cat 2_ckks_evaluation/route_b_ckks_results.json | jq '.encrypted_subset_results.overall'
```

## 🚀 快速复现

### 1. 安装依赖
```bash
pip install torch torchvision tenseal numpy
```

### 2. 运行训练
```bash
python scripts/five_layer_cheb_square.py train_plain \
  --output_dir ./1_training \
  --device cuda
```

### 3. 运行CKKS验证
```bash
python scripts/five_layer_cheb_square.py eval_ckks \
  --checkpoint_path ./1_training/hefriendly_cheb_square.pt \
  --output_dir ./2_ckks_evaluation \
  --poly_modulus_degree 16384
```

## 📈 关键发现

1. **架构有效性**: HE-friendly CNN在保持加密兼容性的同时达到98.2%准确率
2. **加密可行性**: CKKS实现100%预测一致性，误差可忽略(RMSE=0.021)
3. **参数敏感性**: 需要poly_modulus_degree=16384才能容纳输入向量
4. **性能平衡**: 0.4秒/样本的加密推理时间，适合隐私保护应用

## 📅 实验信息

- **实验日期**: 2026-03-16
- **实验环境**: Python 3.12, PyTorch 2.0+, TenSEAL 0.3.16
- **数据集**: MNIST手写数字识别
- **实验类型**: 模型训练 + 同态加密验证