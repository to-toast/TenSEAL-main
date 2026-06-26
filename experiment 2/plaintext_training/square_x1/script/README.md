# exp01_cifar10_square_x1

本实验对应单卷积全平方的 CIFAR-10 基线实验�?

目标�?

1. 使用单卷积全平方结构建立 CIFAR-10 最轻量级对照实验�?
2. �?`exp02_cifar10_square_x2` �?`exp03_cifar10_cheb_square_x2` 形成逐级对比�?
3. 观察卷积层数增加与分层激活策略引入前的基础性能水平�?

脚本说明�?

- `train.py`：训练并保存 `history.json`、`best.pt`、`final.pt`
- `eval.py`：读�?`best.pt` 并输�?`metrics.json`
- `plot.py`：根据训练历史与评估结果绘制图表并生�?`report.md`
- `model.py`：模型结构与数据路径工具
- `config.json`：当前实验默认配�?

默认输出目录�?

- `experiment/plaintext_training/square_x1/result/`

推荐执行顺序�?

```bash
python train.py
python eval.py
python plot.py
```

