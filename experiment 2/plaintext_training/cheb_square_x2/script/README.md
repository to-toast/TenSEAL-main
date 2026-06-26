# exp03_cifar10_cheb_square_x2

本实验对应双卷积 `Cheb + Square` �?CIFAR-10 对比实验�?

目标�?

1. 使用双卷�?`Cheb + Square` 结构作为分层激活方案实验�?
2. �?`exp01_cifar10_square_x1`、`exp02_cifar10_square_x2` 做性能对比�?
3. 作为后续密文推理与扩展数据集迁移的候选主推结构�?

脚本说明�?

- `train.py`：训练并保存 `history.json`、`best.pt`、`final.pt`
- `eval.py`：读�?`best.pt` 并输�?`metrics.json`
- `plot.py`：根据训练历史与评估结果绘制图表并生�?`report.md`
- `model.py`：模型结构与数据路径工具
- `config.json`：当前实验默认配�?
- `实验配置手册.md`：第三组实验的网络结构、参数设置与结果口径说明

默认输出目录�?

- `experiment/plaintext_training/cheb_square_x2/result/`

推荐执行顺序�?

```bash
python train.py
python eval.py
python plot.py
```

