# exp02_cifar10_square_x2

本实验对应双卷积全平方的 CIFAR-10 第二组对比实验�?

目标�?

1. �?`exp01_cifar10_square_x1` 的基础上增加第二个卷积层，观察深度提升带来的性能变化�?
2. 保持全平方激活布局，为�?`exp03_cifar10_cheb_square_x2` 的分层激活方案对比做准备�?
3. 输出与其它实验一致的训练、评估和图表结果�?

脚本说明�?

- `train.py`：训练并保存 `history.json`、`best.pt`、`final.pt`
- `eval.py`：读�?`best.pt` 并输�?`metrics.json`
- `plot.py`：根据训练历史与评估结果绘制图表并生�?`report.md`
- `model.py`：模型结构与数据路径工具
- `config.json`：当前实验默认配�?

默认输出目录�?

- `experiment/plaintext_training/square_x2/result/`

推荐执行顺序�?

```bash
python train.py
python eval.py
python plot.py
```

