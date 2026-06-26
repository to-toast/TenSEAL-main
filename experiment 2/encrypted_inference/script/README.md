# CIFAR-10 CKKS 密文推理

本目录存放 CIFAR-10 明文模型对应的 CKKS 密文推理脚本。

## 文件

- `config.json`：推理配置。
- `eval.py`：执行 CKKS 密文推理并输出指标。
- `plot.py`：根据推理结果生成图表。
- `README.md`：当前说明。

## 路径

- 明文模型：`experiment/plaintext_training/<structure>/result/best.pt`
- 数据集：`experiment/dataset/cifar10`
- 输出结果：`experiment/encrypted_inference/result`
