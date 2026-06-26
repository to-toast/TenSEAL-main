# experiment 目录说明

本目录是当前 CIFAR-10 实验材料的唯一工作区，只保留与 CIFAR-10 明文训练和 CKKS 密文推理直接相关的内容。

```text
experiment/
├─ dataset/
│  └─ cifar10/
├─ plaintext_training/
│  ├─ square_x1/
│  ├─ square_x2/
│  └─ cheb_square_x2/
├─ encrypted_inference/
│  ├─ script/
│  └─ result/
├─ openfhe_end_to_end/
│  ├─ script/
│  ├─ cpp/
│  └─ result/
├─ EXPERIMENT_PROTOCOL_SUPPLEMENT.md
└─ 实验手册.md
```

## 目录规则

1. `dataset/` 只存放 CIFAR-10 数据集及其解压文件。
2. `plaintext_training/` 存放三组 CIFAR-10 明文训练实验，每组包含 `script/` 和 `result/`。
3. `encrypted_inference/` 存放 CIFAR-10 CKKS 密文推理脚本和结果。
4. `openfhe_end_to_end/` 存放 OpenFHE 替换 TenSEAL 的端到端全密文 CNN 路线：Python 导出样本和权重，C++ 执行 CKKS/bootstrapping。
5. 旧版汇总实验、CIFAR-100 扩展、MNIST/临时测试目录和散落绘图脚本已清理。
6. TenSEAL 端到端脚本仅作为历史对照；新的可靠性路线以 OpenFHE 为主。
