# CIFAR-10 End-to-End CKKS Inference

This directory contains the end-to-end encrypted CKKS prototype for the three CIFAR-10 polynomial CNNs.

Unlike `experiment 2/encrypted_inference/script/eval.py`, this script decrypts only the final logits. Intermediate activations, Conv2, FC1, and FC2 remain encrypted.

Run:

```bash
python eval_e2e.py
```

The default config runs a 10-sample all-model feasibility pass with `poly_modulus_degree=16384`.

For the `Square x1` 8192 baseline:

```bash
python eval_e2e.py --config config_square_x1_8192.json
```

For a quick smoke test:

```bash
python eval_e2e.py --num_test_samples 3 --models exp01_cifar10_square_x1
```

After running experiments, regenerate the report and figures:

```bash
python summarize_e2e.py
```

Reliability attempts for the two-convolution models are documented in:

```text
../result/double_conv_reliability_attempts.md
```
