# Manuscript Experiment Data Organization - 2026-06-26

This file organizes the experimental numbers currently used by `main_cybersecurity.pdf` and maps them back to project artifacts. The active manuscript result path is `experiment 2/openfhe_end_to_end/`; TenSEAL front-end and older end-to-end outputs are treated as historical reference only.

## Scope And Sources

| Item | Value / source |
| --- | --- |
| Manuscript PDF | F:/Thesis/elsarticle/cybersecurity/submission_cybersecurity_20260626/01_manuscript_source/main_cybersecurity.pdf |
| Project root | F:/crypto/End-to-End Encrypted CNN Inference Based on Hierarchical |
| Dataset | CIFAR-10 test split |
| Main OpenFHE subset | Strictly stratified 100 samples, 10 samples per class, seed=42 |
| Main OpenFHE source CSV | experiment 2/openfhe_end_to_end/result/batch_runs/openfhe_stratified_100_seed42.csv |
| Main logits source | experiment 2/openfhe_end_to_end/result/batch_outputs/openfhe_stratified_100_seed42_{model}.txt |
| Plaintext training source | experiment 2/plaintext_training/*/result/history.json and report.md |
| Beta sweep source | experiment 2/plaintext_training/cheb_square_x2/result/beta/beta_summary.csv |
| Environment source | experiment 2/openfhe_end_to_end/result/environment_probe.json |

## Manuscript Table Map

| Manuscript item | Meaning | Project source | Status |
| --- | --- | --- | --- |
| Table 2 | Plaintext model performance on CIFAR-10 | plaintext_training/*/result/history.json; report.md | Use report/history final-test values. Do not replace with metrics.json independent-eval fields. |
| Fig. 3 | Beta selection study for Cheb+Square x2 | experiment 2/plaintext_training/cheb_square_x2/result/beta/beta_summary.csv | Best accuracy beta=0.70; lowest loss beta=0.60; fastest beta=0.60. |
| Table 3 | Single-sample OpenFHE feasibility | experiment 2/openfhe_end_to_end/result/openfhe_e2e_summary.json | Matches manuscript. |
| Table 4 | 100-sample OpenFHE main result | experiment 2/openfhe_end_to_end/result/batch_runs/openfhe_stratified_100_seed42.csv | Matches manuscript; Max Abs Logit Error recomputed from batch_outputs. |
| Table 5 | RMSE distribution | experiment 2/openfhe_end_to_end/result/batch_runs/openfhe_stratified_100_seed42.csv | Matches manuscript. |
| Table 6 | Stage-wise runtime | experiment 2/openfhe_end_to_end/result/batch_runs/openfhe_stratified_100_seed42.csv | Matches manuscript. |
| Table 7 | Runtime distribution | experiment 2/openfhe_end_to_end/result/batch_runs/openfhe_stratified_100_seed42.csv | Matches manuscript. |

## Experimental Setup For The Manuscript

| Item | Value |
| --- | --- |
| HE library | OpenFHE C++ |
| Scheme | CKKS |
| Runtime OS | Microsoft Windows 11 Pro 10.0.22631 (64-bit) |
| CPU | 12th Gen Intel(R) Core(TM) i5-12600KF; 10 cores / 16 logical processors |
| Memory | 63.84 GB visible memory |
| GPU | NVIDIA GeForce RTX 4060 is present but not used by the OpenFHE C++ CPU path |
| OpenFHE install | F:/crypto/TenSEAL-main/openfhe-development/install-mingw64 |
| Actual OpenFHE ring dimension | 32768 from runtime outputs and C++ SetRingDim(1 << 15) |
| Actual batch size | 16384 from generated C++ case headers and runtime outputs |
| Rotation keys in 100-sample runs | 138 |
| Square x2 C++ depth/scaling | MultiplicativeDepth=12, FLEXIBLEAUTO, ScalingModSize=45, FirstModSize=60 |
| Cheb+Square x2 C++ depth/scaling | MultiplicativeDepth=14, FLEXIBLEAUTO, ScalingModSize=40, FirstModSize=60 |

Note: `experiment 2/openfhe_end_to_end/script/config_stratified_100_seed42.json` still contains export-era values `ring_dim=16384` and `batch_size=4096`. The manuscript tables should use the actual C++ runtime values above because they are what produced the OpenFHE outputs.

## Plaintext Training Results

| Model | Activation | Parameters | Best epoch | Best acc. | Final acc. | Final loss | Final per-sample time (ms) | Training time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square x1 | Square | 49,818 | 57 | 0.6000 | 0.5993 | 1.1683 | 0.0300 | 183.60 |
| Square x2 | Square/Square | 54,498 | 55 | 0.6518 | 0.6516 | 1.0308 | 0.0301 | 185.73 |
| Cheb+Square x2 | Chebyshev T3(beta=0.6)/Square | 54,498 | 57 | 0.6956 | 0.6945 | 0.9811 | 0.0218 | 154.35 |

For Table 2, these values align with `report.md` final-test accuracy/loss. The PDF per-sample times are rounded display values; the exact `history.json` summary gives 0.0300 ms, 0.0301 ms, and 0.0218 ms for Square x1, Square x2, and Cheb+Square x2 respectively.

## Beta Selection Study

| beta | best epoch | best acc. | final acc. | final loss | training time (s) | steady epoch (s) | steady inference (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.10 | 56 | 0.6662 | 0.6660 | 0.9859 | 619.99 | 9.9756 | 0.1000 |
| 0.15 | 52 | 0.6769 | 0.6763 | 0.9493 | 452.31 | 7.1979 | 0.0761 |
| 0.20 | 51 | 0.6788 | 0.6777 | 0.9356 | 453.78 | 7.2350 | 0.0762 |
| 0.25 | 60 | 0.6789 | 0.6789 | 0.9413 | 452.46 | 7.2095 | 0.0760 |
| 0.30 | 54 | 0.6856 | 0.6845 | 0.9259 | 452.56 | 7.2144 | 0.0759 |
| 0.35 | 56 | 0.6891 | 0.6883 | 0.9158 | 457.93 | 7.3044 | 0.0767 |
| 0.40 | 59 | 0.6791 | 0.6787 | 0.9354 | 185.03 | 2.7322 | 0.0293 |
| 0.45 | 54 | 0.6853 | 0.6839 | 0.9213 | 184.35 | 2.7171 | 0.0294 |
| 0.50 | 51 | 0.6953 | 0.6937 | 0.8929 | 184.93 | 2.7301 | 0.0292 |
| 0.52 | 54 | 0.6899 | 0.6894 | 0.9178 | 172.21 | 2.5452 | 0.0274 |
| 0.55 | 54 | 0.6876 | 0.6853 | 0.9000 | 173.62 | 2.5686 | 0.0277 |
| 0.60 | 52 | 0.6959 | 0.6953 | 0.8898 | 171.56 | 2.5351 | 0.0274 |
| 0.65 | 57 | 0.6977 | 0.6970 | 0.8937 | 197.64 | 2.9144 | 0.0316 |
| 0.70 | 52 | 0.6989 | 0.6965 | 0.8944 | 196.61 | 2.8992 | 0.0315 |
| 0.75 | 60 | 0.1000 | 0.1000 | nan | 194.75 | 2.8717 | 0.0313 |

Selected manuscript setting: beta=0.60. The sweep's highest best accuracy is beta=0.70 with 0.6989; beta=0.60 is the lowest-loss setting (0.8898) and tied with beta=0.52 as the fastest steady inference setting at about 0.0274 ms.

## OpenFHE Single-Sample Feasibility

| Model | Dataset index | Label | Plain pred. | Enc. pred. | Pred. match | RMSE | Total time (s) | Ring dim | Batch size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square x1 | 5422 | 1 | 1 | 1 | 1 | 3.736e-07 | 15.964 | 32768 | 16384 |
| Square x2 | 5422 | 1 | 1 | 1 | 1 | 1.489e-06 | 134.891 | 32768 | 16384 |
| Cheb+Square x2 | 5422 | 1 | 1 | 1 | 1 | 5.043e-07 | 132.848 | 32768 | 16384 |

## OpenFHE 100-Sample Main Results

| Model | Samples | Class balance | Enc-Plain Match | Label accuracy | Failed | Avg RMSE | Max RMSE | Max Abs Logit Error | Avg time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square x2 | 100 | 10/class | 1.0000 | 0.6600 | 0 | 1.336e-06 | 2.797e-06 | 5.243e-06 | 188.700 |
| Cheb+Square x2 | 100 | 10/class | 1.0000 | 0.7100 | 0 | 9.740e-07 | 2.111e-06 | 5.182e-06 | 185.891 |

Interpretation: both dual-convolution OpenFHE models preserve 100% encrypted/plaintext prediction agreement on the fixed 100-sample subset. Cheb+Square x2 improves subset label accuracy from 66.00% to 71.00% and lowers average RMSE from 1.336e-06 to 9.740e-07.

## RMSE Distribution

| Model | Mean | Std. | Median | P95 | Max |
| --- | --- | --- | --- | --- | --- |
| Square x2 | 1.336e-06 | 5.015e-07 | 1.240e-06 | 2.259e-06 | 2.797e-06 |
| Cheb+Square x2 | 9.740e-07 | 4.126e-07 | 8.795e-07 | 1.763e-06 | 2.111e-06 |

## Runtime Distribution

| Model | Mean (s) | Std. (s) | Median (s) | P95 (s) | Max (s) | Total (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Square x2 | 188.700 | 17.798 | 180.120 | 227.359 | 268.285 | 18870.024 |
| Cheb+Square x2 | 185.891 | 1.218 | 185.787 | 188.554 | 189.452 | 18589.128 |

## Stage-Wise Runtime Breakdown

| Model | Encrypt | Conv1 | Conv2 | FC1 | FC2 | Decrypt | Total | Conv2 share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Square x2 | 0.091 | 53.127 | 111.200 | 15.431 | 8.809 | 0.041 | 188.700 | 58.9% |
| Cheb+Square x2 | 0.092 | 58.327 | 104.728 | 14.449 | 8.256 | 0.040 | 185.891 | 56.3% |

Primary bottleneck: Conv2 accounts for 58.9% of Square x2 runtime and 56.3% of Cheb+Square x2 runtime. Packed FC1 is no longer the dominant stage.

## Per-Class 100-Sample Results

| Class | Square x2 acc. | Square x2 avg RMSE | Cheb+Square x2 acc. | Cheb+Square x2 avg RMSE |
| --- | --- | --- | --- | --- |
| airplane | 1.00 | 1.314e-06 | 1.00 | 1.285e-06 |
| automobile | 0.80 | 1.400e-06 | 0.80 | 1.138e-06 |
| bird | 0.30 | 1.150e-06 | 0.40 | 9.478e-07 |
| cat | 0.60 | 1.254e-06 | 0.80 | 8.949e-07 |
| deer | 0.40 | 1.304e-06 | 0.50 | 8.740e-07 |
| dog | 0.80 | 1.288e-06 | 0.70 | 8.328e-07 |
| frog | 0.60 | 1.271e-06 | 0.70 | 1.054e-06 |
| horse | 0.40 | 1.352e-06 | 0.60 | 9.199e-07 |
| ship | 0.90 | 1.433e-06 | 0.90 | 8.378e-07 |
| truck | 0.80 | 1.596e-06 | 0.70 | 9.553e-07 |

All classes have 10 samples per model and 100% encrypted/plaintext prediction match. Label-accuracy variation is therefore model behavior on the subset, not encrypted-computation disagreement.

## Plaintext Multi-Seed Subset Check

| Seed | Square x2 accuracy | Cheb+Square x2 accuracy |
| --- | --- | --- |
| 1 | 0.6900 | 0.8200 |
| 42 | 0.6600 | 0.7100 |
| 123 | 0.6200 | 0.6300 |

This check supports the manuscript boundary statement: the OpenFHE main result is a numerical-consistency and feasibility evaluation on a fixed subset, not a full CIFAR-10 generalization benchmark.

## Consistency Notes And Recommended Manuscript Usage

- Use `history.json` / `report.md` for Table 2 final plaintext accuracy and loss. `metrics.json` includes independent evaluation values and can disagree with the final-training table, especially for Cheb+Square x2 loss.
- Use OpenFHE runtime outputs for CKKS parameter reporting: ring dimension 32768 and batch size 16384. Some export configs still record older 16384/4096 settings.
- Use `openfhe_stratified_100_seed42.csv` plus the corresponding `batch_outputs/*.txt` files as the source of Tables 4-7 and logit error statistics.
- Do not mix `experiment 2/encrypted_inference/result/summary.csv` with the manuscript OpenFHE tables; that file is a historical/front-end CKKS track and has much shorter runtimes because it is not the same full OpenFHE end-to-end workload.
- Keep the manuscript wording as a fixed strictly stratified 100-sample CIFAR-10 test subset with 10 samples per class. Avoid describing Table 4 as a full 10,000-sample CIFAR-10 test-set evaluation.
