# Experiment Route Index

This directory is the active CIFAR-10 encrypted-inference experiment package for
the manuscript. It keeps the full experiment route in one place:

```text
plaintext training
-> Python export of weights, samples, and plaintext references
-> generated OpenFHE C++ cases
-> OpenFHE CKKS end-to-end encrypted inference
-> result summaries, plots, and manuscript tables
```

The historical TenSEAL-oriented `experiment/` directory remains useful as
background, but the complete route to publish and reproduce the current
manuscript results is under `experiment 2/`.

## Route 1: Plaintext Training

Purpose: train homomorphism-friendly CNN variants and produce checkpoints,
metrics, histories, and model configs.

Canonical directories:

| Model | Directory | Main files |
| --- | --- | --- |
| Square x1 | `plaintext_training/square_x1/` | `script/*.py`, `script/config.json`, `result/best.pt`, `result/history.json`, `result/metrics.json`, `result/report.md` |
| Square x2 | `plaintext_training/square_x2/` | `script/*.py`, `script/config.json`, `result/best.pt`, `result/history.json`, `result/metrics.json`, `result/report.md` |
| Cheb+Square x2 | `plaintext_training/cheb_square_x2/` | `script/*.py`, `script/config.json`, `result/best.pt`, `result/history.json`, `result/metrics.json`, `result/report.md` |

The beta sensitivity study is preserved under
`plaintext_training/cheb_square_x2/result/beta/` and
`plaintext_training/cheb_square_x2/script/beta/`. The manuscript uses
`beta = 0.60` for the OpenFHE Cheb+Square x2 route.

## Route 2: Historical TenSEAL / CKKS Reference

Purpose: keep the previous CKKS front-end and TenSEAL-style reference results
available for comparison. These files are not the main end-to-end OpenFHE
evidence, but they document the transition path.

Canonical directories:

| Stage | Directory |
| --- | --- |
| CKKS front-end reference | `encrypted_inference/` |
| TenSEAL-style end-to-end prototype | `end_to_end_encrypted_inference/` |

These routes should not be mixed with the manuscript OpenFHE main tables,
because their encrypted scope and runtime profile differ from the current full
OpenFHE C++ pipeline.

## Route 3: Active OpenFHE End-to-End Pipeline

Purpose: export trained PyTorch models and fixed CIFAR-10 samples, generate C++
inputs, execute full encrypted inference with OpenFHE CKKS, and summarize
numerical consistency and runtime.

Canonical files:

| Stage | Files |
| --- | --- |
| Export and orchestration | `openfhe_end_to_end/script/export_openfhe_case.py`, `run_openfhe_batch_pipeline.py`, `run_100_then_1000.ps1`, `config_stratified_100_seed42.json` |
| C++ generation | `openfhe_end_to_end/script/generate_square_x1_cpp_case.py`, `generate_square_x2_cpp_case.py`, `generate_cheb_square_x2_cpp_case.py` |
| OpenFHE C++ execution | `openfhe_end_to_end/cpp/CMakeLists.txt`, `openfhe_square_x1_e2e.cpp`, `openfhe_square_x2_e2e.cpp`, `openfhe_cheb_square_x2_e2e.cpp`, `openfhe_ckks_bootstrap_micro.cpp` |
| Generated C++ inputs | `openfhe_end_to_end/cpp/generated_*.h`, `openfhe_end_to_end/cpp/generated_*_samples.txt` |
| Exported OpenFHE cases | `openfhe_end_to_end/result/exp*_openfhe_case.json`, `openfhe_export_manifest.json` |
| Single-sample feasibility | `openfhe_end_to_end/result/openfhe_*_e2e_summary.json`, `openfhe_e2e_summary.*` |
| Main 100-sample result | `openfhe_end_to_end/result/batch_runs/openfhe_stratified_100_seed42.*`, `openfhe_end_to_end/result/batch_outputs/openfhe_stratified_100_seed42_*.txt` |
| Analysis artifacts | `openfhe_end_to_end/result/batch_runs/openfhe_stratified_100_seed42_analysis/` |
| Manuscript data map | `openfhe_end_to_end/result/manuscript_experiment_data_20260626.md`, `manuscript_experiment_data_20260626.csv` |

## Main Manuscript Result

The main reported OpenFHE experiment is the fixed strictly stratified CIFAR-10
test subset:

| Item | Value |
| --- | --- |
| Samples | 100 |
| Sampling | 10 samples per CIFAR-10 class |
| Seed | 42 |
| Models | Square x2, Cheb+Square x2 |
| OpenFHE ring dimension | 32768 |
| CKKS batch size | 16384 |

Main summary:

| Model | Enc-Plain Match | Label Accuracy | Avg RMSE | Avg Time |
| --- | ---: | ---: | ---: | ---: |
| Square x2 | 1.0000 | 0.6600 | 1.336e-06 | 188.700s |
| Cheb+Square x2 | 1.0000 | 0.7100 | 9.740e-07 | 185.891s |

Use `openfhe_end_to_end/result/manuscript_experiment_data_20260626.md` as the
source map when updating manuscript tables.

## Reproduction Entry Points

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File "experiment 2/openfhe_end_to_end/script/build_openfhe_msys2_mingw64.ps1"
powershell -ExecutionPolicy Bypass -File "experiment 2/openfhe_end_to_end/script/run_100_then_1000.ps1"
```

The OpenFHE source and build directories are intentionally not part of this
experiment package. Rebuild OpenFHE locally under `openfhe-development/` and
`openfhe-build-mingw64-default/` when needed.
