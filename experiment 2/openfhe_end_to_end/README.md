# OpenFHE End-to-End CNN Replacement

This directory is the OpenFHE replacement path for the previous TenSEAL
end-to-end encrypted inference experiment.

Current status:

- The local `F:/crypto/TenSEAL-main/openfhe` directory contains pruned OpenFHE
  C++ source code.
- Python currently sees that directory as a namespace package, but the
  OpenFHE Python bindings are not installed. `GenCryptoContext`,
  `CCParamsCKKSRNS`, and related APIs are unavailable from Python.
- The replacement is therefore split into:
  - Python export scripts for CIFAR-10 samples, model weights, and plaintext
    references.
  - OpenFHE C++ programs for CKKS operations, especially bootstrapping.

## Why This Replaces TenSEAL

TenSEAL failed on the reliable double-convolution end-to-end route because the
intermediate ciphertext after `Conv1 -> activation -> Conv2` had no
bootstrapping/refresh step. OpenFHE is being introduced specifically to support
this route:

```text
encrypted vector
-> linear/matmul
-> square
-> bootstrap
-> linear/matmul
-> decrypt
```

The first target is not the full CNN. The first target is a reliable OpenFHE
CKKS micro experiment with bootstrapping. After that passes, migrate:

1. `Square x1`
2. `Square x2` with bootstrapping after `Act1`
3. `Cheb+Square x2` after the square-only route is stable

## Files

- `script/check_openfhe.py`
  Checks whether OpenFHE Python bindings are actually usable and whether local
  C++ source is present.
- `script/export_openfhe_case.py`
  Exports model weights, CIFAR-10 inputs, plaintext logits, predictions, and
  reference intermediate tensors to JSON.
- `script/generate_square_x1_cpp_case.py`
  Converts the exported `Square x1` JSON case to a C++ header.
- `script/generate_square_x2_cpp_case.py`
  Converts `Square x2` weights to a C++ header and writes selected samples to a
  runtime text file, so changing 100/1000 samples does not force a huge C++
  sample header rebuild.
- `script/generate_cheb_square_x2_cpp_case.py`
  Same as above for `Cheb+Square x2`.
- `script/run_openfhe_batch_pipeline.py`
  Runs the fast project pipeline: 100 samples first, then 1000 samples if all
  rows pass.
- `script/run_100_then_1000.ps1`
  PowerShell wrapper for the current project target.
- `script/run_square_x1_e2e_msys2.ps1`
  Builds and runs the OpenFHE `Square x1` end-to-end encrypted CNN experiment.
- `script/summarize_square_x1_e2e.py`
  Produces JSON and Markdown reports from the `Square x1` run output.
- `script/config.json`
  Default export configuration.
- `cpp/openfhe_ckks_bootstrap_micro.cpp`
  C++ CKKS micro experiment:
  `linear -> square -> bootstrap -> linear -> decrypt`.
- `cpp/openfhe_square_x1_e2e.cpp`
  C++ OpenFHE replacement for the TenSEAL `Square x1` end-to-end path.
- `cpp/CMakeLists.txt`
  Standalone CMake project for compiling the OpenFHE C++ micro experiment
  against an installed OpenFHE package.

## Run From Windows Python

```powershell
cd "F:/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/script"
powershell -ExecutionPolicy Bypass -File setup_windows_python.ps1
```

The export step does not require TenSEAL or OpenFHE Python bindings.

## Build OpenFHE C++ Side

On this machine, use Windows MSYS2/MinGW64 instead of MSVC:

```powershell
cd "F:/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/script"
powershell -ExecutionPolicy Bypass -File build_openfhe_msys2_mingw64.ps1
```

This uses OpenFHE `v1.5.1` from the official `openfhe-development` repository,
or the existing local `openfhe-development` checkout if present. In this
workspace the detected checkout is `v1.5.0-dirty`. The script installs OpenFHE
to `F:/crypto/TenSEAL-main/openfhe-development/install-mingw64` and builds the
micro experiment in `cpp/build-mingw64-default`.

Run the micro experiment from MSYS2:

```bash
export PATH=/f/crypto/TenSEAL-main/openfhe-development/install-mingw64/lib:/mingw64/bin:/usr/bin:$PATH
cd "/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/build-mingw64-default"
./openfhe_ckks_bootstrap_micro.exe
```

Run the `Square x1` OpenFHE end-to-end CNN experiment from PowerShell:

```powershell
cd "F:/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/script"
powershell -ExecutionPolicy Bypass -File run_square_x1_e2e_msys2.ps1
python summarize_square_x1_e2e.py
```

Run the current fast batch route requested for project completion:

```powershell
cd "F:/crypto/TenSEAL-main"
powershell -ExecutionPolicy Bypass -File "experiment 2/openfhe_end_to_end/script/run_100_then_1000.ps1"
```

This does the following:

1. Exports a fixed CIFAR-10 subset for the selected models.
2. Generates one model-weight header plus one runtime sample data file.
3. Builds only the active C++ target.
4. Runs one OpenFHE process per model and reuses the same CKKS context, keys,
   rotation keys, and sum keys across all samples in that batch.
5. Writes summaries to `result/batch_runs/`.

For a shorter manual run:

```powershell
python "experiment 2/openfhe_end_to_end/script/run_openfhe_batch_pipeline.py" --models square_x2 --first-samples 1 --skip-next --timeout-per-sample 300 --stop-on-failure
```

Latest validated `Square x1` result:

- Prediction match: `1`
- RMSE: `3.735611919e-07`
- Total time: `15.964` seconds
- Report: `experiment 2/openfhe_end_to_end/result/openfhe_square_x1_e2e_report.md`

Latest validated double-convolution results:

| Model | Prediction match | RMSE | Total time |
| --- | ---: | ---: | ---: |
| `Square x2` | `1` | `1.488791429e-06` | `134.891s` |
| `Cheb+Square x2` | `1` | `5.043394418e-07` | `132.848s` |

Summary: `experiment 2/openfhe_end_to_end/result/openfhe_e2e_summary.md`

Latest validated optimized batch-input check:

| Model | Samples | Match rate | Avg RMSE | Avg time |
| --- | ---: | ---: | ---: | ---: |
| `Square x2` | `1` | `1.0000` | `1.488e-06` | `465.974s` |

Result files:

- `experiment 2/openfhe_end_to_end/result/batch_runs/openfhe_batch_1_samples.md`
- `experiment 2/openfhe_end_to_end/result/batch_outputs/openfhe_batch_1_samples_square_x2.txt`

WSL2 Ubuntu or Linux is still a valid fallback:

```bash
cd /mnt/f/crypto/TenSEAL-main/openfhe
mkdir -p build install
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED=ON -DBUILD_STATIC=OFF \
  -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
  -DCMAKE_INSTALL_PREFIX=../install
cmake --build . -j
cmake --install .

cd "/mnt/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp"
mkdir -p build
cd build
cmake .. -DCMAKE_PREFIX_PATH=/mnt/f/crypto/TenSEAL-main/openfhe/install
cmake --build . -j
./openfhe_ckks_bootstrap_micro
```

The same Linux/WSL build can be launched with:

```bash
cd "/mnt/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/script"
bash build_openfhe_wsl_ubuntu.sh
```

Native Windows/MSVC probing is available, but is not the recommended route for
this source tree:

```powershell
cd "F:/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/script"
powershell -ExecutionPolicy Bypass -File build_openfhe_msvc_probe.ps1
```

## Success Criteria

The OpenFHE route is considered ready to replace the TenSEAL end-to-end script
after these gates pass:

1. The micro experiment decrypts with small RMSE after bootstrap. Done.
2. `Square x1` matches plaintext logits on the exported sample. Done.
3. `Square x2` remains stable with encrypted Conv2. Done for one sample.
4. `Cheb+Square x2` remains stable with encrypted Conv2. Done for one sample.
5. The fixed stratified CIFAR-10 subset can run without intermediate decrypts.
   The batch pipeline is now implemented; 100 then 1000 samples can be launched
   directly, but the double-convolution homomorphic kernels are still very slow
   on CPU.
