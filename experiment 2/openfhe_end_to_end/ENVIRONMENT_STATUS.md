# OpenFHE Experiment Environment Status

Date: 2026-06-08

## Current Machine

- Workspace: `F:/crypto/TenSEAL-main`
- Python: `3.12.7`
- CMake: `3.31.6`
- MSVC compiler exists under Visual Studio 2022, but OpenFHE does not support
  this route reliably.
- MSYS2/MinGW64 exists at `C:/msys64` and is the preferred Windows build route.
- WSL executable exists, but no usable Linux distribution is configured in the
  current environment.

## Deployment Result

Status: deployed successfully with MSYS2/MinGW64.

- OpenFHE source: `F:/crypto/TenSEAL-main/openfhe-development`
- Detected OpenFHE checkout: `v1.5.0-dirty`
- OpenFHE build: `F:/crypto/TenSEAL-main/openfhe-build-mingw64-default`
- OpenFHE install: `F:/crypto/TenSEAL-main/openfhe-development/install-mingw64`
- Micro experiment build:
  `F:/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/build-mingw64-default`

Validated micro experiment output:

```text
ring_dimension: 8192
batch_size: 8
multiplicative_depth: 32
rmse: 5.030578443e-16
levels_remaining_after_bootstrap: 29
```

Validated `Square x1` end-to-end CNN output:

```text
experiment: openfhe_square_x1_e2e
dataset_index: 5422
label: 1
plain_prediction: 1
encrypted_prediction: 1
prediction_match: 1
rmse: 3.735611919e-07
total_seconds: 15.9637709
```

Validated double-convolution outputs:

```text
openfhe_square_x2_e2e: prediction_match=1, rmse=1.488791429e-06, total_seconds=134.890936
openfhe_cheb_square_x2_e2e: prediction_match=1, rmse=5.043394418e-07, total_seconds=132.8478752
```

## Python Side

Available:

- `torch`
- `torchvision`
- `numpy`
- `matplotlib`
- `tenseal`

Unavailable:

- OpenFHE Python bindings

Impact:

- Python can export CIFAR-10 samples, model weights, plaintext logits, and
  intermediate references.
- Python cannot execute OpenFHE CKKS operations on this machine.

Validated command:

```powershell
python "experiment 2/openfhe_end_to_end/script/export_openfhe_case.py" --config "experiment 2/openfhe_end_to_end/script/config.json" --num-samples 1
```

Generated:

- `experiment 2/openfhe_end_to_end/result/exp01_cifar10_square_x1_openfhe_case.json`
- `experiment 2/openfhe_end_to_end/result/exp02_cifar10_square_x2_openfhe_case.json`
- `experiment 2/openfhe_end_to_end/result/exp03_cifar10_cheb_square_x2_openfhe_case.json`
- `experiment 2/openfhe_end_to_end/result/openfhe_export_manifest.json`

## C++ Side

Windows/MSVC configure attempts:

```powershell
cmake -S openfhe -B openfhe-build-msvc -G "Visual Studio 17 2022" -A x64 -DBUILD_SHARED=ON -DBUILD_STATIC=OFF -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DWITH_OPENMP=OFF
```

Result:

- Failed with `Cannot support NATIVE_SIZE == 64`.

Second attempt:

```powershell
cmake -S openfhe -B openfhe-build-msvc-native32 -G "Visual Studio 17 2022" -A x64 -DBUILD_SHARED=ON -DBUILD_STATIC=OFF -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DWITH_OPENMP=OFF -DNATIVE_SIZE=32
```

Result:

- Failed with `Cannot support NATIVE_SIZE == 32`.

Decision:

- Use the existing `openfhe-development` checkout with MSYS2/MinGW64 for
  Windows-native C++ build. The detected checkout is `v1.5.0-dirty`.
- Use WSL2 Ubuntu or Linux as a fallback.

## Deployment Scripts

- `script/setup_windows_python.ps1`
  Validates Python dependencies and exports OpenFHE case JSON.
- `script/build_openfhe_wsl_ubuntu.sh`
  Builds and installs OpenFHE under Linux/WSL, then builds the C++ micro
  experiment.
- `script/build_openfhe_msys2_mingw64.ps1`
  Runs the Windows MSYS2/MinGW64 deployment path.
- `script/build_openfhe_msys2_mingw64.sh`
  Clones OpenFHE `v1.5.1`, builds it with MinGW64, installs it, and builds the
  C++ micro experiment.
- `script/install_wsl_ubuntu.ps1`
  Installs Ubuntu through WSL. Run it from Administrator PowerShell if no WSL2
  distribution is available.
- `script/check_openfhe.py`
  Checks whether Python OpenFHE bindings are usable.

## Next Gate

The environment is deployed. Rebuild with:

```powershell
cd "F:/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/script"
powershell -ExecutionPolicy Bypass -File build_openfhe_msys2_mingw64.ps1
```

Then run:

```powershell
& "F:/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/build-mingw64-default/openfhe_ckks_bootstrap_micro.exe"
```

Fallback: install or enable a WSL2 Ubuntu distribution, then run:

```bash
cd "/mnt/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/script"
bash build_openfhe_wsl_ubuntu.sh
```

After that, run the generated binary:

```bash
cd "/mnt/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/build"
./openfhe_ckks_bootstrap_micro
```
