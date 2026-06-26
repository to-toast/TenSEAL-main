# GitHub Upload Manifest

This manifest records the experiment-focused upload scope for the current
GitHub branch. The goal is to publish enough files to understand, rerun, and
audit the manuscript experiments without uploading local datasets or build
trees.

## Included

The uploaded experiment package includes these groups:

| Group | Included paths | Why included |
| --- | --- | --- |
| Route documentation | `experiment 2/README.md`, `EXPERIMENT_ROUTE_INDEX.md`, `EXPERIMENT_PROTOCOL_SUPPLEMENT.md`, `DEPENDENCY_RECORD.md`, `openfhe_end_to_end/README.md`, `ENVIRONMENT_STATUS.md`, `OPTIMIZATION_PLAN.md` | Explains the experiment design, environment, protocol, and OpenFHE migration route. |
| Plaintext training | `experiment 2/plaintext_training/**` | Contains model code, configs, checkpoints, histories, metrics, beta sweep, and plots needed to justify trained model behavior. |
| Historical CKKS references | `experiment 2/encrypted_inference/**`, `experiment 2/end_to_end_encrypted_inference/**` | Preserves the prior TenSEAL/CKKS reference path and why OpenFHE replaced it. |
| OpenFHE scripts | `experiment 2/openfhe_end_to_end/script/**` | Exports cases, generates C++ inputs, builds, runs, analyzes, and summarizes the active route. |
| OpenFHE C++ source and generated inputs | `experiment 2/openfhe_end_to_end/cpp/**` except build directories and executables | Provides the exact C++ kernels and generated weights/samples used by the runs. |
| OpenFHE results | `experiment 2/openfhe_end_to_end/result/**` except logs and build byproducts | Preserves exported cases, single-sample results, 100-sample batch outputs, analysis plots, and manuscript data tables. |
| Dataset instructions | `experiment 2/dataset/README.md` | Documents where CIFAR-10 should be placed without committing the dataset itself. |

## Excluded

The following local artifacts are intentionally excluded from the upload:

| Excluded path or pattern | Reason |
| --- | --- |
| `experiment 2/dataset/cifar10/cifar-10-batches-py/` | CIFAR-10 raw extracted dataset; reproducible via torchvision download. |
| `experiment 2/dataset/cifar10/cifar-10-python.tar.gz` | CIFAR-10 archive; reproducible and large. |
| `experiment/dataset/**` | Historical duplicate dataset area; not needed for the active upload. |
| `openfhe-development/` | External OpenFHE source checkout; should be cloned/built separately. |
| `openfhe-build-mingw64-default/` | Local build tree. |
| `openfhe-build-backups/` | Local build snapshots. |
| `**/build-mingw64-default/`, `**/build/` | Generated CMake/build outputs. |
| `**/*.exe` | Platform-specific executable outputs. |
| `**/*.log`, `**/*.err.log` | Transient run logs; summarized CSV/JSON/MD outputs are included instead. |

## Upload Boundary

The upload is centered on `experiment 2/`, because this is the active OpenFHE
replacement path used by the manuscript. The older `experiment/` tree remains
in the working directory as historical reference, but it is not staged as part
of this curated upload to avoid duplicate files and unrelated historical
deletions from the original TenSEAL repository.

## Validation Before Upload

Before committing, verify that the staged set contains:

1. `experiment 2/EXPERIMENT_ROUTE_INDEX.md`
2. `experiment 2/GITHUB_UPLOAD_MANIFEST.md`
3. `experiment 2/openfhe_end_to_end/result/manuscript_experiment_data_20260626.md`
4. `experiment 2/openfhe_end_to_end/result/batch_runs/openfhe_stratified_100_seed42.csv`
5. `experiment 2/openfhe_end_to_end/cpp/openfhe_square_x2_e2e.cpp`
6. `experiment 2/openfhe_end_to_end/cpp/openfhe_cheb_square_x2_e2e.cpp`

These files tie together the route, implementation, and manuscript-facing
experimental results.
