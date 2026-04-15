# Frozen CKKS Result Snapshot

This directory stores the frozen 100-sample CKKS evaluation snapshot for:

- `exp01_cifar10_square_x1`
- `exp02_cifar10_square_x2`
- `exp03_cifar10_cheb_square_x2`

Freeze purpose:

1. Preserve one stable paper-ready result set.
2. Avoid future reruns overwriting the reported numbers.
3. Keep a traceable snapshot together with file hashes.

Reproducibility notes:

1. The fixed test subset is recorded in `fixed_sample_indices_100_seed42.json` in the parent result directory.
2. Future reruns should use the same `sample_indices_path` setting in `experiment/script/exp04_cifar10_ckks_eval/config.json`.
3. The exact files in this directory are validated by `freeze_manifest.json`.
