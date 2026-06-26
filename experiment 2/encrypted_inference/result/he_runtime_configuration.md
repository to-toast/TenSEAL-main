# Current HE Runtime Configuration for `exp04_cifar10_ckks_eval`

This note records the homomorphic-encryption runtime configuration that is
actually used by the current `exp04_cifar10_ckks_eval` experiment in this
repository. It describes the real settings loaded by
`experiment/encrypted_inference/script/eval.py` and
`experiment/encrypted_inference/result/resolved_config.json`.

## Experiment Scope

- Experiment: `exp04_cifar10_ckks_eval`
- Task: CKKS encrypted front-end inference evaluation on CIFAR-10
- Models:
  - `exp01_cifar10_square_x1`
  - `exp02_cifar10_square_x2`
  - `exp03_cifar10_cheb_square_x2`
- Evaluation size: 100 fixed CIFAR-10 test samples

## HE Configuration Summary

| Item | Current value |
| --- | --- |
| HE library | TenSEAL 0.3.16 |
| Backend library | Microsoft SEAL 4.1.1 |
| Scheme | CKKS |
| Polynomial modulus degree | 8192 |
| Coefficient modulus chain | `[31, 26, 26, 26, 26, 26, 26, 31]` |
| Total coefficient modulus bits | `218` bits |
| Global scale | `2^26` = `67,108,864` |
| Relinearization | Enabled |
| Automatic rescaling | Enabled |
| Automatic modulus switching | Enabled |
| Slot count / packing capacity | `4096` complex slots per ciphertext |
| Security level | 128-bit classical security (`tc128`) under Microsoft SEAL's standard parameter bound for `N = 8192` |

## Notes

- The current experiment uses a different CKKS setup from the example values
  shown elsewhere in the repository. In particular, this experiment does **not**
  use `[60, 40, 40, 60]` and `2^40`; it uses the values listed above.
- The slot count is derived from CKKS packing capacity: `poly_modulus_degree / 2`
  complex slots, so `8192 / 2 = 4096`.
- The security-level statement follows Microsoft SEAL's standard validator:
  for `poly_modulus_degree = 8192`, the maximum total coefficient modulus bit
  count at `tc128` is `218`, and the current chain sums to exactly `218` bits.
- In the current TenSEAL runtime, `auto_relin`, `auto_rescale`, and
  `auto_mod_switch` are all enabled by default for the created context, and
  relinearization keys are present in the context.
- Galois keys are also generated in the current experiment because
  `generate_galois_keys()` is called during CKKS context creation.

## Context Sketch

```python
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[31, 26, 26, 26, 26, 26, 26, 31],
)
context.generate_galois_keys()
context.global_scale = 2**26
```

The current runtime also reports:

```python
context.auto_relin == True
context.auto_rescale == True
context.auto_mod_switch == True
context.has_relin_keys() == True
context.has_galois_keys() == True
```

## Provenance

- HE parameter definition:
  [eval.py](/F:/crypto/TenSEAL-main/experiment/encrypted_inference/script/eval.py:37)
- CKKS context creation:
  [eval.py](/F:/crypto/TenSEAL-main/experiment/encrypted_inference/script/eval.py:189)
- Resolved experiment config:
  [resolved_config.json](/F:/crypto/TenSEAL-main/experiment/encrypted_inference/result/resolved_config.json:1)
- TenSEAL version:
  local Python runtime `tenseal.__version__ == 0.3.16`
- Microsoft SEAL backend version:
  [cmake/seal.cmake](/F:/crypto/TenSEAL-main/cmake/seal.cmake:31),
  [EXPERIMENT_PROTOCOL_SUPPLEMENT.md](/F:/crypto/TenSEAL-main/EXPERIMENT_PROTOCOL_SUPPLEMENT.md:16)
- Microsoft SEAL default security-level behavior:
  [modulus.h](/F:/crypto/TenSEAL-main/third_party/seal/native/src/seal/modulus.h:383),
  [hestdparms.h](/F:/crypto/TenSEAL-main/third_party/seal/native/src/seal/util/hestdparms.h:29)
