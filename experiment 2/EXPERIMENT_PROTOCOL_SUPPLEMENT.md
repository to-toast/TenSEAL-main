# Supplementary Experimental Details

This note reports the experimental details that are required to reproduce the
encrypted front-end inference results and to make the plaintext training results
comparable across datasets. Unless otherwise stated, CIFAR-10 and CIFAR-100 use
the same training protocol and the same data augmentation operations; only the
dataset-specific normalization statistics and the number of classes differ.

## CKKS Configuration

**Table X. CKKS configuration used in encrypted front-end inference**

| Item | Value used in this study |
| --- | --- |
| HE library | TenSEAL 0.3.16 |
| Backend library | Microsoft SEAL 4.1.1 |
| Scheme | CKKS |
| Polynomial modulus degree | 8192 |
| Coefficient modulus chain | `[60, 40, 40, 60]` bits |
| Global scale | `2^40` |
| Security level | 128-bit classical security, following the SEAL parameter validator for the above modulus degree and modulus chain |
| CKKS slot count | 4096 complex slots per ciphertext |
| Relinearization | Enabled; relinearization keys are generated during context initialization |
| Automatic rescaling | Enabled |
| Automatic modulus switching | Enabled |
| Packing strategy | Feature values are packed into CKKS slots with `CKKSVector`; each encrypted vector fills up to 4096 slots. For encrypted front-end layers, channel or patch features are flattened in a deterministic order and packed contiguously. If a feature vector exceeds the slot capacity, it is split into multiple ciphertext chunks with the same ordering. |
| Encrypted inference hardware | CPU-only inference on 12th Gen Intel(R) Core(TM) i5-12600KF; 10 physical cores / 16 logical threads; 16 TenSEAL worker threads; 64 GB system memory |

The CKKS context can be summarized as:

```python
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60],
    n_threads=16,
)
context.global_scale = 2**40
context.auto_relin = True
context.auto_rescale = True
context.auto_mod_switch = True
context.generate_relin_keys()
```

If ciphertext rotations are used by the encrypted front-end implementation,
Galois keys should also be generated before the context is made public:

```python
context.generate_galois_keys()
```

## Data Preprocessing And Augmentation

Both CIFAR-10 and CIFAR-100 images are resized neither before training nor
before evaluation; the native `32 x 32` RGB resolution is used throughout. The
same augmentation policy is used for the two datasets in plaintext training:

| Split | CIFAR-10 preprocessing | CIFAR-100 preprocessing |
| --- | --- | --- |
| Training | Random crop to `32 x 32` with padding `4`; random horizontal flip with probability `0.5`; conversion to tensor; channel-wise normalization | Random crop to `32 x 32` with padding `4`; random horizontal flip with probability `0.5`; conversion to tensor; channel-wise normalization |
| Validation / test | Conversion to tensor; channel-wise normalization only | Conversion to tensor; channel-wise normalization only |
| Encrypted inference evaluation | The deterministic validation / test preprocessing is used; no random crop or flip is applied | The deterministic validation / test preprocessing is used; no random crop or flip is applied |

The normalization statistics are dataset-specific:

| Dataset | Mean | Standard deviation |
| --- | --- | --- |
| CIFAR-10 | `(0.4914, 0.4822, 0.4465)` | `(0.2470, 0.2435, 0.2616)` |
| CIFAR-100 | `(0.5071, 0.4867, 0.4408)` | `(0.2675, 0.2565, 0.2761)` |

Thus, CIFAR-10 and CIFAR-100 use the same preprocessing structure and the same
augmentation operations, but normalization uses the empirical per-channel mean
and standard deviation of each dataset.

## Training Protocol

The plaintext backbone and the corresponding encrypted-front-end-compatible
model are trained with the same supervised objective. The loss function is
standard cross-entropy over the class logits:

```text
L = CrossEntropy(logits, label)
```

No label smoothing is used unless explicitly stated in an ablation. Early
stopping is not used in the main experiments; all methods are trained for the
same fixed training budget, and the final checkpoint is used for the main
comparison.

The main result tables report the run obtained with the fixed random seed
`42`. To address robustness, additional multi-seed statistics should be
reported in the appendix or supplementary analysis as mean and standard
deviation over multiple seeds, for example:

```text
seeds = {40, 41, 42, 43, 44}
```

When multi-seed results are reported, the seed controls model initialization,
data-loader shuffling, and stochastic data augmentation. The encrypted inference
evaluation itself is deterministic after the trained weights and CKKS context
are fixed.

## Evaluation Protocol

Let `z_i^plain` denote the plaintext reference output for sample `i`, and let
`z_i^enc` denote the corresponding output obtained with the encrypted front-end.
The following metrics are reported:

```text
MatchRate = (1 / N) * sum_i 1[argmax(z_i^plain) = argmax(z_i^enc)]
```

```text
TolRate(tau) = (1 / N) * sum_i 1[||z_i^plain - z_i^enc||_inf <= tau]
```

```text
RMSE = sqrt((1 / M) * sum_j (z_j^plain - z_j^enc)^2)
```

where `N` is the number of evaluated samples and `M` is the total number of
compared scalar outputs across all samples and classes.

For `TolRate`, three tolerance thresholds are reported:

| Threshold `tau` | Interpretation |
| --- | --- |
| `1e-2` | Strict numerical agreement; used as the primary tolerance setting |
| `5e-2` | Moderate CKKS approximation tolerance |
| `1e-1` | Relaxed tolerance for checking decision stability under approximate HE arithmetic |

These thresholds are chosen because CKKS is an approximate homomorphic
encryption scheme: small deviations from the plaintext reference are expected
after encoding, multiplication, rescaling, and decryption. Reporting all three
thresholds avoids relying on a single arbitrary tolerance and shows whether
classification agreement is stable as the numerical tolerance is varied.

Runtime is measured as wall-clock CPU time on the hardware listed in Table X.
The encrypted inference time is decomposed into:

```text
T_total = T_context/key + T_encode/encrypt + T_encrypted_front_end
          + T_decrypt/decode + T_plain_tail/postprocess
```

The main runtime table should report the same decomposition for all compared
methods. For batch experiments, both per-batch time and normalized per-sample
time should be reported. Timing excludes model training and dataset download,
but includes CKKS encoding/encryption and decryption/decoding unless explicitly
stated otherwise.
