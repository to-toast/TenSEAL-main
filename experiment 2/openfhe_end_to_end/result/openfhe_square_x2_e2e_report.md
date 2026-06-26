# openfhe_square_x2_e2e Report

This experiment uses OpenFHE CKKS C++ without TenSEAL.
Intermediate tensors remain encrypted; only final logits are decrypted.

## Result

- Status: `pass`
- Dataset index: `5422`
- Label: `1`
- Plain prediction: `1`
- OpenFHE prediction: `1`
- Prediction match: `1`
- RMSE: `1.4887914290e-06`
- Total time: `134.891` seconds

## Runtime Breakdown

| Stage | Seconds |
| --- | ---: |
| Encrypt input | 0.031 |
| Conv1 + Act1 | 12.827 |
| Conv2 + Square | 67.868 |
| FC1 + Square | 48.383 |
| FC2 | 3.732 |
| Decrypt logits | 0.018 |

## Logits

| Class | Plain logit | OpenFHE logit | Abs error |
| --- | ---: | ---: | ---: |
| 0 | 1.304743052 | 1.304743941 | 8.890e-07 |
| 1 | 4.039166451 | 4.039165984 | 4.670e-07 |
| 2 | -1.750914812 | -1.750915696 | 8.840e-07 |
| 3 | -2.649665356 | -2.649665095 | 2.610e-07 |
| 4 | -3.347585201 | -3.347587598 | 2.397e-06 |
| 5 | -4.166187763 | -4.166189229 | 1.466e-06 |
| 6 | -3.476767540 | -3.476767961 | 4.210e-07 |
| 7 | -2.123761892 | -2.123762851 | 9.590e-07 |
| 8 | 2.464943886 | 2.464947005 | 3.119e-06 |
| 9 | 2.885889769 | 2.885891028 | 1.259e-06 |
