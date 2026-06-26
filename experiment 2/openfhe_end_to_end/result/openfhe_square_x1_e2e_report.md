# OpenFHE Square x1 End-to-End Report

This experiment replaces the TenSEAL end-to-end path for the `Square x1` CNN with OpenFHE CKKS C++.
The intermediate tensors remain encrypted; only final logits are decrypted.

## Result

- Status: `pass`
- Dataset index: `5422`
- Label: `1`
- Plain prediction: `1`
- OpenFHE prediction: `1`
- Prediction match: `1`
- RMSE: `3.7356119190e-07`
- Total time: `15.964` seconds

## Runtime Breakdown

| Stage | Seconds |
| --- | ---: |
| Encrypt im2col input | 0.022 |
| Conv1 + Square | 7.354 |
| FC1 + Square | 6.458 |
| FC2 | 1.157 |
| Decrypt logits | 0.011 |

## Logits

| Class | Plain logit | OpenFHE logit | Abs error |
| --- | ---: | ---: | ---: |
| 0 | 2.995365858 | 2.995365805 | 5.300e-08 |
| 1 | 4.683796883 | 4.683797073 | 1.900e-07 |
| 2 | 1.055515409 | 1.055515408 | 1.000e-09 |
| 3 | 0.168693542 | 0.168694062 | 5.197e-07 |
| 4 | -1.236254692 | -1.236254436 | 2.560e-07 |
| 5 | -1.167137027 | -1.167137251 | 2.240e-07 |
| 6 | 1.240201354 | 1.240200697 | 6.570e-07 |
| 7 | -0.654047370 | -0.654046871 | 4.989e-07 |
| 8 | 4.031013012 | 4.031012479 | 5.330e-07 |
| 9 | 4.580161095 | 4.580161171 | 7.600e-08 |

## Notes

- OpenFHE build route: MSYS2/MinGW64.
- OpenFHE checkout detected during deployment: `v1.5.0-dirty`.
- This is the first reliable replacement gate. The double-convolution route still needs a second encrypted convolution implementation and likely bootstrapping after `Act1`.