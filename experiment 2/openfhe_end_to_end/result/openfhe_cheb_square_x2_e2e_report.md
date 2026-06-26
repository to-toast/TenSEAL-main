# openfhe_cheb_square_x2_e2e Report

This experiment uses OpenFHE CKKS C++ without TenSEAL.
Intermediate tensors remain encrypted; only final logits are decrypted.

## Result

- Status: `pass`
- Dataset index: `5422`
- Label: `1`
- Plain prediction: `1`
- OpenFHE prediction: `1`
- Prediction match: `1`
- RMSE: `5.0433944180e-07`
- Total time: `132.848` seconds

## Runtime Breakdown

| Stage | Seconds |
| --- | ---: |
| Encrypt input | 0.034 |
| Conv1 + Act1 | 14.237 |
| Conv2 + Square | 67.255 |
| FC1 + Square | 45.621 |
| FC2 | 3.663 |
| Decrypt logits | 0.017 |

## Logits

| Class | Plain logit | OpenFHE logit | Abs error |
| --- | ---: | ---: | ---: |
| 0 | 1.508083701 | 1.508083507 | 1.940e-07 |
| 1 | 5.185118675 | 5.185117609 | 1.066e-06 |
| 2 | -1.377742767 | -1.377741973 | 7.940e-07 |
| 3 | -0.872103810 | -0.872103721 | 8.900e-08 |
| 4 | -3.827765942 | -3.827765676 | 2.660e-07 |
| 5 | -2.973309040 | -2.973308598 | 4.420e-07 |
| 6 | -2.463495016 | -2.463494951 | 6.500e-08 |
| 7 | -1.108877540 | -1.108877553 | 1.300e-08 |
| 8 | 1.807509184 | 1.807508803 | 3.810e-07 |
| 9 | 1.739316106 | 1.739316668 | 5.620e-07 |
