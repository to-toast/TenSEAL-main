# OpenFHE 100 Samples Experiment Summary

## Overall
- Total rows: 200
- Non-pass rows: 0

## Model Metrics

| Model | Samples | Match rate | Failed | Avg RMSE | Max RMSE | Avg total (s) | Avg Conv1 (s) | Avg Conv2 (s) | Avg FC1 (s) | Avg FC2 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| square_x2 | 100 | 1.0000 | 0 | 1.402E-006 | 1.138E-005 | 194.156 | 54.906 | 114.068 | 15.892 | 9.159 |
| cheb_square_x2 | 100 | 1.0000 | 0 | 9.785E-007 | 2.521E-006 | 201.654 | 63.157 | 113.441 | 16.015 | 8.896 |

## Bottleneck Analysis
Conv2 remains the dominant encrypted stage in the 100-sample OpenFHE run. The packed FC1 path keeps the fully connected stage substantially smaller than Conv2, so further runtime reduction should focus on Conv2 packing, rotation reuse, and sample-level scheduling.

## Conclusion
The 100-sample OpenFHE end-to-end experiment records prediction consistency, RMSE, and per-stage encrypted inference timing for both evaluated CNN variants.
