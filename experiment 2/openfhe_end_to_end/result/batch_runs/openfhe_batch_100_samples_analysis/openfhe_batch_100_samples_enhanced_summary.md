# openfhe_batch_100_samples OpenFHE Enhanced Analysis

## Overall
- Total rows: 200
- Non-pass rows: 0

## Model Metrics

| Model | Samples | Enc-Plain Match | Label Accuracy | Failed | Avg RMSE | Max RMSE | Max Abs Logit Error | Avg Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cheb_square_x2 | 100 | 1.0000 | 0.7000 | 0 | 9.785e-07 | 2.521e-06 | 4.257e-06 | 201.654 |
| square_x2 | 100 | 1.0000 | 0.6900 | 0 | 1.402e-06 | 1.138e-05 | 2.761e-05 | 194.156 |

## Class Distribution

```json
{
  "cheb_square_x2": {
    "0": 10,
    "1": 12,
    "2": 9,
    "3": 7,
    "4": 12,
    "5": 4,
    "6": 15,
    "7": 6,
    "8": 13,
    "9": 12
  },
  "square_x2": {
    "0": 10,
    "1": 12,
    "2": 9,
    "3": 7,
    "4": 12,
    "5": 4,
    "6": 15,
    "7": 6,
    "8": 13,
    "9": 12
  }
}
```

## Generated Artifacts

- `openfhe_batch_100_samples_per_class_metrics.csv`
- `openfhe_batch_100_samples_rmse_histogram.png`
- `openfhe_batch_100_samples_rmse_by_sample.png`
- `openfhe_batch_100_samples_runtime_breakdown.png`
- logits scatter plots per model

## Interpretation

The encrypted predictions match the plain reference predictions when `Enc-Plain Match` is 1.0000. Label accuracy reports agreement with CIFAR-10 labels and should be interpreted as model accuracy on this subset. RMSE and logit scatter plots characterize numerical consistency of the OpenFHE computation.
