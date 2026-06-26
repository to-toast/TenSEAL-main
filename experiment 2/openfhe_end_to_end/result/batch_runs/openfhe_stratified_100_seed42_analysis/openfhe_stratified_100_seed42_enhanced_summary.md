# openfhe_stratified_100_seed42 OpenFHE Enhanced Analysis

## Overall
- Total rows: 200
- Non-pass rows: 0

## Model Metrics

| Model | Samples | Enc-Plain Match | Label Accuracy | Failed | Avg RMSE | Max RMSE | Max Abs Logit Error | Avg Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cheb_square_x2 | 100 | 1.0000 | 0.7100 | 0 | 9.740e-07 | 2.111e-06 | 5.182e-06 | 185.891 |
| square_x2 | 100 | 1.0000 | 0.6600 | 0 | 1.336e-06 | 2.797e-06 | 5.243e-06 | 188.700 |

## Class Distribution

```json
{
  "cheb_square_x2": {
    "0": 10,
    "1": 10,
    "2": 10,
    "3": 10,
    "4": 10,
    "5": 10,
    "6": 10,
    "7": 10,
    "8": 10,
    "9": 10
  },
  "square_x2": {
    "0": 10,
    "1": 10,
    "2": 10,
    "3": 10,
    "4": 10,
    "5": 10,
    "6": 10,
    "7": 10,
    "8": 10,
    "9": 10
  }
}
```

## Generated Artifacts

- `openfhe_stratified_100_seed42_per_class_metrics.csv`
- `openfhe_stratified_100_seed42_rmse_histogram.png`
- `openfhe_stratified_100_seed42_rmse_by_sample.png`
- `openfhe_stratified_100_seed42_runtime_breakdown.png`
- logits scatter plots per model

## Interpretation

The encrypted predictions match the plain reference predictions when `Enc-Plain Match` is 1.0000. Label accuracy reports agreement with CIFAR-10 labels and should be interpreted as model accuracy on this subset. RMSE and logit scatter plots characterize numerical consistency of the OpenFHE computation.
