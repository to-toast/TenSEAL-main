# Experiments Directory Index

本文件用于汇总 `experiments/` 下各实验目录的结构与关键产物文件。

## Root

- `experiments/_testA`
- `experiments/_testAll`
- `experiments/_testB1`
- `experiments/_testB2`
- `experiments/_testC`
- `experiments/_testC2`
- `experiments/_testCheb1`
- `experiments/_testChebBetaSensitivity`
- `experiments/_testChebSquare`
- `experiments/_testCIFAR10`
- `experiments/_testCNN`
- `experiments/_testComparisonChebVsSquare`
- `experiments/_testComparisonOutput`
- `experiments/_testForIssue`
- `experiments/_testTestCkks`

## Per-Experiment Summary

| Experiment | Subdirs | Key Files (Examples) |
|---|---|---|
| `_testA` | `train`, `result` | `train/a_group_history.json`, `train/visualize_training.py`, `result/accuracy.png`, `result/statistics.txt` |
| `_testAll` | `train`, `result/_all` | `result/_all/2_ckks_evaluation/route_b_ckks_results.json`, `result/_all/generate_charts.py`, `result/_all/figures/*.png` |
| `_testB1` | `train`, `result` | `train/compare_relu_square.py`, `train/temp_plot_relu_square_metrics.py`, `result/b1_results.json`, `result/temp_relu_vs_square_metrics.png` |
| `_testB2` | `train`, `result` | `train/b2_history.json`, `train/visualize_b2_training.py`, `result/accuracy.png`, `result/learning_rate.png` |
| `_testC` | `train`, `result` | `result/c_optimized_results.json`, `result/subset_metrics.csv`, `result/difficulty_metrics.csv`, `result/ckks_eval_retimed/route_b_ckks_results.json`, `result/temp_plot_mnist_timing_scheme_compare.py` |
| `_testC2` | `train`, `result` | (暂无关键产物) |
| `_testCheb1` | `train`, `result` | `train/cheb1_history.json`, `result/ckks_eval/cheb1_ckks_results.json`, `result/ckks_eval_retimed/cheb1_ckks_results.json` |
| `_testChebBetaSensitivity` | `train`, `result/cheb_beta_sensitivity` | `train/Chebyshev_Beta_test.py`, `result/cheb_beta_sensitivity/ckks_beta_summary.csv`, `result/cheb_beta_sensitivity/plot_beta_time.py` |
| `_testChebSquare` | `train`, `result` | `train/five_layer_cheb_square.py`, `train/test_data/ckks_eval/route_b_ckks_results.json`, `result/RouteB/route_b_history.json` |
| `_testCIFAR10` | `train`, `result`, `result_five_layer` | `train/cifar10_hefriendly.py`, `train/cifar10_optimized_cheb_square.py`, `result/cifar10_history.json`, `result/visualize_cifar10.py` |
| `_testCNN` | `train/CNN`, `result` | `train/CNN/enhance-C.py`, `train/CNN/model-C.py`, `train/CNN/tenseal_models/compare_inference.py`, `train/CNN/tenseal_models/comparison_output/*.csv/*.png` |
| `_testComparisonChebVsSquare` | `train`, `result/comparison_cheb_vs_square` | `train/Chebyshev vs Square.py`, `result/.../overall_comparison.csv`, `result/.../figures_en/*.png`, `result/.../figures_zh/*.png` |
| `_testComparisonOutput` | `train`, `result` | `result/comparison_results.csv`, `result/inference_comparison_plots.png`, `result/summary_stats.txt` |
| `_testForIssue` | `train`, `result` | `train/1.py`, `result/performance_summary.txt`, `result/*.png` |
| `_testTestCkks` | `train`, `result` | (暂无关键产物) |

## Notes

- 本清单用于快速导航，不替代各实验目录下的详细 README 或脚本注释。
- 若后续新增实验，建议同步更新本文件。
