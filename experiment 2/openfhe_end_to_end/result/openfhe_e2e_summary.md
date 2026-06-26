# OpenFHE End-to-End Summary

| Model | Match | RMSE | Total time (s) | Plain pred | OpenFHE pred |
| --- | ---: | ---: | ---: | ---: | ---: |
| Square x1 | 1 | 3.736e-07 | 15.964 | 1 | 1 |
| Square x2 | 1 | 1.489e-06 | 134.891 | 1 | 1 |
| Cheb+Square x2 | 1 | 5.043e-07 | 132.848 | 1 | 1 |

All rows are one-sample end-to-end CKKS runs using OpenFHE C++ on MSYS2/MinGW64. TenSEAL is not used in these encrypted paths.
