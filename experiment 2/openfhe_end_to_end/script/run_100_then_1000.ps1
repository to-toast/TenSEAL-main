$ErrorActionPreference = "Stop"

python (Join-Path $PSScriptRoot "run_openfhe_batch_pipeline.py") `
  --models square_x2 cheb_square_x2 `
  --first-samples 100 `
  --next-samples 1000 `
  --timeout-per-sample 900 `
  --stop-on-failure
