$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ExperimentDir = Split-Path -Parent $ScriptDir
$RepoRoot = Resolve-Path (Join-Path $ExperimentDir "..\..")
$ConfigPath = Join-Path $ScriptDir "config.json"

Write-Host "Repo root: $RepoRoot"
Write-Host "Checking Python runtime..."
python --version

$dependencyCheck = @'
import importlib.util
import sys

required = ["torch", "torchvision", "numpy", "matplotlib"]
missing = []
for name in required:
    spec = importlib.util.find_spec(name)
    print(f"{name}: {'ok' if spec else 'missing'}")
    if spec is None:
        missing.append(name)

if missing:
    print("Missing Python dependencies: " + ", ".join(missing))
    sys.exit(1)
'@

$dependencyCheck | python -

Write-Host ""
Write-Host "Checking OpenFHE Python binding status..."
python (Join-Path $ScriptDir "check_openfhe.py")
if ($LASTEXITCODE -ne 0) {
    Write-Host "OpenFHE Python binding is not available; continuing with C++ OpenFHE route."
}

Write-Host ""
Write-Host "Exporting one-sample OpenFHE reference cases..."
python (Join-Path $ScriptDir "export_openfhe_case.py") --config $ConfigPath --num-samples 1

Write-Host ""
Write-Host "Windows Python-side environment is ready."
Write-Host "Next: build OpenFHE from Linux/WSL with build_openfhe_wsl_ubuntu.sh."
