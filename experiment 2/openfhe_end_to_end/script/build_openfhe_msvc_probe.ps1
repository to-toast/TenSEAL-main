$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ExperimentDir = Split-Path -Parent $ScriptDir
$RepoRoot = Resolve-Path (Join-Path $ExperimentDir "..\..")
$OpenFheRoot = Join-Path $RepoRoot "openfhe"
$BuildDir = Join-Path $RepoRoot "openfhe-build-msvc-probe"

Write-Host "Repo root: $RepoRoot"
Write-Host "OpenFHE root: $OpenFheRoot"
Write-Host "MSVC probe build dir: $BuildDir"

cmake -S $OpenFheRoot -B $BuildDir -G "Visual Studio 17 2022" -A x64 `
  -DBUILD_SHARED=ON `
  -DBUILD_STATIC=OFF `
  -DBUILD_UNITTESTS=OFF `
  -DBUILD_EXAMPLES=OFF `
  -DBUILD_BENCHMARKS=OFF `
  -DWITH_OPENMP=OFF

Write-Host "If this succeeds, continue with:"
Write-Host "  cmake --build `"$BuildDir`" --config Release"
