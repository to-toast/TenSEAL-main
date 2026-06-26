$ErrorActionPreference = "Stop"

$Bash = "C:\msys64\usr\bin\bash.exe"
if (-not (Test-Path $Bash)) {
    throw "MSYS2 bash not found at $Bash"
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ExperimentDir = Split-Path -Parent $ScriptDir
$ResultDir = Join-Path $ExperimentDir "result"
$OutputPath = Join-Path $ResultDir "openfhe_cheb_square_x2_e2e_output.txt"

python (Join-Path $ScriptDir "generate_cheb_square_x2_cpp_case.py")
powershell -ExecutionPolicy Bypass -File (Join-Path $ScriptDir "build_openfhe_cpp_only_msys2.ps1") -Target openfhe_cheb_square_x2_e2e

$Command = @"
export MSYSTEM=MINGW64
export PATH=/f/crypto/TenSEAL-main/openfhe-development/install-mingw64/lib:/mingw64/bin:/usr/bin:`$PATH
cd '/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/build-mingw64-default'
./openfhe_cheb_square_x2_e2e.exe '/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/generated_cheb_square_x2_samples.txt'
"@

$Output = & $Bash -lc $Command
$ExitCode = $LASTEXITCODE
$Output | Tee-Object -FilePath $OutputPath
exit $ExitCode
