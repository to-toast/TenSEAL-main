param(
    [string]$Target = ""
)
$ErrorActionPreference = "Stop"

$Bash = "C:\msys64\usr\bin\bash.exe"
if (-not (Test-Path $Bash)) {
    throw "MSYS2 bash not found at $Bash"
}

$BuildTarget = ""
if ($Target -ne "") {
    $BuildTarget = "--target $Target"
}

$Command = @"
export MSYSTEM=MINGW64
export PATH=/mingw64/bin:/usr/bin:`$PATH
cmake -S '/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp' \
  -B '/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/build-mingw64-default' \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/mingw64/bin/gcc.exe \
  -DCMAKE_CXX_COMPILER=/mingw64/bin/g++.exe \
  -DCMAKE_PREFIX_PATH=/f/crypto/TenSEAL-main/openfhe-development/install-mingw64
cmake --build '/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/cpp/build-mingw64-default' --parallel 16 $BuildTarget
"@

& $Bash -lc $Command
exit $LASTEXITCODE
