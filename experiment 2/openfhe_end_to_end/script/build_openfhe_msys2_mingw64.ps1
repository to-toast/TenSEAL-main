$ErrorActionPreference = "Stop"

$Bash = "C:\msys64\usr\bin\bash.exe"
if (-not (Test-Path $Bash)) {
    throw "MSYS2 bash not found at $Bash"
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ShScript = Join-Path $ScriptDir "build_openfhe_msys2_mingw64.sh"
$Drive = $ShScript.Substring(0, 1).ToLower()
$Rest = $ShScript.Substring(2).Replace("\", "/")
$MsysScript = "/$Drive$Rest"

$env:MSYSTEM = "MINGW64"
$env:CHERE_INVOKING = "1"
& $Bash -lc "export MSYSTEM=MINGW64; export CHERE_INVOKING=1; bash '$MsysScript'"
exit $LASTEXITCODE
