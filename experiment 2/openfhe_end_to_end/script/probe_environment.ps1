$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ExperimentDir = Split-Path -Parent $ScriptDir
$ResultDir = Join-Path $ExperimentDir "result"
$OutputPath = Join-Path $ResultDir "environment_probe.json"

$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed, L2CacheSize, L3CacheSize
$os = Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, OSArchitecture, FreePhysicalMemory, TotalVisibleMemorySize
$gpu = Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM, DriverVersion
$disks = Get-PSDrive -PSProvider FileSystem | Select-Object Name, @{n='UsedGB';e={[math]::Round($_.Used/1GB,2)}}, @{n='FreeGB';e={[math]::Round($_.Free/1GB,2)}}

$payload = [ordered]@{
    timestamp = (Get-Date).ToString("s")
    cpu = $cpu
    os = $os
    gpu = $gpu
    disks = $disks
    openfhe = [ordered]@{
        install = "F:/crypto/TenSEAL-main/openfhe-development/install-mingw64"
        cmake_config_exists = (Test-Path "F:/crypto/TenSEAL-main/openfhe-development/install-mingw64/CMake/OpenFHEConfig.cmake")
        pke_dll_exists = (Test-Path "F:/crypto/TenSEAL-main/openfhe-development/install-mingw64/lib/libOPENFHEpke.dll")
    }
}

$payload | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $OutputPath -Encoding UTF8
Write-Host "Wrote $OutputPath"
