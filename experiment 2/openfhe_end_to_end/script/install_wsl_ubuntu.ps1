$ErrorActionPreference = "Stop"

Write-Host "Checking WSL status..."
wsl.exe --status

Write-Host ""
Write-Host "Installed WSL distributions:"
wsl.exe --list --verbose

Write-Host ""
Write-Host "If Ubuntu is already listed, you do not need to install it again."
Write-Host "Starting Ubuntu installation. This may require Administrator PowerShell and a reboot."

wsl.exe --install --distribution Ubuntu --web-download

Write-Host ""
Write-Host "After Ubuntu finishes first-time setup, run inside Ubuntu:"
Write-Host "  cd `"/mnt/f/crypto/TenSEAL-main/experiment 2/openfhe_end_to_end/script`""
Write-Host "  bash build_openfhe_wsl_ubuntu.sh"
