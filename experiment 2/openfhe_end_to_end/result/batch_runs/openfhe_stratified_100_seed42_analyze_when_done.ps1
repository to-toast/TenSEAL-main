param(
    [int]$PipelinePid,
    [string]$Root,
    [string]$CsvPath,
    [string]$RunName,
    [string]$AnalysisDir
)
$ErrorActionPreference = "Stop"
Wait-Process -Id $PipelinePid
Set-Location $Root
if (-not (Test-Path $CsvPath)) {
    Write-Error "CSV not found after pipeline exit: $CsvPath"
    exit 1
}
python "experiment 2\openfhe_end_to_end\script\analyze_openfhe_batch.py" --csv $CsvPath --run-name $RunName --output-dir $AnalysisDir
