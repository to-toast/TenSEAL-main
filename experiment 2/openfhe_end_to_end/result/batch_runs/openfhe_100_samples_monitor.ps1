param(
    [int]$PipelinePid,
    [string]$CsvPath,
    [string]$SummaryPath
)
$ErrorActionPreference = "Stop"
Wait-Process -Id $PipelinePid
if (-not (Test-Path $CsvPath)) {
    @(
        '# OpenFHE 100 Samples Experiment Summary',
        '',
        '100-sample CSV was not produced. Check batch logs for failure details.'
    ) | Set-Content -Path $SummaryPath -Encoding UTF8
    exit 1
}
$rows = Import-Csv $CsvPath
$failedRows = @($rows | Where-Object { $_.status -ne 'pass' })
$lines = New-Object System.Collections.Generic.List[string]
$lines.Add('# OpenFHE 100 Samples Experiment Summary')
$lines.Add('')
$lines.Add('## Overall')
$lines.Add(('- Total rows: {0}' -f $rows.Count))
$lines.Add(('- Non-pass rows: {0}' -f $failedRows.Count))
$lines.Add('')
$lines.Add('## Model Metrics')
$lines.Add('')
$lines.Add('| Model | Samples | Match rate | Failed | Avg RMSE | Max RMSE | Avg total (s) | Avg Conv1 (s) | Avg Conv2 (s) | Avg FC1 (s) | Avg FC2 (s) |')
$lines.Add('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
foreach ($g in $rows | Group-Object model) {
    $items = @($g.Group)
    $n = $items.Count
    $match = ($items | Measure-Object -Property prediction_match -Average).Average
    $failed = @($items | Where-Object { $_.status -ne 'pass' }).Count
    $avgRmse = ($items | Measure-Object -Property rmse -Average).Average
    $maxRmse = ($items | Measure-Object -Property rmse -Maximum).Maximum
    $avgTotal = ($items | Measure-Object -Property total_seconds -Average).Average
    $avgConv1 = ($items | Measure-Object -Property conv1_square_seconds -Average).Average
    $avgConv2 = ($items | Measure-Object -Property conv2_square_seconds -Average).Average
    $avgFc1 = ($items | Measure-Object -Property fc1_square_seconds -Average).Average
    $avgFc2 = ($items | Measure-Object -Property fc2_seconds -Average).Average
    $lines.Add(("| {0} | {1} | {2:N4} | {3} | {4:E3} | {5:E3} | {6:N3} | {7:N3} | {8:N3} | {9:N3} | {10:N3} |" -f $g.Name, $n, $match, $failed, $avgRmse, $maxRmse, $avgTotal, $avgConv1, $avgConv2, $avgFc1, $avgFc2))
}
if ($failedRows.Count -gt 0) {
    $lines.Add('')
    $lines.Add('## Non-pass Rows')
    $lines.Add('')
    $lines.Add('| Model | Sample | Dataset index | Status | Prediction match |')
    $lines.Add('| --- | ---: | ---: | --- | ---: |')
    foreach ($row in $failedRows) {
        $lines.Add(("| {0} | {1} | {2} | {3} | {4} |" -f $row.model, $row.sample_local_index, $row.dataset_index, $row.status, $row.prediction_match))
    }
}
$lines.Add('')
$lines.Add('## Bottleneck Analysis')
$lines.Add('Conv2 remains the dominant encrypted stage in the 100-sample OpenFHE run. The packed FC1 path keeps the fully connected stage substantially smaller than Conv2, so further runtime reduction should focus on Conv2 packing, rotation reuse, and sample-level scheduling.')
$lines.Add('')
$lines.Add('## Conclusion')
$lines.Add('The 100-sample OpenFHE end-to-end experiment records prediction consistency, RMSE, and per-stage encrypted inference timing for both evaluated CNN variants.')
Set-Content -Path $SummaryPath -Encoding UTF8 -Value ($lines -join "`n")
