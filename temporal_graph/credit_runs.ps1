# Run from FedCDR-Compare after renew_runs and the frozen-window experiments.
param([ValidateSet('all','train','replay','study','report')][string]$Stage='study')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$python=(Get-Item -LiteralPath '..\FedHCDR复现\.venv\Scripts\python.exe').FullName
New-Item -ItemType Directory -Force -Path private/credit/journal | Out-Null
function Invoke-ContributionStudy {
    $file=$args[0]
    $params=@($args | Select-Object -Skip 1)
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $log="private/credit/journal/{0}_{1}.log" -f $file,$stamp
    & $python -u "temporal_graph/$file.py" @params *> $log
    $rc=$LASTEXITCODE
    Get-Content -LiteralPath $log -Tail 2
    if ($rc -ne 0) {throw "See $log"}
}
if ($Stage -in 'all','train'){Invoke-ContributionStudy credit_retrain 2026 2027}
if ($Stage -in 'all','replay'){Invoke-ContributionStudy credit_replay 2026 2027}
if ($Stage -in 'all','study'){
    Invoke-ContributionStudy credit_data
    Invoke-ContributionStudy credit_null
    Invoke-ContributionStudy credit_model
    Invoke-ContributionStudy credit_guard
    Invoke-ContributionStudy credit_policy
    Invoke-ContributionStudy credit_profile
    Invoke-ContributionStudy credit_placebo
    Invoke-ContributionStudy credit_threshold
}
if ($Stage -in 'all','study','report'){Invoke-ContributionStudy credit_report}
