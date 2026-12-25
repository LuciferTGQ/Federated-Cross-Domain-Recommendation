# In FedCDR-Compare, after the previous origin and coverage experiments.
param([ValidateSet('report','all','prep','train','eval','frozen')][string]$Stage='report')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$python=(Get-Item -LiteralPath '..\FedHCDR复现\.venv\Scripts\python.exe').FullName
New-Item -ItemType Directory -Force -Path private/renew/journal | Out-Null
function Invoke-RollingStudy {
    $file=$args[0]
    $params=@($args | Select-Object -Skip 1)
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $log="private/renew/journal/{0}_{1}.log" -f $file,$stamp
    & $python -u "temporal_graph/$file.py" @params *> $log
    $rc=$LASTEXITCODE
    Get-Content -LiteralPath $log -Tail 3
    if ($rc -ne 0) {throw "See $log"}
}
if ($Stage -in 'all','prep'){
    Invoke-RollingStudy renew_data 2017 2018 2016
    Invoke-RollingStudy renew_votes 2017 2018 2016
    Invoke-RollingStudy renew_fresh
    Invoke-RollingStudy renew_history 2016 2017 2018
}
if ($Stage -in 'all','train'){
    Invoke-RollingStudy renew_train 2017 2018 2016
}
if ($Stage -in 'all','frozen'){
    Invoke-RollingStudy renew_diagnose
    Invoke-RollingStudy renew_balance
    Invoke-RollingStudy renew_confirm
}
if ($Stage -in 'all','eval'){
    Invoke-RollingStudy renew_eval
    Invoke-RollingStudy renew_transfer
}
if ($Stage -in 'all','report','eval'){
    Invoke-RollingStudy renew_report
    Invoke-RollingStudy renew_shift
    Invoke-RollingStudy renew_bandtest
}
