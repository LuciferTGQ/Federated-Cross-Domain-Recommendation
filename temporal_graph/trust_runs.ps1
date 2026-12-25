# From FedCDR-Compare after the earlier rolling and contribution stages.
param([ValidateSet('all','cache','supervised','alignment','confirm','placebo','targets','utility','summary')][string]$Stage='summary')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$python=(Get-Item -LiteralPath '..\FedHCDR复现\.venv\Scripts\python.exe').FullName
New-Item -ItemType Directory -Force -Path private/trust/journal | Out-Null
function Invoke-TrustExperiment {
    $file=$args[0]
    $params=@($args | Select-Object -Skip 1)
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $log="private/trust/journal/{0}_{1}.log" -f $file,$stamp
    & $python -u "temporal_graph/$file.py" @params *> $log
    $rc=$LASTEXITCODE
    Get-Content -LiteralPath $log -Tail 3
    if ($rc -ne 0) {throw "See $log"}
}
if ($Stage -in 'all','cache'){Invoke-TrustExperiment trust_cache}
if ($Stage -in 'all','supervised'){
    Invoke-TrustExperiment trust_fit
    Invoke-TrustExperiment trust_risk
}
if ($Stage -in 'all','alignment'){Invoke-TrustExperiment trust_alignment}
if ($Stage -in 'all','summary'){Invoke-TrustExperiment trust_report risk align}
if ($Stage -in 'all','confirm'){
    Invoke-TrustExperiment trust_confirm
    Invoke-TrustExperiment trust_general
}
if ($Stage -in 'all','placebo'){Invoke-TrustExperiment trust_placebo}
if ($Stage -in 'all','targets'){Invoke-TrustExperiment trust_targets}
if ($Stage -in 'all','utility'){Invoke-TrustExperiment trust_utility}
