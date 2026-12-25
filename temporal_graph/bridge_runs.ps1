# From the FedCDR-Compare root. Prerequisites in bridge.md
param([ValidateSet('all','data','dense','sparse','feedback','choice','diagnostics','summary')][string]$Stage='summary')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$python=(Get-Item -LiteralPath '..\FedHCDR复现\.venv\Scripts\python.exe').FullName
New-Item -ItemType Directory -Force -Path private/bridge/journal | Out-Null
function Invoke-BridgeExperiment {
    $file=$args[0]
    $params=@($args | Select-Object -Skip 1)
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $log="private/bridge/journal/{0}_{1}.log" -f $file,$stamp
    & $python -u "temporal_graph/$file.py" @params *> $log
    $rc=$LASTEXITCODE
    Get-Content -LiteralPath $log -Tail 3
    if ($rc -ne 0) {throw "See $log"}
}
if ($Stage -in 'all','data'){
    Invoke-BridgeExperiment bridge_forward
    Invoke-BridgeExperiment bridge_base
    Invoke-BridgeExperiment bridge_edges
}
if ($Stage -in 'all','dense'){
    foreach ($dataset in 'douban','amazon'){
        Invoke-BridgeExperiment bridge_model $dataset '42,2026,2027'
        Invoke-BridgeExperiment bridge_eval $dataset '5,6'
    }
    Invoke-BridgeExperiment bridge_trust
}
if ($Stage -in 'all','sparse'){
    Invoke-BridgeExperiment bridge_channels
    Invoke-BridgeExperiment bridge_hybrid
    Invoke-BridgeExperiment bridge_hybrid_eval
}
if ($Stage -in 'all','feedback'){Invoke-BridgeExperiment bridge_feedback}
if ($Stage -in 'all','choice'){Invoke-BridgeExperiment bridge_choice}
if ($Stage -in 'all','diagnostics'){
    Invoke-BridgeExperiment bridge_assignment
    Invoke-BridgeExperiment bridge_archive
    Invoke-BridgeExperiment bridge_drift
    Invoke-BridgeExperiment bridge_replay
}
if ($Stage -in 'all','summary'){
    Invoke-BridgeExperiment bridge_report trust sparse feedback choice
}
