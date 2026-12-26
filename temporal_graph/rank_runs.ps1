# From the FedCDR-Compare root. Prerequisites in rank.md
param([ValidateSet('all','frames','panels','rank','controls','summary','joint','reserve','head')][string]$Stage='summary')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$python=(Get-Item -LiteralPath '..\FedHCDR复现\.venv\Scripts\python.exe').FullName
New-Item -ItemType Directory -Force -Path private/rank/journal | Out-Null
function Invoke-RankExperiment {
    $file=$args[0]
    $params=@($args | Select-Object -Skip 1)
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $log="private/rank/journal/{0}_{1}.log" -f $file,$stamp
    & $python -u "temporal_graph/$file.py" @params *> $log
    $rc=$LASTEXITCODE
    Get-Content -LiteralPath $log -Tail 3
    if ($rc -ne 0) {throw "See $log"}
}
if ($Stage -in 'all','frames'){
    Invoke-RankExperiment rank_quarters
    Invoke-RankExperiment rank_early
}
if ($Stage -in 'all','panels'){
    Invoke-RankExperiment rank_local
    Invoke-RankExperiment rank_local early
    Invoke-RankExperiment rank_data pack
    Invoke-RankExperiment rank_data pack early
}
if ($Stage -in 'all','rank'){
    Invoke-RankExperiment rank_experiment 7
    Invoke-RankExperiment rank_experiment 43
    Invoke-RankExperiment rank_peer 5 6 7 41 42 43
    Invoke-RankExperiment rank_risk 5 6 7 41 42 43
    Invoke-RankExperiment rank_online
}
if ($Stage -in 'all','controls'){
    Invoke-RankExperiment rank_burden
    Invoke-RankExperiment rank_recall
}
if ($Stage -in 'all','summary'){
    Invoke-RankExperiment rank_table
}
if ($Stage -in 'all','joint'){
    Invoke-RankExperiment rank_pool
    Invoke-RankExperiment rank_joint
    Invoke-RankExperiment rank_joint_table
}
if ($Stage -in 'all','reserve'){
    Invoke-RankExperiment rank_pool reserve
    Invoke-RankExperiment rank_joint reserve
    Invoke-RankExperiment rank_joint_table reserve
}
if ($Stage -in 'all','head'){
    Invoke-RankExperiment rank_head
    Invoke-RankExperiment rank_select
}
