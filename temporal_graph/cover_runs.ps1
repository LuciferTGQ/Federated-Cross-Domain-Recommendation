# Execute from FedCDR-Compare. Reuse the prior shift_runs.ps1 and MBG datasets and saved weights.
# Default: only derive tables from finished runs. Use -Stage all in a clean private/coverage.
param([ValidateSet('tables','catalog','amazon','mbg','heads','all')][string]$Stage='tables')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$python=(Get-Item -LiteralPath '..\FedHCDR复现\.venv\Scripts\python.exe').FullName
$root='private/coverage'
New-Item -ItemType Directory -Force -Path $root,'private/temporal_graph' | Out-Null
function Invoke-CoverageJob {
    $name=$args[0]
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $journal="private/temporal_graph/pt_{0}_{1}.log" -f $name,$stamp
    $scriptPath="temporal_graph/$name.py"
    $params=@($args | Select-Object -Skip 1)
    & $python -u $scriptPath @params *> $journal
    $rc=$LASTEXITCODE
    Get-Content -LiteralPath $journal -Tail 3
    if ($rc -ne 0) {throw "Stopped at $name. See $journal"}
}
if ($Stage -in 'catalog','all') {
    if (!(Test-Path "$root/catalog_summary.json")) {Invoke-CoverageJob cover_catalog}
    if (!(Test-Path "$root/rolling/summary.json")) {Invoke-CoverageJob cover_roll}
}
if ($Stage -in 'amazon','all') {
    Invoke-CoverageJob cover_train FedDCSR:42 FairFRL:42
    foreach ($name in 'FedDCSR','FairFRL','SeqHCDR') {
        if (!(Test-Path "$root/$name/42/Movies_and_TV_replay.npz")) {Invoke-CoverageJob cover_reference $name}
        if ($name -ne 'SeqHCDR') {Invoke-CoverageJob cover_native $name}
    }
}
if ($Stage -in 'mbg','all') {
    if (!(Test-Path "$root/mbg/manifest.json")) {Invoke-CoverageJob cover_mbg_data}
    if (!(Test-Path "$root/mbg/local42/report.json") -or !(Test-Path "$root/mbg/federated42/report.json")) {
        Invoke-CoverageJob cover_mbg federated local
    }
    if (!(Test-Path "$root/mbg/dcsr/Games_test.npy")) {Invoke-CoverageJob cover_mbg_reference}
    if (!(Test-Path "$root/mbg/compare_ties_stat_dcsr_federated42_local42.json")) {
        Invoke-CoverageJob cover_mbg_stats stat dcsr federated42 local42
    }
}
if ($Stage -in 'heads','all') {
    Invoke-CoverageJob cover_null expanded douban
    Invoke-CoverageJob cover_panel douban expanded
    Invoke-CoverageJob cover_risk douban expanded
    Invoke-CoverageJob cover_slots expanded douban
    Invoke-CoverageJob cover_placebo
}
if ($Stage -in 'tables','all') {Invoke-CoverageJob cover_report}
