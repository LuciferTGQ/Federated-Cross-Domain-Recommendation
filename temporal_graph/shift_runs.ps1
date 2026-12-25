# Start in FedCDR-Compare after temporal_graph/pt_runs.ps1, with private daily checkpoints.
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:REFERENCE_CUDA='1'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
function Invoke-TemporalStudy {
    $name=[System.IO.Path]::GetFileNameWithoutExtension($args[0])
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
    $journal="private/temporal_graph/pt_${name}_${stamp}.log"
    & '..\FedHCDR复现\.venv\Scripts\python.exe' -u @args *> $journal
    $rc=$LASTEXITCODE
    Get-Content -LiteralPath $journal -Tail 3
    if ($rc -ne 0) {throw "Stopped at $name. See $journal"}
}
$jobs=@('douban:42','expanded:42','douban:2026','douban:2027','expanded:2026','expanded:2027')
Invoke-TemporalStudy temporal_graph/shift_cache.py @jobs
Invoke-TemporalStudy temporal_graph/shift_drift.py douban expanded
Invoke-TemporalStudy temporal_graph/shift_style.py douban expanded
Invoke-TemporalStudy temporal_graph/shift_fit.py @jobs
Invoke-TemporalStudy temporal_graph/shift_residual.py @jobs
Invoke-TemporalStudy temporal_graph/shift_peers.py douban expanded
Invoke-TemporalStudy temporal_graph/shift_gate.py @jobs
foreach ($family in @('policy','residual','peer')) {
    Invoke-TemporalStudy temporal_graph/shift_results.py $family
}
foreach ($method in @('FedDCSR','FairFRL','LocalDCSR')) {
    Invoke-TemporalStudy temporal_graph/shift_reference.py $method
}
Invoke-TemporalStudy temporal_graph/shift_matched.py
