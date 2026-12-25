# From FedCDR-Compare in an independent working copy, after temporal_graph/relation_runs.ps1.
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
function Invoke-PersonalTransfer {
    $file = [System.IO.Path]::GetFileNameWithoutExtension($args[0])
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $journal = "private/temporal_graph/${file}_${stamp}.log"
    & '..\FedHCDR复现\.venv\Scripts\python.exe' -u @args *> $journal
    $rc = $LASTEXITCODE
    Get-Content -LiteralPath $journal -Tail 3
    if ($rc -ne 0) { throw "Stopped at $file ($rc), see $journal" }
}
$jobs = @('douban:42','expanded:42','douban:2026','douban:2027','expanded:2026','expanded:2027')
Invoke-PersonalTransfer temporal_graph/pt_pressure.py douban expanded
Invoke-PersonalTransfer temporal_graph/pt_signals.py douban expanded
Invoke-PersonalTransfer temporal_graph/pt_train.py @jobs
Invoke-PersonalTransfer temporal_graph/pt_later.py expanded douban
Invoke-PersonalTransfer temporal_graph/pt_checkyear.py douban expanded
Invoke-PersonalTransfer temporal_graph/pt_fed.py @jobs
Invoke-PersonalTransfer temporal_graph/pt_annual.py douban expanded
Invoke-PersonalTransfer temporal_graph/pt_rich.py douban expanded
Invoke-PersonalTransfer temporal_graph/pt_trust.py @jobs
Invoke-PersonalTransfer temporal_graph/pt_anchor.py @jobs
$short = @($jobs | ForEach-Object { $_ + ':short' })
Invoke-PersonalTransfer temporal_graph/pt_anchor.py @short
Invoke-PersonalTransfer temporal_graph/pt_counter.py douban expanded
Invoke-PersonalTransfer temporal_graph/pt_report.py douban expanded
Invoke-PersonalTransfer temporal_graph/pt_matched.py douban expanded
