# Run from FedCDR-Compare with the historical caches from 8988153.
param([ValidateSet('static','panels','old','hold','short','audit','report')]$Stage='report',
      [string]$Python='..\FedHCDR复现\.venv\Scripts\python.exe')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PYTHONHASHSEED='42'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$logs='private/evidence/log'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
function Invoke-EvidenceJob([string]$File, [string[]]$Options=@()) {
    $name=[IO.Path]::GetFileNameWithoutExtension($File)
    $log=Join-Path $logs ("{0}_{1}.log" -f $name,(Get-Date -Format 'yyyyMMddHHmmssfff'))
    Write-Host $File $Options $log
    & $Python -u $File @Options *> $log
    if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 12; throw "Failed $File" }
}
function Invoke-EvidenceScores([string[]]$Tags) {
    foreach ($model in 'fit','gain','order','choice','mirror') {
        Invoke-EvidenceJob "temporal_graph/ev_$model.py" $Tags
    }
}
switch ($Stage) {
    'static' {
        $env:OMP_NUM_THREADS='3'; $env:MKL_NUM_THREADS='3'
        foreach ($arm in 'params','correct','swapped','local','cos','cos_swap') {
            Invoke-EvidenceJob 'ev_static.py' @($arm)
        }
        Invoke-EvidenceJob 'ev_static_report.py'
    }
    'panels' {
        Invoke-EvidenceJob 'temporal_graph/ev_amreturn.py'
        Invoke-EvidenceJob 'temporal_graph/ev_amreturn.py' @('panels')
        Invoke-EvidenceJob 'temporal_graph/ev_revisit.py'
        Invoke-EvidenceJob 'temporal_graph/ev_signals.py'
        Invoke-EvidenceJob 'temporal_graph/ev_signals.py' @('hold')
        Invoke-EvidenceJob 'temporal_graph/ev_transport.py'
    }
    'old' { Invoke-EvidenceScores @('a17','a18','return','d16','d17') }
    'hold' {
        if (!(Test-Path 'private/evidence/design.json')) { Invoke-EvidenceJob 'temporal_graph/ev_lock.py' }
        Invoke-EvidenceScores @('ar17','dr16','dr17')
    }
    'short' {
        Invoke-EvidenceJob 'temporal_graph/ev_short.py' @('frames')
        Invoke-EvidenceJob 'temporal_graph/ev_short.py' @('panels')
        Invoke-EvidenceJob 'temporal_graph/ev_short.py' @('graphs')
        Invoke-EvidenceJob 'temporal_graph/ev_online.py' @('old','short')
    }
    'audit' {
        foreach ($job in 'history','anchor','ranks','timeaudit','retention') {
            Invoke-EvidenceJob "temporal_graph/ev_$job.py"
        }
    }
    'report' {
        Invoke-EvidenceJob 'ev_static_report.py'
        Invoke-EvidenceJob 'temporal_graph/ev_report.py' @('choice','a17','a18','return','d16','d17','ar17','dr16','dr17')
        Invoke-EvidenceJob 'temporal_graph/ev_breakdown.py'
        Invoke-EvidenceJob 'temporal_graph/ev_export.py'
    }
}
