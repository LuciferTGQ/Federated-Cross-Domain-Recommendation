# Run in FedCDR-Compare. Requires the existing daily and expanded temporal caches.
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'  # The graph module's legacy daily reader. Expanded has its own explicit loader.
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:FLOW_DEVICE='cuda'
function Invoke-TemporalStudy {
    & '..\FedHCDR复现\.venv\Scripts\python.exe' -u @args
    if ($LASTEXITCODE -ne 0) { throw "Failed $args" }
}
$seeds='42,2026,2027'
Invoke-TemporalStudy temporal_graph/relation_edges.py douban expanded
Invoke-TemporalStudy temporal_graph/relation_prior.py
Invoke-TemporalStudy temporal_graph/relation_diagnostic.py douban expanded
Invoke-TemporalStudy temporal_graph/relation_backbone.py 42 recent stream recent_silent
Invoke-TemporalStudy temporal_graph/relation_backbone.py '2026,2027' recent_silent
Invoke-TemporalStudy temporal_graph/relation_model.py expanded 42 own_silent
Invoke-TemporalStudy temporal_graph/relation_model.py douban $seeds own_silent linked_silent shuffled_silent
Invoke-TemporalStudy temporal_graph/relation_forward.py douban expanded
Invoke-TemporalStudy temporal_graph/relation_distill.py douban $seeds distill scramble uniform
Invoke-TemporalStudy temporal_graph/relation_eval.py expanded 42 recent stream 'recent_silent+' 'own_silent+'
Invoke-TemporalStudy temporal_graph/relation_eval.py expanded '2026,2027' recent_silent
Invoke-TemporalStudy temporal_graph/relation_eval.py douban $seeds recent 'recent_silent+' 'own_silent+' linked_silent shuffled_silent distill scramble uniform
Invoke-TemporalStudy temporal_graph/relation_rolling.py expanded 42 recent stream recent_silent own_silent
Invoke-TemporalStudy temporal_graph/relation_rolling.py expanded '2026,2027' recent_silent
Invoke-TemporalStudy temporal_graph/relation_rolling.py douban $seeds recent recent_silent own_silent linked_silent shuffled_silent distill scramble uniform
Invoke-TemporalStudy temporal_graph/relation_rolling.py douban $seeds 'recent_silent+'
Invoke-TemporalStudy temporal_graph/relation_rolling.py expanded $seeds 'recent_silent+'
Invoke-TemporalStudy temporal_graph/relation_rolling.py douban $seeds 'recent_silent++'
Invoke-TemporalStudy temporal_graph/relation_rolling.py expanded $seeds 'recent_silent++'
foreach ($tag in @('douban','expanded')) { Invoke-TemporalStudy temporal_graph/relation_rolling.py $tag $seeds 'recent_silent:pooled' }
Invoke-TemporalStudy temporal_graph/relation_top.py expanded 42 recent_silent
Invoke-TemporalStudy temporal_graph/relation_top.py douban $seeds recent_silent own_silent
Invoke-TemporalStudy temporal_graph/relation_geometry.py expanded 42 recent recent_silent own_silent
Invoke-TemporalStudy temporal_graph/relation_geometry.py douban $seeds recent recent_silent own_silent linked_silent shuffled_silent distill scramble uniform
Invoke-TemporalStudy temporal_graph/relation_recency.py douban 42
foreach ($seed in @(42,2026,2027)) { Invoke-TemporalStudy temporal_graph/relation_recency.py expanded $seed }
Invoke-TemporalStudy temporal_graph/relation_nulls.py douban $seeds
Invoke-TemporalStudy temporal_graph/relation_nulls.py expanded $seeds
Invoke-TemporalStudy temporal_graph/relation_segments.py douban expanded
Invoke-TemporalStudy temporal_graph/relation_report.py douban expanded
