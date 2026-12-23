"""Publish aggregate scores only. No identifiers or per-user predictions."""
import csv,json
from pathlib import Path
folder=Path(__file__).resolve().parent
with (folder/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['dataset','model','scope','n_seeds','MRR_pct','HR10_pct','NDCG10_pct'])
    for name in ['douban','shop']:
        a=json.loads((folder/(name+'.json')).read_text())
        for k,x in a['results'].items():
            n=len(x['by_seed'])
            def emit(label,row):
                w.writerow([name,k,label,n]+[round(q,6) for q in row])
            for key in ('mean','overlap','single'):emit(key,x[key])
            for label,v in zip(a['domains'],x['domains']):emit(label,v)
            if k not in ['itemcos','graph_only']:
                for seed,v in zip(a['seeds'],x['by_seed']):emit('seed'+str(seed),v)
        print(name)
        for k in ('dual_full','dual_graph','dual_reverse','dual_no_comm','fed_full','local_graph','pool_graph','dual_match_fed','dual_match_noedge','dual_recent'):
            z=a['results'][k]
            print(k,*[round(b,3) for b in z['mean']],'/',' '.join('%.3f'%v[0] for v in z['by_seed']))
        for k in ['fed','dual','isolated']:
            runs=[a['runs'][k+str(t)] for t in a['seeds']]
            print(k,'seconds',sum(x['seconds'] for x in runs),'peakMB',max(x['peakMB'] for x in runs),'coeffs',[(x['local_coeff'],x['cross_coeff']) for x in runs])
