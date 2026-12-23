"""Aggregate saved ranks and score paired user resamples, including shared accounts."""
import csv,sys,json
from pathlib import Path
import numpy as np
from collections import defaultdict
export=Path('temporal_graph/transfer')
export.mkdir(exist_ok=True)
def metrics(r):return 100*np.column_stack((1/r,r<=10,(r<=10)/np.log2(1+r)))
def report(dataset):
    root=Path('private/temporal_graph')
    if dataset!='douban':root=root/dataset
    out=root/'transfer'
    dom=json.loads(Path(f'temporal_graph/{dataset}_direct.json').read_text())['domain_names']
    seeds=[42,2026,2027] if dataset=='douban' else [42]
    panels=[np.load(root/(d+'test.npz')) for d in dom]
    users,idx=np.unique(np.concatenate([p['users'] for p in panels]),return_inverse=True)
    ids=np.concatenate([np.full(len(p['users']),i) for i,p in enumerate(panels)])
    overlap=np.concatenate([p['overlap'] for p in panels])
    def by_domain(z,m=None):
        if m is None:m=np.ones(len(ids),bool)
        return np.array([z[m&(ids==i)].mean(0) for i in range(len(dom))])
    def macro(z):return by_domain(z).mean(0)
    db=defaultdict(list);runs=[]
    def log(tag,s,rs,val=None,best=None,scale=None,sec=None):
        z=metrics(np.concatenate(rs))
        db[tag].append(z)
        for d,q in zip(dom+['macro'],[*by_domain(z),macro(z)]):
            runs.append([tag,s,d,*q,val,best,scale,sec])
    def load(fn,logits=False):
        with np.load(fn) as f:
            a=[f[d] for d in dom]
            if logits:return [1+(t[:,1:]>t[:,:1]).sum(1) for t in a]
            return a
    ab=json.loads((out/'ablation.json').read_text())
    rd=json.loads((out/'readout.json').read_text())
    for k in ['order_weights','ablation','readout','sketch','catalog','orientation']:
        f=out/(k+('.csv' if k=='catalog' else '.json'))
        if f.exists():(export/(dataset+'_'+f.name)).write_bytes(f.read_bytes())
    for s in seeds:
        for k in ['stream','bagStream','localStream']+(['silent','permute','filters','twin','fedseq','utility'] if dataset=='douban' else []):
            tag=k+str(s)
            p=root/tag if (root/tag).exists() else out/tag
            if not (p/'done.json').exists():continue
            a=json.loads((p/'done.json').read_text())
            log(k,s,load(p/'test.npz',True),np.mean(a['valid'],0)[0],a['best'],sec=a['seconds'])
            if k=='utility':(export/(tag+'.json')).write_text(json.dumps(a['gain_weights']))
            if tag in rd:
                for extra,c in rd[tag].items():
                    log(k+'_'+extra,s,load(out/(tag+'_'+extra+'_ranks.npz')),np.mean(c['valid'],0)[0],scale=c['alpha'])
        for k,t in ab.items():
            c=t[str(s)]
            log('head_'+k,s,load(out/('audit'+str(s)+k+'.npz')),c['val'],scale=c['a'])
        if (out/'sketch.json').exists():
            for k,c in json.loads((out/'sketch.json').read_text())['stream'+str(s)].items():
                for m in ['real','wrong','fixed','fixedWrong']:
                    log('sketch_'+k+'_'+m,s,load(out/f'stream{s}_{k}_{m}.npz'),scale=.25 if m.startswith('fixed') else c['beta'])
        if (out/'catalog.csv').exists():
            for k in ['native','unordered','direction','clock','avg','benefit']:
                log('catalog_'+k,s,[np.load(out/f'catalog_{d}_{k}_{s}.npy') for d in dom])
    with (export/(dataset+'_runs.csv')).open('w',newline='') as f:
        csv.writer(f).writerows([['method','seed','domain','MRR','HR10','NDCG10','valMRR','epoch','alpha','seconds']]+runs)
    arr={k:np.mean(v,0) for k,v in db.items() if len(v)==len(seeds)}
    res={k:dict(macro=macro(v).tolist(),domains=by_domain(v).tolist(),shared=by_domain(v,overlap).mean(0).tolist(),by_seed=[macro(z).tolist() for z in db[k]]) for k,v in arr.items()}
    contrasts=[]
    for x,refs in [('stream',['silent','filters','permute']),('fedseq',['twin']),('utility',['twin','fedseq']),
         ('stream_direction',['stream','stream_unordered','head_last','head_arrows','silent_direction','bagStream_direction','permute_direction']),
         ('stream_clock',['stream_direction','head_dated','silent_clock','bagStream_clock']),
         ('stream_cross',['stream_cut','stream_clock']),('head_avg',['head_direction']),('head_benefit',['head_direction']),
         ('catalog_direction',['catalog_native','catalog_unordered']),('catalog_clock',['catalog_unordered','catalog_direction']),
         ('sketch_direction_real',['stream_direction','sketch_direction_wrong'])]:
        for y in refs:
            if x in arr and y in arr:contrasts.append((x,y))
    delta=np.stack([arr[x][:,0]-arr[y][:,0] for x,y in contrasts],1)
    rng=np.random.default_rng(719)
    results=[]
    for _ in range(50):
        w=np.array([np.bincount(rng.integers(len(users),size=len(users)),minlength=len(users)) for i in range(20)],float)[:,idx]
        for d in range(len(dom)):
            ix=ids==d;w[:,ix]/=w[:,ix].sum(1,keepdims=True)
        results.extend(w@delta/len(dom))
    ci=np.percentile(results,[2.5,97.5],axis=0).T
    diff={}
    for j,(x,y) in enumerate(contrasts):
        key=x+' vs '+y
        dz=delta[:,j]
        diff[key]=dict(mean=macro(dz),paired95=ci[j].tolist(),shared=by_domain(dz,overlap).mean(),single=by_domain(dz,~overlap).mean(),by_seed=[macro(i-z)[0] for i,z in zip(db[x],db[y])])
        if dataset=='douban':print(key,round(macro(dz),5),ci[j].round(4),round(diff[key]['shared'],4))
    (export/(dataset+'_summary.json')).write_text(json.dumps(dict(seeds=seeds,domains=dom,results=res,MRR_contrasts=diff),indent=1))
for name in (sys.argv[1:] or ['douban','shop','amazon3']):report(name)
