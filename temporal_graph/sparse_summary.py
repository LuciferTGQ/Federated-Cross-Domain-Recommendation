"""Paired, account-level estimates for one target domain; same held-out users at each budget."""
import json,sys,csv,hashlib
import numpy as np
from pathlib import Path
from collections import defaultdict
seeds=[42,2026,2027]
def metrics(r):
    return 100*np.stack([1/r,r<=10,(r<=10)/np.log2(1+r)],-1)
def CI(x):
    rng=np.random.default_rng(202603)
    return np.percentile(np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(20)]),[2.5,97.5]).tolist()
def summarize(d,configs):
    root=Path('private/temporal_graph/sparse')/d
    archive=Path('temporal_graph/sparse_results');archive.mkdir(exist_ok=True)
    warm=np.logical_and.reduce([np.load(root/k/'test.npz')['warm'] for k in configs])
    ref=np.load(root/configs[0]/'test.npz')
    aligned=ref['overlap']
    report={'dataset':'Douban','target':d,'seeds':seeds,'metrics':['MRR','HR@10','NDCG@10'],'common_warm_overlap':int((aligned&warm).sum()),'sizes':{},'results':{},'diff':{},'checkpoints':{}}
    sha={}
    for part in ['valid','test']:
        for key in ['data.txt','neg.npy']:
            f=Path('private/douban-seq')/d/(part+'_'+key)
            sha[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    report['split_hashes']=sha
    rows=[];effects=defaultdict(dict)
    for cfg in configs:
        p=root/cfg
        meta=json.loads((p/'counts.json').read_text())
        report['sizes'][cfg]=meta
        db=defaultdict(dict)
        test=np.load(p/'test.npz')
        assert all(np.array_equal(test[k],ref[k]) for k in ('idx','overlap','count'))
        for f in sorted(p.glob('*/done.json')):
            info=json.loads(f.read_text())
            method,s=info['method'],info['seed']
            report['checkpoints'][cfg+'/'+f.parent.name]=info
            for fn in sorted(f.parent.glob('test*.npz')):
                suffix=fn.stem[4:]
                tag=method+('' if suffix=='own' else '_'+suffix)
                with np.load(fn) as data:
                    for key in ['sample','full']:
                        m=metrics(data[key])
                        name=('full_' if key=='full' else '')+tag
                        db[name][s]=m
                        v=info.get('valid'+suffix,[None])[0]
                        rows.append([d,cfg,name,s,info['best'],info['seconds'],v,*m[aligned].mean(0),*m.mean(0),*m[warm&aligned].mean(0)])
        results=report['results'][cfg]={}
        measures=report['diff'][cfg]={}
        groups=dict(overlap=aligned,all=np.ones(len(test['idx']),bool),warm=warm&aligned,single=~aligned,one=test['count']==1,two=test['count']==2)
        for method,series in db.items():
            m=np.mean(list(series.values()),0)
            results[method]=dict(seeds=sorted(series),**{k:m[mask].mean(0).tolist() for k,mask in groups.items()})
        pairs=[('bridge','local'),('bridge','wrong'),('bridge','bridge_cut'),('bridge','bridge_wrong'),('local','localBag'),('personal','local'),('personal','bridge'),('personal','white'),('personal','personal_cut'),('personal','personal_wrong'),('personal','wrongPersonal'),('white','bridge'),('personal','localBag')]
        pairs.extend([('bridgeBag','localBag'),('bridgeBag','wrongBag'),('bridge','bridgeBag'),('bridgeBag','bridgeBag_wrong')])
        pairs.extend([('local_fixedreal','local'),('local_fixedreal','local_fixedwrong')])
        for a in ['bridge','personal']:
            pairs.extend([(a+'_roll','local_roll'),(a+'_fresh','local_roll'),(a+'_fresh',a+'_roll'),(a+'_fresh',a+'_swapped')])
        for a,b in pairs:
            for prefix in ['','full_']:
                x,y=prefix+a,prefix+b
                if x not in db or y not in db:continue
                ss=sorted(set(db[x])&set(db[y]))
                ds=np.stack([db[x][s]-db[y][s] for s in ss])
                avg=ds.mean(0)
                z=avg[aligned,0]
                key=x+' minus '+y
                measures[key]=dict(seeds=ss,seedMRR=ds[:,aligned,0].mean(1).tolist(),paired95=CI(z),**{k:avg[mask].mean(0).tolist() for k,mask in groups.items()})
                if ss==seeds:effects[key][cfg]=z
        print(cfg,'|',*(k+' '+str(np.round(q['overlap'],3)) for k,q in results.items() if k in ['local','bridge','personal','wrong','white','localBag']),flush=True)
    report['budget_interaction']={}
    for k,effect in effects.items():
        if configs[-1] in effect:
            for x in configs[:-1]:
                if x in effect:
                    z=effect[x]-effect[configs[-1]]
                    report['budget_interaction'][k+' '+x+' vs '+configs[-1]]=dict(avg=z.mean(),paired95=CI(z))
    path=archive/(d+'_'+configs[0])
    path.with_suffix('.json').write_text(json.dumps(report,indent=1))
    with path.with_suffix('.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['domain','level','method','seed','round','seconds','validOverlapMRR','MRR','HR10','NDCG10','allMRR','allHR10','allNDCG10','warmMRR','warmHR10','warmNDCG10']]+rows)
if __name__=='__main__':summarize(sys.argv[1],sys.argv[2].split(','))
