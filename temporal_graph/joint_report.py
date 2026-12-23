"""Only ranks are read. The unit for bootstrap resampling is the shared account."""
import numpy as np,json,csv
from pathlib import Path
import os
from collections import defaultdict
dataset=os.environ.get('SEQ_CORPUS','douban')
root=Path('private/temporal_graph')
if dataset!='douban':root=root/dataset
folder=root/'joint'
out=Path('temporal_graph/joint_results')
out.mkdir(exist_ok=True)
dom=json.loads(Path(f'temporal_graph/{dataset}_direct.json').read_text())['domain_names']
files=[np.load(root/(d+'test.npz')) for d in dom]
uid,idx=np.unique(np.concatenate([z['users'] for z in files]),return_inverse=True)
di=np.concatenate([np.full(len(z['users']),i) for i,z in enumerate(files)])
overlap=np.concatenate([z['overlap'] for z in files])
def metrics(r):
    return np.column_stack((1/r,r<=10,(r<=10)/np.log2(1+r)))*100
def macro(z,mask=None):
    if mask is None:mask=np.ones(len(z),bool)
    return np.stack([z[(di==i)&mask].mean(0) for i in range(len(dom))])
runs=[]
meta={}
values=defaultdict(dict)
def store(k,s,r,info=None):
    z=metrics(r)
    values[k][s]=z
    for d,v in zip(dom+['macro'],[*macro(z),macro(z).mean(0)]):
        extra=[] if info is None else [info['best'],np.mean(info['valid'],0)[0],info['seconds'],info['peakMB']]
        runs.append([k,s,d,*v,*extra])
for f in sorted(folder.glob('*/done.json')):
    r=json.loads(f.read_text())
    k=r['method'];s=r['seed'];meta[f.parent.name]=r
    for tag in ['real','cut','wrong','sym','flip']:
        if tag not in r:continue
        with np.load(f.parent/(tag+'.npz')) as z:
            for prefix in ['','full']:
                name=(prefix+'_' if prefix else '')+k+('' if tag=='real' else '_'+tag)
                store(name,s,np.concatenate([z[prefix+d] for d in dom]),r)
for seed in [42,2026,2027]:
    d=root/'transfer'
    if not (d/f'audit{seed}direction.npz').exists():continue
    previous=d/f'silent{seed}_direction_ranks.npz'
    if previous.exists():
        with np.load(previous) as z:store('old_silent',seed,np.concatenate([z[m] for m in dom]))
    for k in ['direction','clock']:
        with np.load(d/f'audit{seed}{k}.npz') as z:
            store('old_'+k,seed,np.concatenate([z[m] for m in dom]))
        store('full_old_'+k,seed,np.concatenate([np.load(d/f'catalog_{m}_{k}_{seed}.npy') for m in dom]))
    with np.load(root/f'stream{seed}'/'test.npz') as z:
        store('old_stream',seed,np.concatenate([1+(z[m][:,1:]>z[m][:,:1]).sum(1) for m in dom]))
with (out/f'{dataset}.csv').open('w',newline='') as f:
    csv.writer(f).writerows([['method','seed','domain','MRR','HR10','NDCG10','round','valMRR','seconds','peakMB']]+runs)
summary={}
for k,series in values.items():
    a=np.mean(list(series.values()),0)
    summary[k]=dict(seeds=sorted(series),macro=macro(a).mean(0).tolist(),domains=macro(a).tolist(),overlap=macro(a,overlap).mean(0).tolist(),single=macro(a,~overlap).mean(0).tolist())
    if '_' not in k:print(k,len(series),np.round(summary[k]['macro'],4),macro(a)[:,0].round(3),flush=True)
comparisons={}
diff=[]
pairs=[]
for x,refs in [('fine',['anchor','old_silent','old_direction','fine_flip','fine_sym']),('fineBridge',['fine','old_silent','old_direction','fineBridge_cut','fineBridge_wrong','bridge','fineBridgeWrong']),('anchor',['anchorBag','old_direction','old_stream','anchor_flip','anchor_sym','anchorZero']),
 ('bridge',['bridgeWrong','bridge_cut','bridge_wrong','anchor']),('map',['mapWrong','map_cut','map_wrong','anchor']),
 ('time',['anchor','old_clock','timeBag','timeZero','time_flip','time_sym','old_stream']),
 ('trust',['anchor','bridge','trustWrong','trust_cut','trust_wrong']),('steady',['anchor','old_direction','anchorBag']),('steadyBridge',['steady','steadyBridge_cut','steadyBridge_wrong','steadyBridgeWrong','old_direction']),('timeBridge',['time','timeBridgeWrong','timeBridge_cut','timeBridge_wrong','old_clock']),
 ('timeMap',['time','timeMapWrong','timeMap_cut','timeMap_wrong','old_clock'])]:
    for y in refs:
        for prefix in ['','full_']:
            a,b=prefix+x,prefix+y
            ids=sorted(set(values.get(a,{}))&set(values.get(b,{})))
            if not ids:continue
            z=np.stack([values[a][s][:,0]-values[b][s][:,0] for s in ids])
            d=z.mean(0)
            pairs.append(a+' minus '+b);diff.append(d)
            comparisons[pairs[-1]]=dict(seeds=ids,by_seed=[macro(t).mean() for t in z],mean=macro(d).mean(),domains=macro(d).tolist(),overlap=macro(d,overlap).mean(),single=macro(d,~overlap).mean())
if diff:
    delta=np.stack(diff,1);rng=np.random.default_rng(719)
    boot=[]
    for _ in range(50):
        w=np.array([np.bincount(rng.integers(len(uid),size=len(uid)),minlength=len(uid)) for i in range(20)],float)[:,idx]
        for i in range(len(dom)):
            a=di==i;w[:,a]/=w[:,a].sum(1,keepdims=True)
        boot.extend(w@delta/len(dom))
    for k,v in zip(pairs,np.percentile(boot,[2.5,97.5],axis=0).T):
        comparisons[k]['CI95']=v.tolist()
(out/f'{dataset}.json').write_text(json.dumps(dict(domains=dom,results=summary,MRR_contrasts=comparisons,metadata=meta),indent=1))
