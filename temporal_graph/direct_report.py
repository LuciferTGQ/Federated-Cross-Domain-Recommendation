"""Export all direct runs. Cluster-resample shared IDs, pairing across seeds and domains."""
from sequence import *
import csv
from collections import defaultdict
sys.path.insert(0,'.')
from seq_itemcos import rank as item_rank
from combine import rank

name=out.name if amazon else 'shop' if shop else 'douban'
folder=Path('temporal_graph')
panels=[np.load(out/(d+'test.npz')) for d in dom]
users,index=np.unique(np.concatenate([z['users'] for z in panels]),return_inverse=True)
overlap=np.concatenate([z['overlap'] for z in panels])
di=np.concatenate([np.full(len(q['users']),i) for i,q in enumerate(panels)])
def metric(r):
    return np.column_stack((1/r,r<=10,(r<=10)/np.log2(1+r)))*100
def domain(z,mask=None):
    if mask is None:mask=np.ones(len(di),bool)
    return np.stack([z[(di==i)&mask].mean(0) for i in range(len(dom))])
def macro(z):return domain(z).mean(0)
def interval(diff):
    # Pair within user across domains; fixed training seeds, user sampling only.
    rng=np.random.default_rng(1729)
    mat=np.zeros((len(users),len(dom),2))
    np.add.at(mat[:,:,0],(index,di),diff[:,0])
    np.add.at(mat[:,:,1],(index,di),1.)
    samples=[]
    for _ in range(40):
        v=mat[rng.integers(len(users),size=(25,len(users)))].sum(1)
        samples.extend((v[:,:,0]/v[:,:,1]).mean(1))
    return np.percentile(samples,[2.5,97.5]).round(4).tolist()
models=defaultdict(dict)
rows=[]
def store(k,seed,arr,run=None,cfg=None,order=None):
    models[k][seed]=arr
    info={} if run is None else dict(epoch=run['best'],seconds=round(run['seconds'],2),
        process_peak_MB=round(run['peakMB']),val_raw_MRR=round(np.mean(run['valid'],axis=0)[0],5))
    if cfg:
        info.update(a=cfg['local_coeff'],b=cfg['cross_coeff'],val_graph=cfg['val_graph'],val_full=cfg['val_full'])
    if order:info.update(w=order['weight'],val_forward=max(order['curve']))
    for d,s in zip(dom+['macro'],[*domain(arr),macro(arr)]):
        rows.append(dict(model=k,seed=seed,domain=d,MRR=s[0],HR10=s[1],NDCG10=s[2],**info))
def scores(path):
    with np.load(path) as z:return metric(np.concatenate(rank([z[d] for d in dom])))
for path in sorted(out.glob('*/done.json')):
    r=json.loads(path.read_text())
    if 'method' not in r or not (path.parent/'reverse.npz').exists():continue
    tag=r['method']
    if tag in ('pool','local','fed','dual','personal','isolated','noedge'):continue
    p=path.parent;seed=r['seed']
    for part,ext in [('test',''),('reverse','_reversed')]:
        store(tag+ext,seed,scores(p/(part+'.npz')),r)
    if (p/'combo.json').exists():
        cfg=json.loads((p/'combo.json').read_text())
        for ext in ('graph','aligned','shuffled','reverse'):
            with np.load(p/(ext+'-ranks.npz')) as z:
                store(tag+'_'+ext,seed,metric(np.concatenate([z[d] for d in dom])),r,cfg)
        if (p/'ordered.json').exists():
            order=json.loads((p/'ordered.json').read_text())
            with np.load(p/'ordered.npz') as z:
                for key in ('forward','backward','reverse'):
                    store(tag+'_order_'+key,seed,metric(np.concatenate([z[key+d] for d in dom])),r,cfg,order)
for k in ['local','fed','pool']:
    for seed in (42,2026,2027):
        p=out/(k+str(seed))
        if (p/'test.npz').exists():
            store(k,seed,scores(p/'test.npz'))
            with np.load(p/'graph-ranks.npz') as z:store(k+'_graph',seed,metric(np.concatenate([z[d] for d in dom])))
if not amazon:
    ref=Path('private/shop-runs' if shop else 'private/daily')
    for tag in ('FedDCSR','LocalDCSR','FairFRL','FedContrastVAE'):
        for seed in ([42] if shop else [42,2026,2027]):
            p=ref/(tag+('' if seed==42 else '-'+str(seed)))/'src'
            store(tag,seed,metric(np.concatenate([np.load(p/(d+'-test.npy')).ravel() for d in dom])))
store('itemcos',0,metric(np.concatenate([item_rank(root/d,i) for i,d in enumerate(dom)])))
with (folder/(name+'_runs.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader();w.writerows(rows)
def show(a):return a.round(5).tolist()
report=dict(domain_names=dom,metrics=['MRR','HR10','NDCG10'],scale='%',test_rows=len(di),
    unique_users=len(users),overlap_rows=int(overlap.sum()),results={},MRR_contrasts={})
for k,series in models.items():
    a=np.mean(list(series.values()),0)
    report['results'][k]=dict(seeds=sorted(series),macro=show(macro(a)),domain=show(domain(a)),shared=show(domain(a,overlap).mean(0)),single=show(domain(a,~overlap).mean(0)))
    if '_' not in k or k in ('direct_graph','direct_aligned','direct_order_forward','seqMix_graph','local_graph','localH_graph'):
        print(k,len(series),macro(a).round(3),domain(a)[:,0].round(3))
for x,ref in [
    ('direct',['mean','direct_reversed','localH','params']),
    ('direct_aligned',['direct_graph','direct_reverse','direct_shuffled','localH_graph','mean_aligned','local_graph','FedDCSR']),
    ('direct_order_forward',['direct_aligned','direct_order_backward']),
    ('seqMix',['mean','idMix','localMix']),
    ('lastH',['bagStream','lastH_reversed','stream','FedDCSR']),
    ('stream',['stream_reversed','bagStream','flatStream','localStream','plainStream','seqMix','FedDCSR','local_graph','direct_aligned','itemcos'])]:
    for y in ref:
        keys=sorted(set(models[x])&set(models[y]))
        if y=='itemcos':keys=sorted(models[x])
        if not keys:continue
        delta=np.stack([models[x][s]-models[y][0 if y=='itemcos' else s] for s in keys])
        a=delta.mean(0)
        lohi=interval(a)
        report['MRR_contrasts'][x+' minus '+y]=dict(seeds=keys,by_seed=[round(macro(q)[0],5) for q in delta],
            mean=round(macro(a)[0],5),domain=show(domain(a)[:,0]),paired_user_95=lohi)
        if x=='stream':print(y,round(macro(a)[0],3),lohi)
(folder/(name+'_direct.json')).write_text(json.dumps(report,indent=1))
