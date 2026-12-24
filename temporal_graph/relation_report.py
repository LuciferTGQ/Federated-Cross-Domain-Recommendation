"""Export macro/target scores and cluster-paired CIs without account IDs."""
from pathlib import Path
from collections import defaultdict
import json,csv,sys
from sparse_summary import metrics
import numpy as np
pub=Path('temporal_graph/relations')
def estimate(pairs,ids,mask):
    # Reuse one set of bootstrap counts across every comparison.
    allids=np.unique(np.concatenate([u[m] for u,m in zip(ids,mask)]))
    N=len(allids)
    if not pairs:return {}
    mats=[]
    for ix,(u,m) in enumerate(zip(ids,mask)):
        k=np.searchsorted(allids,u[m])
        z=np.concatenate([x[ix][:,m]-y[ix][:,m] for x,y in pairs.values()],0)
        a=np.zeros((N,1+len(z)),'f')
        a[k,0]=1;a[k,1:]=z.T
        mats.append(a)
    X=np.hstack(mats)
    def avg(t):
        t=t.reshape(len(t),3,-1)
        return (t[:,:,1:]/t[:,:,:1]).mean(1).reshape(len(t),len(pairs),2)
    rng=np.random.default_rng(57383)
    outputs=[]
    for i in range(20):
        z=rng.integers(N,size=(100,N))
        freq=np.bincount((z+np.arange(100)[:,None]*N).ravel(),minlength=100*N).reshape(100,N)
        outputs.append(avg(freq.astype('f')@X))
    limits=np.percentile(np.concatenate(outputs),[2.5,97.5],axis=0)
    vals=np.stack([avg(X.sum(0,keepdims=True,dtype='d'))[0],*limits],-1)
    return dict(zip(pairs,vals.tolist()))
def summary(dataset):
    tab=[];scores={};deltas={};extra={}
    views=('rolling','forward','pooled','joint')
    factorial={}
    for view in ('fixed',*views):
        roll=view!='fixed'
        items=defaultdict(dict)
        for f in pub.glob(dataset+'_*.json'):
            suff=f.stem.rsplit('_',1)[-1]
            if (suff if suff in views else 'fixed')!=view:continue
            m=json.loads(f.read_text())
            if 'macro' not in m:continue
            mode=m['mode'];s=m['seed']
            ds=list(next(iter(m['test'].values())))
            with np.load(Path('private/relations')/dataset/f'{mode}_{s}'/(view+'.npz' if roll else 'ranks.npz')) as z:
                ids=[z[d+'/uid'] for d in ds];overlap=[z[d+'/overlap'] for d in ds]
                for q,v in m['test'].items():
                    name=mode+'.'+q
                    items[name][s]=[z[d+'/'+q] for d in ds]
                    for k,t in list(v.items())+[('macro',m['macro'][q])]:
                        tab.append([view,k,mode,q,s,*np.round(np.ravel(t),7)])
        if not items:continue
        bank={};pre={'rolling':'roll.','forward':'forward.','joint':'joint.','pooled':'pooled.','fixed':''}[view]
        for name,results in items.items():
            seeds=sorted(results)
            x=[np.stack([100./results[s][i] for s in seeds]) for i in range(3)]
            bank[name]=x
            if name=='recent_silent.real' and roll:
                factorial[view]=(seeds,x,ids)
            avg=np.mean([a.mean(-1) for a in x],0)
            scores[pre+name]=dict(seeds=seeds,perSeed=avg.tolist(),mean=avg.mean(0).tolist(),
                    domains={d:y.mean((0,2)).tolist() for d,y in zip(ds,x)},
                    aligned=np.mean([a[:,:,ok].mean((0,2)) for a,ok in zip(x,overlap)],0).tolist())
        extra[pre+'counts']={d:[len(t),int(t.sum())] for d,t in zip(ds,overlap)}
        pairs=[]
        if roll:
            for a,b in [('own_silent','recent_silent'),('linked_silent','own_silent'),('linked_silent','shuffled_silent'),('recent','recent_silent'),('recent','stream'),('distill','own_silent'),('distill','uniform'),('distill','scramble'),('distill','recent_silent')]:
                pairs.append((a+'.local',b+'.local'))
            for m in set(q.split('.')[0] for q in items):
                for a,b in [('real','wrong'),('real','cut'),('real','local'),('real','time'),('real','stat'),('uniform','local'),('uniform','uniform_wrong'),('local','time'),('stat','time'),('stat','stat_wrong')]:
                    pairs.append((m+'.'+a,m+'.'+b))
        else:
            for a,b in [('recent','stream'),('recent','recent_silent'),('own_silent','recent_silent'),('linked_silent','own_silent'),('linked_silent','shuffled_silent'),('linked_silent','recent'),('own','own_silent'),('distill','own_silent'),('distill','uniform'),('distill','scramble'),('distill','recent_silent')]:
                for k in ['raw','direction','fixed']:pairs.append((a+'.'+k,b+'.'+k))
            for m in set(q.split('.')[0] for q in items):
                for k in ['ridge','lift','ridge_unit','lift_unit']:
                    for v in ['direction',k+'_wrong']:pairs.append((m+'.'+k,m+'.'+v))
        effects={}
        for a,b in pairs:
            if a not in bank or b not in bank:continue
            seeds=sorted(set(items[a])&set(items[b]))
            if not seeds:continue
            arrays=[[np.mean([100/items[k][s][i] for s in seeds],0) for i in range(3)] for k in [a,b]]
            # Compute both protocols jointly, retaining each account's repeated roles.
            diffs=np.array([np.mean([(100/items[a][s][i]-100/items[b][s][i]).mean(1) for i in range(3)],0) for s in seeds])
            rec=dict(seeds=seeds,perSeed=diffs.tolist())
            key=pre+a+' - '+b
            deltas[key]=rec;effects[key]=arrays
        for group,mask in [('all',[np.ones_like(t) for t in overlap]),('aligned',overlap)]:
            for key,val in estimate(effects,ids,mask).items():deltas[key][group]=val
    if set(factorial)==set(views):
        seeds,_,ids=factorial['joint']
        for ss,_,uu in factorial.values():
            assert seeds==ss and all(np.array_equal(a,b) for a,b in zip(ids,uu))
        cells={k:[x.mean(0) for x in vals] for k,(_,vals,_) in factorial.items()}
        contrasts={a+' - '+b:(cells[a],cells[b]) for a,b in [
            ('joint','pooled'),('forward','rolling'),('joint','forward'),('pooled','rolling')]}
        extra['factorial']=dict(seeds=seeds,delta=estimate(contrasts,ids,[np.ones(len(u),bool) for u in ids]))
    with (pub/(dataset+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['graph','domain','encoder','score','seed','sampled_MRR','sampled_HR10','sampled_NDCG10','full_MRR','full_HR10','full_NDCG10'])
        writer.writerows(sorted(tab))
    top={}
    for f in sorted(pub.glob(dataset+'_*_top.json')):
        m=json.loads(f.read_text())
        for part in ['validation','test']:
            for k,v in m[part].items():
                top.setdefault(m['mode']+'.'+part+'.'+k,[]).append(np.mean(list(v.values()),0))
    extra['top']={k:np.mean(v,0).tolist() for k,v in top.items()}
    (pub/(dataset+'_summary.json')).write_text(json.dumps(dict(scores=scores,deltas=deltas,**extra),indent=1))
    print(dataset,len(tab),len(deltas),flush=True)
if __name__=='__main__':
    for dataset in sys.argv[1:]:summary(dataset)
