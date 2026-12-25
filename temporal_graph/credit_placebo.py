"""Recipient permutation, with all local gates and source weights frozen.
Keep source support and target length comparable. This is an inference diagnostic only.
"""
from credit_policy import *
from cover_placebo import sparse,votes
dest=root/'placebo'
N=99
def setup(t,d,j):
    if t=='amazon':
        yr=origins[t][j];z=load(yr,d)
        rows=z['row'][z['y']>=0]
        x=z['x'][rows]
        files=[Path('private/renew/votes')/str(yr)/d/(str(k)+'_real.npz') for k in range(2)]
        a=np.stack([np.load(f)['active'] for f in files],1)
    else:
        name=d+str(j)
        a=np.load(pool/t/name/'real.npz')['act'].astype(bool)
        files=[source/'rich'/t/name/(str(k)+'_real.npz') for k in range(2)]
        x=np.load(source/t/name/'q.npz')['x']
    src=[];blocks=[]
    for k,f in enumerate(files):
        m=sparse(f,a[:,k]);src.append(m)
        L=(x<len(m[2])).sum(1)
        assert L.min()>0
        g=(np.floor(np.log2(L)).astype('i')*2)+(m[1]>0)
        blocks.append([np.flatnonzero(a[:,k]&(g==b)) for b in np.unique(g[a[:,k]])])
    return src,blocks
def run(t,d,j,rng):
    f=dest/f'{t}_{d}_{j}.npz'
    if f.exists():return np.load(f)['values']
    src,blocks=setup(t,d,j)
    panels=[get(t,d,s,j) for s in runs(t)]
    past=[get(t,d,s,j-1) for s in runs(t)]
    policy=[rule(v) for v in past]
    recent=[strength(gains(v,True)) for v in past]
    gains_all=[]
    for rep in range(N+1):
        donors=[]
        for sets in blocks:
            a=np.arange(len(panels[0].uid))
            if rep:
                for ix in sets:a[ix]=rng.permutation(ix)
            donors.append(a)
        scores=[]
        for i,p in enumerate(panels):
            x=np.stack([votes(src[k],donors[k][p.ix],p.col) for k in range(2)],axis=2)*p.gate[:,None,:]
            if not rep:assert np.allclose(x,p.A,atol=2.e-6)
            z=x.sum(2)
            o=p.base.copy();o[p.ix]=rank(p.z+z,p.col,p.y)
            a,b,prob,*_=policy[i]
            A,B=recent[i][:2]
            rr=[o,locked(p,z,z),deploy(p,x@A,x@B),locked(p,x@a,x@b,prob<.95)]
            scores.append([(metrics(r[p.ix])-metrics(p.base[p.ix])).sum(0)/len(o) for r in rr])
        gains_all.append(np.mean(scores,0))
    result=np.stack(gains_all)
    np.savez(f,values=result)
    print(t,d,j,'complete',flush=True)
    return result
def summarize(tags,dest,arms,run):
    dest.mkdir(exist_ok=True)
    for t in tags:
        rows=[]
        for j in [4,5]:
            rec={d:run(t,d,j,np.random.default_rng(885+20*j+di)) for di,d in enumerate(clients[t])}
            rec['macro']=np.mean(list(rec.values()),0)
            for d,x in rec.items():
                for i,arm in enumerate(arms):
                    for k,m in enumerate(('MRR','HR','NDCG')):
                        value=x[0,i,k];ctrl=x[1:,i,k]
                        rows.append([t,j,d,arm,m,value,ctrl.mean(),*np.percentile(ctrl,[2.5,97.5]),int(sum(ctrl>=value-1.e-10)),N])
        write(dest,t,'data period target arm metric lift mismatch_mean q025 q975 ge draws',rows)
if __name__=='__main__':summarize(sys.argv[1:] or list(clients),dest,('long','lock','recent_split','conditional'),run)
