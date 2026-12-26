"""Activity-only controls. Match top switches, admission and discounted tail
intervention cost using legal random blocks, without looking at outcomes.
"""
import numpy as np,json,sys
from types import SimpleNamespace as NS
from scipy.special import expit
from collections import defaultdict
import rank_data as rd,rank_path as rp
from rank_peer import uncertainty
from rank_experiment import home
from sparse_summary import metrics
from credit_model import write
from trust_confirm import logits

out=rd.root/'burden'
def exposure(p,E,use):
    # Equal local/transferred prefix sets split the permutation into disjoint
    # intervals. Use the entire transfer order, or the local order, inside each.
    diff=np.maximum.accumulate(E.order,1)[:,:-1]>=rp.levels[:-1]
    group=(~diff).cumsum(1)
    first=(group==0)&diff
    ten=(group==group[:,9,None])&diff&diff[:,9,None]&~first
    other=diff&~(first|ten)
    cost=rp.value[None,:]
    arm=(p.gate[:,0]>0).astype(int)+2*(p.gate[:,1]>0)
    strata=arm+4*np.rint(np.expm1(p.ctx[:,2])).clip(max=3).astype(int)
    def rate(w,take):
        n=np.bincount(strata,weights=w)
        h=np.bincount(strata,weights=take)
        return (h/n.clip(min=1.e-15))[strata,None]
    prob=(first*rate(first[:,0],first[:,0]&use[:,0])+
          ten*rate(ten[:,9],ten[:,9]&use[:,9])+
          other*rate((cost*other).sum(1),(cost*other*use).sum(1)))
    stats=np.column_stack((diff[:,0],diff[:,0]&use[:,0],diff[:,9],diff[:,9]&use[:,9],
                          (diff&use).any(1),first[:,9]))
    return prob,stats
def run(t,d,s,j):
    path=out/t/str(s);path.mkdir(exist_ok=True,parents=True)
    file=path/f'{d}{j}.npz'
    if file.exists():return
    full=rd.read(t,d,s,j)
    sel=full.ctx[:,2]>0
    p=NS(**{k:getattr(full,k)[sel] for k in ('uid','ctx','feature','gate','base','col','z','A','y')})
    E=rp.construct(p);ix=4 if j>=40 else 5
    cfg=json.loads((home/t/str(s)/f'fit_{ix}.json').read_text())
    with np.load(rd.root/'support'/t/d/f'{j}_0.npz') as f:cost=uncertainty(E,f[str(s)][sel])
    saved=json.loads((rd.tr.old/f'{t}_{d}_{s}_{ix}.json').read_text())
    L=logits(t,p,'prefix',saved['models']['prefix'])
    mis=(p.gate*expit(-L)).sum(1)/p.gate.sum(1).clip(min=1.e-10)
    total=E.dm+E.dz
    raw=rp.predict(E,cfg['personal'])
    plans=dict(guard=np.minimum(raw,total-cost),soft=np.minimum(raw,total-cost*mis[E.row]),
               minimal=np.minimum(rp.predict(E,cfg['margin']),total-cost))
    score={};counts={}
    for key,net in plans.items():
        v,use=rp.policy(p,E,np.tanh(.5*net))
        prob,counts[key]=exposure(p,E,use)
        base=metrics(p.base);long=rp.original(p,E)
        # Only the block containing the true item matters for evaluation.
        # Other blocks are ranked independently. Items below 128 never move.
        r=np.arange(len(base));at=np.minimum(p.base,long)-1
        pr=prob[r,at.clip(0,126)]
        score[key]=metrics(v)-base
        score[key+'_random']=(metrics(long)-base)*pr[:,None]
        if key!='minimal':
            with np.load(rd.root/('risk' if key=='soft' else 'guard')/t/str(s)/f'{d}{j}.npz') as f:
                assert np.array_equal(v,f[key][sel])
    for src,keys in [('boundary',['long','personal','prefix']),('guard',['active_robust','wrong_guard']),('risk',['wrong_soft'])]:
        with np.load(rd.root/src/t/str(s)/f'{d}{j}.npz') as f:
            for k in keys:score[k]=metrics(f[k][sel])-base
    np.savez(file,uid=p.uid,**score,**{'n_'+k:x for k,x in counts.items()})
def summarize(t,label,panels,tab):
    ids=[];X=defaultdict(list);A=defaultdict(list)
    for d,j in panels:
        f0=None
        for s in rd.ed.seeds:
            with np.load(out/t/str(s)/f'{d}{j}.npz') as f:
                if f0 is None:f0=f['uid'];ids.append(f0)
                for k in f:
                    if k=='uid':continue
                    if k.startswith('n_'):A[k].append(f[k])
                    else:X[k].append(f[k])
    for k,x in A.items():
        a=np.concatenate(x)
        tab['decisions'].append([t,label,k[2:],len(a),*a.sum(0)])
    keys=list(X)
    arr=np.concatenate([np.stack([X[k][i] for k in keys],1) for i in range(len(X[keys[0]]))])
    labels=np.concatenate([np.tile(u,3) for u in ids])
    uid,q=np.unique(labels,return_inverse=True)
    n=np.bincount(q);z=np.zeros((len(uid),len(keys),3));np.add.at(z,q,arr)
    seen=(z!=0).any((1,2));v,c=np.unique(n[~seen],return_counts=True)
    w=np.random.default_rng(91237).multinomial(len(uid),np.r_[np.ones(seen.sum()),c]/len(uid),size=2000).astype('f')
    rep=(w[:,:seen.sum()]@z[seen].reshape(seen.sum(),-1).astype('f')).reshape(len(w),len(keys),3)
    rep/=(w@np.r_[n[seen],v])[:,None,None]
    val=arr.mean(0)
    for ka,kb in [('guard','guard_random'),('guard','minimal'),('guard','active_robust'),('guard','personal'),
                  ('guard','wrong_guard'),('soft','soft_random'),('soft','wrong_soft'),('minimal','minimal_random')]:
        a,b=keys.index(ka),keys.index(kb)
        lo,hi=np.percentile(rep[:,a]-rep[:,b],[2.5,97.5],axis=0)
        for k,m in enumerate(['MRR','HR10','NDCG10']):
            tab['allocation'].append([t,label,ka,kb,m,*np.round([val[a,k],val[b,k],val[a,k]-val[b,k],lo[k],hi[k]],8)])
if __name__=='__main__':
    tab=defaultdict(list)
    for t,ds in rd.ed.domains.items():
        for label,js in [('base',[5]),('late',[6,7]),('early',[41,42,43])]:
            if label=='early' and t!='amazon':continue
            blocks=[(d,j) for d in ds for j in js]
            for d,j in blocks:
                for s in rd.ed.seeds:run(t,d,s,j)
            summarize(t,label,blocks,tab)
            print(t,label,flush=True)
    write(out,'decisions','data period arm rows3 possible_head accepted_head possible_ten accepted_ten touched both_boundaries',tab['decisions'])
    write(out,'allocation','data period arm reference metric effect baseline delta low high',tab['allocation'])
