"""Estimate incremental value of each domain on masked local training choices.
No model/negative cache trained on validation or test interactions is used here.
"""
import os,sys
from pathlib import Path
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='2'
sys.path[:0]=[str(Path.cwd()/'hcdr_mix'),str(Path.cwd())]
os.environ['BMM_ARM']='D'
import json,numpy as np,torch
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from bridge import local
from measure import study,scenes,seeds
from item_evidence import train_matrix,source_view,whiten
from time import perf_counter
torch.set_num_threads(2)
def tensor(a):return torch.as_tensor(a,device='cuda')
def weighted_fit(feat,offset):
    # Mean conditional negative log likelihood with small fixed L2 penalty.
    k=feat.shape[-1]
    x=feat.reshape(-1,k).astype(np.float64)
    offset=np.asarray(offset,dtype='float64')
    def obj(w):
        pred=offset+(x@w).reshape(feat.shape[:2])
        ll=(logsumexp(pred,axis=1)-pred[:,0]).mean()
        p=softmax(pred,axis=1)
        p[:,0]-=1
        return ll+.001*w@w,x.T@p.ravel()/len(p)+.002*w
    r=minimize(obj,np.ones(k),jac=True,bounds=[(0,None)]*k,method='L-BFGS-B')
    if not r.success:raise ValueError(r.message)
    return r.x
def personalize(logit,corr,ids,n):
    # Penalized one-step likelihood update about beta=1.
    q=softmax(logit+corr,axis=1)
    mu=(q*corr).sum(1)
    score=corr[:,0]-mu
    fisher=(q*(corr-mu[:,None])**2).sum(1)
    return np.clip(1+np.bincount(ids,score,minlength=n)/(1+np.bincount(ids,fisher,minlength=n)),0,2)
def derange(n,seed):
    rng=np.random.default_rng(seed)
    p=rng.permutation(n)
    while (p==np.arange(n)).any():p=rng.permutation(n)
    return p
@torch.no_grad()
def rows(x,views):
    rng=np.random.default_rng(413)
    n,m=x.shape
    a=tensor(x.toarray())
    z=[tensor(whiten(v)) for v in views]
    orders=[tensor(derange(n,s)) for s in seeds]
    folds=[rng.choice(x.indices[i:j],size=min(j-i,8),replace=False) for i,j in zip(x.indptr[:-1],x.indptr[1:])]
    for j in range(8):
        users=np.array([u for u,h in enumerate(folds) if len(h)>j])
        if not len(users):break
        pos=np.array([folds[u][j] for u in users])
        neg=rng.integers(m,size=(len(users),99))
        while True:
            bad=x[users[:,None],neg].toarray()>0
            if not bad.any():break
            neg[bad]=rng.integers(m,size=bad.sum())
        u,c=tensor(users),tensor(np.column_stack([pos,neg]))
        ctx=a.clone()
        ctx[u,c[:,0]]=0
        count=ctx.sum(0)
        def pick(y):return y[u[:,None],c]
        feat=[count[c].log1p(),pick(local(ctx))]
        # Every candidate is absent from this user's masked target history.
        for b in z:
            sums=ctx.T@b
            sig=(sums.square().sum()-(ctx.sum(1)*b.square().sum(1)).sum())/(count*(count-1)).sum().clamp_min(1)
            kappa=b.square().sum(1).mean()/sig.clamp_min(1e-8)
            for perm in [None]+orders:
                v=b if perm is None else b[perm]
                centers=(ctx.T@v)/(count[:,None]+kappa)
                feat.append(pick(v@centers.T)-.5*centers.square().sum(1)[c])
        yield users,torch.stack(feat,-1).cpu().numpy()
        del ctx,feat
def fit(scene):
    domains=scenes[scene]
    root=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else ''))/'src'/'data'
    xs={d:train_matrix(root/(d+'_'+scene)) for d in domains}
    vs={d:source_view(x) for d,x in xs.items()}
    params={}
    for d,x in xs.items():
        t=perf_counter()
        src=[s for s in domains if s!=d]
        ids,xx=zip(*rows(x,[vs[s] for s in src]))
        ids=np.concatenate(ids)
        train=np.concatenate(xx)
        del xx
        base=train[:,:,:2]
        coeff=weighted_fit(base,0.)
        offset=base@coeff
        data=train[:,:,2:].reshape(*offset.shape,len(src),4)
        e=data[:,:,:,0]
        uniform=weighted_fit(e.mean(2,keepdims=True),offset)
        w=weighted_fit(e,offset)
        beta=personalize(offset,e@w,ids,x.shape[0])
        # Estimate an independent user effect under the uniform-source restriction.
        uni=personalize(offset,e.mean(2)*uniform[0],ids,x.shape[0])
        np.save(study/scene/('uni-'+d+'.npy'),uni)
        np.save(study/scene/('beta-'+d+'.npy'),beta)
        perm=[weighted_fit(data[:,:,:,j],offset).tolist() for j in [1,2,3]]
        params[d]=dict(sources=src,local=coeff.tolist(),scale=float(uniform[0]),coeff=w.tolist(),permuted=perm,
                       strength_quantiles=np.quantile(beta,[.1,.5,.9]).tolist(),examples=len(ids))
        print(scene,d,len(ids),round(perf_counter()-t,1),np.round(coeff,3),np.round(w,3),np.round(np.quantile(beta,[.1,.5,.9]),2),flush=True)
        del data,base,train,e
    return params
if __name__=='__main__':
    result={scene:fit(scene) for scene in scenes}
    Path('hcdr_study/estimates.json').write_text(json.dumps(result,indent=2))
