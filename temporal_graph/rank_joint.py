"""Equal-budget joint retrieval and head ranking with chronological calibration.
The first complete quarter is the only supervision. One fit per seed, pool and
configuration. Hold out the final Douban quarter until all choices are fixed.
"""
import json,sys
from types import SimpleNamespace as NS
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from rank_pool import home,windows,domains,seeds

def read(t,d,j,s):
    with np.load(home/t/f'{d}_{s}_{j}.npz') as f:
        return NS(**dict(f))

def features(p,d,left,mode,where=slice(None)):
    # Local calibration controls popularity and short-term trend; shrink
    # each domain's coefficients towards a common estimate.
    a,b,c=[x[where,left:].astype(float) for x in (p.score,p.pop,p.trend)]
    assert np.isfinite(a).all()
    f=np.stack([a,b,c],-1)
    f-=f.mean(1,keepdims=True)
    local=np.concatenate([f]+[f if k==d else np.zeros_like(f) for k in range(3)],-1)
    if mode=='local':return local
    # The current user only uses activity observed before the query cutoff.
    vote=getattr(p,'wrong' if mode in ('wrong','swap') else 'peer')[where,left:]
    v=np.arcsinh(10.*vote.astype(float))
    if mode=='off':v*=0
    if mode=='constant':r=v[:,:,None]
    else:
        recent=np.minimum(1.,np.log1p(p.active[where,None])/np.log(4.))
        r=np.stack([v*(1-recent),v*recent],-1)
    return np.concatenate([local,r],-1)

def fit(t,s,left,mode):
    j=windows[t][0]
    blocks=[];support=[]
    for k,d in enumerate(domains[t]):
        p=read(t,d,j,s)
        use=(p.rank>left)&(p.rank<=512)
        assert p.day.max()<int(p.cut)+90
        X=features(p,k,left,mode,use)
        support.append(int(use.sum()))
        blocks.append((p.score[use,left:].astype(float),X,p.rank[use]-1-left))
    size=blocks[0][1].shape[2]
    penalty=np.r_[np.full(3,32.),np.full(9,128.),np.full(size-12,32.)]
    def objective(w):
        loss=.5*(penalty*w)@w
        grad=penalty*w
        # Only gradient and loss need aggregation, not the candidates.
        for base,X,y in blocks:
            a=base+np.einsum('ijk,k->ij',X,w)
            a-=logsumexp(a,axis=1,keepdims=True)
            r=np.arange(len(a)),y
            loss-=a[r].sum()
            np.exp(a,out=a);a[r]-=1.
            grad+=np.einsum('ij,ijk->k',a,X)
        return loss,grad
    limits=[(-.4,.4),(None,None),(None,None)]*4+[(0,None)]*(size-12)
    ans=minimize(objective,np.zeros(size),method='L-BFGS-B',bounds=limits,jac=True)
    if not ans.success:raise RuntimeError(ans.message)
    return dict(coef=ans.x.tolist(),n=support,nll=float(ans.fun),iterations=int(ans.nit))

def target_rank(p,L,left):
    # Rank on every query. A miss of the entire pool stays at its catalog rank.
    out=p.rank.copy()
    valid=(out>left)&(out<=512)
    y=out[valid,None]-1-left;Y=L[valid]
    cut=np.take_along_axis(Y,y,1)
    out[valid]=left+1+((Y>cut)|((Y==cut)&(np.arange(512-left)<y))).sum(1)
    return out

def run(t,s,hold):
    out=home/'model'/t/str(s)
    out.mkdir(exist_ok=True,parents=True)
    for left in (128,0):
        cfg=out/f'fit{left}.json'
        if not cfg.exists():
            assert not hold
            models={arm:fit(t,s,left,arm) for arm in ['local','constant','peer','wrong']}
            cfg.write_text(json.dumps(models,indent=2))
        models=json.loads(cfg.read_text())
        if 'fit' in sys.argv:
            print('fit',t,s,left,models['peer']['n'],flush=True);continue
        for j in windows[t][1:]:
            if (j==8)!=hold:continue
            for k,d in enumerate(domains[t]):
                dest=out/f'{d}_{j}_{left}.npz'
                if dest.is_file():continue
                p=read(t,d,j,s)
                assert read(t,d,windows[t][0],s).day.max()<int(p.cut)
                rank={'base':p.rank}
                for name in [*models,'swap','off']:
                    coef=models['peer' if name in ('swap','off') else name]['coef']
                    X=features(p,k,left,name)
                    L=p.score[:,left:]+np.einsum('ijk,k->ij',X,coef)
                    rank[name]=target_rank(p,L,left)
                    del X
                rank['long']=target_rank(p,p.score[:,left:]+p.peer[:,left:],left)
                np.savez(dest,**rank)
            print('joint',t,s,left,j,flush=True)
if __name__=='__main__':
    hold='reserve' in sys.argv
    for t in (['douban'] if hold else ['douban','amazon']):
        for s in seeds:run(t,s,hold)
