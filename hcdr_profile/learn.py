"""Learn a conditional calibration on training-only masked choices; never use D on its own training labels."""
from core import *
from time import perf_counter
from scipy.optimize import minimize
from fit import tensor,torch,local


@torch.no_grad()
def episodes(scene,d,x,views,collect=None,controls=False):
    rng=np.random.default_rng(413)
    n,m=x.shape
    a=tensor(x.toarray())
    z=[tensor(whiten(v)) for v in views]
    folds=[rng.choice(x.indices[i:j],size=min(j-i,8),replace=False) for i,j in zip(x.indptr[:-1],x.indptr[1:])]
    for j in range(8):
        users=np.array([u for u,h in enumerate(folds) if len(h)>j])
        if not len(users):break
        pos=np.array([folds[u][j] for u in users])
        neg=rng.integers(m,size=(len(users),999))
        while True:
            bad=x[users[:,None],neg].toarray()>0
            if not bad.any():break
            neg[bad]=rng.integers(m,size=bad.sum())
        u,c=tensor(users),tensor(np.column_stack([pos,neg]))
        ctx=a.clone()
        ctx[u,c[:,0]]=0
        count=ctx.sum(0)
        def pick(y):return y[u[:,None],c]
        pop,cos=count[c].log1p(),pick(local(ctx))
        ext=[]
        for b in z:
            sums=ctx.T@b
            sig=(sums.square().sum()-(ctx.sum(1)*b.square().sum(1)).sum())/(count*(count-1)).sum().clamp_min(1)
            kappa=b.square().sum(1).mean()/sig.clamp_min(1e-8)
            centers=sums/(count[:,None]+kappa)
            if controls=="score":
                f=count.clamp_min(1)
                penalty=.5*centers.square().sum(1)*(count+kappa)/f
                ext.append(pick(b@centers.T)-penalty[c])
            elif controls:
                avg=sums/count[:,None].clamp_min(1)
                dot=pick(b@avg.T)
                ext.extend([dot,dot-.5*avg.square().sum(1)[c],pick(b@centers.T)])
            else:
                ext.append(pick(b@centers.T)-.5*centers.square().sum(1)[c])
        if collect:collect(ctx,u,c,z)
        yield torch.stack([pop,cos,*ext],2)
def fit(stages,k,lock=None):
    # Each stage is a natural shortlist: condition on the positive actually belonging to it.
    def f(w):
        wt=tensor(w)
        grad=torch.zeros_like(wt)
        loss=0.
        for xx,coef in stages:
            g=xx[:,:,:k]
            logits=g@wt
            loss=loss+coef*(torch.logsumexp(logits,1)-logits[:,0]).mean()
            prob=logits.softmax(1)
            prob[:,0]-=1.
            grad+=coef*(g.transpose(1,2)@prob.unsqueeze(2)).squeeze(2).mean(0)
        return float(loss)+.001*(w@w),grad.cpu().numpy().astype(float)+.002*w
    init=np.ones(k)
    bounds=[(0,None)]*k
    if lock is not None:
        init[:len(lock)]=lock
        bounds[:len(lock)]=[(v,v) for v in lock]
    r=minimize(f,init,bounds=bounds,jac=True,method='L-BFGS-B',options={'ftol':1e-6})
    if not r.success:print('optimizer:',r.message,flush=True)
    return rnd(r.x)
def train(scene):
    domains=scenes[scene]
    xs={d:train_matrix(data(scene,d)) for d in domains}
    views={d:source_view(x) for d,x in xs.items()}
    results={}
    for d,x in xs.items():
        start=perf_counter()
        tr=torch.cat(list(episodes(scene,d,x,[views[s] for s in srcs(scene,d)]))).double()
        n,_,k=tr.shape
        a,b=coeff[scene][d]['local']
        raw=tr[:,:,0]*a+tr[:,:,1]*b
        # Independent jitter only for equal-score cutoff, candidate zero is never forced into top.
        order=(raw.double()+torch.rand(raw.shape,device='cuda',dtype=torch.double)*1e-9).topk(20,1).indices
        sel=(order==0).any(1)
        idx=order[sel].sort(1).values
        near=tr[sel].gather(1,idx.unsqueeze(-1).expand(-1,-1,k))
        allrows=[(tr,1.)]
        stages=[(near,.8),(tr,.2)]
        base=fit(stages,2)
        r=dict(examples=n,near=len(near),base=base,cond=fit(stages,k,base),joint=fit(stages,k),global_joint=fit(allrows,k),
            fixed=fit(stages,k,[a,b]),equal=fit([(torch.cat((v[:,:,:2],v[:,:,2:].mean(2,keepdim=True)),2),w) for v,w in stages],3,base))
        r['seconds']=round(perf_counter()-start,2)
        results[d]=r
        print(d,r['near'],r['base'],r['cond'][2:],r['joint'],r['seconds'],flush=True)
        del tr,near,stages,allrows
    return results
if __name__=='__main__':
    torch.manual_seed(413)
    dump('learned.json',{s:train(s) for s in scenes})
