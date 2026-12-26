"""Full-catalog ranking under rolling snapshots. Freeze calibration at 2016.
Reductions use the unaltered first target. Old-restricted rankings keep model weights identical.
"""
from renew_history import *
from scipy.optimize import minimize
from types import SimpleNamespace
from sparse_summary import metrics
import json,torch
torch.set_num_threads(2)
dest=root/'rank'
def arrays(year,d,seed=42):
    z=load(year,d);n=int(z['n'])
    home=root/'history'/str(year)/d;src=root/'train'/str(seed)/str(year)/d
    if not all(f.exists() for f in (home/'knn.npy',home/'forward.npy',src/'logits.npy')):
        raise FileNotFoundError(f'Optional matrices absent. Run python temporal_graph/renew_restore.py {year} {d} {seed}')
    p=dict(np.load(home/'prior.npz'));q=p['q'];uid=z['row'][q]
    m=dict(np.load(src/'query.npz'));assert np.array_equal(m['q'],q)
    h=sp.csr_matrix((np.ones(len(z['item']),'f'),z['item'].copy(),z['offset']),shape=(len(z['uid']),n))
    h.sort_indices()
    return SimpleNamespace(n=n,old=int(z['n0']),q=q,y=z['y'][q],row=uid,H=h[uid],
          F=p['item'],K=np.load(home/'knn.npy',mmap_mode='r'),D=np.load(home/'forward.npy',mmap_mode='r'),
          L=np.load(src/'logits.npy',mmap_mode='r'),mu=m['center'],days=p['days'][uid],share=p['share'])
def sample(v):
    rng=np.random.default_rng(7309)
    cols=rng.integers(v.n,size=(len(v.q),513),dtype='i');cols[:,0]=v.y
    rows=np.arange(len(v.q))[:,None]
    for _ in range(30):
        a=v.L[rows,cols]
        bad=~np.isfinite(a)|(cols==v.y[:,None]);bad[:,0]=False
        if not bad.any():break
        cols[bad]=rng.integers(v.n,size=int(bad.sum()))
    assert not bad.any() and np.isfinite(a).all()
    return np.concatenate([v.F[cols],v.K[rows,cols,None],v.D[rows,cols,None],(a-v.mu[cols])[...,None]],-1)
def device(x):return torch.as_tensor(x,device='cuda')
def fit(X,n):
    # Use exactly the same historical training negatives for both calibrations.
    z=X[:,:,:n].contiguous();reg=4.
    def objective(w):
        w=device(w).float()
        logits=z@w
        prob=logits.softmax(1)
        loss=(torch.logsumexp(logits,1)-logits[:,0]).sum(dtype=torch.float64)+reg*.5*w.square().sum()
        prob[:,0]-=1
        g=(z.view(-1,n).T@prob.flatten())+reg*w
        return loss.item(),g.double().cpu().numpy()
    opt=minimize(objective,np.zeros(n),jac=True,method='L-BFGS-B',bounds=[(0,None),(None,None),(None,None),(None,None)]+[(0,None)]*(n-4),options={'ftol':2.e-7})
    return dict(params=opt.x.tolist(),loss=opt.fun,ok=bool(opt.success),why=str(opt.message))
def calibrate(v,path):
    X=device(sample(v))
    cfg={'stats':fit(X,6),'local':fit(X,7)}
    path.write_text(json.dumps(cfg,indent=1))
    print(path.name,cfg,flush=True)
    return cfg
def evaluate(year,d,v,cfg,home,seed=42):
    reports={};pred=[];tops=[]
    F=device(v.F);mu=device(v.mu)
    W={k:device(np.array(a['params'],'f')) for k,a in cfg.items()}
    bias={k:F@w[:4] for k,w in W.items()}
    items=torch.arange(v.n,device='cuda')
    def record(name,t,ref):
        target=t.gather(1,ref[:,None])
        above=(t>target)|((t==target)&(items<ref[:,None]))
        rr=torch.stack([1+above.sum(1),1+above[:,:v.old].sum(1)])
        reports.setdefault(name,[]).append(rr.cpu().numpy().astype('i'))
    for start in range(0,len(v.q),128):
        sl=slice(start,start+128)
        raw=device(np.array(v.L[sl]));ref=device(v.y[sl]).long()
        a=device(np.array(v.K[sl]));b=device(np.array(v.D[sl]))
        mask=~torch.isfinite(raw)
        record('native',raw,ref)
        record('knn',(a+F[:,0]).masked_fill_(mask,-torch.inf),ref)
        for k,w in W.items():
            t=bias[k]+w[4]*a+w[5]*b
            if k=='local':t+=w[6]*(raw.masked_fill(mask,0)-mu)
            t.masked_fill_(mask,-torch.inf)
            record(k,t,ref)
            if k=='local':
                vals,select=t.topk(128)
                pred.append(vals.cpu().numpy());tops.append(select.cpu().numpy().astype('i'))
    a=np.vstack(pred);col=np.vstack(tops)
    ranks={k:np.hstack(x) for k,x in reports.items()}
    source=root/'train'/str(seed)/str(year)/d
    stored=source/'raw_replayed.npy'
    assert np.array_equal(ranks['native'][0],np.load(stored if stored.exists() else source/'raw.npy'))
    valid=col==v.y[:,None]
    label=np.where(valid.any(1),valid.argmax(1),-1)
    assert np.array_equal(label>=0,ranks['local'][0]<=128)
    for x in ranks.values():x[1,v.y>=v.old]=0
    np.savez(home/'local.npz',q=v.q,label=label,scores=a,col=col,days=v.days,share=v.share,**ranks)
    print(year,d,{k:metrics(x[0]).mean(0).round(4).tolist() for k,x in ranks.items()},flush=True)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    dest.mkdir(parents=True,exist_ok=True)
    for d in sys.argv[1:] or domains:
        path=dest/(d+'.json')
        for year in (2016,2017,2018):
            home=dest/str(year)/d;home.mkdir(exist_ok=True,parents=True)
            if (home/'local.npz').exists():continue
            v=arrays(year,d)
            cfg=json.loads(path.read_text()) if path.exists() else calibrate(v,path)
            evaluate(year,d,v,cfg,home)
            del v
