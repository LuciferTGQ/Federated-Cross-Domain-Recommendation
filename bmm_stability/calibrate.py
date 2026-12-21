import os,sys
from pathlib import Path
for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='2'
from train import *
sys.path[:0]=[str(Path.cwd()/p) for p in ['hcdr_profile','hcdr_study','hcdr_mix']]
from learn import episodes,fit,tensor,torch,local
from fit import weighted_fit
from measure import metric,rnd
import item_evidence as ie
from item_evidence import train_matrix,whiten,ItemEvidence
def save(name,r):(out/(name+'.json')).write_text(json.dumps(r,indent=1))
def read(name):return json.loads((out/(name+'.json')).read_text())
def view(x,seed):
    # Same procedure as item_evidence.source_view, with an explicit randomized SVD seed.
    row=np.maximum(x.sum(1).A1,1)**-.5
    idf=np.sqrt(np.log1p(x.shape[0]/(1+x.sum(0).A1)))
    u,v,_=ie.randomized_svd(x.multiply(row[:,None]).multiply(idf[None,:]).tocsr(),n_components=32,n_iter=5,random_state=seed)
    return np.ascontiguousarray(u*v)
def shortlist(x):
    rng=np.random.default_rng(413)
    n,m=x.shape
    a=tensor(x.toarray())
    folds=[rng.choice(x.indices[i:j],size=min(j-i,8),replace=False) for i,j in zip(x.indptr[:-1],x.indptr[1:])]
    buf=[]
    for j in range(8):
        users=np.array([u for u,h in enumerate(folds) if len(h)>j])
        pos=np.array([folds[u][j] for u in users])
        neg=rng.integers(m,size=(len(users),99))
        while True:
            bad=x[users[:,None],neg].toarray()>0
            if not bad.any():break
            neg[bad]=rng.integers(m,size=bad.sum())
        u,c=tensor(users),tensor(np.column_stack([pos,neg]))
        ctx=a.clone()
        ctx[u,c[:,0]]=0
        buf.append(torch.stack([ctx.sum(0)[c].log1p(),local(ctx)[u[:,None],c]],2).cpu().numpy())
    return weighted_fit(np.concatenate(buf),0.).tolist()
def estim(s,d,x,vs,old,order,base):
    raw=[]
    def plain(a,u,c,z):
        f=a.sum(0).clamp_min(1)
        r=[]
        for b in z:
            v=(a.T@b)/f[:,None]
            r.append((b@v.T)[u[:,None],c]-.5*v.square().sum(1)[c])
        raw.append(torch.stack(r,2))
    tr=torch.cat(list(episodes('BMM',d,x,vs,plain))).double()
    if order is None:
        logits=tr[:,:,0]*old[0]+tr[:,:,1]*old[1]
        order=(logits+torch.rand(logits.shape,device='cuda',dtype=torch.double)*1e-9).topk(20,1).indices
    sel=(order==0).any(1)
    idx=order[sel].sort(1).values
    def estimate(k,b=None):
        near=tr[sel].gather(1,idx.unsqueeze(-1).expand(-1,-1,4))
        return fit([(near,.8),(tr,.2)],k,b)
    if base is None:base=estimate(2)
    cond=estimate(4,base)[2:]
    tr[:,:,2:]=torch.cat(raw)
    avg=estimate(4,base)[2:]
    return order,base,dict(shrink=cond,mean=avg)
def train(s):
    torch.manual_seed(413)
    xs={d:train_matrix(dataset(s,d)) for d in domains}
    vv={seed:{d:view(x,seed) for d,x in xs.items()} for seed in views}
    res={}
    for d,x in xs.items():
        old=shortlist(x)
        base=order=None
        q={}
        for v in views:
            order,base,q[str(v)]=estim(s,d,x,[vv[v][g] for g in domains if g!=d],old,order,base)
        res[d]=dict(old=old,base=base,profiles=q)
        print(s,d,base,q['17'],flush=True)
    return res
if __name__=='__main__':
    for s in splits:
        if not (out/f'weights-{s}.json').exists():save(f'weights-{s}',train(s))
