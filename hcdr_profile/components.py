"""Precompute query permutation and split source transfers by target two-hop user overlap."""
from core import *
import torch
torch.set_num_threads(2)
def folder(scene,d,split):return root/scene/split/d
def rotate(x,seed):
    rng=np.random.default_rng(seed)
    a=np.lexsort((rng.random(x.shape[0]),np.diff(x.indptr)))
    groups=np.array_split(a,len(a)//32)
    p=np.empty_like(a)
    for g in groups:
        g=rng.permutation(g)
        p[g]=np.roll(g,1)
    return p
def t(x):return torch.as_tensor(np.asarray(x),device='cuda')
@torch.no_grad()
def prepare(scene,split):
    params=json.loads((out/"learned.json").read_text())
    xs={d:train_matrix(data(scene,d)) for d in scenes[scene]}
    views={d:source_view(x) for d,x in xs.items()}
    for d,x in xs.items():
        u=torch.arange(len(views[d]),device='cuda')
        ids=t(np.array(get(panel(scene,d,split),'ids'),dtype=np.int64))
        a=t(x.toarray())
        def pick(m):return m[u[:,None],ids]
        overlap=(a@a.T)>0
        overlap.fill_diagonal_(False)
        own=pick(a)
        y=folder(scene,d,split)
        y.mkdir(parents=True,exist_ok=True)
        def stash(name,j):save(y/name,j.cpu().numpy())
        terms={}
        def add(name,val):
            terms[name]=terms.get(name,0)+float(w)*val
            terms['new-'+name]=terms.get('new-'+name,0)+float(wn)*val
        for w,wn,s in zip(coeff[scene][d]['coeff'],params[scene][d]['cond'][2:],srcs(scene,d)):
            obj=ItemEvidence(x,views[s])
            z,ss,norm,freq,sq=map(t,(obj.z,obj.sums,obj.norm,obj.count,obj.sq))
            dot=pick(z@ss.T)
            den=freq[ids]-own+float(obj.kappa)
            pen=.5*(sq[ids]-own*(2*dot-norm[:,None]))/den.square()
            add('pen',pen)
            k=(z@z.T)*overlap
            add('shared',pick(k@a)/den)
            for seed in seeds:
                other=z[t(rotate(xs[s],seed))]
                v=(pick(other@ss.T)-own*(other*z).sum(1,keepdim=True))/den-pen
                add(f'wrong-{seed}',v)
        for name,val in terms.items():stash(name,val)
        print(scene,split,d,flush=True)
if __name__=='__main__':
    for split in sys.argv[1:]:
        for scene in scenes:
            if scene=='FKCB' or split!='clean':prepare(scene,split)
