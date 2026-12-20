"""Cache candidate scores for research, never user-level data in Git."""
import os,sys
from pathlib import Path
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='2'
here=Path.cwd()
sys.path[:0]=[str(here/'hcdr_mix'),str(here)]
import numpy as np, torch
from masked import inputs,freeze,tensor
from bridge import local
from item_evidence import train_matrix,source_view,ItemEvidence
from clean_fkcb import panel
from time import perf_counter
seeds=[42,2026,2027]
scenes=dict(BMM=['Book','Movie','Music'],FKCB=['Food','Kitchen','Clothing','Beauty'])
def derange(n,seed):
    rng=np.random.default_rng(seed)
    p=rng.permutation(n)
    while (p==np.arange(n)).any():p=rng.permutation(n)
    return p
def save(p,y):
    z=y.cpu().numpy() if isinstance(y,torch.Tensor) else y
    np.save(p,z.astype('float32',copy=False))
@torch.no_grad()
def cache(scene,split):
    old=here/'private'/('hcdr-v2-fkcb' if scene=='FKCB' else 'hcdr-v2')
    os.chdir(old/'src')
    names=scenes[scene]
    xs={d:train_matrix(Path('data')/(d+'_'+scene)) for d in names}
    views={d:source_view(x) for d,x in xs.items()}
    for j,d in enumerate(names):
        path=here/'private/hcdr-study'/scene/'panels'/split/d
        path.mkdir(parents=True,exist_ok=True)
        if (path/'ready').exists():continue
        t=perf_counter()
        x=xs[d]
        u,c=panel(d,j)[0] if split=='clean' else inputs(scene,d,split)
        assert torch.equal(u,torch.arange(x.shape[0],device='cuda'))
        np.save(path/'ids.npy',c.cpu().numpy().astype('int32'))
        a=tensor(x.toarray())
        save(path/'cos',local(a)[u[:,None],c])
        save(path/'pop',a.sum(0).log1p()[c])
        for seed in seeds:
            _,rating=freeze(scene,d,j,a,old,f'D-{seed}')
            save(path/f'net-{seed}',rating[u[:,None],c])
            del rating
        del a
        obs=x[np.arange(x.shape[0])[:,None],c.cpu().numpy()].toarray()
        for src in names:
            if src==d:continue
            model=ItemEvidence(x,views[src])
            for seed in [None]+seeds:
                if seed is None:
                    m=model
                    name='e-'+src
                else:
                    m=ItemEvidence(x,views[src][derange(x.shape[0],seed)])
                    m.kappa=model.kappa
                    name=f'r-{src}-{seed}'
                # Vectorized equivalent of ItemEvidence.score excluding self votes.
                z,sq,ss,norm,freq=map(tensor,(m.z,m.sq,m.sums,m.norm,m.count))
                own=tensor(obs)
                dot=(z@ss.T)[u[:,None],c]
                den=freq[c]-own+float(m.kappa)
                norm=norm[:,None]
                e=(dot-own*norm)/den-.5*(sq[c]-own*(2*dot-norm))/den.square()
                save(path/name,e)
        (path/'ready').touch()
        print(scene,d,split,round(perf_counter()-t,2),flush=True)
        torch.cuda.empty_cache()
    os.chdir(here)
if __name__=='__main__':
    for split in sys.argv[1:]:
        for scene in scenes:
            if split!='clean' or scene=='FKCB':cache(scene,split)
