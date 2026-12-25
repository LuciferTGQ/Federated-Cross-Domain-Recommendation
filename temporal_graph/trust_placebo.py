"""Two distinct diagnostics. Shuffle either the votes or the learned trust alone.
Reassign within active recipients with matched history-size bands and support.
Do not relearn any coefficients from the reassigned outcomes.
"""
from trust_general import (block,load,logits,cd,np,root,write,metrics,json)
from credit_placebo import setup,votes,summarize
from credit_model import rank
from types import SimpleNamespace as NS
from pathlib import Path
N=99
dest=root/'placebo'
labels=['prefix','support','unified']
def prepare(t,d,s,j):
    name=f'{t}_{d}_{s}_{j}'
    file=root/'confirm'/name
    cfg=json.loads(file.with_suffix('.json').read_text())
    unified,wrong=block(t,d,s,j)
    u=json.loads((root/'unified'/name).with_suffix('.json').read_text())
    p=load(t,d,s,j)[0] if t=='amazon' else unified
    L=np.stack([logits(t,p,k,cfg['models'][k]) for k in labels[:2]]
               +[logits(t,unified,'prefix',u['model'])],2)
    # Skip arithmetic only when the target rank is invariant to any active message.
    r=np.flatnonzero((p.y>=0)&(p.gate.sum(1)>0))
    with np.load(file.with_suffix('.npz')) as a,np.load((root/'unified'/name).with_suffix('.npz')) as b:
        ref=np.stack([a['prefix'],a['support'],b['prefix']],1)
    return NS(ix=r,n=len(p.y),L=L,y=p.y[r],g=p.gate[r],z=p.z[r],col=p.col[r],
              A=p.A[r],q=cfg['q'],target=ref[r],base=metrics(p.base[r]))
def compare(p,A,L):
    z=p.z+A.sum(2)
    row=np.arange(len(p.ix))
    best=z.max(1)
    k=np.argmin(np.where(z==best[:,None],p.col,np.iinfo(p.col.dtype).max),axis=1)
    nr=rank(z,p.col,p.y)
    first=rank(z,p.col,np.zeros_like(k))
    delta=A[row,k]-A[:,0]
    positive=delta.clip(min=0)
    weights=positive/positive.sum(1,keepdims=True).clip(min=1.e-12)
    val=(weights[:,:,None]*L).sum(1)
    veto=((first>1)&(first<=10))[:,None]&(delta.sum(1)[:,None]*np.exp(val.clip(0,20))<=p.q)
    halted=np.where(p.y==0,1,nr+(nr<first))
    return np.where(veto,halted[:,None],nr[:,None]),(veto,first,nr,weights,delta.sum(1))
def one(t,d,j,rng):
    f=dest/f'{t}_{d}_{j}.npz'
    if f.exists():return np.load(f)['values']
    src,groups=setup(t,d,j)
    panels=[prepare(t,d,s,j) for s in cd.seeds]
    keep=[];output=[]
    for p in panels:
        obs,state=compare(p,p.A,p.L[p.ix])
        assert np.array_equal(obs,p.target)
        keep.append(state)
    for rep in range(N+1):
        mapping=[]
        for sets in groups:
            a=np.arange(panels[0].n)
            if rep:
                for ix in sets:a[ix]=rng.permutation(ix)
            mapping.append(a)
        scores=[]
        for p,(_,first,nr,weight,adv) in zip(panels,keep):
            A=np.stack([votes(src[k],mapping[k][p.ix],p.col) for k in range(2)],2)*p.g[:,None,:]
            if not rep:assert np.allclose(A,p.A,atol=2.e-6)
            vote_rank=compare(p,A if rep else p.A,p.L[p.ix])[0]
            L=np.stack([p.L[mapping[k][p.ix],k] for k in range(2)],axis=1)
            val=(weight[:,:,None]*L).sum(1)
            veto=((first>1)&(first<=10))[:,None]&(adv[:,None]*np.exp(val.clip(0,20))<=p.q)
            trust_rank=np.where(veto,np.where(p.y==0,1,nr+(nr<first))[:,None],nr[:,None])
            if not rep:assert np.array_equal(trust_rank,p.target)
            ranks=np.column_stack([vote_rank,trust_rank])
            scores.append((metrics(ranks)-p.base[:,None]).sum(0)/p.n)
        output.append(np.mean(scores,axis=0))
    result=np.stack(output)
    np.savez(f,values=result)
    print(t,d,j,flush=True)
    return result
if __name__=='__main__':
    cd.clients['expanded']=cd.domains('expanded')
    summarize(['amazon','douban','expanded'],dest,[k+'_'+kind for kind in ('vote','trust') for k in labels],one)
