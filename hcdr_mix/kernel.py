"""Exact no-encoder comparisons on the existing evaluation candidates. No model fitting on held-out data."""
from pathlib import Path
import numpy as np, os, sys, pickle,torch
from types import SimpleNamespace as NS
os.environ['BMM_ARM']='D'
import bridge as b
def inputs(scene,d,split):
    rel=Path('data')/(d+'_'+scene)
    u,i=np.loadtxt(rel/(split+'_data.txt'),dtype=int).T
    if scene=='BMM':
        neg=np.load(rel/(split+'_neg.npy'))
    else:
        with open(rel/'prep_data'/('HL_HF_'+split+'_data.pkl'),'rb') as f:
            pos,neg=zip(*pickle.load(f))
        assert np.array_equal(i,pos)
    return torch.tensor(u,device='cuda'),torch.tensor(np.column_stack([i,neg]),device='cuda')
def metric(v):
    # Fractional metrics for tied scores, with the exact random tie-breaking expectation.
    lo=(v>v[:,:1]).sum(1)
    hi=(v>=v[:,:1]).sum(1)
    r=torch.arange(1,v.shape[1]+1,device=v.device,dtype=torch.float64)
    c=torch.stack([1/r,(r<=10).double(),(r<=10)/torch.log2(1+r)],1).cumsum(0)
    c=torch.cat([torch.zeros_like(c[:1]),c])
    return (100*(c[hi]-c[lo])/(hi-lo)[:,None]).cpu().numpy()
@torch.no_grad()
def evaluate(scene,split):
    domains=['Book','Movie','Music'] if scene=='BMM' else ['Food','Kitchen','Clothing','Beauty']
    code=Path('private/hcdr-v2'+('' if scene=='BMM' else '-fkcb')).resolve()/'src'
    dest=code.parent/'control'
    dest.mkdir(exist_ok=True)
    cwd=Path.cwd()
    os.chdir(code)
    clients=[]
    for d in domains:
        f=Path('data')/(d+'_'+scene)
        clients.append(NS(domain=d,num_users=int((f/'num_users.txt').read_text()),
                num_items=int((f/'num_items.txt').read_text()),trainer=NS(device='cuda')))
    msgs=[b.message(b.matrix(c)) for c in clients]
    results={}
    for j,c in enumerate(clients):
        u,it=inputs(scene,c.domain,split)
        x=b.matrix(c)
        s=b.local(x)[u[:,None],it]
        results.setdefault('D',[]).append(metric(s))
        m=[p for k,p in enumerate(msgs) if k!=j]
        for mode in ['E','W','P','S']:
            b.arm=mode
            if mode in ('E','S'):ratios=b.ratios(x,m,42+92043)
            prior,count=b.fit(x,ratios)
            t=NS(ratios=ratios,hist_score=None,prior=prior,counts=count)
            boost=b.evidence(t,u,it,False)
            results.setdefault('D'+mode,[]).append(metric(s+boost))
            del t
        del x,ratios
    os.chdir(cwd)
    for k,v in results.items():
        a=np.stack(v)
        print(scene,split,k,np.round(a.mean((0,1)),4),np.round(a.mean(1)[:,0],3))
        np.save(dest/(split+'-'+k+'.npy'),a)
if __name__=='__main__':
    for split in sys.argv[1:]:
        for scene in ['BMM','FKCB']:evaluate(scene,split)
