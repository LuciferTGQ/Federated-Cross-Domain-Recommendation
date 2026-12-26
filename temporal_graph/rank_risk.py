"""Separate identity quality from dependence on any one peer.
Use frozen odds to soften the certificate, with constant and shuffled controls.
"""
import json,sys,time
from pathlib import Path
from types import SimpleNamespace as NS
from scipy.special import expit
import numpy as np
import rank_data as rd, rank_path as rp
from rank_peer import uncertainty
from rank_experiment import home,legacy
from trust_confirm import logits

dest=rd.root/'risk'
def run(t,d,j,s):
    path=dest/t/str(s)/f'{d}{j}.npz';path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():return
    p=rd.read(t,d,s,j)
    active=p.ctx[:,2]>0
    fit=json.loads((home/t/str(s)/('fit_4.json' if j>=40 else 'fit_5.json')).read_text())['personal']
    origin=json.loads((rd.tr.old/f'{t}_{d}_{s}_{4 if j>=40 else 5}.json').read_text())
    R={}
    for wrong in (False,True):
        E=rp.construct(p,wrong)
        with np.load(rd.root/'support'/t/d/f'{j}_{int(wrong)}.npz') as f:penalty=uncertainty(E,f[str(s)])
        v=NS(**{**vars(p),'A':p.wA,'feature':p.wfeature,'gate':p.wgate}) if wrong else p
        L=logits(t,v,'prefix',origin['models']['prefix'])
        weight=v.gate/v.gate.sum(1,keepdims=True).clip(min=1.e-10)
        mis=(weight*expit(-L)).sum(1)
        plain=rp.predict(E,fit)
        ref=legacy(v,t,d,s,j)[0]
        def choose(cost):
            bound=E.dm+E.dz-penalty*cost
            selected=rp.policy(p,E,np.tanh(.5*np.minimum(bound,plain)))[0]
            return np.where(active,selected,ref)
        if wrong:
            R['wrong_soft']=choose(mis[E.row])
            R['wrong_path']=np.where(active,rp.policy(p,E,np.tanh(.5*plain))[0],ref)
        else:
            R['soft']=choose(mis[E.row])
            R['half']=choose(.5)
            # Identify odds changes independently of the number of sources and activity.
            pattern=(v.gate[:,0]>0)+2*(v.gate[:,1]>0)+4*np.rint(np.expm1(v.ctx[:,2])).clip(max=3)
            gen=np.random.default_rng(774+s)
            ids=np.arange(len(p.base))
            for u in np.unique(pattern):
                g=np.flatnonzero(pattern==u);ids[g]=gen.permutation(g)
            R['identity_shuffle']=choose(mis[ids][E.row])
    np.savez(path,**R)
if __name__=='__main__':
    for j in map(int,sys.argv[1:] or [5,6,7]):
        for t in rd.ed.domains:
            if j>=40 and t!='amazon':continue
            for d in rd.ed.domains[t]:
                for s in rd.ed.seeds:run(t,d,j,s)
                print(j,t,d,flush=True)
