"""As-of refits using non-overlapping labels: annual calibration, then quarterly streams.
The active-user fit learns from clients' active accounts only. Both fits retain
the frozen alignment fallback on inactive accounts, isolating the training sample.
"""
import json,sys,gc
import numpy as np
from types import SimpleNamespace as NS
from rank_experiment import home, legacy
from rank_peer import uncertainty
import rank_data as rd, rank_path as rp
base=rd.root/'online'
def subset(p,mask):
    return NS(**{k:getattr(p,k)[mask] for k in ['ctx','gate','A','feature','col','z','base','uid','target_day','y',
          'wA','wfeature','wgate'] if hasattr(p,k)})
def history(t,d,s,j):
    path=base/'history'/t/str(s)/f'{d}{j}.npz'
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        p=rd.read(t,d,s,j)
        # In 2017 Amazon there are four origins. Only the first 90 days of the
        # old annual panel are used. This prevents duplicate labels in later folds.
        limit=rd.day(t,j+1) if j==3 or (t=='douban' and j==4) else rd.day(t,j)+90
        keep=(p.target_day<limit)&(p.y>=0)
        p=subset(p,keep)
        h=rp.observation(p,rp.construct(p),limit)
        h.update(recent=(p.ctx[h['row'],2]>0))
        np.savez(path,**h)
    with np.load(path) as f:return dict(f)
def fit(t,s,j,dates):
    folder=base/t/str(s);folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'fit_{j}.json'
    if path.exists():return json.loads(path.read_text())
    seq=[[history(t,d,s,i) for i in dates] for d in rd.ed.domains[t]]
    assert all(v['day'].max()<rd.day(t,j) for h in seq for v in h)
    active=[[{k:a[v['recent']] for k,a in v.items()} for v in h] for h in seq]
    cfg={'dates':dates.copy(),'period':rp.fit(seq,'personal'),'active':rp.fit(active,'personal')}
    path.write_text(json.dumps(cfg))
    return cfg
def evaluate(t,d,s,j,cfg):
    path=base/t/str(s)/f'{d}{j}.npz'
    if path.exists():return
    p=rd.read(t,d,s,j);use=p.ctx[:,2]>0
    with np.load(home/t/str(s)/f'{d}{j}.npz') as f:prior=f['prefix']
    target=subset(p,use);reports={}
    for wrong in [False,True]:
        if wrong:
            v=NS(**{**vars(p),'A':p.wA,'gate':p.wgate,'feature':p.wfeature})
            prior=legacy(v,t,d,s,j)[0]
        def emit(name,score):
            ranks=prior.copy();ranks[use]=rp.policy(target,E,np.tanh(.5*score))[0]
            reports[name]=ranks
        E=rp.construct(target,wrong)
        with np.load(rd.root/'support'/t/d/f'{j}_{int(wrong)}.npz') as f:
            risk=uncertainty(E,f[str(s)][use])
        margin=E.dm+E.dz-risk
        pred=rp.predict(E,cfg['active'])
        if wrong:
            emit('wrong_specialist',pred)
            emit('wrong_screen',np.minimum(pred,margin))
        else:
            joint=rp.predict(E,cfg['period'])
            emit('calendar',joint);emit('calendar_guard',np.minimum(joint,margin))
            emit('specialist',pred);emit('screen',np.minimum(pred,margin))
    np.savez(path,**reports)
if __name__=='__main__':
    for t in rd.ed.domains:
        for s in rd.ed.seeds:
            dates=[3,4]
            for j in ([41,42,43,5,6,7] if t=='amazon' else [5,6,7]):
                cfg=fit(t,s,j,dates)
                for d in rd.ed.domains[t]:evaluate(t,d,s,j,cfg)
                dates.append(j);gc.collect()
                print(t,s,j,np.sum(cfg['active']['counts'],0),flush=True)
