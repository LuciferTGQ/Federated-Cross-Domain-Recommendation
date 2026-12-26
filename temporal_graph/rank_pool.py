"""A 512-way common pool, scored by the frozen local checkpoint. No target injection."""
import sys,gc,json
import numpy as np
import torch
import rank_data as rd, rank_local as rl, rank_quarters as rq
from bridge_model import bundle
from bridge_edges import domains,seeds
from relation_backbone import round_cooling

windows={'douban':(5,6,7,8),'amazon':(41,42,43,6,7)}
home=rd.root/'joint'

def q8():
    # Further 90 days of Douban, same catalog, stream and tie rule as q6/q7.
    records=[]
    for d in domains['douban']:
        path=rq.DEST/'douban'/f'{d}8.npz'
        if not path.is_file():
            prev=rd.data('douban',d,7)
            *batch,_=rq.douban(d,prev)
            z=rq.targets(rq.extend(prev,*batch),*batch)
            np.savez(path,**z)
        with np.load(path) as f:
            records.append(rq.summarize('douban',d,8,dict(f),17166))
    (home/'q8.json').write_text(json.dumps(records,indent=2))

def gather(t,d,j):
    paths={s:home/t/f'{d}_{s}_{j}.npz' for s in seeds}
    if all(v.exists() for v in paths.values()):return
    rl.run(t,d,j,512,'wide',bundle if j==5 else rl.build)
    z=rd.data(t,d,j);q=z['y']>=0;r=z['row'][q];day=z['target_day'][q]
    take=day<int(z['cut'])+90
    assert np.all(day>=int(z['cut']))
    if j!=5:bank=rd.rs.make(t,d,j,z,r)
    n=int(z['n']);x=z['x'][r];valid=x<n
    age=z['cut']-z['t'][r]
    active=(valid & (age<=90)).sum(1)
    mass=np.bincount(z['item'],weights=np.exp2((z['day']-z['cut'])/365.),minlength=n)
    recent=np.bincount(z['item'],weights=np.exp2((z['day']-z['cut'])/90.),minlength=n)
    pop=np.log1p(mass);trend=np.log((recent+1)/(mass+1))
    for s,path in paths.items():
        if path.exists():continue
        path.parent.mkdir(exist_ok=True,parents=True)
        with np.load(rd.root/'wide'/t/f'{d}_{s}_{j}.npz') as f:
            uid=f['uid'];base=f['base'];scores=f['z'];C=f['col']
        assert np.array_equal(uid,z['uid'][r])
        if j not in (5,8):
            with np.load(rd.root/'input'/t/f'{d}_{s}_{j}.npz') as f:
                old=f['base']
                print('ranks_changed',t,d,s,j,int((base!=old).sum()),int(((base<=10)!=(old<=10)).sum()),flush=True)
        info=dict(uid=uid,rank=base,score=scores.astype('f'),day=day,active=active,
                  pop=pop[C].astype('f'),trend=trend[C].astype('f'))
        for w,name in [(False,'peer'),(True,'wrong')]:
            a,_,_=rd.panel5(d,s,C,w) if j==5 else bank.get(s,C,w)
            info[name]=a.sum(2).astype('f')
        np.savez(path.with_suffix('.part.npz'),**{k:v[take] for k,v in info.items()},cut=int(z['cut']))
        path.with_suffix('.part.npz').replace(path)
    print('pool',t,d,j,int(take.sum()),flush=True)

if __name__=='__main__':
    home.mkdir(exist_ok=True,parents=True)
    reserve='reserve' in sys.argv
    if reserve:q8()
    for t,js in windows.items():
        for j in js:
            if (j==8)!=reserve:continue
            for d in domains[t]:
                round_cooling.cool()
                gather(t,d,j);gc.collect();torch.cuda.empty_cache()
