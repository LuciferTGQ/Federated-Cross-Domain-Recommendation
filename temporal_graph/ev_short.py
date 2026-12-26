"""Supplementary recency stress-test: predict the next representative on
days 21..41 given activity on days 0..20. These outcomes are distinct from
both the first-quarter and day 45..89 revisit targets. Never require activity
on or after day 42. Use the same pre-quarter checkpoint and calendar as before.
"""
from pathlib import Path
import numpy as np
import sys,gc,json
import rank_quarters as rq
import ev_amreturn as early
import rel_douban as db
from unittest.mock import patch
plan={'amazon':{62:42,63:43,23:6},'douban':{33:7,34:8,35:9}}
root=Path('private/evidence')
def build(t,d):
    def read(j):
        with np.load(rq.DEST/t/f'{d}{j}.npz') as a:return dict(a)
    if t=='douban':stream=db.stream(d,read(7))[0]
    else:
        with np.load(early.early.BASE/d/'data.npz') as a:
            stream=early.early.events(d,a)
    for j,k in plan[t].items():
        base=read(k)
        if j==23:stream=rq.amazon(d,base)[:4]
        r,day,item,rep=stream
        start=int(base['cut']);cut=start+21
        m=(day>=start)&(day<cut)
        z=rq.extend(base,r[m],day[m],item[m],rep[m]);z['cut']=cut
        active=np.zeros(len(z['uid']),bool);active[r[m&(rep>0)]]=True
        q=active[r]&(day>=cut)&(day<cut+21)
        z=rq.targets(z,r[q],day[q],item[q],rep[q])
        ix=np.searchsorted(base['row'],z['row'])
        assert np.array_equal(base['row'][ix],z['row']) and (base['target_day'][ix]<cut).all()
        ok=z['y']>=0
        assert not (z['y'][ok]==base['y'][ix[ok]]).any()
        assert z['day'].max()<cut and z['target_day'].max()<start+42
        f=rq.DEST/t/f'{d}{j}.npz'
        if not f.exists():
            with f.open('xb') as a:np.savez(a,**z)
        rec=dict(t=t,d=d,j=j,parent=k,cut=cut,date=early.date(cut),end=early.date(start+42),
                 eligible=int(active.sum()),queries=len(ix),covered=int(ok.sum()))
        print(rec,flush=True);yield rec
def assemble(t):
    import rel_cache as rc
    if t=='amazon':
        with patch.object(early,'JOBS',{j:k for j,k in plan[t].items() if j>=40}):early.panels()
    with patch.dict(rc.future,{t:list(plan[t])}),patch.object(rc,'available',lambda t,d,j:True):
        for j in plan[t]:
            if j>=40:continue
            for d in rc.ed.domains[t]:
                rc.round_cooling.cool()
                rc.assemble(t,d,j);gc.collect();rc.torch.cuda.empty_cache()
if __name__=='__main__':
    task=sys.argv[1]
    for t in sys.argv[2:] or list(plan):
        if task=='frames':
            rows=[row for d in (early.early.DOMAINS if t=='amazon' else rq.DOMAINS) for row in build(t,d)]
            f=root/f'{t}_short.json'
            if not f.exists():f.write_text(json.dumps(rows,indent=1))
        elif task=='panels':assemble(t)
        elif task=='graphs':
            import time,ev_transport as tr
            for j in plan[t]:
                for d in tr.domains[t]:
                    start=time.time()
                    while not all(tr.panel(t,d,j,s).exists() for s in tr.seeds):
                        if time.time()-start>480:raise TimeoutError((t,d,j))
                        time.sleep(8)
                    tr.generate(t,d,j);gc.collect()
                    tr.make(t,d,j);gc.collect()
