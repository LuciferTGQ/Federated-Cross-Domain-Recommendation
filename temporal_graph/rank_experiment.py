"""Only data to the left of each forecast can affect model parameters."""
import sys,json,time
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import rank_data as data, rank_path as rp
from trust_confirm import duel,decision,switch,replace,logits
from sparse_summary import metrics

home=data.root/'boundary'
def legacy(p,t,d,s,j):
    cfg=json.loads((data.tr.old/f'{t}_{d}_{s}_{4 if j>=40 else min(5,j)}.json').read_text())
    r,W,signal,_=duel(p)
    full,lock=switch(p)
    res=logits(t,p,'prefix',cfg['models']['prefix'])
    return replace(lock,full,r,decision(res,r,W,signal,cfg['q'])),replace(lock,full,r,signal>cfg['q'])
def models(t,s,j,hist):
    dest=home/t/str(s);dest.mkdir(exist_ok=True,parents=True)
    filename=dest/f'fit_{j}.json'
    if filename.exists():return json.loads(filename.read_text())
    settings={name:rp.fit(hist,name) for name in (['personal','margin','local','flat'] if j<=5 else ['personal'])}
    if not filename.exists():filename.write_text(json.dumps(settings,indent=1))
    return settings
def observations(t,d,s,j):
    p=data.read(t,d,s,j)
    return rp.observation(p,rp.construct(p),data.day(t,j+1))
def process(t,s,end):
    early=end==43
    ds=data.ed.domains[t]
    if early:
        fit=json.loads((home/t/str(s)/'fit_4.json').read_text())
    if end<=5 and all((home/t/str(s)/f'{d}5.npz').exists() for d in ds):return
    if not early:hist=[[observations(t,d,s,3)] for d in ds]
    for j in ([41,42,43] if early else range(4,end+1)):
        if not early:
            new=models(t,s,j,hist)
            if j<=5:fit=new
        for ii,d in enumerate(ds):
            path=home/t/str(s)/f'{d}{j}.npz'
            if (early or j==end) and path.exists():continue
            p=data.read(t,d,s,j)
            E=rp.construct(p)
            if not path.exists():
                wrong=rp.construct(p,True)
                trust,threshold=legacy(p,t,d,s,j)
                R={'local':p.base,'long':rp.original(p,E),'prefix':trust,'threshold':threshold,
                   'wrong_long':rp.original(p,wrong)}
                stat={}
                for name,cfg in fit.items():
                    net=np.tanh(.5*rp.predict(E,cfg))
                    R['context' if name=='local' else name],use=rp.policy(p,E,net)
                    if name=='personal':
                        stat['strength']=use[E.row,E.k]
                        diff=E.inv[:,:10].max(1)>=10
                        rank1=(E.order[:,0]!=0)
                        stat['acted']=np.stack([diff,rank1,diff&use[:,9],rank1&use[:,0]],1)
                R['wrong']=rp.policy(p,wrong,np.tanh(.5*rp.predict(wrong,fit['personal'])))[0]
                if j>5 and not early:
                    R['rolling']=rp.policy(p,E,np.tanh(.5*rp.predict(E,new['personal'])))[0]
                else:R['rolling']=R['personal']
                # All queries including uncovered slate labels retain their catalog ranks.
                if j==5 and t=='douban':
                    with np.load(data.tr.dest/t/d/str(s)/'5.npz') as f:
                        assert np.array_equal(f['long'],R['long']) and np.array_equal(f['prefix'],trust)
                elif j<=5:
                    with np.load(data.tr.old/f'{t}_{d}_{s}_{j}.npz') as f:
                        assert np.array_equal(f['long'],R['long']) and np.array_equal(f['prefix'],trust)
                meta=home/t/str(s)/f'{d}{j}_meta.npz'
                np.savez(meta,uid=p.uid,target=p.target_day,active=np.rint(np.expm1(p.ctx[:,2])).astype(int),
                         all_n=p.all_n,entered=p.y>=0,**stat)
                np.savez(path,**R)
                print(t,j,s,d,len(p.uid),len(E.row),flush=True)
            if j<end and not early:hist[ii].append(rp.observation(p,E,data.day(t,j+1)))
if __name__=='__main__':
    end=int(sys.argv[1])
    for t in (['amazon'] if end==43 else data.ed.domains):
        for s in data.ed.seeds:process(t,s,end)
