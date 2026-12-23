"""Paired test diagnostics. Shared-user resampling and pooled overlap cohorts."""
from prefix_panel import *
import csv
folder=base/'joint'
target=Path('temporal_graph/joint_results')
target.mkdir(exist_ok=True)
sources=[]
for d in dom:
    us,hist,c=queries(d,None,'test')
    width=np.array([len(h) for h in hist])
    src=[s for s in dom if s!=d]
    counts=np.array([[len(ev[s].get(u,[])) for u in us] for s in src])
    last=np.array([[ev[s][u][-1][1] if u in ev[s] else -1 for u in us] for s in src])
    sources.append((us,width,(counts>0).sum(0),last.max(0)>=cut))
ids,width,n,fresh=[np.concatenate(v) for v in zip(*sources)]
_,index=np.unique(ids,return_inverse=True)
subsets={'all':n>=0,'overlap':n>0,'no_source':n==0,'one':n==1,'two':n==2,
    'short':(width<=8)&(n>0),'long':(width>8)&(n>0),'active':fresh,'inactive':(~fresh)&(n>0)}
subsets.update({d:np.repeat(np.arange(len(dom)),[len(v[0]) for v in sources])==i for i,d in enumerate(dom)})
def get(k,s,t='real'):
    with np.load(folder/(k+str(s))/(t+'.npz')) as z:return np.concatenate([z[d] for d in dom])
report=[]
for a in ['bridge','timeBridge','steadyBridge','trust','fineBridge']:
    main='fine' if a=='fineBridge' else 'time' if a=='timeBridge' else 'steady' if a=='steadyBridge' else 'anchor'
    for ref,k,t in [('cut',a,'cut'),('wrong',a,'wrong'),('local',main,'real'),('wrong_retrain',a+'Wrong','real')]:
        seeds=[s for s in [42,2026,2027] if (folder/(a+str(s))/'done.json').exists() and (folder/(k+str(s))/'done.json').exists()]
        if not seeds:continue
        x=np.stack([get(a,s) for s in seeds])
        y=np.stack([get(k,s,t) for s in seeds])
        dr=100*(1/x-1/y).mean(0)
        for label,ix in subsets.items():
            if not ix.any():continue
            u,loc=np.unique(index[ix],return_inverse=True)
            r=np.bincount(loc,weights=dr[ix]);cnt=np.bincount(loc)
            rng=np.random.default_rng(712)
            vals=[]
            for _ in range(10):
                j=rng.integers(len(u),size=(100,len(u)))
                vals.extend(r[j].sum(1)/cnt[j].sum(1))
            report.append([a,ref,label,len(seeds),len(loc),dr[ix].mean(),*np.percentile(vals,[2.5,97.5]),np.mean(x[:,ix]!=y[:,ix]),np.mean((x[:,ix]<=10)!=(y[:,ix]<=10))])
with (target/(corp+'_cohort.csv')).open('w',newline='') as f:
    csv.writer(f).writerows([['model','reference','group','nseed','nrows','pooled_delta_MRR','CI_low','CI_high','rank_changed','hit_changed']]+report)
