"""Aligned, permuted and local-only score additions. All ranks use expected random tie breaking."""
from pathlib import Path
import json,sys
import numpy as np
study=Path('private/hcdr-study')
scenes=dict(BMM=['Book','Movie','Music'],FKCB=['Food','Kitchen','Clothing','Beauty'])
seeds=[42,2026,2027]
rank=np.arange(1,1001)
cs=np.vstack([np.zeros(3),np.stack([100/rank,100*(rank<=10),100*(rank<=10)/np.log2(1+rank)],1).cumsum(0)])
def metric(v):
    lo=(v>v[:,:1]).sum(1)
    hi=(v>=v[:,:1]).sum(1)
    return (cs[hi]-cs[lo])/(hi-lo)[:,None]
def rnd(x):return np.asarray(x).round(6).tolist()
def info(y):
    a=y.mean((1,2))
    return dict(avg=rnd(a.mean(0)),sd=rnd(a.std(0,ddof=1)),seeds=rnd(a),domains=rnd(y.mean((0,2))))
def get(p,k):return np.load(p/(k+'.npy'),mmap_mode='r')
def evaluate(scene,split,custom=None):
    domains=scenes[scene]
    scores={}
    dest=study/scene/('pred-'+split)
    dest.mkdir(exist_ok=True)
    for seed in seeds:
        for d in domains:
            p=study/scene/'panels'/split/d
            r=[k for k in domains if k!=d]
            cos,pop,net=[get(p,k) for k in ['cos','pop',f'net-{seed}']]
            e=np.stack([get(p,'e-'+s) for s in r],-1)
            perm=sum(get(p,f'r-{s}-{seed}') for s in r)/len(r)
            mean=e.mean(-1)
            a=cos+net
            b=cos if scene=='BMM' else a
            def add(k,v):
                scores.setdefault(k,[]).append(metric(v))
            if custom is None:
                for k,v in [('cos',cos),('pop',pop),('pair',net),('D',a),('ref',b)]:
                    add(k,v)
                    add(k+'+mean',v+mean)
                    add(k+'+perm',v+perm)
                add('only_external',mean)
            else:custom(scene,d,seed,p,r,e,perm,a,b,add)
    report={}
    for name,x in scores.items():
        y=np.stack(x).reshape(len(seeds),len(domains),-1,3)
        np.save(dest/(name+'.npy'),y)
        report[name]=info(y)
        print(scene,split,name,np.round(y.mean((0,1,2)),3),np.round(y.mean((0,2))[:,0],3),flush=True)
    return report
def run(splits,prefix='fixed',custom=None):
    for split in splits:
        report={s:evaluate(s,split,custom) for s in scenes if s=='FKCB' or split!='clean'}
        Path(f'hcdr_study/{prefix}-{split}.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':run(sys.argv[1:])
