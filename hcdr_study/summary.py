"""Rebuild aggregate training results and paired intervals. No individual results leave private/."""
from measure import *
import re
def paired(a,b,boot):
    z=a-b
    by_user=z.mean((0,1))
    return dict(delta=rnd(by_user.mean(0)),seed_delta=rnd(z.mean((1,2))),domain_delta=rnd(z.mean((0,2))),
        ci95=rnd(np.quantile(boot@by_user,[.025,.975],axis=0)),
        gained=rnd(((a[:,:,:,1]>b[:,:,:,1])).sum((1,2))),lost=rnd((a[:,:,:,1]<b[:,:,:,1]).sum((1,2))))
def collect(scene):
    domains=scenes[scene]
    old=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else ''))
    root=study/scene
    runs={}
    raw={}
    n=get(root/'pred-test','D').shape[2]
    rng=np.random.default_rng(42)
    boot=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(2000)])/n
    for arm in ['D','DL','DP','N']:
        vals=[]
        for seed in seeds:
            p=f'{arm}-original-{seed}'
            run=old/p if (old/p/'run.json').exists() else root/p
            if not (run/'run.json').exists():continue
            record=json.loads((run/'run.json').read_text())
            if record['exit']:continue
            text=(run/'console.log').read_text(encoding='utf8',errors='replace')
            best,val=re.findall(r'Selected round (\d+), validation MRR ([.\d]+)',text)[-1]
            r=np.stack([np.load(run/'log'/(d+'-ranks.npy')).ravel() for d in domains])
            a=100*np.stack([1/r,r<=10,(r<=10)/np.log2(1+r)],-1)
            vals.append(a)
            runs[f'{arm}-{seed}']=dict(best=int(best),valid_mrr=100*float(val),rounds=text.count(' Valid:'),
                seconds=record['seconds'],scores=rnd(a.mean((0,1))),domains=rnd(a.mean(1)))
        if len(vals)==3 or arm=='N' and vals:raw[arm]=np.stack(vals)
    gaps={}
    for a,b in [('DP','D'),('D','DL'),('DP','DL'),('D','N')]:
        if a in raw and b in raw:
            gaps[a+' minus '+b]=paired(raw[a][:len(raw[b])],raw[b],boot)
    pairs={}
    for k in ['test','clean']:
        p=root/('pred-'+k)
        if not p.exists():continue
        pairs[k]={}
        for a,b in [('cal_domain','D'),('cal_domain','cal'),('cal_domain','cal_simple'),('cal_domain','cal_equal'),
                    ('cal_domain','cal_wrong_source'),('cal_domain','cal_no_net_source'),
                    ('cal_domain','pop+mean'),('cal_domain','cos'),('cal_personal','cal_domain'),
                    ('cal_personal','cal_wrong_person'),('D+mean','D'),('u_personal','cal_equal'),('u_personal','u_const'),
                    ('u_personal','u_shuffle'),('u_personal','u_nonet'),('gate_u_personal','ref'),('gate_u_personal','gate_cal_equal')]:
            pairs[k][a+' minus '+b]=paired(get(p,a),get(p,b),boot)
    return dict(domains=domains,runs=runs,training={k:info(a) for k,a in raw.items() if len(a)==3},
                training_differences=gaps,comparisons=pairs)
if __name__=='__main__':
    out=dict(metrics=['MRR','HR@10','NDCG@10'],units='percent',seeds=seeds)
    for scene in scenes:
        y=collect(scene)
        out[scene]=y
        print(scene,len(y['runs']),'completed',flush=True)
        for k,v in y['training'].items():print(k,v['avg'])
        for k,v in y['comparisons']['test'].items():
            if k.startswith('cal_domain minus'):
                print(k,np.round(v['delta'],3),np.round(np.array(v['ci95'])[:,0],3))
    Path('hcdr_study/results.json').write_text(json.dumps(out,indent=1))
