"""Post-hoc allocation diagnostic. No extra fitting, no new threshold search.
Estimate random routing by expectation within each domain x time stratum.
"""
import json
from collections import defaultdict
import numpy as np
from rank_joint_table import scores,write
from rank_joint import target_rank,read,seeds,domains,home
from rank_head import cases

def one(t,j,k,d):
    dest=home/'select'/t/f'{d}{j}.npz'
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True,parents=True)
        z=defaultdict(list)
        for s in seeds:
            p=read(t,d,j,s)
            folder=home/'model'/t/str(s)
            with np.load(folder/f'{d}_{j}_0.npz') as m:
                for arm in ['local','constant','base','peer']:z[arm].append(m[arm])
            coeff=np.array(json.loads((folder/'fit0.json').read_text())['constant']['coef'])
            co=coeff[:-1].reshape(4,3)
            a,b,c=co[0]+co[k+1]
            local=p.score.astype(float)*(1+a)+p.pop.astype(float)*b+p.trend.astype(float)*c
            z['off'].append(target_rank(p,local,0))
            z['swap'].append(target_rank(p,local+coeff[-1]*np.arcsinh(10.*p.wrong.astype(float)),0))
        np.savez(dest,uid=p.uid,active=p.active,**z)
    with np.load(dest) as src:tape=dict(src)
    uid=tape.pop('uid');q=tape.pop('active')==0
    result={k:scores(x)[:,:,:3] for k,x in tape.items()}
    local=result['local']
    for key in ['constant','off','swap','peer']:
        result['only_'+key]=np.where(q[None,:,None],result[key],local)
    result['random']=q.mean()*result['constant']+(1.-q.mean())*local
    return uid,q,result

def study(t,label,parts,tab,compare):
    u,q,rows=zip(*parts)
    acct=np.concatenate(u);q=np.concatenate(q)
    for group,idx in [('all',q|~q),('inactive',q),('recent',~q)]:
        n=idx.sum()
        if n==0:continue
        y={k:np.concatenate([r[k] for r in rows],1)[:,idx] for k in rows[0]}
        for arm,x in y.items():tab['routing'].append([t,label,group,n,arm,*np.round(x.mean((0,1)),8)])
        if not compare or group=='recent':continue
        ids,g=np.unique(acct[idx],return_inverse=True)
        refs=['local','base','constant','random','only_off','only_swap','only_peer']
        gain=np.stack([y['only_constant']-y[k] for k in refs],2)
        total=np.zeros((len(ids),len(refs),3));np.add.at(total,g,gain.mean(0))
        freq=np.bincount(g);changed=(total!=0).any((1,2))
        vals,count=np.unique(freq[~changed],return_counts=True)
        prob=np.r_[np.ones(changed.sum()),count]/len(ids)
        w=np.random.default_rng(713).multinomial(len(ids),prob,size=2000)
        boot=w[:,:changed.sum()]@total[changed].reshape(changed.sum(),-1)
        ci=np.percentile(boot/(w@np.r_[freq[changed],vals])[:,None],[2.5,97.5],0).reshape(2,len(refs),3)
        leave=(total.sum(0)-total)/(n-freq)[:,None,None]
        sd=gain.mean(1)
        for i,k in enumerate(refs):
            for l,metric in enumerate(['MRR','HR10','NDCG10']):
                tab['route_pairs'].append([t,label,group,n,len(ids),k,metric,*np.round([sd[:,i,l].mean(),
                   *ci[:,i,l],*sd[:,i,l],leave[:,i,l].min(),leave[:,i,l].max()],8)])
if __name__=='__main__':
    tab=defaultdict(list)
    for t,name,windows in cases:
        panels=[]
        for j in windows:
            row=[]
            for k,d in enumerate(domains[t]):
                a=one(t,j,k,d)
                study(t,str(j)+'_'+d,[a],tab,False)
                row.append(a)
            study(t,str(j),row,tab,False)
            panels.extend(row)
        study(t,name,panels,tab,True)
        print(t,name,flush=True)
    out=home/'report'
    write(out,'routing','data period group n arm MRR HR10 NDCG10',tab['routing'])
    write(out,'route_pairs','data period group n accounts reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete',tab['route_pairs'])
