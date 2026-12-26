"""Paired effects in percentage points. Never select a policy from these tables."""
from collections import defaultdict
import json,numpy as np,sys
from pathlib import Path
from types import SimpleNamespace as NS
from sparse_summary import metrics
from credit_model import write
from rank_data import root,ed,day
out=root/'tables'
keys=['MRR','HR10','NDCG10']
def packet(t,d,j):
    ranks=defaultdict(list)
    for s in ed.seeds:
        dest=root/'boundary'/t/str(s)
        with np.load(dest/f'{d}{j}_meta.npz') as f:
            uid=f['uid'];target=f['target'];recent=f['active'];total=int(f['all_n'])
        for sub in (['boundary'] if j==4 else ['boundary','guard','risk','online']):
            with np.load(root/sub/t/str(s)/f'{d}{j}.npz') as f:
                for k in f:ranks[k].append(f[k])
    return NS(domain=d,uid=uid,active=recent,total=total,target=target,j=j,
              R={k:np.stack(v) for k,v in ranks.items()})
def gather(t,j):
    data=[]
    for d in ed.domains[t]:
        p=packet(t,d,j)
        if j>=6:
            prior={41:4,42:41,43:42,6:5,7:6}[j]
            prev=root/'boundary'/t/'42'/f'{d}{prior}_meta.npz'
            with np.load(prev) as f:past=f['uid'][f['target']<day(t,j)]
            p.returning=np.isin(p.uid,past)
        data.append(p)
    return data
def by_condition(p,kind):
    if kind=='all':return np.ones(len(p.uid),bool)
    if kind=='recent':return p.active>=1
    if kind=='multiple':return p.active>=2
    if kind=='inactive':return p.active==0
    if kind=='returning':return p.returning
def main_table(t,packs,tab):
    for j,obs in packs.items():
        for group in ['all','recent','inactive','multiple']+(['returning'] if j>=6 else []):
            cond=[by_condition(p,group) for p in obs]
            n=[int(v.sum()) for v in cond]
            common=[k for k in obs[0].R if group in ('all','recent') or k in
                   ('local','long','prefix','guard','wrong_guard','personal','active_path','active_robust','soft','specialist','screen')]
            for k in common:
                mat=[metrics(p.R[k][:,i]) for p,i in zip(obs,cond)]
                bydom=[a.mean(1) if a.shape[1]>0 else np.full((3,3),np.nan) for a in mat]
                both=np.concatenate(mat,axis=1)
                stats=[*bydom,np.mean(bydom,0),both.mean(1)]
                labels=[p.domain for p in obs]+['macro','micro'];counts=n+[sum(n)]*2
                if group=='all':
                    denom=sum(p.total for p in obs)
                    labels.append('all_micro');counts.append(denom);stats.append(both.sum(1)/denom)
                for d,a,c in zip(labels,stats,counts):
                    if np.isnan(a).any():continue
                    tab['scores'].append([t,j,group,d,c,k,*np.round(a.mean(0),8)])
                    if group in ['all','recent'] and d in ['macro','micro']:
                        for s,x in zip(ed.seeds,a):
                            tab['seeds'].append([t,j,group,d,s,k,*np.round(x,8)])
            if group in ('recent','inactive','all'):
                for p,i in zip(obs,cond):
                    loc=p.R['local'][:,i];local=metrics(loc)
                    for k in ['long','prefix','personal','active_path','active_robust','guard','wrong_guard','soft','specialist','screen']:
                        if k not in p.R:continue
                        v=p.R[k][:,i];effect=metrics(v)-local
                        head=((loc==1)|(v==1))&(loc!=v)
                        tab['flips'].append([t,j,group,p.domain,k,len(v[0]),(v<loc).sum(),(v>loc).sum(),
                            int(((loc>10)&(v<=10)).sum()),int(((loc<=10)&(v>10)).sum()),head.sum(),
                            *np.round(effect.mean((0,1)),8),np.round((effect[:,:,0]*head).mean(),8)])
def compare(t,label,blocks,group,tab):
    # Cross-date pools: equal-weight every observed query. Bootstrap a global
    # account once per draw, including all its dates, domains, and seeds.
    arms=['local','long','prefix','threshold','personal','margin','rolling','wrong','active_path',
          'active_only','active_robust','guard','wrong_guard','soft','wrong_soft','robust','both','calendar','calendar_guard','specialist','screen','wrong_screen','wrong_specialist']
    blocks=[(p,by_condition(p,group)) for p in blocks]
    ids=np.concatenate([p.uid[i] for p,i in blocks]);accounts,idx=np.unique(ids,return_inverse=True)
    keep=[a for a in arms if a in blocks[0][0].R]
    base=np.concatenate([p.R['local'][:,i] for p,i in blocks],1)
    ref=metrics(base)
    vals=[]
    for a in keep:
        f=np.concatenate([p.R[a][:,i] for p,i in blocks],1)
        vals.append(metrics(f)-ref)
    diff=np.stack(vals,2)
    samples=len(idx);counts=np.bincount(idx)
    each=np.zeros((len(accounts),len(keep),3))
    np.add.at(each,idx,diff.mean(0))
    # Unaffected accounts with the same multiplicity are exchangeable.
    live=(each!=0).any((1,2))
    bins,n=np.unique(counts[~live],return_counts=True)
    prob=np.r_[np.ones(live.sum()),n]/len(accounts)
    rng=np.random.default_rng(261201)
    mult=np.r_[counts[live],bins]
    weights=rng.multinomial(len(accounts),prob,size=2000).astype('f')
    boot=(weights[:,:live.sum()]@each[live].reshape(live.sum(),-1).astype('f')).reshape(len(weights),len(keep),3)
    boot/=(weights@mult)[:,None,None]
    total=each.sum(0)
    leave=(total[None]-each)/(samples-counts)[:,None,None]
    seed=diff.mean(1)
    controls={'guard':['active_only','active_path','active_robust','wrong_guard','prefix','long','personal'],
              'personal':['prefix','margin','wrong'],'active_robust':['active_only','prefix'],
              'active_path':['active_only'],'soft':['guard','wrong_soft'],'rolling':['personal'],'calendar':['active_path'],'calendar_guard':['guard'],
              'specialist':['calendar','wrong_specialist','active_only'],'screen':['specialist','guard','calendar_guard','wrong_screen']}
    for a in keep[1:]:
        for b in ['local',*controls.get(a,[])]:
            if b not in keep:continue
            ai,bi=keep.index(a),keep.index(b)
            lo,hi=np.percentile(boot[:,ai]-boot[:,bi],[2.5,97.5],axis=0)
            vec=seed[:,ai]-seed[:,bi];deletion=leave[:,ai]-leave[:,bi]
            for k,metric in enumerate(keys):
                tab['paired'].append([t,label,group,samples,len(accounts),a,b,metric,*np.round([vec[:,k].mean(),
                     lo[k],hi[k],*vec[:,k],deletion[:,k].min(),deletion[:,k].max()],8)])
def main(early):
    tab=defaultdict(list)
    for t,ds in ed.domains.items():
        periods=[4,5,6,7]+([41,42,43] if t=='amazon' and early else [])
        packs={j:gather(t,j) for j in periods}
        main_table(t,packs,tab)
        for j in periods:
            for group in ('all','recent'):compare(t,j,packs[j],group,tab)
        for label,js in [('late',[6,7]),('early',[41,42,43])]:
            if js[-1] not in packs:continue
            for group in ('all','recent','multiple','returning','inactive'):
                compare(t,label,sum((packs[j] for j in js),[]),group,tab)
        for s in ed.seeds:
            for j in ([5,6,7,41,42,43] if t=='amazon' else [5,6,7]):
                model=json.loads((root/'online'/t/str(s)/f'fit_{j}.json').read_text())
                for method in ['active','period']:
                    for d,counts in zip(ds,model[method]['counts']):
                        tab['calendar_training'].append([t,j,d,s,method,*counts])
            for j in (4,5,6,7):
                model=json.loads((root/'boundary'/t/str(s)/f'fit_{j}.json').read_text())
                for d,counts in zip(ds,model['personal']['counts']):
                    tab['supervision'].append([t,j,d,s,*counts])
    target=root/'combined' if early else root/'pilot_online'
    # Pooled scores use the same query weights as the paired intervals.
    by={}
    for t,j,g,domain,n,a,m,h,k in tab['scores']:
        if j in (4,5) or domain not in ('micro','all_micro'):continue
        label='early' if j>=40 else 'late'
        key=(t,label,g,domain,a)
        by.setdefault(key,np.zeros(4))
        by[key]+=np.array([n,n*m,n*h,n*k])
    for key,x in by.items():
        tab['pooled'].append([*key,int(x[0]),*np.round(x[1:]/x[0],8)])
    target.mkdir(exist_ok=True,parents=True)
    fields=dict(pooled='data period group weight arm n MRR HR10 NDCG10',scores='data period group domain n arm MRR HR10 NDCG10',
      seeds='data period group domain seed arm MRR HR10 NDCG10',
      flips='data period group domain arm queries up3 down3 enter3 exit3 head3 dMRR dHR10 dNDCG10 dMRR_first',
      paired='data period group n accounts arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete',
      calendar_training='data prediction_period domain seed method accounts boundaries first tenth positive',
      supervision='data prediction_period domain seed accounts boundaries first tenth positive')
    for k,L in tab.items():write(target,k,fields[k],L)
    print({k:len(x) for k,x in tab.items()})
if __name__=='__main__':main('pilot' not in sys.argv)
