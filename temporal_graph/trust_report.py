"""Matched comparisons. One draw includes all domains and all seeds of the same account."""
from trust_fit import old, root, cd, write, metrics
from credit_report import bootstrap
from collections import defaultdict
import numpy as np
import sys
from pathlib import Path
def calculations(t,d,s,j,extra):
    p=cd.get(t,d,s,j)
    f=f'{t}_{d}_{s}_{j}.npz'
    ranks=old(t,d,s,j,p)
    with np.load(root/'first'/f) as a:
        ranks.update({k:a[k] for k in a.files if k not in ('idx','random','stratified','logits')})
        r=a['idx']
        probs={k:a[k] for k in ['random','stratified']}
    for folder in extra:
        with np.load(root/folder/f) as a:
            for name in a.files:
                if name.endswith(('_random','_stratified')):probs[name]=a[name]
                else:ranks[name]=a[name]
    ans={k:metrics(q) for k,q in ranks.items()}
    for arm,g in probs.items():
        m=ans['lock'].copy()
        m[r]+=g[:,None]*(ans['long10'][r]-m[r])
        ans[arm]=m
    return p.uid,ans,int(p.all_n)
def analyze(t,j,tab,extra):
    ds=cd.clients[t];ids=[];total=0;parts=defaultdict(list)
    for d in ds:
        group=[]
        for s in cd.seeds:
            uid,x,n=calculations(t,d,s,j,extra)
            if not group:ids.append(uid);total+=n
            else:assert np.array_equal(ids[-1],uid)
            group.append(x)
        for a in group[0]:parts[a].append(np.stack([v[a] for v in group]))
    avg={};means={}
    for arm,z in parts.items():
        avg[arm]=[v.mean(0) for v in z]
        by=[a.mean(1) for a in z]
        means[arm]=macro=np.mean(by,axis=0)
        for d,v in zip(ds+['macro','micro','all_micro'],by+[macro,np.concatenate(z,axis=1).mean(1),sum(u.sum(1) for u in z)/total]):
            if d=='all_micro' and t!='amazon':continue
            for s,row in zip(cd.seeds+['mean'],[*v,v.mean(0)]):tab['scores'].append([t,j,d,arm,s,*np.round(row,8)])
        if arm in ['personal','long','test_long','direct','localctx','peerctx','fixed','quota_vote','stratified','local']:
            print(t,j,arm,*np.round(macro.mean(0),5))
    theta,b=bootstrap(ids,avg,list(avg))
    refs=[(k,'local') for k in avg if k!='local']
    for name in ['personal','direct','risk','aligned','aligned_full','align_or','align_or_full']:
        if name not in avg:continue
        refs.extend((name,k) for k in avg if k!=name and k!='local')
    refs.extend((k,'long10') for k in avg if k not in ('long10','local'))
    accounts=np.unique(np.concatenate(ids))
    for a,c in dict.fromkeys(refs):
        diff=means[a]-means[c]
        ci=np.percentile(b[a]-b[c],[2.5,97.5],axis=0)
        deleted=np.zeros((len(accounts),3))
        for u,va,vb in zip(ids,avg[a],avg[c]):
            change=va-vb
            deleted+=change.mean(0)/3
            deleted[np.searchsorted(accounts,u)]+=(change.mean(0)-change)/(len(u)-1)/3
        for i,k in enumerate(('MRR','HR10','NDCG10')):
            tab['pairs'].append([t,j,a,c,k,*np.round([theta[a][i]-theta[c][i],*ci[:,i],*diff[:,i],
                       deleted[:,i].min(),deleted[:,i].max()],8),int((diff[:,i]>1.e-10).sum())])
def main(extra):
    tab=defaultdict(list)
    for t in cd.clients:
        for j in (4,5):analyze(t,j,tab,extra)
    folder=root/('summary_'+extra[-1] if extra else 'initial')
    folder.mkdir(exist_ok=True)
    write(folder,'pairs','data period arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete positive',tab['pairs'])
    write(folder,'scores','data period domain arm seed MRR HR10 NDCG10',tab['scores'])
if __name__=='__main__':main(sys.argv[1:])
