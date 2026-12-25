"""Seed-paired, account-clustered retrospective assessment on the existing test windows."""
from credit_profile import *
from collections import defaultdict
report=root/'tables_plus'
keys=('MRR','HR10','NDCG10')
def bootstrap(ids,arrays,arms):
    # Bootstrap whole accounts, retaining all of their domains and all seeds together.
    # Zero-delta accounts with identical domain membership can be sampled as a block:
    # their multiplicity affects denominators but never the numerator of a paired delta.
    accounts=np.unique(np.concatenate(ids))
    m=np.zeros((len(accounts),3),'f')
    idx=[np.searchsorted(accounts,i) for i in ids]
    touched=np.zeros(len(accounts),bool)
    blocks=[]
    for i,q in enumerate(idx):
        m[q,i]=1
        b=np.stack([arrays[k][i]-arrays['local'][i] for k in arms],axis=1)
        touched[q[b.any((1,2))]]=True
        blocks.append(b)
    patterns,counts=np.unique(m[~touched],axis=0,return_counts=True)
    mass=np.r_[np.ones(touched.sum()),counts]
    codes=np.vstack([m[touched],patterns])
    rng=np.random.default_rng(41126)
    W=rng.multinomial(len(accounts),mass/len(accounts),size=2000).astype('f')
    denom=W@codes
    exact=np.mean([v.mean(0) for v in blocks],0)
    rep=0.
    for i,q in enumerate(idx):
        keep=touched[q]
        indices=np.cumsum(touched)[q[keep]]-1
        x=W[:,indices]@blocks[i][keep].reshape(len(indices),-1).astype('f')
        rep=rep+x.reshape(len(W),len(arms),3)/denom[:,i,None,None]/3
    return dict(zip(arms,exact)),dict(zip(arms,rep.transpose(1,0,2)))
def account_checks(t,d,j,ss,rep,panel,tab):
    # Decompose paired changes, counting transitions of the first item before all other cases.
    # Keep the account-domain pair fixed for drift checks, and remove unresolved outcomes.
    other=get(t,d,ss[0],9-j)
    joint=np.isin(panel.uid,other.uid[other.prior] if j==5 else other.uid)
    if j==4:joint &= panel.prior
    local=np.stack([r['local'] for r in rep])
    for arm in ('long','lock','recent_split','conditional','admit','order','personal','static_split','guard','guard_long','test_long','test_smooth'):
        r=np.stack([x[arm] for x in rep])
        diff=metrics(r)-metrics(local)
        tab['matched'].append([t,j,d,arm,int(joint.sum()),*np.round(diff[:,joint].mean((0,1)),8)])
        first=((r==1)|(local==1))&(r!=local)
        boundary=((r<=10)^(local<=10))&~first
        within=(r<=10)&(local<=10)&(r!=local)&~first
        outside=(r>10)&(local>10)&(r!=local)
        for label,m in [('first',first),('boundary',boundary),('within',within),('outside',outside)]:
            effects=(diff*m[:,:,None]).mean((0,1))
            tab['breakdown'].append([t,j,d,arm,label,r.shape[1],int(m.any(0).sum()),int(m.sum()),
                int(((r<local)&m).sum()),int(((r>local)&m).sum()),*np.round(effects,8)])
def analyze(t,j,tab):
    ds=clients[t];ss=runs(t);ids=[];store=defaultdict(list);nquery=[]
    for d in ds:
        rep=[]
        for seed in ss:
            file=f'{t}_{d}_{seed}_{j}.npz'
            panel=get(t,d,seed,j)
            ranks={}
            for folder in [out,guard,policy,profile,root/'threshold']:
                with np.load(folder/file) as f:ranks.update(dict(f))
            if not rep:ids.append(panel.uid);nquery.append(int(panel.all_n))
            else:assert np.array_equal(panel.uid,ids[-1])
            ref=ranks['local']
            if t=='amazon':
                home=select_seed(seed)/str(origins[t][j])/d
                with np.load(home/'local.npz') as f:
                    assert np.array_equal(ref,f['local'][0])
                    ranks['stats']=f['stats'][0]
            for arm,r in ranks.items():
                assert (r>=1).all() and len(r)==len(ref)
                if arm in ['long','long10','admit','order','lock','guard','conditional','recent_split','lock_order','guard_long','test_long','test_smooth']:
                    diff=metrics(r)-metrics(ref)
                    tab['moves'].append([t,j,d,seed,arm,len(r),int(sum((r==1)&(ref>1))),int(sum((r>1)&(ref==1))),
                        int(sum((r<=10)&(ref>10))),int(sum((r>10)&(ref<=10))),int(sum((r!=ref)&((r<=10)|(ref<=10)))),
                        *np.round(diff.mean(0),7),round((diff[:,0].sum()-diff[:,0].max())/(len(diff)-1),7)])
            assert np.array_equal(ranks['lock']<=10,ranks['long']<=10)
            assert np.array_equal(ranks['order']<=10,ref<=10)
            rep.append(ranks)
        account_checks(t,d,j,ss,rep,panel,tab)
        for k in rep[0]:store[k].append(np.stack([metrics(row[k]) for row in rep]))
    avg={k:[v.mean(0) for v in a] for k,a in store.items()}
    perseed={}
    for arm,parts in store.items():
        a=[x.mean(1) for x in parts]
        macro=np.mean(a,0)
        perseed[arm]=macro
        extra=[np.concatenate(parts,1).mean(1),sum(x.sum(1) for x in parts)/sum(nquery)]
        for d,z in zip(ds+['macro','micro','all_queries_micro'],a+[macro]+extra):
            if d=='all_queries_micro' and t!='amazon':continue
            for seed,v in [*zip(ss,z),('mean',z.mean(0))]:
                tab['scores'].append([t,j,d,arm,seed,*np.round(v,7)])
    for name in ['local','long','recent_split','guard','lock','conditional','admit']:
        print(t,j,name,*perseed[name].mean(0).round(5),flush=True)
    comparisons=[('long','swap'),('long10','long'),('order','admit'),('lock','order'),('lock','long'),
                ('lock','lock_swap'),('lock','admit'),('lock','lock_order'),('admit','admit_swap'),
                ('recent_split','static_split'),('recent_split','recent_shared'),('recent_split','recent_equal'),
                ('recent_split','recent_swap'),('recent_split','recent_crossed'),('recent_split','long10'),
                ('guard','guard_static'),('guard','guard_initial_weights'),('guard','guard_shared'),
                ('guard','guard_swap'),('guard','guard_equal'),('guard','smooth'),('guard','smooth_lock'),
                ('guard','guard_long'),('guard','lock'),('conditional','conditional_static'),
                ('conditional','conditional_swap'),('conditional','conditional_lock'),('conditional','conditional_free'),
                ('conditional','conditional_shared'),('conditional','conditional_equal'),('conditional','long'),
                ('conditional','lock'),('conditional','recent_split'),('just_champion_test','lock')]+[('personal',control) for control in
        ('lock','conditional','personal_free','personal_order','personal_admit','personal_shared','personal_constant','personal_static','personal_swap')]
    comparisons.extend([('static_split','static_shared'),('recent_shared','static_shared'),
                        ('recent_split','static_shared'),('recent_split','recent_admit'),
                        ('recent_split','recent_order'),('recent_split','lock')])
    comparisons.extend([('guard_long','long'),('guard_long','long10'),('guard_long','lock'),
                        ('test_long','guard_long'),('test_long','long'),('test_long','long10'),('test_long','lock'),('test_smooth','guard'),
                        ('test_smooth','test_long'),('test_smooth','smooth')])
    if t=='amazon':comparisons.extend((a,'stats') for a in ('long','lock','recent_split','conditional','guard_long','test_long'))
    point,probes=bootstrap(ids,avg,list(avg))
    for a,b in [(k,'local') for k in avg if k!='local']+comparisons:
        delta=point[a]-point[b]
        low,high=np.percentile(probes[a]-probes[b],[2.5,97.5],axis=0)
        same=(perseed[a]-perseed[b])
        for i,name in enumerate(keys):
            tab['paired'].append([t,j,a,b,name,*np.round([delta[i],low[i],high[i],*same[:,i]],7),int(sum(same[:,i]>1.e-10))])
    # Paired factorial contrast. Two changes sharing a local reference need the same bootstrap draw.
    def interaction(v):
        return (v['recent_split']-v['static_split'])-(v['recent_shared']-v['static_shared'])
    delta=interaction(point)
    low,high=np.percentile(interaction(probes),[2.5,97.5],axis=0)
    by_seed=interaction(perseed)
    for i,m in enumerate(keys):
        tab['interaction'].append([t,j,m,*np.round([delta[i],low[i],high[i],*by_seed[:,i]],7)])
    for k in ['long','lock','recent_split','conditional','guard','admit','personal','guard_long','test_long','test_smooth']:
        accounts=np.unique(np.concatenate(ids));effects=[]
        for u,a,b in zip(ids,avg[k],avg['local']):
            v=a-b;mean=v.mean(0);jack=np.tile(mean,(len(accounts),1))
            jack[np.searchsorted(accounts,u)]+=(mean-v)/(len(u)-1)
            effects.append(jack)
        m=np.mean(effects,0)
        for i,key in enumerate(keys):
            tab['influence'].append([t,j,k,key,len(accounts),*np.round([point[k][i],m[:,i].min(),m[:,i].max()],7)])
def direction_check():
    rows=list(csv.DictReader((out/'directions_all.csv').open()))
    pairs=defaultdict(list)
    for a in rows:
        k=tuple(a[x] for x in ['data','period','target','source','utility'])
        pairs[k].append([float(a[x]) for x in ['signal','realized','weight']])
    summary=[]
    for k,v in pairs.items():
        avg=np.mean(v,0);summary.append([*k,*np.round(avg,8),int(avg[0]*avg[1]>0)])
    write(report,'predictive','data period target source utility past next weight same_sign',summary)
def main():
    report.mkdir(exist_ok=True)
    tab=defaultdict(list)
    for t in clients:
        for j in [4,5]:analyze(t,j,tab)
    headers={'scores':'data period domain arm seed MRR HR10 NDCG10',
        'interaction':'data period metric interaction low high seed42 seed2026 seed2027',
        'matched':'data period domain arm common_resolved dMRR dHR dNDCG',
        'breakdown':'data period domain arm transition n changed_unique changed_across_seeds up down dMRR dHR dNDCG',
        'moves':'data period domain seed arm n new1 lost1 enter10 exit10 affected dMRR dHR dNDCG omit_largest_gain_MRR',
        'paired':'data period arm reference metric delta low high seed42 seed2026 seed2027 improved_seeds',
        'influence':'data period arm metric n_accounts delta min_delete_one max_delete_one'}
    for k,rows in tab.items():write(report,k,headers[k],rows)
    direction_check()
    logs=[]
    for seed in seeds:
        for f in sorted(Path('private/renew/train',str(seed)).glob('*/*/done.json')):
            v=json.loads(f.read_text());logs.append([v['seed'],v['year'],v['d'],v['epochs'],round(v['seconds'],1),round(v['peakMB'])])
    write(report,'runtime','seed origin domain epochs seconds peak_MB',logs)
if __name__=='__main__':main()
