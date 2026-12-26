"""FKCB same-round evaluation. Paired bootstrap uses a common user draw across domains."""
from pathlib import Path
import csv,re,json,sys
import numpy as np
base=Path('private/evidence/static')
src=Path('../Federated-Cross-Domain-Recommendation/private')
seed=int(sys.argv[1]) if len(sys.argv)>1 else 42
p=base/str(seed)
domains=['Food','Kitchen','Clothing','Beauty']
arms=['local','params','correct','swapped','cos','cos_swap']
def write(k,columns,rows):
    with (p/(k+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(columns.split());w.writerows(rows)
curve=[]
def runs(a):
    meta=json.loads((p/a/'done.json').read_text())
    root=src/'runs'/meta['archive'] if 'archive' in meta else p/a
    lines=next((root/'log').glob('*/*.log')).read_text(encoding='utf8',errors='replace').splitlines()
    for l in lines:
        m=re.search(r'Epoch(\d+) Valid:',l)
        if m:r=int(m[1])
        if '| MRR: ' in l:val=float(l.split()[-1])
        if '| HR @1|5|10:' in l:hr=float(l.split()[-1])
        if '| NDCG @5|10:' in l:curve.append([seed,a,r,*np.round(np.array([val,hr,float(l.split()[-1])])*100,2)])
        if 'Validation score increased' in l:best=r
    with np.load(p/a/'ranks.npz') as f:
        z=np.stack([f['test_'+d] for d in domains])
    return z,[seed,a,best,r,round(meta['seconds'],2),round(meta['peakMB'],2),*meta['valid'],*meta['test'],meta['inputs'],meta['code'],meta.get('archive','')]
def repeat(d):
    loc=src/'data'/(d+'_FKCB')
    tr=set(map(tuple,np.loadtxt(loc/'train_data.txt',dtype=int)))
    tr.update(map(tuple,np.loadtxt(loc/'valid_data.txt',dtype=int)))
    test=np.loadtxt(loc/'test_data.txt',dtype=int)
    assert (test[:,0]==np.arange(len(test))).all()
    return np.asarray([tuple(r) in tr for r in test])
def score(z):
    return np.stack([1/z,z<=10,(z<=10)/np.log2(1+z)],-1)*100
runs_by_arm={a:runs(a) for a in arms if (p/a/'done.json').exists()}
write('overview','seed arm best stop seconds_incl_eval peak_MB val_MRR val_HR10 val_NDCG10 MRR HR10 NDCG10 inputs source_sha archive',[z[1] for z in runs_by_arm.values()])
write('curve','seed arm round val_MRR val_HR10 val_NDCG10',curve)
seen=np.stack([repeat(d) for d in domains])
metrics={a:score(z) for a,(z,_) in runs_by_arm.items()}
rows=[];pairs=[]
for name,mask in [('all',np.ones_like(seen)),('unseen',~seen),('seen',seen)]:
    if not mask.any():continue
    for d,b in [('pool',mask)]+[(d,mask&(np.arange(4)[:,None]==i)) for i,d in enumerate(domains)]:
        if not b.any():continue
        for a,m in metrics.items():
            rows.append([seed,a,d,name,b.sum(),*np.round(m[b].mean(0),8)])
    n=mask.shape[1];rng=np.random.default_rng(46293)
    weights=rng.multinomial(n,np.full(n,1/n),size=2000).astype(float)
    den=(weights@mask.sum(0))[:,None]
    for a,b in [('params','local'),('correct','params'),('correct','local'),('correct','swapped'),('swapped','params'),('cos','params'),('cos','cos_swap'),('cos_swap','params'),('cos','correct')]:
        if not {a,b}<=metrics.keys():continue
        x,y=(runs_by_arm[k][0][mask] for k in (a,b))
        delta=((metrics[a]-metrics[b])*mask[:,:,None]).sum(0)
        low,high=np.percentile((weights@delta)/den,[2.5,97.5],axis=0)
        for i,key in enumerate(('MRR','HR10','NDCG10')):
            pairs.append([seed,name,a,b,key,int(mask.sum()),*np.round([delta[:,i].sum()/mask.sum(),low[i],high[i]],8),
                          (x!=y).sum(),((x<=10)&(y>10)).sum(),((x>10)&(y<=10)).sum()])
write('domain','seed arm domain group n MRR HR10 NDCG10',rows)
write('differences','seed group arm reference metric n delta low high ranks_changed enters exits',pairs)
probe=p/'correct'/'probe.jsonl'
if probe.exists():
    data=[json.loads(l) for l in probe.read_text().splitlines()]
    write('probe',' '.join(data[0]),[list(r.values()) for r in data])
print((p/'overview.csv').read_text().split('inputs')[0])
for a,(z,row) in runs_by_arm.items():print(a,row[2:4],np.round(row[6:12],4))
