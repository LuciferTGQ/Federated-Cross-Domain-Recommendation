"""Independent reconstruction of Amazon-Dual from UCSD 2018 ratings. Never overwrite a split."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,numpy as np,gc
from dual_fetch import step,sizes
out=Path('private/dual')
out.mkdir(exist_ok=False)
meta={'seed':42,'filter':'global item rows >=10, each user >=10 distinct items/domain, no post-selection core'}
def lines(d,digest=None):
    pending=b''
    for s in range(0,sizes[d],step):
        b=(Path('private/raw')/d/str(s)).read_bytes()
        assert len(b)==min(sizes[d]-s,step)
        if digest:digest.update(b)
        body,pending=(pending+b).rsplit(b'\n',1)
        yield from body.splitlines()
    if pending:yield pending
names=['CDs_and_Vinyl','Books']
def subset(d,pool):
    digest=hashlib.sha256()
    counts=Counter(l.partition(b',')[0] for l in lines(d,digest))
    n=sum(counts.values())
    print(d,n,len(counts),flush=True)
    assert n=={'Books':51311621,'CDs_and_Vinyl':4543369}[d]
    usable={i for i,v in counts.items() if v>=10}
    del counts
    meta[d]=dict(raw=n,sha256=digest.hexdigest(),items10=len(usable))
    users=defaultdict(int)
    for line in lines(d):
        i,u,_,t=line.split(b',')
        if i in usable and (pool is None or u in pool):users[u]+=1
    users={u for u,f in users.items() if f>=10}
    print(d,len(users),flush=True)
    return users,usable
pool=None
allowed={}
for d in names:
    pool,allowed[d]=subset(d,pool)
    gc.collect()
rng=np.random.default_rng(42)
ordered=sorted(pool)
chosen=[ordered[i] for i in rng.permutation(len(ordered))[:3000]]
def read(d):
    selected=set(chosen)
    data=defaultdict(dict)
    for line in lines(d):
        i,u,_,t=line.split(b',')
        if u in selected and i in allowed[d]:
            data[u][i]=max(data[u].get(i,0),int(t))
    return data
ds={d:read(d) for d in names}
chosen=[u for u in chosen if all(len(ds[d][u])>=10 for d in names)][:2500]
assert len(chosen)==2500
(out/'users.txt').write_bytes(b'\n'.join(chosen))
meta.update(eligible_before_dedup=len(pool),users=len(chosen))
for d in names:
    catalog=sorted({i for u in chosen for i in ds[d][u]})
    ids={i:j for j,i in enumerate(catalog)}
    m=len(ids)
    (out/(d+'.items')).write_bytes(b'\n'.join(catalog))
    train=[];val=[];test=[]
    sizes_=[];ties=0
    for u,key in enumerate(chosen):
        row=ds[d][key]
        ordered=sorted(row,key=lambda i:(row[i],i))
        ties+=row[ordered[-1]]==row[ordered[-2]]
        p=[ids[i] for i in ordered]
        sizes_.append(len(p))
        train.extend((u,i) for i in p[:-2])
        neg=[];seen=set(p)
        while len(neg)<198:
            for j in rng.integers(m,size=220):
                if j not in seen:
                    neg.append(j);seen.add(j)
                    if len(neg)==198:break
        val.append([p[-2]]+neg[:99]);test.append([p[-1]]+neg[99:])
    train,val,test=map(np.asarray,(train,val,test))
    cnt=np.bincount(train[:,1],minlength=m)
    np.savez(out/(d+'.npz'),train=train,valid=val,test=test,m=m)
    meta[d].update(items=m,interactions=sum(sizes_),train=len(train),max_history=max(sizes_),timestamp_ties=ties,cold_test=int((cnt[test[:,0]]==0).sum()),split_sha256=hashlib.sha256(train.tobytes()+val.tobytes()+test.tobytes()).hexdigest())
    print(d,meta[d],flush=True)
Path('comparison/dual-data.json').write_text(json.dumps(meta,indent=2))
