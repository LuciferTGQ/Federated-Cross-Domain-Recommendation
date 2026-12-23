"""Build new UCSD 2018 review-day dataset using training-only overlap. Original data untouched."""
import sys,hashlib,json,random,gc
import numpy as np
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,'.')
from dual_fetch import sizes,step
path=Path('private/amazon-chronological')
path.mkdir(exist_ok=True)
names=['CDs_and_Vinyl','Books']
def day(y):return int(np.datetime64(str(y)+'-01-01').astype(int))
A,B=day(2016),day(2017)
movie='--movie' in sys.argv
mdfile=Path('temporal_graph/amazon_manifest.json')
if movie:
    sizes['Movies_and_TV']=365735607
    assert (path/'uids').exists() and mdfile.exists()
audit=json.load(open('comparison/dual-data.json'))
def rows(d):
    b=b''
    md=hashlib.sha256()
    for k in range(0,sizes[d],step):
        block=(Path('private/raw')/d/str(k)).read_bytes()
        assert len(block)==min(step,sizes[d]-k)
        md.update(block)
        part,b=(b+block).rsplit(b'\n',1)
        yield from part.splitlines()
    if b:yield b
    if d=='Movies_and_TV':
        audit[d]={'sha256':md.hexdigest()}
    else:assert md.hexdigest()==audit[d]['sha256']
def lines(d,pool=None):
    for row in rows(d):
        i,u,_,t=row.split(b',')
        if pool is None or u in pool:yield i,u,int(t)//86400
def cohort():
    # Discover the shared cohort without selecting on future activity.
    c=Counter(u for _,u,t in lines(names[0]) if t<A)
    cand={u for u in c if c[u]>=8};del c
    print('music pool',len(cand),flush=True)
    users=defaultdict(set)
    for i,u,t in lines(names[0],cand):
        if t<A:users[u].add(t)
    cand={u for u,ts in users.items() if len(ts)>=8}
    del users;gc.collect()
    print('music days',len(cand),flush=True)
    pool=defaultdict(set)
    temp=path/'matched_books.tsv'
    with temp.open('wb') as f:
        for i,u,t in lines(names[1],cand):
            f.write(i+b' '+u+b' '+str(t).encode()+b'\n')
            if t<A and len(pool[u])<8:pool[u].add(t)
    chosen=sorted((u for u,x in pool.items() if len(x)>=8),key=lambda u:hashlib.sha256(b'42'+u).digest())[:8192]
    print('paired',len(chosen),flush=True)
    return chosen
temp=path/'matched_books.tsv'
if (path/'uids').exists():
    chosen=(path/'uids').read_bytes().splitlines()
else:
    chosen=cohort()
ids={u:k for k,u in enumerate(chosen)}
if not movie:(path/'uids').write_bytes(b'\n'.join(chosen))
report=dict(train_end='2016-01-01',valid_end='2017-01-01',sampled=len(chosen),domains={})
active=[]
def books():
    with temp.open('rb') as f:
        for line in f:
            i,u,t=line.split()
            if u in ids:yield i,u,int(t)
if movie:
    report=json.loads(mdfile.read_text())
    for d in names:
        active.append({int(row.split()[0]) for row in (path/d/'train_data.txt').read_text().splitlines()})
    mdfile=Path('temporal_graph/amazon3_manifest.json')
for j,d in ([(2,'Movies_and_TV')] if movie else enumerate(names)):
    folder=path/d;folder.mkdir()
    hist=defaultdict(dict)
    for i,u,t in (lines(d,ids) if j!=1 else books()):
        r=hist[ids[u]]
        r[i]=min(t,r.get(i,t))
    # One distinct product per active day; deterministic hash tie breaker, independent of the future.
    support=Counter(i for h in hist.values() for i,t in h.items() if t<A)
    grouped={}
    for u,h in hist.items():
        chosen_day={}
        for i in sorted(h,key=lambda i:hashlib.sha256(str(u).encode()+b'/42/'+i).digest()):
            if support[i]>=5 or h[i]>=A:chosen_day.setdefault(h[i],i)
        grouped[u]=sorted(chosen_day.items())
    tr={u:[(t,i) for t,i in h if t<A][-16:] for u,h in grouped.items()}
    while True:
        cnt=Counter(i for h in tr.values() for t,i in h)
        tmp={u:[(t,i) for t,i in h if cnt[i]>=3] for u,h in tr.items()}
        tmp={u:h for u,h in tmp.items() if len(h)>=4}
        if tmp==tr:break
        tr=tmp
    index={i:k for k,i in enumerate(sorted(cnt))}
    n=len(index);active.append(set(tr))
    print(d,len(tr),n,sum(map(len,tr.values())),flush=True)
    (folder/'num_items.txt').write_text(str(n))
    (folder/'catalog').write_bytes(b'\n'.join(index))
    info=report['domains'][d]=dict(items=n,source_sha256=audit[d]['sha256'])
    for part,left,right in [('train',None,A),('valid',A,B),('test',B,10**7)]:
        rng=np.random.default_rng(42+j+(part=='test')*100)
        data=[];times=[];neg=[];cold=0
        for u,hist0 in sorted(tr.items()):
            h=list(hist0)
            if left is not None:
                target=next(((t,i) for t,i in grouped[u] if left<=t<right),None)
                if not target:continue
                if target[1] not in index:cold+=1;continue
                h.extend((t,i) for t,i in grouped[u] if A<=t<left and i in index)
                h=h[-16:]+[target]
                block=np.array(sorted(index[i] for i in hist[u] if i in index))
                q=rng.choice(n-len(block),999,replace=False)
                q+=np.searchsorted(block-np.arange(len(block)),q,side='right')
                assert len(np.unique(q))==999 and not np.isin(q,block).any()
                neg.append(q)
            times.append([t for t,i in h])
            data.append([u]+[index[i] for t,i in h])
        info[part]=len(data)
        info[part+'_cold']=cold
        with (folder/(part+'_data.txt')).open('w') as f:
            for r in data:f.write('\t'.join(map(str,r))+'\n')
        (folder/(part+'_days.json')).write_text(json.dumps(times))
        if neg:np.save(folder/(part+'_neg.npy'),np.array(neg,np.int32))
    info['sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir()}
    print(d,info['valid'],info['test'],info['test_cold'],flush=True)
    del hist,grouped;gc.collect()
report['shared_train_ids']=len(set.intersection(*active))
mdfile.write_text(json.dumps(report,indent=2))
