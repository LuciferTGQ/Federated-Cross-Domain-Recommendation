"""Construct a fixed next-active-day benchmark with globally disjoint target periods."""
from pathlib import Path
import json,hashlib,numpy as np
raw=Path('../FedHCDR-Douban/private')
out=Path('private/douban-seq')
out.mkdir(exist_ok=False)
def day(x):return int(np.datetime64(x,'D').astype(int))
A,B,C=map(day,['2014-01-01','2015-01-01','2017-01-01'])
report=dict(source_sha256=json.loads((raw.parent/'source_stats.json').read_text(encoding='utf-8-sig'))['sha256'],train_end_exclusive='2014-01-01',valid_end_exclusive='2015-01-01',test_end_exclusive='2017-01-01',seed=42,cap=11100,domains={})
sets=[]
for j,d in enumerate(['Book','Movie','Music']):
    rng=np.random.default_rng(42+j)
    target=out/d
    target.mkdir()
    a=np.load(raw/(d+'.npy'),mmap_mode='r')
    x=a[a[:,2]>=3]
    assert np.all(x[:,3]%86400==57600)
    x[:,3]=x[:,3]//86400+1
    x=x[x[:,3]<C]
    r=report['domains'][d]=dict(raw=len(a),positive_before_cut=len(x))
    # First positive per user and item. All ties are broken before looking at the holdout metrics.
    x=x[np.lexsort((x[:,3],x[:,1],x[:,0]))]
    x=x[np.r_[True,(np.diff(x[:,:2],axis=0)!=0).any(1)]]
    r['distinct']=len(x)
    e=x[:,3]<A
    supp=np.bincount(x[e,1],minlength=x[:,1].max()+1)
    x=x[supp[x[:,1]]>=10]
    r['eligible_train_events']=int(sum(x[:,3]<A))
    # Draw tie breakers in disjoint streams so future rows cannot change the training sample.
    tie=np.empty(len(x))
    for offset,mask in enumerate((x[:,3]<A,(x[:,3]>=A)&(x[:,3]<B),x[:,3]>=B)):
        tie[mask]=np.random.default_rng(4200+10*j+offset).random(mask.sum())
    x=x[np.lexsort((tie,x[:,3],x[:,0]))]
    del tie,mask
    x=x[np.r_[True,(np.diff(x[:,[0,3]],axis=0)!=0).any(1)]]
    r['daily_train_events']=int(sum(x[:,3]<A))
    tr=x[x[:,3]<A]
    ids=np.flatnonzero(np.bincount(tr[:,0])>=10)
    r['eligible_train_users']=len(ids)
    if len(ids)>11100:ids=np.sort(rng.choice(ids,11100,replace=False))
    x=x[np.isin(x[:,0],ids)]
    history={int(k[0,0]):k[:,[1,3]] for k in np.split(x,np.flatnonzero(np.diff(x[:,0]))+1)}
    del x,tr
    train={u:h[h[:,1]<A][-16:] for u,h in history.items()}
    while True:
        items=np.concatenate([k[:,0] for k in train.values()])
        support=np.bincount(items)
        trimmed={u:k[support[k[:,0]]>=5] for u,k in train.items()}
        train={u:k for u,k in trimmed.items() if len(k)>=4}
        if sum(map(len,train.values()))==len(items):break
    ids=np.array(sorted(train))
    sets.append(ids)
    catalog=np.unique(items)
    r.update(items=len(catalog),train_users=len(ids),train_events=len(items),transitions=len(items)-len(ids),avg_items=round(len(items)/len(ids),3))
    np.save(target/'items.npy',catalog)
    (target/'num_items.txt').write_text(str(len(catalog))+'\n')
    known={int(u):set() for u in ids}
    for u,i in a[np.isin(a[:,0],ids),:2]:known[int(u)].add(int(i))
    imap={int(i):k for k,i in enumerate(catalog)}
    rows={s:[] for s in ('train','valid','test')}
    days={s:[] for s in rows}
    negatives={s:[] for s in ('valid','test')}
    unsupported=dict(valid=0,test=0)
    for u in ids:
        h=train[u]
        seq=[imap[i] for i in h[:,0]]
        dt=h[:,1].tolist()
        rows['train'].append([int(u)]+seq)
        days['train'].append(dt)
        events=history[u]
        block=np.array(sorted(imap[i] for i in known[u] if i in imap))
        for s,left,right in [('valid',A,B),('test',B,C)]:
            future=events[(events[:,1]>=left)&(events[:,1]<right)]
            if not len(future):continue
            i,t=future[0]
            # Do not skip over an unsupported next target to get an easier hit.
            if i in imap:
                y=imap[i]
                assert dt[-1]<t and y not in seq
                rows[s].append([int(u)]+seq[-16:]+[y])
                days[s].append(dt[-16:]+[int(t)])
                z=rng.choice(len(catalog)-len(block),999,replace=False)
                z=z+np.searchsorted(block-np.arange(len(block)),z,side='right')
                assert not np.isin(z,block).any() and len(np.unique(z))==999
                negatives[s].append(z)
            else:unsupported[s]+=1
            if s=='valid':
                for i,t in future:
                    if i in imap:seq.append(imap[i]);dt.append(int(t))
    r['unsupported_next']=unsupported
    for s,z in rows.items():
        assert all(np.all(np.diff(t)>0) for t in days[s])
        assert all(4<=len(v)-1<=(16 if s=='train' else 17) and len(set(v[1:]))==len(v)-1 for v in z)
        with open(target/(s+'_data.txt'),'w',newline='\n') as f:
            f.writelines('\t'.join(map(str,v))+'\n' for v in z)
        (target/(s+'_days.json')).write_text(json.dumps(days[s]))
        if s!='train':np.save(target/(s+'_neg.npy'),np.asarray(negatives[s],dtype=np.int32))
        r[s]=len(z)
    r['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.iterdir())}
    print(d,{k:v for k,v in r.items() if k!='sha256'},flush=True)
report['shared_train_ids']=len(set.intersection(*map(set,sets)))
report['unique_train_ids']=len(set.union(*map(set,sets)))
Path('sequential/data.json').write_text(json.dumps(report,indent=2))
