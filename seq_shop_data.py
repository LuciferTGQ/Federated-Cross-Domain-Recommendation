"""Next distinct product in the October file. User sampling and catalog depend on training only."""
from pathlib import Path
import hashlib,json,numpy as np
raw=Path('private/shop-raw')
out=Path('private/shop-seq')
out.mkdir(exist_ok=False)
stats=json.loads(Path('../FedHCDR-Retail/retail_source.json').read_text(encoding='utf-8-sig'))
A,B,C=21*86400,26*86400,31*86400
report=dict(source_sha256=stats['sha256'],train_end_exclusive='2019-10-22',valid_end_exclusive='2019-10-27',test_end_exclusive='2019-11-01',seed=42,cap=8192,domains={})
sets=[]
def training_panel(j,d):
    a=np.fromfile(raw/(str(j)+'.bin'),dtype=np.int32).reshape(-1,3)
    assert len(a)==stats['domains'][d]['events']
    x=a[np.lexsort((a[:,2],a[:,1],a[:,0]))]
    x=x[np.r_[True,(x[1:,:2]!=x[:-1,:2]).any(1)]]
    r=report['domains'][d]=dict(raw=len(a),distinct=len(x))
    # Independent streams for ties in each period.
    tie=np.empty(len(x))
    for m,mask in enumerate((x[:,2]<A,(x[:,2]>=A)&(x[:,2]<B),x[:,2]>=B)):
        tie[mask]=np.random.default_rng(4200+10*j+m).random(mask.sum())
    x=x[np.lexsort((tie,x[:,2],x[:,0]))]
    x=x[np.r_[True,(x[1:,0]!=x[:-1,0])|(x[1:,2]!=x[:-1,2])]]
    r['distinct_seconds']=len(x)
    users,counts=np.unique(x[x[:,2]<A,0],return_counts=True)
    ids=users[counts>=8]
    r['eligible_train_users']=len(ids)
    # Same random priority per account across categories, without requiring overlap.
    ids=np.array(sorted(ids,key=lambda u:hashlib.blake2b(f'42-{u}'.encode(),digest_size=8).digest())[:8192])
    x=x[np.isin(x[:,0],ids,kind='sort')]
    a=a[np.isin(a[:,0],ids,kind='sort')]
    history={int(k[0,0]):k[:,1:] for k in np.split(x,np.flatnonzero(np.diff(x[:,0]))+1)}
    return r,a,history
for j,d in enumerate(['Electronics','Appliances','Computers']):
    target=out/d
    target.mkdir()
    rng=np.random.default_rng(42+j)
    r,a,history=training_panel(j,d)
    train={u:h[h[:,1]<A][-16:] for u,h in history.items()}
    while True:
        items=np.concatenate([k[:,0] for k in train.values()])
        ix,freq=np.unique(items,return_counts=True)
        support=dict(zip(ix,freq))
        trimmed={u:k[[support[i]>=5 for i in k[:,0]]] for u,k in train.items()}
        train={u:k for u,k in trimmed.items() if len(k)>=4}
        if sum(map(len,train.values()))==len(items):break
    ids=np.array(sorted(train))
    sets.append(ids)
    catalog=np.unique(items)
    r.update(items=len(catalog),train_users=len(ids),train_events=len(items),transitions=len(items)-len(ids),avg_items=round(len(items)/len(ids),3))
    np.save(target/'items.npy',catalog)
    (target/'num_items.txt').write_text(str(len(catalog))+'\n')
    known={int(u):set() for u in ids}
    for u,i in a[np.isin(a[:,0],ids,kind="sort"),:2]:known[int(u)].add(int(i))
    imap={int(i):k for k,i in enumerate(catalog)}
    rows={s:[] for s in ('train','valid','test')}
    times={s:[] for s in rows}
    negatives={s:[] for s in ('valid','test')}
    unsupported=dict(valid=0,test=0)
    for u in ids:
        h=train[u]
        seq=[imap[i] for i in h[:,0]]
        dt=h[:,1].tolist()
        rows['train'].append([int(u)]+seq)
        times['train'].append(dt)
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
                times[s].append(dt[-16:]+[int(t)])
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
        assert all(np.all(np.diff(t)>0) for t in times[s])
        assert all(4<=len(v)-1<=(16 if s=='train' else 17) and len(set(v[1:]))==len(v)-1 for v in z)
        with open(target/(s+'_data.txt'),'w',newline='\n') as f:
            f.writelines('\t'.join(map(str,v))+'\n' for v in z)
        (target/(s+'_seconds.json')).write_text(json.dumps(times[s]))
        if s!='train':np.save(target/(s+'_neg.npy'),np.asarray(negatives[s],dtype=np.int32))
        r[s]=len(z)
    r['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.iterdir())}
    print(d,{k:v for k,v in r.items() if k!='sha256'},flush=True)
report['shared_train_ids']=len(set.intersection(*map(set,sets)))
report['unique_train_ids']=len(set.union(*map(set,sets)))
Path('shop/data.json').write_text(json.dumps(report,indent=2))
