"""Build the seed-42 Douban warm-start benchmark before any training."""
from douban_raw import DOM, P, np, json, Path, hashlib

def core(data, users, ku, ki):
    while True:
        before = len(users)
        for d in DOM:
            x = data[d]
            x = x[np.isin(x[:,0],users)]
            x = x[np.bincount(x[:,1])[x[:,1]]>=ki]
            data[d] = x
            users = np.intersect1d(users, np.flatnonzero(np.bincount(x[:,0])>=ku))
        if len(users)==before:
            return users

def groups(x):
    return np.split(x[:,1],np.flatnonzero(np.diff(x[:,0]))+1)

def main():
    out = Path('work/data')
    stats = dict(seed=42,domains={})
    pos,known = {},{}
    ids = None
    for d in DOM:
        a = np.load(P/(d+'.npy'),mmap_mode='r')
        u = np.flatnonzero(np.bincount(a[a[:,2]>=3,0])>=10)
        ids = u if ids is None else np.intersect1d(ids,u)
    print('eligible before deduplication',len(ids))
    for d in DOM:
        a = np.load(P/(d+'.npy'),mmap_mode='r')
        x = a[np.isin(a[:,0],ids)]
        known[d] = x[:,:2]
        p = x[x[:,2]>=3,:2]
        pos[d] = np.unique(p,axis=0)
        stats['domains'][d] = dict(positive_rows=len(p),removed_duplicates=len(p)-len(pos[d]))
    ids = core(pos,ids,10,5)
    stats['eligible'] = len(ids)
    print('joint core', len(ids),[len(x) for x in pos.values()])
    rng = np.random.default_rng(42)
    ids = np.sort(rng.choice(ids,min(len(ids),2048),replace=False))
    for d in DOM:
        x = pos[d][np.isin(pos[d][:,0],ids)]
        pos[d] = np.vstack([np.column_stack((np.full(min(len(row),32),u),
                            rng.choice(row,min(len(row),32),replace=False)))
                            for u,row in zip(ids,groups(x),strict=True)])
    ids = core(pos,ids,10,3)
    write_splits(ids,pos,known,rng,stats,DOM,'BMM',out,P)
    Path('douban_stats.json').write_text(json.dumps(stats,indent=2))

def write_splits(ids,pos,known,rng,stats,domains,scenario,out,private):
    n = len(ids)
    print('final',n,[len(np.unique(x[:,1])) for x in pos.values()])
    stats['users'] = n
    np.save(private/'user_map.npy',ids)
    for j,d in enumerate(domains):
        x = pos[d]
        items,ix = np.unique(x[:,1],return_inverse=True)
        m = len(items)
        np.save(private/(d+'_items.npy'),items)
        x[:,1] = ix.ravel()
        obs = known[d]
        obs = obs[np.isin(obs[:,0],ids)&np.isin(obs[:,1],items)]
        all_seen = np.zeros((n,m),bool)
        all_seen[np.searchsorted(ids,obs[:,0]),np.searchsorted(items,obs[:,1])] = True
        assert np.min(m-all_seen.sum(1))>=999
        # Reserve the last training incidence of any item during random leave-two-out.
        rows = groups(x)
        support = np.bincount(x[:,1])
        splits = {k:[None]*n for k in ('train','valid','test')}
        for u in rng.permutation(n):
            row = rows[u]
            v,t = rng.choice(row[support[row]>1],2,replace=False)
            support[[v,t]] -= 1
            splits['valid'][u] = [v]
            splits['test'][u] = [t]
            splits['train'][u] = row[(row!=v)&(row!=t)]
        folder = out/(d+'_'+scenario)
        folder.mkdir(parents=True,exist_ok=False)
        for name,c in [('users',n),('items',m)]:
            (folder/f'num_{name}.txt').write_text(str(c)+'\n')
        meta = stats['domains'][d]
        meta.update(items=m,positives=len(x),density=len(x)/n/m,
                    min_train_item=int(support.min()),min_train_user=min(map(len,splits['train'])),
                    min_unobserved=int(np.min(m-all_seen.sum(1))),hashes={})
        assert support.min()>0 and all(len(set(a)|set(b)|set(c))==len(a)+2 for a,b,c in zip(*splits.values()))
        for mode,values in splits.items():
            arr = np.array([(u,i) for u,vs in enumerate(values) for i in vs],dtype=np.int32)
            u,i = arr.T
            assert all_seen[u,i].all()
            np.savetxt(folder/(mode+'_data.txt'),arr,fmt='%d',delimiter='\t')
            k = 99 if mode=='train' else 999
            neg = np.vstack([rng.choice(np.flatnonzero(~all_seen[h]),k,replace=False)
                             for h in u]).astype(np.int32)
            assert not all_seen[u[:,None],neg].any() and (np.diff(np.sort(neg,axis=1),axis=1)>0).all()
            np.save(folder/(mode+'_neg.npy'),neg)
            meta[mode]=len(arr)
            if mode=='train':
                other = rng.integers(0,n-1,len(arr),dtype=np.int32)
                np.save(folder/'other.npy',other+(other>=u))
        for f in sorted(folder.iterdir()):
            meta['hashes'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        print(d, {k:v for k,v in meta.items() if k!='hashes'})

if __name__=='__main__':
    main()
