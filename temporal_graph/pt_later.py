"""Later-year check on new labels only. Training users, catalog, day rule and model remain fixed."""
from pt_signals import *
from relation_edges import kernel
from large_amazon import source as amazon_source
from wide_panels import graph as aggregate_graph,records as amazon_rows,root as amazon_root
from sequence import records as douban_rows
import hashlib,gc
def day(y):return int(np.datetime64(str(y)+'-01-01').astype(int))
def douban(d,di,global_ids):
    p=Path('private/douban-seq')/d
    x=np.load(Path('../FedHCDR-Douban/private')/(d+'.npy'),mmap_mode='r')
    a=x[x[:,2]>=3]
    a[:,3]=a[:,3]//86400+1
    a=a[a[:,3]<day(2017)]
    a=a[np.lexsort((a[:,3],a[:,1],a[:,0]))]
    a=a[np.r_[True,(np.diff(a[:,:2],axis=0)!=0).any(1)]]
    cnt=np.bincount(a[a[:,3]<day(2014),1],minlength=a[:,1].max()+1)
    a=a[(cnt[a[:,1]]>=10)&(a[:,3]>=day(2015))]
    tie=np.random.default_rng(4200+10*di+2).random(len(a))
    a=a[np.lexsort((tie,a[:,3],a[:,0]))]
    a=a[np.r_[True,(np.diff(a[:,[0,3]],axis=0)!=0).any(1)]]
    catalog={i:k for k,i in enumerate(np.load(p/'items.npy'))}
    late=defaultdict(list)
    for u,i,_,t in a:late[int(u)].append((int(t),catalog.get(i,-1)))
    known=defaultdict(set)
    for u,i in x[:,:2]:
        if u in late and i in catalog:known[int(u)].add(catalog[i])
    past=json.loads((old/'route'/(d+'_rolling.json')).read_text())
    for i,(u,*_) in enumerate(douban_rows(d,'train')):
        yield i,u,[(item,t) for item,t in past[str(int(global_ids[i]))]],late[u],known[u]
def amazon(d):
    cat={v:i for i,v in enumerate((amazon_root/d/'catalog').read_bytes().splitlines())}
    raw=(amazon_root/'uids').read_bytes().splitlines()
    rows=amazon_rows(d,'train');times=json.loads((amazon_root/d/'train_days.json').read_text())
    lut={raw[r[0]]:r[0] for r in rows};ix={r[0]:i for i,r in enumerate(rows)}
    visited=0
    for u,ts,known in amazon_source(d,lut,lut):
        i=ix[u];prev=list(zip(rows[i][1:],times[i]))
        prev=[(a,t) for a,t in prev if t<day(2016)]
        prev.extend((cat[a],t) for t,a in ts if day(2016)<=t<day(2017) and a in cat)
        later=[(t,cat.get(a,-1)) for t,a in ts if t>=day(2017)]
        visited+=1
        yield i,u,prev[-32:],later,set(cat[a] for a in known if a in cat)
    assert visited==len(rows)
def init(tag,d,di,ids,folder,n):
    if (folder/'hist.npz').exists():return
    big=tag=='expanded';year=2018 if big else 2016
    rows=(amazon_rows if big else douban_rows)(d,'test')
    oldtest={r[0]:r[-1] for r in rows}
    hist=[None]*len(ids);q=[];targets=[];miss=0;allnew=0
    L=32 if big else 16
    seq=amazon(d) if big else douban(d,di,ids)
    for i,u,past,events,known in seq:
        left=[(a,t) for t,a in events if t<day(year)]
        h=(past+[(a,t) for a,t in left if a>=0])[-L:]
        hist[i]=h
        nxt=next((a for t,a in events if t>=day(year)),None)
        if nxt is None:continue
        if not left:continue # otherwise the old test used this same first target
        if u in oldtest:assert oldtest[u]==left[0][0] and oldtest[u]!=nxt
        allnew+=1
        if nxt<0:miss+=1;continue
        assert nxt not in [a for a,t in h] and nxt in known
        block=np.asarray(sorted(known))
        neg=np.random.default_rng([7621,year,u]).choice(n-len(block),999,replace=False)
        neg+=np.searchsorted(block-np.arange(len(block)),neg,side='right')
        q.append(i);targets.append(np.r_[nxt,neg])
    X=np.full((len(ids),L),n,'i');D=X.copy()
    for k,h in enumerate(hist):
        X[k,:len(h)],D[k,:len(h)]=zip(*h)
    q=np.asarray(q);order=np.argsort(q)
    np.savez(folder/'hist.npz',item=X,date=D,q=q[order],c=np.stack(targets)[order],uncovered=miss,total=allnew,year=year,uid=ids)
    print(tag,d,allnew,miss,len(q),flush=True)
def snapshot(tag,d,folder):
    if (folder/'q.npz').exists():return
    z=np.load(folder/'hist.npz');year=int(z['year'])
    ids=z['uid'];X=z['item'];D=z['date'];q=z['q']
    # The item count is taken from the locked training catalog.
    n=int(((amazon_root if tag=='expanded' else Path('private/douban-seq'))/d/'num_items.txt').read_text())
    hist=[[(int(i),int(t)) for i,t in zip(row,times) if i<n] for row,times in zip(X,D)]
    cnt,tr,b,g,f,r=aggregate_graph(hist,n,day(year),folder)
    w=(json.loads(Path('temporal_graph/flow/wide_init.json').read_text())[d]['time'] if tag=='expanded' else json.loads(Path('temporal_graph/flow/rhythm.json').read_text())[d]['forward'])
    common=np.stack([np.log1p(cnt),tr,b]).astype('f2').astype('f')
    bias=np.asarray(w,'f')[[0,5,6]]@common
    y=np.lib.format.open_memmap(folder/'time.npy',mode='w+',shape=(len(q),n),dtype='f')
    h=sp.load_npz(folder/'h.npz')[q];last=X[q,np.diff(h.indptr)-1]
    for i in range(0,len(q),128):
        sl=slice(i,i+128);values=np.broadcast_to(bias,(len(q[sl]),n)).copy()
        for k,v in [(1,h[sl]@g),(2,h[sl]@f),(3,g[last[sl]]),(4,f[last[sl]]),(7,h[sl]@r),(8,r[last[sl]])]:
            v=v.tocoo();values[v.row,v.col]+=w[k]*np.log1p(100*v.data).astype('f2').astype('f')
        y[sl]=values
    del y
    np.savez(folder/'q.npz',ids=q,x=X[q],c=z['c'],t=[],counts=cnt,trend=tr,fast=b)
def build(tag):
    from relation_edges import data as domains
    ds=domains(tag=='expanded')
    folders={d:store/tag/(d+'5') for d in ds}
    for di,(d,(ids,h)) in enumerate(ds.items()):
        folder=folders[d];folder.mkdir(exist_ok=True,parents=True)
        init(tag,d,di,ids,folder,h[3].shape[1])
        snapshot(tag,d,folder)
        gc.collect()
    report={}
    for di,(d,(ids,_)) in enumerate(ds.items()):
        folder=folders[d];y=sp.load_npz(folder/'h.npz')
        b=SimpleNamespace(domain=d,tag=tag,h=[None]*5+[y],gids=ids,n=y.shape[1])
        t=np.load(folder/'hist.npz');q=np.load(folder/'q.npz')
        names=[s for s in ds if s!=d]
        np.save(folder/'sources.npy',names)
        for i,s in enumerate(names):
            sh=sp.load_npz(folders[s]/'h.npz')
            a,v=np.intersect1d(ids,ds[s][0],return_indices=True)[1:]
            k=kernel(sh,v)
            perm=shuffled(np.diff(sh.indptr)[v],np.random.default_rng(6560+di*10+i))
            np.savez(folder/(s+'ids.npz'),a=a,b=v,p=perm)
            sp.save_npz(folder/(s+'.npz'),k,compressed=False)
            for kind in ['real','swap']:
                p=folder/(str(i)+'_'+kind+'.npz')
                if not p.exists():
                    np.savez(p,**source(b,5,s,q['ids'],q['x'],q['c'],kind=='swap'))
        report[d]=dict(year=int(t['year']),targets=len(t['q']),out_of_catalog=int(t['uncovered']),events=int(y.nnz),sha256=hashlib.sha256(q['c'].tobytes()).hexdigest())
        print(d,report[d],flush=True)
    (dst/(tag+'_later.json')).write_text(json.dumps(report,indent=1))
if __name__=='__main__':
    for tag in sys.argv[1:]:build(tag)
