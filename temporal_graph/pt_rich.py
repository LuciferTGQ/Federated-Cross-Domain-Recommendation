"""Expand only the source-side observation history. Every target, candidate and alignment stays fixed."""
from pt_signals import *
from wide_panels import records as am_rows,root as am_root
from relation_edges import data as dataset,kernel
from sequence import records as db_rows
folder=store/'rich'
def read(tag,d):
    if tag=='douban':
        raw=np.load(Path('../FedHCDR-Douban/private')/(d+'.npy'),mmap_mode='r')
        users=np.array([u[0] for u in db_rows(d,'train')])
        row=np.full(max(users.max(),raw[:,0].max())+1,-1,'i');row[users]=np.arange(len(users))
        ix=row[raw[:,0]]
        mask=(ix>=0)&(raw[:,2]>=3)
        return ix[mask],raw[mask,1].astype('i'),(raw[mask,3]//86400+1).astype('i')
    raw=(am_root/'uids').read_bytes().splitlines()
    users=[r[0] for r in am_rows(d,'train')]
    selected={raw[u]:u for u in users}
    ix={u:i for i,u in enumerate(users)}
    items={};rows=[];cols=[];dates=[]
    # Retain all items' first events, including ties. the daily loader keeps only one per day, so read the same TSV here.
    with (am_root/d/'eligible.tsv').open('rb') as f:
        for line in f:
            u,seq=line.rstrip().split(b'\t')
            if u not in selected:continue
            i=ix[selected[u]]
            for elt in seq.split():
                key,t=elt.rsplit(b':',1)
                rows.append(i);cols.append(items.setdefault(key,len(items)));dates.append(int(t))
    return tuple(np.asarray(v,'i') for v in (rows,cols,dates))
def run(tag):
    big=tag=='expanded';ds=dataset(big)
    cuts=[14610,16071,16801,17167,17532] if big else [14975,15706,16071,16436,16801]
    stats={}
    for d,(ids,h) in ds.items():
        h.append(rolling_history(d,ids,big))
        h.append(sp.load_npz(store/tag/(d+'5')/'h.npz'))
    for s,(uids,hh) in ds.items():
        rr,cc,tt=read(tag,s)
        for j,t in enumerate(cuts,1):
            m=tt<t
            H=sp.csr_matrix((np.ones(m.sum(),'f'),(rr[m],cc[m])),shape=(len(uids),int(cc.max())+1))
            H.data.fill(1.)
            # Keep only columns seen by >= 2 source accounts. No later events enter counts.
            support=H.sum(0).A1;H=H[:,support>=2].tocsr()
            stats[s+str(j)]=dict(events=int(m.sum()),matched_items=int(H.shape[1]),usable=int(H.nnz),previous=int(hh[j].nnz))
            for d,(uids2,h) in ds.items():
                if d==s:continue
                dn=d+str(j);p=folder/tag/dn;p.mkdir(exist_ok=True,parents=True)
                base=(out if j<5 else store)/tag/dn
                z=np.load(base/(s+'ids.npz'))
                # Index the query with the same source ordering as pt_signals.
                q=np.load(store/tag/dn/'q.npz')
                names=list(q['names']) if j<5 else list(np.load(store/tag/dn/'sources.npy'))
                k=names.index(s)
                if (p/(str(k)+'_swap.npz')).exists():continue
                b=SimpleNamespace(domain=d,tag=tag,h=h,gids=uids2,n=h[j].shape[1])
                g=kernel(H,z['b'])
                for wrong in [False,True]:
                    a=source(b,j,s,q['ids'],q['x'],q['c'],wrong,g)
                    np.savez(p/(str(k)+('_swap' if wrong else '_real')+'.npz'),**a)
            print(tag,s,j,stats[s+str(j)],flush=True)
    (dst/(tag+'_rich_stats.json')).write_text(json.dumps(stats,indent=1))
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)
