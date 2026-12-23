"""Snapshots: union of original user IDs across domains, edges strictly before cutoff."""
import sys,json,hashlib
import numpy as np, scipy.sparse as sp
from sequence import root,out,dom,records,stats,shop,amazon
sys.path.insert(0,'work')
from local_graph import LocalGraph
dayfile='train_seconds.json' if shop else 'train_days.json'
END=21*86400 if shop else int(np.datetime64('2016-01-01' if amazon else '2014-01-01').astype(int))
def operator(h):
    with np.errstate(divide='ignore',invalid='ignore'):
        a=LocalGraph.fedhcdr_construct_hyper_A_from_H(None,h)
    a=a.tocsr().astype('f')
    a.eliminate_zeros()
    assert np.isfinite(a.data).all()
    return a
def data_all():
    rows=[records(d,'train') for d in dom]
    ids=sorted({r[0] for rs in rows for r in rs})
    uid={u:j for j,u in enumerate(ids)}
    ds=[]
    for d,rs in zip(dom,rows):
        p=root/d
        n=int((p/'num_items.txt').read_text())
        days=json.loads((p/dayfile).read_bytes())
        edges=[]
        meta=json.loads(open('temporal_graph/'+out.name+'_manifest.json' if amazon else 'shop/data.json' if shop else 'sequential/data.json').read())['domains'][d]
        for fn,digest in meta['sha256'].items():
            assert hashlib.sha256((p/fn).read_bytes()).hexdigest()==digest
        for (u,*x),tt in zip(rs,days,strict=True):
            t=[a for a in tt if a<END]
            assert len(t)==len(x) and np.all(np.diff(t)>0)
            edges.extend(zip([uid[u]]*len(x),x,t))
        ev=np.asarray(edges,dtype=int)
        ds.append((ev,len(uid),n))
    return uid,ds
def incidence(g,cut):
    events,m,n=g
    u,i,_=events[events[:,2]<cut].T
    return sp.csr_matrix((np.ones(len(i),'f'),(u,i)),shape=(m,n))
def evaluation(uid,d,part,n):
    rows=records(d,part)
    us=np.array([uid[r[0]] for r in rows])
    x=sp.csr_matrix((np.ones(sum(len(r)-2 for r in rows),'f'),
                     ([i for i,r in enumerate(rows) for _ in r[1:-1]],[a for r in rows for a in r[1:-1]])),shape=(len(rows),n))
    c=np.column_stack(([r[-1] for r in rows],np.load(root/d/(part+'_neg.npy'))))
    return us,x,c
def take(a,c):
    return np.take_along_axis(a.toarray(),c,axis=1)
def prepare():
    out.mkdir(parents=True,exist_ok=True)
    uid,ds=data_all()
    H=[incidence(g,END) for g in ds]
    seen=np.array([np.diff(h.indptr)>0 for h in H])
    shared=seen.sum(0)>1
    A=[operator(h) for h in H]
    for i,d in enumerate(dom):
        h=H[i]
        adj=operator(h.T.tocsr())
        local=adj.copy()
        local.setdiag(0);local.eliminate_zeros()
        cross=sum(a for j,a in enumerate(A) if j!=i).tocsr()
        cross.setdiag(0);cross.eliminate_zeros()
        cross=sp.diags(1/np.maximum(cross.sum(1).A1,1e-6))@cross
        rng=np.random.default_rng(178)
        perm=np.arange(len(uid))
        degree=sum(np.diff(z.indptr) for j,z in enumerate(H) if j!=i)
        for k in np.unique(degree[shared]):
            ix=np.flatnonzero((degree==k)&shared&seen[i])
            if len(ix)>1:
                order=rng.permutation(ix);perm[order]=np.roll(order,1)
        for part in ('valid','test'):
            u,x,c=evaluation(uid,d,part,h.shape[1])
            # Leave the user's own vote out in both the matched and shuffled conditions.
            a=take(x@local,c)
            b=take(cross[u]@h,c)
            sh=take(cross[perm[u]]@h,c) # target-domain candidates exclude every history item of u
            np.savez(out/(d+part+'.npz'),users=u,overlap=shared[u],
                     graph=np.log1p(100*a),cross=np.log1p(100*b),shuf=np.log1p(100*sh))
            print(d,part,len(u),shared[u].sum(),flush=True)
if __name__=='__main__':prepare()
