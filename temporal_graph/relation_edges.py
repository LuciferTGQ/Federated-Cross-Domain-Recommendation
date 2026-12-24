"""Source-side sparse kernels. Only IDs/weights of overlapping accounts leave a source."""
import json,sys,time
from pathlib import Path
import scipy.sparse as sp
import numpy as np
root=Path('private/relations')
def data(big):
    if big:
        base=Path('private/expanded-encoder')
        return {d:(np.load(base/(d+'3')/'queries.npz')['uid'],
                   [None]+[sp.load_npz(base/(d+str(j))/'h.npz').astype('f').tocsr() for j in range(1,4)])
                for d in ['CDs_and_Vinyl','Books','Movies_and_TV']}
    from graph import data_all,incidence,records,dom,END
    uid,graphs=data_all()
    res={}
    for d,g in zip(dom,graphs):
        ids=np.array([uid[r[0]] for r in records(d,'train')])
        res[d]=(ids,[None]+[incidence(g,t)[ids] for t in [14975,15706,END]])
    return res
def shuffled(length,rng):
    # Derangement among equally active accounts. Fixed singletons remain in place.
    result=np.arange(len(length))
    for k in np.unique(length):
        ix=rng.permutation(np.flatnonzero(length==k))
        result[ix]=np.roll(ix,1)
    return result
def top_k(a,k):
    if not a.nnz:return a
    # Sort descending within row; deterministic tie break by source account.
    row=np.repeat(np.arange(a.shape[0]),np.diff(a.indptr))
    ix=np.lexsort((a.indices,-a.data,row))
    ok=(np.arange(len(ix))-a.indptr[row[ix]])<k
    u=ix[ok]
    return sp.csr_matrix((a.data[u],(row[u],a.indices[u])),shape=a.shape)
def kernel(h,ix):
    # Frequency correction and length normalization. Downweight single
    # coincidences from ubiquitous items. No target items at the sender.
    x=h[ix].multiply((h.sum(0).A1+4)**(-.25)).tocsr()
    x=sp.diags(1/np.sqrt(x.multiply(x).sum(1).A1+.1))@x
    t=x.T.tocsr(); parts=[]
    for i in range(0,len(ix),256):
        m=(x[i:i+256]@t).tocsr()
        row=np.repeat(np.arange(i,i+m.shape[0]),np.diff(m.indptr))
        m.data[row==m.indices]=0;m.eliminate_zeros()
        m=top_k(m,96);m.data**=2
        parts.append(m)
    return sp.vstack(parts,format='csr')
def rolling_history(d,ids,big):
    if big:
        p=Path('private/expanded-encoder')/(d+'4')
        assert np.array_equal(ids,np.load(p/'queries.npz')['uid'])
        return sp.load_npz(p/'h.npz').astype('f').tocsr()
    from neighbor_data import metadata
    ref,h=metadata(d,4)
    lookup={v:i for i,v in enumerate(ref)}
    return h[[lookup[v] for v in ids]].tocsr()
def build(big,tag):
    states=data(big);start=time.time()
    for d,(ids,hs) in states.items():hs.append(rolling_history(d,ids,big))
    for j in (3,2,1,4):
        for di,(d,(ids,hist)) in enumerate(states.items()):
            path=root/tag/(d+str(j));path.mkdir(exist_ok=True,parents=True)
            if (path/'edges.json').exists():continue
            y=hist[j];summary={}
            for si,(s,(uids,sh)) in enumerate(states.items()):
                if s==d:continue
                a,b=np.intersect1d(ids,uids,return_indices=True)[1:]
                act=(np.diff(y.indptr)[a]>0)&(np.diff(sh[j].indptr)[b]>0)
                a,b=a[act],b[act]
                k=kernel(sh[j],b)
                p=shuffled(np.diff(sh[j].indptr)[b],np.random.default_rng(517+di*10+si+j*100))
                np.savez(path/(s+'ids.npz'),a=a,b=b,p=p)
                sp.save_npz(path/(s+'.npz'),k,compressed=False)
                summary[s]=dict(shared=len(a),moved=int((p!=np.arange(len(p))).sum()),edges=k.nnz,
                                rows=int((np.diff(k.indptr)>0).sum()))
            (path/'edges.json').write_text(json.dumps(summary))
            print(d,j,summary,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for dataset in sys.argv[1:]:build(dataset=='expanded',dataset)
