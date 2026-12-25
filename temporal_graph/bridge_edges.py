"""Public interface is a sparse list of aligned peer weights from each source.
Every snapshot uses only interactions strictly before its prediction day."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys,time,json
import numpy as np
import scipy.sparse as sp
from renew_votes import matched_shuffle
from relation_edges import kernel
from cover_mbg_data import lookup
root=Path('private/bridge')
domains={'douban':['Book','Movie','Music'],'amazon':['CDs_and_Vinyl','Movies_and_TV','Books']}
seeds=[42,2026,2027]
def load(t,d,j):
    src=root/('forward' if j==6 else 'base')/t/(d+('' if j==6 else str(j))+'.npz')
    with np.load(src) as f:return dict(f)
def matrix(z):
    h=sp.csr_matrix((np.ones(len(z['item']),'f'),z['item'].copy(),z['offset'].copy()),shape=(len(z['uid']),int(z['n'])))
    h.sort_indices();return h
def directory(t,d,j):return root/'edges'/t/f'{d}{j}'
def build(t,d,j):
    path=directory(t,d,j);path.mkdir(exist_ok=True,parents=True)
    if (path/'done.json').exists():return
    start=time.time();info=[]
    z=load(t,d,j)
    assert z['day'].max()<int(z['cut'])
    h=matrix(z);x=z['x'];n=h.shape[1]
    r,k=np.where(x<n)
    daily=sp.csr_matrix((np.ones(len(r),'f'),(r,x[r,k])),shape=h.shape)
    a,v=lookup(daily)
    np.savez(path/'lookup.npz',a=a,v=v)
    for k,src in enumerate(v for v in domains[t] if v!=d):
        w=load(t,src,j)
        assert int(w['cut'])==int(z['cut']) and w['day'].max()<z['cut']
        _,a,b=np.intersect1d(z['uid'],w['uid'],return_indices=True)
        s=matrix(w)
        perm=matched_shuffle(np.diff(s.indptr)[b],15233+100*j+10*domains[t].index(d)+k)
        g=kernel(s,b)
        g=(sp.diags(1/(.12+g.sum(1).A1))@g).tocsr()
        proj=sp.csr_matrix((np.ones(len(a),'f'),(a,np.arange(len(a)))),shape=(h.shape[0],len(a)))
        for name,A in [('real',g),('wrong',g[perm][:,perm])]:
            E=(proj@A@proj.T).tocsr().astype('f')
            E.eliminate_zeros();E.sort_indices()
            sp.save_npz(path/f'{name}{k}.npz',E,compressed=False)
            info.append(dict(source=src,kind=name,n=len(a),active=int(np.count_nonzero(np.diff(E.indptr))),
                     edges=int(E.nnz),index_weight_bytes=8*int(E.nnz)))
    (path/'done.json').write_text(json.dumps(info,indent=1))
    print(t,d,j,[a['active'] for a in info],round(time.time()-start,1),flush=True)
if __name__=='__main__':
    # One worker, skip completed snapshots.
    for j in map(int,sys.argv[1:] or [4,5,6]):
        for t in domains:
            for d in domains[t]:build(t,d,j)
