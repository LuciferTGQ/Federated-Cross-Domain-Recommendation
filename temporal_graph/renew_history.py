"""Local statistical paths from dated prefixes. One user-item pair contributes at most once to incidence."""
from pathlib import Path
import os
import numpy as np, scipy.sparse as sp, time, sys
root=Path('private/renew')
domains=['CDs_and_Vinyl','Movies_and_TV','Books']
def load(year,d):
    with np.load(root/'frames'/str(year)/d/'data.npz') as f:return dict(f)
def build(year,d,*,dense=None,check=False):
    home=root/'history'/str(year)/d
    home.mkdir(exist_ok=True,parents=True)
    if dense is None:dense=os.environ.get('FEDCDR_STORE_DENSE')=='1'
    if (home/'prior.npz').exists() and not (dense or check):return
    t0=time.time()
    z=load(year,d);n=int(z['n']);U=len(z['uid'])
    h=sp.csr_matrix((np.ones(len(z['item']),'f'),z['item'].copy(),z['offset']),shape=(U,n));h.sort_indices()
    count=h.sum(0).A1
    norm=count**(-.5)
    days=z['cut']-z['day']
    def mass(w):return np.bincount(z['item'],weights=w,minlength=n)
    decay=mass(np.exp2(-days/365.));quarter=mass(np.exp2(-days/90.))
    young=mass(days<=365)
    share=(young+3*young.sum()/count.sum())/(count+3)
    popularity=np.log1p(decay)
    trend=np.log((decay+2*decay.sum()/count.sum())/(count+2)/(decay.sum()/count.sum()))
    fast=np.log((quarter+2*quarter.sum()/count.sum())/(count+2)/(quarter.sum()/count.sum()))-trend
    age=np.full(n,100000,'i');np.minimum.at(age,z['item'],days)
    # Last four representative items and a forward-only graph, no ordering within a day.
    Q=np.flatnonzero(z['y']>=0)
    uid=z['row'][Q];X=z['x'];T=z['t']
    seq=X[uid];k=z['length'][uid,None]-1-np.arange(seq.shape[1])
    ix,j=np.where((k>=0)&(k<4))
    w=np.exp2(-.5*k[ix,j]);w/=np.bincount(ix,weights=w)[ix]
    query=sp.csr_matrix((w.astype('f'),(ix,seq[ix,j])),shape=(len(uid),n))
    path=sp.csr_matrix((n,n),dtype='f')
    for off in range(1,X.shape[1]):
        i,j=np.where(X[:,off:]<n)
        if len(i)==0:continue
        prev=X[i,j];now=X[i,j+off]
        values=np.exp2(-.5*(off-1)-(z['cut']-T[i,j+off])/365.)*norm[prev]*norm[now]
        path+=sp.csr_matrix((values.astype('f'),(prev,now)),shape=(n,n))
    # Aggregate repeated queries; keep sparsity up to a small block.
    Z=h.multiply(norm).tocsr();tr=Z.T.tocsr()
    for name in (('knn','forward') if dense or check else ()):
        dest=home/(name+'.npy')
        if check:f=np.load(dest,mmap_mode='r')
        else:
            if dest.exists():continue
            tmp=home/'export.part.npy'
            if tmp.exists():raise FileExistsError(tmp)
            f=np.lib.format.open_memmap(tmp,mode='w+',shape=(len(uid),n),dtype='f')
        for start in range(0,len(uid),128):
            sl=slice(start,start+128)
            Y=query[sl]
            v=(((Y@tr)@Z) if name=='knn' else Y@path).toarray()
            np.log1p(v*100.,out=v)
            if check:assert np.array_equal(f[sl],v)
            else:f[sl]=v
        del f
        if not check:tmp.rename(dest)
    if (home/'prior.npz').exists():return
    np.savez(home/'prior.npz',q=Q,share=share.astype('f'),days=np.add.reduceat((days<=365).astype('i'),z['offset'][:-1]),
             item=np.stack([popularity,trend,fast,np.log1p(age)],axis=1).astype('f'))
    print(year,d,len(Q),n,int(time.time()-t0),flush=True)
if __name__=='__main__':
    for year in sys.argv[1:]:
        for d in domains:build(year,d)
