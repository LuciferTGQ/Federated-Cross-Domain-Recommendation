"""Fixed graph readouts on Amazon. Test history may include 2016, statistics end in 2015."""
import json,time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
base=Path('private/expanded-encoder')
def make(d,weights,rolling=False,validation=False):
    src=base/(d+'3');p=Path('private/relations/expanded')/(d+'3')
    if rolling:src=base/(d+'4')
    stamp=p/('rolling_ready' if rolling else 'ready')
    if validation:stamp=p/'validation_ready'
    if stamp.exists():return
    q=np.load(src/'queries.npz')
    t=q if validation else np.load(base/(d+'4')/'queries.npz')
    x=t['x'];n=len(q['count']);r,c=np.where(x<n)
    h=sp.csr_matrix((np.ones(len(r),'f'),(r,x[r,c])),shape=(len(x),n))
    last=x[np.arange(len(x)),t['pos']]
    g=[sp.load_npz(src/(k+'.npz')).tocsr() for k in ['g','f','tau']]
    common=np.stack([np.log1p(q['count']),q['trend'],q['fast']]).astype('f2').astype('f')
    w=np.array([weights[k] for k in ['direction','time']],'f')
    bias=w[:,[0,5,6]]@common
    if not rolling and not validation:
        val=np.load(src/'rank.npy',mmap_mode='r')
        a=np.zeros((2,*val.shape[:2]),'f')
        for i in range(0,len(val),256):
            sl=slice(i,i+256);v=val[sl].astype('f')
            a[:,sl]=np.einsum('ijk,rk->rij',v,w)
        np.save(p/'valid_prior.npy',a);del a,val
    else:
        w=w[1:];bias=bias[1:]
    name='rolling.npy' if rolling else 'test_prior.npy'
    if validation:name='valid_full.npy'
    y=np.lib.format.open_memmap(p/name,mode='w+',shape=(len(x),len(w),n),dtype='f')
    for i in range(0,len(x),160):
        sl=slice(i,i+160);b=np.broadcast_to(bias,(len(x[sl]),len(w),n)).copy()
        for j,op in zip([1,2,7],g):
            for k,v in [(j,h[sl]@op),(j+(1 if j==7 else 2),op[last[sl]])]:
                v=v.tocoo()
                u=np.log1p(100*v.data).astype('f2').astype('f')
                for m,coef in enumerate(w[:,k]):
                    if coef:b[v.row,m,v.col]+=coef*u
        y[sl]=b
    del y
    stamp.write_text('observed to 2017' if rolling else 'train end')
if __name__=='__main__':
    start=time.time()
    for d,w in json.loads(Path('temporal_graph/flow/wide_init.json').read_text()).items():
        make(d,w);make(d,w,True);make(d,w,validation=True);print(d,time.time()-start,flush=True)
