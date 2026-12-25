"""Prefix-only voted item channels used at every supervised transition.
Rows are local training accounts. A message is not a function of its target."""
import bridge_edges as ed
from renew_votes import cast
import numpy as np,scipy.sparse as sp
import sys,time
from types import SimpleNamespace as NS
def prepare(t,d):
    z=ed.load(t,d,4);u=ed.load(t,d,5)
    path=ed.root/'channels'/t/d;path.mkdir(exist_ok=True,parents=True)
    h=ed.matrix(z)
    T=(sp.diags(1/h.sum(1).A1.clip(min=1))@h).tocsr()
    ix=np.flatnonzero((u['t'][:,1:]>=z['cut']).any(1))
    for kind in ('real','wrong'):
        for k in (0,1):
            f=path/f'{kind}{k}.npz'
            if f.exists():continue
            W=sp.load_npz(ed.directory(t,d,4)/f'{kind}{k}.npz')
            a=cast(W,T,ix,z['x'][ix])
            np.savez(f,rows=ix,**a)
    print(t,d,len(ix),flush=True)
def read(b,kind,rows):
    if b.j==4:
        path=ed.root/'channels'/b.t/b.domain
    else:path=ed.root/'trust'/'cache'/b.t/b.domain/str(b.j)
    bank=[]
    for k in (0,1):
        with np.load(path/f'{kind}{k}.npz') as z:
            if b.j==4:assert np.array_equal(rows,z['rows'])
            else:assert np.array_equal(rows,b.z['row'][b.z['y']>=0])
            W=sp.csr_matrix((z['values'],z['index'],z['offset']),shape=(len(rows),b.n))
            a=z['confidence'];prior=z['pi']
            eff=z['eff'] if b.j==4 else np.expm1(2*(z['features'][:,1]+1))
            if b.j!=4:
                E=sp.load_npz(ed.directory(b.t,b.domain,b.j)/f'{kind}{k}.npz')[rows]
                eff=a*a/(E.multiply(E).sum(1).A1+1.e-8)
            bank.append(NS(W=W,mass=a,eff=eff,pi=prior))
    return bank
def selected(m,rows,cols):
    v=m.W[rows]
    if cols.ndim==1:
        T=v[:,cols].toarray();bias=m.mass[rows,None]*m.pi[cols]
    else:
        ids=cols.clip(max=v.shape[1]-1)
        T=np.asarray(v[np.repeat(np.arange(len(rows)),ids.shape[1]),ids.ravel()]).reshape(ids.shape)
        bias=m.mass[rows,None]*m.pi[ids]
    return (T-np.log1p(bias/(.001+bias))).astype('f')
if __name__=='__main__':
    for t in ed.domains:
        for d in ed.domains[t]:prepare(t,d)
