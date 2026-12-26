"""Receiver checks each outside peer on observable local taste before reading its votes.
No outcomes in similarities, item priors or negative controls. Temporary top-512 features only.
"""
import sys, time, gc
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import rank_data as rd
from bridge_edges import domains, seeds, matrix
from relation_edges import kernel,top_k
from renew_votes import matched_shuffle
home=Path('private/evidence')
def panel(t,d,j,s):return Path('private/reliable/panels')/t/f'{d}_{j}_{s}.npz'
def file(t,d,j,s):return home/'features'/t/f'{d}_{j}_{s}.npz'
def plans():
    return {'amazon':[41,42,43,6,7,21,22],'douban':[5,6,7,8,9,10,11]}
hold={'douban':[30,31,32],'amazon':[52,53]}
def pairs(t,d,j,z,k,name):
    if j in (5,6,41,42,43):
        from rank_peer import graph
        return [graph(t,d,j,z,k,name,w) for w in (False,True)]
    src=rd.data(t,name,j)
    assert int(z['cut'])==int(src['cut']) and src['day'].max()<int(z['cut'])
    _,a,b=np.intersect1d(z['uid'],src['uid'],return_indices=True)
    perm=matched_shuffle(np.diff(src['offset'])[b],15233+100*j+10*domains[t].index(d)+k)
    K=kernel(matrix(src),b)
    K=(sp.diags(1/(.12+K.sum(1).A1))@K).tocsr()
    P=sp.csr_matrix((np.ones(len(a),'f'),(a,np.arange(len(a)))),shape=(len(z['uid']),len(a)))
    return [(P@G@P.T).tocsr() for G in (K,K[perm][:,perm])]
def votes(A,T,pi,col,dest,key):
    # A is query x local users; T is a local user distribution over domain items.
    mass=A.sum(1).A1.clip(0)
    for s in seeds:dest[s][key]=np.empty(col[s].shape,'e')
    for a in range(0,len(mass),384):
        sl=slice(a,a+384);v=(A[sl]@T).tocsr()
        v.sort_indices()
        for s in seeds:
            c=col[s][sl]
            raw=np.zeros(c.shape,dtype=v.dtype)
            for i,cc in enumerate(c):
                start,end=v.indptr[i:i+2]
                ix=v.indices[start:end]
                if not len(ix): continue
                pos=np.searchsorted(ix,cc).clip(max=len(ix)-1)
                raw[i]=v.data[start+pos]*(ix[pos]==cc)
            bg=mass[sl,None]*pi[c]
            # Saturation limits a single peer's influence. A row with no edges has zero update.
            dest[s][key][sl]=np.arcsinh(raw/(.001+bg))-np.arcsinh(bg/(.001+bg))
def generate(t,d,j):
    if t=='douban' and d=='Movie' and j in (10,11):return
    if all(file(t,d,j,s).exists() for s in seeds):return
    start=time.time();print('start',t,d,j,flush=True)
    z=rd.data(t,d,j);n=int(z['n'])
    assert z['day'].max()<int(z['cut'])
    col={};dest={s:{} for s in seeds}
    for s in seeds:
        with np.load(panel(t,d,j,s)) as f:
            uid=f['uid'];col[s]=f['cols']
            assert int(f['cut'])==int(z['cut'])
    ids=dict(zip(z['uid'],range(len(z['uid']))));rows=np.array([ids[i] for i in uid])
    H=matrix(z)
    # T is an age-weighted item distribution with a long-tail floor.
    w=(.25+.75*np.exp2((z['day']-z['cut'])/365.)).astype('f')
    T=sp.csr_matrix((w,z['item'].copy(),z['offset'].copy()),shape=H.shape)
    T.sort_indices()
    T=(sp.diags(1/T.sum(1).A1.clip(1))@T).tocsr()
    pi=np.asarray(T.sum(0)).ravel()/max(1.,T.sum())
    # Receiver-side similarity is also tested on its own as a local-only control.
    X=T.multiply((H.sum(0).A1+4)**(-.25)).tocsr()
    X=(sp.diags(1/np.sqrt(X.multiply(X).sum(1).A1+1e-8))@X).tocsr()
    Z=X.T.tocsr();L=[];g=[]
    for k,name in enumerate(x for x in domains[t] if x!=d):
        g.append([m[rows] for m in pairs(t,d,j,z,k,name)])
    K=[(x+y)*.5 for x,y in zip(*g)]
    C=[[],[]]
    for a in range(0,len(rows),160):
        sl=slice(a,a+160);r=rows[sl]
        m=(X[r]@Z).tocsr()
        m.data[np.repeat(r,np.diff(m.indptr))==m.indices]=0;m.eliminate_zeros()
        for b,A in enumerate(K):
            # Keep only external pairs with some common taste locally. Smooth weak overlaps.
            p=m.multiply(A[sl]).tocsr()
            C[b].append(p)
        m=top_k(m,96);m.data**=2
        L.append(m)
    L=sp.vstack(L,format='csr')
    L=sp.diags(1/(.12+L.sum(1).A1))@L
    votes(L,T,pi,col,dest,'local')
    for b,label in enumerate(['real','swap']):
        A=K[b]
        U=sp.vstack(C[b],format='csr')
        # Retain 0 mass for no overlap; shrink toward zero as corroboration vanishes.
        m=U.sum(1).A1;norm=A.sum(1).A1
        h=np.column_stack([norm,m/(norm+.001),m/(m+.025)]).astype('f')
        for s in seeds:dest[s][label+'_x']=h
        votes(A,T,pi,col,dest,label+'_raw')
        votes(sp.diags(1/(m+.025))@U,T,pi,col,dest,label+'_check')
    for s in seeds:
        f=file(t,d,j,s);f.parent.mkdir(exist_ok=True,parents=True)
        np.savez(f,uid=uid,**dest[s])
    print(t,d,j,len(rows),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for t,js in (hold if 'hold' in sys.argv else plans()).items():
        for j in js:
            for d in domains[t]:
                generate(t,d,j);gc.collect()
