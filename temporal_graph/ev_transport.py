"""Receiver-side cross-domain walks. Keep no user graph exports or catalog score matrices."""
from ev_signals import *
def cache(t,d,j,s):return home/'walk'/t/f'{d}_{j}_{s}.npz'
def neighborhood(X):
    # Exact deterministic nearest neighbors with ties by user index.
    B=X.T.tocsr();parts=[]
    for i in range(0,X.shape[0],96):
        m=(X[i:i+96]@B).tocsr()
        m.data[m.indices==np.repeat(np.arange(i,i+m.shape[0]),np.diff(m.indptr))]=0
        m.eliminate_zeros()
        # Partition each row to avoid sorting all common-popularity ties.
        if m.nnz:
            for r in range(m.shape[0]):
                a,b=m.indptr[r:r+2]
                if b-a<=96:continue
                row=m.data[a:b]
                cut=np.partition(row,len(row)-96)[len(row)-96]
                row[row<cut]=0
                if (row>0).sum()>96:
                    tie=np.flatnonzero(row==cut)
                    row[tie[np.argsort(m.indices[a:b][tie])[96-(row>cut).sum():]]]=0
            m.eliminate_zeros();m.data**=2
        parts.append(m)
    A=sp.vstack(parts,format='csr')
    return (sp.diags(1/(.12+A.sum(1).A1))@A).tocsr()
def send(A,B,T,pi,rows,cols,dest,key):
    # The second hop cannot send the receiver its own history. The remaining
    # mass is retained as confidence. A small background prior limits rare votes.
    for s in seeds:dest[s][key]=np.empty(cols[s].shape,'e')
    for i in range(0,len(rows),64):
        q=slice(i,i+64);r=rows[q]
        P=(A[r]@B).tocsr()
        P.data[np.repeat(r,np.diff(P.indptr))==P.indices]=0
        P.eliminate_zeros()
        mass=P.sum(1).A1
        V=(P@T).toarray()
        for s in seeds:
            c=cols[s][q]
            obs=np.take_along_axis(V,c,1)
            bg=mass[:,None]*pi[c]
            dest[s][key][q]=np.arcsinh((obs-bg)/(.0001+bg))
        del V
def make(t,d,j):
    if t=='douban' and d=='Movie' and j in [10,11]:return
    if all(cache(t,d,j,s).exists() for s in seeds):return
    start=time.time()
    z=rd.data(t,d,j);cols={}
    for s in seeds:
        with np.load(panel(t,d,j,s)) as f:
            assert int(f['cut'])==z['cut'] and z['day'].max()<int(z['cut'])
            cols[s]=f['cols'];uid=f['uid']
    ix=dict(zip(z['uid'],range(len(z['uid']))));rows=np.array([ix[x] for x in uid])
    H=matrix(z);w=(.25+.75*np.exp2((z['day']-z['cut'])/365.)).astype('f')
    T=sp.csr_matrix((w,z['item'].copy(),z['offset'].copy()),shape=H.shape)
    T.sort_indices();T=(sp.diags(1/T.sum(1).A1.clip(1))@T).tocsr()
    pi=np.asarray(T.sum(0)).ravel()/max(1.,T.sum())
    X=T.multiply((H.sum(0).A1+4)**(-.25)).tocsr()
    X=(sp.diags(1/np.sqrt(X.multiply(X).sum(1).A1+1e-8))@X).tocsr()
    L=neighborhood(X)
    dest={s:{} for s in seeds}
    send(L,L,T,pi,rows,cols,dest,'ll')
    graphs=[pairs(t,d,j,z,k,name) for k,name in enumerate(x for x in domains[t] if x!=d)]
    for key,(a,b) in zip(['real','swap'],zip(*graphs)):
        K=(a+b)*.5
        send(L,K,T,pi,rows,cols,dest,key+'_lk')
        send(K,L,T,pi,rows,cols,dest,key+'_kl')
    for s in seeds:
        f=cache(t,d,j,s);f.parent.mkdir(exist_ok=True,parents=True)
        tmp=f.with_suffix('.tmp.npz')
        np.savez(tmp,uid=uid,**dest[s]);tmp.replace(f)
    print(t,d,j,len(rows),round(time.time()-start,2),flush=True)
if __name__=='__main__':
    for t,js in {t:a+hold[t] for t,a in plans().items()}.items():
        for j in js:
            for d in domains[t]:
                make(t,d,j);gc.collect()
