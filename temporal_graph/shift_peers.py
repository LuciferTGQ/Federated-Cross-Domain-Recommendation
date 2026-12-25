"""Separate recent target retrieval from cross-domain transfer, with matched data availability."""
from shift_style import *
import scipy.sparse as sp
import time
def top_k(m,k):
    # Select per row, equivalent to sorting on (-value, column), without sorting all edges.
    idx=[]
    for a,b in zip(m.indptr,m.indptr[1:]):
        if b-a<=k:idx.append(np.arange(a,b));continue
        vals=m.data[a:b]
        t=np.partition(vals,len(vals)-k)[-k]
        keep=np.flatnonzero(vals>t);equal=np.flatnonzero(vals==t)
        if len(equal)+len(keep)>k:
            equal=equal[np.argsort(m.indices[a+equal])[:k-len(keep)]]
        idx.append(a+np.concatenate((keep,equal)))
    kept=np.concatenate(idx)
    ptr=np.r_[0,np.cumsum(np.minimum(k,np.diff(m.indptr)))]
    r=sp.csr_matrix((m.data[kept],m.indices[kept],ptr),shape=m.shape)
    r.sort_indices()
    return r
def norm(h):
    return (sp.diags(1/np.sqrt(h.multiply(h).sum(1).A1+.02))@h).tocsr()
def recent(H,query,rows,position,scope):
    # Query interests are dated relative to the user's own last active day.
    A=H[rows]
    scale=(H.getnnz(axis=0)+4.)**(-.25)
    profile=norm(A.multiply(scale.astype('f')))
    X=profile[query] if scope=='remote' else norm(position.multiply(scale.astype('f')))
    tr=profile.T.tocsr()
    v=[]
    for b in range(0,len(query),256):
        sl=slice(b,b+256)
        m=(X[sl]@tr).tocsr()
        owner=np.repeat(query[sl],np.diff(m.indptr))
        m.data[owner==m.indices]=0;m.eliminate_zeros()
        k=top_k(m,96)
        k.data**=2
        v.append(k)
    S=sp.vstack(v,format='csr')
    return (sp.diags(1/(.12+S.sum(1).A1))@S).tocsr()
def rows_to_votes(A,T,pi,q,confidence):
    # pi is unconditional among aligned users, independent of which accounts are evaluated.
    M=(A@T).tocsr();M.sum_duplicates()
    r=np.repeat(np.arange(M.shape[0]),np.diff(M.indptr))
    val=confidence[r]*pi[M.indices]
    M.data=np.log1p(M.data/(.001+val)).astype('f')
    x=q['x'];ok=x<T.shape[1];col=x.clip(max=T.shape[1]-1)
    prev=np.asarray(M[np.repeat(np.arange(len(x)),x.shape[1]),col.ravel()]).reshape(col.shape)
    z=confidence[:,None]*pi[col];hist=(prev-np.log1p(z/(.001+z)))*ok
    length=ok.sum(1)
    w=np.exp2(-np.maximum(0,length[:,None]-1-np.arange(x.shape[1]))/2)*ok
    w=w/w.sum(1,keepdims=True)
    last=(hist*w).sum(1);overall=hist.sum(1)/length
    eff=confidence**2/(A.multiply(A).sum(1).A1+1.e-8)
    return dict(index=M.indices,values=M.data,offset=M.indptr,confidence=confidence,pi=pi,
                agree=overall,change=last-overall,eff=eff)
def build(tag):
    tag,*windows=tag.split(':')
    t0=time.time()
    folder=root/tag/'recent';folder.mkdir(exist_ok=True,parents=True)
    ds=domains(tag)
    for d in ds:
        if (folder/f'{d}5.npz').exists():continue
        U,N,r,i,t=raw(tag,d)
        for j in (3,4,5):
            now=cut(tag,j);ix=t<now
            # Long memory floor. More weight on interactions in the latest year.
            h=sp.csr_matrix(((.25+.75*np.exp2(-(now-t[ix])/365)).astype('f'),(r[ix],i[ix])),shape=(U,N))
            sp.save_npz(folder/f'{d}{j}.npz',h,compressed=False)
    for j in (list(map(int,windows)) or [3,4,5]):
        states={d:sp.load_npz(folder/f'{d}{j}.npz') for d in ds}
        for d in ds:
            stem=d+str(j)
            p=folder/stem;p.mkdir(exist_ok=True)
            h=states[d]
            Q=np.load(source/tag/stem/'q.npz')
            names=list(Q['names']) if j<5 else list(np.load(source/tag/stem/'sources.npy'))
            ids=Q['ids']
            x=Q['x'];ok=x<h.shape[1]
            r,k=np.where(ok)
            a=(.25+.75*np.exp2(-(ok.sum(1)[r]-1-k)/3.)).astype('f')
            seq=sp.csr_matrix((a,(r,x[r,k])),shape=(len(ids),h.shape[1]))
            P=(sp.diags(1/h.sum(1).A1.clip(min=1))@h).tocsr()
            local=p/'local.npz'
            if not local.exists():
                K=recent(h,ids,np.arange(h.shape[0]),seq,'target')
                np.savez(local,**rows_to_votes(K,P,P.mean(0).A1,Q,K.sum(1).A1))
            for si,s in enumerate(names):
                if (p/f'swap{si}.npz').exists():continue
                loc=source if j==5 else source.parent/'relations'
                z=np.load(loc/tag/stem/(s+'ids.npz'));ix=z['a'];orig=z['b']
                inv=np.full(h.shape[0],-1,'i');inv[ix]=np.arange(len(ix))
                use=np.flatnonzero(inv[ids]>=0)
                aligned=inv[ids[use]]
                needed=np.unique(np.r_[aligned,z['p'][aligned]])
                key=recent(states[s],needed,orig,None,'remote')
                remap=sp.csr_matrix((np.ones(len(needed),'f'),(needed,np.arange(len(needed)))),shape=(len(ix),len(needed)))
                key=(remap@key).tocsr()
                T=P[ix];pi=T.mean(0).A1
                assign=sp.csr_matrix((np.ones(len(use),'f'),(use,aligned)),shape=(len(ids),len(ix)))
                for w,kernel in [('real',key),('swap',key[z['p']][:,z['p']])]:
                    K=(assign@kernel).tocsr()
                    np.savez(p/f'{w}{si}.npz',**rows_to_votes(K,T,pi,Q,K.sum(1).A1))
            print(tag,d,j,int(time.time()-t0),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:build(tag)
