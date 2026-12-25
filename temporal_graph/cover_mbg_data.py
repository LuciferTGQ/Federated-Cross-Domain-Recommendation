"""Official MBG input and exact negative stream. Nothing matches user IDs across domains."""
from pathlib import Path
import numpy as np,scipy.sparse as sp,time,json,hashlib
home=Path('private/coverage/mbg')
data=Path('private/seq')
ds=('Movies','Books','Games')
def read(d,t):
    rows=[list(map(int,x.split())) for x in (data/d/(t+'_data.txt')).read_text().splitlines()]
    n=int((data/d/'num_items.txt').read_text())
    X=np.full((len(rows),16),n,dtype='i')
    u=[];lens=[]
    for i,r in enumerate(rows):
        u.append(r[0]);lens.append(len(r)-1)
        X[i,:len(r)-1]=r[1:]
    return np.asarray(u,'i'),X,np.asarray(lens),n
def chart(X,n):
    r,k=np.where(X<n)
    z=sp.csr_matrix((np.ones(len(r),'f'),(r,X[r,k])),shape=(len(X),n))
    z.data.fill(1.)
    return z
def lookup(H):
    n=H.shape[1];deg=H.sum(0).A1.clip(min=1)
    h=H.multiply(deg**(-.5)).tocsr()
    W=sp.diags(1/H.sum(1).A1.clip(min=1)-1/H.nnz)@h
    G=(h.T@W).tocsr();G.setdiag(0);G.eliminate_zeros()
    idx=np.zeros((n+1,128),'i');v=np.zeros_like(idx,'f')
    for i,(a,b) in enumerate(zip(G.indptr,G.indptr[1:])):
        x=G.data[a:b];keep=np.arange(len(x)) if len(x)<=128 else np.argsort(-x,kind='stable')[:128]
        idx[i,:len(keep)]=G.indices[a+keep];v[i,:len(keep)]=G.data[a+keep]
    return idx,v
def build():
    start=time.time()
    ref=Path('private/mbg-paper/FedDCSR/console.log').read_text(errors='ignore')
    rng=np.random.RandomState(42)
    report={}
    for d in ds:
        p=home/d;p.mkdir(exist_ok=True,parents=True)
        u,X,lens,n=read(d,'train')
        report[d]=dict(n=n,seq=len(X),train_events=int(lens.sum()))
        for t in ['valid','test']:
            v,a,l,_=read(d,t)
            c=np.empty((len(l),1000),'i')
            c[:,0]=a[np.arange(len(l)),l-1]
            for j,y in enumerate(c[:,0]):
                neg=rng.randint(0,n,999)
                while (neg==y).any():
                    ok=neg[neg!=y]
                    neg=np.r_[ok,rng.randint(0,n,len(neg)-len(ok))]
                c[j,1:]=neg
            digest=hashlib.sha256(c[:,1:].tobytes()).hexdigest()
            assert f'Panel {d} {t} {digest}' in ref,(d,t,digest)
            a[np.arange(len(l)),l-1]=n
            np.savez(p/(t+'.npz'),ids=v,x=a[:,:15],c=c)
            report[d][t]=dict(fingerprint=digest,queries=len(l),unknown_user=int(sum(~np.isin(v,u))),
                repeats=int(np.any(a==c[:,:1],1).sum()))
        U=int((data/d/'item_users.txt').read_text())
        for k,w in enumerate([2,5,16],1):
            # Local account incidence for the HCDR encoder. Co-occurrence is measured within sessions.
            s=chart(X[:,:w],n)
            h=sp.csr_matrix((np.ones(len(X),'f'),(u,np.arange(len(X)))),shape=(U,len(X)))@s
            h=h.tocsr();h.data.fill(1.)
            sp.save_npz(p/f'h{k}.npz',h)
            idx,z=lookup(s)
            np.savez(p/f'look{k}.npz',idx=idx,v=z)
        print(d,report[d],round(time.time()-start,1),flush=True)
    (home/'manifest.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':build()
