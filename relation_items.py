"""Source-local sparse neighbors; target-local likelihood training and item likelihood ratios."""
from pathlib import Path

import numpy as np
from scipy import sparse
from item_evidence import train_matrix


def neighbors(x,k=32):
    n,m=x.shape
    inv=np.log1p(n/(1+x.sum(0).A1))
    z=x.multiply(np.sqrt(inv)[None,:]).tocsr()
    norm=np.sqrt(z.power(2).sum(1).A1)
    z=sparse.diags(1/np.maximum(norm,1e-8)) @ z
    values=[]; columns=[]; lengths=[]
    for start in range(0,n,128):
        rows=(z[start:start+128] @ z.T).tocsr()
        for row in range(rows.shape[0]):
            b,e=rows.indptr[row:row+2]; ids=rows.indices[b:e]; val=rows.data[b:e]
            good=(ids!=start+row)&(val>0)
            ids,val=ids[good],val[good]
            order=np.lexsort((ids,-val))[:k]
            v=val[order]
            lengths.append(len(v));columns.extend(ids[order]);values.extend(v/max(v.sum(),1e-12))
    return sparse.csr_matrix((np.asarray(values,np.float32),np.asarray(columns,np.int32),
                              np.r_[0,np.cumsum(lengths)]),(n,n))


def upload(path,out):
    if not out.exists():
        sparse.save_npz(out,neighbors(train_matrix(path)))
    return sparse.load_npz(out)


def entries(x,rows,items):
    return np.asarray(x[rows.ravel(),items.ravel()]).reshape(items.shape)


def mixture(ratios,weight):
    # Dirichlet(2) adds one effective user per component. All rows include the positive background.
    eta=np.full(ratios.shape[1],1/ratios.shape[1])
    for it in range(400):
        responsibilities=ratios*eta
        responsibilities/=responsibilities.sum(1,keepdims=True)
        updated=weight @ responsibilities+1
        updated/=updated.sum()
        if np.max(np.abs(updated-eta))<1e-7:break
        eta=updated
    return updated


class TargetMixture:
    def __init__(self,x,graphs,own):
        self.n,self.m=x.shape
        self.degree=np.maximum(x.sum(1).A1,1)
        h=sparse.diags(1/self.degree) @ x
        self.mass=h.sum(0).A1
        self.joint={k:(g @ h).tocsr() for k,g in graphs.items()}
        self.empty={k:np.diff(g.indptr)==0 for k,g in graphs.items()}
        self.sources=[k for k in graphs if k!=own];self.own=own
        u,i=x.nonzero()
        p=self.background(u,i,np.ones(len(i)))
        ratio={k:np.where(self.empty[k][u],1,entries(v,u,i)/p) for k,v in self.joint.items()}
        # Local graph may otherwise contain the very item whose training probability is measured.
        fold=np.random.default_rng(17).permutation(self.m)%2
        for side in (0,1):
            g=neighbors(x.multiply((fold!=side)[None,:]).tocsr())
            v=(g @ h).tocsr()
            use=fold[i]==side; users,items=u[use],i[use]
            ratio[own][use]=np.where(np.diff(g.indptr)[users]==0,1,entries(v,users,items)/p[use])
        self.weights={}
        for name,keys in (("ext",self.sources),("local",[own]),("combined",[own,*self.sources])):
            self.weights[name]=mixture(np.column_stack([np.ones(len(i)),*(ratio[k] for k in keys)]),
                                       1/self.degree[u])

    def background(self,u,i,observed):
        return (np.maximum(0,self.mass[i]-observed/self.degree[u])+1/self.m)/self.n

    def predict(self,users,items,seen):
        u=np.broadcast_to(users[:,None],items.shape)
        p=self.background(u,items,seen)
        ratio={k:np.where(self.empty[k][u],1,entries(v,u,items)/p) for k,v in self.joint.items()}
        out={}
        for name,keys in (("ext",self.sources),("local",[self.own]),("combined",[self.own,*self.sources])):
            eta=self.weights[name]
            out[name]=np.log(eta[0]+sum(b*ratio[k] for k,b in zip(keys,eta[1:])))
        equal=self.weights["ext"]
        out["equal"]=np.log(equal[0]+(1-equal[0])*sum(ratio[k] for k in self.sources)/len(self.sources))
        return out

