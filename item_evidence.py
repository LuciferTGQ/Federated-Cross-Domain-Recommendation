"""Fit source views locally and fit target item discriminants using only target training positives."""
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def train_matrix(path):
    pairs=np.loadtxt(path/"train_data.txt", dtype=np.int64)
    n,m=[int((path/f"num_{part}.txt").read_text()) for part in ("users","items")]
    x=sparse.csr_matrix((np.ones(len(pairs),np.float32),pairs.T),shape=(n,m))
    x.data[:]=1
    return x


def source_view(x, width=32):
    """Only this user matrix needs to leave the source; item coordinates stay local."""
    n=x.shape[0]
    row=np.maximum(x.sum(1).A1,1)**-.5
    idf=np.sqrt(np.log1p(n/(1+x.sum(0).A1)))
    weighted=x.multiply(row[:,None]).multiply(idf[None,:]).tocsr()
    u,s,_=randomized_svd(weighted,n_components=width,n_iter=5,random_state=17)
    return np.ascontiguousarray(u*s)


def whiten(raw,width=32):
    x=np.ascontiguousarray(raw-raw.mean(0))
    val,vec=np.linalg.eigh(x.T@x/len(x))
    val=val[-width:]; vec=vec[:,-width:]
    return np.ascontiguousarray((x@vec)/np.sqrt(val.clip(0)+max(val.mean(),1e-8)))


class ItemEvidence:
    def __init__(self,x,view):
        z=self.z=whiten(view)
        self.nuser=len(z)
        self.count=x.sum(0).A1.astype(np.float32)
        self.sums=np.asarray(x.T@z)
        self.sq=(self.sums**2).sum(1)
        self.norm=(z**2).sum(1)
        # Mean dot product of DISTINCT positive users, normalized by background energy.
        # Estimate prior between-item signal from training co-consumers only.
        pairs=(self.count.astype(float)*(self.count-1)).sum()
        signal=(self.sq.sum(dtype=float)-np.dot(x.sum(1).A1.astype(float),self.norm))/max(1,pairs)
        self.kappa=self.norm.mean()/max(signal,1e-8)

    def score(self,users,items,observed):
        """Leave the query's own target vote out, including for repeated targets."""
        z=self.z[users]; norm=self.norm[users,None]
        dot=np.einsum("bd,bkd->bk",z,self.sums[items])
        n=self.count[items]-observed
        den=n+self.kappa
        mean_dot=(dot-observed*norm)/den
        mean_norm=(self.sq[items]-observed*(2*dot-norm))/den**2
        return mean_dot-.5*mean_norm

