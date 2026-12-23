"""Frozen chronological incidence matrices, with the actual FedHCDR preprocessing."""
import sys, json, torch, numpy as np
from types import SimpleNamespace
from graph import data_all,incidence,operator,END,dayfile,LocalGraph
from sequence import root,out,dom,records,shop,amazon
steps=8
cuts=([0,7*86400,14*86400,END] if shop else [0,int(np.datetime64('2011-01-01').astype(int)),int(np.datetime64('2013-01-01').astype(int)),END])
if amazon:cuts=[0,int(np.datetime64('2010-01-01').astype(int)),int(np.datetime64('2014-01-01').astype(int)),END]
def tensor(a):
    a=a.tocsr()
    a.sum_duplicates();a.sort_indices();a.eliminate_zeros()
    return torch.sparse_csr_tensor(a.indptr.astype('i'),a.indices.astype('i'),a.data.astype('f'),size=a.shape)
def prepare():
    base=out/'sorted_graph'
    base.mkdir(exist_ok=True,parents=True)
    uid,graphs=data_all()
    dummy=SimpleNamespace(args=SimpleNamespace(gpu='0',cuda=True),domain='seq')
    for d,g in zip(dom,graphs):
        ids=[uid[r[0]] for r in records(d,'train')]
        for j,t in enumerate(cuts[1:],1):
            dst=base/f'{d}{j}.pt'
            if dst.exists():continue
            h=incidence(g,t)[ids].tocsr()
            with np.errstate(divide='ignore',invalid='ignore'):
                a,rw=LocalGraph.fedhcdr_construct_hyper_A_from_H(dummy,h,n_rw=steps)
            v=operator(h.T.tocsr())
            assert torch.isfinite(rw).all()
            print(d,j,h.shape,h.nnz,a.nnz,v.nnz,flush=True)
            torch.save((tensor(a),tensor(v),rw,torch.from_numpy(np.diff(h.indptr)>0)),dst)
if __name__=='__main__':prepare()
