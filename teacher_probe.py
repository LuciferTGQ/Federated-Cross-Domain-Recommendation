"""Frozen validation probe: each neighbor distributes one vote over its local training items."""
from pathlib import Path
import json
import pickle
import sys

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F

from mechanism import read_domain, metrics
from prepare import DOMAINS

@torch.no_grad()
def probe(path, teacher, external, local_weight):
    own=(teacher-(1-local_weight)*external)/local_weight
    n=len(teacher)
    train=np.loadtxt(path/"train_data.txt",dtype=int)
    m=int((path/"num_items.txt").read_text())
    x=sparse.csr_matrix((np.ones(len(train),dtype=np.float32),train.T),shape=(n,m))
    x.data[:]=1
    x=sparse.diags(1/np.maximum(x.sum(1).A1,1)) @ x
    users,items=read_domain(path,"valid")
    idx=np.arange(n)
    out={}
    rng=np.random.default_rng(17)
    perm=rng.permutation(idx)
    while np.any(idx==perm):
        perm=rng.permutation(idx)
    for label,z in (("own",own),("external",external),("permuted",external[perm]),("uniform",torch.zeros_like(own))):
        v=F.normalize(z-z.mean(0),dim=1)
        logits=128**.5*(v @ v.T)
        logits.fill_diagonal_(-torch.inf)
        weights=logits.softmax(1).numpy()
        ranks=[]
        for start in range(0,n,64):
            ids=users[start:start+64]
            predictions=(x.T @ weights[ids].T).T
            scores=np.take_along_axis(predictions,items[start:start+64],axis=1)
            delta=scores[:,1:]-scores[:,:1]
            ranks.extend(1+(delta>0).sum(1)+.5*(delta==0).sum(1))
        out[label]=metrics(ranks)
    return out

if __name__=="__main__":
    torch.set_num_threads(2)
    run=Path(sys.argv[1])
    state=torch.load(run/"weights/round-state.pt",mmap=True,map_location="cpu",weights_only=False)
    paths=[Path("private/data")/(d+"_FKCB") for d in DOMAINS]
    padded=np.array([1024*((len(np.loadtxt(p/"train_data.txt"))+1023)//1024) for p in paths])
    out={"checkpoint":run.name,"round":state["round"],"domains":{}}
    for d,path,ext,w in zip(DOMAINS,paths,state["external"],padded/padded.sum()):
        out["domains"][d]=probe(path,state["global_reps"][0],ext,w)
        print(d,{k:round(v[0],2) for k,v in out["domains"][d].items()})
    Path("stage3/probe.json").write_text(json.dumps(out,indent=2))
