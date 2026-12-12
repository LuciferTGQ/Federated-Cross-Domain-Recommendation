"""Can local positive log-likelihood select a useful teacher for a user's next item?"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from mechanism import read_domain, metrics
from prepare import DOMAINS


def predict(path, matrix, users, items, history):
    x = sparse.diags(1 / np.maximum(history.sum(1).A1,1)) @ history
    z = F.normalize(matrix - matrix.mean(0), dim=1)
    logits = z @ z.T * matrix.size(1)**.5
    logits.fill_diagonal_(-torch.inf)
    prob = logits.softmax(1).numpy()
    train_support=[]; ranks=[]
    for start in range(0,len(users),64):
        ids=users[start:start+64]
        pred=(x.T @ prob[ids].T).T
        for i,uid in enumerate(ids):
            pos=history.indices[history.indptr[uid]:history.indptr[uid+1]]
            train_support.append(np.log(np.maximum(pred[i,pos],1e-12)).mean())
        scores=np.take_along_axis(pred,items[start:start+64],axis=1)
        delta=scores[:,1:]-scores[:,:1]
        ranks.extend(1+(delta>0).sum(1)+.5*(delta==0).sum(1))
    return np.array(train_support),np.array(ranks)


if __name__=="__main__":
    torch.set_num_threads(2)
    run = Path(sys.argv[1])
    state=torch.load(run/"weights/round-state.pt",weights_only=False,map_location="cpu",mmap=True)
    paths=[Path("private/data")/(d+"_FKCB") for d in DOMAINS]
    counts=np.array([1024*((len(np.loadtxt(p/"train_data.txt"))+1023)//1024) for p in paths])
    out={"round":state["round"],"source":run.name,"domains":{}}
    for d,p,w,ext in zip(DOMAINS,paths,counts/counts.sum(),state["external"]):
        own=(state["global_reps"][0]-(1-w)*ext)/w
        train=np.loadtxt(p/"train_data.txt",dtype=int)
        m=int((p/"num_items.txt").read_text())
        history=sparse.csr_matrix((np.ones(len(train),dtype=np.float32),train.T),shape=(len(ext),m))
        history.data[:]=1
        users,items=read_domain(p,"valid")
        s0,r0=predict(p,own,users,items,history)
        s1,r1=predict(p,ext,users,items,history)
        choice=s1>s0
        out["domains"][d]=dict(choose_external=float(choice.mean()),local_mrr=metrics(r0)[0],external_mrr=metrics(r1)[0],
                              selected_mrr=metrics(np.where(choice,r1,r0))[0],rank_correlation=float(spearmanr(s1-s0,1/r1-1/r0).statistic))
        print(d,out["domains"][d])
    Path("stage3/choice-probe.json").write_text(json.dumps(out,indent=2))
