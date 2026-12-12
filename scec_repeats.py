"""Validation-only SCEC MRR by whether the held-out item occurs in local training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mechanism import encode, metrics, read_domain, tensor
from prepare import SCENES

@torch.no_grad()
def analyze(run, archived):
    weights, = (run / "weights/domain_SCEC").glob("FedHCDR_seed*")
    rows = {}
    for i, domain in enumerate(SCENES["SCEC"]):
        path = Path("private/SCEC/data") / (domain + "_SCEC")
        n,m = [int((path / f"num_{x}.txt").read_text()) for x in ("users","items")]
        users, cand = read_domain(path, "valid")
        train = {tuple(x) for x in np.loadtxt(path/"train_data.txt", dtype=int)}
        seen = np.array([(u,v) in train for u,v in zip(users,cand[:,0])])
        ue,ve,us,vs,head = encode(weights,i,n,m,path,archived)
        linear = (ve+vs) @ head.fc.weight[0,128:]
        ranks = []
        for start in range(0,len(users),32):
            ids,items = tensor(users[start:start+32]),tensor(cand[start:start+32])
            score = linear[items]
            if not archived:
                score = score + ((ue[ids,None]*ve[items]).sum(-1)+(us[ids,None]*vs[items]).sum(-1))/128**.5
            delta = score[:,1:] - score[:,:1]
            ranks.extend((1+(delta>0).sum(1)+.5*(delta==0).sum(1)).tolist())
        ranks=np.array(ranks)
        rows[domain]=dict(n_repeat=int(seen.sum()), n_novel=int((~seen).sum()),
                          repeat=metrics(ranks[seen]) if seen.any() else None, novel=metrics(ranks[~seen]),
                          all=metrics(ranks))
    return rows

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline",type=Path)
    parser.add_argument("matched",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    result={key:analyze(run,archived) for key,run,archived in
            [("linear_archived",args.baseline,True),("matched_same_round",args.matched,False)]}
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
    print({key:{d:round(r["novel"][0],3) for d,r in vals.items()} for key,vals in result.items()})
