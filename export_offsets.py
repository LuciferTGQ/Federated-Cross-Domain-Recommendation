"""Materialize local item-head tensors for branch-residual training from immutable training data."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from prepare import SCENES
from federated_evidence import source_outputs,fit_local,permute
from item_evidence import train_matrix
from threadpoolctl import threadpool_limits


def arrays(mat):
    coo=mat.tocoo()
    keys=coo.row.astype(np.int64)*mat.shape[1]+coo.col
    order=np.argsort(keys)
    return torch.tensor(keys[order]),torch.tensor(coo.data[order],dtype=torch.float32)


def export(scene):
    base=Path("private/data") if scene=="FKCB" else Path("private")/scene/"data"
    loc=Path("private/stage4/target-models")/scene
    loc.mkdir(exist_ok=True,parents=True)
    views,graphs=source_outputs(base,SCENES[scene],scene,loc,True)
    for d in SCENES[scene]:
        x=train_matrix(base/(d+"_"+scene))
        file=loc/(d+"-model.pkl")
        if file.exists():
            with file.open("rb") as f:target,heads,_=pickle.load(f)
        else:
            bundle=fit_local(x,d,views,graphs,permute(x.shape[0]))
            with file.open("xb") as f:pickle.dump(bundle,f,protocol=5)
            target,heads,_=bundle
        weights=target.weights["ext"]
        q=sparse.csr_matrix(x.shape,dtype=np.float32); bg=np.full(x.shape[0],weights[0],dtype=np.float32)
        groups=[]
        for b,k in zip(weights[1:],target.sources):
            q=q+target.joint[k]*np.float32(b)
            bg+=b*target.empty[k]
            h=heads[k]
            groups.append((torch.tensor(h.z),torch.tensor(h.sums),torch.tensor(h.sq),float(h.kappa)))
        xkey,xval=arrays(x);qkey,qval=arrays(q)
        state=dict(n=x.shape[0],m=x.shape[1],mass=torch.tensor(target.mass),degree=torch.tensor(target.degree),
                   count=torch.tensor(x.sum(0).A1),background=torch.tensor(bg),qkey=qkey,qval=qval,xkey=xkey,xval=xval,views=groups)
        dest=loc/(d+"-offset.pt")
        if not dest.exists():torch.save(state,dest)
        print(d,dest.stat().st_size,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("scene",choices=SCENES)
    torch.set_num_threads(2)
    with threadpool_limits(2):export(cli.parse_args().scene)

