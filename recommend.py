"""Train/export the final per-domain model or score a user's catalogue offline."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from entropy_prior import catalogue_scale
from export_offsets import export
from item_evidence import train_matrix
from mechanism import encode
from prepare import SCENES,digest
from work.item_offset import ItemOffset


@torch.no_grad()
def package(run,scene,archived,out):
    import json
    meta=json.loads((run/"run.json").read_text())
    if meta.get("residual"):raise ValueError("Choose a standard encoder checkpoint for this two-stage model")
    paired=not archived and meta.get("head","matched")=="matched"
    base=Path("private/data") if scene=="FKCB" else Path("private")/scene/"data"
    if scene=="SGHT":base=run.resolve().parents[1]/"work"/"data"
    export(scene,base)
    weights,=(run/"weights"/("domain_"+scene)).glob("FedHCDR_seed*")
    out.mkdir(parents=True,exist_ok=False)
    for di,d in enumerate(SCENES[scene]):
        path=base/(d+"_"+scene);x=train_matrix(path)
        ue,ve,us,vs,head=encode(weights,di,*x.shape,path,archived)
        linear=(ve+vs)@head.fc.weight[0,128:]
        scales,z,mass=catalogue_scale(ue,ve,us,vs,linear,x.sum(0).A1,not paired)
        offset=Path("private/stage4/target-models")/scene/(d+"-smooth-offset.pt")
        # Deployment artifacts are client-private and contain local item factors.
        state=dict(linear=linear,scales=torch.from_numpy(scales),z=torch.from_numpy(z),
                   logmass=torch.from_numpy(np.log(mass)),paired=paired,source=run.name,
                   target_head=torch.load(offset,weights_only=True),train_hash=digest(path/"train_data.txt"))
        if paired:state.update(ue=ue,ve=ve,us=us,vs=vs)
        torch.save(state,out/(d+".pt"))
        print("Saved local model",d,flush=True)


@torch.no_grad()
def score(state,uid,items):
    u=torch.tensor([uid]);c=items.reshape(1,-1)
    logits=state["linear"][c]
    if state["paired"]:
        logits=logits+((state["ue"][u,None]*state["ve"][c]).sum(-1)+(state["us"][u,None]*state["vs"][c]).sum(-1))/128**.5
    log_nn=logits*state["scales"][uid]-state["z"][uid]
    prior=torch.logaddexp(log_nn,state["logmass"][c])-np.log(2)
    return (prior+ItemOffset.from_state(state["target_head"]).smooth(u,c)).flatten()


if __name__=="__main__":
    cli=argparse.ArgumentParser();sub=cli.add_subparsers(dest="action",required=True)
    fit=sub.add_parser("fit");fit.add_argument("run",type=Path);fit.add_argument("out",type=Path)
    fit.add_argument("--scene",choices=SCENES,required=True);fit.add_argument("--archived",action="store_true")
    pred=sub.add_parser("rank");pred.add_argument("model",type=Path);pred.add_argument("user",type=int)
    pred.add_argument("--k",type=int,default=10);pred.add_argument("--exclude-history",action="store_true")
    args=cli.parse_args();torch.set_num_threads(2)
    with threadpool_limits(2):
        if args.action=="fit":package(args.run,args.scene,args.archived,args.out)
        else:
            st=torch.load(args.model,map_location="cpu",weights_only=True);s=st["target_head"];n,m=s["n"],s["m"]
            if not 0<=args.user<n or not 1<=args.k<=m:cli.error("User or requested list length is out of range")
            items=torch.arange(m);logits=torch.cat([score(st,args.user,c) for c in items.split(1024)])
            if args.exclude_history:
                keys=s["xkey"];old=keys[(keys//m)==args.user]%m;logits[old]=-torch.inf
            idx=logits.topk(min(args.k,int(logits.isfinite().sum()))).indices
            print(idx.tolist())

