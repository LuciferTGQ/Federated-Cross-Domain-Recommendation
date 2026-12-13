"""Federated source fitting, local item-head fitting, and evaluation on fixed candidates."""
import argparse
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from fit_evidence import dump
from item_evidence import ItemEvidence,train_matrix,source_view
from mechanism import encode,metrics,read_domain,tensor
from prepare import SCENES,digest
from relation_items import TargetMixture,upload,entries


def permute(n):
    ids=np.arange(n);rng=np.random.default_rng(17)
    p=rng.permutation(n)
    while (ids==p).any():
        p=rng.permutation(n)
    return p


def source_outputs(base,domains,scene,local,fit):
    all_views={}; all_graphs={}
    for d in domains:
        path=base/(d+"_"+scene)
        g=local/(d+"-graph.npz");f=local/(d+"-view.npy")
        if fit:
            all_graphs[d]=upload(path,g)
            if not f.exists():np.save(f,source_view(train_matrix(path)))
        else:all_graphs[d]=sparse.load_npz(g)
        all_views[d]=np.load(f)
    return all_views,all_graphs


def fit_local(x,d,views,graphs,perm):
    target=TargetMixture(x,graphs,d)
    h=sparse.diags(1/target.degree) @ x
    target.placebo={};target.placebo_empty={}
    for k in target.sources:
        g=graphs[k][perm][:,perm].tocsr()
        target.placebo[k]=(g @ h).tocsr()
        target.placebo_empty[k]=np.diff(g.indptr)==0
    heads={k:ItemEvidence(x,v) for k,v in views.items()}
    null={}
    for k in target.sources:
        null[k]=ItemEvidence(x,views[k][perm])
        null[k].kappa=heads[k].kappa
    return target,heads,null


def scores(model,ids,items,observed,base_score,prior):
    target,heads,null=model
    w=target.weights["ext"]
    u=np.broadcast_to(ids[:,None],items.shape)
    p=target.background(u,items,observed)
    placebo=np.log(w[0]+sum(b*np.where(target.placebo_empty[k][u],1,entries(target.placebo[k],u,items)/p)
                             for k,b in zip(target.sources,w[1:])))
    evidence=target.predict(ids,items,observed)
    lift={k:h.score(ids,items,observed) for k,h in heads.items()}
    smooth=np.mean([lift[k] for k in target.sources],axis=0)
    noise=np.mean([h.score(ids,items,observed) for h in null.values()],axis=0)
    local=lift[target.own]
    ext=evidence["ext"]
    return dict(base=base_score,prior=prior,smooth=base_score+smooth,neighbors=base_score+ext,
                external=base_score+ext+smooth,local=base_score+evidence["local"]+local,
                shuffle=base_score+placebo+noise,neighbors_shuffle=base_score+placebo,
                smooth_shuffle=base_score+noise,uniform_sources=base_score+evidence["equal"]+smooth,
                combined=base_score+evidence["combined"]+smooth,standalone=prior+ext+smooth)


@torch.no_grad()
def evaluate(run,scene,split,archived=False):
    tic=time.perf_counter()
    root=Path("private/stage4")
    base=Path("private/data") if scene=="FKCB" else Path("private")/scene/"data"
    if scene=="SGHT":base=run.resolve().parents[1]/"work"/"data"
    dest=Path("stage4/evaluation")/run.name/(split+".json")
    if dest.exists():raise FileExistsError(dest)
    loc=root/"target-models"/scene
    loc.mkdir(parents=True,exist_ok=True)
    domains=SCENES[scene]
    fingerprint={d:digest(base/(d+"_"+scene)/"train_data.txt") for d in domains}
    manifest=loc/"train-sha256.json"
    if manifest.exists():assert json.loads(manifest.read_text())==fingerprint
    elif split=="valid":dump(manifest,fingerprint)
    else:raise FileNotFoundError(manifest)
    views,graphs=source_outputs(base,domains,scene,loc,split=="valid")
    weights,=(run/"weights"/("domain_"+scene)).glob("FedHCDR_seed*")
    output={};metadata={}; ckpt={}
    for i,d in enumerate(domains):
        path=base/(d+"_"+scene);x=train_matrix(path)
        p=loc/(d+"-model.pkl")
        if not p.exists():
            if split!="valid":raise FileNotFoundError(p)
            model=fit_local(x,d,views,graphs,permute(x.shape[0]))
            with p.open("xb") as f:pickle.dump(model,f,protocol=5)
        else:
            with p.open("rb") as f:model=pickle.load(f)
        metadata[d]={k:v.tolist() for k,v in model[0].weights.items()}
        metadata[d]["sources"]=model[0].sources
        metadata[d]["kappa"]={k:float(h.kappa) for k,h in model[1].items()}
        ue,ve,us,vs,head=encode(weights,i,*x.shape,path,archived)
        ckpt[d]=[digest(weights/(f"client{i}.pt"+sf)) for sf in ("",".test-scorer" if archived else ".valid-scorer")]
        linear=(ve+vs)@head.fc.weight[0,128:]
        users,items=read_domain(path,split)
        assert np.array_equal(np.sort(users),np.arange(x.shape[0]))
        ranks={};flags=[]
        counts=x.sum(0).A1
        for a in range(0,len(users),32):
            ids=users[a:a+32];cand=items[a:a+32];u=tensor(ids);c=tensor(cand)
            seen=entries(x,np.broadcast_to(ids[:,None],cand.shape),cand)
            flags.extend(seen[:,0].astype(bool))
            neural=linear[c]
            if not archived:neural=neural+((ue[u,None]*ve[c]).sum(-1)+(us[u,None]*vs[c]).sum(-1))/128**.5
            for k,s in scores(model,ids,cand,seen,neural.numpy(),np.log1p(counts[cand])).items():
                delta=s[:,1:]-s[:,:1]
                ranks.setdefault(k,[]).extend(1+(delta>0).sum(1)+.5*(delta==0).sum(1))
        flags=np.array(flags);order=np.argsort(users)
        data=root/"rankings"/run.name;data.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(data/(split+"-"+d+".npz"),seen=flags[order],**{k:np.asarray(v)[order] for k,v in ranks.items()})
        output[d]={k:{'all':metrics(v),'novel':metrics(np.asarray(v)[~flags]),'repeat':metrics(np.asarray(v)[flags]) if flags.any() else None} for k,v in ranks.items()}
    avg={k:{g:np.mean([output[d][k][g] for d in domains],axis=0).tolist() for g in ("all","novel")} for k in ranks}
    meta=json.loads((run/"run.json").read_text())
    dump(dest,dict(scene=scene,split=split,run=run.name,training_revision=meta.get("revision"),checkpoint_sha256=ckpt,
                  code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),archived=archived,
                  seconds=time.perf_counter()-tic,inputs=fingerprint,models=metadata,avg=avg,domains=output))
    print(run.name,split,{k:round(v["novel"][0],3) for k,v in avg.items()},flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("runs",nargs="+",type=Path)
    cli.add_argument("--scene",choices=SCENES,default="FKCB")
    cli.add_argument("--split",choices=("valid","test"),default="valid")
    cli.add_argument("--archived",action="store_true")
    args=cli.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for run in args.runs:evaluate(run,args.scene,args.split,args.archived)

