"""Evaluate catalogue probabilities and source evidence. Fitting uses training interactions only."""
import argparse
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from calibrated_evidence import raw_scores
from entropy_prior import catalogue_scale
from federated_evidence import source_outputs,fit_local,permute,entries,dump,encode,read_domain,tensor,metrics
from item_evidence import train_matrix
from prepare import SCENES,digest
from summarize import validation


@torch.no_grad()
def run(folder,scene,split,archived,data_root=None):
    clock=time.perf_counter()
    meta=json.loads((folder/"run.json").read_text(encoding="utf8"))
    paired=(not archived and meta.get("head","matched")=="matched")
    domains=SCENES[scene]
    dest=Path("stage4/confirm")/folder.name/(split+".json")
    if dest.exists():raise FileExistsError(dest)
    root=Path("private/stage4")
    loc=root/"target-models"/scene;loc.mkdir(exist_ok=True,parents=True)
    ranks_dir=root/"final-ranks"/folder.name;ranks_dir.mkdir(exist_ok=True,parents=True)
    base=Path("private/data") if scene=="FKCB" else Path("private")/scene/"data"
    if scene=="SGHT":base=folder.resolve().parents[1]/"work"/"data"
    if data_root is not None: base=data_root
    finger={d:digest(base/(d+"_"+scene)/"train_data.txt") for d in domains}
    manifest=loc/"train-sha256.json"
    if manifest.exists():assert json.loads(manifest.read_text())==finger
    elif split=="valid":dump(manifest,finger)
    else:raise FileNotFoundError(manifest)
    views,graphs=source_outputs(base,domains,scene,loc,split=="valid")
    weights,=(folder/"weights"/("domain_"+scene)).glob("FedHCDR_seed*")
    result={};ancillary={};files={}
    for di,d in enumerate(domains):
        path=base/(d+"_"+scene);x=train_matrix(path);n,m=x.shape
        fi=loc/(d+"-model.pkl")
        if fi.exists():
            with fi.open("rb") as f:model=pickle.load(f)
        elif split=="valid":
            model=fit_local(x,d,views,graphs,permute(n))
            with fi.open("xb") as f:pickle.dump(model,f,protocol=5)
        else:raise FileNotFoundError(fi)
        ue,ve,us,vs,head=encode(weights,di,n,m,path,archived)
        files[d]=[digest(weights/(f"client{di}.pt"+s)) for s in ("",".test-scorer" if archived else ".valid-scorer")]
        linear=(ve+vs)@head.fc.weight[0,128:];counts=x.sum(0).A1
        scale_file=ranks_dir/(d+"-scale.npz")
        if split=="valid":
            tau,z,mass=catalogue_scale(ue,ve,us,vs,linear,counts,not paired)
            np.savez(scale_file,tau=tau,z=z,mass=mass)
        else:
            with np.load(scale_file) as arr:tau,z,mass=[arr[k] for k in ("tau","z","mass")]
        ancillary[d]=dict(median_inverse_temperature=float(np.median(tau)),eta=model[0].weights["ext"].tolist(),sources=model[0].sources,
                          graph_edges=int(graphs[d].nnz),view_dim=views[d].shape[1],n=n,m=m)
        users,items=read_domain(path,split);assert np.array_equal(np.sort(users),np.arange(n))
        flags=[];rank={}
        for start in range(0,n,32):
            ids=users[start:start+32];cand=items[start:start+32]
            c=tensor(cand);u=tensor(ids);net=linear[c]
            if paired:net=net+((ue[u,None]*ve[c]).sum(-1)+(us[u,None]*vs[c]).sum(-1))/128**.5
            obs=entries(x,np.broadcast_to(ids[:,None],cand.shape),cand)
            flags.extend(obs[:,0].astype(bool))
            raw=raw_scores(model,ids,cand,obs,net.numpy(),np.log1p(counts[cand]))
            prior=np.log(mass[cand])
            log_nn=tau[ids,None]*raw[:,:,0]-z[ids,None]
            blend=np.logaddexp(log_nn,prior)-np.log(2)
            local_s,local_g,ext_s,ext_g,perm_s,perm_g=raw.transpose(2,0,1)[2:]
            evidence=ext_s+ext_g
            scores=dict(neural=net.numpy(),pop=prior,blend=blend,
                        simple=net.numpy()+evidence,smooth=blend+ext_s,graph=blend+ext_g,
                        external=blend+evidence,local=blend+local_s+local_g,shuffle=blend+perm_s+perm_g,
                        standalone=prior+evidence,scaled_neural=log_nn+evidence,
                        residual_serving=net.numpy()+prior+ext_s,
                        smooth_null=blend+perm_s,pop_smooth=prior+ext_s,neural_smooth=net.numpy()+ext_s,
                        scale_smooth=log_nn+ext_s,
                        local_smooth=blend+local_s,local_graph=blend+local_g)
            for k,v in scores.items():
                diff=v[:,1:]-v[:,:1]
                rank.setdefault(k,[]).extend(1+(diff>0).sum(1)+.5*(diff==0).sum(1))
        flags=np.array(flags);order=np.argsort(users)
        np.savez_compressed(ranks_dir/(split+"-"+d+".npz"),seen=flags[order],**{k:np.asarray(v)[order] for k,v in rank.items()})
        result[d]={k:{g:metrics(np.asarray(v)[f]) if np.any(f) else None for g,f in (
                    ("all",np.ones(n,bool)),("novel",~flags),("repeat",flags))} for k,v in rank.items()}
    avg={k:{g:np.mean([result[d][k][g] for d in domains],axis=0).tolist() for g in ("all","novel")} for k in rank}
    curve=validation(folder) if scene!="SGHT" else []
    selected=[r for r in curve if r["improved"]][-1] if curve else None
    if split=="valid" and not archived and selected:
        key="residual_serving" if meta.get("residual") else "neural"
        for d in domains:
            if np.max(np.abs(np.asarray(result[d][key]["all"])-selected["metrics"][d]))>.045:
                raise ValueError(f"Mismatch with selected checkpoint: {d}, {result[d][key]['all']} vs {selected}")
    dump(dest,dict(run=folder.name,scene=scene,split=split,seed=meta.get("seed",42),archived_head=archived,
                   residual_training=meta.get("residual",False),revision=meta.get("revision"),selected_round=selected["epoch"] if selected else None,
                   hours_training=meta.get("seconds",0)/3600,seconds=time.perf_counter()-clock,inputs=finger,
                   code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                   metadata=ancillary,weights=files,domains=result,avg=avg))
    print(folder.name,split,{k:round(avg[k]["novel"][0],3) for k in ("neural","blend","simple","external","local","shuffle","standalone","residual_serving")},flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("runs",nargs="+",type=Path);cli.add_argument("--scene",choices=SCENES,default="FKCB")
    cli.add_argument("--split",choices=("valid","test"),default="valid");cli.add_argument("--archived",action="store_true")
    args=cli.parse_args();torch.set_num_threads(2)
    with threadpool_limits(2):
        for p in args.runs:run(p,args.scene,args.split,args.archived)
