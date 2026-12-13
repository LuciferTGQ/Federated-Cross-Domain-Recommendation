"""Local calibration of neural and federated item evidence. Validation predictions are user-cross-fitted."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from federated_evidence import source_outputs,fit_local,permute,entries
from fit_evidence import dump
from mechanism import encode,metrics,read_domain,tensor
from item_evidence import train_matrix
from prepare import SCENES,digest
import pickle

# Matched-capacity controls. Identical local calibration protocol for each method.
FEATURES={
    "calbase":[0,1],"local":[0,1,2,3],"external":[0,1,4,5],
    "external_dense":[0,1,4],"external_graph":[0,1,5],"no_neural":[1,2,3,4,5],
    "full":[0,1,2,3,4,5],"placebo":[0,1,2,3,6,7],
    "shuffle_ext":[0,1,6,7]
}


def train_coefficients(x):
    # x: positive and sampled negatives, relative to each row's positive.
    n,_,p=x.shape
    def objective(w):
        logits=np.einsum("bkd,d->bk",x,w)
        lse=logsumexp(logits,axis=1)
        probs=np.exp(logits-lse[:,None])
        grad=np.einsum("bk,bkd->d",probs,x)/n + w/n
        return lse.mean()+w@w/(2*n),grad
    fit=minimize(objective,np.ones(p),jac=True,bounds=[(0,None)]*p,method="L-BFGS-B",
                 options=dict(ftol=1e-10,maxiter=200))
    if not fit.success:raise RuntimeError(fit.message)
    return fit.x


def raw_scores(model,ids,items,obs,neural,prior):
    t,heads,null=model
    lifts={k:h.score(ids,items,obs) for k,h in heads.items()}
    smooth=np.mean([lifts[k] for k in t.sources],axis=0)
    noise=np.mean([h.score(ids,items,obs) for h in null.values()],axis=0)
    nbr=t.predict(ids,items,obs)
    u=np.broadcast_to(ids[:,None],items.shape);p=t.background(u,items,obs);weights=t.weights["ext"]
    shuffled=np.log(weights[0]+sum(b*np.where(t.placebo_empty[k][u],1,entries(t.placebo[k],u,items)/p)
                        for k,b in zip(t.sources,weights[1:])))
    return np.stack((neural,prior,lifts[t.own],nbr["local"],smooth,nbr["ext"],noise,shuffled),axis=2)


def midranks(logits):
    diff=logits[:,1:]-logits[:,:1]
    return 1+(diff>0).sum(1)+.5*(diff==0).sum(1)


@torch.no_grad()
def evaluate(run,scene,split,archived):
    tic=time.perf_counter()
    root=Path("private/stage4")
    loc=root/"target-models"/scene
    loc.mkdir(parents=True,exist_ok=True)
    rd=root/"calibration"/run.name;rd.mkdir(parents=True,exist_ok=True)
    out=Path("stage4/calibrated")/run.name/(split+".json")
    if out.exists():raise FileExistsError(out)
    domains=SCENES[scene]
    base=Path("private/data") if scene=="FKCB" else Path("private")/scene/"data"
    if scene=="SGHT":base=run.resolve().parents[1]/"work"/"data"
    fingerprints={d:digest(base/(d+"_"+scene)/"train_data.txt") for d in domains}
    manifest=loc/"train-sha256.json"
    if manifest.exists():assert fingerprints==json.loads(manifest.read_text())
    elif split=="valid":dump(manifest,fingerprints)
    else:raise FileNotFoundError(manifest)
    views,graphs=source_outputs(base,domains,scene,loc,split=="valid")
    weights,=(run/"weights"/("domain_"+scene)).glob("FedHCDR_seed*")
    output={};params={};source_weights={};hashes={}
    for di,d in enumerate(domains):
        path=base/(d+"_"+scene);x=train_matrix(path);n,m=x.shape
        file=loc/(d+"-model.pkl")
        if not file.exists():
            if split!="valid":raise FileNotFoundError(file)
            model=fit_local(x,d,views,graphs,permute(n))
            with file.open("xb") as f:pickle.dump(model,f,protocol=5)
        else:
            with file.open("rb") as f:model=pickle.load(f)
        source_weights[d]=dict(order=["background",*model[0].sources],mixture=model[0].weights["ext"].tolist())
        ue,ve,us,vs,head=encode(weights,di,n,m,path,archived)
        prefix=f"client{di}.pt"; hashes[d]=[digest(weights/(prefix+s)) for s in ("",".test-scorer" if archived else ".valid-scorer")]
        linear=(ve+vs)@head.fc.weight[0,128:]; counts=x.sum(0).A1
        users,cand=read_domain(path,split)
        assert np.array_equal(np.sort(users),np.arange(n))
        folds=np.random.default_rng(771).permutation(n)[users]%2
        flags=np.zeros(n,dtype=bool)
        def block(a,b,cols=None):
            ids=users[a:b];items=cand[a:b] if cols is None else cand[a:b,cols]
            obs=entries(x,np.broadcast_to(ids[:,None],items.shape),items)
            flags[a:b]=obs[:,0]>0
            u=tensor(ids);c=tensor(items)
            neural=linear[c]
            if not archived:neural=neural+((ue[u,None]*ve[c]).sum(-1)+(us[u,None]*vs[c]).sum(-1))/128**.5
            return raw_scores(model,ids,items,obs,neural.numpy(),np.log1p(counts[items])).astype(np.float32)
        coeff_file=rd/(d+"-weights.json")
        if split=="valid":
            cols=np.r_[0,1+np.linspace(0,cand.shape[1]-2,64,dtype=int)]
            z=np.concatenate([block(a,min(n,a+64),cols) for a in range(0,n,64)])
            z=z-z[:,:1]
            params[d]={}
            for name,indices in FEATURES.items():
                matrix=np.ascontiguousarray(z[:,:,indices],dtype=float)
                params[d][name]={str(part):train_coefficients(matrix if part=="all" else matrix[folds!=part]).tolist()
                                 for part in (0,1,"all")}
            dump(coeff_file,params[d])
        else:
            params[d]=json.loads(coeff_file.read_text())
        ranks={}
        for a in range(0,n,32):
            b=min(a+32,n);arr=block(a,b)
            scores={"base":arr[:,:,0],"prior":arr[:,:,1],"unit_external":arr[:,:,0]+arr[:,:,4]+arr[:,:,5]}
            for name,indices in FEATURES.items():
                w=params[d][name]
                if split=="valid":beta=np.array([w[str(i)] for i in folds[a:b]],dtype=np.float32)
                else:beta=np.broadcast_to(np.array(w["all"],dtype=np.float32),(b-a,len(indices)))
                scores[name]=np.einsum("bkd,bd->bk",arr[:,:,indices],beta)
            for k,s in scores.items():ranks.setdefault(k,[]).extend(midranks(s))
        np.savez_compressed(rd/(split+"-"+d+".npz"),seen=flags[np.argsort(users)],
                            **{k:np.asarray(v)[np.argsort(users)] for k,v in ranks.items()})
        output[d]={k:{g:metrics(np.asarray(v)[idx]) if np.any(idx) else None
                       for g,idx in (("all",np.ones(n,bool)),("novel",~flags),("repeat",flags))}
                   for k,v in ranks.items()}
    avg={k:{g:np.mean([output[d][k][g] for d in domains],axis=0).tolist() for g in ("all","novel")} for k in ranks}
    meta=json.loads((run/"run.json").read_text())
    dump(out,dict(run=run.name,scene=scene,split=split,archived=archived,seconds=time.perf_counter()-tic,
                  code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  training_revision=meta.get("revision"),inputs=fingerprints,checkpoints=hashes,
                  domains=output,avg=avg,coefficients=params,source_weights=source_weights))
    print(run.name,split,{k:round(r["novel"][0],3) for k,r in avg.items()},flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--scene",choices=SCENES,default="FKCB")
    parser.add_argument("--archived",action="store_true")
    parser.add_argument("--split",choices=("valid","test"),default="valid")
    args=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for run in args.runs:evaluate(run,args.scene,args.split,args.archived)

