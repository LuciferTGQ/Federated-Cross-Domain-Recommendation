"""Train and evaluate post-encoder target heads under the archived candidate protocol."""
import argparse
import json
import pickle
import time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from item_evidence import JointEvidence,ItemEvidence,source_view,train_matrix
from mechanism import encode,metrics,read_domain,tensor
from prepare import SCENES


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")


@torch.no_grad()
def run(folder,scene,split,archived=False):
    start=time.monotonic()
    meta=json.loads((folder/"run.json").read_text())
    domains=SCENES[scene]
    name=folder.name
    dest=Path("stage4/comparison")/name/(split+".json")
    private=Path("private/stage4/heads")/name
    if dest.exists(): raise FileExistsError(dest)
    private.mkdir(parents=True,exist_ok=True)
    base=Path("private/data") if scene=="FKCB" else Path("private")/scene/"data"
    if scene=="SGHT":
        base=folder.resolve().parents[1]/"work"/"data"
    weights,=(folder/"weights"/("domain_"+scene)).glob("FedHCDR_seed*")
    store=private/"views.npz"
    if split=="valid" and not store.exists():
        views={}
        for i,d in enumerate(domains):
            path=base/(d+"_"+scene)
            x=train_matrix(path)
            views[d+"_svd"]=source_view(x)
            ue,ve,us,vs,head=encode(weights,i,*x.shape,path,archived)
            views[d+"_encoder"]=us.numpy()
        np.savez_compressed(store,**views)
    with np.load(store) as f:views={k:f[k] for k in f}
    output={}
    for i,d in enumerate(domains):
        path=base/(d+"_"+scene)
        x=train_matrix(path)
        n,m=x.shape
        counts=x.sum(0).A1
        ue,ve,us,vs,head=encode(weights,i,n,m,path,archived)
        linear=(ve+vs)@head.fc.weight[0,128:]
        file=private/(d+".pkl")
        if split=="valid" and not file.exists():
            perm=np.random.default_rng(17).permutation(n)
            heads={s:{other:ItemEvidence(x,views[other+"_"+s]) for other in domains} for s in ("svd","encoder")}
            # Permute complete user identities before fitting, preserving the spectra of all views.
            heads["shuffle"]={other:ItemEvidence(x,views[other+"_svd"][perm]) for other in domains if other!=d}
            with file.open("xb") as f:pickle.dump(heads,f,protocol=5)
        else:
            with file.open("rb") as f:heads=pickle.load(f)
        extra=private/(d+"-joint.pkl")
        if split=="valid" and not extra.exists():
            ids=[k for k in domains if k!=d]
            h=lambda family: [heads[family][k] for k in ids]
            joint=JointEvidence(x,h("svd"))
            variants={"joint":joint,"joint_perm":JointEvidence(x,h("shuffle"),joint.prior),
                      "joint_local":JointEvidence(x,[heads["svd"][d]]),
                      "joint_encoder":JointEvidence(x,h("encoder"))}
            with extra.open("xb") as f:pickle.dump(variants,f,protocol=5)
        else:
            with extra.open("rb") as f:variants=pickle.load(f)
        users,items=read_domain(path,split)
        ranks={}
        allseen=[]
        for a in range(0,len(users),32):
            ids=users[a:a+32]; cand=items[a:a+32]; u=tensor(ids); c=tensor(cand)
            seen=np.asarray(x[np.repeat(ids,cand.shape[1]),cand.ravel()]).reshape(cand.shape)
            allseen.extend(seen[:,0].astype(bool))
            base_score=linear[c]
            if not archived:
                base_score=base_score+((ue[u,None]*ve[c]).sum(-1)+(us[u,None]*vs[c]).sum(-1))/128**.5
            neural=base_score.numpy()
            prior=np.log1p(counts[cand])
            scores=dict(neural=neural,pop=prior)
            for family,group in heads.items():
                lifts={k:v.score(ids,cand,seen) for k,v in group.items()}
                ext=np.mean([v for k,v in lifts.items() if k!=d],axis=0)
                scores[family+"_ext"]=neural+ext
                if d in lifts:
                    local=lifts[d]
                    scores[family+"_local"]=neural+local
                    scores[family+"_both"]=neural+local+ext
                    scores[family+"_standalone"]=prior+local+ext
            for k,v in variants.items():
                evidence=v.score(ids,cand,seen)
                scores[k]=neural+evidence
                if k in ("joint_local","joint_perm","joint_encoder"):
                    scores["anchored_"+k]=.5*(neural+prior)+evidence
                if k=="joint":
                    scores["prior_joint"]=prior+evidence
                    scores["anchored"]=.5*(neural+prior)+evidence
                    scores["anchor_only"]=.5*(neural+prior)
            for method,pred in scores.items():
                diff=pred[:,1:]-pred[:,:1]
                ranks.setdefault(method,[]).extend(1+(diff>0).sum(1)+.5*(diff==0).sum(1))
        seen=np.array(allseen)
        saved={k:np.asarray(v)[np.argsort(users)] for k,v in ranks.items()}
        np.savez_compressed(private/(split+"-"+d+".npz"),seen=seen[np.argsort(users)],**saved)
        output[d]={k:{'all':metrics(v),'novel':metrics(np.asarray(v)[~seen]),'repeat':metrics(np.asarray(v)[seen]) if seen.any() else None} for k,v in ranks.items()}
    avg={method:{group:np.mean([output[d][method][group] for d in domains],axis=0).tolist() for group in ("all","novel")} for method in ranks}
    dump(dest,dict(run=name,scene=scene,seed=meta.get("seed",42),split=split,seconds=time.monotonic()-start,domains=output,avg=avg))
    print(name,split,{k:round(v["novel"][0],3) for k,v in avg.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run",type=Path,nargs="+")
    cli.add_argument("--scene",choices=SCENES,default="FKCB")
    cli.add_argument("--split",choices=["valid","test"],default="valid")
    cli.add_argument("--archived",action="store_true")
    args=cli.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for folder in args.run:run(folder,args.scene,args.split,args.archived)

