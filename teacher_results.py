"""Evaluate matched scorers on original candidates and bootstrap comparisons by aligned user."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mechanism import encode, metrics, read_domain, tensor
from prepare import SCENES
from summarize import validation

root = Path("private/stage3")
archive = Path("stage3")
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")

def get_weights(run, scene, seed):
    weights = run / "weights" / ("domain_"+scene) / f"FedHCDR_seed{seed}"
    if scene == "FKCB":
        return weights
    dest = root / "terminal" / run.name
    dest.mkdir(parents=True, exist_ok=True)
    ck = torch.load(run/"weights/round-state.pt", map_location="cpu", mmap=True, weights_only=False)
    assert ck["round"] == 12
    for i,(model,head,*_) in enumerate(ck["clients"]):
        torch.save(model,dest/f"client{i}.pt")
        torch.save(head,dest/f"client{i}.pt.valid-scorer")
    return dest

@torch.no_grad()
def score(run):
    m=read(run/"run.json")
    scene,seed=m.get("scene","FKCB"),m["seed"]
    key=f"{scene}-{m['transfer']}-{seed}"
    dest=archive/"results"/(key+".json")
    if dest.exists():
        assert read(dest)["run"]==run.name
        return
    weights=get_weights(run,scene,seed)
    curve=validation(run)
    selected=curve[-1] if scene=="SCEC" else [r for r in curve if r["improved"]][-1]
    result=dict(run=run.name,revision=m["revision"],inputs=m["inputs"],seconds=m["seconds"],
                rounds=len(curve),selected=selected["epoch"],curve=curve,split={})
    arrays={}
    base=Path("private/data") if scene=="FKCB" else Path("private/SCEC/data")
    for i,d in enumerate(SCENES[scene]):
        path=base/(d+"_"+scene)
        n,v=[int((path/f"num_{x}.txt").read_text()) for x in ("users","items")]
        histories=set(map(tuple,np.loadtxt(path/"train_data.txt",dtype=int)))
        ue,ve,us,vs,head=encode(weights,i,n,v,path,False)
        linear=(ve+vs) @ head.fc.weight[0,128:]
        for split in ("valid","test"):
            users,items=read_domain(path,split)
            assert np.array_equal(np.sort(users),np.arange(n))
            seen=np.array([(uid,ii) in histories for uid,ii in zip(users,items[:,0])])
            ranks=[]
            for a in range(0,n,32):
                u,c=tensor(users[a:a+32]),tensor(items[a:a+32])
                scores=linear[c]+((ue[u,None]*ve[c]).sum(-1)+(us[u,None]*vs[c]).sum(-1))/128**.5
                diff=scores[:,1:]-scores[:,:1]
                ranks.extend((1+(diff>0).sum(1)+.5*(diff==0).sum(1)).tolist())
            ranks=np.array(ranks)
            arrays[f"{d}_{split}"]=ranks[np.argsort(users)]
            arrays[f"{d}_{split}_seen"]=seen[np.argsort(users)]
            rows=result["split"].setdefault(split,{})
            rows[d]=dict(all=metrics(ranks),novel=metrics(ranks[~seen]),repeat=metrics(ranks[seen]) if seen.any() else None,
                         n=len(ranks),repeats=int(seen.sum()))
            if split=="valid" and max(abs(np.array(rows[d]["all"])-selected["metrics"][d]))>.04:
                raise ValueError(f"Check selected checkpoint against training log: {key} {d} {rows[d]['all']} {selected}")
    for rows in result["split"].values():
        rows["Avg"]={k:np.mean([r[k] for r in rows.values()],axis=0).tolist() for k in ("all","novel")}
    local=root/"ranks"
    local.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(local/(key+".npz"),**arrays)
    dump(dest,result)
    print(key, selected["epoch"], result["split"]["valid"]["Avg"],flush=True)

def paired(a,b,scene,split,novel):
    with np.load(root/"ranks"/(a+".npz")) as av,np.load(root/"ranks"/(b+".npz")) as bv:
        rows=[]; masks=[]
        for d in SCENES[scene]:
            k=f"{d}_{split}"
            diff=100*(1/av[k]-1/bv[k]);mask=(~av[k+"_seen"]) if novel else np.ones(len(diff),dtype=bool)
            assert np.array_equal(av[k+"_seen"],bv[k+"_seen"])
            rows.append(np.where(mask,diff,0)); masks.append(mask)
    rows=np.array(rows); masks=np.array(masks)
    rng=np.random.default_rng(42);draws=[]
    for _ in range(20):
        ids=rng.integers(rows.shape[1],size=(100,rows.shape[1]))
        draws.extend((rows[:,ids].sum(2)/masks[:,ids].sum(2)).mean(0))
    return dict(delta_pp=float((rows.sum(1)/masks.sum(1)).mean()),interval=np.percentile(draws,[2.5,97.5]).tolist())

def compare():
    result={}
    for scene in SCENES:
        for seed in (42,2026):
            contrasts = {"peer": ("ownpeer","rand17","rand73","off","fixed","peershift"),
                         "choose": ("ownpeer","peer","choiceroll","fixed")}
            for method, controls in contrasts.items():
                a=f"{scene}-{method}-{seed}"
                for other in controls:
                    b=f"{scene}-{other}-{seed}"
                    if all((archive/"results"/(k+".json")).exists() for k in (a,b)):
                        result[a+" vs "+b]={split:paired(a,b,scene,split,scene=="SCEC") for split in ("valid","test")}
    dump(archive/"paired.json",result)

if __name__=="__main__":
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="*",type=Path)
    args=parser.parse_args()
    for run in args.runs:
        if read(run/"run.json")["status"]=="complete":
            score(run)
    compare()
