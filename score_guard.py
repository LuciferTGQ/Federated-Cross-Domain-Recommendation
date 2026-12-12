"""Frozen-checkpoint, candidate-independent high-pass guard on frozen matched models."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prepare import SCENES
from mechanism import encode, metrics, read_domain, tensor


def spread(u, v):
    centered = v - v.mean(0)
    cov = centered.T @ centered / len(v)
    return ((u @ cov) * u).sum(1).clamp_min(0).sqrt()


@torch.no_grad()
def evaluate(folder, index, domain, scene, split):
    path = (Path("private") if scene == "FKCB" else Path("private") / scene) / "data" / (domain + "_" + scene)
    n,m = [int((path / f"num_{x}.txt").read_text()) for x in ("users", "items")]
    users, candidates = read_domain(path, split)
    weights, = (folder / "weights" / ("domain_" + scene)).glob("FedHCDR_seed*")
    ue, ve, us, vs, head = encode(weights, index, n, m, path, False)
    scale = (spread(us, vs) / spread(ue, ve).clamp_min(1e-8)).clamp(max=1)
    item = (ve + vs) @ head.fc.weight[0,128:]
    ranks = {"matched": [], "guarded": []}
    for start in range(0, n, 32):
        ids, items = tensor(users[start:start+32]), tensor(candidates[start:start+32])
        high = (ue[ids, None]*ve[items]).sum(-1) / 128**.5
        low = (us[ids, None]*vs[items]).sum(-1) / 128**.5
        for key, factor in (("matched", 1), ("guarded", scale[ids, None])):
            scores = item[items] + factor*high + low
            diff = scores[:, 1:] - scores[:, :1]
            ranks[key].extend((1 + (diff > 0).sum(1) + .5*(diff == 0).sum(1)).tolist())
    return dict(mean_weight=float(scale.mean()), reduced_rate=float((scale<1).float().mean()),
                **{k:metrics(v) for k,v in ranks.items()})


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, default="FKCB")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    args = parser.parse_args()
    results = {}
    for run in args.runs:
        rows = {d:evaluate(run,i,d,args.scene,args.split) for i,d in enumerate(SCENES[args.scene])}
        print(run.name, {k:np.round([v["mean_weight"],v["matched"][0],v["guarded"][0]],3).tolist()
                         for k,v in rows.items()})
        rows["Avg"] = {k:np.mean([v[k] for v in rows.values()],axis=0).tolist() for k in ("matched","guarded")}
        print(rows["Avg"])
        results[run.name] = rows
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)
