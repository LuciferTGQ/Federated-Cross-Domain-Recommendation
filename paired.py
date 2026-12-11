"""Re-score the same validation candidates with matched branches and no cross terms."""
import argparse
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from diagnose import DOMAINS, HL_HF, Discriminator, metrics


@torch.no_grad()
def compare(weights, i, domain):
    path = Path("private/data") / (domain + "_FKCB")
    n, m = [int((path / f"num_{k}.txt").read_text()) for k in ("users", "items")]
    uid = np.loadtxt(path / "valid_data.txt", dtype=int)[:, 0]
    with (path / "prep_data/HL_HF_valid_data.pkl").open("rb") as f:
        candidates = np.stack([np.r_[p, neg] for p, neg in pickle.load(f)])
    with (path / "prep_data/HL_HF_graph_data.pkl").open("rb") as f:
        uu, vv, walk, _ = pickle.load(f)
    model = HL_HF(n, m, SimpleNamespace(cuda=True, gpu="0", n_rw=128)).cuda().eval()
    head = Discriminator(128).cuda()
    prefix = weights / f"client{i}.pt"
    model.load_state_dict(torch.load(prefix, weights_only=True))
    head.load_state_dict(torch.load(str(prefix) + ".valid-scorer", weights_only=True))
    uu, vv = uu.cuda(), vv.cuda()
    model.graph_convolution_hi(uu, vv)
    model.graph_convolution_lo(uu, vv, walk.cuda())
    pop = np.bincount(np.loadtxt(path / "train_data.txt", dtype=int)[:, 1], minlength=m)
    popular = np.argsort(-pop, kind="stable")[:int(np.ceil(m/10))]
    ranks = {k: [] for k in ("sum", "matched", "matched_shift", "linear_only")}
    samples = []
    for start in range(0, n, 32):
        ids = uid[start:start+32]
        items = candidates[start:start+32]
        hi, lo = model.hi_model, model.lo_model
        ve, vs = hi.V_e[items], lo.V_s[items]
        ue, us = hi.U_e[ids], lo.U_s[ids]
        linear = head(ue + us, ve + vs).squeeze(-1)
        def matched(idx):
            return ((hi.U_e[idx, None] * ve).sum(-1) +
                    (lo.U_s[idx, None] * vs).sum(-1)) / (128 ** 0.5)
        scores = dict(sum=linear + ((ue + us)[:, None] * (ve + vs)).sum(-1) / (128 ** 0.5),
                      matched=linear + matched(ids), matched_shift=linear + matched((ids + 1) % n),
                      linear_only=linear)
        for name, vals in scores.items():
            for j, row in enumerate(vals):
                order = (-row).argsort()
                ranks[name].append(order.argsort()[0].item() + 1)
                if name == "matched":
                    samples.extend(items[j][order[:10].cpu().numpy()])
    data = {key: metrics(r) for key, r in ranks.items()}
    data["head_decile_share"] = float(np.isin(samples, popular).mean())
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = {d: compare(args.weights, i, d) for i, d in enumerate(DOMAINS)}
    with args.output.open("x", encoding="utf8") as file:
        json.dump(rows, file, indent=2)
    for key in rows["Food"]:
        print(key, np.mean([v[key] for v in rows.values()], axis=0))

