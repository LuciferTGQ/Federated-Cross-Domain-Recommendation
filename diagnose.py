"""Validation-only ranking diagnostics. No fitting or access to test interactions."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import math
import pickle
import sys

import numpy as np
from scipy.stats import spearmanr
import torch

from prepare import DOMAINS
from losses import Discriminator
from models.hl_filter.hl_hf_model import HL_HF


def metrics(ranks):
    ranks = np.asarray(ranks)
    return [float(np.mean(x) * 100) for x in
            (1 / ranks, ranks <= 10, (ranks <= 10) / np.log2(1 + ranks))]


@torch.no_grad()
def diagnose(weights, index, domain, interaction, archived, matched):
    root = Path("private/data") / (domain + "_FKCB")
    n, m = [int((root / f"num_{x}.txt").read_text()) for x in ("users", "items")]
    train = np.loadtxt(root / "train_data.txt", dtype=int)
    counts = np.bincount(train[:, 0], minlength=n)
    popularity = np.bincount(train[:, 1], minlength=m)
    users = np.loadtxt(root / "valid_data.txt", dtype=int)[:, 0]
    with (root / "prep_data/HL_HF_valid_data.pkl").open("rb") as f:
        candidates = np.stack([np.r_[p, neg] for p, neg in pickle.load(f)])
    with (root / "prep_data/HL_HF_graph_data.pkl").open("rb") as f:
        uu, vv, walk, _ = pickle.load(f)
    args = SimpleNamespace(cuda=True, gpu="0", n_rw=128, method="FedHCDR")
    model = HL_HF(n, m, args).cuda().eval()
    head = Discriminator(128).cuda()
    prefix = weights / f"client{index}.pt"
    model.load_state_dict(torch.load(prefix, weights_only=True))
    suffix = ".test-scorer" if archived else ".valid-scorer"
    head.load_state_dict(torch.load(str(prefix) + suffix, weights_only=True))
    uu, vv = uu.cuda(), vv.cuda()
    model.graph_convolution_hi(uu, vv)
    model.graph_convolution_lo(uu, vv, walk.cuda())
    u = model.hi_model.U_e + model.lo_model.U_s
    v = model.hi_model.V_e + model.lo_model.V_s

    def score(ids, items):
        user, item = u[ids], v[items]
        raw = head(user, item).squeeze(-1)
        if matched:
            hi, lo = model.hi_model, model.lo_model
            affinity = (hi.U_e[ids, None] * hi.V_e[items]).sum(-1)
            affinity += (lo.U_s[ids, None] * lo.V_s[items]).sum(-1)
            return raw + affinity / math.sqrt(128)
        if interaction:
            raw += (user[:, None] * item).sum(-1) / math.sqrt(128)
        return raw

    # All sampled users see the same 1,000 distinct items, independent of activity.
    common = np.random.default_rng(42).choice(m, 1000, replace=False)
    sample = np.linspace(0, n - 1, 128, dtype=int)
    scores = score(sample, np.tile(common, (len(sample), 1)))
    top = scores.topk(10, dim=1).indices.cpu().numpy()
    overlap = [len(set(row) & set(top[0])) / 10 for row in top[1:]]
    item_component = (v @ head.fc.weight[0, 128:]).cpu().numpy()
    popular = np.argsort(-popularity, kind="stable")[:math.ceil(m / 10)]
    actual, shifted, hits, filtered = [], [], [], []
    history = [set() for _ in range(n)]
    for uid, item in train:
        history[uid].add(item)
    for start in range(0, n, 32):
        ids = users[start:start + 32]
        items = candidates[start:start + 32]
        logits = score(ids, items)
        alternate = score((ids + 1) % n, items)
        for row, swap, item, uid in zip(logits, alternate, items, ids):
            order = (-row).argsort()
            actual.append(order.argsort()[0].item() + 1)
            shifted.append((-swap).argsort().argsort()[0].item() + 1)
            hits.extend(item[order[:10].cpu().numpy()])
            # Remove training positives from validation negatives only, no replacement.
            rank = actual[-1]
            ahead = item[order[:rank-1].cpu().numpy()]
            filtered.append(rank - sum(i in history[uid] for i in ahead))
    groups = np.array_split(np.argsort(counts[users], kind="stable"), 3)
    # Row mass for the binary FKCB incidence matrix, using the code's degree factors.
    p = 1 - popularity / len(train)
    row_mass = np.bincount(train[:, 0], weights=(p[train[:, 1]] *
                           (1 - 1 / popularity[train[:, 1]]))) / counts
    return dict(valid=metrics(actual), shifted=metrics(shifted), filtered=metrics(filtered),
                terciles=[metrics(np.array(actual)[g]) for g in groups],
                activity_ranges=[[int(counts[users[g]].min()), int(counts[users[g]].max())] for g in groups],
                shared_top10_orders=len(np.unique(top, axis=0)), common_overlap=float(np.mean(overlap)),
                pop_spearman=float(spearmanr(popularity, item_component).statistic),
                head_decile_share=float(np.isin(hits, popular).mean()),
                candidate_decile_share=float(np.isin(candidates, popular).mean()),
                p_min=float(p.min()), walk_row_mass=np.quantile(row_mass, [0, .5, 1]).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--interaction", action="store_true")
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    rows = {d: diagnose(args.weights, i, d, args.interaction, args.archived, args.matched) for i, d in enumerate(DOMAINS)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as file:
        json.dump(rows, file, indent=2)
    for name, row in rows.items():
        print(name, row["shared_top10_orders"], row["valid"], row["head_decile_share"])

