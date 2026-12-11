"""Frozen validation ablations and local gradient diagnostics for paired scoring."""
import argparse
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from diagnose import HL_HF, Discriminator, metrics
from prepare import DOMAINS


def read_domain(path, mode):
    users = np.loadtxt(path / f"{mode}_data.txt", dtype=int)[:, 0]
    with (path / f"prep_data/HL_HF_{mode}_data.pkl").open("rb") as f:
        rows = pickle.load(f)
    return users, np.stack([np.r_[p, neg] for p, neg, *_ in rows])


def tensor(x):
    return torch.as_tensor(x, dtype=torch.long)


@torch.no_grad()
def encode(weights, i, n, m, path, archived):
    model = HL_HF(n, m, SimpleNamespace(cuda=False, gpu="0", n_rw=128)).eval()
    head = Discriminator(128)
    prefix = weights / f"client{i}.pt"
    model.load_state_dict(torch.load(prefix, weights_only=True, map_location="cpu"))
    suffix = ".test-scorer" if archived else ".valid-scorer"
    head.load_state_dict(torch.load(str(prefix)+suffix, weights_only=True, map_location="cpu"))
    with (path / "prep_data/HL_HF_graph_data.pkl").open("rb") as stream:
        uu, vv, walk, _ = pickle.load(stream)
    model.graph_convolution_hi(uu, vv)
    model.graph_convolution_lo(uu, vv, walk)
    return model.hi_model.U_e, model.hi_model.V_e, model.lo_model.U_s, model.lo_model.V_s, head


@torch.no_grad()
def ablate(path, weights, domain, i, archived, save_ranks=None):
    n, m = [int((path / f"num_{x}.txt").read_text()) for x in ("users", "items")]
    train = np.loadtxt(path / "train_data.txt", dtype=int)
    counts = np.bincount(train[:, 0], minlength=n)
    pop = np.bincount(train[:, 1], minlength=m)
    users, items = read_domain(path, "valid")
    assert len(users) == n and len(set(users)) == n
    ue, ve, us, vs, head = encode(weights, i, n, m, path, archived)
    linear = (ve + vs) @ head.fc.weight[0, 128:]
    result = {"median_train": float(np.median(counts)), "one_event_items": float((pop == 1).mean()),
              "median_norm": [float(x.norm(dim=1).median()) for x in (ue, ve, us, vs)],
              "pop_corr": float(spearmanr(pop, linear.numpy()).statistic)}
    head_items = np.argsort(-pop, kind="stable")[:int(np.ceil(m/10))]
    result["head_target_rate"] = float(np.isin(items[:, 0], head_items).mean())
    ranks, spread = {}, []
    for start in range(0, n, 32):
        ids, cand = tensor(users[start:start+32]), tensor(items[start:start+32])
        base = linear[cand]
        high = (ue[ids, None] * ve[cand]).sum(-1) / 128**0.5
        low = (us[ids, None] * vs[cand]).sum(-1) / 128**0.5
        components = dict(linear=base, plus_hi=base+high, plus_lo=base+low,
                          matched=base+high+low, dot_only=high+low)
        alt = (ids + 1) % n
        components["shifted"] = base + ((ue[alt, None] * ve[cand]).sum(-1)
                                       + (us[alt, None] * vs[cand]).sum(-1)) / 128**.5
        spread.append(torch.stack([x.std(1) for x in (base, high, low)], dim=1))
        for name, value in components.items():
            # Midrank handles ties; compare all interventions on identical negatives.
            diff = value[:, 1:] - value[:, :1]
            rank = 1 + (diff > 0).sum(1) + .5*(diff == 0).sum(1)
            ranks.setdefault(name, []).extend(rank.tolist())
    result["mean_candidate_std"] = torch.cat(spread).mean(0).tolist()
    groups = np.array_split(np.argsort(counts[users], kind="stable"), 3)
    for k, values in ranks.items():
        result[k] = dict(metrics=metrics(values), activity_mrr=[metrics(np.array(values)[g])[0] for g in groups])
    if save_ranks is not None:
        save_ranks.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(save_ranks / domain, **{k: np.array(v)[np.argsort(users)] for k, v in ranks.items()})
    return result


def grad_check(path, checkpoint, i):
    model, head = checkpoint["clients"][i][:2]
    n, m = [int((path / f"num_{x}.txt").read_text()) for x in ("users", "items")]
    net = HL_HF(n, m, SimpleNamespace(cuda=False, gpu="0", n_rw=128)).eval()
    net.load_state_dict(model)
    with (path / "prep_data/HL_HF_graph_data.pkl").open("rb") as stream:
        uu, vv, *_ = pickle.load(stream)
    with torch.no_grad():
        net.graph_convolution_hi(uu, vv)
    u = net.hi_model.U_e.detach()
    v = net.hi_model.V_e.detach()
    g = checkpoint["global_reps"][0].detach()
    a, b = head["fc.weight"][0].detach().chunk(2)
    bias = head["fc.bias"].detach()
    y = g @ b + bias
    train = np.loadtxt(path / "train_data.txt", dtype=int)
    with (path / "prep_data/HL_HF_train_data.pkl").open("rb") as stream:
        records = pickle.load(stream)
    # One uniform sample of training interactions. Measure both gradients at
    # the same local high-pass user rows, including negative user appearances.
    sample = np.random.default_rng(42).choice(len(train), 4096, replace=False)
    ids = tensor(train[sample, 0])
    neg = tensor([records[j][2] for j in sample])
    items = tensor(np.stack([np.r_[records[j][0], records[j][1]] for j in sample]))
    x = u.clone().requires_grad_(True)
    logits = (x[ids] @ a + bias)[:, None] + v[items] @ b + (x[ids, None]*v[items]).sum(-1)/128**.5
    rating = -F.logsigmoid(logits[:, 0]).mean() - F.logsigmoid(-logits[:, 1:]).mean()
    rec, = torch.autograd.grad(rating, x)
    def hinge(offset):
        pos = x[ids] @ a + offset[ids]
        other = x[neg] @ a + offset[ids]
        loss = F.relu(.3 - pos.sigmoid() + other.sigmoid())
        grad, = torch.autograd.grad(loss.mean(), x)
        return float(loss.detach().mean()), grad, (pos > other)
    val, gradient, sign = hinge(y)
    alt, shifted, shifted_sign = hinge(y.roll(1))
    active = (rec.norm(dim=1)>0) & (gradient.norm(dim=1)>0)
    cos = F.cosine_similarity(rec[active], gradient[active])
    return dict(round=checkpoint["round"], n_active=int(active.sum()), match_order_changes=int((sign!=shifted_sign).sum()),
                hinge=val, shifted_hinge=alt, relative_gradient_shift=float((gradient-shifted).norm()/gradient.norm()),
                gradient_cosine=float(cos.mean()), conflicting=float((cos < 0).float().mean()),
                weighted_norm_ratio=float(2*gradient.norm()/rec.norm()), teacher_projection_std=float(y.std()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--linear", action="store_true", help="Skip matched rating gradient for a linear model")
    args = parser.parse_args()
    checkpoint = None
    if not (args.archived or args.linear):
        checkpoint = torch.load(args.source/"weights/round-state.pt", weights_only=False, map_location="cpu", mmap=True)
    weights, = (args.source / "weights/domain_FKCB").glob("FedHCDR_seed*")
    results = {}
    for idx, domain in enumerate(DOMAINS):
        path = Path("private/data") / (domain+"_FKCB")
        result = ablate(path, weights, domain, idx, args.archived,
                        Path("private/stage2/ranks") / args.source.name)
        if checkpoint is not None:
            result["gradient"] = grad_check(path, checkpoint, idx)
        results[domain] = result
        print(domain, [round(result[k]["metrics"][0], 3) for k in ("linear","plus_hi","plus_lo","matched")])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)

