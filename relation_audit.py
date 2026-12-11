"""Audit the external teacher separately on each client's own training positives."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F

from prepare import DOMAINS


def assess(path, teacher):
    n = len(teacher)
    events = np.loadtxt(path / "train_data.txt", dtype=int)
    counts = np.bincount(events[:, 0], minlength=n)
    groups = np.array_split(np.argsort(counts, kind="stable"), 3)
    x = sparse.csr_matrix((np.ones(len(events)), events.T), shape=(n, events[:, 1].max()+1))
    x.data[:] = 1.
    x = sparse.diags(np.maximum(x.sum(1).A1, 1)**-.5) @ x
    overlap = (x @ x.T).toarray()
    np.fill_diagonal(overlap, 0)
    z = F.normalize(teacher - teacher.mean(0), dim=1)
    affinity = z @ z.T
    affinity.fill_diagonal_(-torch.inf)

    def measure(a):
        idx = a.topk(10, dim=1).indices.numpy()
        shared = overlap[np.arange(n)[:, None], idx]
        return dict(cosine=float(shared.mean()), shared_rate=float((shared>0).mean()),
                    by_activity=[float(shared[g].mean()) for g in groups])

    return dict(aligned=measure(affinity), shifted=measure(affinity.roll((1, 1), (0, 1))),
                uniform_cosine=float(overlap.sum()/(n*(n-1))),
                uniform_shared_rate=float((overlap>0).sum()/(n*(n-1))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = torch.load(args.run / "weights/round-state.pt", map_location="cpu", weights_only=False, mmap=True)
    answer = {"run": args.run.name, "round": state["round"]}
    for domain, teacher in zip(DOMAINS, state["external"], strict=True):
        answer[domain] = assess(Path("private/data") / (domain + "_FKCB"), teacher)
        print(domain, answer[domain]["aligned"]["shared_rate"], answer[domain]["shifted"]["shared_rate"])
    with args.output.open("x") as f:
        json.dump(answer, f, indent=2)
