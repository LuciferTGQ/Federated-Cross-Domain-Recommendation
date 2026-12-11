"""Paired validation differences, resampling the same aligned ID across domains."""
from pathlib import Path
import argparse
import json

import numpy as np

DOMAINS = ("Food", "Kitchen", "Clothing", "Beauty")


def load(run, kind):
    rows = []
    for domain in DOMAINS:
        with np.load(Path("private/stage2/ranks") / run / (domain + ".npz")) as f:
            rank = f[kind]
        rows.append(100 / rank)
    return np.array(rows)


def compare(new, base):
    diff = new-base
    diff = np.vstack([diff, diff.mean(axis=0)])
    # Resample user IDs. Same validation candidates and fitted weights in every draw.
    rng = np.random.default_rng(42)
    n = diff.shape[1]
    draws = np.concatenate([diff[:, rng.integers(n, size=(100, n))].mean(axis=-1)
                            for _ in range(20)], axis=1)
    return {d: dict(pp=float(x.mean()), interval=np.percentile(y, [2.5,97.5]).tolist())
            for d,x,y in zip((*DOMAINS, "Avg"), diff, draws)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-kind", choices=["linear","matched"], default="matched")
    args = parser.parse_args()
    x = load(args.new, "matched")
    out = dict(new=args.new, base=args.base, kind=args.base_kind,
               change=compare(x,load(args.base,args.base_kind)),
               correct_vs_shifted=compare(x,load(args.new,"shifted")))
    with args.output.open("x") as f:
        json.dump(out, f, indent=2)
    print(out["change"]["Avg"], out["correct_vs_shifted"]["Avg"])
