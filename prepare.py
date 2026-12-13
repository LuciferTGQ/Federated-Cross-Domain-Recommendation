"""Isolate scenario inputs, recover NumPy state consumed by the seed-42 sampler once."""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, "work")
from dataset import RecDataset

DOMAINS = ("Food", "Kitchen", "Clothing", "Beauty")


SCENES = {"FKCB": DOMAINS, "SCEC": ("Sports", "Clothing", "Elec", "Cell"), "SGHT": ("Sports", "Garden", "Home", "Toys")}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source, scene="FKCB"):
    base = Path("private") if scene == "FKCB" else Path("private") / scene
    dest = base / "data"
    if (base / "inputs.json").exists():
        raise FileExistsError("Prepared inputs already exist")
    np.random.seed(42)
    torch.manual_seed(42)
    files = {}
    expected = {(d, f): h for d, f, _, _, h in json.loads(Path("data_manifest.json").read_text())}
    for domain in SCENES[scene]:
        name = domain + "_" + scene
        for path in sorted((source / name).rglob("*")):
            if path.suffix != ".txt" and not path.name.startswith("HL_HF_"):
                continue
            target = dest / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(path, target)
            key = target.relative_to(dest).as_posix()
            files[key] = digest(target)
            if path.suffix == ".txt":
                assert files[key] == expected[name, path.name]
        for mode in ("train", "valid", "test"):
            data = RecDataset.__new__(RecDataset)
            data.domain, data.mode, data.dataset_dir = domain, mode, str(dest / name)
            data.user_ids, items, data.user_items, n, data.num_items = data.read_data(data.dataset_dir)
            data.num_users = n
            sampled = data.preprocess_hl_hf(items, mode)
            assert hashlib.sha256(pickle.dumps(sampled)).hexdigest() == files[f"{name}/prep_data/HL_HF_{mode}_data.pkl"]
            del sampled
        with (dest / name / "prep_data/HL_HF_graph_data.pkl").open("rb") as f:
            uu, vv, walk, perturbed = pickle.load(f)
        mask = torch.bernoulli(torch.full((n, n), 0.95)).bool()
        assert torch.equal(uu.to_dense().masked_fill(~mask, 0), perturbed.to_dense())
        print("Sampler and graph mask match", name, flush=True)
    assert len(files) == 36
    torch.save((np.random.get_state(), torch.get_rng_state()), base / "post-prep.pt")
    files["post-prep.pt"] = digest(Path(base / "post-prep.pt"))
    (base / "inputs.json").write_text(json.dumps(files, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Local seed42 work/data directory")
    parser.add_argument("--scene", choices=SCENES, default="FKCB")
    args = parser.parse_args()
    prepare(args.source, args.scene)

